//! Converts a Marian translation model as published by Helsinki-NLP
//! (safetensors, 16-bit weights) into two ONNX files that `rten` can run.
//!
//! The matrices are stored as 8-bit integers, which makes the model half the
//! size and several times faster, with hardly any effect on translations.

use std::collections::HashMap;
use std::path::Path;

type Result<T> = std::result::Result<T, String>;

const WIDTH: usize = 1024;
const HEADS: i64 = 16;
const LAYERS: usize = 6;
/// Longest text, in tokens.
pub const MAX_TOKENS: usize = 512;

/// Writes `encoder.onnx` and `decoder.onnx` into `folder`.
pub fn convert(weights: &Path, folder: &Path) -> Result<()> {
    let weights = Weights::load(weights)?;
    for (name, model) in [
        ("encoder.onnx", encoder(&weights)?),
        ("decoder.onnx", decoder(&weights)?),
    ] {
        // Only a complete file gets its final name.
        let partial = folder.join(format!("{name}.part"));
        std::fs::write(&partial, model)
            .and_then(|()| std::fs::rename(&partial, folder.join(name)))
            .map_err(|e| format!("{name}: {e}"))?;
    }
    Ok(())
}

// ---- the published weights ---------------------------------------------------

struct Weights {
    header: serde_json::Value,
    data: Vec<u8>,
}

impl Weights {
    fn load(path: &Path) -> Result<Self> {
        let mut file = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let length = file.first_chunk().ok_or("empty model file")?;
        let start = 8 + u64::from_le_bytes(*length) as usize;
        let header = file.get(8..start).ok_or("damaged model file")?;
        let header = serde_json::from_slice(header).map_err(|e| e.to_string())?;
        file.drain(..start);
        Ok(Self { header, data: file })
    }

    /// A tensor's values, checked to have the expected size.
    fn get(&self, name: &str, size: usize) -> Result<Vec<f32>> {
        let info = &self.header[name];
        let offset = |i: usize| info["data_offsets"][i].as_u64().map(|n| n as usize);
        let bytes = offset(0)
            .zip(offset(1))
            .and_then(|(from, to)| self.data.get(from..to))
            .filter(|b| b.len() == size * 2 && info["dtype"] == "F16")
            .ok_or_else(|| format!("unexpected model layout at {name}"))?;
        let half = |b: &[u8]| f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        Ok(bytes.chunks_exact(2).map(half).collect())
    }
}

fn f16_to_f32(half: u16) -> f32 {
    let sign = if half >> 15 == 1 { -1.0 } else { 1.0 };
    let exponent = i32::from(half >> 10 & 0x1f);
    let fraction = f32::from(half & 0x3ff) / 1024.0;
    sign * match exponent {
        0 => fraction * 2f32.powi(-14),
        31 if fraction == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        _ => (1.0 + fraction) * 2f32.powi(exponent - 15),
    }
}

// ---- the network ---------------------------------------------------------------

fn encoder(weights: &Weights) -> Result<Vec<u8>> {
    let mut g = Graph::new(weights);
    let mut x = g.embed("input_ids")?;
    for layer in 0..LAYERS {
        let name = format!("model.encoder.layers.{layer}");
        let attended = g.attention(&format!("{name}.self_attn"), &x, &x, None)?;
        x = g.add_and_norm(&format!("{name}.self_attn_layer_norm"), &x, &attended)?;
        x = g.feed_forward(&name, &x)?;
    }
    g.node("Identity", &[&x], &["last_hidden_state"], &[]);
    Ok(g.finish(
        &[("input_ids", INT64, &["batch", "length"])],
        &["last_hidden_state"],
    ))
}

fn decoder(weights: &Weights) -> Result<Vec<u8>> {
    let mut g = Graph::new(weights);
    let mut x = g.embed("input_ids")?;
    // A token may only look at the ones before it.
    let mut mask = vec![0f32; MAX_TOKENS * MAX_TOKENS];
    for (row, line) in mask.chunks_exact_mut(MAX_TOKENS).enumerate() {
        line[row + 1..].fill(f32::NEG_INFINITY);
    }
    g.floats("mask", &[MAX_TOKENS, MAX_TOKENS], &mask);
    let rows = g.first_rows("mask", "input_ids", 0);
    let mask = g.first_rows(&rows, "input_ids", 1);

    for layer in 0..LAYERS {
        let name = format!("model.decoder.layers.{layer}");
        let attended = g.attention(&format!("{name}.self_attn"), &x, &x, Some(&mask))?;
        x = g.add_and_norm(&format!("{name}.self_attn_layer_norm"), &x, &attended)?;
        let source = "encoder_hidden_states";
        let attended = g.attention(&format!("{name}.encoder_attn"), &x, source, None)?;
        x = g.add_and_norm(&format!("{name}.encoder_attn_layer_norm"), &x, &attended)?;
        x = g.feed_forward(&name, &x)?;
    }
    // Only the next token matters, so only the last position is scored.
    let last = g.ints(&[-1]);
    let x = g.op("Gather", &[&x, &last], &[("axis", Attr::Int(1))]);
    let vocabulary = g.vocabulary()?;
    let scores = g.linear_with(
        &x,
        "model.shared.weight",
        "final_logits_bias",
        vocabulary,
        WIDTH,
    )?;
    g.node("Identity", &[&scores], &["logits"], &[]);
    Ok(g.finish(
        &[
            ("input_ids", INT64, &["batch", "length"]),
            (
                "encoder_hidden_states",
                FLOAT,
                &["batch", "source", "width"],
            ),
        ],
        &["logits"],
    ))
}

// ---- ONNX ------------------------------------------------------------------------

const FLOAT: u64 = 1;
const INT8: u64 = 3;
const INT64: u64 = 7;

enum Attr<'a> {
    Int(i64),
    Float(f32),
    Ints(&'a [i64]),
}

/// Appends a protobuf field that has a length: text, bytes, or a message.
fn field(out: &mut Vec<u8>, number: u64, bytes: &[u8]) {
    varint(out, number << 3 | 2);
    varint(out, bytes.len() as u64);
    out.extend_from_slice(bytes);
}

/// Appends a protobuf integer field.
fn number(out: &mut Vec<u8>, number: u64, value: i64) {
    varint(out, number << 3);
    varint(out, value as u64);
}

fn varint(out: &mut Vec<u8>, mut value: u64) {
    while value >= 0x80 {
        out.push(value as u8 | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}

/// Builds an ONNX graph. Methods return the name of the value they compute.
struct Graph<'w> {
    weights: &'w Weights,
    /// The encoded nodes and constants.
    body: Vec<u8>,
    names: usize,
    /// Values already converted to 8 bits, with their scale and zero point.
    quantized: HashMap<String, [String; 3]>,
}

impl<'w> Graph<'w> {
    fn new(weights: &'w Weights) -> Self {
        Self {
            weights,
            body: Vec::new(),
            names: 0,
            quantized: HashMap::new(),
        }
    }

    fn name(&mut self) -> String {
        self.names += 1;
        format!("v{}", self.names)
    }

    fn node(&mut self, op: &str, inputs: &[&str], outputs: &[&str], attrs: &[(&str, Attr)]) {
        let mut node = Vec::new();
        for input in inputs {
            field(&mut node, 1, input.as_bytes());
        }
        for output in outputs {
            field(&mut node, 2, output.as_bytes());
        }
        field(&mut node, 4, op.as_bytes());
        for (name, value) in attrs {
            let mut attr = Vec::new();
            field(&mut attr, 1, name.as_bytes());
            let kind = match value {
                Attr::Float(f) => {
                    varint(&mut attr, 2 << 3 | 5);
                    attr.extend(f.to_le_bytes());
                    1
                }
                Attr::Int(i) => {
                    number(&mut attr, 3, *i);
                    2
                }
                Attr::Ints(list) => {
                    for i in *list {
                        number(&mut attr, 8, *i);
                    }
                    7
                }
            };
            number(&mut attr, 20, kind);
            field(&mut node, 5, &attr);
        }
        field(&mut self.body, 1, &node);
    }

    fn op(&mut self, op: &str, inputs: &[&str], attrs: &[(&str, Attr)]) -> String {
        let output = self.name();
        self.node(op, inputs, &[&output], attrs);
        output
    }

    fn constant(&mut self, name: &str, kind: u64, shape: &[usize], data: &[u8]) {
        let mut tensor = Vec::with_capacity(data.len() + 100);
        for size in shape {
            number(&mut tensor, 1, *size as i64);
        }
        number(&mut tensor, 2, kind as i64);
        field(&mut tensor, 8, name.as_bytes());
        field(&mut tensor, 9, data);
        field(&mut self.body, 5, &tensor);
    }

    fn floats(&mut self, name: &str, shape: &[usize], values: &[f32]) {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.constant(name, FLOAT, shape, &bytes);
    }

    fn ints(&mut self, values: &[i64]) -> String {
        let name = self.name();
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.constant(&name, INT64, &[values.len()], &bytes);
        name
    }

    fn finish(mut self, inputs: &[(&str, u64, &[&str])], outputs: &[&str]) -> Vec<u8> {
        let mut value = |number_: u64, name: &str, kind: u64, shape: Option<&[&str]>| {
            let mut tensor = Vec::new();
            number(&mut tensor, 1, kind as i64);
            if let Some(names) = shape {
                let mut shape = Vec::new();
                for name in names {
                    let mut dimension = Vec::new();
                    field(&mut dimension, 2, name.as_bytes());
                    field(&mut shape, 1, &dimension);
                }
                field(&mut tensor, 2, &shape);
            }
            let mut kind = Vec::new();
            field(&mut kind, 1, &tensor);
            let mut info = Vec::new();
            field(&mut info, 1, name.as_bytes());
            field(&mut info, 2, &kind);
            field(&mut self.body, number_, &info);
        };
        for (name, kind, shape) in inputs {
            value(11, name, *kind, Some(shape));
        }
        for name in outputs {
            value(12, name, FLOAT, None);
        }
        field(&mut self.body, 2, b"marian");
        let mut opset = Vec::new();
        field(&mut opset, 1, b"");
        number(&mut opset, 2, 17);
        let mut model = Vec::with_capacity(self.body.len() + 100);
        number(&mut model, 1, 8);
        field(&mut model, 8, &opset);
        field(&mut model, 7, &self.body);
        model
    }

    // ---- building blocks ----

    fn vocabulary(&self) -> Result<usize> {
        self.weights.header["model.shared.weight"]["shape"][0]
            .as_u64()
            .map(|n| n as usize)
            .ok_or_else(|| "unexpected model layout".into())
    }

    /// The first rows (or columns, for `axis` 1) of a table, as many as
    /// there are tokens.
    fn first_rows(&mut self, table: &str, tokens: &str, axis: i64) -> String {
        let shape = self.op("Shape", &[tokens], &[]);
        let (one, start, axis) = (self.ints(&[1]), self.ints(&[0]), self.ints(&[axis]));
        let length = self.op("Gather", &[&shape, &one], &[("axis", Attr::Int(0))]);
        self.op("Slice", &[table, &start, &length, &axis], &[])
    }

    /// Token numbers to vectors, plus their positions.
    fn embed(&mut self, tokens: &str) -> Result<String> {
        let vocabulary = self.vocabulary()?;
        let table = self
            .weights
            .get("model.shared.weight", vocabulary * WIDTH)?;
        let mut rows = Vec::with_capacity(table.len());
        let mut scales = Vec::with_capacity(vocabulary);
        for row in table.chunks_exact(WIDTH) {
            let scale = scale(row.iter(), 127.0);
            rows.extend(row.iter().map(|v| (v / scale).round() as i8 as u8));
            // The network expects vectors multiplied by √width.
            scales.push(scale * (WIDTH as f32).sqrt());
        }
        self.constant("embeddings", INT8, &[vocabulary, WIDTH], &rows);
        self.floats("embedding_scales", &[vocabulary, 1], &scales);
        let rows = self.op("Gather", &["embeddings", tokens], &[]);
        let rows = self.op("Cast", &[&rows], &[("to", Attr::Int(FLOAT as i64))]);
        let scales = self.op("Gather", &["embedding_scales", tokens], &[]);
        let vectors = self.op("Mul", &[&rows, &scales], &[]);

        // Sines in the first half, cosines in the second.
        let half = WIDTH / 2;
        let positions: Vec<f32> = (0..MAX_TOKENS * WIDTH)
            .map(|i| {
                let (position, column) = (i / WIDTH, i % WIDTH);
                let power = 2.0 * (column % half) as f64 / WIDTH as f64;
                let angle = position as f64 / 10000f64.powf(power);
                (if column < half {
                    angle.sin()
                } else {
                    angle.cos()
                }) as f32
            })
            .collect();
        self.floats("positions", &[MAX_TOKENS, WIDTH], &positions);
        let positions = self.first_rows("positions", tokens, 0);
        Ok(self.op("Add", &[&vectors, &positions], &[]))
    }

    fn linear(&mut self, x: &str, name: &str, inputs: usize, outputs: usize) -> Result<String> {
        let (weight, bias) = (format!("{name}.weight"), format!("{name}.bias"));
        self.linear_with(x, &weight, &bias, outputs, inputs)
    }

    /// x · weight + bias, multiplied as 8-bit integers.
    fn linear_with(
        &mut self,
        x: &str,
        weight: &str,
        bias: &str,
        outputs: usize,
        inputs: usize,
    ) -> Result<String> {
        let values = self.weights.get(weight, outputs * inputs)?;
        let mut columns = vec![0u8; values.len()];
        let mut scales = Vec::with_capacity(outputs);
        for (o, row) in values.chunks_exact(inputs).enumerate() {
            // 7 bits, because sums of full 8-bit products overflow on
            // processors without the newest instructions.
            let scale = scale(row.iter(), 63.0);
            for (i, v) in row.iter().enumerate() {
                columns[i * outputs + o] = (v / scale).round() as i8 as u8;
            }
            scales.push(scale);
        }
        self.constant(weight, INT8, &[inputs, outputs], &columns);
        let scale_name = format!("{weight}.scale");
        self.floats(&scale_name, &[outputs], &scales);
        let bias_values = self.weights.get(bias, outputs)?;
        self.floats(bias, &[outputs], &bias_values);

        let [q, scale, zero] = self.quantize(x);
        let product = self.op("MatMulInteger", &[&q, weight, &zero], &[]);
        let product = self.op("Cast", &[&product], &[("to", Attr::Int(FLOAT as i64))]);
        let scale = self.op("Mul", &[&scale, &scale_name], &[]);
        let product = self.op("Mul", &[&product, &scale], &[]);
        Ok(self.op("Add", &[&product, bias], &[]))
    }

    fn quantize(&mut self, x: &str) -> [String; 3] {
        if let Some(done) = self.quantized.get(x) {
            return done.clone();
        }
        let names = [self.name(), self.name(), self.name()];
        let outputs = [names[0].as_str(), &names[1], &names[2]];
        self.node("DynamicQuantizeLinear", &[x], &outputs, &[]);
        self.quantized.insert(x.to_owned(), names.clone());
        names
    }

    fn attention(
        &mut self,
        name: &str,
        x: &str,
        source: &str,
        mask: Option<&str>,
    ) -> Result<String> {
        let split = self.ints(&[0, 0, HEADS, WIDTH as i64 / HEADS]);
        let mut project = |part: &str, from: &str, order: [i64; 4]| -> Result<String> {
            let all = self.linear(from, &format!("{name}.{part}"), WIDTH, WIDTH)?;
            let heads = self.op("Reshape", &[&all, &split], &[]);
            Ok(self.op("Transpose", &[&heads], &[("perm", Attr::Ints(&order))]))
        };
        let queries = project("q_proj", x, [0, 2, 1, 3])?;
        let keys = project("k_proj", source, [0, 2, 3, 1])?;
        let values = project("v_proj", source, [0, 2, 1, 3])?;

        let scores = self.op("MatMul", &[&queries, &keys], &[]);
        let root = self.name();
        self.floats(&root, &[], &[(WIDTH as f32 / HEADS as f32).sqrt()]);
        let mut scores = self.op("Div", &[&scores, &root], &[]);
        if let Some(mask) = mask {
            scores = self.op("Add", &[&scores, mask], &[]);
        }
        let shares = self.op("Softmax", &[&scores], &[("axis", Attr::Int(-1))]);
        let mixed = self.op("MatMul", &[&shares, &values], &[]);
        let mixed = self.op(
            "Transpose",
            &[&mixed],
            &[("perm", Attr::Ints(&[0, 2, 1, 3]))],
        );
        let join = self.ints(&[0, 0, WIDTH as i64]);
        let mixed = self.op("Reshape", &[&mixed, &join], &[]);
        self.linear(&mixed, &format!("{name}.out_proj"), WIDTH, WIDTH)
    }

    fn add_and_norm(&mut self, name: &str, x: &str, change: &str) -> Result<String> {
        let sum = self.op("Add", &[x, change], &[]);
        let (weight, bias) = (format!("{name}.weight"), format!("{name}.bias"));
        for part in [&weight, &bias] {
            let values = self.weights.get(part, WIDTH)?;
            self.floats(part, &[WIDTH], &values);
        }
        Ok(self.op(
            "LayerNormalization",
            &[&sum, &weight, &bias],
            &[("axis", Attr::Int(-1)), ("epsilon", Attr::Float(1e-5))],
        ))
    }

    fn feed_forward(&mut self, layer: &str, x: &str) -> Result<String> {
        let wide = self.linear(x, &format!("{layer}.fc1"), WIDTH, 4 * WIDTH)?;
        let wide = self.op("Relu", &[&wide], &[]);
        let out = self.linear(&wide, &format!("{layer}.fc2"), 4 * WIDTH, WIDTH)?;
        self.add_and_norm(&format!("{layer}.final_layer_norm"), x, &out)
    }
}

/// What one step of an integer scale up to `steps` is worth.
fn scale<'a>(values: impl Iterator<Item = &'a f32>, steps: f32) -> f32 {
    let largest = values.fold(0f32, |max, v| max.max(v.abs()));
    if largest == 0.0 { 1.0 } else { largest / steps }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_half_precision() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc100), -2.5);
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
        assert_eq!(f16_to_f32(0x8000), 0.0);
    }

    #[test]
    fn writes_protobuf_numbers() {
        let mut out = Vec::new();
        number(&mut out, 1, 300);
        assert_eq!(out, [0x08, 0xac, 0x02]);
        out.clear();
        number(&mut out, 1, -1);
        assert_eq!(out.len(), 11);
    }
}
