//! Downloads the neural models (translation, voice) once and checks them.

use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::path::PathBuf;
use std::time::Duration;

pub type Result<T> = std::result::Result<T, String>;

/// (path at the source, local name, size, SHA-256)
pub type ModelFile = (&'static str, &'static str, u64, &'static str);

/// The data folder for one model.
pub fn folder(name: &str) -> PathBuf {
    dirs::data_dir()
        .unwrap_or_else(crate::config::cache_dir)
        .join("finnish-overlay")
        .join(name)
}

/// Makes sure the files exist in the data folder `name`, downloading missing
/// ones from `source` and reporting percent done. Returns the folder.
pub fn fetch(
    name: &str,
    source: &str,
    files: &[ModelFile],
    progress: &dyn Fn(u64),
) -> Result<PathBuf> {
    let dir = folder(name);
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(15)))
        .timeout_recv_response(Some(Duration::from_secs(30)))
        .build()
        .into();
    let total: u64 = files.iter().map(|f| f.2).sum();
    let mut done = 0;
    for &(remote, name, size, hash) in files {
        let target = dir.join(name);
        if target.exists() {
            done += size;
            continue;
        }
        let fail = |e: &dyn std::fmt::Display| format!("Download failed: {e}");
        let mut response = agent
            .get(format!("{source}/{remote}"))
            .call()
            .map_err(|e| fail(&e))?;
        let mut reader = response.body_mut().with_config().limit(size + 1).reader();
        // Only a complete, verified file gets its final name.
        let partial = dir.join(format!("{name}.part"));
        let mut file = std::fs::File::create(&partial).map_err(|e| fail(&e))?;
        let mut hasher = Sha256::new();
        let mut buffer = vec![0; 256 * 1024];
        loop {
            let n = reader.read(&mut buffer).map_err(|e| fail(&e))?;
            if n == 0 {
                break;
            }
            hasher.update(&buffer[..n]);
            file.write_all(&buffer[..n]).map_err(|e| fail(&e))?;
            done += n as u64;
            progress(done * 100 / total);
        }
        let actual: String = hasher
            .finalize()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        if actual != hash {
            let _ = std::fs::remove_file(&partial);
            return Err(fail(&"the file arrived damaged, please try again"));
        }
        std::fs::rename(&partial, &target).map_err(|e| fail(&e))?;
    }
    Ok(dir)
}
