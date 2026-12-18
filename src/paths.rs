use std::path::PathBuf;

use tauri::{AppHandle, Manager, Runtime};

use crate::error::{Error, Result};

/// Directory the plugin keeps its Whisper models in, created if missing.
///
/// Lives under `app_data_dir()` because the files are large (75 MB – 3 GB)
/// and must survive app updates. An app may place a `ggml-*.bin` from the
/// catalogue here to ship it pre-installed.
pub fn get_models_dir<R: Runtime>(app: &AppHandle<R>) -> Result<PathBuf> {
    let dir = app
        .path()
        .app_data_dir()
        .map_err(|e| Error::Config(format!("could not determine the app data directory: {e}")))?
        .join("whisper-models");
    std::fs::create_dir_all(&dir)?;
    Ok(dir)
}
