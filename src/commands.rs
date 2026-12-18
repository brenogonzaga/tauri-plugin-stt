use tauri::{command, AppHandle, Runtime};

use crate::models::*;
use crate::{Error, Result, Stt, SttExt};

/// Runs `work` on a blocking-friendly thread.
///
/// Every operation here can block for a long time: loading a multi-gigabyte
/// model, opening an audio device, downloading. Doing that directly in an
/// `async` command would park a runtime worker and stall every plugin in the
/// app.
async fn blocking<R, T, F>(app: AppHandle<R>, work: F) -> Result<T>
where
    R: Runtime,
    T: Send + 'static,
    F: FnOnce(&Stt<R>) -> Result<T> + Send + 'static,
{
    tauri::async_runtime::spawn_blocking(move || work(app.stt()))
        .await
        .map_err(|e| Error::RecognitionFailed(format!("command did not complete: {e}")))?
}

/// Start listening for speech
#[command]
pub(crate) async fn start_listening<R: Runtime>(
    app: AppHandle<R>,
    config: Option<ListenConfig>,
) -> Result<()> {
    blocking(app, |stt| stt.start_listening(config.unwrap_or_default())).await
}

/// Stop listening for speech
#[command]
pub(crate) async fn stop_listening<R: Runtime>(app: AppHandle<R>) -> Result<()> {
    blocking(app, |stt| stt.stop_listening()).await
}

/// Check if STT is available on this device
#[command]
pub(crate) async fn is_available<R: Runtime>(app: AppHandle<R>) -> Result<AvailabilityResponse> {
    blocking(app, |stt| stt.is_available()).await
}

/// Get list of supported languages
#[command]
pub(crate) async fn get_supported_languages<R: Runtime>(
    app: AppHandle<R>,
) -> Result<SupportedLanguagesResponse> {
    blocking(app, |stt| stt.get_supported_languages()).await
}

/// Check permission status
#[command]
pub(crate) async fn check_permission<R: Runtime>(app: AppHandle<R>) -> Result<PermissionResponse> {
    blocking(app, |stt| stt.check_permission()).await
}

/// Request permissions
#[command]
pub(crate) async fn request_permission<R: Runtime>(
    app: AppHandle<R>,
) -> Result<PermissionResponse> {
    blocking(app, |stt| stt.request_permission()).await
}

/// List the Whisper models the plugin can install; `include_advanced` adds
/// the multi-gigabyte ones.
#[command]
pub(crate) async fn list_models<R: Runtime>(
    app: AppHandle<R>,
    include_advanced: Option<bool>,
) -> Result<WhisperModelsResponse> {
    let include_advanced = include_advanced.unwrap_or_default();
    blocking(app, move |stt| stt.list_models(include_advanced)).await
}

/// Download a Whisper model
#[command]
pub(crate) async fn install_model<R: Runtime>(app: AppHandle<R>, id: String) -> Result<()> {
    blocking(app, |stt| stt.install_model(id)).await
}

/// Delete a Whisper model, or cancel its download
#[command]
pub(crate) async fn remove_model<R: Runtime>(app: AppHandle<R>, id: String) -> Result<()> {
    blocking(app, |stt| stt.remove_model(id)).await
}

/// Select the Whisper model the next session uses
#[command]
pub(crate) async fn set_active_model<R: Runtime>(app: AppHandle<R>, id: String) -> Result<()> {
    blocking(app, |stt| stt.set_active_model(id)).await
}

/// Free the memory taken by the Whisper model
#[command]
pub(crate) async fn unload_model<R: Runtime>(app: AppHandle<R>) -> Result<()> {
    blocking(app, |stt| stt.unload_model()).await
}

/// `addPluginListener()` calls this on every platform. Desktop has nothing to
/// register, since it emits app-level events; mobile must not handle it here,
/// so that Tauri forwards it to the native plugin.
#[cfg(desktop)]
#[command]
pub(crate) async fn register_listener() -> Result<()> {
    Ok(())
}

/// Counterpart to [`register_listener`].
#[cfg(desktop)]
#[command]
pub(crate) async fn remove_listener() -> Result<()> {
    Ok(())
}
