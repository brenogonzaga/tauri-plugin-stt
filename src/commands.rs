use tauri::{command, AppHandle, Runtime};

use crate::models::*;
use crate::Result;
use crate::SttExt;

/// Runs `f` on a blocking-safe thread.
///
/// Every command below touches something that can block for a long time:
/// loading a multi-gigabyte Whisper context, opening an audio device,
/// stat-ing model files. Running those directly on an async runtime
/// worker starves the executor, which stalls *every* plugin in the app —
/// not just this one.
async fn blocking<R, T, F>(app: AppHandle<R>, f: F) -> Result<T>
where
    R: Runtime,
    T: Send + 'static,
    F: FnOnce(AppHandle<R>) -> Result<T> + Send + 'static,
{
    tauri::async_runtime::spawn_blocking(move || f(app))
        .await
        .map_err(|e| crate::Error::Recording(format!("task failed: {e}")))?
}

/// Start listening for speech
#[command]
pub(crate) async fn start_listening<R: Runtime>(
    app: AppHandle<R>,
    config: Option<ListenConfig>,
) -> Result<()> {
    let config = config.unwrap_or_default();
    blocking(app, move |app| app.stt().start_listening(config)).await
}

/// Stop listening for speech
#[command]
pub(crate) async fn stop_listening<R: Runtime>(app: AppHandle<R>) -> Result<()> {
    blocking(app, |app| app.stt().stop_listening()).await
}

/// Check if STT is available on this device
#[command]
pub(crate) async fn is_available<R: Runtime>(app: AppHandle<R>) -> Result<AvailabilityResponse> {
    blocking(app, |app| app.stt().is_available()).await
}

/// Get list of supported languages
#[command]
pub(crate) async fn get_supported_languages<R: Runtime>(
    app: AppHandle<R>,
) -> Result<SupportedLanguagesResponse> {
    blocking(app, |app| app.stt().get_supported_languages()).await
}

/// Check permission status
#[command]
pub(crate) async fn check_permission<R: Runtime>(app: AppHandle<R>) -> Result<PermissionResponse> {
    blocking(app, |app| app.stt().check_permission()).await
}

/// Request permissions
#[command]
pub(crate) async fn request_permission<R: Runtime>(
    app: AppHandle<R>,
) -> Result<PermissionResponse> {
    blocking(app, |app| app.stt().request_permission()).await
}

/// Register a listener for plugin events (desktop only).
///
/// Desktop delivers events as app-level `stt://…` / `plugin:stt:…`
/// emissions rather than through the channel, so the channel handed over
/// here is intentionally inert. The command exists because
/// `addPluginListener` invokes it unconditionally; on mobile it is not
/// registered at all, which lets Tauri forward it to the native `Plugin`
/// base class that *does* manage channels.
#[cfg(desktop)]
#[command]
pub(crate) async fn register_listener() -> Result<()> {
    Ok(())
}

/// Remove a previously registered plugin listener (desktop only).
/// Counterpart to [`register_listener`]; see its note for why it is a
/// no-op on desktop.
#[cfg(desktop)]
#[command]
pub(crate) async fn remove_listener() -> Result<()> {
    Ok(())
}

/// List every Whisper model the plugin knows how to install, plus the
/// active selection and the total disk usage of installed models.
///
/// `include_advanced` (default `false`) hides large/oversized models
/// from the default catalogue. The Voice settings page passes `true`
/// behind a "Show advanced models" toggle.
#[command]
pub(crate) async fn list_models<R: Runtime>(
    app: AppHandle<R>,
    include_advanced: Option<bool>,
) -> Result<WhisperModelsResponse> {
    let include_advanced = include_advanced.unwrap_or(false);
    blocking(app, move |app| app.stt().list_models(include_advanced)).await
}

/// Download a Whisper model into the app data directory. Streams
/// progress events on `stt://download-progress`. The first model
/// installed becomes active automatically.
#[command]
pub(crate) async fn install_model<R: Runtime>(app: AppHandle<R>, id: String) -> Result<()> {
    blocking(app, move |app| app.stt().install_model(id)).await
}

/// Delete a previously downloaded Whisper model. Clears the active
/// selection if the removed model was the active one.
#[command]
pub(crate) async fn remove_model<R: Runtime>(app: AppHandle<R>, id: String) -> Result<()> {
    blocking(app, move |app| app.stt().remove_model(id)).await
}

/// Set which installed model `start_listening` should load. Returns
/// `ModelNotInstalled` when the requested model is not on disk.
#[command]
pub(crate) async fn set_active_model<R: Runtime>(app: AppHandle<R>, id: String) -> Result<()> {
    blocking(app, move |app| app.stt().set_active_model(id)).await
}

#[command]
pub(crate) async fn unload_model<R: Runtime>(app: AppHandle<R>) -> Result<()> {
    blocking(app, |app| app.stt().unload_model()).await
}
