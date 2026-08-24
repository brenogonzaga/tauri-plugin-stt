use serde::de::DeserializeOwned;
use tauri::{
    plugin::{PluginApi, PluginHandle},
    AppHandle, Runtime,
};

use crate::models::*;

#[cfg(target_os = "ios")]
tauri::ios_plugin_binding!(init_plugin_stt);

/// Initializes the Kotlin or Swift plugin classes
pub fn init<R: Runtime, C: DeserializeOwned>(
    _app: &AppHandle<R>,
    api: PluginApi<R, C>,
) -> crate::Result<Stt<R>> {
    #[cfg(target_os = "android")]
    let handle = api.register_android_plugin("com.stt", "SttPlugin")?;
    #[cfg(target_os = "ios")]
    let handle = api.register_ios_plugin(init_plugin_stt)?;
    Ok(Stt(handle))
}

/// Access to the STT APIs.
pub struct Stt<R: Runtime>(PluginHandle<R>);

impl<R: Runtime> Stt<R> {
    /// Start listening for speech
    pub fn start_listening(&self, config: ListenConfig) -> crate::Result<()> {
        self.0
            .run_mobile_plugin("startListening", config)
            .map_err(Into::into)
    }

    /// Stop listening for speech
    pub fn stop_listening(&self) -> crate::Result<()> {
        self.0
            .run_mobile_plugin::<()>("stopListening", ())
            .map_err(Into::into)
    }

    /// Check if STT is available
    pub fn is_available(&self) -> crate::Result<AvailabilityResponse> {
        self.0
            .run_mobile_plugin("isAvailable", ())
            .map_err(Into::into)
    }

    /// Get supported languages
    pub fn get_supported_languages(&self) -> crate::Result<SupportedLanguagesResponse> {
        self.0
            .run_mobile_plugin("getSupportedLanguages", ())
            .map_err(Into::into)
    }

    /// Check permission status
    pub fn check_permission(&self) -> crate::Result<PermissionResponse> {
        self.0
            .run_mobile_plugin("checkPermission", ())
            .map_err(Into::into)
    }

    /// Request permissions
    pub fn request_permission(&self) -> crate::Result<PermissionResponse> {
        self.0
            .run_mobile_plugin("requestPermission", ())
            .map_err(Into::into)
    }

    /// Empty by design: mobile transcribes with the OS speech engine, so
    /// there is no Whisper catalogue to manage. Kept non-failing because
    /// the UI lists models on every platform to decide what to render.
    pub fn list_models(&self, _include_advanced: bool) -> crate::Result<WhisperModelsResponse> {
        Ok(WhisperModelsResponse {
            models: Vec::new(),
            active: None,
            total_disk_bytes: 0,
            system_memory_mb: 0,
        })
    }

    pub fn install_model(&self, _id: String) -> crate::Result<()> {
        Err(unsupported())
    }

    pub fn remove_model(&self, _id: String) -> crate::Result<()> {
        Err(unsupported())
    }

    pub fn set_active_model(&self, _id: String) -> crate::Result<()> {
        Err(unsupported())
    }

    /// Idempotent no-op: there is no Whisper context resident on mobile,
    /// so "release it" is already true.
    pub fn unload_model(&self) -> crate::Result<()> {
        Ok(())
    }
}

/// Model management is desktop-only. Rejecting explicitly beats returning
/// `Ok(())`: shared frontend code would otherwise believe a download
/// succeeded and gate the recording UI on a model that will never exist.
fn unsupported() -> crate::Error {
    crate::Error::NotAvailable(
        "Whisper model management is desktop-only; mobile uses the built-in OS speech engine"
            .into(),
    )
}
