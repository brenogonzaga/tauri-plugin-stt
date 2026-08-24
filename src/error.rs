use serde::{ser::SerializeStruct, ser::Serializer, Serialize};
#[cfg(mobile)]
use tauri::plugin::mobile::PluginInvokeError;

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Io(#[from] std::io::Error),

    #[cfg(mobile)]
    #[error(transparent)]
    PluginInvoke(#[from] PluginInvokeError),

    #[error("STT not available: {0}")]
    NotAvailable(String),

    #[error("No Whisper model installed: {0}")]
    ModelNotInstalled(String),

    #[error("Unknown Whisper model: {0}")]
    UnknownModel(String),

    #[error("Insufficient memory: {0}")]
    InsufficientMemory(String),

    #[error("Permission denied: {0}")]
    PermissionDenied(String),

    #[error("Recognition failed: {0}")]
    RecognitionFailed(String),

    #[error("Recording error: {0}")]
    Recording(String),

    #[error("Configuration error: {0}")]
    ConfigError(String),
}

impl Error {
    /// Stable machine-readable tag, mirroring [`crate::SttErrorCode`] so a
    /// rejected command can be branched on the same way an error *event*
    /// can. Without this every rejection reaches the frontend as prose and
    /// `ModelNotInstalled` — the one case the README asks callers to
    /// handle — is only reachable by matching on message text.
    pub fn code(&self) -> &'static str {
        match self {
            Self::Io(_) => "IO_ERROR",
            #[cfg(mobile)]
            Self::PluginInvoke(_) => "PLUGIN_INVOKE_ERROR",
            Self::NotAvailable(_) => "NOT_AVAILABLE",
            Self::ModelNotInstalled(_) => "MODEL_NOT_INSTALLED",
            Self::UnknownModel(_) => "UNKNOWN_MODEL",
            Self::InsufficientMemory(_) => "INSUFFICIENT_MEMORY",
            Self::PermissionDenied(_) => "PERMISSION_DENIED",
            Self::RecognitionFailed(_) => "RECOGNITION_FAILED",
            Self::Recording(_) => "AUDIO_ERROR",
            Self::ConfigError(_) => "CONFIG_ERROR",
        }
    }
}

impl Serialize for Error {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut state = serializer.serialize_struct("SttError", 2)?;
        state.serialize_field("code", self.code())?;
        state.serialize_field("message", &self.to_string())?;
        state.end()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serializes_code_and_message() {
        let err = Error::ModelNotInstalled("install one first".into());
        let json = serde_json::to_value(&err).unwrap();
        assert_eq!(json["code"], "MODEL_NOT_INSTALLED");
        assert_eq!(
            json["message"],
            "No Whisper model installed: install one first"
        );
    }

    #[test]
    fn every_variant_has_a_distinct_code() {
        let codes = [
            Error::NotAvailable(String::new()).code(),
            Error::ModelNotInstalled(String::new()).code(),
            Error::UnknownModel(String::new()).code(),
            Error::InsufficientMemory(String::new()).code(),
            Error::PermissionDenied(String::new()).code(),
            Error::RecognitionFailed(String::new()).code(),
            Error::Recording(String::new()).code(),
            Error::ConfigError(String::new()).code(),
        ];
        let unique: std::collections::HashSet<_> = codes.iter().collect();
        assert_eq!(
            unique.len(),
            codes.len(),
            "codes must be distinct: {codes:?}"
        );
    }
}
