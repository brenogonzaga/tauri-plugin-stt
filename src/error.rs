use serde::{ser::SerializeStruct, ser::Serializer, Serialize};

pub type Result<T> = std::result::Result<T, Error>;

/// Everything that can go wrong, whether it rejects a command or arrives as
/// an `error` event.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Io(#[from] std::io::Error),

    #[error("Speech recognition is not available: {0}")]
    NotAvailable(String),

    #[error("No Whisper model installed: {0}")]
    ModelNotInstalled(String),

    #[error("Unknown Whisper model: {0}")]
    UnknownModel(String),

    #[error("Insufficient memory: {0}")]
    InsufficientMemory(String),

    #[error("Permission denied: {0}")]
    PermissionDenied(String),

    #[error("Language not supported: {0}")]
    LanguageNotSupported(String),

    #[error("Already listening")]
    AlreadyListening,

    #[error("Busy: {0}")]
    Busy(String),

    #[error("Network error: {0}")]
    Network(String),

    #[error("Cancelled: {0}")]
    Cancelled(String),

    #[error("Audio error: {0}")]
    Audio(String),

    #[error("Time limit reached: {0}")]
    Timeout(String),

    #[error("No speech detected")]
    NoSpeech,

    #[error("Recognition failed: {0}")]
    RecognitionFailed(String),

    #[error("Configuration error: {0}")]
    Config(String),

    #[cfg(mobile)]
    #[error(transparent)]
    PluginInvoke(#[from] tauri::plugin::mobile::PluginInvokeError),
}

impl Error {
    /// Stable, machine-readable tag for this error.
    ///
    /// Callers match on this instead of the message text, which is free to
    /// change (and to be translated) without breaking them.
    pub fn code(&self) -> &str {
        match self {
            Self::Io(_) => "IO_ERROR",
            Self::NotAvailable(_) => "NOT_AVAILABLE",
            Self::ModelNotInstalled(_) => "MODEL_NOT_INSTALLED",
            Self::UnknownModel(_) => "UNKNOWN_MODEL",
            Self::InsufficientMemory(_) => "INSUFFICIENT_MEMORY",
            Self::PermissionDenied(_) => "PERMISSION_DENIED",
            Self::LanguageNotSupported(_) => "LANGUAGE_NOT_SUPPORTED",
            Self::AlreadyListening => "ALREADY_LISTENING",
            Self::Busy(_) => "BUSY",
            Self::Network(_) => "NETWORK_ERROR",
            Self::Cancelled(_) => "CANCELLED",
            Self::Audio(_) => "AUDIO_ERROR",
            Self::Timeout(_) => "TIMEOUT",
            Self::NoSpeech => "NO_SPEECH",
            Self::RecognitionFailed(_) => "RECOGNITION_FAILED",
            Self::Config(_) => "CONFIG_ERROR",
            // The native plugin rejects with the same vocabulary; passing its
            // code through is what makes one `catch` work on every platform.
            #[cfg(mobile)]
            Self::PluginInvoke(inner) => native_code(inner).unwrap_or("PLUGIN_ERROR"),
        }
    }

    /// Human-readable half of the serialized error.
    fn message(&self) -> String {
        match self {
            #[cfg(mobile)]
            Self::PluginInvoke(tauri::plugin::mobile::PluginInvokeError::InvokeRejected(
                response,
            )) => response.message.clone().unwrap_or_else(|| self.to_string()),
            _ => self.to_string(),
        }
    }
}

/// The `code` the Kotlin/Swift side attached to its rejection, if any.
#[cfg(mobile)]
fn native_code(error: &tauri::plugin::mobile::PluginInvokeError) -> Option<&str> {
    match error {
        tauri::plugin::mobile::PluginInvokeError::InvokeRejected(response) => {
            response.code.as_deref()
        }
        _ => None,
    }
}

impl Serialize for Error {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut state = serializer.serialize_struct("SttError", 2)?;
        state.serialize_field("code", self.code())?;
        state.serialize_field("message", &self.message())?;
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
        let variants = [
            Error::Io(std::io::Error::other("x")),
            Error::NotAvailable(String::new()),
            Error::ModelNotInstalled(String::new()),
            Error::UnknownModel(String::new()),
            Error::InsufficientMemory(String::new()),
            Error::PermissionDenied(String::new()),
            Error::LanguageNotSupported(String::new()),
            Error::AlreadyListening,
            Error::Busy(String::new()),
            Error::Network(String::new()),
            Error::Cancelled(String::new()),
            Error::Audio(String::new()),
            Error::Timeout(String::new()),
            Error::NoSpeech,
            Error::RecognitionFailed(String::new()),
            Error::Config(String::new()),
        ];
        let codes: Vec<&str> = variants.iter().map(|error| error.code()).collect();
        let unique: std::collections::HashSet<_> = codes.iter().collect();
        assert_eq!(
            unique.len(),
            codes.len(),
            "duplicate error code in {codes:?}"
        );
    }
}
