use serde::{Deserialize, Serialize};

/// Language code for speech recognition (e.g., "en-US", "pt-BR", "ja-JP")
pub type LanguageCode = String;

/// Configuration for starting speech recognition
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ListenConfig {
    /// Language of the speech (e.g. "en-US", "pt-BR"). When omitted, desktop
    /// detects it and mobile uses the device language.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<LanguageCode>,

    /// Whether to return interim (partial) results (mobile only)
    #[serde(default, rename = "interimResults")]
    pub interim_results: bool,

    /// Whether to keep listening after a final result (mobile only)
    #[serde(default)]
    pub continuous: bool,

    /// Maximum duration to listen in milliseconds (0 = no limit)
    #[serde(default, rename = "maxDuration")]
    pub max_duration: u32,

    /// How many `alternatives` to return with a final result (mobile only)
    #[serde(default, rename = "maxAlternatives")]
    pub max_alternatives: u32,

    /// Prefer on-device recognition, which works offline but may be less
    /// accurate. Ignored on desktop — Whisper is always on-device.
    #[serde(default, rename = "onDevice")]
    pub on_device: bool,

    /// Whether the result event should carry the captured utterance as
    /// base64 WAV (desktop only). Defaults to `true` for backwards
    /// compatibility; turn it off for long captures, where the payload
    /// reaches tens of megabytes on a single IPC message.
    #[serde(default = "default_true", rename = "includeAudio")]
    pub include_audio: bool,
}

fn default_true() -> bool {
    true
}

impl Default for ListenConfig {
    fn default() -> Self {
        Self {
            language: None,
            interim_results: false,
            continuous: false,
            max_duration: 0,
            max_alternatives: 0,
            on_device: false,
            include_audio: true,
        }
    }
}

/// Recognition state
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[derive(Default)]
pub enum RecognitionState {
    /// Not currently listening
    #[default]
    Idle,
    /// Actively listening for speech
    Listening,
    /// Processing audio (may briefly occur between utterances)
    Processing,
}

/// A speech recognition result
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RecognitionResult {
    /// The recognized text
    pub transcript: String,

    /// Whether this is a final result (vs interim/partial)
    pub is_final: bool,

    /// Confidence score (0.0 to 1.0), if available
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f32>,

    /// Other ways the utterance may be understood, likeliest first. Filled
    /// on mobile when `max_alternatives` asks for them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub alternatives: Vec<String>,

    /// Base64-encoded WAV audio of the utterance that produced this
    /// result (desktop only). `None` on mobile / when unavailable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_data: Option<String>,
}

/// Current status of speech recognition
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RecognitionStatus {
    /// Current state
    pub state: RecognitionState,

    /// Whether STT is available on this device
    pub is_available: bool,

    /// Current language being used
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<LanguageCode>,
}

/// Supported language information
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SupportedLanguage {
    /// Language code (e.g., "en-US")
    pub code: LanguageCode,

    /// Human-readable name (e.g., "English (United States)")
    pub name: String,

    /// Whether the model for this language is installed locally (desktop only)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub installed: Option<bool>,
}

/// Permission status
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PermissionStatus {
    /// Permission has been granted
    Granted,
    /// Permission has been denied
    Denied,
    /// Permission hasn't been requested yet
    Unknown,
}

/// Response for permission check
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PermissionResponse {
    /// Microphone permission status
    pub microphone: PermissionStatus,

    /// Speech recognition permission status (iOS/macOS specific)
    pub speech_recognition: PermissionStatus,
}

/// Response for availability check
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AvailabilityResponse {
    /// Whether STT is available
    pub available: bool,

    /// Reason if not available
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// Response for supported languages
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SupportedLanguagesResponse {
    /// List of supported languages
    pub languages: Vec<SupportedLanguage>,
}

/// Stage of a model download
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DownloadStatus {
    #[default]
    Downloading,
    Complete,
    Error,
}

/// Payload of the `download-progress` event (desktop only)
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DownloadProgress {
    pub status: DownloadStatus,

    /// Catalogue id, e.g. `tiny.en`
    pub model_id: String,

    /// File name, e.g. `ggml-tiny.en.bin`
    pub model: String,

    /// 0–100; absent when the download failed
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub progress: Option<u8>,

    /// Bytes received so far
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub downloaded: Option<u64>,

    /// Bytes expected, when the server says so
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total: Option<u64>,

    /// Why the download failed
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
}

#[cfg(desktop)]
impl DownloadProgress {
    pub(crate) fn at(progress: u8) -> Self {
        Self {
            progress: Some(progress),
            ..Default::default()
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WhisperModelInfo {
    /// Stable identifier (`tiny`, `tiny.en`, `base`, `base.en`,
    /// `small`, `small.en`, `medium`, `medium.en`, `large-v3-turbo`,
    /// `large-v3`).
    pub id: String,
    /// Human-readable name shown in the model manager.
    pub display_name: String,
    /// Approximate on-disk size in megabytes — used for confirmation
    /// dialogs ("Download 142 MB?") and for the disk-usage summary.
    pub size_mb: u32,
    /// Approximate working-set memory in megabytes (whisper.cpp's
    /// published "required memory" — covers RAM on CPU, VRAM on GPU).
    /// Drives the "your device has only X MB" gate so we never let
    /// a user download a model their machine can't actually run.
    pub required_memory_mb: u32,
    /// Whether the binary is currently present in `app_data_dir`.
    pub installed: bool,
    /// Whether this model is the one `start_listening` will load.
    pub active: bool,
    /// Marks the suggested default for first-time users. Exactly one
    /// model in the catalogue carries this flag.
    pub recommended: bool,
    /// Short qualitative label for the speed ↔ accuracy trade-off,
    /// e.g. `"fastest"`, `"balanced"`, `"most accurate"`. Lets the UI
    /// stay in sync with the catalogue without owning copy.
    pub tier: String,
    /// `Some("en")` for English-optimised variants (`*.en`), `None`
    /// for the multilingual default models. The frontend prefers an
    /// `.en` variant when the course's declared language is English.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    /// `false` when the local machine doesn't have enough RAM/VRAM to
    /// load this model. Drives the install button's disabled state and
    /// the "Not enough memory" hint in the UI.
    pub fits_in_memory: bool,
    /// Power-user model (currently the `large` family). Hidden from
    /// the default catalogue listing — surfaces only when the caller
    /// explicitly asks for advanced models.
    pub advanced: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WhisperModelsResponse {
    /// Catalogue ordered from smallest to largest.
    pub models: Vec<WhisperModelInfo>,
    /// Currently active model id (`None` if none installed yet).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active: Option<String>,
    /// Total bytes occupied by every installed model. Drives the
    /// "Disk usage" line in the settings page.
    pub total_disk_bytes: u64,
    /// Total physical RAM (in MB) the host machine reports. The UI
    /// shows this next to each model's `requiredMemoryMb` so the user
    /// understands *why* a model is greyed out.
    pub system_memory_mb: u32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_listen_config_defaults() {
        let config: ListenConfig = serde_json::from_str("{}").unwrap();
        assert!(config.language.is_none());
        assert!(!config.interim_results);
        assert!(!config.continuous);
        assert_eq!(config.max_duration, 0);
    }

    #[test]
    fn test_listen_config_full() {
        let json = r#"{
            "language": "pt-BR",
            "interimResults": true,
            "continuous": true,
            "maxDuration": 30
        }"#;
        let config: ListenConfig = serde_json::from_str(json).unwrap();
        assert_eq!(config.language, Some("pt-BR".to_string()));
        assert!(config.interim_results);
        assert!(config.continuous);
        assert_eq!(config.max_duration, 30);
    }

    #[test]
    fn test_recognition_state_serialization() {
        assert_eq!(
            serde_json::to_string(&RecognitionState::Idle).unwrap(),
            "\"idle\""
        );
        assert_eq!(
            serde_json::to_string(&RecognitionState::Listening).unwrap(),
            "\"listening\""
        );
        assert_eq!(
            serde_json::to_string(&RecognitionState::Processing).unwrap(),
            "\"processing\""
        );
    }

    #[test]
    fn test_recognition_result() {
        let result = RecognitionResult {
            transcript: "Hello world".to_string(),
            is_final: true,
            confidence: Some(0.95),
            alternatives: Vec::new(),
            audio_data: None,
        };
        let json = serde_json::to_string(&result).unwrap();
        assert!(json.contains("\"transcript\":\"Hello world\""));
        assert!(json.contains("\"isFinal\":true"));
        assert!(json.contains("\"confidence\":0.95"));
    }

    #[test]
    fn test_permission_status_serialization() {
        assert_eq!(
            serde_json::to_string(&PermissionStatus::Granted).unwrap(),
            "\"granted\""
        );
        assert_eq!(
            serde_json::to_string(&PermissionStatus::Denied).unwrap(),
            "\"denied\""
        );
        assert_eq!(
            serde_json::to_string(&PermissionStatus::Unknown).unwrap(),
            "\"unknown\""
        );
    }
}
