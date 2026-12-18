import Foundation

/// The permission and error strings the plugin puts on the wire.
///
/// Every platform has to agree on this vocabulary: Rust deserialises
/// `PermissionResponse` into an enum that accepts exactly three values,
/// and the TypeScript union enumerates the error codes. Emitting anything
/// outside these sets breaks deserialisation on one side or silently
/// widens a type on the other, so the values live in one place and are
/// asserted by tests.
public enum SpeechVocabulary {

    // MARK: - Permission status

    public enum PermissionStatus: String, CaseIterable, Equatable {
        case granted
        case denied
        case unknown
    }

    /// Maps `AVAudioSession.RecordPermission.rawValue`.
    ///
    /// Taken as a raw value rather than the enum so this stays free of
    /// AVFoundation and testable on any platform.
    public static func microphoneStatus(recordPermissionRawValue raw: UInt) -> PermissionStatus {
        switch raw {
        case AVRecordPermission.granted: return .granted
        case AVRecordPermission.denied: return .denied
        default: return .unknown
        }
    }

    /// Maps `SFSpeechRecognizerAuthorizationStatus.rawValue`.
    ///
    /// `restricted` collapses onto `denied`: from the caller's point of
    /// view both mean "recognition will not run and the user cannot fix
    /// it from inside the app".
    public static func speechStatus(authorizationRawValue raw: Int) -> PermissionStatus {
        switch raw {
        case SFAuthorization.authorized: return .granted
        case SFAuthorization.denied, SFAuthorization.restricted: return .denied
        default: return .unknown
        }
    }

    // MARK: - Error codes

    public enum ErrorCode: String, CaseIterable, Equatable {
        case alreadyListening = "ALREADY_LISTENING"
        case audioError = "AUDIO_ERROR"
        case cancelled = "CANCELLED"
        case languageNotSupported = "LANGUAGE_NOT_SUPPORTED"
        case networkError = "NETWORK_ERROR"
        case noSpeech = "NO_SPEECH"
        case notAvailable = "NOT_AVAILABLE"
        case permissionDenied = "PERMISSION_DENIED"
        case recognitionFailed = "RECOGNITION_FAILED"
        case speechPermissionDenied = "SPEECH_PERMISSION_DENIED"
        case timeout = "TIMEOUT"
    }

    /// What an error of the recognition task means to the caller.
    ///
    /// Only the `kLSRErrorDomain` codes are documented, next to
    /// `SFSpeechRecognitionTask.error`.
    public static func errorCode(for error: NSError) -> ErrorCode {
        switch (error.domain, error.code) {
        case ("kAFAssistantErrorDomain", 1110): return .noSpeech
        case ("kAFAssistantErrorDomain", 1700): return .speechPermissionDenied
        case ("kLSRErrorDomain", 102): return .languageNotSupported
        case ("kLSRErrorDomain", 201), ("kLSRErrorDomain", 300): return .notAvailable
        case ("kLSRErrorDomain", 301): return .cancelled
        case (NSURLErrorDomain, _): return .networkError
        default: return .recognitionFailed
        }
    }

    // MARK: - Raw framework values

    /// `AVAudioSession.RecordPermission` raw values, mirrored so the core
    /// stays importable without AVFoundation.
    public enum AVRecordPermission {
        public static let undetermined: UInt = 1_970_168_948
        public static let denied: UInt = 1_684_368_495
        public static let granted: UInt = 1_735_552_628
    }

    /// `SFSpeechRecognizerAuthorizationStatus` raw values.
    public enum SFAuthorization {
        public static let notDetermined: Int = 0
        public static let denied: Int = 1
        public static let restricted: Int = 2
        public static let authorized: Int = 3
    }
}
