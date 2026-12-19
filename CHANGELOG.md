# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.1] - 2026-12-19

### Fixed

- **iOS:** apps that target iOS 13 did not compile.

## [0.3.0] - 2026-12-18

The desktop, iOS and Android implementations were rewritten around one contract: every session ends with one final result or one error, followed by `idle`.

### Changed

- **Breaking: rejected commands carry `{ code, message }`** instead of a plain string. `isSttError()` narrows them. The codes are the ones `onError` uses, on every platform.
- **Breaking: error codes.** `UNKNOWN` became `RECOGNITION_FAILED`, `NONE` and `NOT_LISTENING` are gone, and the model commands got codes of their own. `TIMEOUT` only ever means `maxDuration`.
- **Breaking: `maxAlternatives` counts the alternatives** besides the transcript and defaults to `0`. They now arrive, as `RecognitionResult.alternatives`.
- **Breaking on mobile:** `installModel()`, `removeModel()` and `setActiveModel()` reject with `NOT_AVAILABLE` instead of pretending to succeed.
- **Breaking in Rust:** `SttError` and `SttErrorCode` were replaced by `Error`, and the path helpers other than `get_models_dir` were removed. The minimum Rust version is 1.82, which is what the dependencies needed all along.
- **iOS: a pause in the speech ends the session**, as it always did on Android. `continuous` sessions deliver each sentence as it ends; before, iOS only delivered a final result on `stopListening()` or after Apple's one-minute limit.
- `startListening()` while the previous session is being transcribed waits for it instead of failing or talking over it.
- `removeModel()` cancels a download in progress.
- whisper.cpp logs through the `log` crate instead of writing to stderr.

### Added

- `ListenConfig.includeAudio` (desktop) to leave the recording out of the result.
- macOS: `checkPermission()` and `requestPermission()` report and request the real microphone permission.
- `WhisperModelInfo`, `DownloadProgressEvent` and `StateChangeEvent` describe every field that is sent.

### Fixed

#### Desktop

- Events never reached the page: the subscription failed on a command that only existed on mobile.
- Audio from microphones that do not run at 16 kHz was resampled to the wrong speed and with aliasing, which ruined the transcription.
- Quitting the app with a model loaded could crash it when built with `metal`.
- Silence was transcribed as invented words. It is now `NO_SPEECH`.
- An unplugged microphone left the session hanging. It now ends with `AUDIO_ERROR` and the transcript of what was heard.
- A session that reached the limit of 10 minutes silently dropped the rest. It now ends with `TIMEOUT` and the transcript.
- Recordings longer than 30 seconds lost words at the boundaries of Whisper's window.
- Stopping while the model was still loading left the microphone open, and switching models right after a stop lost the transcript.
- The first installed model was not remembered as the active one, and a removed model stayed in memory.
- A truncated download was installed as a valid model, and failed downloads left their partial file behind. A stalled download now fails after a minute.
- An unknown language, or a language an English-only model does not understand, was passed on to Whisper. It is now `LANGUAGE_NOT_SUPPORTED`.
- Commands no longer block the async runtime.

#### iOS

- `stopListening()` discarded the final transcript and reported an `UNKNOWN` error.
- `continuous` never restarted.
- The words before a short pause were lost on iOS 18, which starts the transcript over.
- Asking for the microphone and for speech recognition at once got the second request denied.
- Unplugging headphones or a phone call dropped the transcript.
- Release builds could fail to link with Xcode 27, which hides `@_cdecl` symbols that are not `public`.

#### Android

- `requestPermission()` never resolved.
- The transcript was lost with recognizers that deliver it as partial results only, as Google's does in some cases. Interim results also include the words it is not sure about yet.
- Starting again right after a session failed while the recognition service was still shutting down.
- The time limit of `maxDuration` fired after the session was over, and started anew with each sentence of a `continuous` session.
- A `continuous` session paused for half a second between sentences.
- Changing the font size or the language of the system, which recreates the activity, broke the session.
- `getSupportedLanguages()` listed hundreds of locales unrelated to the recognizer. It now asks the recognizer.
- `onDevice` was ignored.

## [0.2.1] - 2026-06-30

### Added

- `large-v3-turbo` model now fully documented and exposed in the TypeScript (`WhisperModelInfo.id`) and Rust doc comments, and listed in the README Model Catalogue table.

### Fixed

- `large-v3-turbo` catalogue entry corrected: `required_memory_mb` lowered from 6144 to 3584 MB to reflect its actual footprint (was copy-pasted from `large-v3`), which had been incorrectly blocking installs on 8 GB devices. Display name clarified from `"Turbo"` to `"Large v3 Turbo"`.
- `list_models()` now uses the same 30% memory headroom as `install_model()` when computing `fitsInMemory`.
- `InsufficientMemory` error now reports the headroom-adjusted memory requirement instead of the raw `required_memory_mb`, matching the "with 30% headroom" wording in the message.

## [0.1.0] - 2025-12

### Added

- Initial release of Speech-to-Text plugin for Tauri 2.x
- Cross-platform support (Windows, macOS, Linux, iOS, Android)
- Speech recognition APIs
  - `startListening()` - Begin speech recognition
  - `stopListening()` - End recognition session
  - `isAvailable()` - Check STT availability
  - `getSupportedLanguages()` - List available languages
  - `checkPermission()` - Check microphone/speech permissions
  - `requestPermission()` - Request required permissions
- Real-time transcription with interim results
- Continuous listening mode
- Multi-language support (8+ languages)
- Partial result updates
- TypeScript API with full type definitions
- Comprehensive documentation and examples

### Platform Implementation

#### Desktop (Windows, macOS, Linux)

- **Vosk Integration**: Offline speech recognition using Vosk 0.3
- **Audio Capture**: cpal 0.15 for cross-platform microphone access
- **Real-time Processing**: 16kHz sample rate with continuous audio streaming
- **Model-based Recognition**: Supports multiple languages via Vosk models
- **Requirements**:
  - Vosk model must be downloaded and placed in app data directory
  - Recommended: `vosk-model-small-en-us-0.15` (40 MB)
  - See README for detailed setup instructions
- **Features**:
  - Partial and final results
  - Alternative transcriptions support
  - Model caching for performance
  - Graceful error handling with clear setup instructions

#### iOS

- SFSpeechRecognizer framework
- On-device and server-based recognition
- Real-time partial results
- Native permission handling

#### Android

- SpeechRecognizer API
- Supports multiple recognition services
- Continuous recognition mode
- Runtime permission handling

### Supported Languages

- English (US, UK)
- Portuguese (Brazil)
- Spanish (Spain)
- French (France)
- German (Germany)
- Japanese (Japan)
- Chinese (Simplified)
- More languages available based on platform

### Configuration Options

- `language`: Target recognition language (BCP-47 format)
- `continuous`: Enable continuous listening mode
- `interimResults`: Receive partial transcription updates
- `maxAlternatives`: Number of alternative transcriptions

### Requirements

- Tauri: 2.9+
- Rust: 1.77+
- Android SDK: 24+ (Android 7.0+)
- iOS: 14.0+

### Known Limitations

- Desktop STT requires additional platform-specific implementation
- Some languages may not be available on all platforms
- Network connection may be required for cloud-based recognition
