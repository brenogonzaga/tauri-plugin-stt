# Tauri Plugin STT (Speech-to-Text)

[![Crates.io](https://img.shields.io/crates/v/tauri-plugin-stt?style=flat-square&color=blue&logo=rust)](https://crates.io/crates/tauri-plugin-stt)
[![npm](https://img.shields.io/npm/v/tauri-plugin-stt-api?style=flat-square&color=red&logo=npm)](https://www.npmjs.com/package/tauri-plugin-stt-api)
[![Documentation](https://img.shields.io/docsrs/tauri-plugin-stt?style=flat-square&logo=docs.rs)](https://docs.rs/tauri-plugin-stt)
[![Tauri 2.0](https://img.shields.io/badge/Tauri-2.x-24C8D8?style=flat-square&logo=tauri&logoColor=white)](https://tauri.app)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=flat-square)](./LICENSE)

Cross-platform speech recognition plugin for Tauri 2.x. Runs offline with statically-built [whisper.cpp](https://github.com/ggerganov/whisper.cpp) on desktop (macOS, Windows, Linux) and native OS speech engines on mobile (iOS `SFSpeechRecognizer` & Android `SpeechRecognizer`).

---

## 📑 Table of Contents

- [Features](#-features)
- [Platform Matrix](#-platform-matrix)
- [Whisper Model Catalogue](#-whisper-model-catalogue)
- [Installation](#-installation)
- [Setup](#-setup)
- [Usage](#-usage)
- [API Reference](#-api-reference)
- [Troubleshooting](#-troubleshooting)
- [Used By](#-used-by)
- [License](#-license)

---

## ✨ Features

- 🔒 **Offline inference (Desktop)**: transcription runs entirely on-device with GGML Whisper models. The network is used only to download a model the first time.
- 🌐 **99+ Languages**: Multilingual speech recognition in a single model file.
- 📦 **Static Whisper Build**: Statically compiled `whisper.cpp` with no runtime `.so` / `.dylib` dependencies.
- 🚀 **Hardware Acceleration**: Optional Metal (macOS), CUDA (NVIDIA), or Vulkan backends.
- 🗂️ **Model Management**: Download, switch, and delete models directly from the frontend.
- 🎙️ **Native Mobile Engines**: Instant on-device transcription on iOS and Android.

---

## 📊 Platform Matrix

| Platform | Recognition Engine | Model Architecture | Hardware Acceleration |
| :--- | :--- | :--- | :---: |
| **macOS** | whisper.cpp (`whisper-rs`) | GGML Models | Metal (GPU) |
| **Windows** | whisper.cpp (`whisper-rs`) | GGML Models | CUDA / Vulkan / CPU |
| **Linux** | whisper.cpp (`whisper-rs`) | GGML Models | Vulkan / CUDA / CPU |
| **iOS** | `SFSpeechRecognizer` | OS Engine | Apple Neural Engine |
| **Android** | `SpeechRecognizer` | OS Engine | Native DSP |

---

## 🧠 Whisper Model Catalogue

| Model ID | Size | RAM Required | Best For |
| :--- | :---: | :---: | :--- |
| `tiny` / `tiny.en` | ~75 MB | ~390 MB | Fastest speed, command recognition |
| `base` / `base.en` | ~142 MB | ~500 MB | Balanced speed & accuracy *(Default)* |
| `small` / `small.en` | ~466 MB | ~1.0 GB | High accuracy, voice notes |
| `medium` / `medium.en` | ~1.5 GB | ~2.6 GB | Very high accuracy, accents |
| `large-v3-turbo` | ~1.6 GB | ~2.8 GB | Fast & highly accurate multilingual |
| `large-v3` | ~3.0 GB | ~4.5 GB | Maximum accuracy |

---

## 📦 Installation

```toml
# src-tauri/Cargo.toml
[dependencies]
tauri-plugin-stt = "0.2.2"

# Optional GPU acceleration:
# tauri-plugin-stt = { version = "0.2.2", features = ["metal"] }  # macOS Metal
# tauri-plugin-stt = { version = "0.2.2", features = ["cuda"] }   # NVIDIA CUDA
# tauri-plugin-stt = { version = "0.2.2", features = ["vulkan"] } # Cross-vendor Vulkan
```

```bash
# JavaScript / TypeScript
npm install tauri-plugin-stt-api
# or: pnpm add / yarn add / bun add tauri-plugin-stt-api
```

---

## ⚙️ Setup

### 1. Register Plugin in Rust

```rust
fn main() {
    tauri::Builder::default()
        .plugin(tauri_plugin_stt::init())
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
```

### 2. Configure Capabilities

Add the plugin permission to `src-tauri/capabilities/default.json`:

```json
{
  "permissions": [
    "core:default",
    "stt:default"
  ]
}
```

### 3. iOS Setup (Info.plist)

Add permissions to `src-tauri/Info.plist` (or under `bundle.iOS.infoPlist` in `tauri.conf.json`):

```xml
<key>NSMicrophoneUsageDescription</key>
<string>This app requires microphone access for speech recognition.</string>
<key>NSSpeechRecognitionUsageDescription</key>
<string>This app uses speech recognition to transcribe voice.</string>
```

> [!NOTE]
> Android permissions and intents are merged automatically by the plugin during build.

---

## 💻 Usage

```typescript
import {
  startListening,
  stopListening,
  onResult,
  listModels,
  installModel,
  setActiveModel,
} from "tauri-plugin-stt-api";

// 1. On Desktop: Ensure a Whisper model is installed
const { models, active } = await listModels();
if (!active) {
  await installModel("base");
  await setActiveModel("base");
}

// 2. Listen for transcription results
const unlisten = await onResult((result) => {
  console.log("Transcript:", result.transcript);
});

// 3. Start recording (Push-to-Talk)
await startListening({ language: "en" });

// 4. Stop recording and run inference pass
await stopListening();
```

---

## 📚 API Reference

| Function | Parameters | Return Type | Description |
| :--- | :--- | :--- | :--- |
| `startListening(config?)` | `ListenConfig?` | `Promise<void>` | Starts recording speech session. |
| `stopListening()` | *none* | `Promise<void>` | Stops recording and runs transcription. |
| `isAvailable()` | *none* | `Promise<AvailabilityResponse>` | Checks if STT engine/model is ready. |
| `getSupportedLanguages()` | *none* | `Promise<SupportedLanguagesResponse>` | Returns list of supported language locales. |
| `checkPermission()` / `requestPermission()` | *none* | `Promise<PermissionResponse>` | Checks/requests microphone & speech permissions. |
| `listModels(advanced?)` | `boolean?` | `Promise<WhisperModelsResponse>` | Lists available Whisper models (*Desktop only*). |
| `installModel(id)` | `string` | `Promise<void>` | Downloads model from HuggingFace. |
| `removeModel(id)` | `string` | `Promise<void>` | Deletes model from disk. |
| `setActiveModel(id)` | `string` | `Promise<void>` | Sets active Whisper model. |
| `unloadModel()` | *none* | `Promise<void>` | Releases Whisper context from RAM. |
| `onResult(handler)` | `Function` | `Promise<UnlistenFn>` | Subscribes to transcription results. |
| `onStateChange(handler)` | `Function` | `Promise<UnlistenFn>` | Subscribes to `idle` / `listening` / `processing` transitions. |
| `onDownloadProgress(handler)`| `Function`| `Promise<UnlistenFn>` | Subscribes to model download progress. |
| `onError(handler)` | `Function` | `Promise<UnlistenFn>` | Subscribes to STT errors. |
| `isSttError(value)` | `unknown` | `value is SttError` | Type guard for a rejected command (see below). |

### `ListenConfig`

| Field | Type | Default | Platforms | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `language` | `string` | device locale | all | Desktop uses only the language part (`pt-BR` → `pt`). |
| `maxDuration` | `number` | `0` (no limit) | all | Milliseconds; emits a `TIMEOUT` error when reached. |
| `interimResults` | `boolean` | `false` | **mobile only** | Whisper is not a streaming recognizer. |
| `continuous` | `boolean` | `false` | **mobile only** | Same reason as `interimResults`. |
| `maxAlternatives` | `number` | `5` | **mobile only** | Desktop always returns the single best transcript. |
| `onDevice` | `boolean` | `false` | **mobile only** | Desktop is always on-device. |
| `includeAudio` | `boolean` | `true` | **desktop only** | Ships the captured WAV as base64 on `RecognitionResult.audioData`. Turn it off for long captures — 10 minutes is roughly 26 MB on one IPC message. |

> [!NOTE]
> Fields marked *mobile only* are accepted everywhere and ignored where unsupported, so a single call site works on every platform.

### Error handling

Rejected commands carry a machine-readable `code` alongside the message, so
you never have to match on message text:

```typescript
import { startListening, isSttError } from "tauri-plugin-stt-api";

try {
  await startListening({ language: "pt-BR" });
} catch (err) {
  if (isSttError(err) && err.code === "MODEL_NOT_INSTALLED") {
    showModelManager();
  } else {
    throw err;
  }
}
```

| Code | Raised by |
| :--- | :--- |
| `MODEL_NOT_INSTALLED` | `startListening()` / `setActiveModel()` with no model on disk |
| `UNKNOWN_MODEL` | any model command with an id outside the catalogue |
| `INSUFFICIENT_MEMORY` | `installModel()` when the host lacks RAM (with 30 % headroom) |
| `NOT_AVAILABLE` | model management called on mobile |
| `AUDIO_ERROR` | microphone or recording failure |
| `PERMISSION_DENIED` | microphone access refused |

The same vocabulary is used by `onError` events, which additionally emit
`NO_SPEECH`, `TIMEOUT`, `NETWORK_ERROR`, `BUSY` and `CANCELLED`.

---

## 🛠️ Troubleshooting

- **Desktop `MODEL_NOT_INSTALLED`**: install and activate a model (e.g. `base`) before `startListening()`.
- **Push-to-Talk Design**: Whisper is optimized for batched audio processing; inference runs on `stopListening()`.
- **Mobile Differences**: `listModels()` returns an empty list on mobile because the OS speech recognizer is used directly; `installModel()` / `removeModel()` / `setActiveModel()` reject with `NOT_AVAILABLE` there.
- **Android: `requestPermission()` must be called before `startListening()`** — `startListening()` rejects rather than prompting, so the permission dialog is always tied to a deliberate user action.
- **Android: empty language list** — the plugin asks the installed recognition service which locales it supports. If the service does not answer within 2 s it falls back to the device locale; installing/updating the Google app usually fixes it.
- **Large payloads on long recordings** — pass `includeAudio: false` to `startListening()` when you do not need playback; the base64 WAV dominates the IPC payload.
- **Capture caps at 10 minutes** — a session that reaches the limit stops itself and emits a `TIMEOUT` error rather than silently dropping the rest.

---

## 🌍 Used By

See [USED_BY.md](./USED_BY.md) for projects and organizations using this plugin in production.

---

## 📄 License

MIT © [Breno Gonzaga](https://github.com/brenogonzaga)
