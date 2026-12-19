# Tauri Plugin STT (Speech-to-Text)

[![CI](https://img.shields.io/github/actions/workflow/status/brenogonzaga/tauri-plugin-stt/ci.yml?branch=main&style=flat-square&logo=github&label=CI)](https://github.com/brenogonzaga/tauri-plugin-stt/actions/workflows/ci.yml)
[![Crates.io](https://img.shields.io/crates/v/tauri-plugin-stt?style=flat-square&color=blue&logo=rust)](https://crates.io/crates/tauri-plugin-stt)
[![npm](https://img.shields.io/npm/v/tauri-plugin-stt-api?style=flat-square&color=red&logo=npm)](https://www.npmjs.com/package/tauri-plugin-stt-api)
[![Documentation](https://img.shields.io/docsrs/tauri-plugin-stt?style=flat-square&logo=docs.rs)](https://docs.rs/tauri-plugin-stt)
[![Tauri 2.0](https://img.shields.io/badge/Tauri-2.x-24C8D8?style=flat-square&logo=tauri&logoColor=white)](https://tauri.app)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=flat-square)](./LICENSE)

Speech recognition plugin for Tauri 2.x. Desktop runs [whisper.cpp](https://github.com/ggml-org/whisper.cpp), statically linked and offline; iOS and Android use the recognizer of the system, through one API.

---

## 📑 Table of Contents

- [Features](#-features)
- [Installation](#-installation)
- [Setup](#-setup)
- [Usage](#-usage)
- [API Reference](#-api-reference)
- [Events](#-events)
- [Error Handling](#-error-handling)
- [Whisper Model Catalogue](#-whisper-model-catalogue)
- [Feature Support Matrix](#-feature-support-matrix)
- [Troubleshooting](#-troubleshooting)
- [Used By](#-used-by)
- [License](#-license)

---

## ✨ Features

- 🔒 **Offline on Desktop**: transcription never leaves the machine. The network is used once, to download a model.
- 🌐 **99 Languages** in a single Whisper model, with automatic detection.
- 📦 **No Runtime Dependencies**: `whisper.cpp` is compiled into your binary.
- 🚀 **Hardware Acceleration**: optional Metal, CUDA or Vulkan backends.
- 🗂️ **Model Management**: download with progress, cancel, switch and delete models from the frontend.
- 🎙️ **Native Mobile Engines**: interim results, continuous listening and alternative transcripts on iOS and Android.
- 🧭 **One Contract**: the same states, results and error codes on every platform.

---

## 📦 Installation

```toml
# src-tauri/Cargo.toml
[dependencies]
tauri-plugin-stt = "0.3"

# Optional GPU acceleration:
# tauri-plugin-stt = { version = "0.3", features = ["metal"] }  # macOS
# tauri-plugin-stt = { version = "0.3", features = ["cuda"] }   # NVIDIA
# tauri-plugin-stt = { version = "0.3", features = ["vulkan"] } # cross-vendor
```

```bash
# JavaScript / TypeScript
npm install tauri-plugin-stt-api
# or: pnpm add / yarn add / bun add tauri-plugin-stt-api
```

Building for desktop compiles `whisper.cpp`, which needs a C++ compiler and [CMake](https://cmake.org). Requires Rust 1.82 or newer.

> [!IMPORTANT]
> **Upgrading from 0.2.x**: rejected commands carry `{ code, message }` instead
> of a plain string, and some error codes changed. See the
> [changelog](./CHANGELOG.md).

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

> [!NOTE]
> If you list permissions one by one instead of using `stt:default`, add
> `stt:allow-register-listener` and `stt:allow-remove-listener`: without them
> every subscription is refused.

### 3. iOS & macOS Setup (Info.plist)

Add the usage descriptions to `src-tauri/Info.plist`:

```xml
<key>NSMicrophoneUsageDescription</key>
<string>This app listens to your voice to transcribe it.</string>
<key>NSSpeechRecognitionUsageDescription</key>
<string>This app uses speech recognition to transcribe your voice.</string>
```

macOS only needs the first one. The system terminates an app that asks for access without them.

> [!NOTE]
> Android permissions and package queries are merged automatically during build.

---

## 💻 Usage

```typescript
import {
  installModel,
  isAvailable,
  isSttError,
  onError,
  onResult,
  onStateChange,
  requestPermission,
  startListening,
  stopListening,
} from "tauri-plugin-stt-api";

// 1. Subscribe once, before the first session
await onStateChange(({ state }) => setState(state)); // "listening" | "processing" | "idle"
await onResult((result) => {
  if (result.isFinal) save(result.transcript);
  else preview(result.transcript); // mobile, with `interimResults`
});
await onError((error) => show(error.message));

// 2. Ask for access. Tie it to a user action: the system shows a dialog
const { microphone } = await requestPermission();
if (microphone !== "granted") return;

// 3. Desktop needs a Whisper model; the first one installed becomes active
try {
  if (!(await isAvailable()).available) await installModel("base");
} catch (error) {
  if (isSttError(error) && error.code === "NOT_AVAILABLE") return; // no recognizer on this phone
  throw error;
}

// 4. Listen
await startListening({ language: "en-US", interimResults: true });

// 5. The transcript arrives on `onResult` after this
await stopListening();
```

### When a Session Ends

Every session ends with one final result or one error, followed by `idle`.

| Ends on | Desktop | iOS & Android |
| :--- | :--- | :--- |
| `stopListening()` | ✅ | ✅ |
| `maxDuration` | ✅ `TIMEOUT`, then the transcript | ✅ `TIMEOUT`, then the transcript |
| A pause in the speech | ❌ listens until stopped | ✅ after about 3 seconds, unless `continuous` |
| Nobody speaking | ❌ `NO_SPEECH` once stopped | ✅ `NO_SPEECH` after a few seconds |

With `continuous`, mobile delivers one final result per sentence and goes on listening until it is stopped or heard nothing three times in a row.

`startListening()` right after `stopListening()` is fine: the new session begins as soon as the previous one is transcribed.

### Model Management (Desktop Only)

```typescript
import {
  installModel,
  listModels,
  onDownloadProgress,
  removeModel,
  setActiveModel,
  unloadModel,
} from "tauri-plugin-stt-api";

const { models, active } = await listModels(); // listModels(true) includes the large ones

await onDownloadProgress(({ modelId, status, progress }) => update(modelId, status, progress));
await installModel("small");
await setActiveModel("small");

await removeModel("base"); // also cancels a download in progress
await unloadModel();       // frees the memory; the next session loads it again
```

---

## 📚 API Reference

| Function | Parameters | Return Type | Description |
| :--- | :--- | :--- | :--- |
| `startListening(config?)` | `ListenConfig?` | `Promise<void>` | Starts a session; resolves once the microphone is open. |
| `stopListening()` | *none* | `Promise<void>` | Stops listening; the transcript follows on `onResult`. Harmless without a session. |
| `isAvailable()` | *none* | `Promise<AvailabilityResponse>` | Whether a session could start, and the `reason` when not. |
| `getSupportedLanguages()` | *none* | `Promise<SupportedLanguagesResponse>` | Languages of the recognizer. On desktop `installed` tells whether the active model understands each one. |
| `checkPermission()` | *none* | `Promise<PermissionResponse>` | `granted`, `denied` or `unknown` (never asked) for `microphone` and `speechRecognition`. |
| `requestPermission()` | *none* | `Promise<PermissionResponse>` | Asks for whatever was not decided yet. |
| `listModels(includeAdvanced?)` | `boolean?` | `Promise<WhisperModelsResponse>` | The model catalogue. Empty on mobile. |
| `installModel(id)` | `string` | `Promise<void>` | Downloads a model from Hugging Face. *Desktop only.* |
| `removeModel(id)` | `string` | `Promise<void>` | Deletes a model, or cancels its download. *Desktop only.* |
| `setActiveModel(id)` | `string` | `Promise<void>` | Selects the model the next session uses. *Desktop only.* |
| `unloadModel()` | *none* | `Promise<void>` | Frees the memory taken by the model. No-op on mobile. |
| `isSttError(value)` | `unknown` | `value is SttError` | Type guard for a rejected command. |

### `ListenConfig`

| Field | Type | Default | Platforms | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `language` | `string` | see notes | all | BCP-47 tag. When omitted, desktop detects the language and mobile uses the one of the device. Desktop only looks at the language part (`pt-BR` → `pt`). |
| `maxDuration` | `number` | `0` (no limit) | all | Milliseconds. Desktop never records for longer than 10 minutes. |
| `interimResults` | `boolean` | `false` | **mobile only** | Whisper transcribes the whole recording at once. |
| `continuous` | `boolean` | `false` | **mobile only** | Keeps listening after each sentence. |
| `maxAlternatives` | `number` | `0` | **mobile only** | How many `alternatives` to return with a final result, at most. |
| `onDevice` | `boolean` | `false` | **mobile only** | Prefers recognition without the network, where the language allows it. |
| `includeAudio` | `boolean` | `true` | **desktop only** | Sends the recording along as `audioData`. Turn it off for long sessions: 10 minutes are about 26 MB in a single message. |

Fields are ignored where they do not apply, so a single call works on every platform.

### `RecognitionResult`

| Field | Type | Notes |
| :--- | :--- | :--- |
| `transcript` | `string` | |
| `isFinal` | `boolean` | `false` only for interim results. |
| `confidence` | `number?` | `0..1`, when the mobile recognizer reports it. |
| `alternatives` | `string[]?` | With `maxAlternatives`, likeliest first. |
| `audioData` | `string?` | Desktop: the recording as a base64 WAV (16 kHz mono). |

---

## 📡 Events

| Event | Payload | Fires when |
| :--- | :--- | :--- |
| `onStateChange` | `{ state }` | A session moves between `listening`, `processing` and `idle`. |
| `onResult` | `RecognitionResult` | Something was transcribed. |
| `onError` | `SttError` | A session failed or was cut short. The `idle` state follows. |
| `onDownloadProgress` | `DownloadProgressEvent` | A model download starts, advances, completes or fails. *Desktop only.* |

Each returns a function that cancels the subscription.

---

## 🚨 Error Handling

Rejected commands and `onError` share one vocabulary, so you never have to match on message text:

```typescript
import { startListening, isSttError } from "tauri-plugin-stt-api";

try {
  await startListening({ language: "pt-BR" });
} catch (error) {
  if (isSttError(error) && error.code === "MODEL_NOT_INSTALLED") showModelManager();
  else throw error;
}
```

| Code | Meaning |
| :--- | :--- |
| `PERMISSION_DENIED` | No access to the microphone, or not requested yet on Android |
| `SPEECH_PERMISSION_DENIED` | *(iOS)* No access to speech recognition |
| `NOT_AVAILABLE` | No recognizer on this device, or a desktop-only command on mobile |
| `ALREADY_LISTENING` | `startListening()` during a session |
| `LANGUAGE_NOT_SUPPORTED` | Neither the recognizer nor the active model knows the language |
| `NO_SPEECH` | Nothing was said |
| `TIMEOUT` | `maxDuration` was reached; the transcript follows |
| `AUDIO_ERROR` | The microphone failed or was unplugged; what was heard until then is transcribed |
| `CANCELLED` | Interrupted by the system (a phone call), a start cancelled by `stopListening()`, or a download cancelled by `removeModel()` |
| `NETWORK_ERROR` | The recognizer or the model download could not reach its server |
| `BUSY` | The model is in use, is already being downloaded, or the mobile recognizer is taken by another app |
| `RECOGNITION_FAILED` | The recognizer gave up; mobile adds its own words in `details` |
| `MODEL_NOT_INSTALLED` | *(desktop)* No model on disk yet |
| `UNKNOWN_MODEL` | *(desktop)* An id outside the catalogue |
| `INSUFFICIENT_MEMORY` | *(desktop)* The machine lacks the memory the model needs |
| `IO_ERROR`, `CONFIG_ERROR`, `PLUGIN_ERROR` | The filesystem, the saved settings or the plugin itself failed |

---

## 🧠 Whisper Model Catalogue

| Model ID | Download | Memory | Best For |
| :--- | :---: | :---: | :--- |
| `tiny` / `tiny.en` | 75 MB | 1 GB | Commands, weak hardware |
| `base` / `base.en` | 142 MB | 1 GB | Balance of speed and accuracy *(`base` is recommended)* |
| `small` / `small.en` | 466 MB | 2 GB | Voice notes |
| `medium` / `medium.en` | 1.5 GB | 5 GB | Accents, difficult audio |
| `large-v3-turbo` | 1.6 GB | 3.5 GB | Accuracy at a usable speed |
| `large-v3` | 3.0 GB | 10 GB | Accuracy above all |

The `.en` models only understand English, and do it better than their multilingual siblings. `installModel()` requires 30 % more memory in the machine than the table says. The `large` models are only listed by `listModels(true)`.

---

## 📊 Feature Support Matrix

| Feature | macOS | Windows | Linux | iOS | Android |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Engine | whisper.cpp | whisper.cpp | whisper.cpp | `SFSpeechRecognizer` | `SpeechRecognizer` |
| Acceleration | Metal | CUDA, Vulkan | CUDA, Vulkan | system | system |
| Works offline | ✅ | ✅ | ✅ | with `onDevice` | with `onDevice` |
| Interim results | ❌ | ❌ | ❌ | ✅ | ✅ |
| Continuous listening | ❌ | ❌ | ❌ | ✅ | ✅ |
| Alternative transcripts | ❌ | ❌ | ❌ | ✅ | ✅ |
| Language detection | ✅ | ✅ | ✅ | ❌ | ❌ |
| Recording in the result | ✅ | ✅ | ✅ | ❌ | ❌ |
| Model management | ✅ | ✅ | ✅ | ❌ | ❌ |

---

## 🛠️ Troubleshooting

- **`MODEL_NOT_INSTALLED` on desktop**: `installModel("base")` before the first `startListening()`.
- **`PERMISSION_DENIED` on Android**: call `requestPermission()` first. `startListening()` never prompts there, so the dialog stays tied to a user action. iOS prompts on the first `startListening()` too.
- **`PERMISSION_DENIED` on macOS during development**: the permission belongs to the program that launched the app. Allow your terminal or editor under *System Settings → Privacy & Security → Microphone*.
- **`NOT_AVAILABLE` on Android**: the device has no recognition service. Installing or enabling the Google app provides one. Without a service that tells its languages, `getSupportedLanguages()` only returns the one of the device.
- **`NOT_AVAILABLE` on iOS**: turn on Siri or Dictation in the system settings; `onDevice` depends on them.
- **Transcription is slow on desktop**: use a smaller model, or build with `metal`, `cuda` or `vulkan`. The first session also loads the model.
- **A page that reloads during a session** receives its remaining events, but not its state. Call `stopListening()` when the page loads if that matters to you.
- **iOS build fails with Xcode 27** (`could not build module 'UIKit'`, or undefined `_init_plugin_*` symbols): update the Tauri crates (`cargo update`) to 2.12.3 or newer, and set `bundle.iOS.minimumSystemVersion` to `15.0` or higher.
- **Linux build**: requires the ALSA and OpenSSL development packages (`sudo apt install libasound2-dev libssl-dev pkg-config cmake`).

---

## 🌍 Used By

See [USED_BY.md](./USED_BY.md) for projects and organizations using this plugin in production.

---

## 📄 License

MIT © [Breno Gonzaga](https://github.com/brenogonzaga)
