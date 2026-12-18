# Speech to Text Example

A React + TypeScript app that exercises every function of
[`tauri-plugin-stt`](../../README.md).

| Feature | Where |
| :--- | :--- |
| Permission check and request, including the "refused for good" case | `useRecognizer.ts` |
| Start and stop, with states, interim results and errors from events | `useRecognizer.ts` |
| Transcripts with confidence, alternatives and playback of the recording | `RecognizerCard.tsx` |
| Downloading, cancelling, switching, deleting and unloading Whisper models | `useModels.ts`, `ModelsCard.tsx` |
| Language, time limit and the options of each platform | `SettingsCard.tsx` |

## Running

The example links the plugin's JavaScript bindings from the repository root, so
build them first:

```bash
# at the repository root
npm install && npm run build

# here
npm install
npm run tauri dev
```

On mobile, initialize the native project once and then run it:

```bash
npm run tauri ios init      # or: android init
npm run tauri ios dev       # or: android dev
```

Desktop asks for a Whisper model before it can listen; *Tiny* is enough to try
it out. The first build takes a while because it compiles `whisper.cpp`, which
needs [CMake](https://cmake.org).

## Required setup

- `src-tauri/Info.plist` declares `NSMicrophoneUsageDescription` and, for iOS,
  `NSSpeechRecognitionUsageDescription`. The system terminates an app that asks
  for access without them.
- `src-tauri/capabilities/default.json` grants `stt:default`.
- `src-tauri/tauri.conf.json` allows `data:` media in its CSP, which is only
  needed to play the recording back inside the web view.
