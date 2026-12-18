# iOS implementation

- `Sources/` is the Tauri plugin: `SFSpeechRecognizer`, the audio session and permissions.
- `Core/` is the framework-free logic (the session state machine, the permission and error vocabulary), testable without a simulator:

```bash
cd ios/Core && swift test
```
