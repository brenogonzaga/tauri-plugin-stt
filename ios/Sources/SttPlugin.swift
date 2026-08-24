import AVFoundation
import Speech
import SttCore
import Tauri

/// Configuration for speech recognition
struct ListenConfig: Decodable {
    let language: String?
    let interimResults: Bool?
    let continuous: Bool?
    let maxDuration: Int?
    let maxAlternatives: Int?
    let onDevice: Bool?

    static var `default`: ListenConfig {
        ListenConfig()
    }

    init(
        language: String? = nil,
        interimResults: Bool? = true,
        continuous: Bool? = false,
        maxDuration: Int? = nil,
        maxAlternatives: Int? = nil,
        onDevice: Bool? = nil
    ) {
        self.language = language
        self.interimResults = interimResults
        self.continuous = continuous
        self.maxDuration = maxDuration
        self.maxAlternatives = maxAlternatives
        self.onDevice = onDevice
    }
}

/// Tauri plugin for Speech-to-Text recognition on iOS
/// Uses Apple's Speech framework (SFSpeechRecognizer)
class SttPlugin: Plugin, SFSpeechRecognitionTaskDelegate {
    private var speechRecognizer: SFSpeechRecognizer?
    private var recognitionRequest: SFSpeechAudioBufferRecognitionRequest?
    private var recognitionTask: SFSpeechRecognitionTask?
    private var audioEngine: AVAudioEngine?
    private var isListening = false
    private var currentLanguage: String?
    private var currentConfig: ListenConfig?

    /// Set by `stopListening` and cleared only when the next session
    /// starts. Clearing it during teardown would defeat its purpose: the
    /// delegate callbacks it exists to silence arrive *after* teardown.
    private var isManualStop = false
    private var wasListeningBeforeInterruption = false
    private var maxDurationTimer: DispatchWorkItem?

    override init() {
        super.init()
        audioEngine = AVAudioEngine()
        setupInterruptionHandling()
    }

    deinit {
        NotificationCenter.default.removeObserver(self)
        maxDurationTimer?.cancel()
    }

    // MARK: - Audio Session Interruption Handling

    private func setupInterruptionHandling() {
        NotificationCenter.default.addObserver(
            self,
            selector: #selector(handleAudioSessionInterruption),
            name: AVAudioSession.interruptionNotification,
            object: AVAudioSession.sharedInstance()
        )

        NotificationCenter.default.addObserver(
            self,
            selector: #selector(handleAudioRouteChange),
            name: AVAudioSession.routeChangeNotification,
            object: AVAudioSession.sharedInstance()
        )
    }

    /// Handles audio route changes (headphones unplugged, Bluetooth, etc.)
    @objc private func handleAudioRouteChange(notification: Notification) {
        guard let userInfo = notification.userInfo,
              let reasonValue = userInfo[AVAudioSessionRouteChangeReasonKey] as? UInt,
              let reason = AVAudioSession.RouteChangeReason(rawValue: reasonValue) else {
            return
        }

        if reason == .oldDeviceUnavailable, isListening {
            NSLog("[SttPlugin] Input device disconnected, aborting recognition")
            abortRecognition()
            self.trigger("stateChange", data: ["state": "idle"] as JSObject)
        }
    }

    /// Handle audio interruptions such as phone calls
    @objc private func handleAudioSessionInterruption(notification: Notification) {
        guard let userInfo = notification.userInfo,
              let typeValue = userInfo[AVAudioSessionInterruptionTypeKey] as? UInt,
              let type = AVAudioSession.InterruptionType(rawValue: typeValue) else {
            return
        }

        switch type {
        case .began:
            if isListening {
                wasListeningBeforeInterruption = true
                abortRecognition()
                self.trigger("error", data: [
                    "code": "CANCELLED",
                    "message": "Recognition interrupted by system",
                    "details": "iOS audio session interruption"
                ] as JSObject)
                self.trigger("stateChange", data: ["state": "idle"] as JSObject)
            }

        case .ended:
            // Recognition needs a deliberate user action to resume, so we
            // only clear the flag here.
            wasListeningBeforeInterruption = false

        @unknown default:
            break
        }
    }

    // MARK: - SFSpeechRecognitionTaskDelegate

    func speechRecognitionTask(
        _ task: SFSpeechRecognitionTask,
        didHypothesizeTranscription transcription: SFTranscription
    ) {
        emitResult(
            transcript: transcription.formattedString,
            confidence: transcription.segments.last?.confidence,
            isFinal: false
        )
    }

    func speechRecognitionTask(
        _ task: SFSpeechRecognitionTask,
        didFinishRecognition recognitionResult: SFSpeechRecognitionResult
    ) {
        emitResult(
            transcript: recognitionResult.bestTranscription.formattedString,
            confidence: recognitionResult.bestTranscription.segments.last?.confidence,
            isFinal: recognitionResult.isFinal
        )
    }

    func speechRecognitionTaskWasCancelled(_ task: SFSpeechRecognitionTask) {
        NSLog("[SttPlugin] Recognition task cancelled")
    }

    func speechRecognitionTask(
        _ task: SFSpeechRecognitionTask,
        didFinishSuccessfully successfully: Bool
    ) {
        // Read the session flags before teardown clears them.
        let manualStop = isManualStop
        let config = currentConfig

        if !successfully && !manualStop {
            self.trigger("error", data: [
                "code": "UNKNOWN",
                "message": "Recognition finished unsuccessfully",
                "details": "Speech recognition task failed"
            ] as JSObject)
        }

        releaseSession()
        self.trigger("stateChange", data: ["state": "idle"] as JSObject)

        guard let config, config.continuous ?? false, successfully, !manualStop else {
            return
        }
        NSLog("[SttPlugin] Restarting in continuous mode")
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { [weak self] in
            guard let self else { return }
            do {
                try self.startRecognition(config: config)
            } catch {
                self.trigger("error", data: [
                    "code": "UNKNOWN",
                    "message": "Failed to restart recognition",
                    "details": error.localizedDescription
                ] as JSObject)
            }
        }
    }

    // MARK: - Commands

    @objc public func startListening(_ invoke: Invoke) throws {
        let args: ListenConfig
        do {
            args = try invoke.parseArgs(ListenConfig.self)
        } catch {
            NSLog("[SttPlugin] Failed to parse args, using defaults: \(error)")
            args = ListenConfig.default
        }

        if isListening {
            invoke.reject("Already listening")
            return
        }

        let speechStatus = SFSpeechRecognizer.authorizationStatus()
        let micStatus = AVAudioSession.sharedInstance().recordPermission

        if speechStatus == .denied || speechStatus == .restricted {
            invoke.reject("Speech recognition permission denied. Please enable it in Settings.")
            return
        }
        if micStatus == .denied {
            invoke.reject("Microphone permission denied. Please enable it in Settings.")
            return
        }
        if speechStatus == .authorized && micStatus == .granted {
            startListeningWithConfig(args, invoke: invoke)
            return
        }

        // Prompts must not overlap: iOS shows one privacy alert at a time,
        // and the second request is silently answered `denied` when it
        // arrives while the first alert is still up.
        requestPermissionsInOrder { [weak self] mic, speech in
            guard let self else { return }
            guard mic == "granted" else {
                invoke.reject("Microphone permission not granted")
                return
            }
            guard speech == "granted" else {
                invoke.reject("Speech recognition permission not granted")
                return
            }
            self.startListeningWithConfig(args, invoke: invoke)
        }
    }

    private func startListeningWithConfig(_ args: ListenConfig, invoke: Invoke) {
        let locale = args.language.map { Locale(identifier: $0) } ?? Locale.current
        speechRecognizer = SFSpeechRecognizer(locale: locale)
        currentLanguage = locale.identifier

        guard let speechRecognizer else {
            invoke.reject("Speech recognition not available for language: \(locale.identifier)")
            return
        }
        guard speechRecognizer.isAvailable else {
            invoke.reject("Speech recognition not available for language: \(locale.identifier)")
            return
        }

        do {
            try startRecognition(config: args)
            invoke.resolve()
        } catch {
            invoke.reject("Failed to start recognition: \(error.localizedDescription)")
        }
    }

    @objc public func stopListening(_ invoke: Invoke) throws {
        guard isListening else {
            invoke.resolve()
            return
        }
        isManualStop = true
        // Ends the audio feed but leaves the task running, so the final
        // transcription still reaches `didFinishRecognition`. Cancelling
        // here instead discards it — `stopListening()` would then never
        // produce a result, which is the documented push-to-talk flow.
        finishCapture()
        self.trigger("stateChange", data: ["state": "processing"] as JSObject)
        invoke.resolve()
    }

    @objc public func isAvailable(_ invoke: Invoke) throws {
        let recognizer = SFSpeechRecognizer()
        let available = recognizer?.isAvailable ?? false

        var result: JSObject = ["available": available]
        if !available {
            result["reason"] = "Speech recognition not available on this device"
        }
        invoke.resolve(result)
    }

    @objc public func getSupportedLanguages(_ invoke: Invoke) throws {
        let languages = SFSpeechRecognizer.supportedLocales().map { locale -> [String: String] in
            [
                "code": locale.identifier,
                "name": Locale.current.localizedString(forIdentifier: locale.identifier)
                    ?? locale.identifier
            ]
        }
        invoke.resolve(["languages": languages])
    }

    @objc public func checkPermission(_ invoke: Invoke) throws {
        invoke.resolve([
            "microphone": micPermissionString(),
            "speechRecognition": speechPermissionString()
        ])
    }

    @objc public func requestPermission(_ invoke: Invoke) throws {
        requestPermissionsInOrder { mic, speech in
            invoke.resolve([
                "microphone": mic,
                "speechRecognition": speech
            ])
        }
    }

    // MARK: - Permissions

    /// Mapping lives in `SttCore` so the exact strings Rust deserialises
    /// are covered by tests that run without an iOS device.
    private func micPermissionString() -> String {
        SpeechVocabulary.microphoneStatus(
            recordPermissionRawValue: UInt(
                bitPattern: Int(AVAudioSession.sharedInstance().recordPermission.rawValue))
        ).rawValue
    }

    private func speechPermissionString() -> String {
        SpeechVocabulary.speechStatus(
            authorizationRawValue: SFSpeechRecognizer.authorizationStatus().rawValue
        ).rawValue
    }

    /// Requests microphone access, then speech access, never both at once.
    private func requestPermissionsInOrder(completion: @escaping (String, String) -> Void) {
        let finish: (String, String) -> Void = { mic, speech in
            DispatchQueue.main.async { completion(mic, speech) }
        }

        let requestSpeech: (String) -> Void = { [weak self] mic in
            guard let self else { return }
            guard SFSpeechRecognizer.authorizationStatus() == .notDetermined else {
                finish(mic, self.speechPermissionString())
                return
            }
            SFSpeechRecognizer.requestAuthorization { _ in
                finish(mic, self.speechPermissionString())
            }
        }

        guard AVAudioSession.sharedInstance().recordPermission == .undetermined else {
            requestSpeech(micPermissionString())
            return
        }
        AVAudioSession.sharedInstance().requestRecordPermission { [weak self] _ in
            guard let self else { return }
            requestSpeech(self.micPermissionString())
        }
    }

    // MARK: - Recognition lifecycle

    private func startRecognition(config: ListenConfig) throws {
        isManualStop = false
        recognitionTask?.cancel()
        recognitionTask = nil

        let audioSession = AVAudioSession.sharedInstance()
        try audioSession.setCategory(
            .playAndRecord,
            mode: .measurement,
            options: [.defaultToSpeaker, .allowBluetooth]
        )
        try audioSession.setActive(true, options: .notifyOthersOnDeactivation)

        if audioEngine == nil {
            audioEngine = AVAudioEngine()
        }
        guard let audioEngine else {
            throw NSError(
                domain: "SttPlugin", code: -1,
                userInfo: [NSLocalizedDescriptionKey: "Audio engine not initialized"]
            )
        }

        let request = SFSpeechAudioBufferRecognitionRequest()
        recognitionRequest = request
        request.shouldReportPartialResults = config.interimResults ?? true

        if #available(iOS 13, *) {
            let wantsOnDevice = config.onDevice ?? false
            request.requiresOnDeviceRecognition =
                wantsOnDevice && (speechRecognizer?.supportsOnDeviceRecognition ?? false)
            if wantsOnDevice && !request.requiresOnDeviceRecognition {
                NSLog("[SttPlugin] On-device recognition unavailable for this locale, using server")
            }
        }

        guard let recognizer = speechRecognizer else {
            throw NSError(
                domain: "SttPlugin", code: -1,
                userInfo: [NSLocalizedDescriptionKey: "Speech recognizer not available"]
            )
        }

        currentConfig = config
        recognitionTask = recognizer.recognitionTask(with: request, delegate: self)

        let inputNode = audioEngine.inputNode
        let recordingFormat = inputNode.outputFormat(forBus: 0)
        inputNode.removeTap(onBus: 0)
        inputNode.installTap(onBus: 0, bufferSize: 1024, format: recordingFormat) { [weak self] buffer, _ in
            self?.recognitionRequest?.append(buffer)
        }

        audioEngine.prepare()
        try audioEngine.start()

        isListening = true
        trigger("stateChange", data: ["state": "listening"] as JSObject)

        scheduleMaxDurationTimer(config)
    }

    private func scheduleMaxDurationTimer(_ config: ListenConfig) {
        maxDurationTimer?.cancel()
        maxDurationTimer = nil
        guard let maxDuration = config.maxDuration, maxDuration > 0 else { return }

        let workItem = DispatchWorkItem { [weak self] in
            guard let self, self.isListening else { return }
            NSLog("[SttPlugin] maxDuration reached")
            // Same treatment as a manual stop: keep the transcript, but
            // tell the caller why the session ended.
            self.isManualStop = true
            self.finishCapture()
            self.trigger("stateChange", data: ["state": "processing"] as JSObject)
            self.trigger("error", data: [
                "code": "TIMEOUT",
                "message": "Maximum duration reached",
                "details": "Recognition stopped after maxDuration limit"
            ] as JSObject)
        }
        maxDurationTimer = workItem
        DispatchQueue.main.asyncAfter(deadline: .now() + .milliseconds(maxDuration), execute: workItem)
    }

    /// Stops feeding audio and lets the recognition task drain, so the
    /// final transcription is still delivered.
    private func finishCapture() {
        maxDurationTimer?.cancel()
        maxDurationTimer = nil

        audioEngine?.stop()
        audioEngine?.inputNode.removeTap(onBus: 0)

        recognitionRequest?.endAudio()
        recognitionRequest = nil

        isListening = false
    }

    /// Drops the audio session and per-session state. Called once the task
    /// has actually finished.
    private func releaseSession() {
        finishCapture()
        recognitionTask = nil
        currentConfig = nil

        do {
            try AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
        } catch {
            NSLog("[SttPlugin] Failed to deactivate audio session: \(error.localizedDescription)")
        }
    }

    /// Tears the session down immediately, discarding any pending result.
    /// Used when the audio path is gone (interruption, route change).
    private func abortRecognition() {
        recognitionTask?.cancel()
        releaseSession()
    }

    private func emitResult(transcript: String, confidence: Float?, isFinal: Bool) {
        var eventData: JSObject = [
            "transcript": transcript,
            "isFinal": isFinal
        ]
        if let confidence {
            eventData["confidence"] = confidence
        }
        self.trigger("result", data: eventData)
    }
}

@_cdecl("init_plugin_stt")
func initPlugin() -> Plugin {
    return SttPlugin()
}
