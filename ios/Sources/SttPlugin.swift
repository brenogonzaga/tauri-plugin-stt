import AVFoundation
import Speech
import SttCore
import Tauri

struct ListenConfig: Decodable {
    let language: String?
    let interimResults: Bool?
    let continuous: Bool?
    let maxDuration: Int?
    let maxAlternatives: Int?
    let onDevice: Bool?
}

/// All state lives on the main queue: Tauri delivers commands on a queue of
/// its own, recognition results and audio notifications arrive elsewhere.
class SttPlugin: Plugin {
    private var session: RecognitionSession?

    /// A start that arrived while the previous session was being transcribed.
    private var pendingStart: (invoke: Invoke, config: ListenConfig)?

    // MARK: - Commands

    @objc public func startListening(_ invoke: Invoke) throws {
        let config = try invoke.parseArgs(ListenConfig.self)
        requestPermissions { microphone, speech in
            guard microphone == .granted else {
                invoke.reject("Microphone access was refused", .permissionDenied)
                return
            }
            guard speech == .granted else {
                invoke.reject("Speech recognition access was refused", .speechPermissionDenied)
                return
            }
            self.start(invoke, config)
        }
    }

    private func start(_ invoke: Invoke, _ config: ListenConfig) {
        guard let current = session else {
            begin(invoke, config)
            return
        }
        guard current.isEnding, pendingStart == nil else {
            invoke.reject("Already listening", .alreadyListening)
            return
        }
        pendingStart = (invoke, config)
    }

    private func begin(_ invoke: Invoke, _ config: ListenConfig) {
        let recognizer: SFSpeechRecognizer?
        if let language = config.language {
            recognizer = SFSpeechRecognizer(locale: Locale(identifier: language))
        } else {
            recognizer = SFSpeechRecognizer()
        }
        guard let recognizer else {
            invoke.reject(
                "Language not supported: \(config.language ?? Locale.current.identifier)",
                .languageNotSupported)
            return
        }
        guard recognizer.isAvailable else {
            invoke.reject(Self.unavailable, .notAvailable)
            return
        }

        let session = RecognitionSession(
            engine: AppleSpeechEngine(recognizer: recognizer, config: config),
            scheduler: MainQueueScheduler(),
            events: self,
            options: SessionOptions(
                interimResults: config.interimResults ?? false,
                continuous: config.continuous ?? false,
                limit: TimeInterval(config.maxDuration ?? 0) / 1000))
        do {
            try session.start()
            self.session = session
            invoke.resolve()
        } catch {
            session.abort()
            invoke.reject(
                "Failed to open the microphone: \(error.localizedDescription)", .audioError)
        }
    }

    /// The transcript follows as a `result` event.
    @objc public func stopListening(_ invoke: Invoke) throws {
        DispatchQueue.main.async {
            self.pendingStart?.invoke.reject("Stopped before it began", .cancelled)
            self.pendingStart = nil
            self.session?.stop()
            invoke.resolve()
        }
    }

    @objc public func isAvailable(_ invoke: Invoke) throws {
        let isAvailable = SFSpeechRecognizer()?.isAvailable ?? false
        var response: JSObject = ["available": isAvailable]
        if !isAvailable { response["reason"] = Self.unavailable }
        invoke.resolve(response)
    }

    @objc public func getSupportedLanguages(_ invoke: Invoke) throws {
        let codes = SFSpeechRecognizer.supportedLocales().map(\.identifier).sorted()
        invoke.resolve([
            "languages": codes.map { code in
                ["code": code, "name": Locale.current.localizedString(forIdentifier: code) ?? code]
            }
        ])
    }

    @objc public func checkPermission(_ invoke: Invoke) throws {
        invoke.resolve(Self.response(microphoneStatus(), speechStatus()))
    }

    @objc public func requestPermission(_ invoke: Invoke) throws {
        requestPermissions { invoke.resolve(Self.response($0, $1)) }
    }

    private static let unavailable =
        "Speech recognition is not available. Check the network and that Siri or Dictation is on."

    // MARK: - Permissions

    private typealias Status = SpeechVocabulary.PermissionStatus

    private static func response(_ microphone: Status, _ speech: Status) -> JSObject {
        ["microphone": microphone.rawValue, "speechRecognition": speech.rawValue]
    }

    private func microphoneStatus() -> Status {
        SpeechVocabulary.microphoneStatus(
            recordPermissionRawValue: AVAudioSession.sharedInstance().recordPermission.rawValue)
    }

    private func speechStatus() -> Status {
        SpeechVocabulary.speechStatus(
            authorizationRawValue: SFSpeechRecognizer.authorizationStatus().rawValue)
    }

    /// Asks for whatever was not decided yet and answers on the main queue.
    ///
    /// One after the other: iOS shows a single alert at a time, and silently
    /// denies a request that arrives while another alert is up.
    private func requestPermissions(then completion: @escaping (Status, Status) -> Void) {
        AVAudioSession.sharedInstance().requestRecordPermission { _ in
            SFSpeechRecognizer.requestAuthorization { _ in
                DispatchQueue.main.async {
                    completion(self.microphoneStatus(), self.speechStatus())
                }
            }
        }
    }
}

// MARK: - SessionEvents

extension SttPlugin: SessionEvents {
    func sessionDidChange(to state: RecognitionSession.State) {
        trigger("stateChange", data: ["state": state.rawValue])
    }

    func sessionDidHear(partial transcript: String) {
        trigger("result", data: ["transcript": transcript, "isFinal": false])
    }

    func sessionDidHear(_ transcript: String, confidence: Float?, alternatives: [String]) {
        var result: JSObject = ["transcript": transcript, "isFinal": true]
        if let confidence { result["confidence"] = confidence }
        if !alternatives.isEmpty { result["alternatives"] = alternatives }
        trigger("result", data: result)
    }

    func sessionDidFail(_ code: SpeechVocabulary.ErrorCode, _ message: String, details: String?) {
        var error: JSObject = ["code": code.rawValue, "message": message]
        if let details { error["details"] = details }
        trigger("error", data: error)
    }

    func sessionDidFinish() {
        session = nil
        let next = pendingStart
        pendingStart = nil
        if let next { begin(next.invoke, next.config) }
        if session == nil { trigger("stateChange", data: ["state": "idle"]) }
    }
}

extension Invoke {
    fileprivate func reject(_ message: String, _ code: SpeechVocabulary.ErrorCode) {
        reject(message, code: code.rawValue)
    }
}

@_cdecl("init_plugin_stt")
public func initPlugin() -> Plugin {
    SttPlugin()
}
