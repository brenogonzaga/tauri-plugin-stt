import AVFoundation
import Speech
import SttCore

/// `SFSpeechRecognizer` fed by the microphone, set up for one session.
///
/// Everything happens on the main queue, which is also where the recognizer
/// delivers its results; only the audio tap runs elsewhere.
final class AppleSpeechEngine: SpeechEngine {
    private let recognizer: SFSpeechRecognizer
    private let config: ListenConfig
    private weak var session: RecognitionSession?

    /// Only while the microphone is open: an engine keeps the input format it
    /// first saw, which is none at all before the audio session is active.
    private var audioEngine: AVAudioEngine?
    private var request: SFSpeechAudioBufferRecognitionRequest?
    private var task: SFSpeechRecognitionTask?

    init(recognizer: SFSpeechRecognizer, config: ListenConfig) {
        self.recognizer = recognizer
        self.config = config

        observe(AVAudioSession.interruptionNotification, #selector(sessionWasInterrupted))
        observe(.AVAudioEngineConfigurationChange, #selector(inputDidChange))
    }

    private func observe(_ name: Notification.Name, _ selector: Selector) {
        NotificationCenter.default.addObserver(self, selector: selector, name: name, object: nil)
    }

    // MARK: - SpeechEngine

    func start(reportingTo session: RecognitionSession) throws {
        self.session = session
        closeMicrophone()
        task?.cancel()

        let request = SFSpeechAudioBufferRecognitionRequest()
        // Always: the session goes by them to notice a pause.
        request.shouldReportPartialResults = true
        request.requiresOnDeviceRecognition =
            (config.onDevice ?? false) && recognizer.supportsOnDeviceRecognition
        self.request = request
        try openMicrophone(feeding: request)

        task = recognizer.recognitionTask(with: request) { [weak self] result, error in
            // What a round that is already over still has to say is stale.
            guard let self, self.request === request else { return }
            if let result { self.report(result) }
            else if let error { self.report(error as NSError) }
        }
    }

    func stop() {
        closeMicrophone()
        request?.endAudio()
    }

    func release() {
        closeMicrophone()
        request = nil
        task?.cancel()
        task = nil
        try? AVAudioSession.sharedInstance().setActive(
            false, options: .notifyOthersOnDeactivation)
    }

    // MARK: - Results

    private func report(_ result: SFSpeechRecognitionResult) {
        let best = result.bestTranscription
        guard result.isFinal else {
            var isSettled = false
            if #available(iOS 14, *) { isSettled = result.speechRecognitionMetadata != nil }
            session?.engineDidHear(partial: best.formattedString, isSettled: isSettled)
            return
        }
        let transcripts = result.transcriptions.prefix(1 + max(0, config.maxAlternatives ?? 0))
        let confidences = best.segments.map(\.confidence).filter { $0 > 0 }
        session?.engineDidHear(
            transcripts.map(\.formattedString),
            confidence: confidences.isEmpty
                ? nil : confidences.reduce(0, +) / Float(confidences.count))
    }

    private func report(_ error: NSError) {
        session?.engineDidFail(
            SpeechVocabulary.errorCode(for: error),
            error.localizedDescription,
            details: "\(error.domain) \(error.code)")
    }

    // MARK: - Microphone

    private func openMicrophone(feeding request: SFSpeechAudioBufferRecognitionRequest) throws {
        let audioSession = AVAudioSession.sharedInstance()
        try audioSession.setCategory(
            .playAndRecord, mode: .measurement, options: [.defaultToSpeaker, .allowBluetooth])
        try audioSession.setActive(true, options: .notifyOthersOnDeactivation)

        let audioEngine = AVAudioEngine()
        let input = audioEngine.inputNode
        let format = input.outputFormat(forBus: 0)
        // Installing a tap with such a format raises an exception.
        guard format.sampleRate > 0, format.channelCount > 0 else {
            throw MicrophoneUnavailable()
        }
        input.installTap(onBus: 0, bufferSize: 1024, format: format) { buffer, _ in
            request.append(buffer)
        }
        audioEngine.prepare()
        try audioEngine.start()
        self.audioEngine = audioEngine
    }

    private func closeMicrophone() {
        audioEngine?.stop()
        audioEngine = nil
    }

    @objc private func inputDidChange(_ notification: Notification) {
        let changed = notification.object as? AVAudioEngine
        DispatchQueue.main.async {
            guard let changed, changed === self.audioEngine else { return }
            self.session?.microphoneDidChange()
        }
    }

    /// A phone call, an alarm or another app took the microphone.
    @objc private func sessionWasInterrupted(_ notification: Notification) {
        let type = notification.userInfo?[AVAudioSessionInterruptionTypeKey] as? UInt
        guard type == AVAudioSession.InterruptionType.began.rawValue else { return }
        DispatchQueue.main.async {
            self.session?.cutShort(.cancelled, "Interrupted by the system")
        }
    }
}

struct MicrophoneUnavailable: LocalizedError {
    var errorDescription: String? { "No microphone available" }
}

/// Timers on the main queue, one of each kind at a time.
final class MainQueueScheduler: SessionScheduler {
    private var waiting: [SessionTimer: DispatchWorkItem] = [:]

    func schedule(_ timer: SessionTimer, after delay: TimeInterval, _ action: @escaping () -> Void) {
        waiting[timer]?.cancel()
        let item = DispatchWorkItem(block: action)
        waiting[timer] = item
        DispatchQueue.main.asyncAfter(deadline: .now() + delay, execute: item)
    }

    func cancelAll() {
        waiting.values.forEach { $0.cancel() }
        waiting = [:]
    }
}
