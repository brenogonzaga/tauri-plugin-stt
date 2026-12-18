import Foundation

/// Apple's recognizer, as far as a session is concerned.
public protocol SpeechEngine: AnyObject {
    /// Opens the microphone for one round, reporting to `session`.
    func start(reportingTo session: RecognitionSession) throws

    /// Closes the microphone; what was heard is still transcribed.
    func stop()

    func release()
}

public enum SessionTimer {
    /// Bounds the whole session.
    case limit
    /// Bounds whatever the current round is waiting for.
    case round
}

public protocol SessionScheduler: AnyObject {
    /// Replaces the timer of the same kind that is still waiting.
    func schedule(_ timer: SessionTimer, after delay: TimeInterval, _ action: @escaping () -> Void)
    func cancelAll()
}

public protocol SessionEvents: AnyObject {
    func sessionDidChange(to state: RecognitionSession.State)
    func sessionDidHear(partial transcript: String)
    func sessionDidHear(_ transcript: String, confidence: Float?, alternatives: [String])
    func sessionDidFail(_ code: SpeechVocabulary.ErrorCode, _ message: String, details: String?)

    /// The session is over and its engine released.
    func sessionDidFinish()
}

public struct SessionOptions {
    public var interimResults: Bool
    public var continuous: Bool
    /// In seconds; 0 for no limit.
    public var limit: TimeInterval

    public init(interimResults: Bool = false, continuous: Bool = false, limit: TimeInterval = 0) {
        self.interimResults = interimResults
        self.continuous = continuous
        self.limit = limit
    }
}

/// One `startListening()`, from the microphone opening to the last word.
///
/// Apple's recognizer never decides that a sentence is over, so a session
/// works in rounds that end when the speaker pauses. It is one round or, when
/// `continuous`, as many as it takes until it is stopped.
///
/// Must be used from a single thread.
public final class RecognitionSession {
    public enum State: String {
        case listening, processing
    }

    static let pauseAfterSpeech: TimeInterval = 3
    static let longestSilence: TimeInterval = 8
    static let longestWaitForAnswer: TimeInterval = 10
    static let maxSilentRounds = 3

    private let engine: SpeechEngine
    private let scheduler: SessionScheduler
    private unowned let events: SessionEvents
    private let options: SessionOptions

    private var state: State?
    private var isStopping = false
    private var isFinished = false
    private var heardSpeech = false
    private var silentRounds = 0

    /// What this round has understood so far, and how much of it is settled.
    private var partial = ""
    private var settled = ""

    public init(
        engine: SpeechEngine,
        scheduler: SessionScheduler,
        events: SessionEvents,
        options: SessionOptions = SessionOptions()
    ) {
        self.engine = engine
        self.scheduler = scheduler
        self.events = events
        self.options = options
    }

    /// Nothing more is being listened to, only transcribed.
    public var isEnding: Bool {
        isStopping || (!options.continuous && state == .processing)
    }

    public func start() throws {
        try startRound()
        if options.limit > 0 {
            scheduler.schedule(.limit, after: options.limit) { [weak self] in
                self?.cutShort(.timeout, "Time limit reached: maxDuration was reached")
            }
        }
    }

    public func stop() {
        guard !isStopping, !isFinished else { return }
        isStopping = true
        scheduler.cancelAll()
        if state == .processing {
            waitForAnswer()
        } else {
            endRound()
        }
    }

    /// Stops for a reason the caller did not ask for, keeping what was heard.
    public func cutShort(_ code: SpeechVocabulary.ErrorCode, _ message: String) {
        guard !isStopping, !isFinished else { return }
        events.sessionDidFail(code, message, details: nil)
        stop()
    }

    /// Ends the session on the spot, dropping what was being transcribed.
    public func abort() {
        isFinished = true
        scheduler.cancelAll()
        engine.release()
    }

    // MARK: - Reported by the engine

    /// `isSettled` when the next transcript starts over rather than growing
    /// this one, which iOS 18 does after a short pause.
    public func engineDidHear(partial transcript: String, isSettled: Bool = false) {
        guard !isFinished, !transcript.isEmpty else { return }
        let previous = partial
        partial = joinedToSettled(transcript)
        if isSettled { settled = partial }
        guard partial != previous else { return }

        if state == .listening {
            scheduler.schedule(.round, after: Self.pauseAfterSpeech) { [weak self] in
                self?.endRound()
            }
        }
        if options.interimResults { events.sessionDidHear(partial: partial) }
    }

    public func engineDidHear(_ transcripts: [String], confidence: Float?) {
        guard !isFinished else { return }
        guard let transcript = transcripts.first, !transcript.isEmpty else {
            roundDidEndWithoutResult()
            return
        }
        deliver(
            joinedToSettled(transcript),
            confidence: confidence,
            alternatives: transcripts.dropFirst().map(joinedToSettled)
        )
    }

    public func engineDidFail(
        _ code: SpeechVocabulary.ErrorCode, _ message: String, details: String?
    ) {
        guard !isFinished else { return }
        if code == .noSpeech {
            roundDidEndWithoutResult()
            return
        }
        events.sessionDidFail(code, message, details: details)
        finish()
    }

    /// The input was replaced, by headphones being plugged in or out say.
    public func microphoneDidChange() {
        guard state == .listening, !isFinished else { return }
        if partial.isEmpty {
            startNextRound()
        } else {
            cutShort(.audioError, "The microphone was disconnected")
        }
    }

    // MARK: - Rounds

    private func startRound() throws {
        partial = ""
        settled = ""
        try engine.start(reportingTo: self)
        setState(.listening)
        scheduler.schedule(.round, after: Self.longestSilence) { [weak self] in
            self?.endRound()
        }
    }

    private func startNextRound() {
        do {
            try startRound()
        } catch {
            engineDidFail(
                .audioError, "The microphone could not be opened again",
                details: error.localizedDescription)
        }
    }

    private func endRound() {
        setState(.processing)
        waitForAnswer()
        engine.stop()
    }

    private func waitForAnswer() {
        scheduler.schedule(.round, after: Self.longestWaitForAnswer) { [weak self] in
            self?.roundDidEndWithoutResult()
        }
    }

    private func deliver(_ transcript: String, confidence: Float?, alternatives: [String]) {
        heardSpeech = true
        silentRounds = 0
        setState(.processing)
        events.sessionDidHear(transcript, confidence: confidence, alternatives: alternatives)
        if options.continuous && !isStopping { startNextRound() } else { finish() }
    }

    /// Either nobody spoke, or the recognizer left it at the partial results.
    private func roundDidEndWithoutResult() {
        if !partial.isEmpty {
            deliver(partial, confidence: nil, alternatives: [])
            return
        }
        silentRounds += 1
        if options.continuous && !isStopping && silentRounds < Self.maxSilentRounds {
            startNextRound()
            return
        }
        if !heardSpeech {
            events.sessionDidFail(.noSpeech, "No speech detected", details: nil)
        }
        finish()
    }

    private func finish() {
        guard !isFinished else { return }
        abort()
        events.sessionDidFinish()
    }

    private func setState(_ next: State) {
        guard !isFinished, state != next else { return }
        state = next
        events.sessionDidChange(to: next)
    }

    private func joinedToSettled(_ transcript: String) -> String {
        settled.isEmpty || transcript.hasPrefix(settled) ? transcript : "\(settled) \(transcript)"
    }
}
