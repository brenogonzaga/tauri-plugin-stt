import XCTest
@testable import SttCore

final class RecognitionSessionTests: XCTestCase {

    /// Records what a session does, in order.
    private final class World: SpeechEngine, SessionEvents, SessionScheduler {
        var log: [String] = []
        var failToStart = false
        private var waiting: [SessionTimer: (due: TimeInterval, action: () -> Void)] = [:]
        private var now: TimeInterval = 0

        func start(reportingTo session: RecognitionSession) throws {
            log.append("start")
            if failToStart { throw NSError(domain: "test", code: 1) }
        }
        func stop() { log.append("stop") }
        func release() { log.append("release") }

        func sessionDidChange(to state: RecognitionSession.State) { log.append(state.rawValue) }
        func sessionDidHear(partial transcript: String) { log.append("partial:\(transcript)") }
        func sessionDidHear(_ transcript: String, confidence: Float?, alternatives: [String]) {
            log.append((["final:\(transcript)"] + alternatives).joined(separator: "|"))
        }
        func sessionDidFail(
            _ code: SpeechVocabulary.ErrorCode, _ message: String, details: String?
        ) { log.append(code.rawValue) }
        func sessionDidFinish() { log.append("finished") }

        func schedule(
            _ timer: SessionTimer, after delay: TimeInterval, _ action: @escaping () -> Void
        ) { waiting[timer] = (now + delay, action) }
        func cancelAll() { waiting = [:] }

        /// Time only passes when a test says so.
        func advance(_ seconds: TimeInterval) {
            let end = now + seconds
            while let next = waiting.min(by: { $0.value.due < $1.value.due }), next.value.due <= end {
                now = next.value.due
                waiting[next.key] = nil
                next.value.action()
            }
            now = end
        }
    }

    private let world = World()

    private func session(_ options: SessionOptions = SessionOptions()) throws -> RecognitionSession {
        let session = RecognitionSession(
            engine: world, scheduler: world, events: world, options: options)
        try session.start()
        expect("start", "listening")
        return session
    }

    /// What happened since the last look, in order.
    private func expect(_ expected: String..., line: UInt = #line) {
        XCTAssertEqual(world.log, expected, line: line)
        world.log = []
    }

    func testAPauseEndsTheSessionWithItsTranscript() throws {
        let session = try session(SessionOptions(interimResults: true))
        session.engineDidHear(partial: "turn")
        world.advance(2.5)
        session.engineDidHear(partial: "turn left")
        world.advance(2.5)
        expect("partial:turn", "partial:turn left")
        world.advance(0.5)
        expect("processing", "stop")
        XCTAssertTrue(session.isEnding)
        session.engineDidHear(["turn left", "turn lift"], confidence: 0.9)
        expect("final:turn left|turn lift", "release", "finished")
        world.advance(60)
        expect()
    }

    func testRepeatedPartialResultsAreNotSpeech() throws {
        let session = try session(SessionOptions(interimResults: true))
        session.engineDidHear(partial: "turn")
        world.advance(2)
        session.engineDidHear(partial: "turn")
        world.advance(1)
        expect("partial:turn", "processing", "stop")
    }

    func testStoppingWaitsForTheTranscript() throws {
        let session = try session()
        XCTAssertFalse(session.isEnding)
        session.engineDidHear(partial: "turn")
        session.stop()
        session.stop()
        expect("processing", "stop")
        XCTAssertTrue(session.isEnding)
        session.engineDidHear(["turn left"], confidence: nil)
        expect("final:turn left", "release", "finished")
    }

    func testSilenceIsReportedAsNoSpeech() throws {
        let session = try session()
        world.advance(RecognitionSession.longestSilence)
        expect("processing", "stop")
        session.engineDidFail(.noSpeech, "", details: nil)
        expect("NO_SPEECH", "release", "finished")
    }

    func testARecognizerThatNeverAnswersDoesNotHangTheSession() throws {
        let session = try session()
        session.stop()
        world.advance(RecognitionSession.longestWaitForAnswer)
        expect("processing", "stop", "NO_SPEECH", "release", "finished")
    }

    func testPartialResultsCountWhenNoFinalOneFollows() throws {
        let session = try session()
        session.engineDidHear(partial: "turn left")
        session.stop()
        session.engineDidFail(.noSpeech, "", details: nil)
        expect("processing", "stop", "final:turn left", "release", "finished")
    }

    /// iOS 18 starts the transcript over after a short pause.
    func testSettledTranscriptsAreKept() throws {
        let session = try session(SessionOptions(interimResults: true))
        session.engineDidHear(partial: "turn left", isSettled: true)
        session.engineDidHear(partial: "then")
        session.engineDidHear(partial: "then right", isSettled: true)
        session.engineDidHear(partial: "turn left then right now")
        expect(
            "partial:turn left", "partial:turn left then", "partial:turn left then right",
            "partial:turn left then right now")
        session.engineDidHear(["now"], confidence: nil)
        expect("processing", "final:turn left then right now", "release", "finished")
    }

    func testNothingIsReportedOnceTheSessionIsOver() throws {
        let session = try session(SessionOptions(interimResults: true))
        session.engineDidFail(.networkError, "", details: nil)
        expect("NETWORK_ERROR", "release", "finished")
        session.engineDidHear(partial: "late")
        session.engineDidHear(["late"], confidence: nil)
        session.engineDidFail(.cancelled, "", details: nil)
        session.cutShort(.cancelled, "")
        session.microphoneDidChange()
        session.stop()
        expect()
    }

    func testTheTimeLimitKeepsTheTranscript() throws {
        let session = try session(SessionOptions(limit: 2))
        session.engineDidHear(partial: "turn")
        world.advance(2)
        expect("TIMEOUT", "processing", "stop")
        session.engineDidHear(["turn left"], confidence: nil)
        expect("final:turn left", "release", "finished")
    }

    func testAContinuousSessionGoesOnUntilItIsStopped() throws {
        let session = try session(SessionOptions(continuous: true, limit: 60))
        for sentence in ["one", "two"] {
            session.engineDidHear(partial: sentence)
            world.advance(RecognitionSession.pauseAfterSpeech)
            XCTAssertFalse(session.isEnding)
            session.engineDidHear([sentence], confidence: nil)
            expect("processing", "stop", "final:\(sentence)", "start", "listening")
        }
        session.stop()
        session.engineDidFail(.noSpeech, "", details: nil)
        // Not an error: the session did hear something.
        expect("processing", "stop", "release", "finished")
    }

    func testAContinuousSessionCanBeStoppedWhileItTranscribes() throws {
        let session = try session(SessionOptions(continuous: true))
        session.engineDidHear(partial: "one")
        world.advance(RecognitionSession.pauseAfterSpeech)
        session.stop()
        expect("processing", "stop")
        session.engineDidHear(["one"], confidence: nil)
        expect("final:one", "release", "finished")
    }

    func testTheTimeLimitCoversEveryRound() throws {
        let session = try session(SessionOptions(continuous: true, limit: 5))
        session.engineDidHear(partial: "one")
        world.advance(RecognitionSession.pauseAfterSpeech)
        session.engineDidHear(["one"], confidence: nil)
        expect("processing", "stop", "final:one", "start", "listening")
        world.advance(2)
        expect("TIMEOUT", "processing", "stop")
    }

    func testAContinuousSessionGivesUpAfterTooMuchSilence() throws {
        let session = try session(SessionOptions(continuous: true))
        for _ in 1..<RecognitionSession.maxSilentRounds {
            world.advance(RecognitionSession.longestSilence)
            session.engineDidFail(.noSpeech, "", details: nil)
            expect("processing", "stop", "start", "listening")
        }
        world.advance(RecognitionSession.longestSilence)
        session.engineDidFail(.noSpeech, "", details: nil)
        expect("processing", "stop", "NO_SPEECH", "release", "finished")
    }

    func testAMicrophoneThatCannotBeReopenedIsAnError() throws {
        let session = try session(SessionOptions(continuous: true))
        session.engineDidHear(partial: "one")
        world.failToStart = true
        session.engineDidHear(["one"], confidence: nil)
        expect("processing", "final:one", "start", "AUDIO_ERROR", "release", "finished")
    }

    func testANewMicrophoneIsPickedUpBeforeAnythingWasSaid() throws {
        let session = try session()
        session.microphoneDidChange()
        expect("start")
        session.engineDidHear(partial: "one")
        session.microphoneDidChange()
        expect("AUDIO_ERROR", "processing", "stop")
        session.engineDidHear(["one"], confidence: nil)
        expect("final:one", "release", "finished")
    }

    func testAnInterruptedSessionKeepsItsTranscript() throws {
        let session = try session()
        session.engineDidHear(partial: "one")
        session.cutShort(.cancelled, "")
        session.engineDidHear(["one"], confidence: nil)
        expect("CANCELLED", "processing", "stop", "final:one", "release", "finished")
    }

    func testAnAbortedSessionGoesQuietly() throws {
        let session = try session(SessionOptions(limit: 1))
        session.abort()
        world.advance(60)
        expect("release")
    }
}
