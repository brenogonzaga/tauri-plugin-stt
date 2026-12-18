package com.stt

import android.speech.SpeechRecognizer
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class RecognitionSessionTest {

    private val log = mutableListOf<String>()

    private val engine = object : SpeechEngine {
        override fun start(session: RecognitionSession) { log += "start" }
        override fun stop() { log += "stop" }
        override fun release() { log += "release" }
    }

    /** Time only passes when a test says so. */
    private val timer = object : Timer {
        private val waiting = mutableListOf<Pair<Long, () -> Unit>>()
        private var now = 0L

        override fun after(delayMs: Long, action: () -> Unit) {
            waiting += now + delayMs to action
        }

        override fun cancelAll() = waiting.clear()

        fun advance(ms: Long) {
            now += ms
            while (true) {
                val due = waiting.filter { it.first <= now }.minByOrNull { it.first } ?: return
                waiting -= due
                due.second()
            }
        }
    }

    private val events = object : SessionEvents {
        override fun onState(state: String) { log += state }
        override fun onPartial(transcript: String) { log += "partial:$transcript" }
        override fun onFinal(transcript: String, confidence: Float?, alternatives: List<String>) {
            log += (listOf("final:$transcript") + alternatives).joinToString("|")
        }
        override fun onError(code: String, message: String, details: String?) { log += code }
        override fun onFinished() { log += "finished" }
    }

    private fun session(continuous: Boolean = false, maxDurationMs: Long = 0) =
        RecognitionSession(
            engine, timer, events, continuous = continuous, maxDurationMs = maxDurationMs
        ).also {
            it.start()
            it.onListening()
            expect("start", "listening")
        }

    /** What happened since the last look, in order. */
    private fun expect(vararg expected: String) {
        assertEquals(expected.toList(), log.toList())
        log.clear()
    }

    private fun RecognitionSession.hear(vararg transcripts: String) {
        onEndOfSpeech()
        onResults(transcripts.toList(), null)
    }

    @Test
    fun `a pause in the speech ends the session with its transcript`() {
        val session = session()
        session.onPartial("turn")
        session.hear("turn left", "turn lift")
        expect("partial:turn", "processing", "final:turn left|turn lift", "release", "finished")
    }

    @Test
    fun `stopping waits for the transcript`() {
        val session = session()
        assertFalse(session.isEnding)
        session.stop()
        session.stop()
        expect("processing", "stop")
        assertTrue(session.isEnding)

        session.hear("turn left")
        expect("final:turn left", "release", "finished")
        timer.advance(60_000)
        expect()
    }

    @Test
    fun `stopping before anything was said reports no speech`() {
        for (answer in listOf(
            SpeechRecognizer.ERROR_NO_MATCH,
            SpeechRecognizer.ERROR_SPEECH_TIMEOUT,
            SpeechRecognizer.ERROR_CLIENT
        )) {
            val session = session()
            session.stop()
            session.onError(answer)
            expect("processing", "stop", "NO_SPEECH", "release", "finished")
        }
    }

    @Test
    fun `a recognizer that never answers a stop does not hang the session`() {
        session().stop()
        timer.advance(RecognitionSession.STOP_TIMEOUT_MS)
        expect("processing", "stop", "NO_SPEECH", "release", "finished")
    }

    @Test
    fun `nothing is reported once the session is over`() {
        val session = session()
        session.onError(SpeechRecognizer.ERROR_NETWORK)
        expect("NETWORK_ERROR", "release", "finished")

        session.hear("late")
        session.onPartial("late")
        session.onError(SpeechRecognizer.ERROR_CLIENT)
        session.stop()
        expect()
    }

    @Test
    fun `an empty result counts as silence`() {
        session().hear("")
        expect("processing", "NO_SPEECH", "release", "finished")
    }

    @Test
    fun `partial results count when no final one follows`() {
        for (end in listOf<(RecognitionSession) -> Unit>(
            { it.onResults(emptyList(), null) },
            { it.onError(SpeechRecognizer.ERROR_NO_MATCH) }
        )) {
            val session = session()
            session.onPartial("turn left", isSettled = true)
            session.onPartial("then")
            session.onPartial("then right")
            end(session)
            expect(
                "partial:turn left", "partial:turn left then", "partial:turn left then right",
                "final:turn left then right", "release", "finished"
            )
        }
    }

    @Test
    fun `partial results stay internal unless asked for`() {
        val session = RecognitionSession(engine, timer, events, interimResults = false)
        session.start()
        session.onPartial("turn left")
        session.stop()
        timer.advance(RecognitionSession.STOP_TIMEOUT_MS)
        expect("start", "processing", "stop", "final:turn left", "release", "finished")
    }

    @Test
    fun `partial results do not leak into the next round`() {
        val session = session(continuous = true)
        session.onPartial("one", isSettled = true)
        session.onResults(emptyList(), null)
        session.onPartial("two")
        session.stop()
        session.onResults(emptyList(), null)
        expect(
            "partial:one", "final:one", "start",
            "partial:two", "processing", "stop", "final:two", "release", "finished"
        )
    }

    @Test
    fun `the time limit ends the session and keeps its transcript`() {
        val session = session(maxDurationMs = 1_000)
        timer.advance(999)
        expect()
        timer.advance(1)
        expect("TIMEOUT", "processing", "stop")
        session.hear("turn left")
        expect("final:turn left", "release", "finished")
    }

    @Test
    fun `the time limit is forgotten when the session ends first`() {
        session(maxDurationMs = 1_000).hear("turn left")
        expect("processing", "final:turn left", "release", "finished")
        timer.advance(60_000)
        expect()
    }

    @Test
    fun `a continuous session goes on until it is stopped`() {
        val session = session(continuous = true, maxDurationMs = 60_000)
        for (sentence in listOf("one", "two")) {
            session.hear(sentence)
            assertFalse(session.isEnding)
            session.onListening()
            expect("processing", "final:$sentence", "start", "listening")
        }
        session.stop()
        session.onError(SpeechRecognizer.ERROR_NO_MATCH)
        // Not an error: the session did hear something.
        expect("processing", "stop", "release", "finished")
    }

    @Test
    fun `a recognizer still busy with the previous session gets another chance`() {
        for (error in listOf(
            SpeechRecognizer.ERROR_RECOGNIZER_BUSY,
            SpeechRecognizer.ERROR_SERVER_DISCONNECTED
        )) {
            val session = RecognitionSession(engine, timer, events).also { it.start() }
            session.onError(error)
            expect("start", "release")
            timer.advance(RecognitionSession.RETRY_DELAY_MS)
            session.onListening()
            session.hear("turn left")
            expect("start", "listening", "processing", "final:turn left", "release", "finished")
        }
    }

    @Test
    fun `a recognizer that stays busy is an error in the end`() {
        val session = RecognitionSession(engine, timer, events).also { it.start() }
        expect("start")
        repeat(RecognitionSession.MAX_FAILED_STARTS) {
            session.onError(SpeechRecognizer.ERROR_RECOGNIZER_BUSY)
            timer.advance(RecognitionSession.RETRY_DELAY_MS)
            expect("release", "start")
        }
        session.onError(SpeechRecognizer.ERROR_RECOGNIZER_BUSY)
        expect("BUSY", "release", "finished")
    }

    @Test
    fun `losing the recognizer halfway through is an error at once`() {
        val session = session()
        session.onError(SpeechRecognizer.ERROR_SERVER_DISCONNECTED)
        expect("RECOGNITION_FAILED", "release", "finished")
    }

    @Test
    fun `a session can be stopped while it waits for the recognizer`() {
        val session = RecognitionSession(engine, timer, events).also { it.start() }
        session.onError(SpeechRecognizer.ERROR_RECOGNIZER_BUSY)
        session.stop()
        expect("start", "release", "processing", "NO_SPEECH", "release", "finished")
        timer.advance(60_000)
        expect()
    }

    @Test
    fun `the time limit covers every round of a continuous session`() {
        val session = session(continuous = true, maxDurationMs = 1_000)
        timer.advance(400)
        session.hear("one")
        session.onListening()
        expect("processing", "final:one", "start", "listening")
        timer.advance(600)
        expect("TIMEOUT", "processing", "stop")
    }

    @Test
    fun `a continuous session gives up after too much silence`() {
        val session = session(continuous = true)
        repeat(RecognitionSession.MAX_SILENT_ROUNDS - 1) {
            session.onError(SpeechRecognizer.ERROR_NO_MATCH)
            expect("start")
        }
        session.onError(SpeechRecognizer.ERROR_SPEECH_TIMEOUT)
        expect("NO_SPEECH", "release", "finished")
    }

    @Test
    fun `an aborted session goes quietly`() {
        session(maxDurationMs = 1_000).abort()
        timer.advance(60_000)
        expect("release")
    }
}
