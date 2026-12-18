package com.stt

/** Android's recognizer, as far as a session is concerned. */
interface SpeechEngine {
    /** Opens the microphone for one round, reporting to [session]. */
    fun start(session: RecognitionSession)

    /** Closes the microphone; what was heard is still transcribed. */
    fun stop()

    fun release()
}

/** Runs actions later, until [cancelAll] forgets the ones still waiting. */
interface Timer {
    fun after(delayMs: Long, action: () -> Unit)
    fun cancelAll()
}

interface SessionEvents {
    fun onState(state: String)
    fun onPartial(transcript: String)
    fun onFinal(transcript: String, confidence: Float?, alternatives: List<String>)
    fun onError(code: String, message: String, details: String?)

    /** The session is over and its engine released. */
    fun onFinished()
}

/**
 * One `startListening()`, from the microphone opening to the last word.
 *
 * Android's recognizer works in rounds, each hearing a single utterance and
 * ending with a result or an error. A session is one round or, when
 * [continuous], as many as it takes until it is stopped.
 *
 * Lives on the main thread, like the recognizer itself.
 */
class RecognitionSession(
    private val engine: SpeechEngine,
    private val timer: Timer,
    private val events: SessionEvents,
    private val interimResults: Boolean = true,
    private val continuous: Boolean = false,
    private val maxDurationMs: Long = 0,
) {
    private var state = ""
    private var isStopping = false
    private var isFinished = false
    private var isWaitingToRetry = false
    private var isMicrophoneOpen = false
    private var heardSpeech = false
    private var silentRounds = 0
    private var failedStarts = 0

    /** What this round has understood so far, and how much of it is settled. */
    private var partial = ""
    private var settled = ""
    private var partialConfidence: Float? = null

    /** Nothing more is being listened to, only transcribed. */
    val isEnding get() = isStopping || (!continuous && state == PROCESSING)

    fun start() {
        startRound()
        if (maxDurationMs > 0) {
            timer.after(maxDurationMs) {
                events.onError("TIMEOUT", "Time limit reached: maxDuration was reached", null)
                stop()
            }
        }
    }

    fun stop() {
        if (isStopping || isFinished) return
        isStopping = true
        timer.cancelAll()
        setState(PROCESSING)
        if (isWaitingToRetry) {
            onRoundWithoutResult()
            return
        }
        // Some recognizers never answer a stop when nothing was said.
        timer.after(STOP_TIMEOUT_MS) { onRoundWithoutResult() }
        engine.stop()
    }

    /** Ends the session on the spot, dropping what was being transcribed. */
    fun abort() {
        isFinished = true
        timer.cancelAll()
        engine.release()
    }

    // region Reported by the engine

    fun onListening() {
        isMicrophoneOpen = true
        failedStarts = 0
        if (!isStopping) setState(LISTENING)
    }

    fun onEndOfSpeech() = setState(PROCESSING)

    /** [isSettled] when the sentence is complete, though the round may go on. */
    fun onPartial(transcript: String, confidence: Float? = null, isSettled: Boolean = false) {
        if (isFinished || transcript.isBlank()) return
        partial = "$settled $transcript".trim()
        partialConfidence = confidence
        if (isSettled) settled = partial
        if (interimResults) events.onPartial(partial)
    }

    fun onResults(transcripts: List<String>, confidence: Float?) {
        if (isFinished) return
        if (transcripts.firstOrNull().isNullOrBlank()) {
            onRoundWithoutResult()
        } else {
            deliver(transcripts, confidence)
        }
    }

    fun onError(error: Int) {
        if (isFinished) return
        if (!isMicrophoneOpen && SttErrors.isTransient(error) && failedStarts < MAX_FAILED_STARTS) {
            retryStart()
            return
        }
        if (SttErrors.isSilence(error) || (isStopping && SttErrors.isInterruption(error))) {
            onRoundWithoutResult()
            return
        }
        events.onError(
            SttErrors.code(error),
            SttErrors.message(error),
            "Android error code: $error"
        )
        finish()
    }

    // endregion

    private fun startRound() {
        isMicrophoneOpen = false
        partial = ""
        settled = ""
        engine.start(this)
    }

    /** The recognizer is still busy letting go of whoever used it last. */
    private fun retryStart() {
        failedStarts++
        engine.release()
        if (isStopping) {
            onRoundWithoutResult()
            return
        }
        isWaitingToRetry = true
        timer.after(RETRY_DELAY_MS) {
            isWaitingToRetry = false
            startRound()
        }
    }

    private fun deliver(transcripts: List<String>, confidence: Float?) {
        heardSpeech = true
        silentRounds = 0
        events.onFinal(transcripts.first(), confidence, transcripts.drop(1))
        if (continuous && !isStopping) startRound() else finish()
    }

    /** Either nobody spoke, or the recognizer left it at the partial results. */
    private fun onRoundWithoutResult() {
        if (partial.isNotEmpty()) {
            deliver(listOf(partial), partialConfidence)
            return
        }
        silentRounds++
        if (continuous && !isStopping && silentRounds < MAX_SILENT_ROUNDS) {
            startRound()
            return
        }
        if (!heardSpeech) events.onError("NO_SPEECH", "No speech detected", null)
        finish()
    }

    private fun finish() {
        if (isFinished) return
        abort()
        events.onFinished()
    }

    private fun setState(next: String) {
        if (isFinished || state == next) return
        state = next
        events.onState(next)
    }

    companion object {
        const val LISTENING = "listening"
        const val PROCESSING = "processing"
        const val MAX_SILENT_ROUNDS = 3
        const val STOP_TIMEOUT_MS = 10_000L
        const val MAX_FAILED_STARTS = 3
        const val RETRY_DELAY_MS = 500L
    }
}
