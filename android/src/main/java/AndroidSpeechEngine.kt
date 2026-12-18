package com.stt

import android.content.Context
import android.content.Intent
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import java.util.Locale

/** The system's recognizer, set up for one session. */
class AndroidSpeechEngine(
    private val context: Context,
    private val config: ListenConfig,
    private val intent: Intent = recognizerIntent(context, config),
) : SpeechEngine {

    private var recognizer: SpeechRecognizer? = null

    override fun start(session: RecognitionSession) {
        val recognizer = recognizer
            ?: SpeechRecognizer.createSpeechRecognizer(context).also { recognizer = it }
        recognizer.setRecognitionListener(Forwarder(session))
        recognizer.startListening(intent)
    }

    override fun stop() {
        recognizer?.stopListening()
    }

    override fun release() {
        recognizer?.destroy()
        recognizer = null
    }

    private inner class Forwarder(private val session: RecognitionSession) : RecognitionListener {
        override fun onReadyForSpeech(params: Bundle?) = session.onListening()

        override fun onEndOfSpeech() = session.onEndOfSpeech()

        override fun onError(error: Int) = session.onError(error)

        override fun onPartialResults(partialResults: Bundle?) {
            val stable = transcripts(partialResults).firstOrNull().orEmpty()
            val unstable = partialResults?.getStringArrayList(UNSTABLE_TEXT)?.firstOrNull().orEmpty()
            session.onPartial(
                stable + unstable,
                confidence(partialResults),
                isSettled = partialResults?.getBoolean(IS_FINAL_RESULT) == true
            )
        }

        override fun onResults(results: Bundle?) = session.onResults(
            transcripts(results).take(config.maxAlternatives + 1),
            confidence(results)
        )

        override fun onBeginningOfSpeech() {}
        override fun onRmsChanged(rmsdB: Float) {}
        override fun onBufferReceived(buffer: ByteArray?) {}
        override fun onEvent(eventType: Int, params: Bundle?) {}
    }

    private fun transcripts(results: Bundle?): List<String> =
        results?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION).orEmpty()

    private fun confidence(results: Bundle?): Float? =
        results?.getFloatArray(SpeechRecognizer.CONFIDENCE_SCORES)?.firstOrNull()
            // Negative means the recognizer has none to give.
            ?.takeIf { it >= 0 }

    companion object {
        /** Pause that marks the end of an utterance; recognizers may ignore it. */
        private const val END_OF_SPEECH_SILENCE_MS = 3_000L

        // Google's recognizer, undocumented: the words it may still change its
        // mind about, and whether a partial result is actually the final one.
        private const val UNSTABLE_TEXT = "android.speech.extra.UNSTABLE_TEXT"
        private const val IS_FINAL_RESULT = "final_result"

        fun recognizerIntent(context: Context, config: ListenConfig): Intent =
            Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
                putExtra(
                    RecognizerIntent.EXTRA_LANGUAGE_MODEL,
                    RecognizerIntent.LANGUAGE_MODEL_FREE_FORM
                )
                putExtra(
                    RecognizerIntent.EXTRA_LANGUAGE,
                    config.language ?: Locale.getDefault().toLanguageTag()
                )
                // Omitting it is a usual cause of ERROR_CLIENT.
                putExtra(RecognizerIntent.EXTRA_CALLING_PACKAGE, context.packageName)
                // Always: they may be all there is, see RecognitionSession.
                putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
                putExtra(RecognizerIntent.EXTRA_MAX_RESULTS, config.maxAlternatives + 1)
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.M) {
                    putExtra(RecognizerIntent.EXTRA_PREFER_OFFLINE, config.onDevice)
                }
                putExtra(
                    RecognizerIntent.EXTRA_SPEECH_INPUT_COMPLETE_SILENCE_LENGTH_MILLIS,
                    END_OF_SPEECH_SILENCE_MS
                )
                putExtra(
                    RecognizerIntent.EXTRA_SPEECH_INPUT_POSSIBLY_COMPLETE_SILENCE_LENGTH_MILLIS,
                    END_OF_SPEECH_SILENCE_MS
                )
            }
    }
}

/** A handler of its own, so that cancelling never reaches anyone else's timers. */
class MainThreadTimer : Timer {
    private val handler = Handler(Looper.getMainLooper())

    override fun after(delayMs: Long, action: () -> Unit) {
        handler.postDelayed(action, delayMs)
    }

    override fun cancelAll() = handler.removeCallbacksAndMessages(null)
}
