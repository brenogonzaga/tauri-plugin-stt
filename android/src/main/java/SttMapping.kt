package com.stt

import android.speech.SpeechRecognizer
import java.util.Locale

/** Android's recognizer errors in the plugin's shared vocabulary. */
object SttErrors {

    // Literals rather than the constants, which are newer than `minSdk`.
    private const val TOO_MANY_REQUESTS = 10
    private const val SERVER_DISCONNECTED = 11
    private const val LANGUAGE_NOT_SUPPORTED = 12
    private const val LANGUAGE_UNAVAILABLE = 13

    fun code(error: Int): String = when (error) {
        SpeechRecognizer.ERROR_AUDIO,
        // Usually a dead audio input.
        SpeechRecognizer.ERROR_CLIENT -> "AUDIO_ERROR"
        SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS -> "PERMISSION_DENIED"
        SpeechRecognizer.ERROR_NETWORK,
        SpeechRecognizer.ERROR_NETWORK_TIMEOUT,
        SpeechRecognizer.ERROR_SERVER -> "NETWORK_ERROR"
        SpeechRecognizer.ERROR_NO_MATCH,
        SpeechRecognizer.ERROR_SPEECH_TIMEOUT -> "NO_SPEECH"
        SpeechRecognizer.ERROR_RECOGNIZER_BUSY,
        TOO_MANY_REQUESTS -> "BUSY"
        LANGUAGE_NOT_SUPPORTED,
        LANGUAGE_UNAVAILABLE -> "LANGUAGE_NOT_SUPPORTED"
        else -> "RECOGNITION_FAILED"
    }

    fun message(error: Int): String = when (error) {
        SpeechRecognizer.ERROR_AUDIO -> "Audio recording error"
        SpeechRecognizer.ERROR_CLIENT -> "Audio input unavailable"
        SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS -> "Microphone permission required"
        SpeechRecognizer.ERROR_NETWORK -> "Network error"
        SpeechRecognizer.ERROR_NETWORK_TIMEOUT -> "Network timeout"
        SpeechRecognizer.ERROR_SERVER -> "The recognition server failed"
        SpeechRecognizer.ERROR_NO_MATCH,
        SpeechRecognizer.ERROR_SPEECH_TIMEOUT -> "No speech detected"
        SpeechRecognizer.ERROR_RECOGNIZER_BUSY -> "The recognition service is busy"
        TOO_MANY_REQUESTS -> "Too many requests to the recognition service"
        LANGUAGE_NOT_SUPPORTED -> "Language not supported"
        LANGUAGE_UNAVAILABLE -> "Language not downloaded yet"
        else -> "Recognition failed ($error)"
    }

    /** The recognizer worked, there was just nothing to recognize. */
    fun isSilence(error: Int): Boolean = code(error) == "NO_SPEECH"

    /** The recognizer is winding down and will be back in a moment. */
    fun isTransient(error: Int): Boolean =
        error == SpeechRecognizer.ERROR_RECOGNIZER_BUSY || error == SERVER_DISCONNECTED

    /** How some recognizers answer being stopped before anything was said. */
    fun isInterruption(error: Int): Boolean = error == SpeechRecognizer.ERROR_CLIENT
}

object SttLocales {

    /** Human-readable name for a BCP-47 tag, falling back to the tag. */
    fun displayName(code: String): String {
        val locale = Locale.forLanguageTag(code)
        val name = locale.getDisplayName(Locale.getDefault())
        return if (name.isBlank() || locale.toLanguageTag() == "und") code else name
    }
}
