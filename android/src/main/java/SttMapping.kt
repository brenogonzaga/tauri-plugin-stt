package com.stt

import android.os.Build
import android.speech.SpeechRecognizer
import java.util.Locale

/**
 * Translation of Android recognizer errors into the plugin's shared
 * `SttErrorCode` vocabulary.
 *
 * Kept out of [SttPlugin] so it can be exercised by plain JVM unit tests —
 * the plugin class needs an `Activity` and cannot be constructed there.
 */
object SttErrors {

    fun code(errorCode: Int): String = when (errorCode) {
        SpeechRecognizer.ERROR_AUDIO -> "AUDIO_ERROR"
        // Usually a dead audio input rather than a generic fault, so it is
        // more actionable as AUDIO_ERROR than as UNKNOWN.
        SpeechRecognizer.ERROR_CLIENT -> "AUDIO_ERROR"
        SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS -> "PERMISSION_DENIED"
        SpeechRecognizer.ERROR_NETWORK -> "NETWORK_ERROR"
        SpeechRecognizer.ERROR_NETWORK_TIMEOUT -> "TIMEOUT"
        SpeechRecognizer.ERROR_NO_MATCH -> "NO_SPEECH"
        SpeechRecognizer.ERROR_RECOGNIZER_BUSY -> "BUSY"
        SpeechRecognizer.ERROR_SERVER -> "NETWORK_ERROR"
        SpeechRecognizer.ERROR_SPEECH_TIMEOUT -> "TIMEOUT"
        LANGUAGE_NOT_SUPPORTED, LANGUAGE_UNAVAILABLE -> "LANGUAGE_NOT_SUPPORTED"
        else -> "UNKNOWN"
    }

    fun message(errorCode: Int): String = when (errorCode) {
        SpeechRecognizer.ERROR_AUDIO -> "Audio recording error"
        SpeechRecognizer.ERROR_CLIENT -> "Client side error (audio input unavailable)"
        SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS -> "Insufficient permissions"
        SpeechRecognizer.ERROR_NETWORK -> "Network error"
        SpeechRecognizer.ERROR_NETWORK_TIMEOUT -> "Network timeout"
        SpeechRecognizer.ERROR_NO_MATCH -> "No speech detected"
        SpeechRecognizer.ERROR_RECOGNIZER_BUSY -> "Recognition service busy"
        SpeechRecognizer.ERROR_SERVER -> "Server error"
        SpeechRecognizer.ERROR_SPEECH_TIMEOUT -> "No speech input"
        LANGUAGE_NOT_SUPPORTED -> "Language not supported"
        LANGUAGE_UNAVAILABLE -> "Language pack not downloaded"
        else -> "Unknown error ($errorCode)"
    }

    /** `true` when retrying the same session has a chance of succeeding. */
    fun isRecoverable(errorCode: Int): Boolean =
        errorCode == SpeechRecognizer.ERROR_NO_MATCH ||
            errorCode == SpeechRecognizer.ERROR_SPEECH_TIMEOUT

    // Literals rather than the constants: both were added in API 31 while
    // `minSdk` is 21, and a `when` branch cannot be version-guarded.
    private const val LANGUAGE_NOT_SUPPORTED = 12
    private const val LANGUAGE_UNAVAILABLE = 13
}

object SttLocales {

    /** Human-readable name for a BCP-47 tag, falling back to the tag. */
    fun displayName(code: String): String {
        val locale = Locale.forLanguageTag(code)
        val name = locale.getDisplayName(Locale.getDefault())
        return if (name.isBlank() || locale.toLanguageTag() == "und") code else name
    }

    /** `EXTRA_PREFER_OFFLINE` only exists from API 23 onwards. */
    fun supportsOfflinePreference(): Boolean =
        Build.VERSION.SDK_INT >= Build.VERSION_CODES.M
}
