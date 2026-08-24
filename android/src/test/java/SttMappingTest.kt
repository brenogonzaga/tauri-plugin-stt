package com.stt

import android.speech.SpeechRecognizer
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Exercises the real mapping the plugin uses. These are the values the
 * frontend branches on, so a silent drift here shows up as an untreatable
 * "UNKNOWN" in every consumer.
 */
class SttMappingTest {

    /** Every code the plugin can emit must exist in the shared TS union. */
    private val validCodes = setOf(
        "NONE", "NOT_AVAILABLE", "PERMISSION_DENIED", "SPEECH_PERMISSION_DENIED",
        "NETWORK_ERROR", "AUDIO_ERROR", "TIMEOUT", "NO_SPEECH",
        "LANGUAGE_NOT_SUPPORTED", "CANCELLED", "ALREADY_LISTENING",
        "NOT_LISTENING", "BUSY", "MODEL_NOT_INSTALLED", "UNKNOWN_MODEL",
        "INSUFFICIENT_MEMORY", "RECOGNITION_FAILED", "CONFIG_ERROR",
        "IO_ERROR", "PLUGIN_INVOKE_ERROR", "UNKNOWN"
    )

    @Test
    fun everyRecognizerErrorMapsIntoTheSharedVocabulary() {
        // 1..13 covers every SpeechRecognizer.ERROR_* through API 33.
        for (raw in 1..13) {
            val code = SttErrors.code(raw)
            assertTrue("error $raw produced unknown code '$code'", validCodes.contains(code))
        }
    }

    @Test
    fun knownErrorsMapToTheirSpecificCode() {
        assertEquals("AUDIO_ERROR", SttErrors.code(SpeechRecognizer.ERROR_AUDIO))
        assertEquals("NO_SPEECH", SttErrors.code(SpeechRecognizer.ERROR_NO_MATCH))
        assertEquals("BUSY", SttErrors.code(SpeechRecognizer.ERROR_RECOGNIZER_BUSY))
        assertEquals("NETWORK_ERROR", SttErrors.code(SpeechRecognizer.ERROR_NETWORK))
        assertEquals("NETWORK_ERROR", SttErrors.code(SpeechRecognizer.ERROR_SERVER))
        assertEquals("TIMEOUT", SttErrors.code(SpeechRecognizer.ERROR_SPEECH_TIMEOUT))
        assertEquals("TIMEOUT", SttErrors.code(SpeechRecognizer.ERROR_NETWORK_TIMEOUT))
        assertEquals(
            "PERMISSION_DENIED",
            SttErrors.code(SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS)
        )
    }

    /** ERROR_CLIENT used to fall through to UNKNOWN, hiding a dead mic. */
    @Test
    fun clientErrorIsReportedAsAudioNotUnknown() {
        assertEquals("AUDIO_ERROR", SttErrors.code(SpeechRecognizer.ERROR_CLIENT))
    }

    /** Codes 12/13 arrived in API 31; minSdk 21 still has to classify them. */
    @Test
    fun languageErrorsAreClassifiedOnOldMinSdk() {
        assertEquals("LANGUAGE_NOT_SUPPORTED", SttErrors.code(12))
        assertEquals("LANGUAGE_NOT_SUPPORTED", SttErrors.code(13))
    }

    @Test
    fun unrecognisedCodesDegradeToUnknownWithTheNumberKept() {
        assertEquals("UNKNOWN", SttErrors.code(9999))
        assertTrue(SttErrors.message(9999).contains("9999"))
    }

    @Test
    fun everyErrorHasANonEmptyMessage() {
        for (raw in 1..13) {
            assertTrue("error $raw has a blank message", SttErrors.message(raw).isNotBlank())
        }
    }

    /**
     * Only these two justify an automatic restart in continuous mode.
     * Restarting on ERROR_CLIENT loops against a broken audio device.
     */
    @Test
    fun onlyTransientErrorsTriggerAContinuousRestart() {
        assertTrue(SttErrors.isRecoverable(SpeechRecognizer.ERROR_NO_MATCH))
        assertTrue(SttErrors.isRecoverable(SpeechRecognizer.ERROR_SPEECH_TIMEOUT))
        assertFalse(SttErrors.isRecoverable(SpeechRecognizer.ERROR_CLIENT))
        assertFalse(SttErrors.isRecoverable(SpeechRecognizer.ERROR_AUDIO))
        assertFalse(SttErrors.isRecoverable(SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS))
    }

    @Test
    fun localeNamesResolveForRealTags() {
        assertTrue(SttLocales.displayName("pt-BR").isNotBlank())
        assertTrue(SttLocales.displayName("en-US").isNotBlank())
        // A real name, not the tag echoed back.
        assertTrue(SttLocales.displayName("en-US").length > "en-US".length)
    }

    @Test
    fun localeNamesFallBackToTheRawTag() {
        assertEquals("not a tag", SttLocales.displayName("not a tag"))
        assertEquals("", SttLocales.displayName(""))
    }
}
