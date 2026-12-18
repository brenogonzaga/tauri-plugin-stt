package com.stt

import android.speech.SpeechRecognizer
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class SttMappingTest {

    @Test
    fun `recognizer errors map to the shared vocabulary`() {
        val expected = mapOf(
            SpeechRecognizer.ERROR_NETWORK_TIMEOUT to "NETWORK_ERROR",
            SpeechRecognizer.ERROR_NETWORK to "NETWORK_ERROR",
            SpeechRecognizer.ERROR_AUDIO to "AUDIO_ERROR",
            SpeechRecognizer.ERROR_SERVER to "NETWORK_ERROR",
            SpeechRecognizer.ERROR_CLIENT to "AUDIO_ERROR",
            SpeechRecognizer.ERROR_SPEECH_TIMEOUT to "NO_SPEECH",
            SpeechRecognizer.ERROR_NO_MATCH to "NO_SPEECH",
            SpeechRecognizer.ERROR_RECOGNIZER_BUSY to "BUSY",
            SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS to "PERMISSION_DENIED",
            SpeechRecognizer.ERROR_TOO_MANY_REQUESTS to "BUSY",
            SpeechRecognizer.ERROR_SERVER_DISCONNECTED to "RECOGNITION_FAILED",
            SpeechRecognizer.ERROR_LANGUAGE_NOT_SUPPORTED to "LANGUAGE_NOT_SUPPORTED",
            SpeechRecognizer.ERROR_LANGUAGE_UNAVAILABLE to "LANGUAGE_NOT_SUPPORTED",
        )
        for ((error, code) in expected) {
            assertEquals("error $error", code, SttErrors.code(error))
            assertTrue("error $error", SttErrors.message(error).isNotBlank())
        }
    }

    @Test
    fun `an error from the future keeps its number`() {
        assertEquals("RECOGNITION_FAILED", SttErrors.code(9999))
        assertTrue(SttErrors.message(9999).contains("9999"))
    }

    @Test
    fun `only silence is worth another round`() {
        assertTrue(SttErrors.isSilence(SpeechRecognizer.ERROR_NO_MATCH))
        assertTrue(SttErrors.isSilence(SpeechRecognizer.ERROR_SPEECH_TIMEOUT))
        // Restarting on these would loop against a broken microphone.
        assertFalse(SttErrors.isSilence(SpeechRecognizer.ERROR_CLIENT))
        assertFalse(SttErrors.isSilence(SpeechRecognizer.ERROR_AUDIO))
    }

    @Test
    fun `locales have names, unknown tags name themselves`() {
        assertTrue(SttLocales.displayName("en-US").length > "en-US".length)
        assertEquals("not a tag", SttLocales.displayName("not a tag"))
        assertEquals("", SttLocales.displayName(""))
    }
}
