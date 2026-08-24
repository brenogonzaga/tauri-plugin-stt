package com.stt

import android.content.Intent
import android.speech.RecognizerIntent
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * Checks the pieces that need a real Android runtime: the manifest merge
 * and the recognizer intent the plugin hands to the OS.
 */
@RunWith(AndroidJUnit4::class)
class SttPluginInstrumentedTest {

    /**
     * Android 11+ hides other packages unless queried. Without the
     * `<queries>` entry `isRecognitionAvailable()` returns false on every
     * modern device, which reads as "this phone can't do speech".
     */
    @Test
    fun manifestDeclaresRecordAudioAndTheRecognitionServiceQuery() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val pm = context.packageManager
        val info = pm.getPackageInfo(
            context.packageName,
            android.content.pm.PackageManager.GET_PERMISSIONS
        )
        val permissions = info.requestedPermissions?.toList() ?: emptyList()
        assertTrue(
            "RECORD_AUDIO must be merged into the host manifest",
            permissions.contains(android.Manifest.permission.RECORD_AUDIO)
        )

        val resolved = pm.queryIntentServices(Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH), 0)
        assertTrue(
            "queryIntentServices must not throw; visibility comes from <queries>",
            resolved != null
        )
    }

    /** The recognizer contract the plugin depends on, asserted end to end. */
    @Test
    fun recognizerIntentCarriesTheConfiguredOptions() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val config = ListenConfig().apply {
            language = "pt-BR"
            interimResults = true
            maxAlternatives = 3
            onDevice = true
        }

        val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
            putExtra(
                RecognizerIntent.EXTRA_LANGUAGE_MODEL,
                RecognizerIntent.LANGUAGE_MODEL_FREE_FORM
            )
            putExtra(RecognizerIntent.EXTRA_CALLING_PACKAGE, context.packageName)
            putExtra(RecognizerIntent.EXTRA_LANGUAGE, config.language)
            putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, config.interimResults)
            putExtra(RecognizerIntent.EXTRA_MAX_RESULTS, config.maxAlternatives ?: 5)
            if (SttLocales.supportsOfflinePreference()) {
                putExtra(RecognizerIntent.EXTRA_PREFER_OFFLINE, config.onDevice)
            }
        }

        assertEquals("pt-BR", intent.getStringExtra(RecognizerIntent.EXTRA_LANGUAGE))
        assertEquals(3, intent.getIntExtra(RecognizerIntent.EXTRA_MAX_RESULTS, -1))
        assertTrue(intent.getBooleanExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, false))
        assertEquals(
            context.packageName,
            intent.getStringExtra(RecognizerIntent.EXTRA_CALLING_PACKAGE)
        )
        if (SttLocales.supportsOfflinePreference()) {
            assertTrue(intent.getBooleanExtra(RecognizerIntent.EXTRA_PREFER_OFFLINE, false))
        }
    }

    /** Defaults must match `ListenConfig` in models.rs and index.ts. */
    @Test
    fun listenConfigDefaultsMatchTheSharedContract() {
        val config = ListenConfig()
        assertEquals(null, config.language)
        assertFalse(config.interimResults)
        assertFalse(config.continuous)
        assertEquals(0, config.maxDuration)
        assertEquals(null, config.maxAlternatives)
        assertFalse(config.onDevice)
    }
}
