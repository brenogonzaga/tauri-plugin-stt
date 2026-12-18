package com.stt

import android.Manifest
import android.content.pm.PackageManager
import android.speech.RecognizerIntent
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.util.Locale
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

/** Checks the parts that only exist on a real Android runtime. */
@RunWith(AndroidJUnit4::class)
class SttPluginInstrumentedTest {

    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    private val context = instrumentation.targetContext

    @Test
    fun plugin_manifest_contributes_the_record_audio_permission() {
        val info = context.packageManager.getPackageInfo(
            context.packageName,
            PackageManager.GET_PERMISSIONS
        )
        assertTrue(info.requestedPermissions!!.contains(Manifest.permission.RECORD_AUDIO))
    }

    @Test
    fun the_recognizer_intent_carries_the_configuration() {
        val intent = AndroidSpeechEngine.recognizerIntent(context, ListenConfig().apply {
            language = "pt-BR"
            maxAlternatives = 3
            onDevice = true
        })
        assertEquals("pt-BR", intent.getStringExtra(RecognizerIntent.EXTRA_LANGUAGE))
        assertEquals(4, intent.getIntExtra(RecognizerIntent.EXTRA_MAX_RESULTS, 0))
        assertTrue(intent.getBooleanExtra(RecognizerIntent.EXTRA_PREFER_OFFLINE, false))
    }

    @Test
    fun by_default_one_transcript_in_the_device_language_is_asked_for() {
        val intent = AndroidSpeechEngine.recognizerIntent(context, ListenConfig())
        assertEquals(
            Locale.getDefault().toLanguageTag(),
            intent.getStringExtra(RecognizerIntent.EXTRA_LANGUAGE)
        )
        assertEquals(1, intent.getIntExtra(RecognizerIntent.EXTRA_MAX_RESULTS, 0))
        assertFalse(intent.getBooleanExtra(RecognizerIntent.EXTRA_PREFER_OFFLINE, true))
    }

    @Test
    fun the_languages_are_always_answered() {
        val answered = CountDownLatch(1)
        var languages: List<String>? = null
        instrumentation.runOnMainSync {
            RecognizerLanguages(context).query {
                languages = it
                answered.countDown()
            }
        }
        assertTrue(answered.await(5, TimeUnit.SECONDS))
        assertNotNull(languages)
        assertTrue(languages!!.isNotEmpty())
        assertEquals(languages!!.distinct(), languages)
    }
}
