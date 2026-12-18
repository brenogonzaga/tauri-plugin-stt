package com.stt

import android.Manifest
import android.content.Intent
import android.media.AudioFormat
import android.os.Bundle
import android.os.ParcelFileDescriptor
import android.os.ParcelFileDescriptor.AutoCloseOutputStream
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.filters.SdkSuppress
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.io.IOException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Locale
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import kotlin.concurrent.thread

/**
 * The device's own recognizer listening to the device's own synthesizer,
 * without a microphone in between. Skipped where either is missing.
 */
@RunWith(AndroidJUnit4::class)
@SdkSuppress(minSdkVersion = 33)
class RecognitionInstrumentedTest {

    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    private val context = instrumentation.targetContext

    private val log = mutableListOf<String>()
    private val finals = mutableListOf<String>()
    private val finished = CountDownLatch(1)

    private val events = object : SessionEvents {
        override fun onState(state: String) { log += state }
        override fun onPartial(transcript: String) { log += "partial $transcript" }
        override fun onFinal(transcript: String, confidence: Float?, alternatives: List<String>) {
            log += "final"
            finals += transcript
        }
        override fun onError(code: String, message: String, details: String?) {
            log += "$code $details"
        }
        override fun onFinished() = finished.countDown()
    }

    @Before
    fun prepare() {
        assumeTrue(SpeechRecognizer.isRecognitionAvailable(context))
        instrumentation.uiAutomation.grantRuntimePermission(
            context.packageName,
            Manifest.permission.RECORD_AUDIO
        )
    }

    @Test
    fun a_sentence_is_transcribed_and_ends_the_session() {
        listenTo("Open the window and turn off the kitchen light")
        assertTrue("took too long: $log", finished.await(30, TimeUnit.SECONDS))
        assertEquals("$log", 1, finals.size)
        assertTrue(finals[0], finals[0].contains("kitchen", ignoreCase = true))
        assertEquals("listening", log.first())
        assertTrue("$log", log.any { it.startsWith("partial") } && log.contains("processing"))
        assertEquals("$log", "final", log.last())
    }

    @Test
    fun stopping_transcribes_what_was_heard_so_far() {
        val session = listenTo("Open the window and turn off the kitchen light", silenceMs = 60_000)
        Thread.sleep(5_000)
        instrumentation.runOnMainSync { session.stop() }
        assertTrue("took too long: $log", finished.await(15, TimeUnit.SECONDS))
        assertEquals("$log", 1, finals.size)
        assertTrue(finals[0], finals[0].contains("window", ignoreCase = true))
    }

    private fun listenTo(text: String, silenceMs: Int = 5_000): RecognitionSession {
        val (samples, sampleRate) = synthesize(text)
        val (reading, writing) = ParcelFileDescriptor.createPipe()
        val config = ListenConfig().apply {
            language = "en-US"
            interimResults = true
        }
        val intent = AndroidSpeechEngine.recognizerIntent(context, config).hearing(reading, sampleRate)
        lateinit var session: RecognitionSession
        instrumentation.runOnMainSync {
            session = RecognitionSession(
                AndroidSpeechEngine(context, config, intent), MainThreadTimer(), events
            )
            session.start()
        }
        thread { speak(writing, samples + ByteArray(sampleRate * 2 / 1000 * silenceMs), sampleRate) }
        return session
    }

    private fun Intent.hearing(audio: ParcelFileDescriptor, sampleRate: Int) = apply {
        putExtra(RecognizerIntent.EXTRA_AUDIO_SOURCE, audio)
        putExtra(RecognizerIntent.EXTRA_AUDIO_SOURCE_CHANNEL_COUNT, 1)
        putExtra(RecognizerIntent.EXTRA_AUDIO_SOURCE_ENCODING, AudioFormat.ENCODING_PCM_16BIT)
        putExtra(RecognizerIntent.EXTRA_AUDIO_SOURCE_SAMPLING_RATE, sampleRate)
    }

    /** At the pace of real speech, until the recognizer hangs up. */
    private fun speak(pipe: ParcelFileDescriptor, samples: ByteArray, sampleRate: Int) {
        val tenth = sampleRate * 2 / 10
        try {
            AutoCloseOutputStream(pipe).use { output ->
                for (start in samples.indices step tenth) {
                    output.write(samples, start, minOf(tenth, samples.size - start))
                    Thread.sleep(100)
                }
            }
        } catch (_: IOException) {
        }
    }

    /** 16-bit mono samples and their rate. */
    private fun synthesize(text: String): Pair<ByteArray, Int> {
        val ready = CountDownLatch(1)
        var status = TextToSpeech.ERROR
        val tts = TextToSpeech(context) { status = it; ready.countDown() }
        val file = File.createTempFile("speech", ".wav", context.cacheDir)
        try {
            assumeTrue("no synthesizer", ready.await(20, TimeUnit.SECONDS) && status == TextToSpeech.SUCCESS)
            assumeTrue("no English voice", tts.setLanguage(Locale.US) >= TextToSpeech.LANG_AVAILABLE)
            val done = CountDownLatch(1)
            tts.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
                override fun onStart(id: String?) {}
                override fun onDone(id: String?) = done.countDown()
                @Deprecated("Deprecated in Java")
                override fun onError(id: String?) = done.countDown()
            })
            tts.synthesizeToFile(text, Bundle(), file, "speech")
            assumeTrue("nothing synthesized", done.await(30, TimeUnit.SECONDS))
            val wav = file.readBytes()
            assumeTrue("nothing synthesized", wav.size > WAV_HEADER)
            val sampleRate = ByteBuffer.wrap(wav).order(ByteOrder.LITTLE_ENDIAN).getInt(24)
            return wav.copyOfRange(WAV_HEADER, wav.size) to sampleRate
        } finally {
            tts.shutdown()
            file.delete()
        }
    }

    private companion object {
        const val WAV_HEADER = 44
    }
}
