package com.stt

import android.app.Activity
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.os.Build
import android.os.Bundle
import android.speech.RecognitionSupport
import android.speech.RecognitionSupportCallback
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import android.util.Log
import androidx.annotation.RequiresApi
import androidx.core.content.ContextCompat
import java.util.Locale

/**
 * The languages the installed recognizer understands, as BCP-47 tags.
 *
 * `Locale.getAvailableLocales()` is no substitute: it lists hundreds of
 * locales that have nothing to do with the recognizer. Must be used on the
 * main thread.
 */
class RecognizerLanguages(private val context: Context) {

    private val timer = MainThreadTimer()
    private var onAnswer: ((List<String>) -> Unit)? = null

    /** Calls back exactly once, with the device language if nobody answers. */
    fun query(callback: (List<String>) -> Unit) {
        onAnswer = callback
        timer.after(TIMEOUT_MS) { answer(emptyList()) }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            askRecognizer()
        } else {
            askSearchApp()
        }
    }

    private fun answer(languages: List<String>) {
        val callback = onAnswer ?: return
        onAnswer = null
        timer.cancelAll()
        callback(languages.distinct().sorted().ifEmpty { listOf(Locale.getDefault().toLanguageTag()) })
    }

    @RequiresApi(Build.VERSION_CODES.TIRAMISU)
    private fun askRecognizer() {
        val recognizer = SpeechRecognizer.createSpeechRecognizer(context)
        recognizer.checkRecognitionSupport(
            Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH),
            ContextCompat.getMainExecutor(context),
            object : RecognitionSupportCallback {
                override fun onSupportResult(support: RecognitionSupport) {
                    recognizer.destroy()
                    val languages = support.onlineLanguages +
                        support.installedOnDeviceLanguages +
                        support.supportedOnDeviceLanguages
                    if (languages.isEmpty()) askSearchApp() else answer(languages)
                }

                override fun onError(error: Int) {
                    Log.w(TAG, "The recognizer does not tell its languages ($error)")
                    recognizer.destroy()
                    askSearchApp()
                }
            }
        )
    }

    private fun askSearchApp() {
        val receiver = object : BroadcastReceiver() {
            override fun onReceive(context: Context, intent: Intent) {
                val extras = getResultExtras(false) ?: Bundle.EMPTY
                answer(
                    extras.getStringArrayList(RecognizerIntent.EXTRA_SUPPORTED_LANGUAGES).orEmpty()
                )
            }
        }
        val intent = RecognizerIntent.getVoiceDetailsIntent(context)
            ?: Intent(RecognizerIntent.ACTION_GET_LANGUAGE_DETAILS)
        context.sendOrderedBroadcast(intent, null, receiver, null, Activity.RESULT_OK, null, null)
    }

    private companion object {
        const val TAG = "SttPlugin"
        const val TIMEOUT_MS = 3_000L
    }
}
