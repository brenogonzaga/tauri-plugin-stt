package com.stt

import android.Manifest
import android.app.Activity
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import android.util.Log
import androidx.core.content.ContextCompat
import app.tauri.annotation.Command
import app.tauri.annotation.InvokeArg
import app.tauri.annotation.Permission
import app.tauri.annotation.PermissionCallback
import app.tauri.annotation.TauriPlugin
import app.tauri.plugin.Invoke
import app.tauri.plugin.JSObject
import app.tauri.plugin.Plugin
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean

@InvokeArg
class ListenConfig {
    var language: String? = null
    var interimResults: Boolean = false
    var continuous: Boolean = false
    var maxDuration: Int = 0
    var maxAlternatives: Int? = null
    var onDevice: Boolean = false
}

@TauriPlugin(
    permissions = [
        Permission(strings = [Manifest.permission.RECORD_AUDIO], alias = "microphone")
    ]
)
class SttPlugin(private val activity: Activity) : Plugin(activity) {

    private var speechRecognizer: SpeechRecognizer? = null

    /** Read from the IPC thread, written from the UI thread. */
    @Volatile
    private var isListening = false

    private var currentLanguage: String? = null

    private var maxDurationRunnable: Runnable? = null
    private val mainHandler = Handler(Looper.getMainLooper())

    private var consecutiveErrors = 0
    private var lastErrorTime = 0L

    private val prefs by lazy {
        activity.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
    }

    companion object {
        private const val TAG = "SttPlugin"
        private const val MAX_CONSECUTIVE_ERRORS = 3
        private const val RESTART_DELAY_MS = 500L
        private const val ERROR_RESET_TIME_MS = 30_000L
        private const val LANGUAGE_QUERY_TIMEOUT_MS = 2_000L
        private const val PREFS_NAME = "tauri-plugin-stt"
        private const val KEY_MIC_REQUESTED = "microphone-requested"
    }

    init {
        activity.runOnUiThread {
            if (SpeechRecognizer.isRecognitionAvailable(activity)) {
                speechRecognizer = SpeechRecognizer.createSpeechRecognizer(activity)
            } else {
                Log.w(TAG, "Speech recognition not available; install the Google app")
            }
        }
    }

    override fun onDestroy(activity: androidx.appcompat.app.AppCompatActivity) {
        super.onDestroy(activity)
        cleanup()
    }

    fun cleanup() {
        cancelMaxDurationTimer()
        mainHandler.removeCallbacksAndMessages(null)
        consecutiveErrors = 0
        lastErrorTime = 0L
        isListening = false
        activity.runOnUiThread {
            speechRecognizer?.destroy()
            speechRecognizer = null
        }
    }

    // region Commands

    @Command
    fun startListening(invoke: Invoke) {
        val config = invoke.parseArgs(ListenConfig::class.java)

        if (!hasMicPermission()) {
            invoke.reject("Microphone permission required. Call requestPermission() first.")
            return
        }
        if (!SpeechRecognizer.isRecognitionAvailable(activity)) {
            invoke.reject("Speech recognition not available on this device. Please install the Google app.")
            return
        }
        if (isListening) {
            invoke.reject("Already listening")
            return
        }

        activity.runOnUiThread {
            if (speechRecognizer == null) {
                speechRecognizer = SpeechRecognizer.createSpeechRecognizer(activity)
            }
            val recognizer = speechRecognizer
            if (recognizer == null) {
                invoke.reject("Speech recognition not available")
                return@runOnUiThread
            }

            val intent = createRecognizerIntent(config)
            currentLanguage = config.language ?: Locale.getDefault().toLanguageTag()

            try {
                recognizer.setRecognitionListener(SessionListener(config, intent))
                // Claimed before `startListening` rather than in
                // `onReadyForSpeech`: that callback is asynchronous, so two
                // rapid calls would both pass the guard above and install
                // two listeners on one recognizer.
                isListening = true
                recognizer.startListening(intent)
                scheduleMaxDurationTimer(config)
                invoke.resolve()
            } catch (e: Exception) {
                isListening = false
                cancelMaxDurationTimer()
                invoke.reject("Failed to start listening: ${e.message}")
            }
        }
    }

    @Command
    fun stopListening(invoke: Invoke) {
        cancelMaxDurationTimer()
        mainHandler.removeCallbacksAndMessages(null)
        consecutiveErrors = 0

        activity.runOnUiThread {
            try {
                val wasListening = isListening
                isListening = false
                speechRecognizer?.stopListening()
                if (wasListening) {
                    emitState("idle")
                }
                invoke.resolve()
            } catch (e: Exception) {
                invoke.reject("Failed to stop listening: ${e.message}")
            }
        }
    }

    @Command
    fun isAvailable(invoke: Invoke) {
        val result = JSObject()
        val available = SpeechRecognizer.isRecognitionAvailable(activity)
        result.put("available", available)
        if (!available) {
            result.put(
                "reason",
                "Speech recognition not available on this device. Install the Google app or enable voice input."
            )
        }
        invoke.resolve(result)
    }

    /**
     * Asks the installed recognition service which languages it actually
     * supports. Enumerating `Locale.getAvailableLocales()` instead would
     * list ~800 JVM locales that have nothing to do with the recognizer,
     * letting the user pick one that always fails with ERROR_NO_MATCH.
     */
    @Command
    fun getSupportedLanguages(invoke: Invoke) {
        val answered = AtomicBoolean(false)
        val fallback = Runnable {
            if (answered.compareAndSet(false, true)) {
                invoke.resolve(languagesPayload(listOf(Locale.getDefault().toLanguageTag())))
            }
        }
        mainHandler.postDelayed(fallback, LANGUAGE_QUERY_TIMEOUT_MS)

        val receiver = object : BroadcastReceiver() {
            override fun onReceive(context: Context, received: Intent) {
                if (!answered.compareAndSet(false, true)) return
                mainHandler.removeCallbacks(fallback)
                val extras = getResultExtras(true) ?: Bundle()
                val codes = extras.getStringArrayList(RecognizerIntent.EXTRA_SUPPORTED_LANGUAGES)
                    ?: extras.getString(RecognizerIntent.EXTRA_LANGUAGE_PREFERENCE)
                        ?.let { arrayListOf(it) }
                    ?: arrayListOf(Locale.getDefault().toLanguageTag())
                invoke.resolve(languagesPayload(codes))
            }
        }

        try {
            activity.sendOrderedBroadcast(
                Intent(RecognizerIntent.ACTION_GET_LANGUAGE_DETAILS),
                null, receiver, null, Activity.RESULT_OK, null, null
            )
        } catch (e: Exception) {
            Log.w(TAG, "Language details broadcast failed: ${e.message}")
            if (answered.compareAndSet(false, true)) {
                mainHandler.removeCallbacks(fallback)
                invoke.resolve(languagesPayload(listOf(Locale.getDefault().toLanguageTag())))
            }
        }
    }

    @Command
    fun checkPermission(invoke: Invoke) {
        invoke.resolve(permissionResult(currentMicStatus()))
    }

    @Command
    fun requestPermission(invoke: Invoke) {
        if (hasMicPermission()) {
            invoke.resolve(permissionResult("granted"))
            return
        }
        // Routed through Tauri's permission machinery. Calling
        // `ActivityCompat.requestPermissions` directly leaves the result on
        // `Activity.onRequestPermissionsResult`, which this plugin never
        // receives — the invoke would then never resolve.
        prefs.edit().putBoolean(KEY_MIC_REQUESTED, true).apply()
        requestPermissionForAlias("microphone", invoke, "micPermissionCallback")
    }

    @PermissionCallback
    fun micPermissionCallback(invoke: Invoke) {
        invoke.resolve(permissionResult(currentMicStatus()))
    }

    // endregion

    // region Recognition session

    private inner class SessionListener(
        private val config: ListenConfig,
        private val intent: Intent
    ) : RecognitionListener {

        override fun onReadyForSpeech(params: Bundle?) {
            emitState("listening")
        }

        override fun onBeginningOfSpeech() {
            // Still capturing — "processing" belongs to onEndOfSpeech.
        }

        override fun onRmsChanged(rmsdB: Float) {}

        override fun onBufferReceived(buffer: ByteArray?) {}

        override fun onEndOfSpeech() {
            emitState("processing")
        }

        override fun onError(error: Int) {
            cancelMaxDurationTimer()

            val now = System.currentTimeMillis()
            if (now - lastErrorTime > ERROR_RESET_TIME_MS) {
                consecutiveErrors = 0
            }
            lastErrorTime = now
            consecutiveErrors++

            if (config.continuous && SttErrors.isRecoverable(error) &&
                consecutiveErrors < MAX_CONSECUTIVE_ERRORS
            ) {
                restartAfterDelay()
                return
            }

            isListening = false
            consecutiveErrors = 0

            val event = JSObject()
            event.put("code", SttErrors.code(error))
            event.put("message", SttErrors.message(error))
            event.put("details", "Android error code: $error")
            trigger("error", event)
            emitState("idle")
        }

        override fun onResults(results: Bundle?) {
            // The session ended: whatever remains of maxDuration is moot.
            // Leaving it armed fires a spurious TIMEOUT error seconds after
            // a perfectly good transcript.
            cancelMaxDurationTimer()

            val shouldContinue = config.continuous && isListening
            isListening = false

            val matches = results?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)
            val confidences = results?.getFloatArray(SpeechRecognizer.CONFIDENCE_SCORES)

            if (!matches.isNullOrEmpty()) {
                consecutiveErrors = 0
                val event = JSObject()
                event.put("transcript", matches[0])
                event.put("isFinal", true)
                confidences?.firstOrNull()?.let { event.put("confidence", it.toDouble()) }
                trigger("result", event)
            }

            if (shouldContinue) {
                isListening = true
                restartAfterDelay()
            } else {
                emitState("idle")
            }
        }

        override fun onPartialResults(partialResults: Bundle?) {
            if (!config.interimResults) return
            val matches = partialResults?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)
            if (matches.isNullOrEmpty()) return
            val event = JSObject()
            event.put("transcript", matches[0])
            event.put("isFinal", false)
            trigger("result", event)
        }

        override fun onEvent(eventType: Int, params: Bundle?) {}

        private fun restartAfterDelay() {
            mainHandler.postDelayed({
                if (isListening) {
                    speechRecognizer?.startListening(intent)
                    scheduleMaxDurationTimer(config)
                }
            }, RESTART_DELAY_MS)
        }
    }

    private fun scheduleMaxDurationTimer(config: ListenConfig) {
        cancelMaxDurationTimer()
        if (config.maxDuration <= 0) return
        val runnable = Runnable {
            if (!isListening) return@Runnable
            isListening = false
            speechRecognizer?.stopListening()
            emitState("idle")
            val event = JSObject()
            event.put("code", "TIMEOUT")
            event.put("message", "Max duration reached")
            event.put("details", "Recognition stopped after maxDuration limit")
            trigger("error", event)
        }
        maxDurationRunnable = runnable
        mainHandler.postDelayed(runnable, config.maxDuration.toLong())
    }

    private fun cancelMaxDurationTimer() {
        maxDurationRunnable?.let { mainHandler.removeCallbacks(it) }
        maxDurationRunnable = null
    }

    private fun createRecognizerIntent(config: ListenConfig): Intent {
        return Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
            putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
            // Identifies the app to Google's services; omitting it is the
            // usual cause of ERROR_CLIENT.
            putExtra(RecognizerIntent.EXTRA_CALLING_PACKAGE, activity.packageName)

            val language = config.language ?: Locale.getDefault().toLanguageTag()
            putExtra(RecognizerIntent.EXTRA_LANGUAGE, language)
            putExtra(RecognizerIntent.EXTRA_LANGUAGE_PREFERENCE, language)

            putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, config.interimResults)
            putExtra(RecognizerIntent.EXTRA_MAX_RESULTS, config.maxAlternatives ?: 5)
            if (SttLocales.supportsOfflinePreference()) {
                putExtra(RecognizerIntent.EXTRA_PREFER_OFFLINE, config.onDevice)
            }
            putExtra(RecognizerIntent.EXTRA_SECURE, true)

            putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_COMPLETE_SILENCE_LENGTH_MILLIS, 3000L)
            putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_POSSIBLY_COMPLETE_SILENCE_LENGTH_MILLIS, 3000L)
            putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_MINIMUM_LENGTH_MILLIS, 1000L)
        }
    }

    // endregion

    // region Helpers

    private fun emitState(state: String) {
        val event = JSObject()
        event.put("state", state)
        trigger("stateChange", event)
    }

    private fun hasMicPermission(): Boolean =
        ContextCompat.checkSelfPermission(activity, Manifest.permission.RECORD_AUDIO) ==
            PackageManager.PERMISSION_GRANTED

    /**
     * `shouldShowRequestPermissionRationale` returns false both for "never
     * asked" and "permanently denied", so it cannot separate them on its
     * own. Remembering that we asked makes the distinction, and keeps the
     * result inside the three states the API declares.
     */
    private fun currentMicStatus(): String = when {
        hasMicPermission() -> "granted"
        prefs.getBoolean(KEY_MIC_REQUESTED, false) -> "denied"
        else -> "unknown"
    }

    private fun permissionResult(status: String) = JSObject().apply {
        put("microphone", status)
        put("speechRecognition", status)
    }

    private fun languagesPayload(codes: List<String>): JSObject {
        val array = org.json.JSONArray()
        for (code in codes.distinct()) {
            array.put(JSObject().apply {
                put("code", code)
                put("name", SttLocales.displayName(code))
            })
        }
        return JSObject().apply { put("languages", array) }
    }

    // endregion
}
