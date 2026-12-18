package com.stt

import android.Manifest
import android.app.Activity
import android.speech.SpeechRecognizer
import app.tauri.PermissionState
import app.tauri.annotation.Command
import app.tauri.annotation.InvokeArg
import app.tauri.annotation.Permission
import app.tauri.annotation.PermissionCallback
import app.tauri.annotation.TauriPlugin
import app.tauri.plugin.Invoke
import app.tauri.plugin.JSArray
import app.tauri.plugin.JSObject
import app.tauri.plugin.Plugin

@InvokeArg
class ListenConfig {
    var language: String? = null
    var interimResults: Boolean = false
    var continuous: Boolean = false
    var maxDuration: Int = 0
    var maxAlternatives: Int = 0
    var onDevice: Boolean = false
}

/** Commands and recognizer callbacks all arrive on the main thread. */
@TauriPlugin(
    permissions = [
        Permission(strings = [Manifest.permission.RECORD_AUDIO], alias = "microphone")
    ]
)
class SttPlugin(activity: Activity) : Plugin(activity) {

    /** The plugin outlives its activity, so that is not what it holds on to. */
    private val context = activity.applicationContext

    private var session: RecognitionSession? = null

    /** A start that arrived while the previous session was being transcribed. */
    private var pendingStart: PendingStart? = null

    private class PendingStart(val invoke: Invoke, val config: ListenConfig)

    // region Commands

    @Command
    fun startListening(invoke: Invoke) {
        val config = invoke.parseArgs(ListenConfig::class.java)
        val current = session
        when {
            !SpeechRecognizer.isRecognitionAvailable(context) ->
                invoke.reject(UNAVAILABLE, "NOT_AVAILABLE")
            // Deliberately does not prompt: the dialog belongs to a user
            // action, and would resolve long after this call already failed.
            microphoneStatus() != "granted" -> invoke.reject(
                "Microphone permission required, call requestPermission() first",
                "PERMISSION_DENIED"
            )
            current == null -> begin(invoke, config)
            current.isEnding && pendingStart == null -> pendingStart = PendingStart(invoke, config)
            else -> invoke.reject("Already listening", "ALREADY_LISTENING")
        }
    }

    private fun begin(invoke: Invoke, config: ListenConfig) {
        val started = RecognitionSession(
            engine = AndroidSpeechEngine(context, config),
            timer = MainThreadTimer(),
            events = Events(),
            interimResults = config.interimResults,
            continuous = config.continuous,
            maxDurationMs = config.maxDuration.toLong()
        )
        try {
            started.start()
            session = started
            invoke.resolve()
        } catch (e: Exception) {
            started.abort()
            invoke.reject("Failed to start listening: ${e.message}", "RECOGNITION_FAILED", e)
        }
    }

    /** The transcript follows as a `result` event. */
    @Command
    fun stopListening(invoke: Invoke) {
        pendingStart?.invoke?.reject("Stopped before it began", "CANCELLED")
        pendingStart = null
        session?.stop()
        invoke.resolve()
    }

    @Command
    fun isAvailable(invoke: Invoke) {
        val available = SpeechRecognizer.isRecognitionAvailable(context)
        invoke.resolve(JSObject().apply {
            put("available", available)
            if (!available) put("reason", UNAVAILABLE)
        })
    }

    @Command
    fun getSupportedLanguages(invoke: Invoke) {
        RecognizerLanguages(context).query { codes ->
            val languages = JSArray()
            for (code in codes) {
                languages.put(JSObject().apply {
                    put("code", code)
                    put("name", SttLocales.displayName(code))
                })
            }
            invoke.resolve(JSObject().apply { put("languages", languages) })
        }
    }

    @Command
    fun checkPermission(invoke: Invoke) {
        val status = microphoneStatus()
        invoke.resolve(JSObject().apply {
            put("microphone", status)
            put("speechRecognition", status)
        })
    }

    @Command
    fun requestPermission(invoke: Invoke) {
        if (microphoneStatus() == "granted") {
            checkPermission(invoke)
        } else {
            requestPermissionForAlias("microphone", invoke, "permissionCallback")
        }
    }

    @PermissionCallback
    fun permissionCallback(invoke: Invoke) = checkPermission(invoke)

    // endregion

    private fun microphoneStatus(): String = when (getPermissionState("microphone")) {
        PermissionState.GRANTED -> "granted"
        PermissionState.DENIED -> "denied"
        else -> "unknown"
    }

    /** Delivers what happens in a session to the frontend. */
    private inner class Events : SessionEvents {
        override fun onState(state: String) =
            trigger("stateChange", JSObject().apply { put("state", state) })

        override fun onPartial(transcript: String) = trigger("result", JSObject().apply {
            put("transcript", transcript)
            put("isFinal", false)
        })

        override fun onFinal(transcript: String, confidence: Float?, alternatives: List<String>) =
            trigger("result", JSObject().apply {
                put("transcript", transcript)
                put("isFinal", true)
                confidence?.let { put("confidence", it.toDouble()) }
                if (alternatives.isNotEmpty()) put("alternatives", JSArray(alternatives))
            })

        override fun onError(code: String, message: String, details: String?) =
            trigger("error", JSObject().apply {
                put("code", code)
                put("message", message)
                details?.let { put("details", it) }
            })

        override fun onFinished() {
            session = null
            val next = pendingStart
            pendingStart = null
            next?.let { begin(it.invoke, it.config) }
            if (session == null) onState("idle")
        }
    }

    /** A recreated activity, after a font size change say, keeps listening. */
    override fun onDestroy(activity: androidx.appcompat.app.AppCompatActivity) {
        if (activity.isChangingConfigurations) return
        pendingStart = null
        session?.abort()
        session = null
    }

    private companion object {
        const val UNAVAILABLE =
            "This device has no speech recognition service. Install or enable the Google app."
    }
}
