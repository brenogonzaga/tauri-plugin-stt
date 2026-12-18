import { addPluginListener, invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";

export interface ListenConfig {
  /** Language of the speech (e.g. "en-US", "pt-BR"). Desktop only uses the
   *  language part ("pt") and detects the language when this is omitted;
   *  mobile uses the full tag and defaults to the device language. */
  language?: string;
  /** Whether to return interim (partial) results.
   *  **Mobile only** — Whisper is not a streaming recognizer, so desktop
   *  emits a single final result on `stopListening()`. */
  interimResults?: boolean;
  /** Whether to keep listening after a final result.
   *  **Mobile only**, for the same reason as `interimResults`. */
  continuous?: boolean;
  /** Maximum duration to listen in milliseconds (0 = no limit). When it is
   *  reached a `TIMEOUT` error is emitted, followed by the transcript. */
  maxDuration?: number;
  /** How many `alternatives` to return with a final result. Default 0.
   *  **Mobile only** — Whisper returns the single best transcript. */
  maxAlternatives?: number;
  /** Prefer on-device recognition, which needs no network but may be less
   *  accurate. Falls back to server recognition when the language has no
   *  on-device model. Ignored on desktop — Whisper is always on-device. */
  onDevice?: boolean;
  /** Whether `RecognitionResult.audioData` should carry the captured
   *  utterance as base64 WAV. **Desktop only**; defaults to `true`.
   *  Set to `false` for long captures — a 10-minute recording is roughly
   *  26 MB of JSON on a single IPC message. */
  includeAudio?: boolean;
}

export type RecognitionState = "idle" | "listening" | "processing";

export interface RecognitionResult {
  transcript: string;
  isFinal: boolean;
  /** 0 to 1, when the engine reports it (mobile only). */
  confidence?: number;
  /** Other ways the utterance may be understood, likeliest first. Present
   *  when `ListenConfig.maxAlternatives` asks for them (mobile only). */
  alternatives?: string[];
  /** Base64-encoded WAV of the utterance (desktop only, opt-out via
   *  `ListenConfig.includeAudio`). */
  audioData?: string;
}

/**
 * Machine-readable error tag, shared by rejected commands (see
 * {@link isSttError}) and {@link onError} events.
 */
export type SttErrorCode =
  | "ALREADY_LISTENING"
  | "AUDIO_ERROR"
  | "BUSY"
  | "CANCELLED"
  | "CONFIG_ERROR"
  | "INSUFFICIENT_MEMORY"
  | "IO_ERROR"
  | "LANGUAGE_NOT_SUPPORTED"
  | "MODEL_NOT_INSTALLED"
  | "NETWORK_ERROR"
  | "NOT_AVAILABLE"
  | "NO_SPEECH"
  | "PERMISSION_DENIED"
  | "PLUGIN_ERROR"
  | "RECOGNITION_FAILED"
  | "SPEECH_PERMISSION_DENIED"
  | "TIMEOUT"
  | "UNKNOWN_MODEL";

export interface SttError {
  /** Error code for programmatic handling */
  code: SttErrorCode;
  /** Human-readable error message */
  message: string;
  /** What the operating system reported (mobile only) */
  details?: string;
}

/**
 * Narrows a caught command rejection to {@link SttError}.
 *
 * @example
 * ```ts
 * try {
 *   await startListening();
 * } catch (e) {
 *   if (isSttError(e) && e.code === "MODEL_NOT_INSTALLED") showModelManager();
 *   else throw e;
 * }
 * ```
 */
export function isSttError(value: unknown): value is SttError {
  return (
    typeof value === "object" &&
    value !== null &&
    typeof (value as SttError).code === "string" &&
    typeof (value as SttError).message === "string"
  );
}

export interface StateChangeEvent {
  state: RecognitionState;
  /** Whether the engine is ready to recognise (desktop only). */
  isAvailable?: boolean;
  /** The `language` the session was started with (desktop only). */
  language?: string;
}

export interface SupportedLanguage {
  code: string;
  name: string;
  /** Whether the active model understands it (desktop only). */
  installed?: boolean;
}

export interface AvailabilityResponse {
  available: boolean;
  reason?: string;
}

export interface SupportedLanguagesResponse {
  languages: SupportedLanguage[];
}

export type PermissionStatus = "granted" | "denied" | "unknown";

export interface PermissionResponse {
  microphone: PermissionStatus;
  speechRecognition: PermissionStatus;
}

/** Metadata for a single Whisper model in the catalogue. */
export interface WhisperModelInfo {
  /** Stable identifier (`tiny`, `tiny.en`, `base`, `base.en`, `small`, `small.en`, `medium`, `medium.en`, `large-v3-turbo`, `large-v3`). */
  id: string;
  /** Human-readable name shown in the model manager. */
  displayName: string;
  /** Approximate on-disk size in megabytes. */
  sizeMb: number;
  /** Approximate working-set memory in megabytes (whisper.cpp's published "required memory"). */
  requiredMemoryMb: number;
  /** Whether the binary is currently present in the app data dir. */
  installed: boolean;
  /** Whether this model is the one `startListening` will load. */
  active: boolean;
  /** Suggested default for first-time users (exactly one model carries this flag). */
  recommended: boolean;
  /** Short qualitative tier label (`fastest`, `balanced`, `most accurate`, ...). */
  tier: string;
  /** `"en"` for English-only models (`*.en`); absent for multilingual ones. */
  language?: string;
  /** `false` when the local machine doesn't have enough RAM/VRAM to load this model. */
  fitsInMemory: boolean;
  /** Power-user model (currently the `large` family); hidden unless `includeAdvanced` is true. */
  advanced: boolean;
}

export interface WhisperModelsResponse {
  /** Catalogue ordered from smallest to largest. Always empty on mobile. */
  models: WhisperModelInfo[];
  /** Id of the active model, if any is installed. */
  active?: string;
  /** Total bytes occupied by every installed model. */
  totalDiskBytes: number;
  /** Total physical RAM (in MB) the host machine reports. */
  systemMemoryMb: number;
}

export interface DownloadProgressEvent {
  status: "downloading" | "complete" | "error";
  /** Stable model identifier (e.g. `tiny.en`). */
  modelId: string;
  /** Underlying file name (e.g. `ggml-tiny.en.bin`). */
  model: string;
  /** 0–100; absent when the download failed. */
  progress?: number;
  /** Bytes downloaded so far (downloading only). */
  downloaded?: number;
  /** Total bytes if the server returned `Content-Length` (downloading only). */
  total?: number;
  /** Error message (error only). */
  message?: string;
}

/**
 * Starts a session. Every session ends with one final {@link onResult} or
 * one {@link onError}, followed by the `idle` state.
 *
 * Rejects with `MODEL_NOT_INSTALLED` when desktop has no Whisper model yet,
 * and with `PERMISSION_DENIED` without microphone access.
 */
export async function startListening(config?: ListenConfig): Promise<void> {
  await invoke("plugin:stt|start_listening", { config: config || {} });
}

/**
 * Stops the session. On desktop this is where transcription runs; the
 * final result arrives on {@link onResult}. Resolves without error when
 * no session is active.
 */
export async function stopListening(): Promise<void> {
  await invoke("plugin:stt|stop_listening");
}

export async function isAvailable(): Promise<AvailabilityResponse> {
  return await invoke("plugin:stt|is_available");
}

export async function getSupportedLanguages(): Promise<SupportedLanguagesResponse> {
  return await invoke("plugin:stt|get_supported_languages");
}

export async function checkPermission(): Promise<PermissionResponse> {
  return await invoke("plugin:stt|check_permission");
}

export async function requestPermission(): Promise<PermissionResponse> {
  return await invoke("plugin:stt|request_permission");
}

/** Lists the Whisper catalogue. Returns an empty list on mobile. */
export async function listModels(includeAdvanced = false): Promise<WhisperModelsResponse> {
  return await invoke("plugin:stt|list_models", { includeAdvanced });
}

/**
 * Downloads a model, reporting to {@link onDownloadProgress}. The first one
 * installed becomes active.
 * **Desktop only** — rejects with `NOT_AVAILABLE` on mobile.
 */
export async function installModel(id: string): Promise<void> {
  await invoke("plugin:stt|install_model", { id });
}

/**
 * Deletes a model, or cancels its download: the pending `installModel()`
 * then rejects with `CANCELLED`.
 * **Desktop only** — rejects with `NOT_AVAILABLE` on mobile.
 */
export async function removeModel(id: string): Promise<void> {
  await invoke("plugin:stt|remove_model", { id });
}

/** Selects the active model. **Desktop only** — rejects with `NOT_AVAILABLE` on mobile. */
export async function setActiveModel(id: string): Promise<void> {
  await invoke("plugin:stt|set_active_model", { id });
}

/**
 * Frees the memory taken by the Whisper model; the next session loads it
 * again. Rejects with `BUSY` during a session. No-op on mobile.
 */
export async function unloadModel(): Promise<void> {
  await invoke("plugin:stt|unload_model");
}

/** **Desktop only** — mobile has nothing to download. */
export async function onDownloadProgress(
  handler: (event: DownloadProgressEvent) => void,
): Promise<UnlistenFn> {
  return listenOnBoth("download-progress", handler);
}

export async function onResult(
  handler: (result: RecognitionResult) => void,
): Promise<UnlistenFn> {
  return listenOnBoth("result", handler);
}

export async function onStateChange(
  handler: (event: StateChangeEvent) => void,
): Promise<UnlistenFn> {
  return listenOnBoth("stateChange", handler);
}

export async function onError(
  handler: (error: SttError) => void,
): Promise<UnlistenFn> {
  return listenOnBoth("error", handler);
}

/**
 * Mobile delivers plugin events through a channel (`addPluginListener`);
 * desktop emits them as app-level events. Subscribing to both keeps a
 * single call site working on every platform.
 */
async function listenOnBoth<T>(
  event: string,
  handler: (payload: T) => void,
): Promise<UnlistenFn> {
  const pluginListener = await addPluginListener<T>("stt", event, handler);
  const unlisten = await listen<T>(`plugin:stt:${event}`, (received) =>
    handler(received.payload),
  );
  return () => {
    unlisten();
    void pluginListener.unregister();
  };
}
