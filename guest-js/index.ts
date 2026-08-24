import { addPluginListener, invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";

export interface ListenConfig {
  /** Language code for recognition (e.g., "en-US", "pt-BR").
   *  Desktop only uses the language part ("pt"); mobile uses the full tag. */
  language?: string;
  /** Whether to return interim (partial) results.
   *  **Mobile only** — Whisper is not a streaming recognizer, so desktop
   *  emits a single final result on `stopListening()`. */
  interimResults?: boolean;
  /** Whether to keep listening after a final result.
   *  **Mobile only**, for the same reason as `interimResults`. */
  continuous?: boolean;
  /** Maximum duration to listen in milliseconds (0 = no limit). */
  maxDuration?: number;
  /** Maximum number of alternative transcriptions to ask the engine for.
   *  **Mobile only**; desktop always returns the single best transcript. */
  maxAlternatives?: number;
  /** Use on-device recognition only (iOS 13+, Android 6+; no network required).
   *  When true, recognition works offline but may be less accurate, and falls
   *  back to server recognition when unavailable for the language.
   *  Ignored on desktop — Whisper is always on-device. */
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
  confidence?: number;
  /** Base64-encoded WAV of the utterance (desktop only, opt-out via
   *  `ListenConfig.includeAudio`). */
  audioData?: string;
}

/**
 * Machine-readable error tag.
 *
 * Emitted both on `onError` events and on the `code` field of a rejected
 * command (see {@link isSttError}). Not every code can occur in both
 * places — model errors only come from commands, recognition errors only
 * from events.
 */
export type SttErrorCode =
  // Recognition / session (events)
  | "NONE"
  | "NOT_AVAILABLE"
  | "PERMISSION_DENIED"
  | "SPEECH_PERMISSION_DENIED"
  | "NETWORK_ERROR"
  | "AUDIO_ERROR"
  | "TIMEOUT"
  | "NO_SPEECH"
  | "LANGUAGE_NOT_SUPPORTED"
  | "CANCELLED"
  | "ALREADY_LISTENING"
  | "NOT_LISTENING"
  | "BUSY"
  // Model management (command rejections)
  | "MODEL_NOT_INSTALLED"
  | "UNKNOWN_MODEL"
  | "INSUFFICIENT_MEMORY"
  | "RECOGNITION_FAILED"
  | "CONFIG_ERROR"
  | "IO_ERROR"
  | "PLUGIN_INVOKE_ERROR"
  | "UNKNOWN";

export interface SttError {
  /** Error code for programmatic handling */
  code: SttErrorCode;
  /** Human-readable error message */
  message: string;
  /** Platform-specific error details */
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
  /** Language of the session that produced this state (desktop only). */
  language?: string | null;
}

export interface SupportedLanguage {
  code: string;
  name: string;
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
  /** `"en"` for English-optimised variants (`*.en`); `null` for multilingual models. */
  language?: string | null;
  /** `false` when the local machine doesn't have enough RAM/VRAM to load this model. */
  fitsInMemory: boolean;
  /** Power-user model (currently the `large` family); hidden unless `includeAdvanced` is true. */
  advanced: boolean;
}

export interface WhisperModelsResponse {
  /** Catalogue ordered from smallest to largest. Always empty on mobile. */
  models: WhisperModelInfo[];
  /** Currently active model id (`null` if none installed yet). */
  active?: string | null;
  /** Total bytes occupied by every installed model. */
  totalDiskBytes: number;
  /** Total physical RAM (in MB) the host machine reports. */
  systemMemoryMb: number;
}

/** Payload of `stt://download-progress` events. */
export interface DownloadProgressEvent {
  /** `downloading` | `complete` | `error` */
  status: "downloading" | "complete" | "error";
  /** Stable model identifier (e.g. `tiny.en`). */
  modelId?: string;
  /** Underlying file name (e.g. `ggml-tiny.en.bin`). */
  model: string;
  /** 0–100 percent. Only meaningful while `status === "downloading"` or `complete`. */
  progress?: number;
  /** Bytes downloaded so far (downloading only). */
  downloaded?: number;
  /** Total bytes if the server returned `Content-Length` (downloading only). */
  total?: number;
  /** Error message (error only). */
  message?: string;
}

/**
 * Starts a recording session.
 *
 * Rejects with an {@link SttError} whose `code` is `MODEL_NOT_INSTALLED`
 * when no Whisper model is available on desktop.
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

/** Downloads a model. **Desktop only** — rejects with `NOT_AVAILABLE` on mobile. */
export async function installModel(id: string): Promise<void> {
  await invoke("plugin:stt|install_model", { id });
}

/** Deletes a model. **Desktop only** — rejects with `NOT_AVAILABLE` on mobile. */
export async function removeModel(id: string): Promise<void> {
  await invoke("plugin:stt|remove_model", { id });
}

/** Selects the active model. **Desktop only** — rejects with `NOT_AVAILABLE` on mobile. */
export async function setActiveModel(id: string): Promise<void> {
  await invoke("plugin:stt|set_active_model", { id });
}

/** Releases the Whisper context from RAM. No-op on mobile. */
export async function unloadModel(): Promise<void> {
  await invoke("plugin:stt|unload_model");
}

export async function onDownloadProgress(
  handler: (event: DownloadProgressEvent) => void,
): Promise<UnlistenFn> {
  return await listen<DownloadProgressEvent>("stt://download-progress", (event) => {
    handler(event.payload);
  });
}

export async function onResult(
  handler: (result: RecognitionResult) => void,
): Promise<UnlistenFn> {
  return listenOnBoth<RecognitionResult>("result", "plugin:stt:result", handler);
}

export async function onStateChange(
  handler: (event: StateChangeEvent) => void,
): Promise<UnlistenFn> {
  return listenOnBoth<StateChangeEvent>("stateChange", "plugin:stt:stateChange", handler);
}

export async function onError(handler: (error: SttError) => void): Promise<UnlistenFn> {
  return listenOnBoth<SttError>("error", "plugin:stt:error", handler);
}

/**
 * Mobile delivers plugin events through a channel (`addPluginListener`);
 * desktop emits them as app-level events. Subscribing to both keeps a
 * single call site working on every platform.
 *
 * Only one of the two exists per platform — `register_listener` is an
 * Android/iOS command, so on desktop that subscription is expected to fail
 * and must not take the whole call down with it.
 */
async function listenOnBoth<T>(
  pluginEvent: string,
  appEvent: string,
  handler: (payload: T) => void,
): Promise<UnlistenFn> {
  const pluginListener = await addPluginListener<T>(
    "stt",
    pluginEvent,
    handler,
  ).catch(() => null);
  const unlisten = await listen<T>(appEvent, (event) => {
    handler(event.payload);
  });
  return () => {
    unlisten();
    void pluginListener?.unregister();
  };
}
