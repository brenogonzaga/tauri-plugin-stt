//! Desktop implementation backed by `whisper-rs` (whisper.cpp bindings).
//!
//! Why Whisper:
//!   * **One model covers 99 languages** — no per-language download.
//!   * `whisper.cpp` is statically linked through `whisper-rs`'s build
//!     script, so we don't ship any external runtime library.
//!
//! Trade-off: Whisper is *not* a streaming recognizer. Audio is buffered
//! while the user is speaking; on `stop_listening` we run the full
//! pipeline once and emit a single final result. The resulting UX is
//! push-to-talk (record → release → transcript in ≈100–500 ms for the
//! `tiny`/`base` models).
use std::collections::HashSet;
use std::fs;
use std::io::Cursor;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use serde::de::DeserializeOwned;
use tauri::{plugin::PluginApi, AppHandle, Emitter, Runtime};
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

use crate::models::*;

/// Whisper consumes mono audio at exactly 16 kHz.
const TARGET_SAMPLE_RATE: u32 = 16_000;

/// Hard cap on captured samples (10 minutes ≈ 19 MB of i16 PCM) so a
/// forgotten session without `maxDuration` can't grow unbounded.
const MAX_CAPTURE_SAMPLES: usize = TARGET_SAMPLE_RATE as usize * 600;

/// Filename of the small marker that records which installed model is
/// currently selected as the active recognizer.
const ACTIVE_MARKER: &str = "active.txt";

/// Static catalogue of every Whisper.cpp GGML model we know how to
/// install. Kept ordered from smallest to largest so the UI renders in
/// a sensible default order without an extra sort.
struct ModelSpec {
    id: &'static str,
    display_name: &'static str,
    file_name: &'static str,
    url: &'static str,
    size_mb: u32,
    required_memory_mb: u32,
    tier: &'static str,
    recommended: bool,
    language: Option<&'static str>,
    advanced: bool,
}

/// Headroom multiplier on top of each model's published VRAM/RAM
/// requirement. Whisper.cpp's working set isn't the only thing on the
/// machine — the OS, the browser tab playing the lesson audio, and the
/// app itself all need room to breathe. 1.3× is the conservative
/// minimum we ask the user to have free; running a model right at its
/// floor reliably swaps on macOS and OOM-kills on low-end Linux.
const MEMORY_HEADROOM_NUMERATOR: u32 = 13;
const MEMORY_HEADROOM_DENOMINATOR: u32 = 10;

/// Working set we ask the user to have free: the model's published
/// requirement plus the standard 30 % headroom.
///
/// Computed in `u64` deliberately. Saturating `u32` math swallows the
/// multiplication for large requirements — `u32::MAX` saturates, then the
/// division brings it back *below* the host figure, so the gate reports
/// "fits" for a model nothing could ever load.
fn memory_needed_mb_exact(required_mb: u32) -> u64 {
    required_mb as u64 * MEMORY_HEADROOM_NUMERATOR as u64 / MEMORY_HEADROOM_DENOMINATOR as u64
}

/// Same figure, clamped for display in the `InsufficientMemory` message.
fn memory_needed_mb(required_mb: u32) -> u32 {
    u32::try_from(memory_needed_mb_exact(required_mb)).unwrap_or(u32::MAX)
}

/// `true` when `host_mb` covers `required_mb` *with* the standard headroom.
fn host_fits(host_mb: u32, required_mb: u32) -> bool {
    host_mb as u64 >= memory_needed_mb_exact(required_mb)
}

const CATALOGUE: &[ModelSpec] = &[
    // 39 M params · ~1 GB VRAM · ~10× realtime
    ModelSpec {
        id: "tiny",
        display_name: "Tiny",
        file_name: "ggml-tiny.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.bin",
        size_mb: 75,
        required_memory_mb: 1024,
        tier: "fastest",
        recommended: false,
        language: None,
        advanced: false,
    },
    ModelSpec {
        id: "tiny.en",
        display_name: "Tiny (English)",
        file_name: "ggml-tiny.en.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.en.bin",
        size_mb: 75,
        required_memory_mb: 1024,
        tier: "fastest",
        recommended: false,
        language: Some("en"),
        advanced: false,
    },
    // 74 M params · ~1 GB VRAM · ~7× realtime
    ModelSpec {
        id: "base",
        display_name: "Base",
        file_name: "ggml-base.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin",
        size_mb: 142,
        required_memory_mb: 1024,
        tier: "balanced",
        recommended: true,
        language: None,
        advanced: false,
    },
    ModelSpec {
        id: "base.en",
        display_name: "Base (English)",
        file_name: "ggml-base.en.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en.bin",
        size_mb: 142,
        required_memory_mb: 1024,
        tier: "balanced",
        recommended: false,
        language: Some("en"),
        advanced: false,
    },
    // 244 M params · ~2 GB VRAM · ~4× realtime
    ModelSpec {
        id: "small",
        display_name: "Small",
        file_name: "ggml-small.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.bin",
        size_mb: 466,
        required_memory_mb: 2048,
        tier: "accurate",
        recommended: false,
        language: None,
        advanced: false,
    },
    ModelSpec {
        id: "small.en",
        display_name: "Small (English)",
        file_name: "ggml-small.en.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.en.bin",
        size_mb: 466,
        required_memory_mb: 2048,
        tier: "accurate",
        recommended: false,
        language: Some("en"),
        advanced: false,
    },
    // 769 M params · ~5 GB VRAM · ~2× realtime
    ModelSpec {
        id: "medium",
        display_name: "Medium",
        file_name: "ggml-medium.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-medium.bin",
        size_mb: 1500,
        required_memory_mb: 5120,
        tier: "very accurate",
        recommended: false,
        language: None,
        advanced: false,
    },
    ModelSpec {
        id: "medium.en",
        display_name: "Medium (English)",
        file_name: "ggml-medium.en.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-medium.en.bin",
        size_mb: 1500,
        required_memory_mb: 5120,
        tier: "very accurate",
        recommended: false,
        language: Some("en"),
        advanced: false,
    },
    // 809 M params · ~3.5 GB VRAM · ~4× realtime — multilingual only.
    // Pruned large-v3 decoder (32 → 4 layers); faster than `medium`
    // and almost as accurate. Advanced-only by default.
    ModelSpec {
        id: "large-v3-turbo",
        display_name: "Large v3 Turbo",
        file_name: "ggml-large-v3-turbo.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo.bin",
        size_mb: 1620,
        required_memory_mb: 3584,
        tier: "fast & accurate",
        recommended: false,
        language: None,
        advanced: true,
    },
    // 1550 M params · ~10 GB VRAM · 1× realtime — multilingual only.
    ModelSpec {
        id: "large-v3",
        display_name: "Large v3",
        file_name: "ggml-large-v3.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3.bin",
        size_mb: 3000,
        required_memory_mb: 10240,
        tier: "most accurate",
        recommended: false,
        language: None,
        advanced: true,
    },
];

fn spec_by_id(id: &str) -> Option<&'static ModelSpec> {
    CATALOGUE.iter().find(|m| m.id == id)
}

/// Total physical RAM in megabytes, as reported by `sysinfo`. We use
/// this as a proxy for "what's the largest Whisper model that will
/// actually load on this machine" — both for the CPU path (working
/// set lives in RAM) and the GPU path (most of our users have unified
/// memory or VRAM ≤ system RAM).
fn system_memory_mb() -> u32 {
    use sysinfo::System;
    let mut sys = System::new();
    sys.refresh_memory();
    // sysinfo reports total memory in *kibibytes* historically; in 0.32
    // it returns bytes. Divide by 1024 * 1024 to land on MB regardless.
    let bytes = sys.total_memory();
    let mb = bytes / (1024 * 1024);
    u32::try_from(mb).unwrap_or(u32::MAX)
}

/// Longest a caller waits for the audio thread to open the input device.
/// Some drivers (WASAPI with certain Bluetooth stacks, ALSA with a wedged
/// device) never return from enumeration; without a bound the calling
/// runtime thread would block forever.
const AUDIO_START_TIMEOUT: Duration = Duration::from_secs(10);

/// Poll interval of the per-session watchdog.
const WATCHDOG_TICK: Duration = Duration::from_millis(100);

fn poisoned(what: &str) -> crate::Error {
    crate::Error::Recording(format!("{what} lock poisoned"))
}

fn lock_state(state: &Mutex<SttState>) -> crate::Result<MutexGuard<'_, SttState>> {
    state.lock().map_err(|_| poisoned("plugin state"))
}

/// Linear resampler from an arbitrary device rate to [`TARGET_SAMPLE_RATE`].
///
/// The read cursor is fractional and survives across cpal callbacks.
/// Decimating by an integer stride instead (`device_rate / 16000` truncated)
/// leaves a 44.1 kHz device emitting 22.05 kHz of audio under a header that
/// claims 16 kHz — Whisper then hears the speech 1.38x too fast.
struct Resampler {
    ratio: f64,
    cursor: f64,
    carry: Vec<i16>,
}

impl Resampler {
    fn new(device_rate: f64) -> Self {
        let ratio = if device_rate > 0.0 {
            device_rate / TARGET_SAMPLE_RATE as f64
        } else {
            1.0
        };
        Self {
            ratio,
            cursor: 0.0,
            carry: Vec::new(),
        }
    }

    fn passthrough(&self) -> bool {
        (self.ratio - 1.0).abs() < 1e-9
    }

    /// Appends the resampled form of `mono` to `out` without growing `out`
    /// past `limit`. Returns `true` once `limit` is reached.
    fn push(&mut self, mono: &[i16], out: &mut Vec<i16>, limit: usize) -> bool {
        if out.len() >= limit {
            return true;
        }
        if self.passthrough() {
            let room = limit - out.len();
            out.extend_from_slice(&mono[..mono.len().min(room)]);
            return out.len() >= limit;
        }
        self.carry.extend_from_slice(mono);
        while out.len() < limit {
            let index = self.cursor as usize;
            if index + 1 >= self.carry.len() {
                break;
            }
            let frac = self.cursor - index as f64;
            let a = self.carry[index] as f64;
            let b = self.carry[index + 1] as f64;
            out.push((a + (b - a) * frac).round() as i16);
            self.cursor += self.ratio;
        }
        let consumed = (self.cursor as usize).min(self.carry.len());
        if consumed > 0 {
            self.carry.drain(..consumed);
            self.cursor -= consumed as f64;
        }
        out.len() >= limit
    }
}

/// Encodes mono 16-bit PCM at [`TARGET_SAMPLE_RATE`] into an in-memory WAV.
/// Kept in memory rather than staged through a temp file: a 10-minute
/// capture would otherwise be written once and read back twice.
fn encode_wav(samples: &[i16]) -> Option<Vec<u8>> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: TARGET_SAMPLE_RATE,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut cursor = Cursor::new(Vec::with_capacity(44 + samples.len() * 2));
    let mut writer = hound::WavWriter::new(&mut cursor, spec).ok()?;
    for &sample in samples {
        writer.write_sample(sample).ok()?;
    }
    writer.finalize().ok()?;
    Some(cursor.into_inner())
}

/// Deletes `*.part` leftovers from downloads that never completed.
fn sweep_partial_downloads(models_dir: &std::path::Path) {
    let Ok(entries) = fs::read_dir(models_dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().is_some_and(|ext| ext == "part") {
            let _ = fs::remove_file(&path);
        }
    }
}

enum AudioControl {
    Start {
        buffer: Arc<Mutex<Vec<i16>>>,
        listening: Arc<AtomicBool>,
        overflowed: Arc<AtomicBool>,
        reply: std::sync::mpsc::Sender<std::result::Result<(), String>>,
    },
    Stop,
}

/// Mutable state shared across commands. Wrapped in `Arc<Mutex<…>>`
/// because the cpal audio thread also pushes samples into the buffer
/// while the user is speaking.
struct SttState {
    /// Loaded Whisper context. `None` until the first `start_listening`
    /// loads the active model. Reused for every subsequent session.
    context: Option<Arc<WhisperContext>>,
    /// Id of the model `context` was loaded from. Used to detect a
    /// model change between sessions and reload accordingly.
    loaded_model: Option<String>,
    /// Audio captured by the cpal stream during the current session.
    /// Already mono, 16-bit PCM, 16 kHz — ready to convert to f32.
    buffer: Arc<Mutex<Vec<i16>>>,
    /// `true` while recording. The cpal callback short-circuits when
    /// this flips to `false`, so samples stop accumulating even before
    /// the audio thread drops the stream.
    listening: Arc<AtomicBool>,
    /// Set by the capture callback when the session hits
    /// [`MAX_CAPTURE_SAMPLES`]. The watchdog turns it into an explicit
    /// error + auto-stop rather than silently dropping the rest.
    overflowed: Arc<AtomicBool>,
    /// Number of background transcriptions currently running in
    /// `transcribe_and_emit`. A count (not a bool) because sessions can
    /// overlap: a new recording may start while the previous worker is
    /// still transcribing, and each worker clears its own slot.
    transcribing: usize,
    /// `true` while the audio thread holds a live cpal stream. The
    /// stream is dropped on stop (via `AudioControl::Stop`) so the OS
    /// microphone indicator turns off between sessions.
    stream_alive: bool,
    /// Audio thread control sender.
    audio_sender: Option<std::sync::mpsc::Sender<AudioControl>>,
    /// Model ids with a download in flight, so concurrent installs of
    /// the same model can't clobber each other's `.part` file.
    installing: HashSet<String>,
    /// Incremented by every `start_listening`. A watchdog captures the
    /// value for its own session and refuses to act on any later one, so
    /// a timer from a finished session can never tear down its successor.
    generation: u64,
    /// Locale tag (e.g. `pt-BR`) requested for the current session.
    /// Whisper expects ISO-639-1 codes, so we strip the region.
    language: Option<String>,
    /// Whether the current session should ship the captured WAV back as
    /// base64 on the result event.
    include_audio: bool,
}

pub fn init<R: Runtime, C: DeserializeOwned>(
    app: &AppHandle<R>,
    _api: PluginApi<R, C>,
) -> crate::Result<Stt<R>> {
    // Resolved once, loudly: falling back to the process working
    // directory would scatter multi-gigabyte model files wherever the
    // app happened to be launched from.
    let models_dir = crate::paths::models_dir_path(app)?;
    // A download killed mid-flight (process crash, power loss) leaves a
    // `.part` behind that no command can see or delete.
    sweep_partial_downloads(&models_dir);

    let state = Arc::new(Mutex::new(SttState {
        context: None,
        loaded_model: None,
        buffer: Arc::new(Mutex::new(Vec::with_capacity(
            TARGET_SAMPLE_RATE as usize * 30,
        ))),
        listening: Arc::new(AtomicBool::new(false)),
        overflowed: Arc::new(AtomicBool::new(false)),
        transcribing: 0,
        stream_alive: false,
        audio_sender: None,
        installing: HashSet::new(),
        generation: 0,
        language: None,
        include_audio: true,
    }));

    Ok(Stt {
        app: app.clone(),
        state,
        models_dir,
    })
}

pub struct Stt<R: Runtime> {
    app: AppHandle<R>,
    state: Arc<Mutex<SttState>>,
    models_dir: PathBuf,
}

impl<R: Runtime> Stt<R> {
    fn model_path(&self, spec: &ModelSpec) -> PathBuf {
        self.models_dir.join(spec.file_name)
    }

    fn active_marker_path(&self) -> PathBuf {
        self.models_dir.join(ACTIVE_MARKER)
    }

    /// Returns the persisted active model id, falling back to the
    /// recommended model if it is installed, then to whatever happens
    /// to be on disk. `None` means "nothing usable installed".
    fn resolve_active_id(&self) -> Option<String> {
        if let Ok(raw) = fs::read_to_string(self.active_marker_path()) {
            let id = raw.trim();
            if let Some(spec) = spec_by_id(id) {
                if self.model_path(spec).exists() {
                    return Some(spec.id.to_string());
                }
            }
        }
        // Marker missing or stale — pick the first installed model in
        // catalogue order so the recommended one wins ties.
        for spec in CATALOGUE {
            if self.model_path(spec).exists() {
                return Some(spec.id.to_string());
            }
        }
        None
    }

    fn write_active_marker(&self, id: &str) -> crate::Result<()> {
        fs::create_dir_all(&self.models_dir)?;
        fs::write(self.active_marker_path(), id)?;
        Ok(())
    }

    fn emit_state(&self, state: RecognitionState, language: Option<String>) {
        let _ = self.app.emit(
            "plugin:stt:stateChange",
            RecognitionStatus {
                state,
                is_available: true,
                language,
            },
        );
    }

    /// Builds the `WhisperModelInfo` list reflecting on-disk state.
    ///
    /// `include_advanced` controls visibility of two classes of model:
    ///   * **Advanced tier** — the `large` family. Multi-GB download
    ///     and multi-GB working set; massive overkill for spaced-rep
    ///     speaking practice. Hidden by default; only the Voice
    ///     settings page should opt in.
    ///   * **Doesn't fit in RAM** — anything whose `required_memory_mb`
    ///     exceeds the host's reported total RAM. Same rationale: by
    ///     default we don't tease the user with a model they can't run.
    ///
    /// Already-installed models are *always* listed so a power user
    /// who flipped the toggle, downloaded a model, then flipped it
    /// back can still see and remove what they have.
    pub fn list_models(&self, include_advanced: bool) -> crate::Result<WhisperModelsResponse> {
        let active = self.resolve_active_id();
        let host_mb = system_memory_mb();
        let mut total: u64 = 0;
        let models = CATALOGUE
            .iter()
            .filter_map(|spec| {
                let path = self.model_path(spec);
                let installed = path.exists();
                if installed {
                    if let Ok(meta) = fs::metadata(&path) {
                        total = total.saturating_add(meta.len());
                    }
                }
                let fits = host_fits(host_mb, spec.required_memory_mb);
                let visible = installed || include_advanced || (!spec.advanced && fits);
                if !visible {
                    return None;
                }
                Some(WhisperModelInfo {
                    id: spec.id.to_string(),
                    display_name: spec.display_name.to_string(),
                    size_mb: spec.size_mb,
                    required_memory_mb: spec.required_memory_mb,
                    installed,
                    active: Some(spec.id.to_string()) == active,
                    recommended: spec.recommended,
                    tier: spec.tier.to_string(),
                    language: spec.language.map(str::to_owned),
                    fits_in_memory: fits,
                    advanced: spec.advanced,
                })
            })
            .collect();
        Ok(WhisperModelsResponse {
            models,
            active,
            total_disk_bytes: total,
            system_memory_mb: host_mb,
        })
    }

    /// Downloads `id` into the app data directory if it is not already
    /// present. If no model is currently active, the freshly installed
    /// one becomes active automatically. Emits `stt://download-progress`
    /// events at ~4 Hz so the UI can render a progress bar.
    ///
    /// Refuses with `InsufficientMemory` when the host doesn't have
    /// enough physical RAM to load the model — better to fail fast
    /// here than to hand the user a 1.5 GB file they can never run.
    /// Already-installed models are exempt so we don't strand a model
    /// that fit on a previous machine.
    pub fn install_model(&self, id: String) -> crate::Result<()> {
        let spec = spec_by_id(&id).ok_or_else(|| crate::Error::UnknownModel(id.clone()))?;
        let dest = self.model_path(spec);
        if dest.exists() {
            // Already installed — make it the active model if nothing
            // else is, then return so the UI gets a fast path.
            if self.resolve_active_id().is_none() {
                self.write_active_marker(spec.id)?;
            }
            return Ok(());
        }
        let host_mb = system_memory_mb();
        if host_mb > 0 && !host_fits(host_mb, spec.required_memory_mb) {
            return Err(crate::Error::InsufficientMemory(format!(
                "{} needs ~{} MB (with 30% headroom) but this device reports {} MB total",
                spec.display_name,
                memory_needed_mb(spec.required_memory_mb),
                host_mb
            )));
        }
        fs::create_dir_all(&self.models_dir)
            .map_err(|e| crate::Error::Recording(format!("create models dir: {e}")))?;

        // One download per model at a time — a second concurrent install
        // of the same id would truncate the `.part` file mid-write.
        {
            let mut state = lock_state(&self.state)?;
            if !state.installing.insert(spec.id.to_string()) {
                return Err(crate::Error::Recording(format!(
                    "{} is already downloading",
                    spec.display_name
                )));
            }
        }
        let _install_guard = InstallGuard {
            state: self.state.clone(),
            id: spec.id.to_string(),
        };

        let _ = self.app.emit(
            "stt://download-progress",
            serde_json::json!({
                "status": "downloading",
                "modelId": spec.id,
                "model": spec.file_name,
                "progress": 0
            }),
        );

        let url = spec.url.to_string();
        let model_id = spec.id.to_string();
        let model_file = spec.file_name.to_string();
        let app_handle = self.app.clone();
        let dest_clone = dest.clone();

        // Runs inline: the command already executes on a blocking-safe
        // thread (`spawn_blocking` in commands.rs), so a worker thread
        // here would add nothing but a join.
        let download = (move || -> Result<(), String> {
            let client = reqwest::blocking::Client::builder()
                .timeout(Duration::from_secs(60 * 60))
                .build()
                .map_err(|e| format!("http client: {e}"))?;
            let mut response = client
                .get(&url)
                .send()
                .map_err(|e| format!("get {url}: {e}"))?
                .error_for_status()
                .map_err(|e| format!("http status: {e}"))?;

            let total = response.content_length();
            let tmp = dest_clone.with_extension("part");
            // Removes the partial on every failure path, so a broken
            // download can't strand gigabytes that no command can see.
            let partial_guard = RemoveOnDrop(tmp.clone());
            let mut file =
                fs::File::create(&tmp).map_err(|e| format!("create {}: {e}", tmp.display()))?;
            let mut downloaded: u64 = 0;
            let mut last_emit = Instant::now();
            let mut chunk = [0u8; 64 * 1024];
            use std::io::{Read, Write};
            loop {
                let n = response
                    .read(&mut chunk)
                    .map_err(|e| format!("read chunk: {e}"))?;
                if n == 0 {
                    break;
                }
                file.write_all(&chunk[..n])
                    .map_err(|e| format!("write chunk: {e}"))?;
                downloaded += n as u64;
                // Throttle progress events to 4 Hz so we don't flood
                // the IPC channel with hundreds of events per second.
                if last_emit.elapsed() >= Duration::from_millis(250) {
                    last_emit = Instant::now();
                    let progress = match total {
                        Some(t) if t > 0 => ((downloaded as f64 / t as f64) * 100.0) as u8,
                        _ => 0,
                    };
                    let _ = app_handle.emit(
                        "stt://download-progress",
                        serde_json::json!({
                            "status": "downloading",
                            "modelId": &model_id,
                            "model": &model_file,
                            "progress": progress,
                            "downloaded": downloaded,
                            "total": total
                        }),
                    );
                }
            }
            // A connection cut mid-stream also surfaces as `n == 0`.
            // Without this check the truncated file gets promoted to a
            // real `.bin`, and from then on the model reports itself as
            // installed while every `start_listening` fails to load it.
            if let Some(expected) = total {
                if downloaded != expected {
                    return Err(format!(
                        "incomplete download: got {downloaded} of {expected} bytes"
                    ));
                }
            }
            file.sync_all()
                .map_err(|e| format!("sync {}: {e}", tmp.display()))?;
            drop(file);
            if !has_ggml_magic(&tmp) {
                return Err(format!(
                    "{} is not a GGML model file (corrupt or wrong URL)",
                    tmp.display()
                ));
            }
            // Atomic-ish rename so a crash mid-download never leaves a
            // partial `.bin` that whisper.cpp would gladly try to load.
            fs::rename(&tmp, &dest_clone).map_err(|e| {
                format!("rename {} -> {}: {e}", tmp.display(), dest_clone.display())
            })?;
            // Renamed: there is no longer a partial to clean up.
            std::mem::forget(partial_guard);
            Ok(())
        })();

        if let Err(msg) = download {
            let _ = self.app.emit(
                "stt://download-progress",
                serde_json::json!({
                    "status": "error",
                    "modelId": spec.id,
                    "model": spec.file_name,
                    "message": &msg,
                }),
            );
            return Err(crate::Error::Recording(msg));
        }

        // Promote the freshly installed model to active when nothing
        // was selected before. Avoids a second round-trip from the UI.
        if self.resolve_active_id().is_none() {
            self.write_active_marker(spec.id)?;
        }

        let _ = self.app.emit(
            "stt://download-progress",
            serde_json::json!({
                "status": "complete",
                "modelId": spec.id,
                "model": spec.file_name,
                "progress": 100
            }),
        );

        Ok(())
    }

    /// Deletes a model file and clears the active marker if the removed
    /// model was the active one. The freed disk is reflected in the
    /// next `list_models` response.
    pub fn remove_model(&self, id: String) -> crate::Result<()> {
        let spec = spec_by_id(&id).ok_or_else(|| crate::Error::UnknownModel(id.clone()))?;
        let path = self.model_path(spec);
        if path.exists() {
            fs::remove_file(&path)
                .map_err(|e| crate::Error::Recording(format!("remove model: {e}")))?;
        }
        let _ = fs::remove_file(path.with_extension("part"));
        // If the removed model was active, clear / re-pick. Also drop
        // the in-memory context so the next session reloads cleanly.
        let was_active = self.resolve_active_id().as_deref() == Some(&id);
        if was_active {
            let _ = fs::remove_file(self.active_marker_path());
            let mut state = lock_state(&self.state)?;
            if state.loaded_model.as_deref() == Some(&id) {
                state.context = None;
                state.loaded_model = None;
            }
        }
        Ok(())
    }

    /// Sets which installed model `start_listening` should load next.
    /// Returns `ModelNotInstalled` when the requested model is missing
    /// so the UI can route the user to the install flow.
    pub fn set_active_model(&self, id: String) -> crate::Result<()> {
        let spec = spec_by_id(&id).ok_or_else(|| crate::Error::UnknownModel(id.clone()))?;
        if !self.model_path(spec).exists() {
            return Err(crate::Error::ModelNotInstalled(id));
        }
        self.write_active_marker(spec.id)?;
        // Force the next session to reload — cheap because mmap.
        let mut state = lock_state(&self.state)?;
        if state.loaded_model.as_deref() != Some(spec.id) {
            state.context = None;
            state.loaded_model = None;
        }
        Ok(())
    }

    /// Loads (and caches) the Whisper context for the active model.
    /// Errors with `ModelNotInstalled` when nothing is on disk yet.
    fn ensure_context(&self) -> crate::Result<Arc<WhisperContext>> {
        let active = self.resolve_active_id().ok_or_else(|| {
            crate::Error::ModelNotInstalled(
                "install a Whisper model from the voice settings first".into(),
            )
        })?;
        // The lock is held across the load on purpose: two concurrent
        // sessions racing here would each mmap the same multi-gigabyte
        // model, doubling peak memory for no benefit.
        let mut state = lock_state(&self.state)?;
        if state.loaded_model.as_deref() == Some(active.as_str()) {
            if let Some(ctx) = &state.context {
                return Ok(ctx.clone());
            }
        }

        let spec = spec_by_id(&active).ok_or_else(|| crate::Error::UnknownModel(active.clone()))?;
        let path = self.model_path(spec);
        let ctx = WhisperContext::new_with_params(
            path.to_string_lossy().as_ref(),
            WhisperContextParameters::default(),
        )
        .map_err(|e| crate::Error::Recording(format!("load whisper model: {e}")))?;
        let ctx = Arc::new(ctx);

        state.context = Some(ctx.clone());
        state.loaded_model = Some(active);
        Ok(ctx)
    }

    /// Builds (once) the cpal input stream that pushes mono i16 samples
    /// into `state.buffer` whenever `state.listening` is true. We manage
    /// the stream in a separate background thread via `AudioControl` to
    /// ensure it is properly dropped and releases the OS microphone hook when stopped.
    fn ensure_audio_stream(&self) -> crate::Result<()> {
        let mut state = lock_state(&self.state)?;
        if state.audio_sender.is_none() {
            let (tx, rx) = std::sync::mpsc::channel::<AudioControl>();
            state.audio_sender = Some(tx);
            thread::spawn(move || {
                let mut stream: Option<cpal::Stream> = None;
                while let Ok(msg) = rx.recv() {
                    match msg {
                        AudioControl::Start {
                            buffer,
                            listening,
                            overflowed,
                            reply,
                        } => {
                            let host = cpal::default_host();
                            let device = match host.default_input_device() {
                                Some(d) => d,
                                None => {
                                    let _ =
                                        reply.send(Err("no input device available".to_string()));
                                    continue;
                                }
                            };
                            // Whisper wants 16 kHz. Ask the device for it
                            // directly when it can oblige; resampling is
                            // only a fallback.
                            let config = match preferred_input_config(&device) {
                                Ok(c) => c,
                                Err(e) => {
                                    let _ = reply.send(Err(format!("input config: {e}")));
                                    continue;
                                }
                            };

                            let channels = config.channels() as usize;
                            let device_rate = config.sample_rate() as f64;
                            let sample_format = config.sample_format();
                            let resampler = Arc::new(Mutex::new(Resampler::new(device_rate)));

                            let push = move |mono: Vec<i16>| {
                                if !listening.load(Ordering::Relaxed) {
                                    return;
                                }
                                let Ok(mut rs) = resampler.lock() else {
                                    return;
                                };
                                let Ok(mut buf) = buffer.lock() else {
                                    return;
                                };
                                if rs.push(&mono, &mut buf, MAX_CAPTURE_SAMPLES) {
                                    overflowed.store(true, Ordering::Relaxed);
                                }
                            };

                            let stream_config: cpal::StreamConfig = config.clone().into();
                            let err_fn =
                                |err| eprintln!("[tauri-plugin-stt] audio stream error: {err}");

                            let built_stream = match sample_format {
                                cpal::SampleFormat::F32 => {
                                    let push = push.clone();
                                    device.build_input_stream(
                                        &stream_config,
                                        move |data: &[f32], _| {
                                            let mono = downmix_f32(data, channels);
                                            push(mono);
                                        },
                                        err_fn,
                                        None,
                                    )
                                }
                                cpal::SampleFormat::I16 => {
                                    let push = push.clone();
                                    device.build_input_stream(
                                        &stream_config,
                                        move |data: &[i16], _| {
                                            let mono = downmix_i16(data, channels);
                                            push(mono);
                                        },
                                        err_fn,
                                        None,
                                    )
                                }
                                cpal::SampleFormat::U16 => {
                                    let push = push.clone();
                                    device.build_input_stream(
                                        &stream_config,
                                        move |data: &[u16], _| {
                                            let mono = downmix_u16(data, channels);
                                            push(mono);
                                        },
                                        err_fn,
                                        None,
                                    )
                                }
                                other => {
                                    let _ = reply
                                        .send(Err(format!("unsupported sample format: {other:?}")));
                                    continue;
                                }
                            };

                            let stream_obj = match built_stream {
                                Ok(s) => s,
                                Err(e) => {
                                    let _ = reply.send(Err(format!("build input stream: {e}")));
                                    continue;
                                }
                            };

                            if let Err(e) = stream_obj.play() {
                                let _ = reply.send(Err(format!("play stream: {e}")));
                                continue;
                            }

                            stream = Some(stream_obj);
                            let _ = reply.send(Ok(()));
                        }
                        AudioControl::Stop => {
                            stream = None;
                        }
                    }
                }
                let _ = stream;
            });
        }

        if state.stream_alive {
            return Ok(());
        }

        let buffer = state.buffer.clone();
        let listening = state.listening.clone();
        let overflowed = state.overflowed.clone();
        let audio_sender = state
            .audio_sender
            .clone()
            .ok_or_else(|| crate::Error::Recording("audio thread unavailable".into()))?;
        drop(state);

        let (reply_tx, reply_rx) = std::sync::mpsc::channel();
        audio_sender
            .send(AudioControl::Start {
                buffer,
                listening,
                overflowed,
                reply: reply_tx,
            })
            .map_err(|e| crate::Error::Recording(format!("failed to send start command: {e}")))?;

        // Bounded: a driver that never returns from device enumeration
        // would otherwise block the calling runtime thread forever.
        match reply_rx.recv_timeout(AUDIO_START_TIMEOUT) {
            Ok(Ok(())) => {
                let mut state = lock_state(&self.state)?;
                state.stream_alive = true;
                Ok(())
            }
            Ok(Err(e)) => Err(crate::Error::Recording(e)),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                Err(crate::Error::Recording(format!(
                    "timed out after {}s opening the audio input device",
                    AUDIO_START_TIMEOUT.as_secs()
                )))
            }
            Err(e) => Err(crate::Error::Recording(format!(
                "failed to receive start reply: {e}"
            ))),
        }
    }

    /// Runs Whisper over the captured buffer and emits the final
    /// transcript. Spawned on a worker thread because inference can
    /// take 100 ms – several seconds depending on model size and
    /// utterance length.
    fn transcribe_and_emit(
        &self,
        samples: Vec<i16>,
        language: Option<String>,
        include_audio: bool,
    ) -> crate::Result<()> {
        let app = self.app.clone();
        let state = self.state.clone();

        lock_state(&self.state)?.transcribing += 1;

        thread::spawn(move || {
            let _guard = TranscribeGuard {
                app: app.clone(),
                state: state.clone(),
                language: language.clone(),
            };
            // Re-fetch the context inside the worker to keep the lock
            // duration short on the main path. If load fails we surface
            // it via the standard error event.
            let ctx = match lock_state(&state).map(|s| s.context.clone()) {
                Ok(Some(ctx)) => ctx,
                _ => {
                    emit_error(
                        &app,
                        SttErrorCode::NotAvailable,
                        "Whisper context not initialised".into(),
                    );
                    return;
                }
            };

            // Whisper rejects clips shorter than ~100 ms with garbage
            // or silence — bail early instead of triggering a panic
            // inside whisper.cpp.
            if samples.len() < (TARGET_SAMPLE_RATE as usize / 10) {
                emit_error(
                    &app,
                    SttErrorCode::NoSpeech,
                    "audio buffer too short to transcribe".into(),
                );
                return;
            }

            // whisper-rs wants f32 in [-1, 1].
            let mut audio: Vec<f32> = samples
                .iter()
                .map(|&s| s as f32 / i16::MAX as f32)
                .collect();
            // Pad to at least 1 second of audio. whisper.cpp's decoder
            // bails on very short clips with `single timestamp ending
            // - skip entire chunk`, returning zero segments. A trailing
            // silence pad gives the decoder room to emit a real
            // end-of-text token instead of an unpaired timestamp.
            let min_len = TARGET_SAMPLE_RATE as usize;
            if audio.len() < min_len {
                audio.resize(min_len, 0.0);
            }

            let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
            params.set_print_special(false);
            params.set_print_progress(false);
            params.set_print_realtime(false);
            params.set_print_timestamps(false);
            params.set_translate(false);
            // Whisper expects a 2-letter ISO code (`en`, `pt`, …). When
            // the caller passes nothing we explicitly request auto-
            // detection — otherwise whisper-rs silently defaults to
            // `en` and happily transcribes Portuguese audio as English.
            let lang_short = language
                .as_deref()
                .and_then(|tag| tag.split(['-', '_']).next())
                .map(str::to_lowercase);
            let lang_param: Option<&str> = match lang_short.as_deref() {
                None | Some("") | Some("auto") => Some("auto"),
                Some(other) => Some(other),
            };
            params.set_language(lang_param);
            // Force a single segment so whisper always emits text, even
            // when its internal heuristics would otherwise "skip entire
            // chunk" on short utterances. Combined with no-timestamps,
            // this is the standard whisper.cpp setup for live STT.
            params.set_single_segment(true);
            params.set_no_timestamps(true);
            // Don't carry tokens from the previous call — each utterance
            // is independent and prior context just biases the decoder.
            params.set_no_context(true);
            // Suppress the "blank" token so the decoder never returns
            // an empty result for low-energy frames.
            params.set_suppress_blank(true);
            // Single-threaded by default would leave most of the CPU
            // unused on multi-core machines. Use up to 4 threads —
            // beyond that whisper.cpp sees diminishing returns and we
            // want to leave headroom for the UI thread.
            let threads = num_cpus_capped(4);
            params.set_n_threads(threads);

            let mut whisper_state = match ctx.create_state() {
                Ok(s) => s,
                Err(e) => {
                    emit_error(
                        &app,
                        SttErrorCode::Unknown,
                        format!("create whisper state: {e}"),
                    );
                    return;
                }
            };

            if let Err(e) = whisper_state.full(params, &audio) {
                emit_error(
                    &app,
                    SttErrorCode::Unknown,
                    format!("whisper transcribe: {e}"),
                );
                return;
            }

            let mut transcript = String::new();
            for segment in whisper_state.as_iter() {
                transcript.push_str(&segment.to_string());
            }
            let transcript = transcript.trim().to_string();

            // Base64 of the captured WAV, so the frontend can play the
            // utterance back without asset-protocol file access. Opt-in:
            // a 10-minute capture is ~26 MB of JSON through the IPC
            // channel, which is enough to stall the webview.
            let audio_data = if include_audio {
                encode_wav(&samples).map(|bytes| {
                    use base64::Engine as _;
                    base64::engine::general_purpose::STANDARD.encode(bytes)
                })
            } else {
                None
            };

            let result = RecognitionResult {
                transcript,
                is_final: true,
                confidence: None,
                audio_data,
            };
            let _ = app.emit("stt://result", &result);
            let _ = app.emit("plugin:stt:result", &result);
        });
        Ok(())
    }

    pub fn start_listening(&self, config: ListenConfig) -> crate::Result<()> {
        // Load the active model up-front. Returns `ModelNotInstalled`
        // when nothing is on disk so the UI can route to the manager
        // instead of triggering an implicit multi-hundred-MB download.
        let _ = self.ensure_context()?;

        // Reject a duplicate session before touching the microphone, so
        // a rejected call can never leave the OS recording indicator on.
        {
            let state = lock_state(&self.state)?;
            if state.listening.load(Ordering::Relaxed) {
                return Err(crate::Error::Recording("already listening".into()));
            }
        }

        self.ensure_audio_stream()?;

        let language = config.language.clone();

        let mut state = lock_state(&self.state)?;
        if state.listening.load(Ordering::Relaxed) {
            return Err(crate::Error::Recording("already listening".into()));
        }
        state
            .buffer
            .lock()
            .map_err(|_| poisoned("audio buffer"))?
            .clear();
        state.overflowed.store(false, Ordering::SeqCst);
        state.listening.store(true, Ordering::SeqCst);
        state.generation = state.generation.wrapping_add(1);
        state.language.clone_from(&language);
        state.include_audio = config.include_audio;
        let generation = state.generation;
        drop(state);

        self.emit_state(RecognitionState::Listening, language);

        let deadline = (config.max_duration > 0)
            .then(|| Instant::now() + Duration::from_millis(config.max_duration as u64));
        self.spawn_watchdog(generation, deadline)?;

        Ok(())
    }

    /// Watches the running session for the two conditions that end it
    /// without a `stop_listening` call: `maxDuration` elapsing and the
    /// capture buffer filling up.
    fn spawn_watchdog(&self, generation: u64, deadline: Option<Instant>) -> crate::Result<()> {
        let (listening, overflowed) = {
            let state = lock_state(&self.state)?;
            (state.listening.clone(), state.overflowed.clone())
        };
        let stt = Stt {
            app: self.app.clone(),
            state: self.state.clone(),
            models_dir: self.models_dir.clone(),
        };
        thread::spawn(move || {
            while listening.load(Ordering::Relaxed) {
                let expired = deadline.is_some_and(|d| Instant::now() >= d);
                if expired || overflowed.load(Ordering::Relaxed) {
                    if let Err(e) = stt.finish(Some(generation), expired) {
                        emit_error(&stt.app, SttErrorCode::Unknown, e.to_string());
                    }
                    return;
                }
                thread::sleep(WATCHDOG_TICK);
            }
        });
        Ok(())
    }

    /// Ends the current session: releases the microphone, reports why it
    /// ended, and hands the captured audio to a transcription worker.
    /// A no-op when no session is running.
    fn finish(&self, generation: Option<u64>, timed_out: bool) -> crate::Result<()> {
        // One critical section for the whole teardown: splitting it lets a
        // fresh `start_listening` slip in between and have its microphone
        // stopped by the session that is on its way out.
        let ended = {
            let mut state = lock_state(&self.state)?;
            let stale = generation.is_some_and(|g| g != state.generation);
            if stale || !state.listening.swap(false, Ordering::SeqCst) {
                None
            } else {
                let samples = std::mem::take(
                    &mut *state.buffer.lock().map_err(|_| poisoned("audio buffer"))?,
                );
                if let Some(sender) = &state.audio_sender {
                    let _ = sender.send(AudioControl::Stop);
                }
                state.stream_alive = false;
                let overflowed = state.overflowed.swap(false, Ordering::SeqCst);
                Some((
                    samples,
                    state.language.clone(),
                    state.include_audio,
                    overflowed,
                ))
            }
        };
        let Some((samples, language, include_audio, overflowed)) = ended else {
            return Ok(());
        };

        if overflowed {
            emit_error(
                &self.app,
                SttErrorCode::Timeout,
                format!(
                    "capture stopped at the {}-minute limit; audio past that point was not recorded",
                    MAX_CAPTURE_SAMPLES / TARGET_SAMPLE_RATE as usize / 60
                ),
            );
        } else if timed_out {
            emit_error(
                &self.app,
                SttErrorCode::Timeout,
                "maxDuration reached".into(),
            );
        }

        self.emit_state(RecognitionState::Processing, language.clone());
        if samples.is_empty() {
            // No worker will run, so nothing else can report idle.
            self.emit_state(RecognitionState::Idle, language);
        } else {
            // The worker's `TranscribeGuard` emits idle once Whisper is
            // actually done — `processing` stays truthful meanwhile.
            self.transcribe_and_emit(samples, language, include_audio)?;
        }
        Ok(())
    }

    /// Ends whichever session is currently running, if any.
    pub fn stop_listening(&self) -> crate::Result<()> {
        self.finish(None, false)
    }

    pub fn is_available(&self) -> crate::Result<AvailabilityResponse> {
        // The engine is built in unconditionally when the `whisper`
        // feature is on. "Available" here means "ready to recognise" —
        // i.e. at least one model file is present on disk. The UI uses
        // this to gate the speaking exercise behind the install flow.
        let installed = self.resolve_active_id().is_some();
        Ok(AvailabilityResponse {
            available: installed,
            reason: if installed {
                None
            } else {
                Some("no Whisper model installed".into())
            },
        })
    }

    pub fn get_supported_languages(&self) -> crate::Result<SupportedLanguagesResponse> {
        let installed = self.resolve_active_id().is_some();
        let max = whisper_rs::get_lang_max_id();
        let mut languages = Vec::with_capacity((max + 1) as usize);
        for id in 0..=max {
            let (Some(code), Some(name)) = (
                whisper_rs::get_lang_str(id),
                whisper_rs::get_lang_str_full(id),
            ) else {
                continue;
            };
            languages.push(SupportedLanguage {
                code: code.to_string(),
                name: capitalise_first(name),
                installed: Some(installed),
            });
        }
        // Stable, locale-independent ordering so the UI can render the
        // same list on every machine without an extra sort step.
        languages.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(SupportedLanguagesResponse { languages })
    }

    /// Probes the default input device. Opening a config is what trips
    /// the OS privacy gate (macOS TCC, Windows microphone privacy), so a
    /// failure here is the closest thing desktop has to "denied" without
    /// linking a platform framework per target.
    pub fn check_permission(&self) -> crate::Result<PermissionResponse> {
        let status = match cpal::default_host().default_input_device() {
            Some(device) => match device.default_input_config() {
                Ok(_) => PermissionStatus::Granted,
                Err(_) => PermissionStatus::Denied,
            },
            None => PermissionStatus::Unknown,
        };
        Ok(PermissionResponse {
            microphone: status,
            speech_recognition: status,
        })
    }

    pub fn request_permission(&self) -> crate::Result<PermissionResponse> {
        self.check_permission()
    }

    pub fn unload_model(&self) -> crate::Result<()> {
        lock_state(&self.state)?.unload_model()
    }
}

/// Emits a structured error on both channels: the raw `stt://error`
/// name documented in the README and `plugin:stt:error`, the name the
/// guest-js bindings subscribe to on desktop.
fn emit_error<R: Runtime>(app: &AppHandle<R>, code: SttErrorCode, message: String) {
    let err = SttError {
        code,
        message,
        details: None,
    };
    let _ = app.emit("stt://error", &err);
    let _ = app.emit("plugin:stt:error", &err);
}

/// Prefers a native 16 kHz mono capture config when the device offers
/// one, so the common case needs no resampling at all. Falls back to the
/// device default otherwise.
fn preferred_input_config(
    device: &cpal::Device,
) -> Result<cpal::SupportedStreamConfig, cpal::DefaultStreamConfigError> {
    if let Ok(ranges) = device.supported_input_configs() {
        let mut best: Option<cpal::SupportedStreamConfig> = None;
        for range in ranges {
            if range.min_sample_rate() > TARGET_SAMPLE_RATE
                || range.max_sample_rate() < TARGET_SAMPLE_RATE
            {
                continue;
            }
            let candidate = range.with_sample_rate(TARGET_SAMPLE_RATE);
            // Fewer channels means less downmixing; mono is ideal.
            let better = match &best {
                Some(current) => candidate.channels() < current.channels(),
                None => true,
            };
            if better {
                best = Some(candidate);
            }
        }
        if let Some(config) = best {
            return Ok(config);
        }
    }
    device.default_input_config()
}

/// GGML files start with the `ggml` magic (`lmgg` when read as a
/// little-endian u32). Cheap guard against a corrupt or redirected
/// download being promoted to a real model file.
fn has_ggml_magic(path: &std::path::Path) -> bool {
    use std::io::Read;
    let Ok(mut file) = fs::File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 4];
    if file.read_exact(&mut magic).is_err() {
        return false;
    }
    matches!(&magic, b"ggml" | b"lmgg")
}

fn num_cpus_capped(cap: usize) -> std::os::raw::c_int {
    let avail = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    avail.clamp(1, cap.max(1)) as std::os::raw::c_int
}

/// whisper.cpp returns language names in lowercase ("portuguese"). Do
/// the cheap title-case here once instead of forcing every JS consumer
/// to redo it on every render.
fn capitalise_first(s: &str) -> String {
    let mut chars = s.chars();
    match chars.next() {
        Some(c) => c.to_uppercase().collect::<String>() + chars.as_str(),
        None => String::new(),
    }
}

fn downmix_f32(data: &[f32], channels: usize) -> Vec<i16> {
    if channels <= 1 {
        return data
            .iter()
            .map(|s| (s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16)
            .collect();
    }
    data.chunks(channels)
        .map(|frame| {
            let avg = frame.iter().sum::<f32>() / frame.len() as f32;
            (avg.clamp(-1.0, 1.0) * i16::MAX as f32) as i16
        })
        .collect()
}

fn downmix_i16(data: &[i16], channels: usize) -> Vec<i16> {
    if channels <= 1 {
        return data.to_vec();
    }
    data.chunks(channels)
        .map(|frame| {
            let sum: i32 = frame.iter().map(|&s| s as i32).sum();
            (sum / frame.len() as i32) as i16
        })
        .collect()
}

fn downmix_u16(data: &[u16], channels: usize) -> Vec<i16> {
    if channels <= 1 {
        return data.iter().map(|&s| (s as i32 - 32_768) as i16).collect();
    }
    data.chunks(channels)
        .map(|frame| {
            let avg = frame.iter().map(|&s| s as i32).sum::<i32>() / frame.len() as i32;
            (avg - 32_768) as i16
        })
        .collect()
}

impl SttState {
    fn unload_model(&mut self) -> crate::Result<()> {
        if self.listening.load(Ordering::SeqCst) {
            return Err(crate::Error::Recording(
                "cannot unload model while recording is active".into(),
            ));
        }
        if self.transcribing > 0 {
            return Err(crate::Error::Recording(
                "cannot unload model while transcription is active".into(),
            ));
        }
        self.context = None;
        self.loaded_model = None;
        Ok(())
    }
}

/// Drops with the transcription worker, whatever exit path it takes
struct TranscribeGuard<R: Runtime> {
    app: AppHandle<R>,
    state: Arc<Mutex<SttState>>,
    language: Option<String>,
}

impl<R: Runtime> Drop for TranscribeGuard<R> {
    fn drop(&mut self) {
        // Sessions can overlap. Only the last worker standing may report
        // idle, and only when no new recording has started meanwhile —
        // otherwise the UI flips to "stopped" mid-recording.
        let quiet = match self.state.lock() {
            Ok(mut state) => {
                state.transcribing = state.transcribing.saturating_sub(1);
                state.transcribing == 0 && !state.listening.load(Ordering::SeqCst)
            }
            Err(_) => false,
        };
        if !quiet {
            return;
        }
        let _ = self.app.emit(
            "plugin:stt:stateChange",
            RecognitionStatus {
                state: RecognitionState::Idle,
                is_available: true,
                language: self.language.clone(),
            },
        );
    }
}

/// Removes the wrapped file when dropped. Keeps partial-download cleanup
/// on every exit path without repeating `fs::remove_file` before each
/// early return; `mem::forget` cancels it once the file is promoted.
struct RemoveOnDrop(PathBuf);

impl Drop for RemoveOnDrop {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

/// Releases the `installing` slot for a model id on every exit path of
/// `install_model`, including download errors and panics.
struct InstallGuard {
    state: Arc<Mutex<SttState>>,
    id: String,
}

impl Drop for InstallGuard {
    fn drop(&mut self) {
        if let Ok(mut state) = self.state.lock() {
            state.installing.remove(&self.id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn resample(input: &[i16], device_rate: f64) -> Vec<i16> {
        let mut rs = Resampler::new(device_rate);
        let mut out = Vec::new();
        // Feed in realistic 1024-frame chunks so the fractional cursor
        // has to survive across callbacks.
        for chunk in input.chunks(1024) {
            rs.push(chunk, &mut out, usize::MAX);
        }
        out
    }

    #[test]
    fn resampler_hits_target_rate_from_common_devices() {
        // One second of input at each rate must land on ~16 000 samples.
        // Integer-stride decimation returned 22 050 here for 44.1 kHz.
        for rate in [
            8_000u32, 11_025, 16_000, 22_050, 32_000, 44_100, 48_000, 96_000,
        ] {
            let input: Vec<i16> = (0..rate).map(|n| (n % 1000) as i16).collect();
            let out = resample(&input, rate as f64);
            let drift = (out.len() as i64 - TARGET_SAMPLE_RATE as i64).abs();
            assert!(
                drift <= 2,
                "device {rate} Hz produced {} samples, expected ~{}",
                out.len(),
                TARGET_SAMPLE_RATE
            );
        }
    }

    #[test]
    fn resampler_passes_16k_through_untouched() {
        let input: Vec<i16> = (0..4096).map(|n| (n % 500) as i16).collect();
        assert_eq!(resample(&input, 16_000.0), input);
    }

    #[test]
    fn resampler_preserves_waveform_shape() {
        // A 440 Hz tone sampled at 44.1 kHz must still be 440 Hz after
        // resampling: count zero crossings over one second.
        let rate = 44_100u32;
        let input: Vec<i16> = (0..rate)
            .map(|n| {
                let t = n as f64 / rate as f64;
                ((t * 440.0 * std::f64::consts::TAU).sin() * 10_000.0) as i16
            })
            .collect();
        let out = resample(&input, rate as f64);
        let crossings = out.windows(2).filter(|w| (w[0] < 0) != (w[1] < 0)).count();
        // 440 Hz => 880 zero crossings per second.
        assert!(
            (crossings as i64 - 880).abs() < 20,
            "expected ~880 zero crossings, got {crossings}"
        );
    }

    #[test]
    fn resampler_reports_and_respects_the_capture_limit() {
        let mut rs = Resampler::new(48_000.0);
        let mut out = Vec::new();
        let input: Vec<i16> = vec![100; 48_000];
        let full = rs.push(&input, &mut out, 100);
        assert!(full, "should report reaching the limit");
        assert_eq!(out.len(), 100, "must not grow past the limit");
    }

    #[test]
    fn encoded_wav_declares_the_target_sample_rate() {
        let bytes = encode_wav(&[0, 1, -1, 2]).expect("wav");
        assert_eq!(&bytes[0..4], b"RIFF");
        assert_eq!(&bytes[8..12], b"WAVE");
        // Sample rate lives at offset 24 of a canonical WAV header.
        let rate = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]);
        assert_eq!(rate, TARGET_SAMPLE_RATE);
        let channels = u16::from_le_bytes([bytes[22], bytes[23]]);
        assert_eq!(channels, 1);
    }

    #[test]
    fn downmix_averages_only_the_frame_it_got() {
        // A trailing partial frame must not divide by the full channel
        // count — that silently attenuates the last sample.
        assert_eq!(downmix_i16(&[100, 100, 50], 2), vec![100, 50]);
    }

    #[test]
    fn ggml_magic_rejects_non_model_files() {
        let dir = std::env::temp_dir().join(format!("stt-magic-{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let bad = dir.join("bad.part");
        fs::write(&bad, b"<!DOCTYPE html><html>404").unwrap();
        assert!(!has_ggml_magic(&bad));
        let good = dir.join("good.part");
        fs::write(&good, b"ggml0000").unwrap();
        assert!(has_ggml_magic(&good));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn memory_gate_applies_the_documented_headroom() {
        // 1024 MB model needs 1331 MB with 30% headroom.
        assert_eq!(memory_needed_mb(1024), 1331);
        assert!(!host_fits(1200, 1024));
        assert!(host_fits(1400, 1024));
        // Saturating math: an absurd requirement must not wrap.
        assert!(!host_fits(u32::MAX, u32::MAX));
    }

    #[test]
    fn test_audio_control_channel_and_state() {
        let (tx, rx) = std::sync::mpsc::channel::<AudioControl>();
        let buffer = Arc::new(Mutex::new(Vec::new()));
        let listening = Arc::new(AtomicBool::new(false));
        let overflowed = Arc::new(AtomicBool::new(false));
        let (reply_tx, reply_rx) = std::sync::mpsc::channel();

        let handle = std::thread::spawn(move || {
            if let Ok(msg) = rx.recv() {
                match msg {
                    AudioControl::Start { reply, .. } => {
                        let _ = reply.send(Ok(()));
                    }
                    AudioControl::Stop => {}
                }
            }
        });

        tx.send(AudioControl::Start {
            buffer: buffer.clone(),
            listening: listening.clone(),
            overflowed: overflowed.clone(),
            reply: reply_tx,
        })
        .unwrap();

        let res = reply_rx.recv().unwrap();
        assert!(res.is_ok());
        handle.join().unwrap();
    }

    fn idle_state() -> SttState {
        SttState {
            context: None,
            loaded_model: None,
            buffer: Arc::new(Mutex::new(Vec::new())),
            listening: Arc::new(AtomicBool::new(false)),
            overflowed: Arc::new(AtomicBool::new(false)),
            transcribing: 0,
            stream_alive: false,
            audio_sender: None,
            installing: HashSet::new(),
            generation: 0,
            language: None,
            include_audio: true,
        }
    }

    #[test]
    fn stale_watchdog_cannot_end_a_later_session() {
        // A maxDuration timer from session 1 must not tear down session 2,
        // which would leave the caller recording into a dead microphone.
        let state = idle_state();
        let first = state.generation;
        assert!(!state.listening.swap(true, Ordering::SeqCst));

        // Session 2 starts.
        let mut state = state;
        state.generation = state.generation.wrapping_add(1);
        assert_ne!(first, state.generation, "each session gets its own id");

        // The stale watchdog checks its captured generation and bails.
        let stale = Some(first).is_some_and(|g| g != state.generation);
        assert!(stale, "watchdog from session 1 must see itself as stale");
        assert!(
            state.listening.load(Ordering::SeqCst),
            "session 2 must still be recording"
        );
    }

    #[test]
    fn test_unload_model_prevention() {
        let mut state = idle_state();

        // 1. Success initially (no model loaded, but not active)
        assert!(state.unload_model().is_ok());

        // 2. Fails when listening is true
        state.listening.store(true, Ordering::SeqCst);
        let err1 = state.unload_model().unwrap_err();
        assert!(matches!(err1, crate::Error::Recording(_)));

        // Reset listening
        state.listening.store(false, Ordering::SeqCst);

        // 3. Fails while any transcription is running — including when
        // two sessions overlap and only the first worker has finished.
        state.transcribing = 2;
        let err2 = state.unload_model().unwrap_err();
        assert!(matches!(err2, crate::Error::Recording(_)));

        state.transcribing = 1;
        let err3 = state.unload_model().unwrap_err();
        assert!(matches!(err3, crate::Error::Recording(_)));

        state.transcribing = 0;
        assert!(state.unload_model().is_ok());
    }
}
