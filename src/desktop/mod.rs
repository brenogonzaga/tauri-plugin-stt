use std::marker::PhantomData;
use std::sync::{mpsc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use serde::de::DeserializeOwned;
use tauri::{plugin::PluginApi, AppHandle, Runtime};

use crate::error::{Error, Result};
use crate::mic_permission;
use crate::models::*;
use crate::paths::get_models_dir;

mod capture;
mod catalogue;
mod download;
mod events;
mod resample;
mod session;
mod store;
#[cfg(test)]
mod test_dir;
mod wav;
mod whisper;

use capture::open_microphone;
use catalogue::{find, system_memory_mb};
use download::Downloads;
use events::EventSink;
use session::{Command, Recognizer, Reply, Request};
use store::ModelStore;
use whisper::{resolve_language, ModelCache};

/// How long a command waits for the microphone. Some drivers never return
/// from opening a device; without a bound they would hold the caller forever.
const COMMAND_TIMEOUT: Duration = Duration::from_secs(10);

pub fn init<R: Runtime, C: DeserializeOwned>(
    app: &AppHandle<R>,
    _api: PluginApi<R, C>,
) -> Result<Stt<R>> {
    whisper_rs::install_logging_hooks();
    let sink = EventSink::new(app);
    let commands = Recognizer::spawn(
        sink.clone(),
        Box::new(|recording, end| Ok(Box::new(open_microphone(recording, end)?))),
    );

    Ok(Stt {
        store: ModelStore::new(get_models_dir(app)?),
        downloads: Downloads::default(),
        cache: ModelCache::default(),
        sink,
        commands,
        session: Mutex::default(),
        _runtime: PhantomData,
    })
}

/// Access to the STT APIs.
pub struct Stt<R: Runtime> {
    store: ModelStore,
    downloads: Downloads,
    cache: ModelCache,
    sink: EventSink,
    commands: mpsc::Sender<Command>,
    /// Held for the whole of a start or a stop, so a stop that arrives while
    /// the model is still loading ends that session instead of missing it.
    session: Mutex<()>,
    _runtime: PhantomData<fn() -> R>,
}

impl<R: Runtime> Stt<R> {
    /// Sends a command to the recognizer's thread and waits for its reply.
    fn request<T>(&self, command: impl FnOnce(Reply<T>) -> Command) -> Result<T> {
        let (reply, response) = mpsc::channel();
        let unavailable = || Error::Audio("the microphone did not respond in time".into());
        self.commands
            .send(command(reply))
            .map_err(|_| unavailable())?;
        response
            .recv_timeout(COMMAND_TIMEOUT)
            .map_err(|_| unavailable())
    }

    /// Starts a session, loading the active model if it is not in memory.
    pub fn start_listening(&self, config: ListenConfig) -> Result<()> {
        let _session = lock(&self.session);
        let model = self
            .store
            .active()
            .ok_or_else(|| Error::ModelNotInstalled("install one first".into()))?;
        let language = resolve_language(model, config.language.as_deref())?;
        // A denied microphone still opens on macOS, it just delivers silence.
        if mic_permission::status() == PermissionStatus::Denied {
            return Err(Error::PermissionDenied(
                "microphone access was not granted".into(),
            ));
        }

        let model = self.cache.load(model, &self.store.path(model))?;
        let request = Request {
            language: config.language,
            max_duration: (config.max_duration > 0)
                .then(|| Duration::from_millis(config.max_duration.into())),
            include_audio: config.include_audio,
            transcribe: Box::new(move |samples| model.transcribe(samples, &language)),
        };
        self.request(|reply| Command::Start(request, reply))?
    }

    /// Ends the session, if any. Its transcript arrives as a `result` event.
    pub fn stop_listening(&self) -> Result<()> {
        let _session = lock(&self.session);
        self.request(Command::Stop)
    }

    /// Available means ready to recognize: at least one model is installed.
    pub fn is_available(&self) -> Result<AvailabilityResponse> {
        let available = self.store.active().is_some();
        Ok(AvailabilityResponse {
            available,
            reason: (!available).then(|| "No Whisper model installed".into()),
        })
    }

    /// Every language Whisper knows, sorted by name.
    pub fn get_supported_languages(&self) -> Result<SupportedLanguagesResponse> {
        let active = self.store.active();
        let mut languages: Vec<_> = (0..=whisper_rs::get_lang_max_id())
            .filter_map(|id| {
                let code = whisper_rs::get_lang_str(id)?;
                Some(SupportedLanguage {
                    code: code.into(),
                    name: capitalize(whisper_rs::get_lang_str_full(id)?),
                    installed: Some(
                        active.is_some_and(|model| resolve_language(model, Some(code)).is_ok()),
                    ),
                })
            })
            .collect();
        languages.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(SupportedLanguagesResponse { languages })
    }

    /// Whisper runs in-process, so the microphone is all there is to grant.
    pub fn check_permission(&self) -> Result<PermissionResponse> {
        Ok(permission_response(mic_permission::status()))
    }

    /// Prompts on macOS when the user has not answered yet.
    pub fn request_permission(&self) -> Result<PermissionResponse> {
        Ok(permission_response(mic_permission::request()))
    }

    pub fn list_models(&self, include_advanced: bool) -> Result<WhisperModelsResponse> {
        Ok(self.store.list(include_advanced, system_memory_mb()))
    }

    /// Downloads a model, reporting progress as `download-progress` events.
    pub fn install_model(&self, id: String) -> Result<()> {
        let spec = find(&id)?;
        if self.store.is_installed(spec) {
            return Ok(());
        }
        let host_mb = system_memory_mb();
        if !spec.fits(host_mb) {
            return Err(Error::InsufficientMemory(format!(
                "{} needs about {} MB but this device has {host_mb} MB",
                spec.display_name,
                spec.memory_needed_mb(),
            )));
        }
        self.downloads.install(spec, &self.store, &self.sink)
    }

    /// Deletes a model, or cancels its download.
    pub fn remove_model(&self, id: String) -> Result<()> {
        let spec = find(&id)?;
        self.downloads.cancel(spec);
        self.store.remove(spec)?;
        self.cache.evict(spec);
        Ok(())
    }

    /// Selects the model the next session uses.
    pub fn set_active_model(&self, id: String) -> Result<()> {
        let spec = find(&id)?;
        self.store.set_active(spec)?;
        self.cache.retain(spec);
        Ok(())
    }

    /// Frees the memory taken by the model; the next session loads it again.
    pub fn unload_model(&self) -> Result<()> {
        if self.request(Command::IsBusy)? {
            return Err(Error::Busy("the model is in use".into()));
        }
        self.cache.unload();
        Ok(())
    }

    /// Lets go of the microphone and the model. Called when the app quits.
    pub(crate) fn shut_down(&self) {
        let _ = self.commands.send(Command::ShutDown);
        self.cache.shut_down();
    }
}

/// No code in this module leaves shared state half-written when it panics, so
/// a poisoned lock is still safe to use.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

fn permission_response(status: PermissionStatus) -> PermissionResponse {
    PermissionResponse {
        microphone: status,
        speech_recognition: status,
    }
}

/// whisper.cpp names languages in lowercase.
fn capitalize(name: &str) -> String {
    let mut chars = name.chars();
    chars
        .next()
        .map(|first| first.to_uppercase().chain(chars).collect())
        .unwrap_or_default()
}
