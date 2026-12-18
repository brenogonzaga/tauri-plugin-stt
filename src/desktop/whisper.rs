use std::ffi::{c_int, c_void};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

use super::catalogue::ModelSpec;
use super::lock;
use super::resample::SAMPLE_RATE;
use crate::error::{Error, Result};

/// Beyond this whisper.cpp gains little, and the UI still needs a core.
const MAX_THREADS: usize = 4;

/// Anything shorter is a button tapped by accident, not speech.
const MIN_SAMPLES: usize = SAMPLE_RATE as usize / 10;

/// whisper.cpp ignores audio shorter than one second.
const PADDED_SAMPLES: usize = SAMPLE_RATE as usize;

/// How long quitting waits for a transcription to notice it was abandoned.
const SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(3);

/// A model in memory, ready to transcribe.
pub struct Model {
    context: WhisperContext,
    /// Set when the app is quitting; abandons the transcription in progress.
    aborted: AtomicBool,
}

impl Model {
    fn load(spec: &ModelSpec, path: &Path) -> Result<Self> {
        let context = WhisperContext::new_with_params(path, WhisperContextParameters::default())
            .map_err(|e| Error::RecognitionFailed(format!("cannot load model {}: {e}", spec.id)))?;
        Ok(Self {
            context,
            aborted: AtomicBool::new(false),
        })
    }

    /// Transcribes mono 16-bit audio at [`SAMPLE_RATE`].
    pub fn transcribe(&self, samples: &[i16], language: &str) -> Result<String> {
        if samples.len() < MIN_SAMPLES {
            return Err(Error::NoSpeech);
        }
        let mut audio: Vec<f32> = samples.iter().map(|&s| f32::from(s) / 32_768.0).collect();
        audio.resize(audio.len().max(PADDED_SAMPLES), 0.0);

        let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
        params.set_language(Some(language));
        params.set_print_progress(false);
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        params.set_n_threads(threads.min(MAX_THREADS) as c_int);
        // SAFETY: the callback only reads the flag it is given, and `self`
        // outlives the `full()` call below, the only one to use `params`.
        unsafe {
            params.set_abort_callback(Some(is_set));
            params.set_abort_callback_user_data(&raw const self.aborted as *mut c_void);
        }

        let failed = |e| Error::RecognitionFailed(format!("whisper: {e}"));
        let mut state = self.context.create_state().map_err(failed)?;
        state.full(params, &audio).map_err(failed)?;

        let transcript: String = state
            .as_iter()
            .map(|segment| segment.to_string())
            .filter(|text| !is_annotation(text))
            .collect();
        match transcript.trim() {
            "" => Err(Error::NoSpeech),
            transcript => Ok(transcript.into()),
        }
    }
}

/// SAFETY: `flag` must point to a live [`AtomicBool`].
unsafe extern "C" fn is_set(flag: *mut c_void) -> bool {
    unsafe { &*(flag as *const AtomicBool) }.load(Ordering::Relaxed)
}

/// Keeps the last model used in memory, so only the first session with a
/// model pays for loading it.
#[derive(Default)]
pub struct ModelCache(Mutex<Option<(&'static str, Arc<Model>)>>);

impl ModelCache {
    /// The lock is held while loading: two callers must never load the same
    /// multi-gigabyte model side by side.
    pub fn load(&self, spec: &'static ModelSpec, path: &Path) -> Result<Arc<Model>> {
        let mut cached = lock(&self.0);
        if let Some((id, model)) = cached.as_ref() {
            if *id == spec.id {
                return Ok(Arc::clone(model));
            }
        }
        // Freed before the next one is loaded, not after.
        *cached = None;
        let model = Arc::new(Model::load(spec, path)?);
        *cached = Some((spec.id, Arc::clone(&model)));
        Ok(model)
    }

    pub fn unload(&self) {
        *lock(&self.0) = None;
    }

    /// Unloads whatever is in memory unless it is `spec`.
    pub fn retain(&self, spec: &ModelSpec) {
        lock(&self.0).take_if(|(id, _)| *id != spec.id);
    }

    /// Unloads `spec` if it is in memory.
    pub fn evict(&self, spec: &ModelSpec) {
        lock(&self.0).take_if(|(id, _)| *id == spec.id);
    }

    /// Frees the model before the process exits, abandoning a transcription
    /// still using it. With Metal, ggml crashes a process that exits while a
    /// model is loaded.
    pub fn shut_down(&self) {
        let Some((_, mut model)) = lock(&self.0).take() else {
            return;
        };
        model.aborted.store(true, Ordering::Relaxed);
        let deadline = Instant::now() + SHUTDOWN_TIMEOUT;
        while let Err(in_use) = Arc::try_unwrap(model) {
            if Instant::now() > deadline {
                return;
            }
            model = in_use;
            std::thread::sleep(Duration::from_millis(5));
        }
    }
}

/// Translates a locale tag (`pt-BR`) into the code Whisper uses for the
/// language (`pt`), or `auto` when none was asked for.
pub fn resolve_language(spec: &ModelSpec, requested: Option<&str>) -> Result<String> {
    let requested = requested.unwrap_or_default();
    let tag = requested.split(['-', '_']).next().unwrap_or_default();
    let code = match tag.to_lowercase().as_str() {
        "" | "auto" if spec.is_english_only() => "en".into(),
        "" | "auto" => return Ok("auto".into()),
        // Codes operating systems use for languages Whisper files elsewhere.
        "nb" => "no".into(),
        "fil" => "tl".into(),
        code => code.to_string(),
    };
    if whisper_rs::get_lang_id(&code).is_none() {
        return Err(Error::LanguageNotSupported(requested.into()));
    }
    if spec.is_english_only() && code != "en" {
        return Err(Error::LanguageNotSupported(format!(
            "{requested}; the active model ({}) only understands English",
            spec.id
        )));
    }
    Ok(code)
}

/// Whisper describes what is not speech: `[BLANK_AUDIO]`, `(wind blowing)`,
/// `*music*`.
fn is_annotation(text: &str) -> bool {
    let text = text.trim();
    [('[', ']'), ('(', ')'), ('*', '*')]
        .iter()
        .any(|&(open, close)| text.starts_with(open) && text.ends_with(close))
}

#[cfg(test)]
mod tests {
    use super::super::catalogue::find;
    use super::super::test_dir::TestDir;
    use super::*;

    fn resolve(model: &str, requested: Option<&str>) -> Result<String> {
        resolve_language(find(model).unwrap(), requested)
    }

    #[test]
    fn locale_tags_become_whisper_codes() {
        for (tag, code) in [
            (None, "auto"),
            (Some(""), "auto"),
            (Some("auto"), "auto"),
            (Some("pt-BR"), "pt"),
            (Some("EN_us"), "en"),
            (Some("nb-NO"), "no"),
            (Some("fil-PH"), "tl"),
        ] {
            assert_eq!(resolve("base", tag).unwrap(), code);
        }
    }

    #[test]
    fn languages_the_model_cannot_transcribe_are_rejected() {
        assert_eq!(resolve("base.en", None).unwrap(), "en");
        assert_eq!(resolve("base.en", Some("en-GB")).unwrap(), "en");
        for (model, tag) in [("base", "xx"), ("base", "tlh-KX"), ("base.en", "pt-BR")] {
            assert!(matches!(
                resolve(model, Some(tag)),
                Err(Error::LanguageNotSupported(_))
            ));
        }
    }

    #[test]
    fn annotations_are_told_apart_from_speech() {
        for text in [" [BLANK_AUDIO]", "(wind blowing)", " *music* "] {
            assert!(is_annotation(text));
        }
        for text in [" Hello.", "(Laughs) hello", "It costs [about] ten."] {
            assert!(!is_annotation(text));
        }
    }

    #[test]
    fn a_file_that_is_not_a_model_is_reported() {
        let dir = TestDir::new();
        let path = dir.path().join("ggml-tiny.bin");
        std::fs::write(&path, b"not a model").unwrap();
        let outcome = ModelCache::default().load(find("tiny").unwrap(), &path);
        assert!(matches!(outcome, Err(Error::RecognitionFailed(_))));
    }
}

/// These run real inference on speech synthesized by macOS:
/// `STT_TEST_MODEL=/path/to/ggml-tiny.bin cargo test -- --ignored`
#[cfg(all(test, target_os = "macos"))]
mod inference_tests {
    use super::super::catalogue::find;
    use super::super::resample::Resampler;
    use super::super::test_dir::TestDir;
    use super::*;

    fn model() -> (ModelCache, Arc<Model>) {
        let path = std::env::var("STT_TEST_MODEL").expect("STT_TEST_MODEL is not set");
        let cache = ModelCache::default();
        let model = cache.load(find("tiny").unwrap(), path.as_ref()).unwrap();
        (cache, model)
    }

    /// Speaks `text` and hears it back through a microphone at `rate`.
    fn speak(text: &str, rate: u32) -> Vec<i16> {
        let dir = TestDir::new();
        let path = dir.path().join("speech.wav");
        let status = std::process::Command::new("say")
            .args(["-v", "Samantha", "-o"])
            .arg(&path)
            .arg(format!("--data-format=LEI16@{rate}"))
            .arg(text)
            .status()
            .unwrap();
        assert!(status.success());

        let mut resampler = Resampler::new(rate);
        let mut samples = Vec::new();
        for sample in hound::WavReader::open(&path).unwrap().samples::<i16>() {
            let sample = f32::from(sample.unwrap()) / 32_768.0;
            resampler.push(sample, |sample| samples.push((sample * 32_767.0) as i16));
        }
        samples
    }

    #[test]
    #[ignore = "needs STT_TEST_MODEL"]
    fn speech_is_transcribed_at_any_microphone_rate() {
        let (_cache, model) = model();
        for rate in [8_000, 16_000, 44_100, 48_000] {
            let speech = speak("Open the window and turn off the kitchen light.", rate);
            for language in ["auto", "en"] {
                let transcript = model.transcribe(&speech, language).unwrap();
                assert_eq!(
                    transcript, "Open the window and turn off the kitchen light.",
                    "at {rate} Hz, language {language}"
                );
            }
        }
    }

    #[test]
    #[ignore = "needs STT_TEST_MODEL"]
    fn a_single_word_is_enough() {
        let (_cache, model) = model();
        let transcript = model.transcribe(&speak("Goodbye", 44_100), "en").unwrap();
        assert_eq!(transcript, "Goodbye.");
    }

    #[test]
    #[ignore = "needs STT_TEST_MODEL"]
    fn audio_longer_than_whispers_window_is_transcribed_whole() {
        let (_cache, model) = model();
        let sentence = "The mayor opens the wooden box and reads the letter again. ";
        let speech = speak(&sentence.repeat(14), 44_100);
        assert!(speech.len() > 40 * SAMPLE_RATE as usize);
        let transcript = model.transcribe(&speech, "en").unwrap();
        assert_eq!(transcript.matches("wooden box").count(), 14);
    }

    #[test]
    #[ignore = "needs STT_TEST_MODEL"]
    fn silence_is_not_speech() {
        let (_cache, model) = model();
        let hiss = |n: usize| ((n * 7_919) % 41) as i16 - 20;
        for samples in [
            vec![0; 100],
            vec![0; 4 * SAMPLE_RATE as usize],
            (0..4 * SAMPLE_RATE as usize).map(hiss).collect(),
        ] {
            for language in ["auto", "en"] {
                let outcome = model.transcribe(&samples, language);
                assert!(matches!(outcome, Err(Error::NoSpeech)), "{outcome:?}");
            }
        }
    }

    #[test]
    #[ignore = "needs STT_TEST_MODEL"]
    fn a_model_stays_in_memory_until_it_is_dropped() {
        let (cache, model) = model();
        let tiny = find("tiny").unwrap();
        // Not a real path: the cached model must be the one returned.
        let cached = |cache: &ModelCache| cache.load(tiny, "/nowhere".as_ref());
        assert!(Arc::ptr_eq(&cached(&cache).unwrap(), &model));

        cache.retain(tiny);
        cache.evict(find("base").unwrap());
        assert!(cached(&cache).is_ok());

        cache.evict(tiny);
        assert!(cached(&cache).is_err());
    }

    #[test]
    #[ignore = "needs STT_TEST_MODEL"]
    fn shutting_down_abandons_a_transcription() {
        let (cache, model) = model();
        let audio = vec![0; 300 * SAMPLE_RATE as usize];
        let worker = std::thread::spawn(move || model.transcribe(&audio, "en"));
        std::thread::sleep(Duration::from_millis(500));

        let started = Instant::now();
        cache.shut_down();
        assert!(started.elapsed() < SHUTDOWN_TIMEOUT);
        assert!(matches!(
            worker.join().unwrap(),
            Err(Error::RecognitionFailed(_))
        ));
    }
}
