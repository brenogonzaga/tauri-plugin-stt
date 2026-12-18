use std::any::Any;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{mpsc, Arc};
use std::thread;
use std::time::{Duration, Instant};

use super::capture::Recording;
use super::events::EventSink;
use super::lock;
use super::wav;
use crate::error::{Error, Result};
use crate::models::{RecognitionResult, RecognitionState};

pub type Reply<T> = mpsc::Sender<T>;

/// An open microphone; dropping it releases the device.
pub type Microphone = Box<dyn Any>;

pub type OpenMicrophone = Box<dyn Fn(Recording, EndSignal) -> Result<Microphone> + Send>;

/// Turns the audio of one session into text.
pub type Transcriber = Box<dyn FnOnce(&[i16]) -> Result<String> + Send>;

/// What one session was asked to do.
pub struct Request {
    pub language: Option<String>,
    pub max_duration: Option<Duration>,
    pub include_audio: bool,
    pub transcribe: Transcriber,
}

pub enum Command {
    Start(Request, Reply<Result<()>>),
    Stop(Reply<()>),
    IsBusy(Reply<bool>),
    /// The session with this id cannot go on recording.
    End(u64, Error),
    /// A transcription is over; carries the language it was asked for.
    Transcribed(Option<String>),
    /// The app is quitting: drops the session along with everything it holds.
    ShutDown,
}

/// Lets the microphone end the session it belongs to.
///
/// Carries the session's id, so a signal that is still queued when the app
/// stops and starts again cannot end the wrong session.
#[derive(Clone)]
pub struct EndSignal {
    session: u64,
    commands: mpsc::Sender<Command>,
}

impl EndSignal {
    pub fn send(&self, reason: Error) {
        let _ = self.commands.send(Command::End(self.session, reason));
    }
}

struct Session {
    id: u64,
    microphone: Microphone,
    recording: Recording,
    deadline: Option<Instant>,
    request: Request,
}

/// Runs on its own thread, which owns the microphone and decides, one command
/// at a time, what state the recognizer is in.
pub struct Recognizer {
    sink: EventSink,
    commands: mpsc::Sender<Command>,
    open_microphone: OpenMicrophone,
    session: Option<Session>,
    /// Sessions may overlap: a new one can start while the previous is still
    /// being transcribed.
    transcribing: usize,
    last_id: u64,
}

impl Recognizer {
    /// Starts the recognizer's thread, which runs for as long as the app does.
    pub fn spawn(sink: EventSink, open_microphone: OpenMicrophone) -> mpsc::Sender<Command> {
        let (commands, rx) = mpsc::channel();
        let sender = commands.clone();
        thread::spawn(move || {
            let mut recognizer = Self {
                sink,
                commands,
                open_microphone,
                session: None,
                transcribing: 0,
                last_id: 0,
            };
            loop {
                match recognizer.next_command(&rx) {
                    Command::ShutDown => break,
                    command => recognizer.handle(command),
                }
            }
        });
        sender
    }

    /// Waits for a command, or for the running session's time to be up.
    fn next_command(&self, commands: &mpsc::Receiver<Command>) -> Command {
        let Some((id, deadline)) = self
            .session
            .as_ref()
            .and_then(|session| Some((session.id, session.deadline?)))
        else {
            return commands.recv().unwrap_or(Command::ShutDown);
        };
        match commands.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
            Ok(command) => command,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                Command::End(id, Error::Timeout("maxDuration was reached".into()))
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => Command::ShutDown,
        }
    }

    fn handle(&mut self, command: Command) {
        match command {
            Command::Start(request, reply) => {
                let language = request.language.clone();
                let outcome = self.start(request);
                let started = outcome.is_ok();
                let abandoned = reply.send(outcome).is_err();
                if started && abandoned {
                    // The caller gave up waiting, so nobody would ever stop
                    // this session.
                    self.session = None;
                } else if started {
                    self.sink
                        .state_change(RecognitionState::Listening, language);
                }
            }
            Command::Stop(reply) => {
                self.finish(None);
                let _ = reply.send(());
            }
            Command::IsBusy(reply) => {
                let _ = reply.send(self.session.is_some() || self.transcribing > 0);
            }
            Command::End(id, reason) => {
                if self
                    .session
                    .as_ref()
                    .is_some_and(|session| session.id == id)
                {
                    self.finish(Some(reason));
                }
            }
            Command::Transcribed(language) => {
                self.transcribing -= 1;
                if self.transcribing == 0 && self.session.is_none() {
                    self.sink.state_change(RecognitionState::Idle, language);
                }
            }
            // Ends the loop that feeds this.
            Command::ShutDown => {}
        }
    }

    fn start(&mut self, request: Request) -> Result<()> {
        if self.session.is_some() {
            return Err(Error::AlreadyListening);
        }
        self.last_id += 1;
        let recording = Recording::default();
        let end = EndSignal {
            session: self.last_id,
            commands: self.commands.clone(),
        };
        self.session = Some(Session {
            id: self.last_id,
            microphone: (self.open_microphone)(Arc::clone(&recording), end)?,
            recording,
            deadline: request.max_duration.map(|limit| Instant::now() + limit),
            request,
        });
        Ok(())
    }

    /// Ends the running session, if any: releases the microphone, reports why
    /// it ended unasked, and has what was heard transcribed.
    fn finish(&mut self, reason: Option<Error>) {
        let Some(session) = self.session.take() else {
            return;
        };
        drop(session.microphone);
        let samples = std::mem::take(&mut *lock(&session.recording));
        let Request {
            language,
            include_audio,
            transcribe,
            ..
        } = session.request;

        if let Some(reason) = &reason {
            self.sink.error(reason);
        }
        self.sink
            .state_change(RecognitionState::Processing, language.clone());
        self.transcribing += 1;

        let sink = self.sink.clone();
        let commands = self.commands.clone();
        thread::spawn(move || {
            let transcript = catch_unwind(AssertUnwindSafe(|| transcribe(&samples)))
                .unwrap_or_else(|_| Err(Error::RecognitionFailed("transcription crashed".into())));
            match transcript {
                Ok(transcript) => sink.result(&RecognitionResult {
                    transcript,
                    is_final: true,
                    confidence: None,
                    alternatives: Vec::new(),
                    audio_data: include_audio.then(|| wav::encode_base64(&samples)),
                }),
                Err(error) => sink.error(&error),
            }
            let _ = commands.send(Command::Transcribed(language));
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    const PATIENCE: Duration = Duration::from_secs(5);

    /// A recognizer with a fake microphone that hears `[1, 2, 3]`.
    struct Fixture {
        commands: mpsc::Sender<Command>,
        events: mpsc::Receiver<(&'static str, serde_json::Value)>,
        /// The signal handed to each microphone opened so far.
        signals: Arc<Mutex<Vec<EndSignal>>>,
        /// One clone is held per open microphone.
        device: Arc<()>,
    }

    impl Fixture {
        fn new() -> Self {
            let (sink, events) = EventSink::queue();
            let signals = Arc::new(Mutex::new(Vec::new()));
            let device = Arc::new(());
            let (opened, held) = (Arc::clone(&signals), Arc::clone(&device));
            let commands = Recognizer::spawn(
                sink,
                Box::new(move |recording, end| {
                    lock(&recording).extend([1, 2, 3]);
                    lock(&opened).push(end);
                    Ok(Box::new(Arc::clone(&held)))
                }),
            );
            Self {
                commands,
                events,
                signals,
                device,
            }
        }

        fn start(&self, max_duration: Option<Duration>, transcribe: Transcriber) -> Result<()> {
            let (reply, response) = mpsc::channel();
            let request = Request {
                language: Some("en-US".into()),
                max_duration,
                include_audio: false,
                transcribe,
            };
            self.commands.send(Command::Start(request, reply)).unwrap();
            response.recv_timeout(PATIENCE).unwrap()
        }

        fn stop(&self) {
            let (reply, response) = mpsc::channel();
            self.commands.send(Command::Stop(reply)).unwrap();
            response.recv_timeout(PATIENCE).unwrap();
        }

        fn is_busy(&self) -> bool {
            let (reply, response) = mpsc::channel();
            self.commands.send(Command::IsBusy(reply)).unwrap();
            response.recv_timeout(PATIENCE).unwrap()
        }

        fn microphone_is_open(&self) -> bool {
            Arc::strong_count(&self.device) > 2
        }

        /// The next events, each as its state, transcript or error code.
        fn expect(&self, expected: &[&str]) {
            let seen: Vec<String> = expected
                .iter()
                .map(|_| self.events.recv_timeout(PATIENCE).expect("missing event"))
                .map(|(event, payload)| {
                    let key = match event {
                        "stateChange" => "state",
                        "result" => "transcript",
                        _ => "code",
                    };
                    payload[key].as_str().unwrap().to_string()
                })
                .collect();
            assert_eq!(seen, expected);
        }

        fn expect_silence(&self) {
            let event = self.events.recv_timeout(Duration::from_millis(100));
            assert!(event.is_err(), "unexpected {event:?}");
        }
    }

    fn hears(text: &'static str) -> Transcriber {
        Box::new(move |samples| {
            assert_eq!(samples, [1, 2, 3]);
            Ok(text.into())
        })
    }

    #[test]
    fn a_session_listens_transcribes_and_goes_idle() {
        let recognizer = Fixture::new();
        recognizer.start(None, hears("hello")).unwrap();
        assert!(recognizer.microphone_is_open());

        recognizer.stop();
        assert!(!recognizer.microphone_is_open());
        recognizer.expect(&["listening", "processing", "hello", "idle"]);
        assert!(!recognizer.is_busy());
    }

    #[test]
    fn only_one_session_listens_at_a_time() {
        let recognizer = Fixture::new();
        recognizer.start(None, hears("first")).unwrap();
        assert!(matches!(
            recognizer.start(None, hears("second")),
            Err(Error::AlreadyListening)
        ));
        recognizer.stop();
        recognizer.expect(&["listening", "processing", "first", "idle"]);
        recognizer.expect_silence();
    }

    #[test]
    fn stopping_without_a_session_does_nothing() {
        let recognizer = Fixture::new();
        recognizer.stop();
        recognizer.expect_silence();
    }

    #[test]
    fn the_time_limit_ends_the_session() {
        let recognizer = Fixture::new();
        let limit = Some(Duration::from_millis(50));
        recognizer.start(limit, hears("hello")).unwrap();
        recognizer.expect(&["listening", "TIMEOUT", "processing", "hello", "idle"]);
        assert!(!recognizer.microphone_is_open());
    }

    #[test]
    fn a_broken_microphone_still_yields_what_it_heard() {
        let recognizer = Fixture::new();
        recognizer.start(None, hears("hello")).unwrap();
        let signal = lock(&recognizer.signals)[0].clone();
        signal.send(Error::Audio("unplugged".into()));
        signal.send(Error::Audio("still unplugged".into()));
        recognizer.expect(&["listening", "AUDIO_ERROR", "processing", "hello", "idle"]);
        recognizer.expect_silence();
    }

    #[test]
    fn a_late_signal_cannot_end_the_next_session() {
        let recognizer = Fixture::new();
        recognizer.start(None, hears("first")).unwrap();
        recognizer.stop();
        recognizer.expect(&["listening", "processing", "first", "idle"]);

        recognizer.start(None, hears("second")).unwrap();
        let stale = lock(&recognizer.signals)[0].clone();
        stale.send(Error::Audio("unplugged".into()));
        recognizer.stop();
        recognizer.expect(&["listening", "processing", "second", "idle"]);
    }

    #[test]
    fn idle_waits_for_every_overlapping_session() {
        let recognizer = Fixture::new();
        let (release, released) = mpsc::channel::<()>();
        let slow = Box::new(move |_: &[i16]| {
            released.recv_timeout(PATIENCE).unwrap();
            Ok("slow".into())
        });
        recognizer.start(None, slow).unwrap();
        recognizer.stop();
        recognizer.start(None, hears("fast")).unwrap();
        recognizer.expect(&["listening", "processing", "listening"]);

        release.send(()).unwrap();
        recognizer.expect(&["slow"]);
        recognizer.expect_silence();
        assert!(recognizer.is_busy());

        recognizer.stop();
        recognizer.expect(&["processing", "fast", "idle"]);
    }

    #[test]
    fn a_failed_or_crashed_transcription_is_reported() {
        let recognizer = Fixture::new();
        recognizer
            .start(None, Box::new(|_| Err(Error::NoSpeech)))
            .unwrap();
        recognizer.stop();
        recognizer.expect(&["listening", "processing", "NO_SPEECH", "idle"]);

        recognizer
            .start(None, Box::new(|_| panic!("boom")))
            .unwrap();
        recognizer.stop();
        recognizer.expect(&["listening", "processing", "RECOGNITION_FAILED", "idle"]);
    }

    #[test]
    fn quitting_releases_the_microphone() {
        let recognizer = Fixture::new();
        recognizer.start(None, hears("hello")).unwrap();
        recognizer.commands.send(Command::ShutDown).unwrap();
        let deadline = Instant::now() + PATIENCE;
        while recognizer.microphone_is_open() {
            assert!(Instant::now() < deadline, "still open");
            thread::yield_now();
        }
        recognizer.expect(&["listening"]);
        recognizer.expect_silence();
    }
}
