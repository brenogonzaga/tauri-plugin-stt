use std::sync::mpsc;
use std::thread;

use serde::Serialize;
use tauri::{AppHandle, Emitter, Runtime};

use crate::error::Error;
use crate::models::{DownloadProgress, RecognitionResult, RecognitionState, RecognitionStatus};

type Event = (&'static str, serde_json::Value);

/// Emits plugin events to the frontend.
///
/// Events go through a queue drained by a thread of its own: they reach the
/// app in order, and a Rust listener that calls back into the plugin cannot
/// deadlock whoever is emitting.
#[derive(Clone)]
pub struct EventSink(mpsc::Sender<Event>);

impl EventSink {
    pub fn new<R: Runtime>(app: &AppHandle<R>) -> Self {
        let app = app.clone();
        let (sink, events) = Self::queue();
        thread::spawn(move || {
            for (event, payload) in events {
                // Two names for one event: `stt://…` for Rust-side listeners,
                // `plugin:stt:…` for the guest bindings.
                let _ = app.emit(&format!("stt://{event}"), &payload);
                let _ = app.emit(&format!("plugin:stt:{event}"), &payload);
            }
        });
        sink
    }

    pub fn queue() -> (Self, mpsc::Receiver<Event>) {
        let (tx, rx) = mpsc::channel();
        (Self(tx), rx)
    }

    pub fn state_change(&self, state: RecognitionState, language: Option<String>) {
        let status = RecognitionStatus {
            state,
            is_available: true,
            language,
        };
        self.emit("stateChange", status);
    }

    pub fn result(&self, result: &RecognitionResult) {
        self.emit("result", result);
    }

    pub fn error(&self, error: &Error) {
        self.emit("error", error);
    }

    pub fn download_progress(&self, progress: &DownloadProgress) {
        self.emit("download-progress", progress);
    }

    fn emit(&self, event: &'static str, payload: impl Serialize) {
        if let Ok(payload) = serde_json::to_value(payload) {
            let _ = self.0.send((event, payload));
        }
    }
}
