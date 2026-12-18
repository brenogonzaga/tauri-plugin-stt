use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::catalogue::ModelSpec;
use super::events::EventSink;
use super::lock;
use super::store::ModelStore;
use crate::error::{Error, Result};
use crate::models::{DownloadProgress, DownloadStatus};

/// How long the server may go silent before the download is given up. Applies
/// to each read, so a slow connection is fine as long as it keeps moving.
const STALL_TIMEOUT: Duration = Duration::from_secs(60);

const PROGRESS_INTERVAL: Duration = Duration::from_millis(250);

/// The downloads in flight, each with the flag that cancels it.
#[derive(Default)]
pub struct Downloads(Mutex<HashMap<&'static str, Arc<AtomicBool>>>);

impl Downloads {
    /// Downloads a model into the store, reporting progress along the way.
    pub fn install(
        &self,
        spec: &'static ModelSpec,
        store: &ModelStore,
        sink: &EventSink,
    ) -> Result<()> {
        let cancelled = Arc::new(AtomicBool::new(false));
        {
            let mut downloads = lock(&self.0);
            if downloads.contains_key(spec.id) {
                return Err(Error::Busy(format!("{} is already downloading", spec.id)));
            }
            downloads.insert(spec.id, Arc::clone(&cancelled));
        }

        let report = |status, details: DownloadProgress| {
            sink.download_progress(&DownloadProgress {
                status,
                model_id: spec.id.into(),
                model: spec.file_name(),
                ..details
            });
        };

        report(DownloadStatus::Downloading, DownloadProgress::at(0));
        let partial = store.partial_path(spec);
        let outcome = fetch(&spec.url(), &partial, &cancelled, |downloaded, total| {
            let percent = total.map_or(0, |total| downloaded * 100 / total.max(1));
            report(
                DownloadStatus::Downloading,
                DownloadProgress {
                    downloaded: Some(downloaded),
                    total,
                    ..DownloadProgress::at(percent as u8)
                },
            );
        })
        .and_then(|()| store.add(spec, &partial));
        lock(&self.0).remove(spec.id);

        match &outcome {
            Ok(()) => report(DownloadStatus::Complete, DownloadProgress::at(100)),
            Err(error) => {
                let _ = fs::remove_file(&partial);
                report(
                    DownloadStatus::Error,
                    DownloadProgress {
                        message: Some(error.to_string()),
                        ..Default::default()
                    },
                );
            }
        }
        outcome
    }

    pub fn cancel(&self, spec: &ModelSpec) {
        if let Some(cancelled) = lock(&self.0).get(spec.id) {
            cancelled.store(true, Ordering::Relaxed);
        }
    }
}

/// Downloads `url` into `dest`, failing unless the result is a complete GGML
/// file.
fn fetch(
    url: &str,
    dest: &Path,
    cancelled: &AtomicBool,
    mut on_progress: impl FnMut(u64, Option<u64>),
) -> Result<()> {
    let network = |e: reqwest::Error| Error::Network(e.to_string());
    let mut response = reqwest::blocking::Client::builder()
        .timeout(STALL_TIMEOUT)
        .build()
        .and_then(|client| client.get(url).send())
        .and_then(|response| response.error_for_status())
        .map_err(network)?;

    let total = response.content_length();
    let mut file = File::create(dest)?;
    let mut downloaded = 0;
    let mut magic = Vec::new();
    let mut last_report = Instant::now();
    let mut chunk = vec![0; 64 * 1024];
    loop {
        if cancelled.load(Ordering::Relaxed) {
            return Err(Error::Cancelled("the download was cancelled".into()));
        }
        let read = response
            .read(&mut chunk)
            .map_err(|e| Error::Network(e.to_string()))?;
        if read == 0 {
            break;
        }
        file.write_all(&chunk[..read])?;
        if magic.len() < GGML_MAGIC.len() {
            magic.extend_from_slice(&chunk[..read.min(GGML_MAGIC.len())]);
        }
        downloaded += read as u64;
        if last_report.elapsed() >= PROGRESS_INTERVAL {
            last_report = Instant::now();
            on_progress(downloaded, total);
        }
    }

    // A connection cut mid-stream can look like a clean end of the body.
    if total.is_some_and(|total| total != downloaded) {
        return Err(Error::Network(format!(
            "incomplete download: got {downloaded} of {} bytes",
            total.unwrap_or_default()
        )));
    }
    if !magic.starts_with(GGML_MAGIC) {
        return Err(Error::Network(
            "the server did not send a Whisper model".into(),
        ));
    }
    Ok(file.sync_all()?)
}

/// `ggml`, written as a little-endian integer.
const GGML_MAGIC: &[u8] = b"lmgg";

#[cfg(test)]
mod tests {
    use super::super::test_dir::TestDir;
    use super::*;
    use std::io::{BufRead, BufReader};
    use std::net::TcpListener;

    /// Serves `body` once, declaring `length` bytes.
    fn serve(status: &str, length: usize, body: &'static [u8]) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let head = format!("HTTP/1.1 {status}\r\nContent-Length: {length}\r\n\r\n");
        std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let request = BufReader::new(stream.try_clone().unwrap());
            request
                .lines()
                .find(|line| line.as_ref().unwrap().is_empty());
            stream.write_all(head.as_bytes()).unwrap();
            stream.write_all(body).unwrap();
        });
        url
    }

    fn fetch_into(dir: &TestDir, url: &str, cancelled: bool) -> Result<Vec<u8>> {
        let dest = dir.path().join("model.part");
        fetch(url, &dest, &AtomicBool::new(cancelled), |_, _| {})?;
        Ok(fs::read(dest)?)
    }

    #[test]
    fn a_complete_model_is_saved() {
        let url = serve("200 OK", 8, b"lmggdata");
        assert_eq!(
            fetch_into(&TestDir::new(), &url, false).unwrap(),
            b"lmggdata"
        );
    }

    #[test]
    fn a_truncated_or_bogus_download_is_rejected() {
        for (status, length, body) in [
            ("200 OK", 100, b"lmggdata".as_slice()),
            ("200 OK", 15, b"<!DOCTYPE html>"),
            ("200 OK", 0, b""),
            ("404 Not Found", 0, b""),
        ] {
            let url = serve(status, length, body);
            let outcome = fetch_into(&TestDir::new(), &url, false);
            assert!(matches!(outcome, Err(Error::Network(_))), "{outcome:?}");
        }
    }

    #[test]
    fn a_cancelled_download_stops() {
        let url = serve("200 OK", 8, b"lmggdata");
        let outcome = fetch_into(&TestDir::new(), &url, true);
        assert!(matches!(outcome, Err(Error::Cancelled(_))));
    }
}
