use std::sync::{Arc, Mutex};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, Sample, SampleFormat, SizedSample, StreamError, SupportedStreamConfig};

use super::lock;
use super::resample::{Resampler, SAMPLE_RATE};
use super::session::EndSignal;
use crate::error::{Error, Result};

/// The longest session: 10 minutes, about 19 MB of audio.
pub const MAX_MINUTES: usize = 10;
const MAX_SAMPLES: usize = SAMPLE_RATE as usize * 60 * MAX_MINUTES;

/// What a session has heard: mono 16-bit audio at [`SAMPLE_RATE`].
pub type Recording = Arc<Mutex<Vec<i16>>>;

/// Starts capturing the default microphone into `recording`. The microphone is
/// released when the stream is dropped.
pub fn open_microphone(recording: Recording, end: EndSignal) -> Result<cpal::Stream> {
    let device = cpal::default_host()
        .default_input_device()
        .ok_or_else(|| Error::Audio("no microphone found".into()))?;
    let config = device
        .default_input_config()
        .map_err(|e| Error::Audio(format!("cannot read the microphone's format: {e}")))?;

    let stream = match config.sample_format() {
        SampleFormat::I16 => build::<i16>(&device, &config, recording, end),
        SampleFormat::U16 => build::<u16>(&device, &config, recording, end),
        SampleFormat::I32 => build::<i32>(&device, &config, recording, end),
        SampleFormat::F32 => build::<f32>(&device, &config, recording, end),
        other => Err(Error::Audio(format!("unsupported sample format: {other}"))),
    }?;
    stream
        .play()
        .map_err(|e| Error::Audio(format!("cannot start the microphone: {e}")))?;
    Ok(stream)
}

fn build<T>(
    device: &cpal::Device,
    config: &SupportedStreamConfig,
    recording: Recording,
    end: EndSignal,
) -> Result<cpal::Stream>
where
    T: SizedSample + Send + 'static,
    f32: FromSample<T>,
{
    let channels = usize::from(config.channels()).max(1);
    let mut resampler = Resampler::new(config.sample_rate());
    let broken = end.clone();

    device
        .build_input_stream(
            &config.config(),
            move |data: &[T], _: &cpal::InputCallbackInfo| {
                let mut recording = lock(&recording);
                for frame in data.chunks(channels) {
                    resampler.push(downmix(frame), |sample| {
                        recording.push(i16::from_sample(sample));
                    });
                }
                if recording.len() >= MAX_SAMPLES {
                    recording.truncate(MAX_SAMPLES);
                    end.send(Error::Timeout(format!(
                        "a session cannot be longer than {MAX_MINUTES} minutes"
                    )));
                }
            },
            move |error| match error {
                // A glitch, not a reason to lose the rest of the session.
                StreamError::BufferUnderrun => log::warn!("microphone glitch: {error}"),
                error => broken.send(Error::Audio(error.to_string())),
            },
            None,
        )
        .map_err(|e| Error::Audio(format!("cannot open the microphone: {e}")))
}

fn downmix<T>(frame: &[T]) -> f32
where
    T: Copy,
    f32: FromSample<T>,
{
    let sum: f32 = frame.iter().map(|&sample| f32::from_sample_(sample)).sum();
    sum / frame.len() as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn channels_are_averaged_whatever_the_format() {
        assert_eq!(downmix(&[0.5f32, -0.5]), 0.0);
        assert_eq!(downmix(&[i16::MIN, i16::MIN]), -1.0);
        assert_eq!(downmix(&[32_768u16]), 0.0);
        assert_eq!(downmix(&[i32::MIN, 0]), -0.5);
    }
}
