use std::io::Cursor;

use base64::{engine::general_purpose::STANDARD, Engine};

use super::resample::SAMPLE_RATE;

/// Encodes mono 16-bit audio as a base64 WAV, so the frontend can play it
/// back without access to the file system.
pub fn encode_base64(samples: &[i16]) -> String {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: SAMPLE_RATE,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut wav = Cursor::new(Vec::with_capacity(44 + samples.len() * 2));
    let written = hound::WavWriter::new(&mut wav, spec).and_then(|mut writer| {
        for &sample in samples {
            writer.write_sample(sample)?;
        }
        writer.finalize()
    });
    // Nothing a Vec does can fail, and 10 minutes is far from WAV's 4 GB.
    written.expect("writing a short WAV to memory");
    STANDARD.encode(wav.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_audio_survives_the_round_trip() {
        let samples = [0, 1, -1, i16::MAX, i16::MIN];
        let bytes = STANDARD.decode(encode_base64(&samples)).unwrap();
        let mut wav = hound::WavReader::new(Cursor::new(bytes)).unwrap();
        assert_eq!(wav.spec().sample_rate, SAMPLE_RATE);
        assert_eq!(wav.spec().channels, 1);
        let decoded: Vec<i16> = wav.samples().map(Result::unwrap).collect();
        assert_eq!(decoded, samples);
    }
}
