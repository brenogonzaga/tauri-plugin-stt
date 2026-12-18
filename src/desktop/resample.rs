/// Whisper only understands mono audio at this rate.
pub const SAMPLE_RATE: u32 = 16_000;

/// Brings mono audio from the device's rate to [`SAMPLE_RATE`].
///
/// Each output sample averages the stretch of input it covers, which also
/// keeps most of what lies above 8 kHz from folding into the speech band.
/// State survives between calls, so audio may arrive in chunks of any size.
pub struct Resampler {
    /// Input samples per output sample.
    step: f64,
    sum: f64,
    filled: f64,
}

impl Resampler {
    pub fn new(device_rate: u32) -> Self {
        Self {
            step: f64::from(device_rate) / f64::from(SAMPLE_RATE),
            sum: 0.0,
            filled: 0.0,
        }
    }

    pub fn push(&mut self, sample: f32, mut emit: impl FnMut(f32)) {
        let sample = f64::from(sample);
        let mut remaining = 1.0;
        while self.filled + remaining >= self.step {
            let used = self.step - self.filled;
            emit(((self.sum + sample * used) / self.step) as f32);
            remaining -= used;
            self.sum = 0.0;
            self.filled = 0.0;
        }
        self.sum += sample * remaining;
        self.filled += remaining;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn resample(input: &[f32], device_rate: u32) -> Vec<f32> {
        let mut resampler = Resampler::new(device_rate);
        let mut output = Vec::new();
        for &sample in input {
            resampler.push(sample, |sample| output.push(sample));
        }
        output
    }

    fn tone(frequency: f64, device_rate: u32) -> Vec<f32> {
        (0..device_rate)
            .map(|n| {
                let t = f64::from(n) / f64::from(device_rate);
                (t * frequency * std::f64::consts::TAU).sin() as f32
            })
            .collect()
    }

    fn peak(samples: &[f32]) -> f32 {
        samples
            .iter()
            .fold(0.0, |peak, sample| peak.max(sample.abs()))
    }

    #[test]
    fn one_second_stays_one_second_at_any_rate() {
        for rate in [
            8_000, 11_025, 16_000, 22_050, 32_000, 44_100, 48_000, 96_000,
        ] {
            let length = resample(&vec![0.5; rate as usize], rate).len();
            let drift = length.abs_diff(SAMPLE_RATE as usize);
            assert!(drift <= 1, "{rate} Hz became {length} samples");
        }
    }

    #[test]
    fn audio_at_the_target_rate_is_untouched() {
        let input = tone(440.0, SAMPLE_RATE);
        assert_eq!(resample(&input, SAMPLE_RATE), input);
    }

    #[test]
    fn speech_keeps_its_pitch_and_level() {
        let output = resample(&tone(440.0, 44_100), 44_100);
        let crossings = output
            .windows(2)
            .filter(|pair| (pair[0] < 0.0) != (pair[1] < 0.0))
            .count();
        assert!(crossings.abs_diff(880) < 5, "{crossings} zero crossings");
        assert!((0.97..=1.0).contains(&peak(&output)));
    }

    #[test]
    fn what_cannot_be_represented_is_attenuated() {
        // Plain decimation would let this through at full level, as a 1 kHz
        // whistle that was never there.
        let output = resample(&tone(15_000.0, 48_000), 48_000);
        assert!(peak(&output) < 0.2, "aliased at {}", peak(&output));
    }
}
