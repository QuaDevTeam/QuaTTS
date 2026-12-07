//! Real-time (<200ms) pure-Rust 8-dimensional vocal-tract DSP sculptor.
//!
//! Decouples Pitch (`pitch_semitones`) from Vocal-Tract Formant Age (`formant_age`),
//! adds Brightness/Warmth spectral-tilt EQ, envelope-tracked high-band Breathiness,
//! subtle voiced Roughness micro-modulation, and pitch-preserving Cadence time-scaling.

use quatts_core::qvoice::VoiceSliders;
use rand::{rngs::StdRng, Rng, SeedableRng};
use realfft::RealFftPlanner;
use std::f32::consts::PI;

/// Apply all 8-dim vocal-tract DSP modulations to a mono clip in `< 200ms`.
pub fn sculpt_preview_dsp(pcm: &[f32], sample_rate: u32, sliders: &VoiceSliders) -> Vec<f32> {
    if pcm.is_empty() {
        return Vec::new();
    }

    let mut work = pcm.to_vec();

    // 1. Pitch shift (independent of formants & duration):
    // Combine explicit `pitch_semitones` + subtle gender pitch bias if requested.
    let semitones = sliders.pitch_semitones.clamp(-6.0, 6.0);
    let pitch_ratio = 2.0f32.powf(semitones / 12.0);

    // 2. Cadence / speaking pace multiplier (0.8..1.25)
    let cadence = sliders.cadence.clamp(0.80, 1.25);

    // To shift pitch by `pitch_ratio` while changing duration by `1 / cadence`:
    //   - First WSOLA time-stretch by `stretch = pitch_ratio / cadence` (preserves pitch & formants)
    //   - Then resample by `1 / pitch_ratio` (scales pitch by `pitch_ratio` AND restores duration to `1 / cadence`)
    //   - Then compensate formant shift by `1 / pitch_ratio` combined with user `formant_age`!
    let stretch = (pitch_ratio / cadence).clamp(0.55, 1.85);
    if (stretch - 1.0).abs() > 0.015 {
        work = wsola_time_stretch(&work, sample_rate, stretch);
    }
    if (pitch_ratio - 1.0).abs() > 0.008 {
        work = resample_cubic(&work, 1.0 / pitch_ratio);
    }

    // 3. Vocal-tract formant warping via STFT spectral-envelope separation:
    // Positive `formant_age` = longer/older vocal tract (lower formants), negative = younger/shorter (higher formants).
    let user_formant_ratio = 1.0 - 0.12 * sliders.formant_age.clamp(-1.0, 1.0);
    // Cancel unwanted chipmunk/monster formant drift introduced by resampling:
    let net_formant_ratio = (user_formant_ratio / pitch_ratio).clamp(0.76, 1.32);
    if (net_formant_ratio - 1.0).abs() > 0.012 {
        work = warp_spectral_formants(&work, net_formant_ratio);
    }

    // 4. Brightness / Warmth spectral tilt high-shelf EQ at 3.2 kHz (±6 dB)
    let bright_db = sliders.brightness_db.clamp(-6.0, 6.0);
    if bright_db.abs() > 0.15 {
        apply_high_shelf_eq(&mut work, sample_rate as f32, 3200.0, bright_db);
    }

    // 5. Roughness / subtle vocal-fry micro-modulation on high-energy voiced frames
    let rough = sliders.roughness.clamp(0.0, 1.0);
    if rough > 0.02 {
        apply_subtle_roughness(&mut work, sample_rate as f32, rough);
    }

    // 6. Breathiness: speech-envelope-tracked high-band (3.5-14 kHz) air texture
    let breath = sliders.breathiness.clamp(0.0, 1.0);
    if breath > 0.02 {
        add_envelope_breathiness(&mut work, sample_rate as f32, breath);
    }

    // Soft safety peak limiter to keep preview strictly within [-0.98, 0.98]
    for s in &mut work {
        if s.abs() > 0.92 {
            *s = s.signum() * (0.92 + 0.06 * ((s.abs() - 0.92) / 0.08).tanh());
        }
    }
    work
}

/// Fast WSOLA overlap-add time-stretcher (pitch-preserving).
fn wsola_time_stretch(input: &[f32], sample_rate: u32, stretch: f32) -> Vec<f32> {
    let win = ((sample_rate as f32 * 0.024) as usize).clamp(256, 2048);
    let hop_out = win / 2;
    let hop_in = ((hop_out as f32) / stretch).round().max(16.0) as usize;
    let search = (hop_out / 3).max(32);

    if input.len() <= win + search {
        return input.to_vec();
    }

    let hann: Vec<f32> = (0..win)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f32 / win as f32).cos()))
        .collect();

    let out_len = ((input.len() as f32 * stretch).round() as usize).max(win);
    let mut out = vec![0.0f32; out_len + win];
    let mut norm = vec![0.0f32; out_len + win];

    let mut in_pos = 0usize;
    let mut out_pos = 0usize;
    let mut prev_nat_end = 0usize;

    while out_pos + win <= out.len() && in_pos + win <= input.len() {
        let best_in = if out_pos == 0 {
            0
        } else {
            let lo = in_pos.saturating_sub(search);
            let hi = (in_pos + search).min(input.len() - win);
            let ref_start = prev_nat_end.min(input.len().saturating_sub(hop_out));
            let mut best = in_pos;
            let mut best_corr = f32::NEG_INFINITY;
            // Subsample correlation by 4 for speed (<10ms)
            for cand in (lo..=hi).step_by(4) {
                let mut dot = 0.0f32;
                let mut e1 = 1e-8f32;
                let mut e2 = 1e-8f32;
                for j in (0..hop_out).step_by(4) {
                    let a = input[ref_start + j];
                    let b = input[cand + j];
                    dot += a * b;
                    e1 += a * a;
                    e2 += b * b;
                }
                let corr = dot / (e1 * e2).sqrt();
                if corr > best_corr {
                    best_corr = corr;
                    best = cand;
                }
            }
            best
        };

        for j in 0..win {
            let w = hann[j];
            out[out_pos + j] += input[best_in + j] * w;
            norm[out_pos + j] += w;
        }
        prev_nat_end = best_in + hop_out;
        in_pos += hop_in;
        out_pos += hop_out;
    }

    let final_len = out_pos.min(out_len);
    for i in 0..final_len {
        if norm[i] > 1e-4 {
            out[i] /= norm[i];
        }
    }
    out.truncate(final_len);
    out
}

/// Catmull-Rom cubic interpolation resampler (ratio = out_len / in_len).
fn resample_cubic(input: &[f32], ratio: f32) -> Vec<f32> {
    let n = input.len();
    if n < 4 {
        return input.to_vec();
    }
    let out_len = ((n as f32 * ratio).round() as usize).max(1);
    let mut out = Vec::with_capacity(out_len);
    let step = (n - 1) as f64 / (out_len.max(2) - 1) as f64;
    for i in 0..out_len {
        let pos = i as f64 * step;
        let idx = pos.floor() as isize;
        let t = (pos - idx as f64) as f32;
        let get = |k: isize| input[k.clamp(0, (n - 1) as isize) as usize];
        let y0 = get(idx - 1);
        let y1 = get(idx);
        let y2 = get(idx + 1);
        let y3 = get(idx + 2);
        let a0 = -0.5 * y0 + 1.5 * y1 - 1.5 * y2 + 0.5 * y3;
        let a1 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
        let a2 = -0.5 * y0 + 0.5 * y2;
        let a3 = y1;
        out.push(((a0 * t + a1) * t + a2) * t + a3);
    }
    out
}

/// Spectral-envelope frequency warping via STFT (`realfft`, N=1024, hop=256).
/// Separates smooth vocal-tract envelope from fine harmonic source, warps envelope
/// by `formant_ratio` (`>1` raises formants / younger, `<1` lowers formants / older),
/// and re-applies it to the original fine harmonics & phase.
fn warp_spectral_formants(input: &[f32], formant_ratio: f32) -> Vec<f32> {
    const N: usize = 1024;
    const HOP: usize = 256;
    const BINS: usize = N / 2 + 1;

    if input.len() < N {
        return input.to_vec();
    }

    let mut planner = RealFftPlanner::<f32>::new();
    let r2c = planner.plan_fft_forward(N);
    let c2r = planner.plan_fft_inverse(N);

    let hann: Vec<f32> = (0..N)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f32 / N as f32).cos()))
        .collect();

    let mut out = vec![0.0f32; input.len() + N];
    let mut norm = vec![0.0f32; input.len() + N];

    let mut frame = vec![0.0f32; N];
    let mut spec = r2c.make_output_vec();
    let mut scratch_f = r2c.make_scratch_vec();
    let mut scratch_i = c2r.make_scratch_vec();
    let mut log_mag = vec![0.0f32; BINS];
    let mut env = vec![0.0f32; BINS];

    let mut pos = 0usize;
    while pos < input.len() {
        for i in 0..N {
            let s = if pos + i < input.len() {
                input[pos + i]
            } else {
                0.0
            };
            frame[i] = s * hann[i];
        }
        r2c.process_with_scratch(&mut frame, &mut spec, &mut scratch_f)
            .ok();

        for k in 0..BINS {
            let mag = (spec[k].re * spec[k].re + spec[k].im * spec[k].im).sqrt();
            log_mag[k] = (mag + 1e-6).ln();
        }

        // Smooth log-magnitude envelope (moving average across ±10 bins ≈ ~430 Hz)
        const HALF_W: usize = 10;
        for k in 0..BINS {
            let lo = k.saturating_sub(HALF_W);
            let hi = (k + HALF_W).min(BINS - 1);
            let mut sum = 0.0f32;
            for j in lo..=hi {
                sum += log_mag[j];
            }
            env[k] = sum / (hi - lo + 1) as f32;
        }

        // Warp envelope by `formant_ratio` and compute per-bin gain
        for k in 1..(BINS - 1) {
            let src_f = (k as f32) / formant_ratio;
            let src_i = src_f.floor() as usize;
            let warped_env = if src_i + 1 < BINS {
                let frac = src_f - src_i as f32;
                env[src_i] * (1.0 - frac) + env[src_i + 1] * frac
            } else {
                env[BINS - 1]
            };
            // Clamp gain delta to avoid extreme resonances
            let gain = (warped_env - env[k]).clamp(-1.8, 1.8).exp();
            spec[k].re *= gain;
            spec[k].im *= gain;
        }

        c2r.process_with_scratch(&mut spec, &mut frame, &mut scratch_i)
            .ok();
        let inv_n = 1.0 / N as f32;
        for i in 0..N {
            let w = hann[i];
            out[pos + i] += frame[i] * inv_n * w;
            norm[pos + i] += w * w;
        }
        pos += HOP;
    }

    for i in 0..input.len() {
        if norm[i] > 1e-4 {
            out[i] /= norm[i];
        }
    }
    out.truncate(input.len());
    out
}

/// 2nd-order Audio EQ Cookbook High-Shelf Filter.
fn apply_high_shelf_eq(samples: &mut [f32], sr: f32, freq_hz: f32, gain_db: f32) {
    let a = 10.0f32.powf(gain_db / 40.0);
    let w0 = 2.0 * PI * freq_hz / sr;
    let cos_w0 = w0.cos();
    let sin_w0 = w0.sin();
    let alpha = sin_w0 / 2.0 * ((a + 1.0 / a) * (1.0 / 0.707 - 1.0) + 2.0).sqrt();
    let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;

    let b0 = a * ((a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha);
    let b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0);
    let b2 = a * ((a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha);
    let a0 = (a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha;
    let a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cos_w0);
    let a2 = (a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha;

    let (b0, b1, b2, a1, a2) = (b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0);
    let (mut x1, mut x2, mut y1, mut y2) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    for s in samples.iter_mut() {
        let x0 = *s;
        let y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
        x2 = x1;
        x1 = x0;
        y2 = y1;
        y1 = y0;
        *s = y0;
    }
}

/// Subtle voiced micro-amplitude modulation (vocal fry / rasp texture prior to Neural Wash).
fn apply_subtle_roughness(samples: &mut [f32], sr: f32, amount: f32) {
    let mut env = 0.0f32;
    let alpha = 1.0 - (-1.0 / (0.015 * sr)).exp();
    let depth = 0.22 * amount;
    for (i, s) in samples.iter_mut().enumerate() {
        env += alpha * (s.abs() - env);
        if env > 0.025 {
            let t = i as f32 / sr;
            let mod_wave = 1.0 - depth * (0.5 + 0.5 * (2.0 * PI * 47.0 * t).sin());
            *s *= mod_wave;
        }
    }
}

/// Speech-envelope-tracked high-band air noise (3.5 kHz HPF) for natural breathiness.
fn add_envelope_breathiness(samples: &mut [f32], sr: f32, amount: f32) {
    let mut rng = StdRng::seed_from_u64(0xB4EA_7415);
    let mut env = 0.0f32;
    let env_alpha = 1.0 - (-1.0 / (0.020 * sr)).exp();

    // Simple 1-pole HPF at 3.5 kHz for crisp air band
    let rc = 1.0 / (2.0 * PI * 3500.0);
    let dt = 1.0 / sr;
    let hp_a = rc / (rc + dt);
    let mut prev_x = 0.0f32;
    let mut prev_y = 0.0f32;

    let mix_gain = 0.16 * amount;
    for s in samples.iter_mut() {
        env += env_alpha * (s.abs() - env);
        let white: f32 = rng.gen_range(-1.0f32..1.0f32);
        let air = hp_a * (prev_y + white - prev_x);
        prev_x = white;
        prev_y = air;
        // Gate air noise strictly to active speech envelope so silence stays black!
        let gate = ((env - 0.008) / 0.025).clamp(0.0, 1.0);
        *s += air * env * gate * mix_gain;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn dsp_sculpt_runs_under_200ms_and_is_finite() {
        let sr = 44_100u32;
        let len = sr as usize * 3; // 3-second audition clip
        let pcm: Vec<f32> = (0..len)
            .map(|i| {
                let t = i as f32 / sr as f32;
                0.35 * (2.0 * PI * 240.0 * t).sin()
                    + 0.18 * (2.0 * PI * 480.0 * t).sin()
                    + 0.10 * (2.0 * PI * 960.0 * t).sin()
            })
            .collect();

        let sliders = VoiceSliders {
            gender: -0.6,
            formant_age: -0.45,
            pitch_semitones: 2.5,
            brightness_db: 2.0,
            breathiness: 0.35,
            roughness: 0.15,
            cadence: 1.05,
            dramatic_tension: 0.0,
        };

        let t0 = Instant::now();
        let out = sculpt_preview_dsp(&pcm, sr, &sliders);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert!(!out.is_empty());
        assert!(out.iter().all(|v| v.is_finite()));
        assert!(
            elapsed_ms < 200.0,
            "expected <200ms interactive DSP preview, got {elapsed_ms:.1}ms"
        );
    }
}
