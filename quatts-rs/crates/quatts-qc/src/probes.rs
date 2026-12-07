//! Pure-Rust studio acoustic probes: ITU-R BS.1770-4 K-weighted LUFS,
//! True Peak (dBTP), NF15 noise floor, BW99 spectral bandwidth, clipping, and UI waveform peaks.

use realfft::RealFftPlanner;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AcousticMetrics {
    pub duration_sec: f32,
    pub rms_db: f32,
    pub lufs: f32,
    pub true_peak_dbtp: f32,
    pub nf15_db: f32,
    pub bw99_khz: f32,
    pub clip_ratio: f32,
    pub hf_shriek_ratio: f32,
    pub waveform_peaks: Vec<f32>,
}

/// Apply ITU-R BS.1770-4 K-weighting (pre-filter high-shelf + RLB high-pass) and compute integrated LUFS.
pub fn measure_lufs(samples: &[f32], sample_rate: u32) -> f32 {
    if samples.len() < 400 {
        return -70.0;
    }
    let sr = sample_rate as f64;

    // Stage 1: High-shelf (+4 dB above ~1681 Hz) — exact bilinear transform for arbitrary sample rate
    let (s1_b0, s1_b1, s1_b2, s1_a1, s1_a2) = bs1770_pre_filter(sr);
    // Stage 2: High-pass RLB filter (~38 Hz)
    let (s2_b0, s2_b1, s2_b2, s2_a1, s2_a2) = bs1770_rlb_filter(sr);

    let mut filtered = Vec::with_capacity(samples.len());
    let (mut x1, mut x2, mut y1, mut y2) = (0.0f64, 0.0, 0.0, 0.0);
    let (mut u1, mut u2, mut v1, mut v2) = (0.0f64, 0.0, 0.0, 0.0);
    for &s in samples {
        let x0 = s as f64;
        let y0 = s1_b0 * x0 + s1_b1 * x1 + s1_b2 * x2 - s1_a1 * y1 - s1_a2 * y2;
        x2 = x1;
        x1 = x0;
        y2 = y1;
        y1 = y0;

        let v0 = s2_b0 * y0 + s2_b1 * u1 + s2_b2 * u2 - s2_a1 * v1 - s2_a2 * v2;
        u2 = u1;
        u1 = y0;
        v2 = v1;
        v1 = v0;
        filtered.push(v0);
    }

    // 400 ms gating blocks with 75% overlap (100 ms step) per ITU-R BS.1770-4
    let block_len = ((sr * 0.4) as usize).max(1).min(filtered.len());
    let step = ((sr * 0.1) as usize).max(1);
    let mut block_powers = Vec::new();
    let mut pos = 0usize;
    while pos + block_len <= filtered.len() {
        let ms = filtered[pos..pos + block_len]
            .iter()
            .map(|&v| v * v)
            .sum::<f64>()
            / block_len as f64;
        block_powers.push(ms);
        pos += step;
    }
    if block_powers.is_empty() {
        let ms = filtered.iter().map(|&v| v * v).sum::<f64>() / filtered.len().max(1) as f64;
        block_powers.push(ms);
    }

    // Absolute gate at -70 LUFS
    let abs_thresh = 10.0f64.powf((-70.0 + 0.691) / 10.0);
    let above_abs: Vec<f64> = block_powers
        .iter()
        .copied()
        .filter(|&p| p > abs_thresh)
        .collect();
    if above_abs.is_empty() {
        return -70.0;
    }
    let avg_abs = above_abs.iter().sum::<f64>() / above_abs.len() as f64;
    let rel_thresh = avg_abs * 10.0f64.powf(-10.0 / 10.0); // -10 LU relative gate
    let above_rel: Vec<f64> = above_abs
        .into_iter()
        .filter(|&p| p > rel_thresh)
        .collect();
    let final_p = if above_rel.is_empty() {
        avg_abs
    } else {
        above_rel.iter().sum::<f64>() / above_rel.len() as f64
    };
    (-0.691 + 10.0 * final_p.max(1e-12).log10()) as f32
}

fn bs1770_pre_filter(fs: f64) -> (f64, f64, f64, f64, f64) {
    let db = 3.999843853973347;
    let f0 = 1681.974450955533;
    let q = 0.7071752369554196;
    let k = (PI * f0 / fs).tan();
    let vh = 10.0f64.powf(db / 20.0);
    let vb = vh.powf(0.4996667741545416);
    let a0 = 1.0 + k / q + k * k;
    let b0 = (vh + vb * k / q + k * k) / a0;
    let b1 = 2.0 * (k * k - vh) / a0;
    let b2 = (vh - vb * k / q + k * k) / a0;
    let a1 = 2.0 * (k * k - 1.0) / a0;
    let a2 = (1.0 - k / q + k * k) / a0;
    (b0, b1, b2, a1, a2)
}

fn bs1770_rlb_filter(fs: f64) -> (f64, f64, f64, f64, f64) {
    let f0 = 38.13547087602444;
    let q = 0.5003270373238773;
    let k = (PI * f0 / fs).tan();
    let a0 = 1.0 + k / q + k * k;
    let b0 = 1.0 / a0;
    let b1 = -2.0 / a0;
    let b2 = 1.0 / a0;
    let a1 = 2.0 * (k * k - 1.0) / a0;
    let a2 = (1.0 - k / q + k * k) / a0;
    (b0, b1, b2, a1, a2)
}

/// Measure True Peak in dBTP using 4x Catmull-Rom cubic inter-sample interpolation.
pub fn measure_true_peak_dbtp(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return -120.0;
    }
    let mut peak = 0.0f32;
    let n = samples.len();
    for i in 0..n {
        peak = peak.max(samples[i].abs());
        if i >= 1 && i + 2 < n {
            let y0 = samples[i - 1];
            let y1 = samples[i];
            let y2 = samples[i + 1];
            let y3 = samples[i + 2];
            let a0 = -0.5 * y0 + 1.5 * y1 - 1.5 * y2 + 0.5 * y3;
            let a1 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
            let a2 = -0.5 * y0 + 0.5 * y2;
            let a3 = y1;
            for q in 1..4 {
                let t = q as f32 * 0.25;
                let v = ((a0 * t + a1) * t + a2) * t + a3;
                peak = peak.max(v.abs());
            }
        }
    }
    20.0 * peak.max(1e-7).log10()
}

/// Extract compact `num_bars` normalized peak waveform bars for QuaEditor UI mini-waveform preview.
pub fn extract_waveform_peaks(samples: &[f32], num_bars: usize) -> Vec<f32> {
    if samples.is_empty() || num_bars == 0 {
        return vec![0.0; num_bars];
    }
    let mut bars = Vec::with_capacity(num_bars);
    let step = samples.len() as f64 / num_bars as f64;
    for i in 0..num_bars {
        let lo = ((i as f64 * step).floor() as usize).min(samples.len() - 1);
        let hi = (((i + 1) as f64 * step).ceil() as usize).clamp(lo + 1, samples.len());
        let mut p = 0.0f32;
        for &s in &samples[lo..hi] {
            p = p.max(s.abs());
        }
        bars.push((p * 1000.0).round() / 1000.0);
    }
    bars
}

/// Compute full acoustic probe suite (`NF15`, `BW99`, `LUFS`, `dBTP`, clipping, shriek energy ratio).
pub fn analyze_acoustics(samples: &[f32], sample_rate: u32) -> AcousticMetrics {
    let duration_sec = samples.len() as f32 / sample_rate.max(1) as f32;
    if samples.is_empty() {
        return AcousticMetrics {
            duration_sec: 0.0,
            rms_db: -120.0,
            lufs: -70.0,
            true_peak_dbtp: -120.0,
            nf15_db: -120.0,
            bw99_khz: 0.0,
            clip_ratio: 0.0,
            hf_shriek_ratio: 0.0,
            waveform_peaks: vec![0.0; 48],
        };
    }

    let ms = samples.iter().map(|&s| (s as f64) * (s as f64)).sum::<f64>() / samples.len() as f64;
    let rms_db = (10.0 * ms.max(1e-12).log10()) as f32;
    let clipped = samples.iter().filter(|&&s| s.abs() >= 0.995).count();
    let clip_ratio = clipped as f32 / samples.len() as f32;

    // NF15: 15th percentile of 25ms frame RMS dB
    let frame_len = ((sample_rate as f32 * 0.025) as usize).max(64);
    let mut frame_dbs = Vec::new();
    for chunk in samples.chunks(frame_len) {
        if chunk.len() < frame_len / 2 {
            break;
        }
        let fms = chunk.iter().map(|&s| (s as f64) * (s as f64)).sum::<f64>() / chunk.len() as f64;
        frame_dbs.push((10.0 * fms.max(1e-12).log10()) as f32);
    }
    frame_dbs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let nf15_db = if frame_dbs.is_empty() {
        -120.0
    } else {
        frame_dbs[(frame_dbs.len() * 15) / 100]
    };

    // BW99 & High-Frequency Shriek Ratio (>3.5kHz energy / total) via averaged Welch power spectrum
    const FFT_N: usize = 1024;
    const BINS: usize = FFT_N / 2 + 1;
    let mut planner = RealFftPlanner::<f32>::new();
    let r2c = planner.plan_fft_forward(FFT_N);
    let mut power = vec![0.0f64; BINS];
    let mut buf = vec![0.0f32; FFT_N];
    let mut spec = r2c.make_output_vec();
    let mut scratch = r2c.make_scratch_vec();
    let hann: Vec<f32> = (0..FFT_N)
        .map(|i| 0.5 * (1.0 - (2.0 * std::f32::consts::PI * i as f32 / FFT_N as f32).cos()))
        .collect();

    let mut frames = 0usize;
    let mut pos = 0usize;
    while pos + FFT_N <= samples.len() {
        for i in 0..FFT_N {
            buf[i] = samples[pos + i] * hann[i];
        }
        if r2c.process_with_scratch(&mut buf, &mut spec, &mut scratch).is_ok() {
            for k in 0..BINS {
                power[k] += (spec[k].re as f64).powi(2) + (spec[k].im as f64).powi(2);
            }
            frames += 1;
        }
        pos += FFT_N / 2;
    }

    let total_p: f64 = power.iter().skip(1).sum::<f64>().max(1e-12);
    let hz_per_bin = sample_rate as f64 / FFT_N as f64;
    let mut cum = 0.0f64;
    let mut bw99_hz = 0.0f64;
    let mut hf_p = 0.0f64;
    for k in 1..BINS {
        let freq = k as f64 * hz_per_bin;
        cum += power[k];
        if bw99_hz == 0.0 && cum >= 0.99 * total_p {
            bw99_hz = freq;
        }
        if freq >= 3500.0 && freq <= 10000.0 {
            hf_p += power[k];
        }
    }
    let bw99_khz = if frames > 0 {
        (bw99_hz / 1000.0) as f32
    } else {
        0.0
    };
    let hf_shriek_ratio = (hf_p / total_p) as f32;

    AcousticMetrics {
        duration_sec,
        rms_db,
        lufs: measure_lufs(samples, sample_rate),
        true_peak_dbtp: measure_true_peak_dbtp(samples),
        nf15_db,
        bw99_khz,
        clip_ratio,
        hf_shriek_ratio,
        waveform_peaks: extract_waveform_peaks(samples, 48),
    }
}
