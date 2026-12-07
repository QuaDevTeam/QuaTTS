//! CAM++ 192-dim Speaker Embedding & Timbre Drift Lock (`ort` ONNX + deterministic fallback).
//!
//! Computes 80-bin Log-Mel Filterbank features in pure Rust and runs CAM++ ONNX inference
//! when `QUATTS_CAMPP_ONNX` (or cached CAM++ ONNX model) + ONNX Runtime are available,
//! falling back cleanly to a 192-dim multi-band spectral-cepstral speaker fingerprint so
//! offline builds and tests always produce deterministic cosine lock scores.

use quatts_core::qvoice::CAMPP_EMBEDDING_DIM;
use realfft::RealFftPlanner;
use std::f32::consts::PI;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

pub struct SpeakerEmbedder {
    _env: Option<ort::environment::Environment>,
    onnx_session: Option<Mutex<ort::session::Session>>,
    backend_name: &'static str,
}

impl SpeakerEmbedder {
    /// Load CAM++ ONNX if present (`explicit_path`, `QUATTS_CAMPP_ONNX`, `HF_HOME`, or `~/.cache/huggingface`),
    /// otherwise initialize the pure-Rust 192-dim spectral-cepstral embedder fallback.
    pub fn load_or_fallback(explicit_path: Option<&Path>) -> Self {
        let candidate = explicit_path
            .map(PathBuf::from)
            .or_else(|| std::env::var("QUATTS_CAMPP_ONNX").ok().map(PathBuf::from))
            .or_else(Self::find_cached_campp_onnx);

        if let Some(model_path) = candidate {
            if model_path.exists() {
                if let Ok(env) = ort::init().build() {
                    if let Ok(mut builder) = ort::session::Session::builder(&env) {
                        if let Ok(session) = builder.commit_from_file(&model_path) {
                            return Self {
                                _env: Some(env),
                                onnx_session: Some(Mutex::new(session)),
                                backend_name: "campp_onnx_192d",
                            };
                        }
                    }
                }
            }
        }

        Self {
            _env: None,
            onnx_session: None,
            backend_name: "spectral_cepstral_192d",
        }
    }

    pub fn backend_name(&self) -> &'static str {
        self.backend_name
    }

    fn find_cached_campp_onnx() -> Option<PathBuf> {
        let mut dirs = Vec::new();
        if let Ok(hf) = std::env::var("HF_HOME") {
            dirs.push(PathBuf::from(hf));
        }
        if let Ok(home) = std::env::var("HOME") {
            dirs.push(PathBuf::from(home).join(".cache/huggingface"));
        }
        for root in dirs {
            for rel in [
                "onnx/campplus_cn_en_common.onnx",
                "campplus.onnx",
                "models/campplus.onnx",
            ] {
                let p = root.join(rel);
                if p.exists() {
                    return Some(p);
                }
            }
        }
        None
    }

    /// Extract an L2-normalized 192-dim speaker embedding from mono PCM at `sample_rate`.
    pub fn embed(&self, pcm: &[f32], sample_rate: u32) -> Vec<f32> {
        let pcm_16k = resample_linear_to_16k(pcm, sample_rate);
        let fbank = compute_80bin_fbank(&pcm_16k, 16_000);

        if let Some(ref sess_mu) = self.onnx_session {
            if let Ok(mut sess) = sess_mu.lock() {
                if let Some(emb) = run_campp_onnx(&mut sess, &fbank) {
                    return l2_normalize(emb);
                }
            }
        }

        // Pure-Rust 192-dim speaker fingerprint: mean (80) + std (80) + 32-dim DCT cepstral stats
        let mut out = vec![0.0f32; CAMPP_EMBEDDING_DIM];
        if fbank.is_empty() {
            out[0] = 1.0;
            return out;
        }
        let n_frames = fbank.len() as f32;
        let mut mean = [0.0f32; 80];
        for frame in &fbank {
            for b in 0..80 {
                mean[b] += frame[b];
            }
        }
        for b in 0..80 {
            mean[b] /= n_frames;
        }
        let mut std = [0.0f32; 80];
        for frame in &fbank {
            for b in 0..80 {
                let d = frame[b] - mean[b];
                std[b] += d * d;
            }
        }
        for b in 0..80 {
            std[b] = (std[b] / n_frames).sqrt();
            out[b] = mean[b];
            out[80 + b] = std[b];
        }
        // 32 DCT cepstral coefficients over mean log-mel (captures vocal-tract formant profile)
        for c in 0..32 {
            let mut sum = 0.0f32;
            for b in 0..80 {
                sum += mean[b] * (PI * (c as f32 + 1.0) * (b as f32 + 0.5) / 80.0).cos();
            }
            out[160 + c] = sum / 80.0;
        }
        l2_normalize(out)
    }
}

fn run_campp_onnx(sess: &mut ort::session::Session, fbank: &[[f32; 80]]) -> Option<Vec<f32>> {
    let t = fbank.len();
    if t == 0 {
        return None;
    }
    let mut flat = Vec::with_capacity(t * 80);
    // CMVN per-utterance mean normalization (standard for CAM++)
    let mut mean = [0.0f32; 80];
    for f in fbank {
        for b in 0..80 {
            mean[b] += f[b];
        }
    }
    for b in 0..80 {
        mean[b] /= t as f32;
    }
    for f in fbank {
        for b in 0..80 {
            flat.push(f[b] - mean[b]);
        }
    }
    let val = ort::value::Tensor::from_array(([1usize, t, 80], flat)).ok()?;
    let outputs = sess.run(ort::inputs![val]).ok()?;
    let (_shape, data) = outputs[0].try_extract_tensor::<f32>().ok()?;
    if data.len() == CAMPP_EMBEDDING_DIM {
        Some(data.to_vec())
    } else {
        None
    }
}

pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    (dot / (na.sqrt() * nb.sqrt()).max(1e-12)) as f32
}

pub fn average_centroid(embeddings: &[Vec<f32>]) -> Vec<f32> {
    let mut acc = vec![0.0f32; CAMPP_EMBEDDING_DIM];
    if embeddings.is_empty() {
        return acc;
    }
    for e in embeddings {
        for (i, &v) in e.iter().take(CAMPP_EMBEDDING_DIM).enumerate() {
            acc[i] += v;
        }
    }
    l2_normalize(acc)
}

fn l2_normalize(mut v: Vec<f32>) -> Vec<f32> {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-8);
    for x in &mut v {
        *x /= norm;
    }
    v
}

fn resample_linear_to_16k(pcm: &[f32], sample_rate: u32) -> Vec<f32> {
    if sample_rate == 16_000 || pcm.is_empty() {
        return pcm.to_vec();
    }
    let ratio = 16_000.0 / sample_rate as f64;
    let out_len = ((pcm.len() as f64 * ratio).round() as usize).max(1);
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let src = i as f64 / ratio;
        let idx = (src.floor() as usize).min(pcm.len() - 1);
        let nxt = (idx + 1).min(pcm.len() - 1);
        let frac = (src - idx as f64) as f32;
        out.push(pcm[idx] * (1.0 - frac) + pcm[nxt] * frac);
    }
    out
}

/// 80-bin Log-Mel Filterbank (25ms window, 10ms hop, 16kHz — matches Kaldi/CAM++).
fn compute_80bin_fbank(pcm_16k: &[f32], sr: u32) -> Vec<[f32; 80]> {
    const WIN: usize = 400; // 25ms @ 16kHz
    const HOP: usize = 160; // 10ms @ 16kHz
    const FFT_N: usize = 512;
    const BINS: usize = FFT_N / 2 + 1;

    if pcm_16k.len() < WIN {
        return Vec::new();
    }

    let hz_to_mel = |hz: f32| 2595.0 * (1.0 + hz / 700.0).log10();
    let mel_to_hz = |mel: f32| 700.0 * (10.0f32.powf(mel / 2595.0) - 1.0);
    let mel_lo = hz_to_mel(20.0);
    let mel_hi = hz_to_mel((sr as f32 / 2.0) - 200.0);
    let mut pts = [0.0f32; 82];
    for i in 0..82 {
        let m = mel_lo + (mel_hi - mel_lo) * (i as f32 / 81.0);
        pts[i] = mel_to_hz(m) * (FFT_N as f32) / (sr as f32);
    }

    let mut planner = RealFftPlanner::<f32>::new();
    let r2c = planner.plan_fft_forward(FFT_N);
    let mut buf = vec![0.0f32; FFT_N];
    let mut spec = r2c.make_output_vec();
    let mut scratch = r2c.make_scratch_vec();
    let hamming: Vec<f32> = (0..WIN)
        .map(|i| 0.54 - 0.46 * (2.0 * PI * i as f32 / (WIN - 1) as f32).cos())
        .collect();

    let mut frames = Vec::new();
    let mut pos = 0usize;
    while pos + WIN <= pcm_16k.len() {
        buf.fill(0.0);
        for i in 0..WIN {
            let pre = if i > 0 {
                pcm_16k[pos + i] - 0.97 * pcm_16k[pos + i - 1]
            } else {
                pcm_16k[pos + i]
            };
            buf[i] = pre * hamming[i];
        }
        if r2c.process_with_scratch(&mut buf, &mut spec, &mut scratch).is_ok() {
            let mut pow = [0.0f32; BINS];
            for k in 0..BINS {
                pow[k] = spec[k].re * spec[k].re + spec[k].im * spec[k].im;
            }
            let mut mel_frame = [0.0f32; 80];
            for m in 0..80 {
                let left = pts[m];
                let center = pts[m + 1];
                let right = pts[m + 2];
                let mut e = 0.0f32;
                let k_lo = (left.floor() as usize).max(1);
                let k_hi = (right.ceil() as usize).min(BINS - 1);
                for k in k_lo..=k_hi {
                    let kf = k as f32;
                    let w = if kf < center {
                        (kf - left) / (center - left).max(1e-5)
                    } else {
                        (right - kf) / (right - center).max(1e-5)
                    };
                    if w > 0.0 {
                        e += pow[k] * w;
                    }
                }
                mel_frame[m] = (e.max(1e-10)).ln();
            }
            frames.push(mel_frame);
        }
        pos += HOP;
    }
    frames
}
