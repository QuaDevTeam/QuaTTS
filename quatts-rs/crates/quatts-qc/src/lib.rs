//! QuaTTS Quality Control & Studio Mastering Engine (Track 1).
//!
//! Combines:
//! 1. CAM++ 192d Speaker Timbre Drift Lock (`speaker.rs`)
//! 2. Short-Burst Anti-Overacting & Duration Guard (`short_burst.rs`, fixes M0.6 `J08`)
//! 3. Pure-Rust Acoustic Probes (`probes.rs`: `LUFS`, `dBTP`, `NF15`, `BW99`, waveform peaks)
//! 4. Watermark-Safe 48 kHz Mastering & direct `quaaudio` `.qaa`/`.qaab` packaging (`mastering.rs`)

pub mod mastering;
pub mod probes;
pub mod short_burst;
pub mod speaker;

pub use mastering::{
    master_and_encode_qaa, master_voice_pcm, resample_sinc_mono, target_lufs_for_mode,
    trim_silence_preserve_breath, MasteredAudio, MASTER_SAMPLE_RATE,
};
pub use probes::{analyze_acoustics, extract_waveform_peaks, measure_lufs, measure_true_peak_dbtp, AcousticMetrics};
pub use short_burst::{
    count_spoken_chars, evaluate_short_burst, plan_short_burst_guard, ShortBurstGuardParams,
    ShortBurstVerdict,
};
pub use speaker::{average_centroid, cosine_similarity, SpeakerEmbedder};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QcReport {
    /// Composite 0..100 quality score used to sort Best-of-N candidates.
    pub score: f32,
    /// Traffic-light status: `"green"` | `"yellow"` | `"red"`.
    pub status: String,
    pub flags: Vec<String>,
    pub campp_cosine: Option<f32>,
    pub speaker_backend: String,
    pub asr_cer: Option<f32>,
    pub acoustics: AcousticMetrics,
}

pub struct QcEngine {
    embedder: SpeakerEmbedder,
}

impl QcEngine {
    pub fn new(campp_onnx_path: Option<&Path>) -> Self {
        Self {
            embedder: SpeakerEmbedder::load_or_fallback(campp_onnx_path),
        }
    }

    pub fn embedder(&self) -> &SpeakerEmbedder {
        &self.embedder
    }

    /// Evaluate a mastered take against the character's 192d centroid, acting mode, and text.
    pub fn evaluate_take(
        &self,
        text: &str,
        acting_mode: &str,
        pcm: &[f32],
        sample_rate: u32,
        centroid_campp: Option<&[f32]>,
    ) -> QcReport {
        let acoustics = analyze_acoustics(pcm, sample_rate);
        let burst = evaluate_short_burst(text, &acoustics);
        let mut flags = burst.flags;
        let mut score = 100.0f32;

        // 1. Short-burst / clipping / silence penalties
        for f in &flags {
            if f.starts_with("silent") || f.starts_with("short_burst") {
                score -= 40.0;
            } else if f == "hard_clipping" {
                score -= 25.0;
            } else {
                score -= 18.0;
            }
        }

        // 2. CAM++ timbre drift check
        let is_extreme = matches!(
            acting_mode,
            "whisper" | "whisper_close" | "cry_intense" | "cry_sad" | "shout" | "angry_shout"
        );
        let campp_cosine = centroid_campp.map(|centroid| {
            let emb = self.embedder.embed(pcm, sample_rate);
            cosine_similarity(&emb, centroid)
        });

        if let Some(cos) = campp_cosine {
            let min_ok = if is_extreme { 0.62 } else { 0.72 };
            let warn_ok = if is_extreme { 0.70 } else { 0.80 };
            if cos < min_ok {
                flags.push(format!("timbre_drift_red:{cos:.3}<{min_ok:.2}"));
                score -= 35.0;
            } else if cos < warn_ok {
                flags.push(format!("timbre_drift_warn:{cos:.3}<{warn_ok:.2}"));
                score -= 12.0;
            }
        }

        // 3. Acoustic clarity & loudness checks (mode-aware so whispers are never penalized!)
        if !matches!(acting_mode, "whisper" | "whisper_close") {
            if acoustics.bw99_khz < 5.0 {
                flags.push(format!("muffled_bw99:{:.2}kHz", acoustics.bw99_khz));
                score -= 12.0;
            }
            if acoustics.nf15_db > -50.0 {
                flags.push(format!("noisy_floor:{:.1}dB", acoustics.nf15_db));
                score -= 10.0;
            }
        }
        let target_lufs = target_lufs_for_mode(acting_mode);
        if (acoustics.lufs - target_lufs).abs() > 3.5 && acoustics.lufs > -60.0 {
            flags.push(format!("loudness_off:{:.1}LUFS", acoustics.lufs));
            score -= 8.0;
        }
        if acoustics.true_peak_dbtp > -0.5 {
            flags.push(format!("true_peak_high:{:.2}dBTP", acoustics.true_peak_dbtp));
            score -= 10.0;
        }

        score = score.clamp(0.0, 100.0);
        let has_red_flag = flags.iter().any(|f| {
            f.starts_with("silent")
                || f.starts_with("short_burst")
                || f.starts_with("timbre_drift_red")
                || f == "hard_clipping"
        });
        let status = if has_red_flag || score < 60.0 {
            "red"
        } else if !flags.is_empty() || score < 80.0 {
            "yellow"
        } else {
            "green"
        };

        QcReport {
            score,
            status: status.to_string(),
            flags,
            campp_cosine,
            speaker_backend: self.embedder.backend_name().to_string(),
            asr_cer: None,
            acoustics,
        }
    }

    /// Input descriptor for parallel batch mastering, QC scoring, and `.qaa` encoding.
    pub fn master_score_and_encode_batch_parallel<'a>(
        &self,
        items: &[ParallelQcInput<'a>],
    ) -> Vec<Result<ParallelQcOutput, String>> {
        items
            .par_iter()
            .map(|item| {
                let (mastered, qaa_bytes) =
                    master_and_encode_qaa(item.pcm, item.sample_rate, item.acting_mode)
                        .map_err(|e| e.to_string())?;
                let qc = self.evaluate_take(
                    item.subtitle_clean,
                    item.acting_mode,
                    &mastered.pcm_48k,
                    mastered.sample_rate,
                    item.centroid_campp,
                );
                Ok(ParallelQcOutput {
                    mastered,
                    qaa_bytes,
                    qc,
                })
            })
            .collect()
    }
}

pub struct ParallelQcInput<'a> {
    pub subtitle_clean: &'a str,
    pub acting_mode: &'a str,
    pub pcm: &'a [f32],
    pub sample_rate: u32,
    pub centroid_campp: Option<&'a [f32]>,
}

pub struct ParallelQcOutput {
    pub mastered: MasteredAudio,
    pub qaa_bytes: Vec<u8>,
    pub qc: QcReport,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    #[test]
    fn mastering_resamples_44k_to_48k_normalizes_lufs_and_encodes_qaa() {
        let sr = 44_100u32;
        let len = sr as usize * 2;
        let mut pcm = vec![0.0f32; len];
        // Active speech from 0.5s..1.5s with leading/trailing silence
        for i in (sr as usize / 2)..(sr as usize * 3 / 2) {
            let t = i as f32 / sr as f32;
            pcm[i] = 0.08 * (2.0 * PI * 260.0 * t).sin()
                + 0.04 * (2.0 * PI * 520.0 * t).sin()
                + 0.02 * (2.0 * PI * 1800.0 * t).sin();
        }
        let (mastered, qaa) = master_and_encode_qaa(&pcm, sr, "normal").unwrap();
        assert_eq!(mastered.sample_rate, 48_000);
        assert!(
            (mastered.lufs - (-18.0)).abs() < 1.5,
            "expected ~-18 LUFS, got {}",
            mastered.lufs
        );
        assert!(
            mastered.true_peak_dbtp <= -0.95,
            "expected true peak <= -1 dBTP, got {}",
            mastered.true_peak_dbtp
        );
        assert!(!qaa.is_empty());

        let (whisper_m, _) = master_and_encode_qaa(&pcm, sr, "whisper").unwrap();
        assert!(
            whisper_m.lufs < mastered.lufs - 2.5,
            "whisper should be quieter than normal dialogue"
        );
    }

    #[test]
    fn short_burst_guard_catches_j08_overacting() {
        let g = plan_short_burst_guard("待って——っ！", 0.95);
        assert!(g.is_short_burst);
        assert!(g.recommended_temperature <= 0.66);

        let qc = QcEngine::new(None);
        // Simulate an overlong 4-second scream for a 3-char outburst
        let long_scream: Vec<f32> = (0..(48_000 * 4))
            .map(|i| 0.5 * (2.0 * PI * 4800.0 * i as f32 / 48_000.0).sin())
            .collect();
        let rep = qc.evaluate_take("待って——っ！", "shout", &long_scream, 48_000, None);
        assert_eq!(rep.status, "red");
        assert!(rep.flags.iter().any(|f| f.starts_with("short_burst_overlong")));
    }

    #[test]
    fn speaker_embedder_distinguishes_same_vs_different_voice() {
        let qc = QcEngine::new(None);
        let mk_voice = |f0: f32, dur_s: usize| -> Vec<f32> {
            (0..(48_000 * dur_s))
                .map(|i| {
                    let t = i as f32 / 48_000.0;
                    0.3 * (2.0 * PI * f0 * t).sin()
                        + 0.2 * (2.0 * PI * f0 * 2.0 * t).sin()
                        + 0.1 * (2.0 * PI * f0 * 3.0 * t).sin()
                })
                .collect()
        };
        let v_a1 = mk_voice(260.0, 2);
        let v_a2 = mk_voice(262.0, 2);
        let v_b = mk_voice(110.0, 2);

        let e_a1 = qc.embedder().embed(&v_a1, 48_000);
        let e_a2 = qc.embedder().embed(&v_a2, 48_000);
        let e_b = qc.embedder().embed(&v_b, 48_000);

        let sim_same = cosine_similarity(&e_a1, &e_a2);
        let sim_diff = cosine_similarity(&e_a1, &e_b);
        assert!(
            sim_same > sim_diff + 0.05,
            "same voice ({sim_same:.3}) must score higher than different voice ({sim_diff:.3})"
        );
    }

    #[test]
    fn parallel_batch_master_qc_and_qaa_encoding() {
        let qc = QcEngine::new(None);
        let sr = 44_100u32;
        let mk_clip = |f0: f32| -> Vec<f32> {
            (0..sr as usize)
                .map(|i| {
                    let t = i as f32 / sr as f32;
                    0.12 * (2.0 * PI * f0 * t).sin() + 0.05 * (2.0 * PI * f0 * 2.0 * t).sin()
                })
                .collect()
        };
        let clips = vec![mk_clip(240.0), mk_clip(250.0), mk_clip(260.0), mk_clip(270.0)];
        let inputs: Vec<ParallelQcInput<'_>> = clips
            .iter()
            .map(|c| ParallelQcInput {
                subtitle_clean: "谢谢你一直记得那个约定。",
                acting_mode: "normal",
                pcm: c,
                sample_rate: sr,
                centroid_campp: None,
            })
            .collect();
        let results = qc.master_score_and_encode_batch_parallel(&inputs);
        assert_eq!(results.len(), 4);
        for r in results {
            let out = r.expect("parallel qc + qaa encode must succeed");
            assert_eq!(out.mastered.sample_rate, 48_000);
            assert!(!out.qaa_bytes.is_empty());
            assert!(out.qc.score > 50.0);
        }
    }
}
