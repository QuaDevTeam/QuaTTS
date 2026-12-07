//! `.qvoice` v2 Portable Character Voice Card (3 Core Neutral + 5 Emotion Anchors).
//!
//! Directory layout:
//! ```text
//! <character_id>.qvoice/
//! ├── voice.json              # 8-dim sliders, persona, lang, sampling defaults, Fish Audio notice
//! ├── centroid_campp.bin      # 192-dim f32 LE speaker embedding centroid
//! ├── anchors/
//! │   ├── core_01.qaa         # Core neutral anchor #1 (48kHz lossless .qaa)
//! │   ├── core_02.qaa         # Core neutral anchor #2
//! │   ├── core_03.qaa         # Core neutral anchor #3
//! │   ├── emo_happy_tease.qaa
//! │   ├── emo_cry_sad.qaa
//! │   ├── emo_angry_shout.qaa
//! │   ├── emo_whisper_close.qaa
//! │   └── emo_cold_serious.qaa
//! └── cache/
//!     └── drama3_v1_vq.bin    # Rebuildable per-model VQPart 10-codebook cache
//! ```

use crate::audio_io::{read_qaa_file, write_lossless_qaa_file};
use crate::{
    assert_not_track2_path, CoreError, CoreResult, FISH_AUDIO_ATTRIBUTION, FISH_AUDIO_LICENSE_ID,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub const QVOICE_SCHEMA_V2: &str = "quatts.voice.v2";
pub const CAMPP_EMBEDDING_DIM: usize = 192;

pub const CORE_ANCHOR_SLOTS: &[&str] = &["core_01", "core_02", "core_03"];
pub const EMOTION_ANCHOR_SLOTS: &[&str] = &[
    "emo_happy_tease",
    "emo_cry_sad",
    "emo_angry_shout",
    "emo_whisper_close",
    "emo_cold_serious",
];

/// 8-dimensional interpretable voice sculpting sliders (`-1.0..=1.0`, except breathiness `0.0..=1.0`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VoiceSliders {
    /// -1.0 (youthful female) .. +1.0 (deep male)
    pub gender: f32,
    /// Formant / vocal-tract age shift: -1.0 (-12% shorter/younger) .. +1.0 (+12% longer/older)
    pub formant_age: f32,
    /// Pitch shift in semitones (-6.0 .. +6.0)
    pub pitch_semitones: f32,
    /// Spectral tilt EQ (-6.0 dB warm .. +6.0 dB bright)
    pub brightness_db: f32,
    /// High-band breathy air mix (0.0 .. 1.0)
    pub breathiness: f32,
    /// Micro-rasp / vocal fry texture (0.0 .. 1.0)
    pub roughness: f32,
    /// Speaking cadence / pace multiplier (0.8 .. 1.25)
    pub cadence: f32,
    /// Drama 3 dramatic tension / sampling temperature offset (-0.3 .. +0.3)
    pub dramatic_tension: f32,
}

impl Default for VoiceSliders {
    fn default() -> Self {
        Self {
            gender: 0.0,
            formant_age: 0.0,
            pitch_semitones: 0.0,
            brightness_db: 0.0,
            breathiness: 0.10,
            roughness: 0.0,
            cadence: 1.0,
            dramatic_tension: 0.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnchorMeta {
    pub slot: String,
    pub file: String,
    pub transcript: String,
    pub lang: String,
    pub sample_rate: u32,
    pub duration_sec: f32,
    pub campp_cosine: Option<f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Drama3SamplingDefaults {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: Option<usize>,
    pub codebook_top_k: usize,
}

impl Default for Drama3SamplingDefaults {
    fn default() -> Self {
        Self {
            temperature: 0.90,
            top_p: 0.90,
            top_k: None,
            codebook_top_k: 30,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VoiceCardMeta {
    pub schema: String,
    pub character_id: String,
    pub display_name: String,
    pub persona_prompt: String,
    pub preferred_lang: String,
    pub archetype_mix: BTreeMap<String, f32>,
    pub sliders: VoiceSliders,
    pub seed: u64,
    pub base_model: String,
    pub sampling: Drama3SamplingDefaults,
    pub anchors: BTreeMap<String, AnchorMeta>,
    pub attribution: String,
    pub license: String,
    pub created_at: String,
}

impl VoiceCardMeta {
    pub fn new(character_id: impl Into<String>, display_name: impl Into<String>) -> Self {
        Self {
            schema: QVOICE_SCHEMA_V2.to_string(),
            character_id: character_id.into(),
            display_name: display_name.into(),
            persona_prompt: String::new(),
            preferred_lang: "zh".to_string(),
            archetype_mix: BTreeMap::new(),
            sliders: VoiceSliders::default(),
            seed: 42,
            base_model: "mlx-community/fish-audio-drama-3-4bit".to_string(),
            sampling: Drama3SamplingDefaults::default(),
            anchors: BTreeMap::new(),
            attribution: FISH_AUDIO_ATTRIBUTION.to_string(),
            license: FISH_AUDIO_LICENSE_ID.to_string(),
            created_at: chrono::Utc::now().to_rfc3339(),
        }
    }
}

/// On-disk cache of pre-encoded 10-codebook VQPart frames for a `.qvoice` card,
/// avoiding DAC re-encoding on every daemon restart.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Drama3VqCache {
    pub model_tag: String,
    pub num_codebooks: usize,
    /// Map from anchor slot name -> `[num_codebooks][frames]` int32 codes.
    pub anchor_codes: BTreeMap<String, Vec<Vec<i32>>>,
}

/// Handle to a `.qvoice` v2 character directory on disk.
#[derive(Debug, Clone)]
pub struct QVoiceCard {
    pub dir: PathBuf,
    pub meta: VoiceCardMeta,
    pub centroid_campp: Option<Vec<f32>>,
}

impl QVoiceCard {
    pub fn create_or_open(dir: PathBuf, meta: VoiceCardMeta) -> CoreResult<Self> {
        assert_not_track2_path(&dir)?;
        std::fs::create_dir_all(dir.join("anchors"))?;
        std::fs::create_dir_all(dir.join("cache"))?;
        let card = Self {
            dir,
            meta,
            centroid_campp: None,
        };
        card.save_meta()?;
        Ok(card)
    }

    pub fn load(dir: &Path) -> CoreResult<Self> {
        let meta_path = dir.join("voice.json");
        if !meta_path.exists() {
            return Err(CoreError::InvalidQVoice(format!(
                "missing voice.json in {}",
                dir.display()
            )));
        }
        let raw = std::fs::read_to_string(&meta_path)?;
        let meta: VoiceCardMeta = serde_json::from_str(&raw)?;
        let centroid_path = dir.join("centroid_campp.bin");
        let centroid_campp = if centroid_path.exists() {
            let bytes = std::fs::read(&centroid_path)?;
            if bytes.len() % 4 != 0 {
                return Err(CoreError::InvalidQVoice(
                    "centroid_campp.bin byte length must be divisible by 4".to_string(),
                ));
            }
            let floats: Vec<f32> = bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            Some(floats)
        } else {
            None
        };
        Ok(Self {
            dir: dir.to_path_buf(),
            meta,
            centroid_campp,
        })
    }

    pub fn save_meta(&self) -> CoreResult<()> {
        assert_not_track2_path(&self.dir)?;
        std::fs::create_dir_all(&self.dir)?;
        let json = serde_json::to_string_pretty(&self.meta)?;
        std::fs::write(self.dir.join("voice.json"), json)?;
        Ok(())
    }

    pub fn save_centroid(&mut self, centroid: &[f32]) -> CoreResult<()> {
        assert_not_track2_path(&self.dir)?;
        if centroid.len() != CAMPP_EMBEDDING_DIM {
            return Err(CoreError::InvalidQVoice(format!(
                "expected {CAMPP_EMBEDDING_DIM}-dim CAM++ centroid, got {}",
                centroid.len()
            )));
        }
        // L2-normalize before storing.
        let norm = centroid.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-8);
        let normalized: Vec<f32> = centroid.iter().map(|v| v / norm).collect();
        let mut bytes = Vec::with_capacity(normalized.len() * 4);
        for v in &normalized {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(self.dir.join("centroid_campp.bin"), bytes)?;
        self.centroid_campp = Some(normalized);
        Ok(())
    }

    /// Persist an anchor audio clip as 48 kHz lossless `.qaa` inside `anchors/`.
    pub fn write_anchor_audio(
        &mut self,
        slot: &str,
        transcript: &str,
        lang: &str,
        sample_rate: u32,
        samples_mono: &[f32],
        campp_cosine: Option<f32>,
    ) -> CoreResult<PathBuf> {
        let rel_file = format!("anchors/{slot}.qaa");
        let full_path = self.dir.join(&rel_file);
        write_lossless_qaa_file(&full_path, samples_mono, 1, sample_rate)?;
        let duration_sec = samples_mono.len() as f32 / sample_rate.max(1) as f32;
        self.meta.anchors.insert(
            slot.to_string(),
            AnchorMeta {
                slot: slot.to_string(),
                file: rel_file,
                transcript: transcript.to_string(),
                lang: lang.to_string(),
                sample_rate,
                duration_sec,
                campp_cosine,
            },
        );
        self.save_meta()?;
        Ok(full_path)
    }

    /// Read one anchor clip's decoded `(sample_rate, mono_f32)` audio.
    pub fn read_anchor_audio(&self, slot: &str) -> CoreResult<(u32, Vec<f32>)> {
        let meta = self.meta.anchors.get(slot).ok_or_else(|| {
            CoreError::InvalidQVoice(format!("anchor slot '{slot}' not present in voice card"))
        })?;
        let path = self.dir.join(&meta.file);
        let (sr, ch, pcm) = read_qaa_file(&path)?;
        if ch == 1 {
            return Ok((sr, pcm));
        }
        let frames = pcm.len() / ch as usize;
        let mut mono = Vec::with_capacity(frames);
        for f in 0..frames {
            let mut sum = 0.0f32;
            for c in 0..ch as usize {
                sum += pcm[f * ch as usize + c];
            }
            mono.push(sum / ch as f32);
        }
        Ok((sr, mono))
    }

    /// Emotion-aware 3-anchor routing (prevents timbre-emotion drift while maximizing Drama 3
    /// 99.75% JVS Top-1 identity locking):
    /// - Normal/mild delivery: `[core_01, core_02, core_03]`
    /// - Extreme emotion/whisper: `[core_01, core_02, matching emo_*]` (falls back to `core_03` if missing)
    pub fn select_anchors_for_mode(&self, acting_mode: &str) -> Vec<&AnchorMeta> {
        let emo_slot = match acting_mode {
            "whisper" | "whisper_close" => Some("emo_whisper_close"),
            "cry_soft" | "cry_intense" | "cry_sad" => Some("emo_cry_sad"),
            "shout" | "angry_shout" | "panic" => Some("emo_angry_shout"),
            "tease" | "happy_tease" | "soft" => Some("emo_happy_tease"),
            "cold" | "cold_serious" | "tense" => Some("emo_cold_serious"),
            _ => None,
        };

        let mut selected = Vec::new();
        for slot in ["core_01", "core_02"] {
            if let Some(a) = self.meta.anchors.get(slot) {
                selected.push(a);
            }
        }
        if let Some(es) = emo_slot {
            if let Some(a) = self.meta.anchors.get(es) {
                selected.push(a);
            } else if let Some(a) = self.meta.anchors.get("core_03") {
                selected.push(a);
            }
        } else if let Some(a) = self.meta.anchors.get("core_03") {
            selected.push(a);
        }

        // Fallback: if card only has custom/partial anchors, include up to 3 available anchors.
        if selected.is_empty() {
            selected.extend(self.meta.anchors.values().take(3));
        }
        selected
    }

    pub fn vq_cache_path(&self) -> PathBuf {
        self.dir.join("cache/drama3_v1_vq.bin")
    }

    pub fn save_vq_cache(&self, cache: &Drama3VqCache) -> CoreResult<()> {
        assert_not_track2_path(&self.dir)?;
        let path = self.vq_cache_path();
        if let Some(p) = path.parent() {
            std::fs::create_dir_all(p)?;
        }
        let bytes = serde_json::to_vec(cache)?;
        std::fs::write(path, bytes)?;
        Ok(())
    }

    pub fn load_vq_cache(&self) -> CoreResult<Option<Drama3VqCache>> {
        let path = self.vq_cache_path();
        if !path.exists() {
            return Ok(None);
        }
        let bytes = std::fs::read(path)?;
        let cache: Drama3VqCache = serde_json::from_slice(&bytes)?;
        Ok(Some(cache))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn qvoice_v2_roundtrip_and_anchor_routing() {
        let td = tempdir().unwrap();
        let card_dir = td.path().join("heroine_rin.qvoice");
        let meta = VoiceCardMeta::new("rin", "神代凛");
        let mut card = QVoiceCard::create_or_open(card_dir.clone(), meta).unwrap();

        let sr = 48_000u32;
        let tone: Vec<f32> = (0..12_000)
            .map(|i| 0.25 * (2.0 * std::f32::consts::PI * 330.0 * i as f32 / sr as f32).sin())
            .collect();

        card.write_anchor_audio("core_01", "今天天气真不错。", "zh", sr, &tone, Some(0.96))
            .unwrap();
        card.write_anchor_audio("core_02", "我们先去确认一下现场吧。", "zh", sr, &tone, Some(0.95))
            .unwrap();
        card.write_anchor_audio("core_03", "没关系的，交给我来处理。", "zh", sr, &tone, Some(0.94))
            .unwrap();
        card.write_anchor_audio("emo_whisper_close", "别出声，有人来了。", "zh", sr, &tone, Some(0.84))
            .unwrap();

        let mut centroid = vec![0.0f32; CAMPP_EMBEDDING_DIM];
        centroid[0] = 3.0;
        centroid[1] = 4.0;
        card.save_centroid(&centroid).unwrap();

        let loaded = QVoiceCard::load(&card_dir).unwrap();
        assert_eq!(loaded.meta.schema, QVOICE_SCHEMA_V2);
        assert_eq!(loaded.meta.attribution, FISH_AUDIO_ATTRIBUTION);
        let c = loaded.centroid_campp.as_ref().unwrap();
        assert!((c[0] - 0.6).abs() < 1e-5);
        assert!((c[1] - 0.8).abs() < 1e-5);

        let normal_anchors: Vec<&str> = loaded
            .select_anchors_for_mode("normal")
            .iter()
            .map(|a| a.slot.as_str())
            .collect();
        assert_eq!(normal_anchors, vec!["core_01", "core_02", "core_03"]);

        let whisper_anchors: Vec<&str> = loaded
            .select_anchors_for_mode("whisper")
            .iter()
            .map(|a| a.slot.as_str())
            .collect();
        assert_eq!(
            whisper_anchors,
            vec!["core_01", "core_02", "emo_whisper_close"]
        );

        let (dsr, pcm) = loaded.read_anchor_audio("core_01").unwrap();
        assert_eq!(dsr, sr);
        assert_eq!(pcm.len(), tone.len());
    }
}
