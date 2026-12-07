//! Zero-copy `quaaudio` `.qaa` / `.qaab` / `QAAR` and WAV PCM helpers.

use crate::{assert_not_track2_path, CoreError, CoreResult};
use quaaudio::{
    build_solid_bank, create_qaar_stub, decode_bank_track, decode_qaa, encode_lossless_qaa,
    encode_lossy_vbr_qaa, list_solid_bank, pcm_i32_to_f32, BankTrackInput, BankTrackMeta,
    CodecMode, SamplePrecision,
};
use std::path::Path;

/// Convert normalized `[-1.0, 1.0]` `f32` PCM to signed 16-bit integer PCM (`i32` container for `quaaudio`).
pub fn f32_to_pcm16_i32(samples: &[f32]) -> Vec<i32> {
    samples
        .iter()
        .map(|&s| (s.clamp(-1.0, 1.0) * 32767.0).round() as i32)
        .collect()
}

/// Encode mono/multi-channel `f32` PCM into lossless `.qaa` bytes via direct `quaaudio` crate link.
pub fn encode_f32_to_lossless_qaa(
    samples: &[f32],
    channels: u8,
    sample_rate: u32,
) -> CoreResult<Vec<u8>> {
    let pcm_i32 = f32_to_pcm16_i32(samples);
    encode_lossless_qaa(&pcm_i32, channels, sample_rate, SamplePrecision::Int16, true)
        .map_err(|e| CoreError::QuaAudio(format!("{e:?}")))
}

/// Encode `f32` PCM into perceptual VBR `.qaa` bytes.
pub fn encode_f32_to_vbr_qaa(
    samples: &[f32],
    channels: u8,
    sample_rate: u32,
    target_ratio: f32,
) -> CoreResult<Vec<u8>> {
    encode_lossy_vbr_qaa(
        samples,
        channels,
        sample_rate,
        SamplePrecision::Int16,
        target_ratio,
        true,
    )
    .map_err(|e| CoreError::QuaAudio(format!("{e:?}")))
}

/// Decode `.qaa` bytes back into `(sample_rate, channels, pcm_f32)`.
pub fn decode_qaa_to_f32(bytes: &[u8]) -> CoreResult<(u32, u8, Vec<f32>)> {
    let dec = decode_qaa(bytes).map_err(|e| CoreError::QuaAudio(format!("{e:?}")))?;
    Ok((dec.sample_rate, dec.channels, dec.pcm_f32))
}

/// Write lossless `.qaa` file to disk (guarded by Track 1/Track 2 compliance firewall).
pub fn write_lossless_qaa_file(
    path: &Path,
    samples: &[f32],
    channels: u8,
    sample_rate: u32,
) -> CoreResult<usize> {
    assert_not_track2_path(path)?;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let bytes = encode_f32_to_lossless_qaa(samples, channels, sample_rate)?;
    let len = bytes.len();
    std::fs::write(path, bytes)?;
    Ok(len)
}

/// Read a `.qaa` file into `(sample_rate, channels, pcm_f32)`.
pub fn read_qaa_file(path: &Path) -> CoreResult<(u32, u8, Vec<f32>)> {
    let bytes = std::fs::read(path)?;
    decode_qaa_to_f32(&bytes)
}

/// Read a mono/stereo WAV file into mono `f32` samples and its sample rate.
pub fn read_wav_mono_f32(path: &Path) -> CoreResult<(u32, Vec<f32>)> {
    let mut reader = hound::WavReader::open(path).map_err(|e| CoreError::Wav(e.to_string()))?;
    let spec = reader.spec();
    let ch = spec.channels.max(1) as usize;
    let raw_f32: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader
            .samples::<f32>()
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| CoreError::Wav(e.to_string()))?,
        hound::SampleFormat::Int => {
            let scale = 1.0 / (1i64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|r| r.map(|v| (v as f32 * scale).clamp(-1.0, 1.0)))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| CoreError::Wav(e.to_string()))?
        }
    };
    if ch == 1 {
        return Ok((spec.sample_rate, raw_f32));
    }
    let frames = raw_f32.len() / ch;
    let mut mono = Vec::with_capacity(frames);
    for f in 0..frames {
        let mut sum = 0.0f32;
        for c in 0..ch {
            sum += raw_f32[f * ch + c];
        }
        mono.push(sum / ch as f32);
    }
    Ok((spec.sample_rate, mono))
}

/// Write mono `f32` PCM as 16-bit WAV (guarded by compliance firewall).
pub fn write_wav_mono_pcm16(path: &Path, sample_rate: u32, samples: &[f32]) -> CoreResult<()> {
    assert_not_track2_path(path)?;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer =
        hound::WavWriter::create(path, spec).map_err(|e| CoreError::Wav(e.to_string()))?;
    for &s in samples {
        let v = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        writer
            .write_sample(v)
            .map_err(|e| CoreError::Wav(e.to_string()))?;
    }
    writer
        .finalize()
        .map_err(|e| CoreError::Wav(e.to_string()))?;
    Ok(())
}

/// Track payload prepared for solid `.qaab` voice bank packaging.
#[derive(Debug, Clone)]
pub struct VoiceBankTrack {
    pub key: String,
    pub sample_rate: u32,
    pub channels: u8,
    pub pcm_f32: Vec<f32>,
    pub lossy_ratio: Option<f32>,
}

/// Package multiple mastered voice tracks into a `.qaab` solid bank and optional `QAAR` 48-byte stubs.
pub fn build_voice_solid_bank(
    tracks: &[VoiceBankTrack],
    bank_path: &Path,
    stubs_root: Option<&Path>,
    bank_rel_id: &str,
) -> CoreResult<(Vec<u8>, Vec<BankTrackMeta>)> {
    assert_not_track2_path(bank_path)?;
    let inputs: Vec<BankTrackInput> = tracks
        .iter()
        .map(|t| {
            let pcm_i32 = f32_to_pcm16_i32(&t.pcm_f32);
            let pcm_f32 = pcm_i32_to_f32(&pcm_i32, SamplePrecision::Int16);
            let mode = match t.lossy_ratio {
                Some(r) => CodecMode::LossyVbr {
                    target_ratio_x100: (r * 100.0).round().clamp(100.0, 6000.0) as u32,
                },
                None => CodecMode::Lossless,
            };
            BankTrackInput {
                key: t.key.clone(),
                sample_rate: t.sample_rate,
                channels: t.channels,
                precision: SamplePrecision::Int16,
                mode,
                pcm_i32,
                pcm_f32,
            }
        })
        .collect();

    let (bank_bytes, metas) = build_solid_bank(&inputs, quaaudio::DEFAULT_SOLID_CHUNK_BUDGET)
        .map_err(|e| CoreError::QuaAudio(format!("{e:?}")))?;

    if let Some(parent) = bank_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(bank_path, &bank_bytes)?;

    if let Some(root) = stubs_root {
        assert_not_track2_path(root)?;
        for meta in &metas {
            let stub = create_qaar_stub(bank_rel_id, meta);
            let stub_path = root.join(format!("{}.qaar", meta.key));
            if let Some(p) = stub_path.parent() {
                std::fs::create_dir_all(p)?;
            }
            std::fs::write(stub_path, stub)?;
        }
    }

    Ok((bank_bytes, metas))
}

/// Verify and inspect an existing `.qaab` solid bank.
pub fn inspect_solid_bank(bank_bytes: &[u8]) -> CoreResult<Vec<BankTrackMeta>> {
    list_solid_bank(bank_bytes).map_err(|e| CoreError::QuaAudio(format!("{e:?}")))
}

/// Decode one named track out of a `.qaab` solid bank.
pub fn extract_bank_track_f32(bank_bytes: &[u8], key: &str) -> CoreResult<(u32, u8, Vec<f32>)> {
    let dec =
        decode_bank_track(bank_bytes, key).map_err(|e| CoreError::QuaAudio(format!("{e:?}")))?;
    Ok((dec.sample_rate, dec.channels, dec.pcm_f32))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;
    use tempfile::tempdir;

    #[test]
    fn lossless_qaa_and_qaab_solid_bank_roundtrip() {
        let sr = 48_000u32;
        let len = 24_000usize; // 0.5s
        let mut tracks = Vec::new();
        for idx in 0..4 {
            let mut pcm = vec![0.0f32; len];
            for i in 1200..(len - 1200) {
                let t = i as f32 / sr as f32;
                let f0 = 220.0 + idx as f32 * 8.0;
                pcm[i] = 0.35 * (2.0 * PI * f0 * t).sin() + 0.15 * (2.0 * PI * f0 * 2.0 * t).sin();
            }
            let qaa = encode_f32_to_lossless_qaa(&pcm, 1, sr).unwrap();
            let (dsr, dch, dec) = decode_qaa_to_f32(&qaa).unwrap();
            assert_eq!(dsr, sr);
            assert_eq!(dch, 1);
            assert_eq!(dec.len(), pcm.len());
            tracks.push(VoiceBankTrack {
                key: format!("voice/ch01/line_{idx:03}"),
                sample_rate: sr,
                channels: 1,
                pcm_f32: pcm,
                lossy_ratio: None,
            });
        }

        let td = tempdir().unwrap();
        let bank_path = td.path().join("ch01.qaab");
        let stubs_dir = td.path().join("stubs");
        let (bank_bytes, metas) =
            build_voice_solid_bank(&tracks, &bank_path, Some(&stubs_dir), "ch01.qaab").unwrap();
        assert_eq!(metas.len(), 4);
        assert!(bank_path.exists());
        assert!(stubs_dir.join("voice/ch01/line_000.qaar").exists());

        let listed = inspect_solid_bank(&bank_bytes).unwrap();
        assert_eq!(listed.len(), 4);

        let (dsr, dch, dec0) =
            extract_bank_track_f32(&bank_bytes, "voice/ch01/line_000").unwrap();
        assert_eq!(dsr, sr);
        assert_eq!(dch, 1);
        assert_eq!(dec0.len(), len);
    }
}
