//! QuaTTS CLI (`quatts-cli`) — Offline CI/Batch Voice Production & Diagnostics Tool.
//! Built with Fish Audio (Fish Audio Community License v1.0).

use clap::{Parser, Subcommand};
use quatts_core::{
    assert_not_track2_path,
    audio_io::{
        build_voice_solid_bank, read_qaa_file, read_wav_mono_f32, write_lossless_qaa_file,
        write_wav_mono_pcm16, VoiceBankTrack,
    },
    qs::extract_qs_directory,
    qvml::{compile_to_drama3_text, parse_qvml},
    qvoice::{QVoiceCard, VoiceCardMeta},
    FISH_AUDIO_ATTRIBUTION, FISH_AUDIO_LICENSE_ID,
};
use quatts_engine::{
    load_auto_backend, HardwareProbe, SynthesisRequest, VoiceReference, DEFAULT_DRAMA3_REPO,
    DRAMA3_SAMPLE_RATE,
};
use quatts_qc::{
    average_centroid, master_voice_pcm, plan_short_burst_guard, resample_sinc_mono, QcEngine,
};
use quatts_sculpt::{bake_qvoice_card, generate_seed_candidates};
use std::path::{Path, PathBuf};

#[derive(Parser)]
#[command(
    name = "quatts",
    version,
    about = "QuaTTS Track 1 Production Pipeline CLI (Built with Fish Audio)"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Probe hardware (Apple Silicon MLX vs NVIDIA CUDA) and report optimal profile.
    Probe,
    /// Extract dialogue manifest from a QuaEngine `.qs` scenes directory.
    Scan {
        scenes_dir: PathBuf,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long)]
        include_narration: bool,
    },
    /// Synthesize a single line (or Best-of-N batch) with Drama 3 + QC + 48kHz mastering.
    Synth {
        #[arg(long)]
        text: String,
        #[arg(long, default_value = "normal")]
        mode: String,
        #[arg(long)]
        qvoice: Option<PathBuf>,
        #[arg(long, default_value_t = 1)]
        best_of: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value = DEFAULT_DRAMA3_REPO)]
        model: String,
    },
    /// Bake a reference-free `.qvoice` v2 character card (3 core + 5 emotion anchors).
    BakeVoice {
        #[arg(long)]
        character_id: String,
        #[arg(long)]
        display_name: String,
        #[arg(long, default_value = "zh")]
        lang: String,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(long)]
        emotions: bool,
        #[arg(long, default_value = DEFAULT_DRAMA3_REPO)]
        model: String,
    },
    /// Pack a directory of `.qaa`/`.wav` voice takes into a `.qaab` solid bank + QAAR stubs.
    PackBank {
        #[arg(long)]
        takes_dir: PathBuf,
        #[arg(long)]
        out_bank: PathBuf,
        #[arg(long)]
        stubs_dir: Option<PathBuf>,
        #[arg(long)]
        lossy_ratio: Option<f32>,
    },
}

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();

    match cli.cmd {
        Cmd::Probe => {
            let report = HardwareProbe::detect();
            println!("{}", serde_json::to_string_pretty(&report)?);
            eprintln!("Notice: {FISH_AUDIO_ATTRIBUTION} ({FISH_AUDIO_LICENSE_ID})");
        }
        Cmd::Scan {
            scenes_dir,
            out,
            include_narration,
        } => {
            let manifest = extract_qs_directory(&scenes_dir, include_narration)?;
            if let Some(out_path) = out {
                assert_not_track2_path(&out_path)?;
                if let Some(p) = out_path.parent() {
                    std::fs::create_dir_all(p)?;
                }
                std::fs::write(&out_path, serde_json::to_string_pretty(&manifest)?)?;
                println!(
                    "Wrote {} dialogue lines ({} files) -> {}",
                    manifest.total_lines,
                    manifest.num_files,
                    out_path.display()
                );
            } else {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "num_files": manifest.num_files,
                        "total_lines": manifest.total_lines,
                        "branch_expanded_lines": manifest.branch_expanded_lines,
                        "by_speaker": manifest.by_speaker,
                        "by_lang": manifest.by_lang,
                        "by_inferred_mode": manifest.by_inferred_mode,
                        "attribution": FISH_AUDIO_ATTRIBUTION,
                    }))?
                );
            }
        }
        Cmd::Synth {
            text,
            mode,
            qvoice,
            best_of,
            seed,
            out,
            model,
        } => {
            assert_not_track2_path(&out)?;
            let backend = load_auto_backend(Some(&model))?;
            let qc = QcEngine::new(None);
            let parsed = parse_qvml(&text, None);
            let drama_text = compile_to_drama3_text(&parsed, Some(&mode));
            let guard = plan_short_burst_guard(&parsed.subtitle_clean, 0.90);

            let (references, centroid) = if let Some(ref qv_dir) = qvoice {
                let card = QVoiceCard::load(qv_dir)?;
                let vq_cache = card.load_vq_cache().ok().flatten();
                let mut refs = Vec::new();
                for a in card.select_anchors_for_mode(&mode) {
                    if let Some(codes) = vq_cache.as_ref().and_then(|c| c.anchor_codes.get(&a.slot)).cloned() {
                        refs.push(VoiceReference {
                            cache_key: format!("{}:{}", card.meta.character_id, a.slot),
                            transcript: a.transcript.clone(),
                            codes: Some(codes),
                            pcm_44k: None,
                        });
                    } else {
                        let (sr, pcm) = card.read_anchor_audio(&a.slot)?;
                        let pcm_44k = resample_sinc_mono(&pcm, sr, DRAMA3_SAMPLE_RATE);
                        refs.push(VoiceReference {
                            cache_key: format!("{}:{}", card.meta.character_id, a.slot),
                            transcript: a.transcript.clone(),
                            codes: None,
                            pcm_44k: Some(pcm_44k),
                        });
                    }
                }
                (refs, card.centroid_campp)
            } else {
                (Vec::new(), None)
            };

            let seeds: Vec<u64> = (0..best_of.clamp(1, 4))
                .map(|i| seed.wrapping_add(i as u64 * 7919))
                .collect();
            let req = SynthesisRequest {
                text: drama_text,
                references,
                seed,
                temperature: guard.recommended_temperature,
                top_p: 0.90,
                top_k: None,
                max_frames: guard.max_frames,
            };
            let outs = backend.synthesize_best_of_n(&req, &seeds)?;

            let mut best: Option<(f32, quatts_qc::MasteredAudio, quatts_qc::QcReport, f64)> = None;
            for o in outs {
                let m = master_voice_pcm(&o.pcm_f32, o.sample_rate, &mode);
                let rep = qc.evaluate_take(
                    &parsed.subtitle_clean,
                    &mode,
                    &m.pcm_48k,
                    m.sample_rate,
                    centroid.as_deref(),
                );
                if best.as_ref().map(|b| rep.score > b.0).unwrap_or(true) {
                    best = Some((rep.score, m, rep, o.rtf));
                }
            }
            let (_score, mastered, rep, rtf) = best.expect("at least one take");
            if out.extension().and_then(|e| e.to_str()) == Some("qaa") {
                write_lossless_qaa_file(&out, &mastered.pcm_48k, 1, mastered.sample_rate)?;
            } else {
                write_wav_mono_pcm16(&out, mastered.sample_rate, &mastered.pcm_48k)?;
            }
            println!(
                "Saved {} | dur={:.2}s | RTF={:.3} | QC={:.1} ({}) | LUFS={:.1} | dBTP={:.2} | {}",
                out.display(),
                rep.acoustics.duration_sec,
                rtf,
                rep.score,
                rep.status,
                rep.acoustics.lufs,
                rep.acoustics.true_peak_dbtp,
                FISH_AUDIO_ATTRIBUTION,
            );
        }
        Cmd::BakeVoice {
            character_id,
            display_name,
            lang,
            seed,
            out_dir,
            emotions,
            model,
        } => {
            assert_not_track2_path(&out_dir)?;
            let backend = load_auto_backend(Some(&model))?;
            let qc = QcEngine::new(None);
            let seed_text = if lang == "ja" {
                "今夜の風は気持ちいいね。川沿いをゆっくり歩こう。"
            } else {
                "今天的晚风真舒服，我们一起沿着河岸慢慢走吧。"
            };
            let cands = generate_seed_candidates(backend.as_ref(), seed_text, &[seed])?;
            let seed_out = &cands[0];

            let mut meta = VoiceCardMeta::new(&character_id, &display_name);
            meta.preferred_lang = lang;
            meta.seed = seed;
            meta.base_model = model;
            let mut card = bake_qvoice_card(
                backend.as_ref(),
                &out_dir,
                meta,
                &seed_out.pcm_f32,
                seed_text,
                emotions,
            )?;
            let mut embs = Vec::new();
            for slot in ["core_01", "core_02", "core_03"] {
                if let Ok((sr, pcm)) = card.read_anchor_audio(slot) {
                    embs.push(qc.embedder().embed(&pcm, sr));
                }
            }
            if !embs.is_empty() {
                card.save_centroid(&average_centroid(&embs))?;
            }
            println!(
                "Baked .qvoice v2 card ({} anchors) -> {} | {}",
                card.meta.anchors.len(),
                out_dir.display(),
                FISH_AUDIO_ATTRIBUTION
            );
        }
        Cmd::PackBank {
            takes_dir,
            out_bank,
            stubs_dir,
            lossy_ratio,
        } => {
            assert_not_track2_path(&out_bank)?;
            let mut tracks = Vec::new();
            let mut files = Vec::new();
            collect_audio_files(&takes_dir, &mut files)?;
            files.sort();
            let mut raw_bytes = 0usize;
            for f in files {
                let rel = f
                    .strip_prefix(&takes_dir)
                    .unwrap_or(&f)
                    .to_string_lossy()
                    .replace('\\', "/");
                let (sr, ch, pcm) = if f.extension().and_then(|e| e.to_str()) == Some("qaa") {
                    read_qaa_file(&f)?
                } else {
                    let (sr, pcm) = read_wav_mono_f32(&f)?;
                    (sr, 1u8, pcm)
                };
                raw_bytes += pcm.len() * 2;
                tracks.push(VoiceBankTrack {
                    key: rel,
                    sample_rate: sr,
                    channels: ch,
                    pcm_f32: pcm,
                    lossy_ratio,
                });
            }
            let rel_bank = out_bank
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("voice.qaab");
            let (bank_bytes, metas) =
                build_voice_solid_bank(&tracks, &out_bank, stubs_dir.as_deref(), rel_bank)?;
            println!(
                "Packed {} tracks into {} ({} bytes, {:.1}x compression) | {}",
                metas.len(),
                out_bank.display(),
                bank_bytes.len(),
                raw_bytes as f64 / bank_bytes.len().max(1) as f64,
                FISH_AUDIO_ATTRIBUTION
            );
        }
    }
    Ok(())
}

fn collect_audio_files(dir: &Path, out: &mut Vec<PathBuf>) -> anyhow::Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let p = entry.path();
        if p.is_dir() {
            collect_audio_files(&p, out)?;
        } else if matches!(p.extension().and_then(|e| e.to_str()), Some("qaa" | "wav")) {
            out.push(p);
        }
    }
    Ok(())
}
