//! QuaTTS Local Daemon (`quatts-daemon`) — Axum HTTP + WebSocket JSON-RPC server
//! supervised by `@quajs/editor-electron` (QuaEditor Voice Studio).
//!
//! Features:
//! - Lazy model residency on Apple Silicon MLX / NVIDIA CUDA via `HardwareProbe`
//! - Optional Bearer token auth (`--token` / `QUATTS_DAEMON_TOKEN`)
//! - Strict Fish Audio Community License v1.0 compliance (zero-distillation firewall + attribution)
//! - On-the-fly `.qaa` -> WAV audio streaming for browser `<audio>` / WebAudio auditioning
//! - Keyboard-driven Re-Roll (`R` / `Shift+R` Best-of-4 / `T`), Pin (`Enter`), Auto-Heal Chapter,
//!   8-dim `<200ms` DSP sculptor preview, 3+5 `.qvoice` baking, and `.qaab` solid bank export.

use axum::{
    extract::{Path as AxumPath, Query, State, WebSocketUpgrade},
    http::{header, HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use base64::Engine as _;
use clap::Parser;
use quatts_core::{
    assert_not_track2_path,
    audio_io::{
        build_voice_solid_bank, read_qaa_file, read_wav_mono_f32, write_lossless_qaa_file,
        VoiceBankTrack,
    },
    qs::{extract_qs_directory, extract_qs_file, VoiceManifestLine},
    qvml::{compile_to_drama3_text, parse_qvml},
    qvoice::{QVoiceCard, VoiceCardMeta, VoiceSliders},
    store::{ChapterTakeSummary, TakeRecord, TakeStore},
    FISH_AUDIO_ATTRIBUTION, FISH_AUDIO_LICENSE_ID,
};
use quatts_engine::{
    load_auto_backend_with_cache_dir, DramaBackend, HardwareProbe, HardwareReport,
    SynthesisRequest, VoiceReference, DEFAULT_DRAMA3_REPO, DRAMA3_SAMPLE_RATE,
};
use quatts_qc::{
    average_centroid, extract_waveform_peaks, plan_short_burst_guard, resample_sinc_mono,
    ParallelQcInput, QcEngine, QcReport, MASTER_SAMPLE_RATE,
};
use quatts_sculpt::{
    bake_qvoice_card, builtin_archetypes, generate_seed_candidates, mix_archetypes, preview_sculpt,
    VoiceArchetype,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use tokio::sync::broadcast;
use tower_http::cors::{Any, CorsLayer};
use tracing::{info, warn};
use uuid::Uuid;

#[derive(Parser, Debug)]
#[command(name = "quatts-daemon", about = "QuaTTS Track 1 Local Voice Studio Daemon (Built with Fish Audio)")]
struct Args {
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    #[arg(long, default_value_t = 37419)]
    port: u16,
    #[arg(long, env = "QUATTS_DAEMON_TOKEN")]
    token: Option<String>,
    #[arg(long, env = "QUATTS_MODEL", default_value = DEFAULT_DRAMA3_REPO)]
    model: String,
    /// Preload the Drama 3 model immediately on startup (otherwise lazy-loads on first synthesis).
    #[arg(long)]
    preload: bool,
    /// Persistent directory for `.qvoice` KV/GDN prefix snapshots (speeds up daemon restarts).
    #[arg(long, env = "QUATTS_PREFIX_CACHE_DIR")]
    prefix_cache_dir: Option<PathBuf>,
}

#[derive(Debug, Clone, Serialize)]
struct DaemonEvent {
    kind: String,
    payload: serde_json::Value,
}

struct AppState {
    token: Option<String>,
    model_id: String,
    prefix_cache_dir: Option<PathBuf>,
    hardware: HardwareReport,
    backend: Mutex<Option<Arc<dyn DramaBackend>>>,
    qc: QcEngine,
    events: broadcast::Sender<DaemonEvent>,
}

impl AppState {
    fn ensure_backend(&self) -> Result<Arc<dyn DramaBackend>, String> {
        let mut guard = self.backend.lock().map_err(|e| e.to_string())?;
        if let Some(ref b) = *guard {
            return Ok(Arc::clone(b));
        }
        let _ = self.events.send(DaemonEvent {
            kind: "model_loading".to_string(),
            payload: serde_json::json!({ "model": self.model_id }),
        });
        let loaded = load_auto_backend_with_cache_dir(
            Some(&self.model_id),
            self.prefix_cache_dir.as_deref(),
        )
        .map_err(|e| e.to_string())?;
        *guard = Some(Arc::clone(&loaded));
        let (active_gb, peak_gb) = loaded.memory_stats_gb();
        let _ = self.events.send(DaemonEvent {
            kind: "model_ready".to_string(),
            payload: serde_json::json!({
                "model": self.model_id,
                "active_gb": active_gb,
                "peak_gb": peak_gb,
                "attribution": FISH_AUDIO_ATTRIBUTION,
            }),
        });
        Ok(loaded)
    }

    fn check_auth(&self, headers: &HeaderMap) -> Result<(), StatusCode> {
        let Some(ref expected) = self.token else {
            return Ok(());
        };
        let auth = headers
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        if auth == format!("Bearer {expected}") {
            Ok(())
        } else {
            Err(StatusCode::UNAUTHORIZED)
        }
    }
}

fn project_db_path(project_root: &Path) -> PathBuf {
    project_root.join(".quatts/takes.sqlite")
}

fn project_voices_dir(project_root: &Path) -> PathBuf {
    project_root.join("assets/voices/characters")
}

fn project_takes_dir(project_root: &Path) -> PathBuf {
    project_root.join(".quatts/takes")
}

fn pcm_to_wav_bytes(sample_rate: u32, samples: &[f32]) -> Result<Vec<u8>, String> {
    let mut cursor = std::io::Cursor::new(Vec::<u8>::new());
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    {
        let mut writer = hound::WavWriter::new(&mut cursor, spec).map_err(|e| e.to_string())?;
        for &s in samples {
            let v = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
            writer.write_sample(v).map_err(|e| e.to_string())?;
        }
        writer.finalize().map_err(|e| e.to_string())?;
    }
    Ok(cursor.into_inner())
}

fn err_json(code: StatusCode, msg: impl Into<String>) -> Response {
    (
        code,
        Json(serde_json::json!({ "error": msg.into() })),
    )
        .into_response()
}

// ---- Route Handlers --------------------------------------------------------

async fn health(State(st): State<Arc<AppState>>) -> impl IntoResponse {
    let model_loaded = st.backend.lock().map(|g| g.is_some()).unwrap_or(false);
    let (active_gb, peak_gb) = st
        .backend
        .lock()
        .ok()
        .and_then(|g| g.as_ref().map(|b| b.memory_stats_gb()))
        .unwrap_or((0.0, 0.0));
    Json(serde_json::json!({
        "ok": true,
        "service": "quatts-daemon",
        "version": env!("CARGO_PKG_VERSION"),
        "model": st.model_id,
        "modelLoaded": model_loaded,
        "activeMemoryGb": active_gb,
        "peakMemoryGb": peak_gb,
        "hardware": st.hardware,
        "attribution": FISH_AUDIO_ATTRIBUTION,
        "license": FISH_AUDIO_LICENSE_ID,
    }))
}

#[derive(Deserialize)]
struct ScanRequest {
    project_root: String,
    scenes_path: Option<String>,
    include_narration: Option<bool>,
}

#[derive(Serialize)]
struct DirectorLineItem {
    #[serde(flatten)]
    line: VoiceManifestLine,
    takes: Vec<TakeRecord>,
    pinned_take: Option<TakeRecord>,
}

async fn scan_project(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<ScanRequest>,
) -> Response {
    if let Err(code) = st.check_auth(&headers) {
        return code.into_response();
    }
    let root = PathBuf::from(&req.project_root);
    let target = req
        .scenes_path
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let demo_scenes = root.join("src/game/scenes");
            if demo_scenes.exists() {
                demo_scenes
            } else {
                root.clone()
            }
        });
    let inc_nar = req.include_narration.unwrap_or(false);

    let (num_files, lines, by_speaker, by_lang) = if target.is_file() {
        match extract_qs_file(&target, inc_nar, None) {
            Ok(ls) => {
                let mut spk = BTreeMap::new();
                let mut lng = BTreeMap::new();
                for l in &ls {
                    *spk.entry(l.speaker.clone()).or_insert(0usize) += 1;
                    *lng.entry(l.lang.clone()).or_insert(0usize) += 1;
                }
                (1usize, ls, spk, lng)
            }
            Err(e) => return err_json(StatusCode::BAD_REQUEST, e.to_string()),
        }
    } else {
        match extract_qs_directory(&target, inc_nar) {
            Ok(m) => (m.num_files, m.lines, m.by_speaker, m.by_lang),
            Err(e) => return err_json(StatusCode::BAD_REQUEST, e.to_string()),
        }
    };

    let store = TakeStore::open(&project_db_path(&root)).ok();
    let mut items = Vec::with_capacity(lines.len());
    for line in lines {
        let takes = store
            .as_ref()
            .and_then(|s| s.list_takes_for_line(&line.line_id).ok())
            .unwrap_or_default();
        let pinned_take = takes.iter().find(|t| t.pinned).cloned();
        items.push(DirectorLineItem {
            line,
            takes,
            pinned_take,
        });
    }

    Json(serde_json::json!({
        "projectRoot": req.project_root,
        "scenesPath": target.to_string_lossy(),
        "numFiles": num_files,
        "totalLines": items.len(),
        "bySpeaker": by_speaker,
        "byLang": by_lang,
        "lines": items,
        "attribution": FISH_AUDIO_ATTRIBUTION,
    }))
    .into_response()
}

#[derive(Deserialize)]
struct VoicesQuery {
    project_root: String,
}

#[derive(Serialize)]
struct VoicesListResponse {
    voices: Vec<VoiceCardMeta>,
    archetypes: Vec<VoiceArchetype>,
    attribution: String,
}

async fn list_voices(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<VoicesQuery>,
) -> Response {
    if let Err(code) = st.check_auth(&headers) {
        return code.into_response();
    }
    let dir = project_voices_dir(Path::new(&q.project_root));
    let mut voices = Vec::new();
    if let Ok(entries) = std::fs::read_dir(&dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() && p.extension().and_then(|e| e.to_str()) == Some("qvoice") {
                if let Ok(card) = QVoiceCard::load(&p) {
                    voices.push(card.meta);
                }
            }
        }
    }
    voices.sort_by(|a, b| a.character_id.cmp(&b.character_id));
    Json(VoicesListResponse {
        voices,
        archetypes: builtin_archetypes(),
        attribution: FISH_AUDIO_ATTRIBUTION.to_string(),
    })
    .into_response()
}

#[derive(Deserialize)]
struct SeedRequest {
    project_root: String,
    character_id: String,
    audition_text: String,
    seeds: Option<Vec<u64>>,
}

async fn sculpt_seed(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<SeedRequest>,
) -> Response {
    if let Err(code) = st.check_auth(&headers) {
        return code.into_response();
    }
    let root = PathBuf::from(&req.project_root);
    let seed_dir = root.join(".quatts/sculpt_seeds").join(&req.character_id);
    if let Err(e) = assert_not_track2_path(&seed_dir) {
        return err_json(StatusCode::FORBIDDEN, e.to_string());
    }

    let seeds = req.seeds.unwrap_or_else(|| vec![101, 202, 303, 404]);
    let st_clone = Arc::clone(&st);
    let text = req.audition_text.clone();

    let res = tokio::task::spawn_blocking(move || -> Result<Vec<serde_json::Value>, String> {
        let backend = st_clone.ensure_backend()?;
        let outs = generate_seed_candidates(backend.as_ref(), &text, &seeds)
            .map_err(|e| e.to_string())?;
        std::fs::create_dir_all(&seed_dir).map_err(|e| e.to_string())?;
        let mut items = Vec::with_capacity(outs.len());
        for (idx, out) in outs.into_iter().enumerate() {
            let p = seed_dir.join(format!("seed_{}_{}.qaa", out.seed, idx));
            write_lossless_qaa_file(&p, &out.pcm_f32, 1, out.sample_rate)
                .map_err(|e| e.to_string())?;
            let peaks = extract_waveform_peaks(&out.pcm_f32, 48);
            items.push(serde_json::json!({
                "seed": out.seed,
                "audioPath": p.to_string_lossy(),
                "durationSec": out.duration_sec,
                "rtf": out.rtf,
                "waveformPeaks": peaks,
            }));
        }
        Ok(items)
    })
    .await;

    match res {
        Ok(Ok(candidates)) => Json(serde_json::json!({ "candidates": candidates })).into_response(),
        Ok(Err(e)) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e),
        Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Deserialize)]
struct PreviewDspRequest {
    seed_audio_path: String,
    sliders: VoiceSliders,
}

fn validate_audio_read_path(path: &Path) -> Result<PathBuf, (StatusCode, String)> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    if ext != "qaa" && ext != "wav" {
        return Err((
            StatusCode::BAD_REQUEST,
            "only .qaa and .wav audio files may be read".to_string(),
        ));
    }
    let canon = std::fs::canonicalize(path)
        .map_err(|_| (StatusCode::NOT_FOUND, "audio file not found".to_string()))?;
    if !canon.is_file() {
        return Err((
            StatusCode::BAD_REQUEST,
            "audio path must be a regular file".to_string(),
        ));
    }
    assert_not_track2_path(&canon).map_err(|e| (StatusCode::FORBIDDEN, e.to_string()))?;
    Ok(canon)
}

async fn sculpt_preview_dsp_handler(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<PreviewDspRequest>,
) -> Response {
    if let Err(code) = st.check_auth(&headers) {
        return code.into_response();
    }
    let path = match validate_audio_read_path(Path::new(&req.seed_audio_path)) {
        Ok(p) => p,
        Err((code, msg)) => return err_json(code, msg),
    };
    let sliders = req.sliders;

    let res = tokio::task::spawn_blocking(move || -> Result<serde_json::Value, String> {
        let t0 = std::time::Instant::now();
        let (sr, pcm) = if path.extension().and_then(|e| e.to_str()) == Some("qaa") {
            let (sr, _ch, p) = read_qaa_file(&path).map_err(|e| e.to_string())?;
            (sr, p)
        } else {
            read_wav_mono_f32(&path).map_err(|e| e.to_string())?
        };
        let pcm_44k = if sr != DRAMA3_SAMPLE_RATE {
            resample_sinc_mono(&pcm, sr, DRAMA3_SAMPLE_RATE)
        } else {
            pcm
        };
        let sculpted = preview_sculpt(&pcm_44k, &sliders);
        let dsp_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let wav_bytes = pcm_to_wav_bytes(DRAMA3_SAMPLE_RATE, &sculpted)?;
        let wav_b64 = base64::engine::general_purpose::STANDARD.encode(&wav_bytes);
        let peaks = extract_waveform_peaks(&sculpted, 48);
        Ok(serde_json::json!({
            "dspLatencyMs": dsp_ms,
            "sampleRate": DRAMA3_SAMPLE_RATE,
            "durationSec": sculpted.len() as f32 / DRAMA3_SAMPLE_RATE as f32,
            "waveformPeaks": peaks,
            "wavBase64": wav_b64,
        }))
    })
    .await;

    match res {
        Ok(Ok(val)) => Json(val).into_response(),
        Ok(Err(e)) => err_json(StatusCode::BAD_REQUEST, e),
        Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Deserialize)]
struct BakeVoiceRequest {
    project_root: String,
    character_id: String,
    display_name: String,
    persona_prompt: Option<String>,
    preferred_lang: Option<String>,
    archetype_mix: Option<BTreeMap<String, f32>>,
    sliders: Option<VoiceSliders>,
    seed: Option<u64>,
    seed_audio_path: String,
    seed_transcript: String,
    bake_emotions: Option<bool>,
}

async fn sculpt_bake_voice(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<BakeVoiceRequest>,
) -> Response {
    if let Err(code) = st.check_auth(&headers) {
        return code.into_response();
    }
    let root = PathBuf::from(&req.project_root);
    let card_dir = project_voices_dir(&root).join(format!("{}.qvoice", req.character_id));
    if let Err(e) = assert_not_track2_path(&card_dir) {
        return err_json(StatusCode::FORBIDDEN, e.to_string());
    }

    let st_clone = Arc::clone(&st);
    let res = tokio::task::spawn_blocking(move || -> Result<VoiceCardMeta, String> {
        let backend = st_clone.ensure_backend()?;
        let seed_path = PathBuf::from(&req.seed_audio_path);
        let (sr, pcm) = if seed_path.extension().and_then(|e| e.to_str()) == Some("qaa") {
            let (sr, _ch, p) = read_qaa_file(&seed_path).map_err(|e| e.to_string())?;
            (sr, p)
        } else {
            read_wav_mono_f32(&seed_path).map_err(|e| e.to_string())?
        };
        let pcm_44k = if sr != DRAMA3_SAMPLE_RATE {
            resample_sinc_mono(&pcm, sr, DRAMA3_SAMPLE_RATE)
        } else {
            pcm
        };

        let mut meta = VoiceCardMeta::new(&req.character_id, &req.display_name);
        meta.preferred_lang = req.preferred_lang.unwrap_or_else(|| "zh".to_string());
        if let Some(mix) = req.archetype_mix {
            let (mixed_sliders, hint) = mix_archetypes(&mix);
            meta.archetype_mix = mix;
            meta.sliders = req.sliders.unwrap_or(mixed_sliders);
            meta.persona_prompt = req.persona_prompt.unwrap_or(hint);
        } else {
            meta.sliders = req.sliders.unwrap_or_default();
            meta.persona_prompt = req.persona_prompt.unwrap_or_default();
        }
        meta.seed = req.seed.unwrap_or(42);
        meta.base_model = st_clone.model_id.clone();

        let mut card = bake_qvoice_card(
            backend.as_ref(),
            &card_dir,
            meta,
            &pcm_44k,
            &req.seed_transcript,
            req.bake_emotions.unwrap_or(true),
        )
        .map_err(|e| e.to_string())?;

        // Compute & persist 192d CAM++ speaker centroid from the 3 core anchors
        let mut core_embs = Vec::new();
        for slot in ["core_01", "core_02", "core_03"] {
            if let Ok((asr, apcm)) = card.read_anchor_audio(slot) {
                core_embs.push(st_clone.qc.embedder().embed(&apcm, asr));
            }
        }
        if !core_embs.is_empty() {
            let centroid = average_centroid(&core_embs);
            card.save_centroid(&centroid).map_err(|e| e.to_string())?;
        }
        Ok(card.meta)
    })
    .await;

    match res {
        Ok(Ok(meta)) => Json(serde_json::json!({ "voice": meta })).into_response(),
        Ok(Err(e)) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e),
        Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Deserialize)]
struct RerollRequest {
    project_root: String,
    line_id: String,
    chapter_id: String,
    speaker: String,
    character_id: Option<String>,
    qvml_raw: String,
    content_hash: Option<String>,
    acting_mode: Option<String>,
    /// Number of parallel takes (`1` for `R` quick reroll, `4` for `Shift+R` Best-of-4).
    best_of: Option<usize>,
    temperature: Option<f32>,
    seed: Option<u64>,
    auto_pin_if_empty: Option<bool>,
}

#[derive(Serialize)]
struct RerollTakeView {
    take: TakeRecord,
    qc: QcReport,
    rtf: f64,
    prefix_cache_hit: bool,
}

fn load_voice_refs_and_centroid(
    project_root: &Path,
    character_id: &str,
    acting_mode: &str,
) -> (Vec<VoiceReference>, Option<Vec<f32>>) {
    let card_dir = project_voices_dir(project_root).join(format!("{character_id}.qvoice"));
    let Ok(card) = QVoiceCard::load(&card_dir) else {
        return (Vec::new(), None);
    };
    let vq_cache = card.load_vq_cache().ok().flatten();
    let anchors = card.select_anchors_for_mode(acting_mode);
    let mut refs = Vec::new();
    for a in anchors {
        let cached_codes = vq_cache
            .as_ref()
            .and_then(|c| c.anchor_codes.get(&a.slot))
            .cloned();
        if let Some(codes) = cached_codes {
            refs.push(VoiceReference {
                cache_key: format!("{character_id}:{}", a.slot),
                transcript: a.transcript.clone(),
                codes: Some(codes),
                pcm_44k: None,
            });
        } else if let Ok((sr, pcm)) = card.read_anchor_audio(&a.slot) {
            let pcm_44k = if sr != DRAMA3_SAMPLE_RATE {
                resample_sinc_mono(&pcm, sr, DRAMA3_SAMPLE_RATE)
            } else {
                pcm
            };
            refs.push(VoiceReference {
                cache_key: format!("{character_id}:{}", a.slot),
                transcript: a.transcript.clone(),
                codes: None,
                pcm_44k: Some(pcm_44k),
            });
        }
    }
    (refs, card.centroid_campp)
}

fn execute_reroll_sync(
    st: &AppState,
    req: &RerollRequest,
) -> Result<Vec<RerollTakeView>, String> {
    let root = PathBuf::from(&req.project_root);
    let takes_dir = project_takes_dir(&root);
    assert_not_track2_path(&takes_dir).map_err(|e| e.to_string())?;

    let backend = st.ensure_backend()?;
    let acting_mode = req.acting_mode.as_deref().unwrap_or("normal");
    let parsed = parse_qvml(&req.qvml_raw, None);
    let drama_text = compile_to_drama3_text(&parsed, Some(acting_mode));

    let base_temp = req.temperature.unwrap_or(0.90);
    let guard = plan_short_burst_guard(&parsed.subtitle_clean, base_temp);

    let char_key = req
        .character_id
        .as_deref()
        .unwrap_or(&req.speaker);
    let (references, centroid) = load_voice_refs_and_centroid(&root, char_key, acting_mode);

    let n = req.best_of.unwrap_or(1).clamp(1, 4);
    let base_seed = req.seed.unwrap_or_else(|| {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| (d.as_nanos() & 0x7FFF_FFFF) as u64)
            .unwrap_or(42)
    });
    let seeds: Vec<u64> = (0..n)
        .map(|i| base_seed.wrapping_add((i as u64) * 7919))
        .collect();

    let synth_req = SynthesisRequest {
        text: drama_text,
        references,
        seed: seeds[0],
        temperature: guard.recommended_temperature,
        top_p: 0.90,
        top_k: None,
        max_frames: guard.max_frames,
    };

    let _ = st.events.send(DaemonEvent {
        kind: "reroll_started".to_string(),
        payload: serde_json::json!({
            "lineId": req.line_id,
            "bestOf": n,
            "shortBurstGuard": guard.is_short_burst,
        }),
    });

    let outs = backend
        .synthesize_best_of_n(&synth_req, &seeds)
        .map_err(|e| e.to_string())?;

    let mut store = TakeStore::open(&project_db_path(&root)).map_err(|e| e.to_string())?;
    let had_pinned = store
        .get_pinned_take(&req.line_id)
        .map_err(|e| e.to_string())?
        .is_some();

    // Parallelize 44.1->48 kHz sinc resampling, LUFS mastering, QC probes, CAM++ & .qaa encoding via rayon!
    let qc_inputs: Vec<ParallelQcInput<'_>> = outs
        .iter()
        .map(|out| ParallelQcInput {
            subtitle_clean: &parsed.subtitle_clean,
            acting_mode,
            pcm: &out.pcm_f32,
            sample_rate: out.sample_rate,
            centroid_campp: centroid.as_deref(),
        })
        .collect();
    let processed = st.qc.master_score_and_encode_batch_parallel(&qc_inputs);

    let mut views = Vec::with_capacity(outs.len());
    for (out, proc_res) in outs.into_iter().zip(processed.into_iter()) {
        let proc_out = proc_res?;
        let mastered = proc_out.mastered;
        let qc = proc_out.qc;
        let take_id = format!("tk_{}", Uuid::new_v4().simple());
        let audio_path = takes_dir
            .join(&req.chapter_id)
            .join(format!("{}_{}.qaa", req.line_id, take_id));
        if let Some(parent) = audio_path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        std::fs::write(&audio_path, &proc_out.qaa_bytes).map_err(|e| e.to_string())?;

        let record = TakeRecord {
            take_id: take_id.clone(),
            line_id: req.line_id.clone(),
            chapter_id: req.chapter_id.clone(),
            speaker: req.speaker.clone(),
            take_index: 0,
            content_hash: req.content_hash.clone().unwrap_or_default(),
            seed: out.seed,
            temperature: guard.recommended_temperature,
            acting_mode: acting_mode.to_string(),
            audio_path: audio_path.to_string_lossy().to_string(),
            sample_rate: mastered.sample_rate,
            duration_sec: qc.acoustics.duration_sec,
            qc_score: qc.score,
            campp_cosine: qc.campp_cosine,
            asr_cer: qc.asr_cer,
            lufs: Some(qc.acoustics.lufs),
            true_peak_dbtp: Some(qc.acoustics.true_peak_dbtp),
            qc_status: qc.status.clone(),
            qc_flags: qc.flags.clone(),
            pinned: false,
            created_at: String::new(),
        };
        let saved = store.record_take(record).map_err(|e| e.to_string())?;
        views.push(RerollTakeView {
            take: saved,
            qc,
            rtf: out.rtf,
            prefix_cache_hit: out.prefix_cache_hit,
        });
    }

    // Sort highest QC score first (ready for keyboard 1/2/3/4 auditioning!)
    views.sort_by(|a, b| {
        b.qc.score
            .partial_cmp(&a.qc.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    if req.auto_pin_if_empty.unwrap_or(true) && !had_pinned {
        if let Some(best) = views.first_mut() {
            if let Ok(Some(pinned)) = store.pin_take(&best.take.take_id) {
                best.take = pinned;
            }
        }
    }

    let _ = st.events.send(DaemonEvent {
        kind: "take_ready".to_string(),
        payload: serde_json::json!({
            "lineId": req.line_id,
            "count": views.len(),
            "bestScore": views.first().map(|v| v.qc.score),
        }),
    });

    Ok(views)
}

async fn reroll_takes(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<RerollRequest>,
) -> Response {
    if let Err(code) = st.check_auth(&headers) {
        return code.into_response();
    }
    let st_clone = Arc::clone(&st);
    let res = tokio::task::spawn_blocking(move || execute_reroll_sync(&st_clone, &req)).await;
    match res {
        Ok(Ok(takes)) => Json(serde_json::json!({ "takes": takes })).into_response(),
        Ok(Err(e)) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e),
        Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Deserialize)]
struct ProjectRootQuery {
    project_root: String,
}

async fn get_line_takes(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(line_id): AxumPath<String>,
    Query(q): Query<ProjectRootQuery>,
) -> Response {
    if let Err(code) = st.check_auth(&headers) {
        return code.into_response();
    }
    let store = match TakeStore::open(&project_db_path(Path::new(&q.project_root))) {
        Ok(s) => s,
        Err(e) => return err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };
    match store.list_takes_for_line(&line_id) {
        Ok(takes) => Json(serde_json::json!({ "lineId": line_id, "takes": takes })).into_response(),
        Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Deserialize)]
struct PinRequest {
    project_root: String,
}

async fn pin_take_handler(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(take_id): AxumPath<String>,
    Json(req): Json<PinRequest>,
) -> Response {
    if let Err(code) = st.check_auth(&headers) {
        return code.into_response();
    }
    let mut store = match TakeStore::open(&project_db_path(Path::new(&req.project_root))) {
        Ok(s) => s,
        Err(e) => return err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };
    match store.pin_take(&take_id) {
        Ok(Some(rec)) => Json(serde_json::json!({ "pinned": rec })).into_response(),
        Ok(None) => err_json(StatusCode::NOT_FOUND, format!("take '{take_id}' not found")),
        Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Deserialize)]
struct AudioQuery {
    path: String,
}

/// Stream any `.qaa` or `.wav` audio file decoded on-the-fly as `audio/wav` for QuaEditor playback.
async fn stream_audio_wav(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<AudioQuery>,
) -> Response {
    if let Err(code) = st.check_auth(&headers) {
        return code.into_response();
    }
    let p = match validate_audio_read_path(Path::new(&q.path)) {
        Ok(p) => p,
        Err((code, msg)) => return err_json(code, msg),
    };
    let wav_res = tokio::task::spawn_blocking(move || -> Result<Vec<u8>, String> {
        if p.extension().and_then(|e| e.to_str()) == Some("wav") {
            return std::fs::read(&p).map_err(|e| e.to_string());
        }
        let (sr, _ch, pcm) = read_qaa_file(&p).map_err(|e| e.to_string())?;
        pcm_to_wav_bytes(sr, &pcm)
    })
    .await;

    match wav_res {
        Ok(Ok(bytes)) => ([(header::CONTENT_TYPE, "audio/wav")], bytes).into_response(),
        Ok(Err(e)) => err_json(StatusCode::BAD_REQUEST, e),
        Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Deserialize)]
struct AutoHealRequest {
    project_root: String,
    chapter_id: String,
    min_score: Option<f32>,
    max_rounds: Option<usize>,
    lines: Vec<AutoHealLineSpec>,
}

#[derive(Deserialize, Clone)]
struct AutoHealLineSpec {
    line_id: String,
    speaker: String,
    character_id: Option<String>,
    qvml_raw: String,
    acting_mode: Option<String>,
    content_hash: Option<String>,
}

#[derive(Deserialize)]
struct BatchSynthChapterRequest {
    project_root: String,
    chapter_id: String,
    lines: Vec<AutoHealLineSpec>,
    seed: Option<u64>,
    auto_pin: Option<bool>,
}

/// High-throughput chapter synthesis using cross-line heterogeneous batching
/// (packs up to `max_best_of_n_batch` lines sharing the same `(character, acting_mode)`
/// into a single Metal GPU pass + rayon parallel QC/mastering/.qaa encoding).
async fn batch_synth_chapter(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<BatchSynthChapterRequest>,
) -> Response {
    if let Err(code) = st.check_auth(&headers) {
        return code.into_response();
    }
    let st_clone = Arc::clone(&st);
    let res = tokio::task::spawn_blocking(move || -> Result<serde_json::Value, String> {
        let root = PathBuf::from(&req.project_root);
        let takes_dir = project_takes_dir(&root);
        assert_not_track2_path(&takes_dir).map_err(|e| e.to_string())?;
        let backend = st_clone.ensure_backend()?;
        let mut store = TakeStore::open(&project_db_path(&root)).map_err(|e| e.to_string())?;
        let batch_cap = st_clone.hardware.profile.max_best_of_n_batch.clamp(1, 4);
        let auto_pin = req.auto_pin.unwrap_or(true);
        let base_seed = req.seed.unwrap_or(42);

        // Group lines by (character_key, acting_mode, temp_bucket) so each batch shares prefix + sampling params
        let mut groups: BTreeMap<(String, String, i32), Vec<(AutoHealLineSpec, String, String, f32, usize)>> =
            BTreeMap::new();
        for spec in req.lines {
            let acting_mode = spec.acting_mode.as_deref().unwrap_or("normal").to_string();
            let parsed = parse_qvml(&spec.qvml_raw, None);
            let drama_text = compile_to_drama3_text(&parsed, Some(&acting_mode));
            let guard = plan_short_burst_guard(&parsed.subtitle_clean, 0.90);
            let char_key = spec
                .character_id
                .clone()
                .unwrap_or_else(|| spec.speaker.clone());
            let temp_bucket = (guard.recommended_temperature * 100.0).round() as i32;
            groups
                .entry((char_key, acting_mode, temp_bucket))
                .or_default()
                .push((
                    spec,
                    parsed.subtitle_clean,
                    drama_text,
                    guard.recommended_temperature,
                    guard.max_frames,
                ));
        }

        let mut synthesized = 0usize;
        let mut total_audio_sec = 0.0f64;
        let mut total_wall_sec = 0.0f64;
        let mut idx_counter = 0u64;

        for ((char_key, acting_mode, _), items) in groups {
            let (references, centroid) = load_voice_refs_and_centroid(&root, &char_key, &acting_mode);
            for chunk in items.chunks(batch_cap) {
                let synth_reqs: Vec<SynthesisRequest> = chunk
                    .iter()
                    .map(|(_, _, drama_text, temp, max_fr)| {
                        let s = base_seed.wrapping_add(idx_counter.wrapping_mul(7919));
                        idx_counter += 1;
                        SynthesisRequest {
                            text: drama_text.clone(),
                            references: references.clone(),
                            seed: s,
                            temperature: *temp,
                            top_p: 0.90,
                            top_k: None,
                            max_frames: *max_fr,
                        }
                    })
                    .collect();

                let outs = backend
                    .synthesize_multi_line(&synth_reqs)
                    .map_err(|e| e.to_string())?;
                if let Some(first) = outs.first() {
                    total_wall_sec += first.elapsed_sec;
                }

                let qc_inputs: Vec<ParallelQcInput<'_>> = outs
                    .iter()
                    .zip(chunk.iter())
                    .map(|(out, (_, sub, _, _, _))| ParallelQcInput {
                        subtitle_clean: sub.as_str(),
                        acting_mode: acting_mode.as_str(),
                        pcm: &out.pcm_f32,
                        sample_rate: out.sample_rate,
                        centroid_campp: centroid.as_deref(),
                    })
                    .collect();
                let processed = st_clone.qc.master_score_and_encode_batch_parallel(&qc_inputs);

                for ((out, (spec, _, _, temp, _)), proc_res) in
                    outs.into_iter().zip(chunk.iter()).zip(processed.into_iter())
                {
                    let proc_out = proc_res?;
                    let take_id = format!("tk_{}", Uuid::new_v4().simple());
                    let audio_path = takes_dir
                        .join(&req.chapter_id)
                        .join(format!("{}_{}.qaa", spec.line_id, take_id));
                    if let Some(parent) = audio_path.parent() {
                        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                    }
                    std::fs::write(&audio_path, &proc_out.qaa_bytes).map_err(|e| e.to_string())?;

                    let had_pinned = store
                        .get_pinned_take(&spec.line_id)
                        .map_err(|e| e.to_string())?
                        .is_some();
                    let record = TakeRecord {
                        take_id: take_id.clone(),
                        line_id: spec.line_id.clone(),
                        chapter_id: req.chapter_id.clone(),
                        speaker: spec.speaker.clone(),
                        take_index: 0,
                        content_hash: spec.content_hash.clone().unwrap_or_default(),
                        seed: out.seed,
                        temperature: *temp,
                        acting_mode: acting_mode.clone(),
                        audio_path: audio_path.to_string_lossy().to_string(),
                        sample_rate: proc_out.mastered.sample_rate,
                        duration_sec: proc_out.qc.acoustics.duration_sec,
                        qc_score: proc_out.qc.score,
                        campp_cosine: proc_out.qc.campp_cosine,
                        asr_cer: proc_out.qc.asr_cer,
                        lufs: Some(proc_out.qc.acoustics.lufs),
                        true_peak_dbtp: Some(proc_out.qc.acoustics.true_peak_dbtp),
                        qc_status: proc_out.qc.status.clone(),
                        qc_flags: proc_out.qc.flags.clone(),
                        pinned: false,
                        created_at: String::new(),
                    };
                    let saved = store.record_take(record).map_err(|e| e.to_string())?;
                    if auto_pin && !had_pinned {
                        let _ = store.pin_take(&saved.take_id);
                    }
                    total_audio_sec += proc_out.qc.acoustics.duration_sec as f64;
                    synthesized += 1;
                }
            }
        }

        let eff_rtf = if total_audio_sec > 1e-6 {
            total_wall_sec / total_audio_sec
        } else {
            0.0
        };
        Ok(serde_json::json!({
            "chapterId": req.chapter_id,
            "synthesized": synthesized,
            "totalAudioSec": total_audio_sec,
            "totalWallSec": total_wall_sec,
            "effectiveRtf": eff_rtf,
            "attribution": FISH_AUDIO_ATTRIBUTION,
        }))
    })
    .await;

    match res {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(e)) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e),
        Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn auto_heal_chapter(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<AutoHealRequest>,
) -> Response {
    if let Err(code) = st.check_auth(&headers) {
        return code.into_response();
    }
    let st_clone = Arc::clone(&st);
    let min_score = req.min_score.unwrap_or(75.0);
    let max_rounds = req.max_rounds.unwrap_or(3).clamp(1, 3);

    let res = tokio::task::spawn_blocking(move || -> Result<serde_json::Value, String> {
        let root = PathBuf::from(&req.project_root);
        let mut store = TakeStore::open(&project_db_path(&root)).map_err(|e| e.to_string())?;
        let alerts = store
            .list_qc_alerts(&req.chapter_id, min_score)
            .map_err(|e| e.to_string())?;

        let mut healed_ids = Vec::new();
        let mut still_flagged = Vec::new();

        for alert in alerts {
            let Some(spec) = req.lines.iter().find(|l| l.line_id == alert.line_id) else {
                continue;
            };
            let mut best_score = alert.qc_score;
            let mut best_take_id = alert.take_id.clone();

            for round in 0..max_rounds {
                if best_score >= min_score {
                    break;
                }
                let _ = st_clone.events.send(DaemonEvent {
                    kind: "auto_heal_progress".to_string(),
                    payload: serde_json::json!({
                        "chapterId": req.chapter_id,
                        "lineId": alert.line_id,
                        "round": round + 1,
                        "maxRounds": max_rounds,
                    }),
                });
                let rr = RerollRequest {
                    project_root: req.project_root.clone(),
                    line_id: spec.line_id.clone(),
                    chapter_id: req.chapter_id.clone(),
                    speaker: spec.speaker.clone(),
                    character_id: spec.character_id.clone(),
                    qvml_raw: spec.qvml_raw.clone(),
                    content_hash: spec.content_hash.clone(),
                    acting_mode: spec.acting_mode.clone(),
                    best_of: Some(4),
                    temperature: None,
                    seed: None,
                    auto_pin_if_empty: Some(false),
                };
                if let Ok(views) = execute_reroll_sync(&st_clone, &rr) {
                    if let Some(top) = views.first() {
                        if top.qc.score > best_score {
                            best_score = top.qc.score;
                            best_take_id = top.take.take_id.clone();
                        }
                    }
                }
            }

            if best_score >= min_score {
                let _ = store.pin_take(&best_take_id);
                healed_ids.push(alert.line_id);
            } else {
                still_flagged.push(serde_json::json!({
                    "lineId": alert.line_id,
                    "bestScore": best_score,
                    "bestTakeId": best_take_id,
                }));
            }
        }

        let summary: ChapterTakeSummary = store
            .chapter_summary(&req.chapter_id)
            .map_err(|e| e.to_string())?;
        Ok(serde_json::json!({
            "chapterId": req.chapter_id,
            "healedCount": healed_ids.len(),
            "healedLineIds": healed_ids,
            "remainingAlerts": still_flagged,
            "summary": summary,
        }))
    })
    .await;

    match res {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(e)) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e),
        Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Deserialize)]
struct PackQaabRequest {
    project_root: String,
    chapter_id: String,
    out_bank_path: Option<String>,
    stubs_dir: Option<String>,
    lossy_ratio: Option<f32>,
}

async fn pack_chapter_qaab(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<PackQaabRequest>,
) -> Response {
    if let Err(code) = st.check_auth(&headers) {
        return code.into_response();
    }
    let root = PathBuf::from(&req.project_root);
    let bank_path = req
        .out_bank_path
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join("assets/voices/banks").join(format!("{}.qaab", req.chapter_id)));
    let stubs_dir = req
        .stubs_dir
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join("assets/voices/stubs"));

    if let Err(e) = assert_not_track2_path(&bank_path) {
        return err_json(StatusCode::FORBIDDEN, e.to_string());
    }

    let st_clone = Arc::clone(&st);
    let res = tokio::task::spawn_blocking(move || -> Result<serde_json::Value, String> {
        let store = TakeStore::open(&project_db_path(&root)).map_err(|e| e.to_string())?;
        let pinned = store
            .list_pinned_takes_for_chapter(&req.chapter_id)
            .map_err(|e| e.to_string())?;
        if pinned.is_empty() {
            return Err(format!(
                "No pinned takes found for chapter '{}'",
                req.chapter_id
            ));
        }

        let mut tracks = Vec::with_capacity(pinned.len());
        let mut raw_pcm_bytes = 0usize;
        for t in &pinned {
            let (sr, ch, pcm) = read_qaa_file(Path::new(&t.audio_path))
                .map_err(|e| format!("failed reading {}: {e}", t.audio_path))?;
            raw_pcm_bytes += pcm.len() * 2;
            tracks.push(VoiceBankTrack {
                key: format!("voice/{}/{}.qaa", req.chapter_id, t.line_id),
                sample_rate: sr.max(MASTER_SAMPLE_RATE),
                channels: ch,
                pcm_f32: pcm,
                lossy_ratio: req.lossy_ratio,
            });
        }

        let rel_id = bank_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("voice.qaab")
            .to_string();
        let (bank_bytes, metas) =
            build_voice_solid_bank(&tracks, &bank_path, Some(&stubs_dir), &rel_id)
                .map_err(|e| e.to_string())?;

        // Emit required Fish Audio NOTICE alongside exported voice bank
        if let Some(parent) = bank_path.parent() {
            let _ = std::fs::write(
                parent.join("NOTICE.txt"),
                format!(
                    "{FISH_AUDIO_ATTRIBUTION}\nGenerated with QuaTTS (Track 1) under {FISH_AUDIO_LICENSE_ID}.\n"
                ),
            );
        }

        let ratio = raw_pcm_bytes as f64 / bank_bytes.len().max(1) as f64;
        let _ = st_clone.events.send(DaemonEvent {
            kind: "pack_complete".to_string(),
            payload: serde_json::json!({
                "chapterId": req.chapter_id,
                "bankPath": bank_path.to_string_lossy(),
                "tracks": metas.len(),
                "bankBytes": bank_bytes.len(),
                "compressionRatio": ratio,
            }),
        });

        Ok(serde_json::json!({
            "chapterId": req.chapter_id,
            "bankPath": bank_path.to_string_lossy(),
            "stubsDir": stubs_dir.to_string_lossy(),
            "tracks": metas.len(),
            "rawPcmBytes": raw_pcm_bytes,
            "bankBytes": bank_bytes.len(),
            "compressionRatio": ratio,
            "attribution": FISH_AUDIO_ATTRIBUTION,
        }))
    })
    .await;

    match res {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(e)) => err_json(StatusCode::BAD_REQUEST, e),
        Err(e) => err_json(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Deserialize)]
struct WsQuery {
    token: Option<String>,
}

async fn ws_events(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<WsQuery>,
    ws: WebSocketUpgrade,
) -> Response {
    let authed = st.check_auth(&headers).is_ok()
        || match (&st.token, &q.token) {
            (Some(exp), Some(got)) => exp == got,
            (None, _) => true,
            _ => false,
        };
    if !authed {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    ws.on_upgrade(move |mut socket| async move {
        let mut rx = st.events.subscribe();
        let hello = serde_json::json!({
            "kind": "connected",
            "hardware": st.hardware,
            "attribution": FISH_AUDIO_ATTRIBUTION,
        });
        let _ = socket
            .send(axum::extract::ws::Message::Text(hello.to_string().into()))
            .await;
        while let Ok(ev) = rx.recv().await {
            if let Ok(txt) = serde_json::to_string(&ev) {
                if socket
                    .send(axum::extract::ws::Message::Text(txt.into()))
                    .await
                    .is_err()
                {
                    break;
                }
            }
        }
    })
    .into_response()
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "quatts_daemon=info,tower_http=info".into()),
        )
        .init();

    let args = Args::parse();
    let hw = HardwareProbe::detect();
    info!(
        "Starting quatts-daemon | {} | {}",
        hw.status_badge, FISH_AUDIO_ATTRIBUTION
    );

    let default_prefix_cache = args.prefix_cache_dir.or_else(|| {
        dirs::cache_dir().map(|d| d.join("quatts").join("prefix_kv"))
    });
    let (tx, _rx) = broadcast::channel(128);
    let state = Arc::new(AppState {
        token: args.token,
        model_id: args.model,
        prefix_cache_dir: default_prefix_cache,
        hardware: hw,
        backend: Mutex::new(None),
        qc: QcEngine::new(None),
        events: tx,
    });

    if args.preload {
        let st_pre = Arc::clone(&state);
        tokio::task::spawn_blocking(move || {
            if let Err(e) = st_pre.ensure_backend() {
                warn!("Preload failed: {e}");
            }
        });
    }

    let app = Router::new()
        .route("/v1/health", get(health))
        .route("/v1/project/scan", post(scan_project))
        .route("/v1/voices", get(list_voices))
        .route("/v1/voices/seed", post(sculpt_seed))
        .route("/v1/voices/preview-dsp", post(sculpt_preview_dsp_handler))
        .route("/v1/voices/bake", post(sculpt_bake_voice))
        .route("/v1/takes/reroll", post(reroll_takes))
        .route("/v1/takes/{line_id}", get(get_line_takes))
        .route("/v1/takes/{take_id}/pin", post(pin_take_handler))
        .route("/v1/audio", get(stream_audio_wav))
        .route("/v1/chapter/batch-synth", post(batch_synth_chapter))
        .route("/v1/chapter/auto-heal", post(auto_heal_chapter))
        .route("/v1/chapter/pack-qaab", post(pack_chapter_qaab))
        .route("/v1/ws", get(ws_events))
        .layer(
            CorsLayer::new()
                .allow_origin(Any)
                .allow_methods(Any)
                .allow_headers(Any),
        )
        .with_state(state);

    let addr: SocketAddr = format!("{}:{}", args.host, args.port).parse()?;
    info!("Listening on http://{addr}");
    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, app).await?;
    Ok(())
}
