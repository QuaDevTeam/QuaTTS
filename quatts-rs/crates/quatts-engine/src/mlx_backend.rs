//! Apple Silicon Native MLX Drama 3 Backend (`MlxNativeBackend`).
//!
//! Directly links Apple MLX (`libmlx.dylib`) through our C++17 bridge (`cpp/drama3_mlx.cpp`)
//! with:
//! - In-place 4-bit/8-bit quantized Qwen3.5-MoE (`gather_qmm` + custom Metal `GatedDeltaNet`)
//! - 13-layer Temporal Audio Tower + 44.1 kHz Causal Streaming Fish S1 DAC
//! - `.qvoice` character KV-Prefix + GatedDeltaNet recurrent state LRU snapshot caching
//! - Shared-prefix Batched Best-of-N parallel decoding

use crate::backend::{
    DramaBackend, EngineError, EngineResult, SynthesisOutput, SynthesisRequest,
    DRAMA3_NUM_CODEBOOKS, DRAMA3_SAMPLE_RATE,
};
use crate::probe::{BackendKind, HardwareProbe, HardwareReport};
use crate::prompt::{split_drama3_chunks, Drama3PromptBuilder, CHUNK_BYTES};
use serde_json::Value;
use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

#[cfg(has_mlx_native)]
mod ffi {
    use std::os::raw::{c_char, c_float, c_int};

    #[repr(C)]
    pub struct QuattsDrama3Handle {
        _private: [u8; 0],
    }

    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct QuattsDrama3Config {
        pub semantic_begin: i32,
        pub semantic_end: i32,
        pub eos_id: i32,
        pub num_hidden_layers: i32,
        pub hidden_size: i32,
        pub num_attention_heads: i32,
        pub num_key_value_heads: i32,
        pub head_dim: i32,
        pub linear_num_key_heads: i32,
        pub linear_num_value_heads: i32,
        pub linear_key_head_dim: i32,
        pub linear_value_head_dim: i32,
        pub linear_conv_kernel_dim: i32,
        pub num_experts: i32,
        pub num_experts_per_tok: i32,
        pub full_attention_interval: i32,
        pub rms_norm_eps: c_float,
        pub rope_theta: c_float,
        pub partial_rotary_factor: c_float,
        pub norm_topk_prob: i32,
        pub tower_dim: i32,
        pub tower_n_head: i32,
        pub tower_n_kv: i32,
        pub tower_head_dim: i32,
        pub tower_vocab_size: i32,
        pub tower_num_codebooks: i32,
        pub tower_shared_layers: i32,
        pub tower_backbone_codebooks: i32,
        pub tower_norm_eps: c_float,
        pub tower_rope_base: c_float,
        pub tower_rotary_percent: c_float,
        pub max_prefix_cache_voices: i32,
        pub prefix_cache_dir: *const c_char,
    }

    #[repr(C)]
    pub struct QuattsLinePrompt {
        pub frames_flat: *const i32,
        pub num_rows: usize,
        pub system_rows: usize,
        pub seed: u64,
    }

    #[repr(C)]
    pub struct QuattsTakeResult {
        pub pcm_f32: *mut f32,
        pub num_samples: usize,
        pub codes_flat: *mut i32,
        pub num_frames: usize,
        pub seed: u64,
    }

    #[repr(C)]
    pub struct QuattsBatchResult {
        pub takes: *mut QuattsTakeResult,
        pub num_takes: usize,
        pub prefix_cache_hit: i32,
        pub elapsed_sec: f64,
        pub peak_memory_gb: f64,
    }

    extern "C" {
        pub fn quatts_drama3_load(
            model_dir: *const c_char,
            cfg: *const QuattsDrama3Config,
            err_buf: *mut c_char,
            err_buf_len: usize,
        ) -> *mut QuattsDrama3Handle;

        pub fn quatts_drama3_free(handle: *mut QuattsDrama3Handle);

        pub fn quatts_drama3_encode_audio(
            handle: *mut QuattsDrama3Handle,
            pcm_44k: *const f32,
            num_samples: usize,
            out_codes_flat: *mut *mut i32,
            out_num_frames: *mut usize,
            err_buf: *mut c_char,
            err_buf_len: usize,
        ) -> c_int;

        pub fn quatts_drama3_free_codes(codes_flat: *mut i32);

        pub fn quatts_drama3_synthesize_batch(
            handle: *mut QuattsDrama3Handle,
            frames_flat: *const i32,
            num_rows: usize,
            system_rows: usize,
            prefix_key: *const c_char,
            seeds: *const u64,
            batch_size: usize,
            max_frames: usize,
            temperature: f32,
            top_p: f32,
            top_k: i32,
            out_result: *mut QuattsBatchResult,
            err_buf: *mut c_char,
            err_buf_len: usize,
        ) -> c_int;

        pub fn quatts_drama3_synthesize_multi_line(
            handle: *mut QuattsDrama3Handle,
            lines: *const QuattsLinePrompt,
            num_lines: usize,
            prefix_key: *const c_char,
            max_frames: usize,
            temperature: f32,
            top_p: f32,
            top_k: i32,
            out_result: *mut QuattsBatchResult,
            err_buf: *mut c_char,
            err_buf_len: usize,
        ) -> c_int;

        pub fn quatts_drama3_free_batch(result: *mut QuattsBatchResult);

        pub fn quatts_drama3_clear_prefix_cache(handle: *mut QuattsDrama3Handle);

        pub fn quatts_drama3_memory_stats(out_active_gb: *mut f64, out_peak_gb: *mut f64);
    }
}

pub struct MlxNativeBackend {
    #[cfg(has_mlx_native)]
    handle: *mut ffi::QuattsDrama3Handle,
    model_dir: PathBuf,
    prompt_builder: Drama3PromptBuilder,
    report: HardwareReport,
    /// In-memory cache of reference PCM -> 10-codebook DAC codes keyed by `cache_key`
    ref_code_cache: Mutex<HashMap<String, Vec<Vec<i32>>>>,
}

// SAFETY: All C++ handle operations are internally serialized by `std::mutex` in `QuattsDrama3Handle`.
unsafe impl Send for MlxNativeBackend {}
unsafe impl Sync for MlxNativeBackend {}

#[cfg(has_mlx_native)]
impl Drop for MlxNativeBackend {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { ffi::quatts_drama3_free(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

#[cfg(has_mlx_native)]
fn parse_drama3_config(cfg_json: &Value, max_prefix_cache_voices: usize) -> EngineResult<ffi::QuattsDrama3Config> {
    let tc = cfg_json
        .get("text_config")
        .ok_or_else(|| EngineError::Inference("missing text_config in config.json".into()))?;
    let ac = cfg_json
        .get("audio_decoder_config")
        .ok_or_else(|| EngineError::Inference("missing audio_decoder_config in config.json".into()))?;

    let gi = |obj: &Value, k: &str, def: i32| -> i32 {
        obj.get(k).and_then(|v| v.as_i64()).map(|v| v as i32).unwrap_or(def)
    };
    let gf = |obj: &Value, k: &str, def: f32| -> f32 {
        obj.get(k).and_then(|v| v.as_f64()).map(|v| v as f32).unwrap_or(def)
    };
    let rope = tc.get("rope_parameters");

    Ok(ffi::QuattsDrama3Config {
        semantic_begin: gi(cfg_json, "semantic_start_token_id", 248099),
        semantic_end: gi(cfg_json, "semantic_end_token_id", 252194),
        eos_id: gi(cfg_json, "eos_token_id", 248046),
        num_hidden_layers: gi(tc, "num_hidden_layers", 40),
        hidden_size: gi(tc, "hidden_size", 2048),
        num_attention_heads: gi(tc, "num_attention_heads", 16),
        num_key_value_heads: gi(tc, "num_key_value_heads", 2),
        head_dim: gi(tc, "head_dim", 256),
        linear_num_key_heads: gi(tc, "linear_num_key_heads", 16),
        linear_num_value_heads: gi(tc, "linear_num_value_heads", 32),
        linear_key_head_dim: gi(tc, "linear_key_head_dim", 128),
        linear_value_head_dim: gi(tc, "linear_value_head_dim", 128),
        linear_conv_kernel_dim: gi(tc, "linear_conv_kernel_dim", 4),
        num_experts: gi(tc, "num_experts", 256),
        num_experts_per_tok: gi(tc, "num_experts_per_tok", 8),
        full_attention_interval: gi(tc, "full_attention_interval", 4),
        rms_norm_eps: gf(tc, "rms_norm_eps", 1e-6),
        rope_theta: rope
            .and_then(|r| r.get("rope_theta"))
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
            .unwrap_or(1e7),
        partial_rotary_factor: rope
            .and_then(|r| r.get("partial_rotary_factor"))
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
            .unwrap_or(0.25),
        norm_topk_prob: if tc.get("norm_topk_prob").and_then(|v| v.as_bool()).unwrap_or(true) {
            1
        } else {
            0
        },
        tower_dim: gi(ac, "dim", 2048),
        tower_n_head: gi(ac, "n_head", 16),
        tower_n_kv: gi(ac, "n_local_heads", 2),
        tower_head_dim: gi(ac, "head_dim", 256),
        tower_vocab_size: gi(ac, "vocab_size", 4096),
        tower_num_codebooks: gi(ac, "num_codebooks", 10),
        tower_shared_layers: gi(ac, "shared_enrichment_layers", 4),
        tower_backbone_codebooks: gi(ac, "vq_backbone_codebooks", 1),
        tower_norm_eps: gf(ac, "norm_eps", 1e-6),
        tower_rope_base: gf(ac, "rope_base", 1e7),
        tower_rotary_percent: gf(ac, "rotary_percent", 0.25),
        max_prefix_cache_voices: max_prefix_cache_voices as i32,
        prefix_cache_dir: std::ptr::null(),
    })
}

impl MlxNativeBackend {
    pub fn load(model_dir: &Path) -> EngineResult<Self> {
        Self::load_with_prefix_cache_dir(model_dir, None)
    }

    pub fn load_with_prefix_cache_dir(
        model_dir: &Path,
        prefix_cache_dir: Option<&Path>,
    ) -> EngineResult<Self> {
        let cfg_path = model_dir.join("config.json");
        if !cfg_path.exists() {
            return Err(EngineError::ModelNotFound(model_dir.display().to_string()));
        }
        let cfg_raw = std::fs::read_to_string(&cfg_path)?;
        let cfg_json: Value = serde_json::from_str(&cfg_raw)
            .map_err(|e| EngineError::Inference(format!("invalid config.json: {e}")))?;

        let report = HardwareProbe::detect();
        let semantic_begin = cfg_json
            .get("semantic_start_token_id")
            .and_then(|v| v.as_i64())
            .unwrap_or(248099) as i32;
        let semantic_end = cfg_json
            .get("semantic_end_token_id")
            .and_then(|v| v.as_i64())
            .unwrap_or(252194) as i32;
        let eos_id = cfg_json
            .get("eos_token_id")
            .and_then(|v| v.as_i64())
            .unwrap_or(248046) as i32;

        let prompt_builder =
            Drama3PromptBuilder::from_model_dir(model_dir, semantic_begin, semantic_end, eos_id)?;

        #[cfg(has_mlx_native)]
        {
            let mut ffi_cfg =
                parse_drama3_config(&cfg_json, report.profile.max_prefix_cache_voices)?;
            let c_cache_dir = prefix_cache_dir
                .map(|p| CString::new(p.to_string_lossy().as_bytes()))
                .transpose()
                .map_err(|e| EngineError::Inference(e.to_string()))?;
            if let Some(ref c_dir_cache) = c_cache_dir {
                ffi_cfg.prefix_cache_dir = c_dir_cache.as_ptr();
            }
            let c_dir = CString::new(model_dir.to_string_lossy().as_bytes())
                .map_err(|e| EngineError::Inference(e.to_string()))?;
            let mut err_buf = vec![0u8; 1024];
            let handle = unsafe {
                ffi::quatts_drama3_load(
                    c_dir.as_ptr(),
                    &ffi_cfg,
                    err_buf.as_mut_ptr() as *mut std::os::raw::c_char,
                    err_buf.len(),
                )
            };
            if handle.is_null() {
                let msg = unsafe {
                    CStr::from_ptr(err_buf.as_ptr() as *const std::os::raw::c_char)
                        .to_string_lossy()
                        .into_owned()
                };
                return Err(EngineError::Inference(format!(
                    "MLX Drama 3 load failed: {msg}"
                )));
            }
            Ok(Self {
                handle,
                model_dir: model_dir.to_path_buf(),
                prompt_builder,
                report,
                ref_code_cache: Mutex::new(HashMap::new()),
            })
        }

        #[cfg(not(has_mlx_native))]
        {
            let _ = (prompt_builder, report, model_dir, prefix_cache_dir);
            Err(EngineError::BackendUnavailable(
                "MlxNativeBackend is only available on macOS Apple Silicon with libmlx.dylib"
                    .to_string(),
            ))
        }
    }

    pub fn model_dir(&self) -> &Path {
        &self.model_dir
    }

    fn resolve_references(&self, req: &SynthesisRequest) -> EngineResult<Vec<(String, Vec<Vec<i32>>)>> {
        let mut resolved = Vec::with_capacity(req.references.len());
        for r in &req.references {
            if let Some(ref codes) = r.codes {
                resolved.push((r.transcript.clone(), codes.clone()));
                continue;
            }
            if !r.cache_key.is_empty() {
                if let Ok(cache) = self.ref_code_cache.lock() {
                    if let Some(hit) = cache.get(&r.cache_key) {
                        resolved.push((r.transcript.clone(), hit.clone()));
                        continue;
                    }
                }
            }
            let pcm = r.pcm_44k.as_ref().ok_or_else(|| {
                EngineError::InvalidPrompt(format!(
                    "reference '{}' has neither pre-encoded codes nor pcm_44k",
                    r.cache_key
                ))
            })?;
            let codes = self.encode_reference_pcm(pcm)?;
            if !r.cache_key.is_empty() {
                if let Ok(mut cache) = self.ref_code_cache.lock() {
                    cache.insert(r.cache_key.clone(), codes.clone());
                }
            }
            resolved.push((r.transcript.clone(), codes));
        }
        Ok(resolved)
    }

    #[cfg(has_mlx_native)]
    fn run_chunk_batch(
        &self,
        references: &[(String, &[Vec<i32>])],
        history: &[(String, &[Vec<i32>])],
        chunk_text: &str,
        seeds: &[u64],
        req: &SynthesisRequest,
    ) -> EngineResult<Vec<SynthesisOutput>> {
        let encoded = self
            .prompt_builder
            .build_frames(references, history, chunk_text)?;
        let c_pkey = CString::new(encoded.prefix_key.as_bytes())
            .map_err(|e| EngineError::Inference(e.to_string()))?;
        let mut err_buf = vec![0u8; 1024];
        let mut raw = ffi::QuattsBatchResult {
            takes: std::ptr::null_mut(),
            num_takes: 0,
            prefix_cache_hit: 0,
            elapsed_sec: 0.0,
            peak_memory_gb: 0.0,
        };

        let rc = unsafe {
            ffi::quatts_drama3_synthesize_batch(
                self.handle,
                encoded.frames_flat.as_ptr(),
                encoded.num_rows,
                encoded.system_rows,
                c_pkey.as_ptr(),
                seeds.as_ptr(),
                seeds.len(),
                req.max_frames,
                req.temperature,
                req.top_p,
                req.top_k.map(|v| v as i32).unwrap_or(0),
                &mut raw,
                err_buf.as_mut_ptr() as *mut std::os::raw::c_char,
                err_buf.len(),
            )
        };
        if rc != 0 {
            let msg = unsafe {
                CStr::from_ptr(err_buf.as_ptr() as *const std::os::raw::c_char)
                    .to_string_lossy()
                    .into_owned()
            };
            return Err(EngineError::Inference(format!(
                "MLX Drama 3 synthesize failed: {msg}"
            )));
        }

        let mut outputs = Vec::with_capacity(raw.num_takes);
        unsafe {
            let slice = std::slice::from_raw_parts(raw.takes, raw.num_takes);
            let total_batch_dur: f64 = slice
                .iter()
                .map(|t| t.num_samples as f64 / DRAMA3_SAMPLE_RATE as f64)
                .sum();
            let effective_rtf = if total_batch_dur > 1e-6 {
                raw.elapsed_sec / total_batch_dur
            } else {
                0.0
            };
            for t in slice {
                let pcm_f32 = if !t.pcm_f32.is_null() && t.num_samples > 0 {
                    std::slice::from_raw_parts(t.pcm_f32, t.num_samples).to_vec()
                } else {
                    Vec::new()
                };
                let mut codes = vec![Vec::with_capacity(t.num_frames); DRAMA3_NUM_CODEBOOKS];
                if !t.codes_flat.is_null() && t.num_frames > 0 {
                    let flat =
                        std::slice::from_raw_parts(t.codes_flat, DRAMA3_NUM_CODEBOOKS * t.num_frames);
                    for cb in 0..DRAMA3_NUM_CODEBOOKS {
                        codes[cb].extend_from_slice(&flat[cb * t.num_frames..(cb + 1) * t.num_frames]);
                    }
                }
                let duration_sec = pcm_f32.len() as f64 / DRAMA3_SAMPLE_RATE as f64;
                outputs.push(SynthesisOutput {
                    pcm_f32,
                    sample_rate: DRAMA3_SAMPLE_RATE,
                    num_frames: t.num_frames,
                    codes,
                    duration_sec,
                    elapsed_sec: raw.elapsed_sec,
                    rtf: effective_rtf,
                    peak_memory_gb: raw.peak_memory_gb,
                    prefix_cache_hit: raw.prefix_cache_hit != 0,
                    seed: t.seed,
                });
            }
            ffi::quatts_drama3_free_batch(&mut raw);
        }
        Ok(outputs)
    }
}

impl DramaBackend for MlxNativeBackend {
    fn backend_kind(&self) -> BackendKind {
        BackendKind::MlxNative
    }

    fn hardware_report(&self) -> HardwareReport {
        self.report.clone()
    }

    fn encode_reference_pcm(&self, pcm_44k: &[f32]) -> EngineResult<Vec<Vec<i32>>> {
        #[cfg(has_mlx_native)]
        {
            if pcm_44k.is_empty() {
                return Err(EngineError::InvalidPrompt(
                    "reference pcm_44k is empty".into(),
                ));
            }
            let mut out_ptr: *mut i32 = std::ptr::null_mut();
            let mut out_frames: usize = 0;
            let mut err_buf = vec![0u8; 1024];
            let rc = unsafe {
                ffi::quatts_drama3_encode_audio(
                    self.handle,
                    pcm_44k.as_ptr(),
                    pcm_44k.len(),
                    &mut out_ptr,
                    &mut out_frames,
                    err_buf.as_mut_ptr() as *mut std::os::raw::c_char,
                    err_buf.len(),
                )
            };
            if rc != 0 {
                let msg = unsafe {
                    CStr::from_ptr(err_buf.as_ptr() as *const std::os::raw::c_char)
                        .to_string_lossy()
                        .into_owned()
                };
                return Err(EngineError::Inference(format!("DAC encode failed: {msg}")));
            }
            let mut codes = vec![Vec::with_capacity(out_frames); DRAMA3_NUM_CODEBOOKS];
            unsafe {
                let flat = std::slice::from_raw_parts(out_ptr, DRAMA3_NUM_CODEBOOKS * out_frames);
                for cb in 0..DRAMA3_NUM_CODEBOOKS {
                    codes[cb].extend_from_slice(&flat[cb * out_frames..(cb + 1) * out_frames]);
                }
                ffi::quatts_drama3_free_codes(out_ptr);
            }
            Ok(codes)
        }
        #[cfg(not(has_mlx_native))]
        {
            let _ = pcm_44k;
            Err(EngineError::BackendUnavailable("no native MLX".into()))
        }
    }

    fn synthesize(&self, req: &SynthesisRequest) -> EngineResult<SynthesisOutput> {
        let mut results = self.synthesize_best_of_n(req, &[req.seed])?;
        results
            .pop()
            .ok_or_else(|| EngineError::Inference("empty synthesis batch".into()))
    }

    fn synthesize_best_of_n(
        &self,
        req: &SynthesisRequest,
        seeds: &[u64],
    ) -> EngineResult<Vec<SynthesisOutput>> {
        if seeds.is_empty() {
            return Ok(Vec::new());
        }
        #[cfg(has_mlx_native)]
        {
            let resolved_refs = self.resolve_references(req)?;
            let ref_slices: Vec<(String, &[Vec<i32>])> = resolved_refs
                .iter()
                .map(|(t, c)| (t.clone(), c.as_slice()))
                .collect();

            let chunks = split_drama3_chunks(&req.text, CHUNK_BYTES);
            if chunks.is_empty() {
                return Err(EngineError::InvalidPrompt("text is empty".into()));
            }

            if chunks.len() == 1 {
                return self.run_chunk_batch(&ref_slices, &[], &chunks[0], seeds, req);
            }

            // Multi-chunk synthesis: chain chunk history per seed
            let mut results = Vec::with_capacity(seeds.len());
            for &seed in seeds {
                let mut combined_pcm = Vec::new();
                let mut combined_codes = vec![Vec::new(); DRAMA3_NUM_CODEBOOKS];
                let mut total_elapsed = 0.0;
                let mut peak_mem = 0.0f64;
                let mut any_hit = false;
                let mut pinned: Option<(String, Vec<Vec<i32>>)> = None;
                let mut latest: Option<(String, Vec<Vec<i32>>)> = None;

                for chunk in &chunks {
                    let mut hist: Vec<(String, &[Vec<i32>])> = Vec::new();
                    if let Some((ref t, ref c)) = pinned {
                        hist.push((t.clone(), c.as_slice()));
                    }
                    if let Some((ref t, ref c)) = latest {
                        hist.push((t.clone(), c.as_slice()));
                    }
                    let mut out = self.run_chunk_batch(&ref_slices, &hist, chunk, &[seed], req)?;
                    let seg = out.remove(0);
                    total_elapsed += seg.elapsed_sec;
                    peak_mem = peak_mem.max(seg.peak_memory_gb);
                    any_hit |= seg.prefix_cache_hit;
                    combined_pcm.extend_from_slice(&seg.pcm_f32);
                    for cb in 0..DRAMA3_NUM_CODEBOOKS {
                        combined_codes[cb].extend_from_slice(&seg.codes[cb]);
                    }
                    if seg.num_frames > 0 {
                        if pinned.is_none() {
                            pinned = Some((chunk.clone(), seg.codes));
                        } else {
                            latest = Some((chunk.clone(), seg.codes));
                        }
                    }
                }
                let total_frames = combined_codes[0].len();
                let duration_sec = combined_pcm.len() as f64 / DRAMA3_SAMPLE_RATE as f64;
                let rtf = if duration_sec > 1e-6 {
                    total_elapsed / duration_sec
                } else {
                    0.0
                };
                results.push(SynthesisOutput {
                    pcm_f32: combined_pcm,
                    sample_rate: DRAMA3_SAMPLE_RATE,
                    num_frames: total_frames,
                    codes: combined_codes,
                    duration_sec,
                    elapsed_sec: total_elapsed,
                    rtf,
                    peak_memory_gb: peak_mem,
                    prefix_cache_hit: any_hit,
                    seed,
                });
            }
            Ok(results)
        }
        #[cfg(not(has_mlx_native))]
        {
            let _ = (req, seeds);
            Err(EngineError::BackendUnavailable("no native MLX".into()))
        }
    }

    fn synthesize_multi_line(
        &self,
        reqs: &[SynthesisRequest],
    ) -> EngineResult<Vec<SynthesisOutput>> {
        if reqs.is_empty() {
            return Ok(Vec::new());
        }
        if reqs.len() == 1 {
            return Ok(vec![self.synthesize(&reqs[0])?]);
        }
        #[cfg(has_mlx_native)]
        {
            // Verify all requests fit in a single chunk and share the same prefix_key + sampling config
            let mut encoded_list = Vec::with_capacity(reqs.len());
            let mut shared_pkey: Option<String> = None;
            let base_temp = reqs[0].temperature;
            let base_top_p = reqs[0].top_p;
            let base_top_k = reqs[0].top_k;
            let mut max_frames = reqs[0].max_frames;
            let mut can_batch = true;

            for r in reqs {
                let chunks = split_drama3_chunks(&r.text, CHUNK_BYTES);
                if chunks.len() != 1
                    || (r.temperature - base_temp).abs() > 1e-4
                    || (r.top_p - base_top_p).abs() > 1e-4
                    || r.top_k != base_top_k
                {
                    can_batch = false;
                    break;
                }
                let resolved_refs = self.resolve_references(r)?;
                let ref_slices: Vec<(String, &[Vec<i32>])> = resolved_refs
                    .iter()
                    .map(|(t, c)| (t.clone(), c.as_slice()))
                    .collect();
                let enc = self.prompt_builder.build_frames(&ref_slices, &[], &chunks[0])?;
                match &shared_pkey {
                    None => shared_pkey = Some(enc.prefix_key.clone()),
                    Some(k) if k != &enc.prefix_key => {
                        can_batch = false;
                        break;
                    }
                    _ => {}
                }
                max_frames = max_frames.max(r.max_frames);
                encoded_list.push((enc, r.seed));
            }

            if !can_batch {
                let mut out = Vec::with_capacity(reqs.len());
                for r in reqs {
                    out.push(self.synthesize(r)?);
                }
                return Ok(out);
            }

            let pkey = shared_pkey.unwrap_or_default();
            let c_pkey = CString::new(pkey.as_bytes())
                .map_err(|e| EngineError::Inference(e.to_string()))?;
            let line_prompts: Vec<ffi::QuattsLinePrompt> = encoded_list
                .iter()
                .map(|(enc, seed)| ffi::QuattsLinePrompt {
                    frames_flat: enc.frames_flat.as_ptr(),
                    num_rows: enc.num_rows,
                    system_rows: enc.system_rows,
                    seed: *seed,
                })
                .collect();

            let mut err_buf = vec![0u8; 1024];
            let mut raw = ffi::QuattsBatchResult {
                takes: std::ptr::null_mut(),
                num_takes: 0,
                prefix_cache_hit: 0,
                elapsed_sec: 0.0,
                peak_memory_gb: 0.0,
            };

            let rc = unsafe {
                ffi::quatts_drama3_synthesize_multi_line(
                    self.handle,
                    line_prompts.as_ptr(),
                    line_prompts.len(),
                    c_pkey.as_ptr(),
                    max_frames,
                    base_temp,
                    base_top_p,
                    base_top_k.map(|v| v as i32).unwrap_or(0),
                    &mut raw,
                    err_buf.as_mut_ptr() as *mut std::os::raw::c_char,
                    err_buf.len(),
                )
            };
            if rc != 0 {
                let msg = unsafe {
                    CStr::from_ptr(err_buf.as_ptr() as *const std::os::raw::c_char)
                        .to_string_lossy()
                        .into_owned()
                };
                return Err(EngineError::Inference(format!(
                    "MLX Drama 3 multi-line synthesize failed: {msg}"
                )));
            }

            let mut outputs = Vec::with_capacity(raw.num_takes);
            unsafe {
                let slice = std::slice::from_raw_parts(raw.takes, raw.num_takes);
                let total_batch_dur: f64 = slice
                    .iter()
                    .map(|t| t.num_samples as f64 / DRAMA3_SAMPLE_RATE as f64)
                    .sum();
                let effective_rtf = if total_batch_dur > 1e-6 {
                    raw.elapsed_sec / total_batch_dur
                } else {
                    0.0
                };
                for t in slice {
                    let pcm_f32 = if !t.pcm_f32.is_null() && t.num_samples > 0 {
                        std::slice::from_raw_parts(t.pcm_f32, t.num_samples).to_vec()
                    } else {
                        Vec::new()
                    };
                    let mut codes = vec![Vec::with_capacity(t.num_frames); DRAMA3_NUM_CODEBOOKS];
                    if !t.codes_flat.is_null() && t.num_frames > 0 {
                        let flat = std::slice::from_raw_parts(
                            t.codes_flat,
                            DRAMA3_NUM_CODEBOOKS * t.num_frames,
                        );
                        for cb in 0..DRAMA3_NUM_CODEBOOKS {
                            codes[cb].extend_from_slice(
                                &flat[cb * t.num_frames..(cb + 1) * t.num_frames],
                            );
                        }
                    }
                    let duration_sec = pcm_f32.len() as f64 / DRAMA3_SAMPLE_RATE as f64;
                    outputs.push(SynthesisOutput {
                        pcm_f32,
                        sample_rate: DRAMA3_SAMPLE_RATE,
                        num_frames: t.num_frames,
                        codes,
                        duration_sec,
                        elapsed_sec: raw.elapsed_sec,
                        rtf: effective_rtf,
                        peak_memory_gb: raw.peak_memory_gb,
                        prefix_cache_hit: raw.prefix_cache_hit != 0,
                        seed: t.seed,
                    });
                }
                ffi::quatts_drama3_free_batch(&mut raw);
            }
            Ok(outputs)
        }
        #[cfg(not(has_mlx_native))]
        {
            let mut out = Vec::with_capacity(reqs.len());
            for r in reqs {
                out.push(self.synthesize(r)?);
            }
            Ok(out)
        }
    }

    fn clear_prefix_cache(&self) {
        if let Ok(mut c) = self.ref_code_cache.lock() {
            c.clear();
        }
        #[cfg(has_mlx_native)]
        unsafe {
            ffi::quatts_drama3_clear_prefix_cache(self.handle);
        }
    }

    fn memory_stats_gb(&self) -> (f64, f64) {
        #[cfg(has_mlx_native)]
        {
            let (mut active, mut peak) = (0.0, 0.0);
            unsafe { ffi::quatts_drama3_memory_stats(&mut active, &mut peak) };
            (active, peak)
        }
        #[cfg(not(has_mlx_native))]
        {
            (0.0, 0.0)
        }
    }
}
