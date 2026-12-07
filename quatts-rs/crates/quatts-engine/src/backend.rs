//! Unified `DramaBackend` trait and inference request/response contracts shared
//! across Apple Silicon MLX (`MlxNativeBackend`) and NVIDIA CUDA (`CudaNativeBackend`).

use crate::probe::{BackendKind, HardwareReport};
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const DRAMA3_SAMPLE_RATE: u32 = 44_100;
pub const DRAMA3_FRAME_LENGTH: usize = 2048; // hop 512 * 4 = 2048 samples/frame (~21.53 Hz)
pub const DRAMA3_NUM_CODEBOOKS: usize = 10;

#[derive(Debug, Error)]
pub enum EngineError {
    #[error("Model directory not found: {0}")]
    ModelNotFound(String),
    #[error("Backend unavailable: {0}")]
    BackendUnavailable(String),
    #[error("Prompt validation failed: {0}")]
    InvalidPrompt(String),
    #[error("Tokenizer error: {0}")]
    Tokenizer(String),
    #[error("Inference error: {0}")]
    Inference(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Core error: {0}")]
    Core(#[from] quatts_core::CoreError),
}

pub type EngineResult<T> = Result<T, EngineError>;

/// One reference anchor clip (either pre-encoded 10-codebook VQ codes or 44.1 kHz mono PCM).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoiceReference {
    /// Stable slot/hash identifier used to key the character KV-Prefix cache.
    pub cache_key: String,
    pub transcript: String,
    /// Optional pre-encoded `[10][frames]` codes (skips DAC encoding completely).
    pub codes: Option<Vec<Vec<i32>>>,
    /// Optional 44.1 kHz mono PCM used if `codes` is `None`.
    pub pcm_44k: Option<Vec<f32>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SynthesisRequest {
    /// Drama 3 inline-tagged text (e.g. from `quatts_core::qvml::compile_to_drama3_text`).
    pub text: String,
    /// Reference anchors (typically 3 anchors from `.qvoice`: `core_01..03` or `core_01..02 + emo_*`).
    pub references: Vec<VoiceReference>,
    /// Deterministic PRNG seed for reproducible takes.
    pub seed: u64,
    /// Sampling temperature (Drama 3 default: 0.90-1.0; tightened to 0.60-0.70 on short outbursts).
    pub temperature: f32,
    /// Nucleus sampling threshold (default: 0.90).
    pub top_p: f32,
    /// Optional main-token top-k cap (`None` keeps all semantic candidates + EOS).
    pub top_k: Option<usize>,
    /// Hard upper bound on generated frames (~21.53 frames/sec -> 215 frames ≈ 10s).
    pub max_frames: usize,
}

impl Default for SynthesisRequest {
    fn default() -> Self {
        Self {
            text: String::new(),
            references: Vec::new(),
            seed: 42,
            temperature: 0.90,
            top_p: 0.90,
            top_k: None,
            max_frames: 512,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SynthesisOutput {
    /// Raw 44.1 kHz mono PCM decoded by Fish S1 DAC.
    pub pcm_f32: Vec<f32>,
    pub sample_rate: u32,
    pub num_frames: usize,
    /// Generated `[10][num_frames]` DAC codes (can be reused for chaining or caching).
    pub codes: Vec<Vec<i32>>,
    pub duration_sec: f64,
    pub elapsed_sec: f64,
    /// Real-time factor (`elapsed_sec / duration_sec`; lower is faster, target `<= 0.30`).
    pub rtf: f64,
    pub peak_memory_gb: f64,
    pub prefix_cache_hit: bool,
    pub seed: u64,
}

/// Hardware-abstracted Fish Audio Drama 3 inference backend.
pub trait DramaBackend: Send + Sync {
    fn backend_kind(&self) -> BackendKind;

    fn hardware_report(&self) -> HardwareReport;

    /// Encode 44.1 kHz mono PCM into `[10][frames]` Fish S1 DAC codes.
    fn encode_reference_pcm(&self, pcm_44k: &[f32]) -> EngineResult<Vec<Vec<i32>>>;

    /// Synthesize a single take (reusing cached `.qvoice` KV/GatedDeltaNet prefix state when hit).
    fn synthesize(&self, req: &SynthesisRequest) -> EngineResult<SynthesisOutput>;

    /// Synthesize N takes in one shared-prefix batched pass (`Batch Best-of-N`).
    /// Prefills the reference prefix + target text ONCE, then decodes all `seeds.len()`
    /// trajectories in parallel.
    fn synthesize_best_of_n(
        &self,
        req: &SynthesisRequest,
        seeds: &[u64],
    ) -> EngineResult<Vec<SynthesisOutput>>;

    /// Synthesize multiple distinct dialogue lines sharing the same character `.qvoice`
    /// reference anchors in a single batched pass (heterogeneous cross-line batching).
    /// Backends that do not override this fall back cleanly to sequential `synthesize`.
    fn synthesize_multi_line(
        &self,
        reqs: &[SynthesisRequest],
    ) -> EngineResult<Vec<SynthesisOutput>> {
        let mut out = Vec::with_capacity(reqs.len());
        for req in reqs {
            out.push(self.synthesize(req)?);
        }
        Ok(out)
    }

    /// Evict cached voice prefix snapshots and reclaim accelerator cache memory.
    fn clear_prefix_cache(&self);

    /// Current active + peak accelerator memory in GB `(active_gb, peak_gb)`.
    fn memory_stats_gb(&self) -> (f64, f64);
}
