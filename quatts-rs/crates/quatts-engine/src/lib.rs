//! QuaTTS Engine (Track 1): Automatic HardwareProbe (Apple Silicon MLX vs NVIDIA CUDA),
//! Drama 3 `reference-bracket-v1` prompt compiler, native MLX C++ Metal runtime with
//! `.qvoice` KV-Prefix snapshotting & shared-prefix Batch Best-of-N, and CUDA backend contract.

pub mod backend;
pub mod cuda_backend;
pub mod mlx_backend;
pub mod probe;
pub mod prompt;

pub use backend::{
    DramaBackend, EngineError, EngineResult, SynthesisOutput, SynthesisRequest, VoiceReference,
    DRAMA3_FRAME_LENGTH, DRAMA3_NUM_CODEBOOKS, DRAMA3_SAMPLE_RATE,
};
pub use cuda_backend::CudaNativeBackend;
pub use mlx_backend::MlxNativeBackend;
pub use probe::{BackendKind, ExecutionProfile, HardwareProbe, HardwareReport};
pub use prompt::{split_drama3_chunks, Drama3PromptBuilder, EncodedPromptFrames};

use std::path::Path;
use std::sync::Arc;

pub const DEFAULT_DRAMA3_REPO: &str = "mlx-community/fish-audio-drama-3-4bit";

/// Automatically probe hardware and instantiate the optimal `DramaBackend`.
pub fn load_auto_backend(model_dir_or_repo: Option<&str>) -> EngineResult<Arc<dyn DramaBackend>> {
    load_auto_backend_with_cache_dir(model_dir_or_repo, None)
}

pub fn load_auto_backend_with_cache_dir(
    model_dir_or_repo: Option<&str>,
    prefix_cache_dir: Option<&Path>,
) -> EngineResult<Arc<dyn DramaBackend>> {
    let report = HardwareProbe::detect();
    let repo = model_dir_or_repo.unwrap_or(DEFAULT_DRAMA3_REPO);
    let model_dir = HardwareProbe::resolve_cached_model_dir(repo)
        .ok_or_else(|| EngineError::ModelNotFound(repo.to_string()))?;

    load_backend_for_kind_with_cache_dir(report.profile.backend, &model_dir, prefix_cache_dir)
}

pub fn load_backend_for_kind(
    kind: BackendKind,
    model_dir: &Path,
) -> EngineResult<Arc<dyn DramaBackend>> {
    load_backend_for_kind_with_cache_dir(kind, model_dir, None)
}

pub fn load_backend_for_kind_with_cache_dir(
    kind: BackendKind,
    model_dir: &Path,
    prefix_cache_dir: Option<&Path>,
) -> EngineResult<Arc<dyn DramaBackend>> {
    match kind {
        BackendKind::MlxNative => Ok(Arc::new(MlxNativeBackend::load_with_prefix_cache_dir(
            model_dir,
            prefix_cache_dir,
        )?)),
        BackendKind::CudaNative => Ok(Arc::new(CudaNativeBackend::load(model_dir, false)?)),
        BackendKind::CudaHybrid => Ok(Arc::new(CudaNativeBackend::load(model_dir, true)?)),
        BackendKind::RemoteFallback => Err(EngineError::BackendUnavailable(
            "No local GPU/MLX accelerator with >= 12 GB memory; configure remote quatts-daemon URL"
                .to_string(),
        )),
    }
}
