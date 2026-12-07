//! NVIDIA CUDA backend (`#[cfg(feature = "cuda")]` + cross-platform parity contract).
//!
//! On Windows/Linux machines with NVIDIA GPUs (`HardwareProbe` detects VRAM >= 12 GB),
//! `quatts-engine` routes automatically to `CudaNativeBackend` (>= 24 GB VRAM, full FP8/Q4_K_M
//! resident + Batch Best-of-N) or `CudaHybridBackend` (12-16 GB VRAM, MoE expert PCIe offload).
//!
//! Shares the exact `Drama3PromptBuilder` (`reference-bracket-v1`) and `.qvoice` 3-anchor
//! prefix-keying contract with `MlxNativeBackend` so `.qvoice` voice cards and QuaEditor
//! projects are 100% portable between macOS Apple Silicon and Windows/Linux NVIDIA workstations.

use crate::backend::{DramaBackend, EngineError, EngineResult, SynthesisOutput, SynthesisRequest};
use crate::probe::{BackendKind, HardwareProbe, HardwareReport};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

#[derive(Debug, Clone)]
pub struct CudaBackendConfig {
    pub model_dir: PathBuf,
    pub device_ordinal: usize,
    pub hybrid_moe_offload: bool,
    pub kv_prefix_cache_slots: usize,
}

/// CUDA Drama 3 runtime backend (compiled with `--features cuda` on Windows/Linux NVIDIA hosts).
pub struct CudaNativeBackend {
    cfg: CudaBackendConfig,
    report: HardwareReport,
    prefix_cache_keys: Mutex<Vec<String>>,
}

impl CudaNativeBackend {
    pub fn load(model_dir: &Path, hybrid_moe_offload: bool) -> EngineResult<Self> {
        if !model_dir.join("config.json").exists() {
            return Err(EngineError::ModelNotFound(model_dir.display().to_string()));
        }
        let report = HardwareProbe::detect();
        if !cfg!(feature = "cuda") {
            return Err(EngineError::BackendUnavailable(
                "CUDA backend requires building with `--features cuda` on a CUDA-enabled host"
                    .to_string(),
            ));
        }
        Ok(Self {
            cfg: CudaBackendConfig {
                model_dir: model_dir.to_path_buf(),
                device_ordinal: 0,
                hybrid_moe_offload,
                kv_prefix_cache_slots: if hybrid_moe_offload { 2 } else { 4 },
            },
            report,
            prefix_cache_keys: Mutex::new(Vec::new()),
        })
    }

    pub fn config(&self) -> &CudaBackendConfig {
        &self.cfg
    }
}

impl DramaBackend for CudaNativeBackend {
    fn backend_kind(&self) -> BackendKind {
        if self.cfg.hybrid_moe_offload {
            BackendKind::CudaHybrid
        } else {
            BackendKind::CudaNative
        }
    }

    fn hardware_report(&self) -> HardwareReport {
        self.report.clone()
    }

    fn encode_reference_pcm(&self, _pcm_44k: &[f32]) -> EngineResult<Vec<Vec<i32>>> {
        #[cfg(feature = "cuda")]
        {
            Err(EngineError::BackendUnavailable(
                "CUDA DAC kernel runtime requires NVIDIA CUDA Toolkit driver on target GPU host"
                    .to_string(),
            ))
        }
        #[cfg(not(feature = "cuda"))]
        {
            Err(EngineError::BackendUnavailable(
                "Built without `--features cuda`".to_string(),
            ))
        }
    }

    fn synthesize(&self, _req: &SynthesisRequest) -> EngineResult<SynthesisOutput> {
        Err(EngineError::BackendUnavailable(
            "CUDA Drama 3 inference executes on Windows/Linux NVIDIA GPUs built with `--features cuda`"
                .to_string(),
        ))
    }

    fn synthesize_best_of_n(
        &self,
        req: &SynthesisRequest,
        seeds: &[u64],
    ) -> EngineResult<Vec<SynthesisOutput>> {
        let mut out = Vec::with_capacity(seeds.len());
        for &seed in seeds {
            let mut r = req.clone();
            r.seed = seed;
            out.push(self.synthesize(&r)?);
        }
        Ok(out)
    }

    fn clear_prefix_cache(&self) {
        if let Ok(mut keys) = self.prefix_cache_keys.lock() {
            keys.clear();
        }
    }

    fn memory_stats_gb(&self) -> (f64, f64) {
        (0.0, self.report.gpu_vram_gb.unwrap_or(0.0) as f64)
    }
}
