//! Automatic hardware detection & MLX vs NVIDIA CUDA backend dispatch (`HardwareProbe`).

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::process::Command;
use sysinfo::System;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackendKind {
    /// macOS Apple Silicon native Metal MLX (`libmlx.dylib`, 4/8-bit in-place quantized MoE)
    MlxNative,
    /// Windows/Linux NVIDIA GPU >= 24 GB VRAM (FP8 / Q4_K_M full VRAM + Batch Best-of-N)
    CudaNative,
    /// Windows/Linux NVIDIA GPU 12..24 GB VRAM (GGUF Q4_K_M MoE layer offloading)
    CudaHybrid,
    /// No local accelerator with sufficient memory; delegates to LAN/cloud `quatts-daemon`
    RemoteFallback,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExecutionProfile {
    pub backend: BackendKind,
    pub recommended_quant: String,
    pub max_prefix_cache_voices: usize,
    pub max_best_of_n_batch: usize,
    pub aggressive_cache_clear: bool,
    pub target_rtf: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareReport {
    pub os: String,
    pub arch: String,
    pub device_name: String,
    pub total_memory_gb: f32,
    pub gpu_vram_gb: Option<f32>,
    pub mlx_native_compiled: bool,
    pub cuda_compiled: bool,
    pub profile: ExecutionProfile,
    pub status_badge: String,
    pub attribution: String,
}

pub struct HardwareProbe;

impl HardwareProbe {
    /// Detect host hardware (Apple Silicon unified memory / NVIDIA CUDA VRAM) and
    /// select the optimal Drama 3 execution profile without manual user configuration.
    /// Supports explicit override via `QUATTS_BACKEND=mlx|cuda|cuda_hybrid|remote`.
    pub fn detect() -> HardwareReport {
        let mut sys = System::new();
        sys.refresh_memory();
        let total_mem_gb = sys.total_memory() as f32 / (1024.0 * 1024.0 * 1024.0);
        let os = std::env::consts::OS.to_string();
        let arch = std::env::consts::ARCH.to_string();

        let mlx_native_compiled = cfg!(has_mlx_native);
        let cuda_compiled = cfg!(feature = "cuda");

        let (device_name, gpu_vram_gb) = if os == "macos" && arch == "aarch64" {
            let brand = Command::new("sysctl")
                .args(["-n", "machdep.cpu.brand_string"])
                .output()
                .ok()
                .and_then(|o| String::from_utf8(o.stdout).ok())
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "Apple Silicon".to_string());
            (brand, Some(total_mem_gb))
        } else if let Some((name, vram_gb)) = Self::probe_nvidia_smi() {
            (name, Some(vram_gb))
        } else {
            (format!("{os}/{arch} CPU"), None)
        };

        let mut profile = Self::select_profile(&os, &arch, total_mem_gb, gpu_vram_gb);

        // Optional explicit override via env var
        if let Ok(override_val) = std::env::var("QUATTS_BACKEND") {
            match override_val.to_ascii_lowercase().as_str() {
                "mlx" => profile.backend = BackendKind::MlxNative,
                "cuda" => profile.backend = BackendKind::CudaNative,
                "cuda_hybrid" => profile.backend = BackendKind::CudaHybrid,
                "remote" => profile.backend = BackendKind::RemoteFallback,
                _ => {}
            }
        }

        let status_badge = match profile.backend {
            BackendKind::MlxNative => format!("MLX · {device_name} ({total_mem_gb:.0} GB)"),
            BackendKind::CudaNative => format!(
                "CUDA · {device_name} ({:.0} GB)",
                gpu_vram_gb.unwrap_or(0.0)
            ),
            BackendKind::CudaHybrid => format!(
                "CUDA Hybrid · {device_name} ({:.0} GB)",
                gpu_vram_gb.unwrap_or(0.0)
            ),
            BackendKind::RemoteFallback => format!("Remote Worker ({device_name})"),
        };

        HardwareReport {
            os,
            arch,
            device_name,
            total_memory_gb: total_mem_gb,
            gpu_vram_gb,
            mlx_native_compiled,
            cuda_compiled,
            profile,
            status_badge,
            attribution: quatts_core::FISH_AUDIO_ATTRIBUTION.to_string(),
        }
    }

    fn select_profile(
        os: &str,
        arch: &str,
        total_mem_gb: f32,
        gpu_vram_gb: Option<f32>,
    ) -> ExecutionProfile {
        if os == "macos" && arch == "aarch64" {
            if total_mem_gb >= 46.0 {
                return ExecutionProfile {
                    backend: BackendKind::MlxNative,
                    recommended_quant: "drama-3-4bit-mlx (23.8 GB)".to_string(),
                    max_prefix_cache_voices: 6,
                    max_best_of_n_batch: 4,
                    aggressive_cache_clear: false,
                    target_rtf: 0.25,
                };
            } else if total_mem_gb >= 22.0 {
                return ExecutionProfile {
                    backend: BackendKind::MlxNative,
                    recommended_quant: "drama-3-4bit-mlx (low-mem)".to_string(),
                    max_prefix_cache_voices: 2,
                    max_best_of_n_batch: 2,
                    aggressive_cache_clear: true,
                    target_rtf: 0.45,
                };
            }
        }

        if let Some(vram) = gpu_vram_gb {
            if os != "macos" {
                if vram >= 23.0 {
                    return ExecutionProfile {
                        backend: BackendKind::CudaNative,
                        recommended_quant: "drama-3-fp8 / q4_k_m".to_string(),
                        max_prefix_cache_voices: 4,
                        max_best_of_n_batch: 4,
                        aggressive_cache_clear: false,
                        target_rtf: 0.20,
                    };
                } else if vram >= 11.5 {
                    return ExecutionProfile {
                        backend: BackendKind::CudaHybrid,
                        recommended_quant: "drama-3-gguf-q4_k_m (MoE offload)".to_string(),
                        max_prefix_cache_voices: 2,
                        max_best_of_n_batch: 1,
                        aggressive_cache_clear: true,
                        target_rtf: 0.90,
                    };
                }
            }
        }

        ExecutionProfile {
            backend: BackendKind::RemoteFallback,
            recommended_quant: "remote-worker".to_string(),
            max_prefix_cache_voices: 0,
            max_best_of_n_batch: 1,
            aggressive_cache_clear: true,
            target_rtf: 1.0,
        }
    }

    fn probe_nvidia_smi() -> Option<(String, f32)> {
        let out = Command::new("nvidia-smi")
            .args([
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ])
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let stdout = String::from_utf8(out.stdout).ok()?;
        let line = stdout.lines().next()?.trim();
        let mut parts = line.split(',');
        let name = parts.next()?.trim().to_string();
        let vram_mib: f32 = parts.next()?.trim().parse().ok()?;
        Some((name, vram_mib / 1024.0))
    }

    /// Resolve a cached HuggingFace model directory (respecting `QUATTS_DRAMA3_DIR`,
    /// `HF_HOME`, `XDG_CACHE_HOME`, and `~/.cache/huggingface/hub`).
    pub fn resolve_cached_model_dir(repo_id: &str) -> Option<PathBuf> {
        if let Ok(explicit) = std::env::var("QUATTS_DRAMA3_DIR") {
            let p = PathBuf::from(explicit);
            if p.join("config.json").exists() {
                return Some(p);
            }
        }
        let direct = Path::new(repo_id);
        if direct.join("config.json").exists() {
            return Some(direct.to_path_buf());
        }

        let cache_slug = format!("models--{}", repo_id.replace('/', "--"));
        let mut roots: Vec<PathBuf> = Vec::new();
        if let Ok(hf_home) = std::env::var("HF_HOME") {
            roots.push(PathBuf::from(hf_home).join("hub"));
        }
        if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
            roots.push(PathBuf::from(xdg).join("huggingface/hub"));
        }
        if let Some(home) = dirs::home_dir() {
            roots.push(home.join(".cache/huggingface/hub"));
        }

        for hub in roots {
            let repo_dir = hub.join(&cache_slug);
            let ref_main = repo_dir.join("refs/main");
            if let Ok(rev) = std::fs::read_to_string(&ref_main) {
                let snap = repo_dir.join("snapshots").join(rev.trim());
                if snap.join("config.json").exists() {
                    return Some(snap);
                }
            }
            if let Ok(entries) = std::fs::read_dir(repo_dir.join("snapshots")) {
                for entry in entries.flatten() {
                    if entry.path().join("config.json").exists() {
                        return Some(entry.path());
                    }
                }
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hardware_probe_detects_host() {
        let report = HardwareProbe::detect();
        assert!(!report.device_name.is_empty());
        assert_eq!(report.attribution, "Built with Fish Audio");
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            assert_eq!(report.profile.backend, BackendKind::MlxNative);
            assert!(report.total_memory_gb > 16.0);
        }
    }

    #[test]
    fn profile_routing_rules_cover_cuda_and_fallback() {
        let rtx4090 = HardwareProbe::select_profile("linux", "x86_64", 64.0, Some(24.0));
        assert_eq!(rtx4090.backend, BackendKind::CudaNative);
        assert_eq!(rtx4090.max_best_of_n_batch, 4);

        let rtx4080 = HardwareProbe::select_profile("windows", "x86_64", 32.0, Some(16.0));
        assert_eq!(rtx4080.backend, BackendKind::CudaHybrid);

        let cpu_only = HardwareProbe::select_profile("linux", "x86_64", 16.0, None);
        assert_eq!(cpu_only.backend, BackendKind::RemoteFallback);
    }
}
