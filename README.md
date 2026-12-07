# QuaTTS

**QuaTTS** is the dedicated **Rust + Apple Silicon MLX / NVIDIA CUDA** visual novel voice-acting pipeline for [QuaEngine](https://github.com/QuaDevTeam/QuaEngine), built around **Fish Audio Drama 3** (Qwen3.5-MoE 40-layer backbone + 13-layer Temporal Audio Tower + 44.1 kHz Fish S1 DAC).

> **Built with Fish Audio** — See [`NOTICE`](./NOTICE) for Fish Audio Community License v1.0 attribution and compliance requirements.

---

## Key Capabilities

- **Native Apple Silicon MLX Engine (`quatts-engine`)**
  - Direct C++20/Metal integration with `libmlx` (zero Python runtime in production).
  - Load-time projection fusion (`in_proj_qkv+z`, `in_proj_b+a`, `q+k+v`, `switch_mlp gate+up`, `shared_expert gate+up`, `router+shared_gate`, and Tower `w1+w3`), inter-layer fused residual add + RMSNorm, native SIMD/chunked `mx::fast::gated_delta_update`, full-NLC Fish S1 DAC + fused DAC Transformer (`~85 ms` decode), and adaptive Metal wired-memory limits.
  - **Multi-Level Prefix Caching**: RAM LRU + persistent NVMe `.safetensors` disk KV/GDN prefix snapshots (`--prefix-cache-dir` / `QUATTS_PREFIX_CACHE_DIR`) + Re-Roll line-level prefix cache (`0.0 ms` prefill on repeated line re-rolls).
  - **Shared-Prefix Batch Best-of-N & Cross-Line Heterogeneous Batching**: parallel 4-take generation (`16.6 ms/step` / `4.15 ms/frame` AR on Apple M5 Max, `2.37s` wall clock for `16.90s` of 44.1 kHz speech, effective RTF `0.140`) and heterogeneous multi-line chapter batching (`synthesize_multi_line` / `/v1/chapter/batch-synth`, `17.35 ms/step`, `2.25s` for 4 distinct lines totaling `11.75s`).
  - **Automatic Hardware Dispatch (`HardwareProbe`)**: auto-detects Apple Silicon MLX vs NVIDIA CUDA (`--features cuda`) and selects optimal quantization, prefix cache capacity, and batch size.
- **Reference-Free Voice Sculpting (`quatts-sculpt`)**
  - 16 synthetic visual novel archetypes (ZH/JA) + `<200ms` pure-Rust 8-dimensional vocal-tract DSP modulation (pitch, formant/size, brightness, breathiness, age, warmth, speed, intensity) -> Drama 3 neural wash -> **`.qvoice` v2** character voice cards (3 core neutral + 5 emotion anchors with speaker centroid).
- **Game-Scale Stability, QC & Mastering (`quatts-qc`)**
  - Speaker timbre similarity verification (CAM++ 192-d ONNX via `ort` with spectral-cepstral fallback).
  - Short-burst anti-overacting & duration guard for `<=4`-character exclamations/outbursts.
  - Watermark-safe studio mastering: 44.1 kHz -> 48 kHz `rubato` sinc resampling, breath-preserving silence trim, ITU-R BS.1770-4 loudness normalization (`-18` / `-22` / `-15.5 LUFS`), `<= -1.0 dBTP` true-peak limiting, and direct [QuaAudio](https://github.com/QuaDevTeam/QuaAudio) `.qaa` / `.qaab` solid bank + `QAAR` stub packaging.
- **QuaScript & QVML Compiler (`quatts-core` + `quatts/`)**
  - Parses ZH/JA QVML markup (`<whisper>`, `<shout>`, `[gasp]`, ruby/pinyin readings, pauses) and extracts dialogue lines from QuaEngine `.qs` scenes with automatic expression-driven acting hints, `${scope.pick(...)}` branch expansion, and SHA-256 incremental content hashing.
  - SQLite take stack store supporting non-destructive multi-take re-rolls and pinning.
- **QuaEditor Voice Studio Daemon (`quatts-daemon`)**
  - Local HTTP + WebSocket JSON-RPC daemon with Bearer authentication, lazy model lifecycle, real-time `.qaa` audition streaming, single/Best-of-4 re-roll, Chapter Auto-Heal, and `.qaab` solid bank export for `@quajs/editor-voice-studio`.

---

## Repository Layout

```text
quatts/
├── LICENSE                 # Apache-2.0 license for QuaTTS code
├── NOTICE                  # Fish Audio Community License v1.0 attribution & rules
├── quatts-rs/              # Production Rust workspace
│   ├── Cargo.toml
│   ├── NOTICE
│   └── crates/
│       ├── quatts-core/    # QVML compiler, .qs extractor, .qvoice v2, SQLite take store, QuaAudio I/O
│       ├── quatts-engine/  # HardwareProbe, DramaBackend trait, native MLX C++/Metal engine, CUDA backend
│       ├── quatts-sculpt/  # Archetypes, <200ms vocal-tract DSP, 4-stage .qvoice v2 baker
│       ├── quatts-qc/      # Acoustic probes, short-burst guard, CAM++ ONNX lock, mastering & .qaab packing
│       ├── quatts-daemon/  # Local HTTP/WS service for QuaEditor Voice Studio
│       └── quatts-cli/     # Standalone CLI (probe, scan, synth, bake-voice, pack-bank)
└── quatts/                 # Reference Python QVML & .qs extractor module
```

---

## Building & Running

### Prerequisites

- **Rust** (`cargo`, `rustc`)
- **macOS (Apple Silicon MLX)**: MLX C++ headers and `libmlx.dylib` / `mlx.metallib` (auto-discovered from `QUATTS_MLX_LIB_DIR` + `QUATTS_MLX_INCLUDE_DIR`, a local `.venvs/mlx` environment with `mlx` installed, or Homebrew `/opt/homebrew`).
- **Windows / Linux (NVIDIA CUDA)**: build `quatts-engine` with `--features cuda`.
- **Model weights**: download `mlx-community/fish-audio-drama-3-4bit` (or set `--model-dir` / `HF_HOME`).

### Build & Test

```bash
cd quatts-rs
cargo test --workspace --release
cargo build --workspace --release

# Verify NVIDIA CUDA backend compilation gate:
cargo check -p quatts-engine --features cuda
```

### CLI Examples

```bash
# Inspect detected hardware backend (MLX vs CUDA) and execution profile
./target/release/quatts-cli probe

# Scan a QuaEngine scenes directory into a voice manifest
./target/release/quatts-cli scan ../QuaEngine/demo/src/game/scenes

# Synthesize a single line (set HF_HOME or pass --model-dir)
HF_HOME=/path/to/hf-cache ./target/release/quatts-cli synth \
  --text "谢谢你一直记得那个约定。" \
  --out output.wav

# Start the local QuaEditor Voice Studio daemon
HF_HOME=/path/to/hf-cache ./target/release/quatts-daemon \
  --project /path/to/your-vn-project \
  --port 19480
```

Set `QUATTS_PROFILE=1` to print per-stage timing breakdowns (`prefill`, `ar`, `ms/step`, `dac`, `total`) to `stderr`.

---

## License & Attribution

- **QuaTTS source code**: Licensed under the [Apache License 2.0](./LICENSE).
- **Fish Audio Drama 3 models**: Subject to the [Fish Audio Community License v1.0](https://huggingface.co/fishaudio/drama-3/blob/main/LICENSE). QuaTTS enforces a strict zero-distillation firewall, forbids watermark removal/stripping DSP, and preserves `"Built with Fish Audio"` attribution across CLI, daemon, editor UI, and exported `.qaab` game banks.
