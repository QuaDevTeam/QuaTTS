//! Live Apple Silicon M5 Max benchmark & parity test for `MlxNativeBackend` on
//! cached `mlx-community/fish-audio-drama-3-4bit`.
//!
//! Run with:
//! `cargo test --release -p quatts-engine --test live_mlx_bench -- --ignored --nocapture`

use quatts_engine::{
    load_auto_backend, HardwareProbe, SynthesisRequest, VoiceReference, DEFAULT_DRAMA3_REPO,
};

fn rms_db(pcm: &[f32]) -> f32 {
    if pcm.is_empty() {
        return -120.0;
    }
    let ms = pcm.iter().map(|&s| (s as f64) * (s as f64)).sum::<f64>() / pcm.len() as f64;
    (10.0 * ms.max(1e-12).log10()) as f32
}

#[test]
#[ignore]
fn bench_live_drama3_mlx_prefix_cache_and_best_of_n() {
    let hw = HardwareProbe::detect();
    println!("=== HardwareProbe ===");
    println!("  Badge  : {}", hw.status_badge);
    println!("  Notice : {}", hw.attribution);
    println!("  Profile: {:?}", hw.profile);

    let t_load = std::time::Instant::now();
    let backend = load_auto_backend(Some(DEFAULT_DRAMA3_REPO))
        .expect("cached mlx-community/fish-audio-drama-3-4bit must load");
    let (active0, peak0) = backend.memory_stats_gb();
    println!(
        "Loaded Drama 3 in {:.2}s | active={active0:.2} GB peak={peak0:.2} GB",
        t_load.elapsed().as_secs_f64()
    );

    // 1. Seed voice synthesis (reference-free)
    let seed_text = "今天的晚风真舒服，我们一起沿着河岸慢慢走吧。";
    let seed_out = backend
        .synthesize(&SynthesisRequest {
            text: seed_text.to_string(),
            references: vec![],
            seed: 42,
            temperature: 0.90,
            top_p: 0.90,
            top_k: None,
            max_frames: 240,
        })
        .expect("seed synthesis must succeed");
    let seed_rms = rms_db(&seed_out.pcm_f32);
    println!(
        "[Seed] dur={:.2}s frames={} elapsed={:.2}s RTF={:.3} rms={:.1}dB peak={:.2}GB",
        seed_out.duration_sec,
        seed_out.num_frames,
        seed_out.elapsed_sec,
        seed_out.rtf,
        seed_rms,
        seed_out.peak_memory_gb
    );
    assert!(seed_out.duration_sec > 0.5, "seed audio too short");
    assert!(seed_rms > -45.0, "seed audio unexpectedly silent: {seed_rms}");

    // 2. Encode seed audio via Fish S1 DAC and test Cold vs Hot `.qvoice` KV-Prefix Cache
    let ref_codes = backend
        .encode_reference_pcm(&seed_out.pcm_f32)
        .expect("DAC reference encode must succeed");
    println!("Encoded reference via FishS1DAC: {} frames", ref_codes[0].len());

    let vref = VoiceReference {
        cache_key: "bench_heroine_core01".to_string(),
        transcript: seed_text.to_string(),
        codes: Some(ref_codes),
        pcm_44k: None,
    };

    let cold_req = SynthesisRequest {
        text: "别担心，这次我会一直陪在你身边的。".to_string(),
        references: vec![vref.clone()],
        seed: 100,
        temperature: 0.90,
        top_p: 0.90,
        top_k: None,
        max_frames: 260,
    };
    let cold = backend.synthesize(&cold_req).expect("cold ref synth");
    println!(
        "[Ref Cold] hit={} dur={:.2}s elapsed={:.2}s RTF={:.3} rms={:.1}dB",
        cold.prefix_cache_hit,
        cold.duration_sec,
        cold.elapsed_sec,
        cold.rtf,
        rms_db(&cold.pcm_f32)
    );
    assert!(!cold.prefix_cache_hit);

    let hot_req = SynthesisRequest {
        text: "[softly] 谢谢你一直记得那个约定，明日{あした}もきっと晴れだよ。".to_string(),
        references: vec![vref.clone()],
        seed: 101,
        temperature: 0.90,
        top_p: 0.90,
        top_k: None,
        max_frames: 260,
    };
    let hot1 = backend.synthesize(&hot_req).expect("hot1 synth");
    println!(
        "[Ref Hot #1] hit={} dur={:.2}s elapsed={:.2}s RTF={:.3} rms={:.1}dB",
        hot1.prefix_cache_hit,
        hot1.duration_sec,
        hot1.elapsed_sec,
        hot1.rtf,
        rms_db(&hot1.pcm_f32)
    );
    assert!(hot1.prefix_cache_hit, "second call must hit KV-Prefix cache");

    let hot2 = backend
        .synthesize(&SynthesisRequest {
            text: "那么现在就出发吧，天快亮了。".to_string(),
            references: vec![vref.clone()],
            seed: 102,
            temperature: 0.90,
            top_p: 0.90,
            top_k: None,
            max_frames: 260,
        })
        .expect("hot2 synth");
    println!(
        "[Ref Hot #2] hit={} dur={:.2}s elapsed={:.2}s RTF={:.3} rms={:.1}dB",
        hot2.prefix_cache_hit,
        hot2.duration_sec,
        hot2.elapsed_sec,
        hot2.rtf,
        rms_db(&hot2.pcm_f32)
    );
    assert!(hot2.prefix_cache_hit);

    // 3. Shared-prefix Batch Best-of-4 benchmark
    let b4 = backend
        .synthesize_best_of_n(
            &SynthesisRequest {
                text: "[chuckles] 早就跟你说过啦，交给我准没错！".to_string(),
                references: vec![vref.clone()],
                seed: 200,
                temperature: 0.90,
                top_p: 0.90,
                top_k: None,
                max_frames: 240,
            },
            &[201, 202, 203, 204],
        )
        .expect("Batch Best-of-4 must succeed");
    assert_eq!(b4.len(), 4);
    let total_audio: f64 = b4.iter().map(|t| t.duration_sec).sum();
    let wall = b4[0].elapsed_sec;
    println!(
        "[Batch Best-of-4] hit={} wall={:.2}s total_audio={:.2}s eff_RTF={:.3} takes={:?}",
        b4[0].prefix_cache_hit,
        wall,
        total_audio,
        wall / total_audio.max(1e-6),
        b4.iter()
            .map(|t| format!("{:.2}s/{:.1}dB", t.duration_sec, rms_db(&t.pcm_f32)))
            .collect::<Vec<_>>()
    );
    assert!(b4[0].prefix_cache_hit);

    // 4. Memory leak check across repeated calls
    let (active_after, peak_after) = backend.memory_stats_gb();
    println!(
        "[Memory Hygiene] before_active={active0:.2}GB after_active={active_after:.2}GB peak={peak_after:.2}GB"
    );
    assert!(
        active_after < active0 + 4.0,
        "unexpected memory growth: {active0:.2} -> {active_after:.2} GB"
    );

    // Save one sample to OS temp dir for manual listening audit (NEVER into data/ or training/!)
    let out_wav = std::env::temp_dir().join("quatts_m2_mlx_native_test.wav");
    quatts_core::audio_io::write_wav_mono_pcm16(&out_wav, hot1.sample_rate, &hot1.pcm_f32).unwrap();
    println!("Wrote verification sample -> {}", out_wav.display());
}
