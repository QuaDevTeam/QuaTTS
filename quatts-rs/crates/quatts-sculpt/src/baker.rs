//! 4-stage Reference-Free Voice Sculpting & `.qvoice` 3+5 Anchor Baker.
//!
//! 1. Text-to-Seed / Archetype mix audition candidates
//! 2. `<200ms` DSP vocal-tract modulation preview
//! 3. Neural Wash: feeds DSP-modulated clip through Drama 3 on a fresh neutral sentence
//!    to absorb pitch/formant shifts while stripping 100% of DSP artifacts
//! 4. 3+5 `.qvoice` Baking: Core Neutral Trio (`core_01..03`) + 5 Emotion Anchors
//!    (`emo_happy_tease`, `emo_cry_sad`, `emo_angry_shout`, `emo_whisper_close`, `emo_cold_serious`)
//!    + pre-encoded VQPart cache (`cache/drama3_v1_vq.bin`).

use crate::dsp::sculpt_preview_dsp;
use quatts_core::qvoice::{Drama3VqCache, QVoiceCard, VoiceCardMeta, VoiceSliders};
use quatts_engine::{
    DramaBackend, EngineResult, SynthesisOutput, SynthesisRequest, VoiceReference,
    DRAMA3_NUM_CODEBOOKS, DRAMA3_SAMPLE_RATE,
};
use std::collections::BTreeMap;
use std::path::Path;

pub const DEFAULT_ZH_CORE_SCRIPTS: [&str; 3] = [
    "今天的晚风很轻，我们顺着河岸慢慢走回去吧，顺便把明天的安排核对一下。",
    "刚才确认过记录了，时间线并没有出错，只是最后那段备注需要再核实一遍。",
    "不用急着下结论，先把眼前的线索理清楚，剩下的交给我来处理就好。",
];

pub const DEFAULT_JA_CORE_SCRIPTS: [&str; 3] = [
    "今夜の風は気持ちいいね。川沿いをゆっくり歩きながら、明日の予定を確認しよう。",
    "さっき記録を確認したけれど、時間軸に間違いはなかったよ。最後のメモだけもう一度見ておこう。",
    "焦って結論を出さなくても大丈夫。まずは目の前の手がかりを整理して、あとは私に任せて。",
];

pub const DEFAULT_ZH_EMOTION_SCRIPTS: [(&str, &str); 5] = [
    ("emo_happy_tease", "[playfully] [chuckles] 哎呀，你该不会真以为我没发现吧？早就猜到你会这么说了！"),
    ("emo_cry_sad", "[crying softly] [sobbing] 为什么……为什么连你也什么都不肯告诉我呢？"),
    ("emo_angry_shout", "[shouting] 够了！不要再拿这种借口敷衍我了，现在就把真相说出来！"),
    ("emo_whisper_close", "[whispers] 嘘……别出声，门外好像有人正往这边走过来。"),
    ("emo_cold_serious", "[coldly] 这件事到此为止。如果再越界一步，后果你自己承担。"),
];

pub const DEFAULT_JA_EMOTION_SCRIPTS: [(&str, &str); 5] = [
    ("emo_happy_tease", "[playfully] [chuckles] ふふっ、気づいてないと思った？そう言うだろうなって最初からわかってたよ。"),
    ("emo_cry_sad", "[crying softly] [sobbing] なんで……どうしてあなたまで、何も教えてくれないの……？"),
    ("emo_angry_shout", "[shouting] いい加減にして！そんな言い訳はもう聞きたくない、今すぐ本当のことを言って！"),
    ("emo_whisper_close", "[whispers] しっ……声を出さないで。廊下の向こうから誰か近づいてくる。"),
    ("emo_cold_serious", "[coldly] この話はここで終わり。これ以上踏み込むなら、相応の覚悟をしてもらう。"),
];

/// Stage 1: Generate reference-free Drama 3 seed candidates for casting.
pub fn generate_seed_candidates(
    backend: &dyn DramaBackend,
    audition_text: &str,
    seeds: &[u64],
) -> EngineResult<Vec<SynthesisOutput>> {
    let req = SynthesisRequest {
        text: audition_text.to_string(),
        references: Vec::new(),
        seed: seeds.first().copied().unwrap_or(42),
        temperature: 0.95,
        top_p: 0.90,
        top_k: None,
        max_frames: 240,
    };
    backend.synthesize_best_of_n(&req, seeds)
}

/// Stage 2: Interactive `<200ms` DSP vocal-tract preview.
pub fn preview_sculpt(pcm_44k: &[f32], sliders: &VoiceSliders) -> Vec<f32> {
    sculpt_preview_dsp(pcm_44k, DRAMA3_SAMPLE_RATE, sliders)
}

/// Stage 3: Neural Wash — runs DSP-sculpted audio as temporary Drama 3 reference on a fresh
/// phonetically balanced neutral line so Drama 3 absorbs the new pitch/formant geometry
/// while removing 100% of DSP artifacts.
pub fn neural_wash(
    backend: &dyn DramaBackend,
    dsp_pcm_44k: &[f32],
    dsp_transcript: &str,
    wash_text: &str,
    seed: u64,
) -> EngineResult<SynthesisOutput> {
    let codes = backend.encode_reference_pcm(dsp_pcm_44k)?;
    let req = SynthesisRequest {
        text: wash_text.to_string(),
        references: vec![VoiceReference {
            cache_key: format!("neural_wash_{seed}"),
            transcript: dsp_transcript.to_string(),
            codes: Some(codes),
            pcm_44k: None,
        }],
        seed,
        temperature: 0.85,
        top_p: 0.90,
        top_k: None,
        max_frames: 260,
    };
    backend.synthesize(&req)
}

/// Stage 4: Bake a complete `.qvoice` v2 character voice card (3 Core Neutral + 5 Emotion Anchors)
/// plus pre-encoded `drama3_v1_vq.bin` VQPart cache.
pub fn bake_qvoice_card(
    backend: &dyn DramaBackend,
    card_dir: &Path,
    meta: VoiceCardMeta,
    seed_pcm_44k: &[f32],
    seed_transcript: &str,
    bake_emotions: bool,
) -> EngineResult<QVoiceCard> {
    let lang = if meta.preferred_lang == "ja" {
        "ja"
    } else {
        "zh"
    };
    let core_scripts = if lang == "ja" {
        DEFAULT_JA_CORE_SCRIPTS
    } else {
        DEFAULT_ZH_CORE_SCRIPTS
    };
    let emo_scripts = if lang == "ja" {
        DEFAULT_JA_EMOTION_SCRIPTS
    } else {
        DEFAULT_ZH_EMOTION_SCRIPTS
    };

    // Apply DSP sliders + Neural Wash if sliders are non-default
    let dsp_pcm = preview_sculpt(seed_pcm_44k, &meta.sliders);
    let wash_out = neural_wash(backend, &dsp_pcm, seed_transcript, core_scripts[0], meta.seed)?;

    let mut card = QVoiceCard::create_or_open(card_dir.to_path_buf(), meta.clone())?;
    let mut vq_cache_map: BTreeMap<String, Vec<Vec<i32>>> = BTreeMap::new();

    // Anchor 1: core_01 (washed output)
    let core01_codes = backend.encode_reference_pcm(&wash_out.pcm_f32)?;
    card.write_anchor_audio(
        "core_01",
        core_scripts[0],
        lang,
        DRAMA3_SAMPLE_RATE,
        &wash_out.pcm_f32,
        Some(1.0),
    )?;
    vq_cache_map.insert("core_01".to_string(), core01_codes.clone());

    let mut core_refs = vec![VoiceReference {
        cache_key: format!("{}:core_01", card.meta.character_id),
        transcript: core_scripts[0].to_string(),
        codes: Some(core01_codes),
        pcm_44k: None,
    }];

    // Anchors 2 & 3: core_02, core_03 conditioned on preceding core anchors
    for (idx, &script) in core_scripts.iter().enumerate().skip(1) {
        let slot = format!("core_0{}", idx + 1);
        let out = backend.synthesize(&SynthesisRequest {
            text: script.to_string(),
            references: core_refs.clone(),
            seed: card.meta.seed.wrapping_add((idx as u64 + 1) * 17),
            temperature: 0.85,
            top_p: 0.90,
            top_k: None,
            max_frames: 260,
        })?;
        let codes = backend.encode_reference_pcm(&out.pcm_f32)?;
        card.write_anchor_audio(
            &slot,
            script,
            lang,
            DRAMA3_SAMPLE_RATE,
            &out.pcm_f32,
            None,
        )?;
        vq_cache_map.insert(slot.clone(), codes.clone());
        core_refs.push(VoiceReference {
            cache_key: format!("{}:{slot}", card.meta.character_id),
            transcript: script.to_string(),
            codes: Some(codes),
            pcm_44k: None,
        });
    }

    // Optional 5 Emotion Anchors conditioned on the full 3-anchor Core Trio
    if bake_emotions {
        for (idx, &(slot, script)) in emo_scripts.iter().enumerate() {
            let out = backend.synthesize(&SynthesisRequest {
                text: script.to_string(),
                references: core_refs.clone(),
                seed: card.meta.seed.wrapping_add(100 + idx as u64 * 31),
                temperature: 0.90,
                top_p: 0.90,
                top_k: None,
                max_frames: 260,
            })?;
            let codes = backend.encode_reference_pcm(&out.pcm_f32)?;
            card.write_anchor_audio(
                slot,
                script,
                lang,
                DRAMA3_SAMPLE_RATE,
                &out.pcm_f32,
                None,
            )?;
            vq_cache_map.insert(slot.to_string(), codes);
        }
    }

    card.save_vq_cache(&Drama3VqCache {
        model_tag: card.meta.base_model.clone(),
        num_codebooks: DRAMA3_NUM_CODEBOOKS,
        anchor_codes: vq_cache_map,
    })?;

    Ok(card)
}
