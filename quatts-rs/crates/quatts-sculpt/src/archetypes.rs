//! 16 anonymized synthetic visual novel voice archetypes (zero real voice actors).

use quatts_core::qvoice::VoiceSliders;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoiceArchetype {
    pub id: String,
    pub label_zh: String,
    pub label_en: String,
    pub category: String, // "female" | "male"
    pub persona_hint: String,
    pub sliders: VoiceSliders,
}

pub fn builtin_archetypes() -> Vec<VoiceArchetype> {
    vec![
        VoiceArchetype {
            id: "genki_bright_girl".into(),
            label_zh: "元气明亮少女".into(),
            label_en: "Bright Energetic Girl".into(),
            category: "female".into(),
            persona_hint: "bright energetic anime teenage girl, crisp articulation, lively cadence".into(),
            sliders: VoiceSliders { gender: -0.75, formant_age: -0.35, pitch_semitones: 1.5, brightness_db: 2.0, breathiness: 0.12, roughness: 0.0, cadence: 1.06, dramatic_tension: 0.05 },
        },
        VoiceArchetype {
            id: "sweet_loli".into(),
            label_zh: "软糯甜美萝莉".into(),
            label_en: "Sweet Youthful Girl".into(),
            category: "female".into(),
            persona_hint: "soft sweet petite young girl, light airy high voice".into(),
            sliders: VoiceSliders { gender: -0.90, formant_age: -0.70, pitch_semitones: 3.0, brightness_db: 1.5, breathiness: 0.22, roughness: 0.0, cadence: 1.02, dramatic_tension: 0.0 },
        },
        VoiceArchetype {
            id: "cool_ojousama".into(),
            label_zh: "清冷克制御姐".into(),
            label_en: "Cool Composed Lady".into(),
            category: "female".into(),
            persona_hint: "cool composed elegant young woman, restrained crisp delivery".into(),
            sliders: VoiceSliders { gender: -0.55, formant_age: 0.10, pitch_semitones: -0.8, brightness_db: 0.8, breathiness: 0.15, roughness: 0.05, cadence: 0.96, dramatic_tension: -0.08 },
        },
        VoiceArchetype {
            id: "warm_oneesan".into(),
            label_zh: "温柔知性大姐姐".into(),
            label_en: "Warm Gentle Onee-san".into(),
            category: "female".into(),
            persona_hint: "warm gentle caring older sister voice, smooth rounded tone".into(),
            sliders: VoiceSliders { gender: -0.50, formant_age: 0.25, pitch_semitones: -1.2, brightness_db: -1.2, breathiness: 0.28, roughness: 0.0, cadence: 0.94, dramatic_tension: -0.05 },
        },
        VoiceArchetype {
            id: "husky_tomboy".into(),
            label_zh: "微哑帅气中性少女".into(),
            label_en: "Husky Tomboy".into(),
            category: "female".into(),
            persona_hint: "slightly husky cool tomboyish girl, confident direct speech".into(),
            sliders: VoiceSliders { gender: -0.25, formant_age: 0.05, pitch_semitones: -1.8, brightness_db: 0.5, breathiness: 0.18, roughness: 0.30, cadence: 1.04, dramatic_tension: 0.04 },
        },
        VoiceArchetype {
            id: "ethereal_breathy".into(),
            label_zh: "空灵神秘气声少女".into(),
            label_en: "Ethereal Breathy Girl".into(),
            category: "female".into(),
            persona_hint: "ethereal delicate whispery mysterious girl, close-mic breathy air".into(),
            sliders: VoiceSliders { gender: -0.70, formant_age: -0.25, pitch_semitones: 0.8, brightness_db: 1.2, breathiness: 0.65, roughness: 0.05, cadence: 0.90, dramatic_tension: -0.10 },
        },
        VoiceArchetype {
            id: "mature_composed".into(),
            label_zh: "沉稳成熟女性".into(),
            label_en: "Mature Composed Woman".into(),
            category: "female".into(),
            persona_hint: "mature calm authoritative woman, clear chest resonance".into(),
            sliders: VoiceSliders { gender: -0.40, formant_age: 0.45, pitch_semitones: -2.2, brightness_db: -0.8, breathiness: 0.12, roughness: 0.08, cadence: 0.95, dramatic_tension: -0.06 },
        },
        VoiceArchetype {
            id: "playful_kouhai".into(),
            label_zh: "娇憨俏皮学妹".into(),
            label_en: "Playful Kouhai".into(),
            category: "female".into(),
            persona_hint: "teasing playful junior girl, expressive intonation".into(),
            sliders: VoiceSliders { gender: -0.80, formant_age: -0.40, pitch_semitones: 1.8, brightness_db: 1.6, breathiness: 0.20, roughness: 0.0, cadence: 1.05, dramatic_tension: 0.08 },
        },
        VoiceArchetype {
            id: "sunny_shonen".into(),
            label_zh: "清澈阳光少年".into(),
            label_en: "Sunny Shonen".into(),
            category: "male".into(),
            persona_hint: "clear bright earnest teenage boy, open resonance".into(),
            sliders: VoiceSliders { gender: 0.45, formant_age: -0.20, pitch_semitones: 0.8, brightness_db: 1.5, breathiness: 0.10, roughness: 0.05, cadence: 1.04, dramatic_tension: 0.05 },
        },
        VoiceArchetype {
            id: "rebel_husky_boy".into(),
            label_zh: "微哑叛逆少年".into(),
            label_en: "Husky Rebel Boy".into(),
            category: "male".into(),
            persona_hint: "slightly raspy defiant teenage boy, sharp delivery".into(),
            sliders: VoiceSliders { gender: 0.55, formant_age: -0.05, pitch_semitones: -0.5, brightness_db: 0.8, breathiness: 0.14, roughness: 0.35, cadence: 1.02, dramatic_tension: 0.08 },
        },
        VoiceArchetype {
            id: "gentle_youth".into(),
            label_zh: "温和儒雅青年".into(),
            label_en: "Gentle Young Man".into(),
            category: "male".into(),
            persona_hint: "gentle refined young man, warm soothing cadence".into(),
            sliders: VoiceSliders { gender: 0.65, formant_age: 0.10, pitch_semitones: -1.0, brightness_db: -0.8, breathiness: 0.22, roughness: 0.05, cadence: 0.96, dramatic_tension: -0.05 },
        },
        VoiceArchetype {
            id: "cold_baritone".into(),
            label_zh: "冷峻低沉青年".into(),
            label_en: "Cold Baritone".into(),
            category: "male".into(),
            persona_hint: "cold stoic low baritone man, crisp restrained tone".into(),
            sliders: VoiceSliders { gender: 0.80, formant_age: 0.30, pitch_semitones: -2.2, brightness_db: -1.0, breathiness: 0.10, roughness: 0.12, cadence: 0.94, dramatic_tension: -0.08 },
        },
        VoiceArchetype {
            id: "magnetic_uncle".into(),
            label_zh: "磁性沧桑大叔".into(),
            label_en: "Magnetic Mature Uncle".into(),
            category: "male".into(),
            persona_hint: "magnetic weathered mature man, rich deep chest voice".into(),
            sliders: VoiceSliders { gender: 0.90, formant_age: 0.55, pitch_semitones: -3.2, brightness_db: -1.8, breathiness: 0.15, roughness: 0.28, cadence: 0.92, dramatic_tension: -0.04 },
        },
        VoiceArchetype {
            id: "lazy_teasing_male".into(),
            label_zh: "玩世不恭慵懒男声".into(),
            label_en: "Lazy Teasing Male".into(),
            category: "male".into(),
            persona_hint: "laid-back ironic playful young man, relaxed drawl".into(),
            sliders: VoiceSliders { gender: 0.70, formant_age: 0.20, pitch_semitones: -1.5, brightness_db: -0.5, breathiness: 0.26, roughness: 0.18, cadence: 0.90, dramatic_tension: 0.02 },
        },
        VoiceArchetype {
            id: "deep_villain".into(),
            label_zh: "深沉反派低音".into(),
            label_en: "Deep Villain Bass".into(),
            category: "male".into(),
            persona_hint: "deep commanding menacing villain bass voice, dramatic gravity".into(),
            sliders: VoiceSliders { gender: 1.00, formant_age: 0.65, pitch_semitones: -4.0, brightness_db: -2.0, breathiness: 0.18, roughness: 0.32, cadence: 0.88, dramatic_tension: 0.06 },
        },
        VoiceArchetype {
            id: "warm_narrator".into(),
            label_zh: "温暖沉稳旁白".into(),
            label_en: "Warm Story Narrator".into(),
            category: "male".into(),
            persona_hint: "warm steady studio narrator, balanced clear timbre".into(),
            sliders: VoiceSliders { gender: 0.75, formant_age: 0.45, pitch_semitones: -2.0, brightness_db: -0.6, breathiness: 0.12, roughness: 0.08, cadence: 0.95, dramatic_tension: -0.10 },
        },
    ]
}

/// Blend 1..N archetypes proportionally into a unified `VoiceSliders` & persona prompt.
pub fn mix_archetypes(weights: &BTreeMap<String, f32>) -> (VoiceSliders, String) {
    let all = builtin_archetypes();
    let mut sum_w = 0.0f32;
    let mut acc = VoiceSliders {
        gender: 0.0,
        formant_age: 0.0,
        pitch_semitones: 0.0,
        brightness_db: 0.0,
        breathiness: 0.0,
        roughness: 0.0,
        cadence: 0.0,
        dramatic_tension: 0.0,
    };
    let mut hints = Vec::new();

    for (id, &w) in weights {
        if w <= 0.0 {
            continue;
        }
        if let Some(a) = all.iter().find(|x| &x.id == id) {
            sum_w += w;
            acc.gender += a.sliders.gender * w;
            acc.formant_age += a.sliders.formant_age * w;
            acc.pitch_semitones += a.sliders.pitch_semitones * w;
            acc.brightness_db += a.sliders.brightness_db * w;
            acc.breathiness += a.sliders.breathiness * w;
            acc.roughness += a.sliders.roughness * w;
            acc.cadence += a.sliders.cadence * w;
            acc.dramatic_tension += a.sliders.dramatic_tension * w;
            hints.push(a.persona_hint.clone());
        }
    }

    if sum_w <= 1e-6 {
        return (VoiceSliders::default(), String::new());
    }
    acc.gender /= sum_w;
    acc.formant_age /= sum_w;
    acc.pitch_semitones /= sum_w;
    acc.brightness_db /= sum_w;
    acc.breathiness /= sum_w;
    acc.roughness /= sum_w;
    acc.cadence /= sum_w;
    acc.dramatic_tension /= sum_w;
    (acc, hints.join("; "))
}
