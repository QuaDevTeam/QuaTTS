//! QuaTTS Voice Sculpting Engine (Track 1):
//! 16 anonymized VN voice archetypes, `<200ms` pure-Rust 8-dim vocal-tract DSP modulation,
//! Drama 3 Neural Wash, and 3+5 `.qvoice` v2 anchor card baking.

pub mod archetypes;
pub mod baker;
pub mod dsp;

pub use archetypes::{builtin_archetypes, mix_archetypes, VoiceArchetype};
pub use baker::{
    bake_qvoice_card, generate_seed_candidates, neural_wash, preview_sculpt,
    DEFAULT_JA_CORE_SCRIPTS, DEFAULT_JA_EMOTION_SCRIPTS, DEFAULT_ZH_CORE_SCRIPTS,
    DEFAULT_ZH_EMOTION_SCRIPTS,
};
pub use dsp::sculpt_preview_dsp;
