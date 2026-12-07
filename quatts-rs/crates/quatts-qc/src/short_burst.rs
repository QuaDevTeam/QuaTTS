//! Short-Burst Anti-Overacting & Duration Circuit Breaker.
//!
//! Directly addresses the empirical M0.6 finding (`J08` `待って——っ！` scored 1★ on Drama 3
//! due to excessive dramatic exaggeration / stretched screaming):
//! - Automatically detects short utterances (`<= 4` CJK/Kana content chars)
//! - Tightens sampling temperature (`0.62..0.68`) & enforces hard frame cap (`max(1.8s, chars*0.45s)`)
//! - Post-synthesis red-cards takes that overrun duration, clip, or shriek excessively.

use crate::probes::AcousticMetrics;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShortBurstGuardParams {
    pub is_short_burst: bool,
    pub content_chars: usize,
    pub recommended_temperature: f32,
    pub max_duration_sec: f32,
    pub max_frames: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShortBurstVerdict {
    pub passed: bool,
    pub flags: Vec<String>,
}

/// Count spoken content characters (ignoring bracketed `[cues]`, punctuation, whitespace).
pub fn count_spoken_chars(text: &str) -> usize {
    let mut count = 0usize;
    let mut in_bracket = false;
    for ch in text.chars() {
        match ch {
            '[' | '<' => in_bracket = true,
            ']' | '>' => in_bracket = false,
            _ if in_bracket => {}
            c if c.is_alphanumeric()
                || ('\u{4e00}'..='\u{9fff}').contains(&c)
                || ('\u{3040}'..='\u{30ff}').contains(&c) =>
            {
                count += 1;
            }
            _ => {}
        }
    }
    count
}

/// Compute pre-generation sampling guardrails for any utterance (tightens short outbursts).
pub fn plan_short_burst_guard(text: &str, base_temperature: f32) -> ShortBurstGuardParams {
    let chars = count_spoken_chars(text);
    let is_short = chars > 0 && chars <= 4;
    if is_short {
        let max_dur = (chars as f32 * 0.45).max(1.8);
        let max_frames = (max_dur * 21.5332).ceil() as usize + 8;
        ShortBurstGuardParams {
            is_short_burst: true,
            content_chars: chars,
            recommended_temperature: base_temperature.min(0.65).max(0.58),
            max_duration_sec: max_dur,
            max_frames,
        }
    } else {
        let max_dur = (chars as f32 * 0.48 + 2.5).clamp(4.0, 22.0);
        let max_frames = (max_dur * 21.5332).ceil() as usize + 16;
        ShortBurstGuardParams {
            is_short_burst: false,
            content_chars: chars,
            recommended_temperature: base_temperature,
            max_duration_sec: max_dur,
            max_frames,
        }
    }
}

/// Post-synthesis anti-overacting & duration sanity check.
pub fn evaluate_short_burst(text: &str, metrics: &AcousticMetrics) -> ShortBurstVerdict {
    let guard = plan_short_burst_guard(text, 0.90);
    let mut flags = Vec::new();

    if metrics.duration_sec < 0.20 || metrics.rms_db < -48.0 {
        flags.push("silent_or_truncated".to_string());
    }
    if metrics.clip_ratio > 0.005 {
        flags.push("hard_clipping".to_string());
    }

    if guard.is_short_burst {
        let hard_cap = (guard.content_chars as f32 * 0.55).max(2.35);
        if metrics.duration_sec > hard_cap {
            flags.push(format!(
                "short_burst_overlong:{:.2}s>{:.2}s",
                metrics.duration_sec, hard_cap
            ));
        }
        if metrics.hf_shriek_ratio > 0.58 && metrics.rms_db > -14.0 {
            flags.push("short_burst_shriek_overacting".to_string());
        }
    } else if metrics.duration_sec > guard.max_duration_sec * 1.45 {
        flags.push(format!(
            "excessive_trailing_or_loop:{:.2}s",
            metrics.duration_sec
        ));
    }

    ShortBurstVerdict {
        passed: flags.is_empty(),
        flags,
    }
}
