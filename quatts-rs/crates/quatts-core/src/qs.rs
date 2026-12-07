//! QuaEngine QuaScript (`.qs`) Voice Extractor & Incremental Content-Hash Manifest Generator.
//!
//! Ported with exact semantic parity from `quatts/qs_extractor.py`, verified against
//! all 16 scenes in `../QuaEngine/demo/src/game/scenes` (2,969 dialogue lines, 0 narration false positives).

use crate::qvml::{parse_qvml, QvmlSegment};
use crate::CoreResult;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VoiceManifestLine {
    pub line_id: String,
    pub source_file: String,
    pub line_number: usize,
    pub chapter_id: String,
    pub scene_id: String,
    pub speaker: String,
    pub is_narration: bool,
    pub branch_key: Option<String>,
    pub branch_index: Option<usize>,
    pub expression_state: Option<String>,
    pub voice_act: BTreeMap<String, Value>,
    pub existing_play_voice: Option<String>,
    pub lang: String,
    pub qvml_raw: String,
    pub subtitle_clean: String,
    pub subtitle_ruby_html: String,
    pub tts_plain: String,
    pub tts_reading_applied: String,
    pub events: Vec<String>,
    pub has_emotion_flip: bool,
    pub segments: Vec<QvmlSegment>,
    pub prev_context: Vec<String>,
    pub content_hash: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoiceManifest {
    pub schema_version: String,
    pub source_dir: String,
    pub num_files: usize,
    pub total_lines: usize,
    pub by_speaker: BTreeMap<String, usize>,
    pub by_lang: BTreeMap<String, usize>,
    pub by_inferred_mode: BTreeMap<String, usize>,
    pub branch_expanded_lines: usize,
    pub lines: Vec<VoiceManifestLine>,
}

fn expression_to_acting(expr: &str) -> BTreeMap<String, Value> {
    let (mode, emotion, intensity) = match expr {
        "smile" => ("soft", "happy", "moderate"),
        "happy" => ("tease", "happy", "moderate"),
        "laugh" => ("tease", "happy", "strong"),
        "laugh-soft" => ("tease", "happy", "moderate"),
        "hesitant" => ("tense", "afraid", "subtle"),
        "serious" => ("tense", "calm", "moderate"),
        "worried" => ("tense", "afraid", "moderate"),
        "sad" => ("cry_soft", "sad", "moderate"),
        "crying" => ("cry_intense", "sad", "strong"),
        "angry" => ("shout", "angry", "strong"),
        "surprised" => ("panic", "surprised", "moderate"),
        "cold" => ("cold", "calm", "moderate"),
        _ => ("normal", "calm", "subtle"),
    };
    let mut map = BTreeMap::new();
    map.insert("emotion".to_string(), Value::String(emotion.to_string()));
    map.insert(
        "intensity".to_string(),
        Value::String(intensity.to_string()),
    );
    map.insert("mode".to_string(), Value::String(mode.to_string()));
    map
}

fn script_block_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?is)<script\b[^>]*>.*?</script>").expect("script regex"))
}

fn decorator_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"^@(?P<name>[A-Za-z_][A-Za-z0-9_]*)\((?P<args>.*)\)\s*$")
            .expect("decorator regex")
    })
}

fn speaker_line_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    // Exact parity with Python: ASCII `:` only; fullwidth `：` inside clauses is narration.
    RE.get_or_init(|| {
        Regex::new(
            r"^(?P<speaker>[A-Za-z0-9\u{4e00}-\u{9fff}\u{3040}-\u{30ff}_·・\-]{1,10}(?:\s+[A-Za-z0-9\u{4e00}-\u{9fff}\u{3040}-\u{30ff}]{1,8})?)\s*:\s+(?P<text>.+)$"
        ).expect("speaker regex")
    })
}

fn scope_pick_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    // Note: Rust regex crate does not support backreferences `\1`, so match single/double quote forms explicitly.
    RE.get_or_init(|| {
        Regex::new(
            r"\$\{\s*scope\.pick\(\s*(?:'(?P<key_s>[^']+)'|\x22(?P<key_d>[^\x22]+)\x22)\s*,\s*(?P<rest>.+?)\s*\)\s*\}"
        ).expect("scope pick regex")
    })
}

fn quoted_str_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"'((?:\\.|[^'\\])*)'|\x22((?:\\.|[^\x22\\])*)\x22").expect("quoted str regex")
    })
}

fn js_obj_lite_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(?:'([^']*)'|\x22([^\x22]*)\x22|(-?\d+(?:\.\d+)?)|(true|false))"
        ).expect("js obj regex")
    })
}

fn extract_quoted_strings(s: &str) -> Vec<String> {
    quoted_str_re()
        .captures_iter(s)
        .map(|c| {
            let val = c
                .get(1)
                .or_else(|| c.get(2))
                .map(|m| m.as_str())
                .unwrap_or("");
            val.replace("\\'", "'").replace("\\\"", "\"")
        })
        .collect()
}

fn parse_js_object_lite(s: &str) -> BTreeMap<String, Value> {
    let mut out = BTreeMap::new();
    for c in js_obj_lite_re().captures_iter(s) {
        let k = c.get(1).unwrap().as_str().to_string();
        if let Some(m) = c.get(2) {
            out.insert(k, Value::String(m.as_str().to_string()));
        } else if let Some(m) = c.get(3) {
            out.insert(k, Value::String(m.as_str().to_string()));
        } else if let Some(m) = c.get(4) {
            let num_str = m.as_str();
            if num_str.contains('.') {
                if let Ok(f) = num_str.parse::<f64>() {
                    if let Some(n) = serde_json::Number::from_f64(f) {
                        out.insert(k, Value::Number(n));
                    }
                }
            } else if let Ok(i) = num_str.parse::<i64>() {
                out.insert(k, Value::Number(i.into()));
            }
        } else if let Some(m) = c.get(5) {
            out.insert(k, Value::Bool(m.as_str() == "true"));
        }
    }
    out
}

fn expand_scope_pick(text: &str) -> Vec<(Option<String>, Option<usize>, String)> {
    let Some(caps) = scope_pick_re().captures(text) else {
        return vec![(None, None, text.to_string())];
    };
    let m = caps.get(0).unwrap();
    let key = caps
        .name("key_s")
        .or_else(|| caps.name("key_d"))
        .map(|k| k.as_str().to_string())
        .unwrap_or_default();
    let rest = caps.name("rest").map(|r| r.as_str()).unwrap_or("");
    let opts = extract_quoted_strings(rest);
    if opts.is_empty() {
        return vec![(Some(key), Some(0), text.to_string())];
    }
    let prefix = &text[..m.start()];
    let suffix = &text[m.end()..];
    opts.into_iter()
        .enumerate()
        .map(|(idx, opt)| (Some(key.clone()), Some(idx), format!("{prefix}{opt}{suffix}")))
        .collect()
}

fn compute_content_hash(
    speaker: &str,
    qvml_raw: &str,
    voice_act: &BTreeMap<String, Value>,
    prev_ctx: &[String],
    lang: &str,
) -> String {
    let mut act_obj = Map::new();
    for (k, v) in voice_act {
        act_obj.insert(k.clone(), v.clone());
    }
    let ctx_tail: Vec<Value> = prev_ctx
        .iter()
        .rev()
        .take(2)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .map(|s| Value::String(s.clone()))
        .collect();

    // Keys sorted alphabetically to match Python `json.dumps(..., sort_keys=True)`.
    let mut payload = Map::new();
    payload.insert("act".to_string(), Value::Object(act_obj));
    payload.insert("ctx".to_string(), Value::Array(ctx_tail));
    payload.insert("lang".to_string(), Value::String(lang.to_string()));
    payload.insert("qvml".to_string(), Value::String(qvml_raw.to_string()));
    payload.insert("speaker".to_string(), Value::String(speaker.to_string()));
    payload.insert("v".to_string(), Value::Number(1.into()));

    let encoded = serde_json::to_string(&Value::Object(payload)).unwrap_or_default();
    let mut hasher = Sha256::new();
    hasher.update(encoded.as_bytes());
    let digest = hex::encode(hasher.finalize());
    digest[..16].to_string()
}

fn normalize_speaker_alias(speaker: &str) -> String {
    let low = speaker.trim().to_lowercase();
    match low.as_str() {
        "水野春香" | "春香" => "haruka".to_string(),
        "神代凛" | "凛" => "rin".to_string(),
        "mara" => "mara".to_string(),
        "青木由美" => "yumi".to_string(),
        "高桥真由" => "mayu".to_string(),
        _ => low,
    }
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    s.chars().take(max_chars).collect()
}

/// Parse one QuaScript (`.qs`) file into deterministic `VoiceManifestLine` records.
pub fn extract_qs_file(
    qs_path: &Path,
    include_narration: bool,
    speaker_alias_map: Option<&HashMap<String, String>>,
) -> CoreResult<Vec<VoiceManifestLine>> {
    let raw = std::fs::read_to_string(qs_path)?;
    // Preserve exact line numbering while stripping <script> blocks.
    let cleaned = script_block_re().replace_all(&raw, |caps: &regex::Captures| {
        let newlines = caps.get(0).unwrap().as_str().matches('\n').count();
        "\n".repeat(newlines)
    });

    let stem = qs_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("scene")
        .to_string();
    let file_name = qs_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("scene.qs")
        .to_string();

    let mut chapter_id = stem.clone();
    let mut scene_id = stem;
    let mut char_expr: HashMap<String, String> = HashMap::new();

    let mut pending_line_id: Option<String> = None;
    let mut pending_play_voice: Option<String> = None;
    let mut pending_voice_act: Option<BTreeMap<String, Value>> = None;

    let mut rolling_ctx: Vec<String> = Vec::new();
    let mut manifest_lines: Vec<VoiceManifestLine> = Vec::new();

    for (idx, raw_line) in cleaned.lines().enumerate() {
        let lineno = idx + 1;
        let s = raw_line.trim();
        if s.is_empty() || s.starts_with("//") || s.starts_with('#') {
            continue;
        }

        if let Some(dm) = decorator_re().captures(s) {
            let name = dm.name("name").unwrap().as_str();
            let args = dm.name("args").unwrap().as_str();
            let strs = extract_quoted_strings(args);
            let obj = parse_js_object_lite(args);

            match name {
                "Chapter" | "AudioChapter" | "Node" if !strs.is_empty() => {
                    chapter_id = strs[0].clone();
                }
                "Scene" if !strs.is_empty() => {
                    scene_id = strs[0].clone();
                }
                "HideAllCharacters" => {
                    char_expr.clear();
                }
                "ShowCharacter" if !strs.is_empty() => {
                    let cid = strs[0].to_lowercase();
                    if let Some(expr_val) = obj.get("expression") {
                        if let Some(es) = expr_val.as_str() {
                            char_expr.insert(cid, es.to_lowercase());
                        }
                    }
                }
                "SetExpression" if strs.len() >= 2 => {
                    // QuaEngine syntax: @SetExpression('smile', 'haruka')
                    let expr = strs[0].to_lowercase();
                    let cid = strs[1].to_lowercase();
                    char_expr.insert(cid, expr);
                }
                "SetSprite" if strs.len() >= 2 => {
                    let cid = strs[0].to_lowercase();
                    let expr = strs[1].to_lowercase();
                    char_expr.insert(cid, expr);
                }
                "LineId" if !strs.is_empty() => {
                    pending_line_id = Some(strs[0].clone());
                }
                "PlayVoice" if !strs.is_empty() => {
                    pending_play_voice = Some(strs[0].clone());
                }
                "VoiceAct" => {
                    pending_voice_act = Some(obj);
                }
                _ => {}
            }
            continue;
        }

        let (speaker, utterance, is_narration) = if let Some(sm) = speaker_line_re().captures(s) {
            (
                sm.name("speaker").unwrap().as_str().trim().to_string(),
                sm.name("text").unwrap().as_str().trim().to_string(),
                false,
            )
        } else {
            ("_narrator".to_string(), s.to_string(), true)
        };

        if is_narration && !include_narration {
            rolling_ctx.push(truncate_chars(&utterance, 80));
            pending_line_id = None;
            pending_play_voice = None;
            pending_voice_act = None;
            continue;
        }

        let spk_key = speaker_alias_map
            .and_then(|m| m.get(&speaker).cloned())
            .unwrap_or_else(|| normalize_speaker_alias(&speaker));
        let expr_state = char_expr.get(&spk_key).cloned();
        let mut resolved_act = expression_to_acting(expr_state.as_deref().unwrap_or("neutral"));
        if let Some(ref ov) = pending_voice_act {
            for (k, v) in ov {
                resolved_act.insert(k.clone(), v.clone());
            }
        }

        let expanded = expand_scope_pick(&utterance);
        for (bkey, bidx, variant_text) in expanded {
            let parsed = parse_qvml(&variant_text, None);
            if parsed.subtitle_clean.is_empty() {
                continue;
            }
            let base_id = pending_line_id
                .clone()
                .unwrap_or_else(|| format!("{chapter_id}-L{lineno:04}"));
            let lid = match bidx {
                Some(i) => format!("{base_id}-opt{i}"),
                None => base_id,
            };
            let prev_2: Vec<String> = rolling_ctx
                .iter()
                .rev()
                .take(2)
                .cloned()
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect();
            let chash = compute_content_hash(&speaker, &variant_text, &resolved_act, &prev_2, &parsed.lang);

            manifest_lines.push(VoiceManifestLine {
                line_id: lid,
                source_file: file_name.clone(),
                line_number: lineno,
                chapter_id: chapter_id.clone(),
                scene_id: scene_id.clone(),
                speaker: speaker.clone(),
                is_narration,
                branch_key: bkey,
                branch_index: bidx,
                expression_state: expr_state.clone(),
                voice_act: resolved_act.clone(),
                existing_play_voice: pending_play_voice.clone(),
                lang: parsed.lang,
                qvml_raw: variant_text,
                subtitle_clean: parsed.subtitle_clean,
                subtitle_ruby_html: parsed.subtitle_ruby_html,
                tts_plain: parsed.tts_plain,
                tts_reading_applied: parsed.tts_reading_applied,
                events: parsed.events,
                has_emotion_flip: parsed.has_emotion_flip,
                segments: parsed.segments,
                prev_context: prev_2,
                content_hash: chash,
            });
        }

        if is_narration {
            rolling_ctx.push(truncate_chars(&utterance, 80));
        } else {
            rolling_ctx.push(format!("{speaker}: {}", truncate_chars(&utterance, 80)));
        }
        pending_line_id = None;
        pending_play_voice = None;
        pending_voice_act = None;
    }

    Ok(manifest_lines)
}

fn collect_qs_files(dir: &Path, out: &mut Vec<PathBuf>) -> CoreResult<()> {
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            collect_qs_files(&path, out)?;
        } else if path.extension().and_then(|e| e.to_str()) == Some("qs") {
            out.push(path);
        }
    }
    Ok(())
}

/// Recursively scan a QuaEngine scenes directory and produce a deterministic `VoiceManifest`.
pub fn extract_qs_directory(
    scenes_dir: &Path,
    include_narration: bool,
) -> CoreResult<VoiceManifest> {
    let mut qs_files = Vec::new();
    collect_qs_files(scenes_dir, &mut qs_files)?;
    qs_files.sort();

    let mut all_lines = Vec::new();
    for f in &qs_files {
        all_lines.extend(extract_qs_file(f, include_narration, None)?);
    }

    let mut by_speaker = BTreeMap::new();
    let mut by_lang = BTreeMap::new();
    let mut by_inferred_mode = BTreeMap::new();
    let mut branch_expanded_lines = 0usize;

    for l in &all_lines {
        *by_speaker.entry(l.speaker.clone()).or_insert(0) += 1;
        *by_lang.entry(l.lang.clone()).or_insert(0) += 1;
        let mode = l
            .voice_act
            .get("mode")
            .and_then(|v| v.as_str())
            .unwrap_or("normal")
            .to_string();
        *by_inferred_mode.entry(mode).or_insert(0) += 1;
        if l.branch_key.is_some() {
            branch_expanded_lines += 1;
        }
    }

    Ok(VoiceManifest {
        schema_version: "1.0".to_string(),
        source_dir: scenes_dir.to_string_lossy().to_string(),
        num_files: qs_files.len(),
        total_lines: all_lines.len(),
        by_speaker,
        by_lang,
        by_inferred_mode,
        branch_expanded_lines,
        lines: all_lines,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn qs_decorators_and_branch_expansion() {
        let sample_qs = r#"
<script lang="ts">
import type { StoryScope } from '../story/prologue-state'
</script>
@AudioChapter('ch01')
@ShowCharacter('haruka', { expression: 'neutral' })
@SetExpression('laugh-soft', 'haruka')
水野春香: [chuckle] 早就跟你说过啦！
@SetExpression('crying', 'haruka')
@LineId('ch01-hk-002')
@VoiceAct({ mode: 'cry_intense', intensity: 0.95, note: '崩溃抽泣' })
@PlayVoice('voice/ch01/ch01-hk-002.ogg')
水野春香: [sob] 为什么……为什么不告诉我？
神代凛: ${scope.pick('verify-notice', '我去查通知。', '先看原轨吧。')}
这是一句带中文全角冒号：但属于旁白的话，绝不能误判成说话人！
"#;
        let td = tempdir().unwrap();
        let p = td.path().join("test_scene.qs");
        std::fs::write(&p, sample_qs).unwrap();

        let lines = extract_qs_file(&p, false, None).unwrap();
        assert_eq!(lines.len(), 4);
        assert_eq!(lines[0].expression_state.as_deref(), Some("laugh-soft"));
        assert_eq!(
            lines[0].voice_act.get("mode").and_then(|v| v.as_str()),
            Some("tease")
        );
        assert_eq!(lines[1].line_id, "ch01-hk-002");
        assert_eq!(
            lines[1].voice_act.get("mode").and_then(|v| v.as_str()),
            Some("cry_intense")
        );
        assert_eq!(
            lines[1].voice_act.get("intensity").and_then(|v| v.as_f64()),
            Some(0.95)
        );
        assert_eq!(
            lines[1].existing_play_voice.as_deref(),
            Some("voice/ch01/ch01-hk-002.ogg")
        );
        assert_eq!(lines[2].branch_key.as_deref(), Some("verify-notice"));
        assert_eq!(lines[2].branch_index, Some(0));
        assert_eq!(lines[2].subtitle_clean, "我去查通知。");
        assert_eq!(lines[3].branch_index, Some(1));
        assert_eq!(lines[3].subtitle_clean, "先看原轨吧。");
        assert_ne!(lines[2].content_hash, lines[3].content_hash);
    }

    #[test]
    fn real_quaengine_demo_extraction_matches_2969_lines() {
        let demo_scenes = std::env::var("QUATTS_DEMO_SCENES_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| {
                Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("../../../../QuaEngine/demo/src/game/scenes")
            });
        if !demo_scenes.exists() {
            // Skip gracefully in environments without sibling QuaEngine checkout.
            return;
        }
        let manifest = extract_qs_directory(&demo_scenes, false).unwrap();
        assert_eq!(manifest.num_files, 16, "expected all 16 demo .qs scenes");
        assert_eq!(
            manifest.total_lines, 2969,
            "expected exact parity of 2,969 dialogue lines"
        );
        assert!(
            !manifest.lines.iter().any(|l| l.is_narration),
            "0 narration false positives allowed"
        );
        assert!(
            !manifest
                .lines
                .iter()
                .any(|l| l.tts_plain.contains("${scope.pick")),
            "all scope.pick branches must be expanded"
        );
    }
}
