//! QVML (QuaVoice Markup Language) Bilingual ZH + JA Parser & Drama 3 Cue Compiler.
//!
//! Faithfully mirrors the verified semantics of `quatts/qvml.py`:
//! 1. Atomic inline paralinguistics: `[breath]`, `[gasp]`, `[sigh]`, `[pant]`, `[chuckle]`,
//!    `[laugh]`, `[giggle]`, `[sneer]`, `[sob]`, `[sniff]`, `[cough]`, `[hesitate]`,
//!    `[yawn]`, `[tut]`, `[pause:0.5s]`
//! 2. Intra-line delivery spans: `<whisper>`, `<shout>`, `<tremble>`, `<empha>`, `<soft>`
//! 3. Bilingual pronunciation / Furigana overrides:
//!    - Japanese Kanji ruby / Ateji: `明日{あした}`, `運命{さだめ}`
//!    - Chinese polyphones: `重{chóng}演`, `行{xíng}动力`

use regex::Regex;
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

pub const ATOMIC_EVENTS: &[&str] = &[
    "breath", "gasp", "sigh", "pant", "chuckle", "laugh", "giggle", "sneer", "sob", "sniff",
    "cough", "hesitate", "yawn", "tut",
];

pub const SPAN_TAGS: &[&str] = &["whisper", "shout", "tremble", "empha", "soft"];

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OverrideKind {
    KanaRuby,
    PinyinIpa,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PronunciationOverride {
    pub surface: String,
    pub reading: String,
    pub kind: OverrideKind,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QvmlSegment {
    pub text_plain: String,
    pub text_reading_applied: String,
    pub span: Option<String>,
    pub leading_events: Vec<String>,
    pub trailing_events: Vec<String>,
    pub pause_after_sec: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParsedQvml {
    pub raw: String,
    pub lang: String,
    pub subtitle_clean: String,
    pub subtitle_ruby_html: String,
    pub tts_plain: String,
    pub tts_reading_applied: String,
    pub events: Vec<String>,
    pub spans_used: Vec<String>,
    pub has_emotion_flip: bool,
    pub overrides: Vec<PronunciationOverride>,
    pub segments: Vec<QvmlSegment>,
}

fn token_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)(?P<pause>\[pause:(?P<pause_sec>\d+(?:\.\d+)?)s\])|(?P<event>\[(?P<event_name>[a-z_]+)\])|(?P<open_span><(?P<open_name>whisper|shout|tremble|empha|soft)>)|(?P<close_span></(?P<close_name>whisper|shout|tremble|empha|soft)>)"
        ).expect("valid token regex")
    })
}

fn ruby_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"([\u{4e00}-\u{9fff}々〆ヵヶ]+)\{([^{}]+)\}").expect("valid ruby regex"))
}

fn kana_only_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^[\u{3040}-\u{30ff}ー・\s]+$").expect("valid kana_only regex"))
}

fn kana_any_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[\u{3040}-\u{30ff}]").expect("valid kana_any regex"))
}

fn collapse_spaces_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[ \t]{2,}").expect("valid spaces regex"))
}

/// Fast heuristic ZH vs JA language detector (Japanese always contains Kana in natural lines).
pub fn detect_language(text: &str) -> &'static str {
    if kana_any_re().is_match(text) {
        "ja"
    } else {
        "zh"
    }
}

fn html_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#x27;"),
            _ => out.push(ch),
        }
    }
    out
}

fn apply_overrides(text: &str) -> (String, String, String, Vec<PronunciationOverride>) {
    let re = ruby_re();
    let kana_only = kana_only_re();
    let mut overrides = Vec::new();
    let mut plain_surface = String::with_capacity(text.len());
    let mut ruby_html = String::with_capacity(text.len());
    let mut tts_reading = String::with_capacity(text.len());

    let mut pos = 0usize;
    for caps in re.captures_iter(text) {
        let m = caps.get(0).unwrap();
        let prefix = &text[pos..m.start()];
        plain_surface.push_str(prefix);
        ruby_html.push_str(&html_escape(prefix));
        tts_reading.push_str(prefix);

        let surf = caps.get(1).unwrap().as_str();
        let read = caps.get(2).unwrap().as_str().trim();
        let is_kana = kana_only.is_match(read);
        overrides.push(PronunciationOverride {
            surface: surf.to_string(),
            reading: read.to_string(),
            kind: if is_kana {
                OverrideKind::KanaRuby
            } else {
                OverrideKind::PinyinIpa
            },
        });

        plain_surface.push_str(surf);
        if is_kana {
            ruby_html.push_str("<ruby>");
            ruby_html.push_str(&html_escape(surf));
            ruby_html.push_str("<rt>");
            ruby_html.push_str(&html_escape(read));
            ruby_html.push_str("</rt></ruby>");
            tts_reading.push_str(read);
        } else {
            ruby_html.push_str(&html_escape(surf));
            tts_reading.push_str(surf);
        }
        pos = m.end();
    }

    let tail = &text[pos..];
    plain_surface.push_str(tail);
    ruby_html.push_str(&html_escape(tail));
    tts_reading.push_str(tail);

    (plain_surface, ruby_html, tts_reading, overrides)
}

fn collapse_spaces(s: &str) -> String {
    collapse_spaces_re().replace_all(s, " ").trim().to_string()
}

fn format_pause_sec(sec: f64) -> String {
    // Match Python's `{sec:g}` formatting for clean decimal tags like 0.4 or 1.
    let s = format!("{sec:.6}");
    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
    trimmed.to_string()
}

/// Parse a raw QVML line into clean UI subtitles, ruby HTML, TTS inputs, and continuation segments.
pub fn parse_qvml(raw_text: &str, lang: Option<&str>) -> ParsedQvml {
    let re = token_re();
    let mut segments: Vec<QvmlSegment> = Vec::new();
    let mut all_events: Vec<String> = Vec::new();
    let mut spans_used: Vec<String> = Vec::new();
    let mut all_overrides: Vec<PronunciationOverride> = Vec::new();

    let mut pending_events: Vec<String> = Vec::new();
    let mut cur_span: Option<String> = None;
    let mut last_end = 0usize;

    let emit_chunk = |chunk_text: &str,
                      cur_span: &Option<String>,
                      pending_events: &mut Vec<String>,
                      all_overrides: &mut Vec<PronunciationOverride>,
                      segments: &mut Vec<QvmlSegment>| {
        let cleaned = chunk_text.trim();
        if cleaned.is_empty() {
            return;
        }
        let (plain, _rhtml, read_app, ovs) = apply_overrides(cleaned);
        all_overrides.extend(ovs);
        segments.push(QvmlSegment {
            text_plain: plain,
            text_reading_applied: read_app,
            span: cur_span.clone(),
            leading_events: std::mem::take(pending_events),
            trailing_events: Vec::new(),
            pause_after_sec: 0.0,
        });
    };

    for caps in re.captures_iter(raw_text) {
        let m = caps.get(0).unwrap();
        let before = &raw_text[last_end..m.start()];
        if !before.trim().is_empty() {
            emit_chunk(
                before,
                &cur_span,
                &mut pending_events,
                &mut all_overrides,
                &mut segments,
            );
        }
        last_end = m.end();

        if caps.name("pause").is_some() {
            let sec: f64 = caps
                .name("pause_sec")
                .and_then(|v| v.as_str().parse().ok())
                .unwrap_or(0.0);
            let tag = format!("[pause:{}s]", format_pause_sec(sec));
            all_events.push(tag.clone());
            if let Some(last_seg) = segments.last_mut() {
                last_seg.pause_after_sec += sec;
            } else {
                pending_events.push(tag);
            }
        } else if let Some(ev_m) = caps.name("event_name") {
            let ev_name = ev_m.as_str().to_ascii_lowercase();
            if ATOMIC_EVENTS.contains(&ev_name.as_str()) {
                let tag = format!("[{ev_name}]");
                all_events.push(tag.clone());
                pending_events.push(tag);
            } else {
                emit_chunk(
                    m.as_str(),
                    &cur_span,
                    &mut pending_events,
                    &mut all_overrides,
                    &mut segments,
                );
            }
        } else if let Some(open_m) = caps.name("open_name") {
            let name = open_m.as_str().to_ascii_lowercase();
            if !spans_used.contains(&name) {
                spans_used.push(name.clone());
            }
            cur_span = Some(name);
        } else if caps.name("close_span").is_some() {
            if !pending_events.is_empty() {
                if let Some(last_seg) = segments.last_mut() {
                    last_seg.trailing_events.extend(pending_events.drain(..));
                }
            }
            cur_span = None;
        }
    }

    let tail = &raw_text[last_end..];
    if !tail.trim().is_empty() {
        emit_chunk(
            tail,
            &cur_span,
            &mut pending_events,
            &mut all_overrides,
            &mut segments,
        );
    } else if !pending_events.is_empty() {
        if let Some(last_seg) = segments.last_mut() {
            last_seg.trailing_events.extend(pending_events.drain(..));
        }
    }

    // Strip markup tags to produce clean subtitle text and ruby HTML.
    let mut stripped_no_tags = String::with_capacity(raw_text.len());
    let mut cursor = 0usize;
    for caps in re.captures_iter(raw_text) {
        let m = caps.get(0).unwrap();
        stripped_no_tags.push_str(&raw_text[cursor..m.start()]);
        let is_known_tag = caps.name("pause").is_some()
            || caps.name("open_span").is_some()
            || caps.name("close_span").is_some()
            || caps
                .name("event_name")
                .map(|ev| ATOMIC_EVENTS.contains(&ev.as_str().to_ascii_lowercase().as_str()))
                .unwrap_or(false);
        if !is_known_tag {
            stripped_no_tags.push_str(m.as_str());
        }
        cursor = m.end();
    }
    stripped_no_tags.push_str(&raw_text[cursor..]);

    let collapsed = collapse_spaces(&stripped_no_tags);
    let (sub_clean, sub_ruby_html, tts_read_full, _) = apply_overrides(&collapsed);
    let resolved_lang = lang
        .map(|s| s.to_string())
        .unwrap_or_else(|| detect_language(&sub_clean).to_string());

    let has_flip = (spans_used.iter().any(|s| s == "whisper" || s == "soft"))
        && (spans_used.iter().any(|s| s == "shout" || s == "tremble"));

    ParsedQvml {
        raw: raw_text.to_string(),
        lang: resolved_lang,
        subtitle_clean: sub_clean.clone(),
        subtitle_ruby_html: sub_ruby_html,
        tts_plain: sub_clean,
        tts_reading_applied: tts_read_full,
        events: all_events,
        spans_used,
        has_emotion_flip: has_flip,
        overrides: all_overrides,
        segments,
    }
}

/// Compile a parsed QVML line + optional acting mode into Fish Audio Drama 3 native
/// inline delivery text (e.g. `[whispers]`, `[shouting]`, `[crying]`, `[gasp]`, `[sigh]`).
/// Japanese kanji ruby overrides (`明日{あした}`) are applied directly as kana so Drama 3
/// pronounces ateji/rare readings deterministically.
pub fn compile_to_drama3_text(parsed: &ParsedQvml, acting_mode: Option<&str>) -> String {
    let mut out_parts: Vec<String> = Vec::new();

    // Prepend top-level acting cue if no explicit span overrides the opening segment.
    let first_has_span = parsed
        .segments
        .first()
        .and_then(|s| s.span.as_deref())
        .is_some();
    if !first_has_span {
        if let Some(cue) = acting_mode.and_then(mode_to_drama3_cue) {
            out_parts.push(cue.to_string());
        }
    }

    for seg in &parsed.segments {
        let mut piece = String::new();
        for ev in &seg.leading_events {
            if let Some(cue) = event_to_drama3_cue(ev) {
                piece.push_str(cue);
                piece.push(' ');
            }
        }
        if let Some(span) = seg.span.as_deref() {
            if let Some(cue) = span_to_drama3_cue(span) {
                piece.push_str(cue);
                piece.push(' ');
            }
        }
        piece.push_str(&seg.text_reading_applied);
        for ev in &seg.trailing_events {
            if let Some(cue) = event_to_drama3_cue(ev) {
                piece.push(' ');
                piece.push_str(cue);
            }
        }
        if seg.pause_after_sec >= 0.35 {
            piece.push_str(" [pause]");
        }
        let trimmed = piece.trim();
        if !trimmed.is_empty() {
            out_parts.push(trimmed.to_string());
        }
    }

    if out_parts.is_empty() {
        parsed.tts_reading_applied.clone()
    } else {
        out_parts.join(" ")
    }
}

fn mode_to_drama3_cue(mode: &str) -> Option<&'static str> {
    match mode {
        "whisper" | "whisper_close" => Some("[whispers]"),
        "cry_soft" => Some("[crying softly]"),
        "cry_intense" | "cry_sad" => Some("[crying]"),
        "shout" | "angry_shout" => Some("[shouting]"),
        "panic" => Some("[panicking]"),
        "tease" | "happy_tease" => Some("[playfully]"),
        "cold" | "cold_serious" => Some("[coldly]"),
        "soft" => Some("[softly]"),
        _ => None,
    }
}

fn span_to_drama3_cue(span: &str) -> Option<&'static str> {
    match span {
        "whisper" => Some("[whispers]"),
        "shout" => Some("[shouting]"),
        "tremble" => Some("[trembling]"),
        "soft" => Some("[softly]"),
        "empha" => Some("[emphatically]"),
        _ => None,
    }
}

fn event_to_drama3_cue(event_tag: &str) -> Option<&'static str> {
    match event_tag {
        "[breath]" => Some("[deep breath]"),
        "[gasp]" => Some("[gasps]"),
        "[sigh]" => Some("[sighs]"),
        "[pant]" => Some("[panting]"),
        "[chuckle]" => Some("[chuckles]"),
        "[laugh]" => Some("[laughs]"),
        "[giggle]" => Some("[giggles]"),
        "[sneer]" => Some("[scoffs]"),
        "[sob]" => Some("[sobbing]"),
        "[sniff]" => Some("[sniffs]"),
        "[cough]" => Some("[coughs]"),
        "[hesitate]" => Some("[hesitates]"),
        "[yawn]" => Some("[yawns]"),
        "[tut]" => Some("[clicks tongue]"),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qvml_zh_and_ja_full() {
        let raw_ja = "<whisper>振り向かないで……</whisper> [pause:0.4s] [gasp] <shout>明日{あした}の運命{さだめ}を変えるんだっ！</shout>";
        let p = parse_qvml(raw_ja, None);
        assert_eq!(p.lang, "ja");
        assert!(p.has_emotion_flip);
        assert_eq!(
            p.subtitle_clean,
            "振り向かないで…… 明日の運命を変えるんだっ！"
        );
        assert!(p.subtitle_ruby_html.contains("<ruby>明日<rt>あした</rt></ruby>"));
        assert!(p.subtitle_ruby_html.contains("<ruby>運命<rt>さだめ</rt></ruby>"));
        assert_eq!(
            p.tts_reading_applied,
            "振り向かないで…… あしたのさだめを変えるんだっ！"
        );
        assert_eq!(p.events, vec!["[pause:0.4s]", "[gasp]"]);
        assert_eq!(p.segments.len(), 2);
        assert_eq!(p.segments[0].span.as_deref(), Some("whisper"));
        assert!((p.segments[0].pause_after_sec - 0.4).abs() < 1e-6);
        assert_eq!(p.segments[1].span.as_deref(), Some("shout"));
        assert!(p.segments[1].leading_events.contains(&"[gasp]".to_string()));

        let drama3 = compile_to_drama3_text(&p, None);
        assert!(drama3.contains("[whispers]"));
        assert!(drama3.contains("[gasps]"));
        assert!(drama3.contains("[shouting]"));
        assert!(drama3.contains("あしたのさだめ"));

        let raw_zh = "[breath] 这场沉重的梦境又一次重{chóng}演…… [sob] <tremble>我真的不能再失去你了。</tremble>";
        let pz = parse_qvml(raw_zh, None);
        assert_eq!(pz.lang, "zh");
        assert_eq!(
            pz.subtitle_clean,
            "这场沉重的梦境又一次重演…… 我真的不能再失去你了。"
        );
        assert!(!pz.subtitle_ruby_html.contains("<ruby>"));
        assert_eq!(pz.overrides.len(), 1);
        assert_eq!(pz.overrides[0].reading, "chóng");
        assert_eq!(pz.overrides[0].kind, OverrideKind::PinyinIpa);
        assert_eq!(pz.events, vec!["[breath]", "[sob]"]);
    }
}
