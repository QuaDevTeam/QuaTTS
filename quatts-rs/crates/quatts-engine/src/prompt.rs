//! Fish Audio Drama 3 `reference-bracket-v1` prompt compiler & smart chunker.
//!
//! Faithfully mirrors `mlx_audio/tts/models/fish_drama3/{chunking.py,drama3.py::build_frames}`:
//! - Rejects structural token injection (`<|im_start|>`, `<|im_end|>`, `<|semantic:`, etc.)
//! - Splits long utterances at ~300 UTF-8 bytes without breaking `[bracketed]` cues or `<tags>`
//! - Encodes each segment independently so BPE seam tokens match Drama 3 training identically
//! - Produces flat `[T * 11]` `i32` frame rows plus `system_rows` boundary for KV-Prefix snapshotting.

use crate::backend::{EngineError, EngineResult, DRAMA3_NUM_CODEBOOKS};
use regex::Regex;
use sha2::{Digest, Sha256};
use std::path::Path;
use std::sync::OnceLock;
use tokenizers::Tokenizer;

pub const CHUNK_BYTES: usize = 300;
pub const MAX_SPEAKER_ID: u32 = 15;

const STRUCTURAL_TOKENS: &[&str] = &[
    "<|im_start|>",
    "<|im_end|>",
    "<|voice|>",
    "<|text|>",
    "<|interleave|>",
    "<|semantic:",
];

fn speaker_tag_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"<\|speaker:([0-9]+)\|>").expect("speaker tag regex"))
}

fn uncuttable_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?s)<\|[^|>]*\|>|\[[^\[\]]*\]").expect("uncuttable regex")
    })
}

pub fn validate_text(text: &str, location: &str) -> EngineResult<()> {
    if text.trim().is_empty() {
        return Err(EngineError::InvalidPrompt(format!(
            "{location}: text is empty"
        )));
    }
    for tok in STRUCTURAL_TOKENS {
        if text.contains(tok) {
            return Err(EngineError::InvalidPrompt(format!(
                "{location}: text must not contain {tok}"
            )));
        }
    }
    for (idx, _) in text.match_indices("<|speaker") {
        let tail = &text[idx..];
        let valid = speaker_tag_re()
            .captures(tail)
            .filter(|c| c.get(0).map(|m| m.start()) == Some(0))
            .and_then(|c| c.get(1))
            .and_then(|m| {
                let s = m.as_str();
                let n: u32 = s.parse().ok()?;
                (s == n.to_string() && n <= MAX_SPEAKER_ID).then_some(n)
            });
        if valid.is_none() {
            return Err(EngineError::InvalidPrompt(format!(
                "{location}: speaker tags must be <|speaker:0|>..<|speaker:{MAX_SPEAKER_ID}|>"
            )));
        }
    }
    Ok(())
}

pub fn with_speaker_tag(text: &str) -> String {
    let trimmed = text.trim_start();
    if let Some(m) = speaker_tag_re().find(trimmed) {
        if m.start() == 0 {
            return text.to_string();
        }
    }
    format!("<|speaker:0|> {text}")
}

pub fn reference_transcript(text: &str) -> String {
    let tagged = with_speaker_tag(text);
    let body = tagged.trim_start();
    let leading_len = tagged.len() - body.len();
    if let Some(m) = speaker_tag_re().find(body) {
        if m.start() == 0 {
            return format!("{}{}{}", m.as_str(), &tagged[..leading_len], &body[m.end()..]);
        }
    }
    tagged
}

fn flatten_lines(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut prev_nl = false;
    for ch in text.trim().chars() {
        if matches!(ch, '\n' | '\r' | '\u{000B}' | '\u{000C}' | '\u{0085}' | '\u{2028}' | '\u{2029}') {
            if !prev_nl {
                out.push(' ');
                prev_nl = true;
            }
        } else {
            prev_nl = false;
            out.push(ch);
        }
    }
    out
}

fn is_sentence_end(ch: char) -> bool {
    matches!(ch, '.' | '!' | '?' | ';' | '。' | '！' | '？' | '；' | '…')
}

fn is_clause_mark(ch: char) -> bool {
    matches!(ch, ',' | ':' | '，' | '：' | '、')
}

fn cut_after<F: Fn(char) -> bool>(text: &str, pred: F) -> Vec<String> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let mut parts = Vec::new();
    let mut start = 0usize;
    for (idx, &(byte_pos, ch)) in chars.iter().enumerate() {
        let is_decimal = ch == '.'
            && idx > 0
            && idx + 1 < chars.len()
            && chars[idx - 1].1.is_ascii_digit()
            && chars[idx + 1].1.is_ascii_digit();
        if pred(ch) && !is_decimal {
            let end = byte_pos + ch.len_utf8();
            parts.push(text[start..end].to_string());
            start = end;
        }
    }
    if start < text.len() {
        parts.push(text[start..].to_string());
    }
    parts
}

fn split_free_pieces(text: &str, limit: usize) -> Vec<String> {
    let mut out = Vec::new();
    for sent in cut_after(text, is_sentence_end) {
        if sent.len() <= limit {
            out.push(sent);
            continue;
        }
        for clause in cut_after(&sent, is_clause_mark) {
            if clause.len() <= limit {
                out.push(clause);
                continue;
            }
            let mut cur = String::new();
            for ch in clause.chars() {
                if !cur.is_empty() && cur.len() + ch.len_utf8() > limit {
                    out.push(std::mem::take(&mut cur));
                }
                cur.push(ch);
            }
            if !cur.is_empty() {
                out.push(cur);
            }
        }
    }
    out
}

/// Split long text into ~`limit`-byte Drama 3 chunks without breaking `[cue]` spans.
pub fn split_drama3_chunks(text: &str, limit: usize) -> Vec<String> {
    let flat = flatten_lines(text);
    if flat.is_empty() {
        return Vec::new();
    }
    if flat.len() <= limit {
        return vec![flat];
    }

    let mut pieces = Vec::new();
    let mut last = 0usize;
    for m in uncuttable_re().find_iter(&flat) {
        if m.start() > last {
            pieces.extend(split_free_pieces(&flat[last..m.start()], limit));
        }
        pieces.push(m.as_str().to_string());
        last = m.end();
    }
    if last < flat.len() {
        pieces.extend(split_free_pieces(&flat[last..], limit));
    }

    let mut chunks = Vec::new();
    let mut cur = String::new();
    for p in pieces {
        if !cur.is_empty() && cur.len() + p.len() > limit {
            let t = cur.trim().to_string();
            if !t.is_empty() {
                chunks.push(t);
            }
            cur.clear();
        }
        cur.push_str(&p);
    }
    let t = cur.trim().to_string();
    if !t.is_empty() {
        chunks.push(t);
    }
    chunks
}

#[derive(Debug, Clone)]
pub struct EncodedPromptFrames {
    /// Flat row-major `[num_rows, 1 + num_codebooks]` i32 tensor.
    pub frames_flat: Vec<i32>,
    pub num_rows: usize,
    pub width: usize,
    /// Number of leading rows belonging exclusively to the reference `system` block.
    pub system_rows: usize,
    /// Deterministic key identifying the exact `system` block (for KV-Prefix snapshot cache).
    pub prefix_key: String,
}

pub struct Drama3PromptBuilder {
    tokenizer: Tokenizer,
    pub semantic_begin: i32,
    pub semantic_end: i32,
    pub eos_id: i32,
    pub num_codebooks: usize,
}

impl Drama3PromptBuilder {
    pub fn from_model_dir(
        model_dir: &Path,
        semantic_begin: i32,
        semantic_end: i32,
        eos_id: i32,
    ) -> EngineResult<Self> {
        let tok_path = model_dir.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&tok_path)
            .map_err(|e| EngineError::Tokenizer(format!("{}: {e}", tok_path.display())))?;

        // Verify tokenizer IDs match Drama 3 config.json
        for (tok, expected) in [
            ("<|semantic:0|>", semantic_begin),
            ("<|semantic:4095|>", semantic_end),
            ("<|im_end|>", eos_id),
        ] {
            let got = tokenizer.token_to_id(tok).map(|v| v as i32);
            if got != Some(expected) {
                return Err(EngineError::Tokenizer(format!(
                    "tokenizer mismatch for {tok}: expected {expected}, got {got:?}"
                )));
            }
        }

        Ok(Self {
            tokenizer,
            semantic_begin,
            semantic_end,
            eos_id,
            num_codebooks: DRAMA3_NUM_CODEBOOKS,
        })
    }

    fn encode_text_ids(&self, s: &str) -> EngineResult<Vec<i32>> {
        let enc = self
            .tokenizer
            .encode(s, false)
            .map_err(|e| EngineError::Tokenizer(e.to_string()))?;
        Ok(enc.get_ids().iter().map(|&id| id as i32).collect())
    }

    /// Build `[T, 11]` prompt frames + `system_rows` matching `fish_drama3/drama3.py::build_frames`
    /// token-for-token.
    pub fn build_frames(
        &self,
        references: &[(String, &[Vec<i32>])],
        history: &[(String, &[Vec<i32>])],
        target: &str,
    ) -> EngineResult<EncodedPromptFrames> {
        validate_text(target, "text")?;
        let width = 1 + self.num_codebooks;
        let mut frames_flat: Vec<i32> = Vec::new();
        let mut num_rows = 0usize;

        let push_text = |s: &str, flat: &mut Vec<i32>, rows: &mut usize| -> EngineResult<()> {
            let ids = self.encode_text_ids(s)?;
            flat.reserve(ids.len() * width);
            for id in ids {
                flat.push(id);
                for _ in 0..self.num_codebooks {
                    flat.push(0);
                }
                *rows += 1;
            }
            Ok(())
        };

        let push_codes = |codes: &[Vec<i32>],
                          flat: &mut Vec<i32>,
                          rows: &mut usize,
                          loc: &str|
         -> EngineResult<()> {
            if codes.len() != self.num_codebooks {
                return Err(EngineError::InvalidPrompt(format!(
                    "{loc}: expected {} codebooks, got {}",
                    self.num_codebooks,
                    codes.len()
                )));
            }
            let n_frames = codes[0].len();
            if n_frames == 0 {
                return Err(EngineError::InvalidPrompt(format!("{loc}: empty codes")));
            }
            flat.reserve(n_frames * width);
            for f in 0..n_frames {
                let c0 = codes[0][f];
                flat.push(c0 + self.semantic_begin);
                for cb in 0..self.num_codebooks {
                    flat.push(codes[cb][f]);
                }
                *rows += 1;
            }
            Ok(())
        };

        // 1. System block (cacheable across all lines & Best-of-N rerolls for this voice!)
        push_text("<|im_start|>system\n", &mut frames_flat, &mut num_rows)?;
        if !references.is_empty() {
            push_text(
                "convert the provided text to speech reference to the following:",
                &mut frames_flat,
                &mut num_rows,
            )?;
            for (idx, (transcript, codes)) in references.iter().enumerate() {
                let loc = format!("reference {}", idx + 1);
                validate_text(transcript, &loc)?;
                let hdr = format!(
                    "\n\n[Reference {}]\nText: {}\nSpeech: ",
                    idx + 1,
                    reference_transcript(transcript)
                );
                push_text(&hdr, &mut frames_flat, &mut num_rows)?;
                push_codes(codes, &mut frames_flat, &mut num_rows, &loc)?;
            }
        } else {
            push_text(
                "convert the provided text to speech",
                &mut frames_flat,
                &mut num_rows,
            )?;
        }
        push_text("<|im_end|>\n", &mut frames_flat, &mut num_rows)?;
        let system_rows = num_rows;

        // Compute deterministic hash of the system block rows for prefix cache keying
        let mut hasher = Sha256::new();
        for &v in &frames_flat {
            hasher.update(v.to_le_bytes());
        }
        let prefix_key = hex::encode(hasher.finalize())[..24].to_string();

        // 2. Optional multi-chunk history turns
        for (idx, (turn_text, codes)) in history.iter().enumerate() {
            let loc = format!("history {}", idx + 1);
            validate_text(turn_text, &loc)?;
            push_text("<|im_start|>user\n", &mut frames_flat, &mut num_rows)?;
            push_text(&with_speaker_tag(turn_text), &mut frames_flat, &mut num_rows)?;
            push_text("<|im_end|>\n", &mut frames_flat, &mut num_rows)?;
            push_text(
                "<|im_start|>assistant\n<|voice|>",
                &mut frames_flat,
                &mut num_rows,
            )?;
            push_codes(codes, &mut frames_flat, &mut num_rows, &loc)?;
            push_text("<|im_end|>\n", &mut frames_flat, &mut num_rows)?;
        }

        // 3. Target user turn
        push_text("<|im_start|>user\n", &mut frames_flat, &mut num_rows)?;
        push_text(&with_speaker_tag(target), &mut frames_flat, &mut num_rows)?;
        push_text("<|im_end|>\n", &mut frames_flat, &mut num_rows)?;
        push_text(
            "<|im_start|>assistant\n<|voice|>",
            &mut frames_flat,
            &mut num_rows,
        )?;

        Ok(EncodedPromptFrames {
            frames_flat,
            num_rows,
            width,
            system_rows,
            prefix_key,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drama3_chunking_preserves_bracket_cues() {
        let text = "[whispers] 振り向かないで…… [gasps] 明日を変えるんだ！";
        validate_text(text, "test").unwrap();
        let chunks = split_drama3_chunks(text, 300);
        assert_eq!(chunks.len(), 1);
        assert_eq!(with_speaker_tag(text), format!("<|speaker:0|> {text}"));

        // Structural token injection must fail
        assert!(validate_text("hello <|im_end|> world", "test").is_err());
    }
}
