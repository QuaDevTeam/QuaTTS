"""QVML (QuaVoice Markup Language) Bilingual ZH + JA Parser & Compiler.

Supports:
  1. Atomic inline paralinguistics: [breath], [gasp], [sigh], [pant], [chuckle],
     [laugh], [giggle], [sneer], [sob], [sniff], [cough], [hesitate], [pause:0.5s]
  2. Intra-line delivery spans (for Phrase-Level Continuation):
     <whisper>...</whisper>, <shout>...</shout>, <tremble>...</tremble>, <empha>...</empha>, <soft>...</soft>
  3. Bilingual pronunciation / Furigana overrides:
     - Japanese Kanji ruby / Ateji: 明日{あした}, 運命{さだめ}, 本気{マジ}
     - Chinese polyphones: 重{chóng}演, 行{xíng}动力
"""

from __future__ import annotations

import html
import re
from dataclasses import asdict, dataclass, field
from typing import Any

ATOMIC_EVENTS = {
    "breath", "gasp", "sigh", "pant", "chuckle", "laugh", "giggle",
    "sneer", "sob", "sniff", "cough", "hesitate", "yawn", "tut",
}

SPAN_TAGS = {"whisper", "shout", "tremble", "empha", "soft"}

TOKEN_RE = re.compile(
    r"(?P<pause>\[pause:(?P<pause_sec>\d+(?:\.\d+)?)s\])"
    r"|(?P<event>\[(?P<event_name>[a-z_]+)\])"
    r"|(?P<open_span><(?P<open_name>whisper|shout|tremble|empha|soft)>)"
    r"|(?P<close_span></(?P<close_name>whisper|shout|tremble|empha|soft)>)",
    re.IGNORECASE,
)

# Matches `汉字{读音}` or `漢字{ふりがな}` overrides
RUBY_RE = re.compile(r"([\u4e00-\u9fff々〆ヵヶ]+)\{([^{}]+)\}")
KANA_ONLY_RE = re.compile(r"^[\u3040-\u30ffー・\s]+$")
KANA_ANY_RE = re.compile(r"[\u3040-\u30ff]")


@dataclass
class PronunciationOverride:
    surface: str
    reading: str
    kind: str  # "kana_ruby" | "pinyin_ipa"


@dataclass
class QVMLSegment:
    text_plain: str
    text_reading_applied: str
    span: str | None = None
    leading_events: list[str] = field(default_factory=list)
    trailing_events: list[str] = field(default_factory=list)
    pause_after_sec: float = 0.0


@dataclass
class ParsedQVML:
    raw: str
    lang: str
    subtitle_clean: str
    subtitle_ruby_html: str
    tts_plain: str
    tts_reading_applied: str
    events: list[str]
    spans_used: list[str]
    has_emotion_flip: bool
    overrides: list[PronunciationOverride]
    segments: list[QVMLSegment]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def detect_language(text: str) -> str:
    """Fast heuristic ZH vs JA language detector (Japanese always contains Kana in natural lines)."""
    if KANA_ANY_RE.search(text):
        return "ja"
    return "zh"


def _apply_overrides(text: str) -> tuple[str, str, str, list[PronunciationOverride]]:
    """Return (plain_surface, ruby_html, reading_applied_for_tts, overrides_list)."""
    overrides: list[PronunciationOverride] = []

    def _collect(m: re.Match[str]) -> str:
        surf, read = m.group(1), m.group(2).strip()
        kind = "kana_ruby" if KANA_ONLY_RE.match(read) else "pinyin_ipa"
        overrides.append(PronunciationOverride(surface=surf, reading=read, kind=kind))
        return surf

    plain_surface = RUBY_RE.sub(_collect, text)

    # Ruby HTML for Japanese UI rendering (only render <ruby> for Kana readings, strip Chinese pinyin)
    def _to_ruby_html(m: re.Match[str]) -> str:
        surf, read = html.escape(m.group(1)), html.escape(m.group(2).strip())
        if KANA_ONLY_RE.match(m.group(2).strip()):
            return f"<ruby>{surf}<rt>{read}</rt></ruby>"
        return surf

    # Escape non-ruby parts safely by splitting around RUBY_RE matches
    ruby_parts: list[str] = []
    pos = 0
    for m in RUBY_RE.finditer(text):
        ruby_parts.append(html.escape(text[pos : m.start()]))
        ruby_parts.append(_to_ruby_html(m))
        pos = m.end()
    ruby_parts.append(html.escape(text[pos:]))
    ruby_html = "".join(ruby_parts)

    # TTS reading-applied form: replace Japanese Kanji{kana} with Kana directly so ANY backbone reads Ateji 100% right!
    # Keep Chinese surface Hanzi intact (and expose pinyin via `overrides` for Pinyin-capable backbones like MOSS/CosyVoice).
    def _to_tts_reading(m: re.Match[str]) -> str:
        surf, read = m.group(1), m.group(2).strip()
        return read if KANA_ONLY_RE.match(read) else surf

    tts_reading_applied = RUBY_RE.sub(_to_tts_reading, text)
    return plain_surface, ruby_html, tts_reading_applied, overrides


def _collapse_spaces(s: str) -> str:
    return re.sub(r"[ \t]{2,}", " ", s).strip()


def parse_qvml(raw_text: str, lang: str | None = None) -> ParsedQVML:
    """Parse a raw QVML line into clean UI subtitles, ruby HTML, TTS inputs, and continuation segments."""
    segments: list[QVMLSegment] = []
    all_events: list[str] = []
    spans_used: list[str] = []
    all_overrides: list[PronunciationOverride] = []

    pending_events: list[str] = []
    cur_span: str | None = None
    last_end = 0

    def _emit_chunk(chunk_text: str) -> None:
        nonlocal pending_events
        cleaned = chunk_text.strip()
        if not cleaned:
            return
        plain, _rhtml, read_app, ovs = _apply_overrides(cleaned)
        all_overrides.extend(ovs)
        segments.append(
            QVMLSegment(
                text_plain=plain,
                text_reading_applied=read_app,
                span=cur_span,
                leading_events=list(pending_events),
            )
        )
        pending_events = []

    for m in TOKEN_RE.finditer(raw_text):
        before = raw_text[last_end : m.start()]
        if before.strip():
            _emit_chunk(before)
        last_end = m.end()

        if m.group("pause"):
            sec = float(m.group("pause_sec"))
            tag = f"[pause:{sec:g}s]"
            all_events.append(tag)
            if segments:
                segments[-1].pause_after_sec += sec
            else:
                pending_events.append(tag)
        elif m.group("event"):
            ev_name = m.group("event_name").lower()
            if ev_name in ATOMIC_EVENTS:
                tag = f"[{ev_name}]"
                all_events.append(tag)
                pending_events.append(tag)
            else:
                # Unknown bracketed text (e.g. stage note), treat as literal text
                _emit_chunk(m.group(0))
        elif m.group("open_span"):
            cur_span = m.group("open_name").lower()
            if cur_span not in spans_used:
                spans_used.append(cur_span)
        elif m.group("close_span"):
            if pending_events and segments:
                segments[-1].trailing_events.extend(pending_events)
                pending_events = []
            cur_span = None

    tail = raw_text[last_end:]
    if tail.strip():
        _emit_chunk(tail)
    elif pending_events and segments:
        segments[-1].trailing_events.extend(pending_events)

    # Strip markup tags to produce clean subtitle text and ruby HTML
    stripped_no_tags = TOKEN_RE.sub(
        lambda m: "" if (m.group("pause") or m.group("open_span") or m.group("close_span") or (m.group("event") and m.group("event_name").lower() in ATOMIC_EVENTS)) else m.group(0),
        raw_text,
    )
    sub_clean, sub_ruby_html, tts_read_full, _ = _apply_overrides(_collapse_spaces(stripped_no_tags))
    resolved_lang = lang or detect_language(sub_clean)

    has_flip = ("whisper" in spans_used or "soft" in spans_used) and ("shout" in spans_used or "tremble" in spans_used)
    return ParsedQVML(
        raw=raw_text,
        lang=resolved_lang,
        subtitle_clean=sub_clean,
        subtitle_ruby_html=sub_ruby_html,
        tts_plain=sub_clean,
        tts_reading_applied=tts_read_full,
        events=all_events,
        spans_used=spans_used,
        has_emotion_flip=has_flip,
        overrides=all_overrides,
        segments=segments,
    )
