#!/usr/bin/env python3
"""QuaEngine QuaScript (.qs) Voice Extractor & Incremental Content-Hash Manifest Generator.

Directly parses real `../QuaEngine` `.qs` scripts including:
  - `@Chapter` / `@AudioChapter` / `@Node` / `@Scene` metadata
  - Live per-character visual expression tracking via `@ShowCharacter`, `@SetExpression`,
    `@SetSprite`, and `@HideAllCharacters` (automatically deriving default acting hints!)
  - Explicit `@LineId`, `@PlayVoice`, and `@VoiceAct({...})` overrides
  - Dynamic `${scope.pick('branch', 'textA', 'textB')}` branch expansion into deterministic takes
  - 2-line rolling dialogue context (`prev_lines`) for Scene Momentum synthesis
  - Deterministic SHA-256 content hashes so editing 1 line only re-bakes that 1 line!

CLI:
  python -m quatts.qs_extractor ../QuaEngine/demo/src/game/scenes \
    --out manifests/demo_voice_manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .qvml import ParsedQVML, parse_qvml

# Maps QuaEngine character expressions -> default QuaTTS acting mode & emotion
EXPRESSION_TO_ACTING: dict[str, dict[str, Any]] = {
    "neutral": {"mode": "normal", "emotion": "calm", "intensity": "subtle"},
    "smile": {"mode": "soft", "emotion": "happy", "intensity": "moderate"},
    "happy": {"mode": "tease", "emotion": "happy", "intensity": "moderate"},
    "laugh": {"mode": "tease", "emotion": "happy", "intensity": "strong"},
    "laugh-soft": {"mode": "tease", "emotion": "happy", "intensity": "moderate"},
    "hesitant": {"mode": "tense", "emotion": "afraid", "intensity": "subtle"},
    "serious": {"mode": "tense", "emotion": "calm", "intensity": "moderate"},
    "worried": {"mode": "tense", "emotion": "afraid", "intensity": "moderate"},
    "sad": {"mode": "cry_soft", "emotion": "sad", "intensity": "moderate"},
    "crying": {"mode": "cry_intense", "emotion": "sad", "intensity": "strong"},
    "angry": {"mode": "shout", "emotion": "angry", "intensity": "strong"},
    "surprised": {"mode": "panic", "emotion": "surprised", "intensity": "moderate"},
    "cold": {"mode": "cold", "emotion": "calm", "intensity": "moderate"},
}

SCRIPT_BLOCK_RE = re.compile(r"<script\b[^>]*>.*?</script>", re.DOTALL | re.IGNORECASE)
DECORATOR_RE = re.compile(r"^@(?P<name>[A-Za-z_][A-Za-z0-9_]*)\((?P<args>.*)\)\s*$")
# QuaScript dialogue lines use ASCII `:` (`神代凛: ...`, `Mara: ...`); fullwidth `：` inside long clauses is narration!
SPEAKER_LINE_RE = re.compile(r"^(?P<speaker>[A-Za-z0-9\u4e00-\u9fff\u3040-\u30ff_·・\-]{1,10}(?:\s+[A-Za-z0-9\u4e00-\u9fff\u3040-\u30ff]{1,8})?)\s*:\s+(?P<text>.+)$")
SCOPE_PICK_RE = re.compile(r"\$\{\s*scope\.pick\(\s*(['\"])(?P<key>[^'\"]+)\1\s*,\s*(?P<rest>.+?)\s*\)\s*\}")
QUOTED_STR_RE = re.compile(r"'((?:\\.|[^'\\])*)'|\"((?:\\.|[^\"\\])*)\"")


@dataclass
class VoiceManifestLine:
    line_id: str
    source_file: str
    line_number: int
    chapter_id: str
    scene_id: str
    speaker: str             # "_narrator" for narration lines
    is_narration: bool
    branch_key: str | None
    branch_index: int | None
    expression_state: str | None
    voice_act: dict[str, Any]
    existing_play_voice: str | None
    lang: str
    qvml_raw: str
    subtitle_clean: str
    subtitle_ruby_html: str
    tts_plain: str
    tts_reading_applied: str
    events: list[str]
    has_emotion_flip: bool
    segments: list[dict[str, Any]]
    prev_context: list[str] = field(default_factory=list)
    content_hash: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _extract_quoted_strings(s: str) -> list[str]:
    out = []
    for m in QUOTED_STR_RE.finditer(s):
        val = m.group(1) if m.group(1) is not None else m.group(2)
        out.append(val.replace("\\'", "'").replace('\\"', '"'))
    return out


def _parse_js_object_lite(s: str) -> dict[str, Any]:
    """Extract simple key: value pairs from a QuaScript decorator object literal like `{ mode: 'cry_soft', intensity: 0.85 }`."""
    out: dict[str, Any] = {}
    for m in re.finditer(r"([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(?:'([^']*)'|\"([^\"]*)\"|(-?\d+(?:\.\d+)?)|(true|false))", s):
        k = m.group(1)
        if m.group(2) is not None:
            out[k] = m.group(2)
        elif m.group(3) is not None:
            out[k] = m.group(3)
        elif m.group(4) is not None:
            num = m.group(4)
            out[k] = float(num) if "." in num else int(num)
        elif m.group(5) is not None:
            out[k] = m.group(5) == "true"
    return out


def _expand_scope_pick(text: str) -> list[tuple[str | None, int | None, str]]:
    """Expand `${scope.pick('key', 'optA', 'optB')}` into deterministic branch variants."""
    m = SCOPE_PICK_RE.search(text)
    if not m:
        return [(None, None, text)]
    key = m.group("key")
    opts = _extract_quoted_strings(m.group("rest"))
    if not opts:
        return [(key, 0, text)]
    prefix = text[: m.start()]
    suffix = text[m.end() :]
    return [(key, idx, f"{prefix}{opt}{suffix}") for idx, opt in enumerate(opts)]


def _compute_content_hash(speaker: str, qvml_raw: str, voice_act: dict[str, Any], prev_ctx: list[str], lang: str) -> str:
    payload = json.dumps(
        {
            "v": 1,
            "speaker": speaker,
            "lang": lang,
            "qvml": qvml_raw,
            "act": voice_act,
            "ctx": prev_ctx[-2:],
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _normalize_speaker_alias(speaker: str) -> str:
    """Normalize speaker name to lowercase lookup key for expression tracking."""
    low = speaker.strip().lower()
    # Common QuaEngine Demo aliases (e.g., 水野春香 <-> haruka, 神代凛 <-> rin)
    alias_map = {
        "水野春香": "haruka",
        "春香": "haruka",
        "神代凛": "rin",
        "凛": "rin",
        "mara": "mara",
        "青木由美": "yumi",
        "高桥真由": "mayu",
    }
    return alias_map.get(low, low)


def extract_qs_file(
    qs_path: Path,
    *,
    include_narration: bool = False,
    speaker_alias_map: dict[str, str] | None = None,
) -> list[VoiceManifestLine]:
    """Parse one QuaScript (.qs) file into deterministic VoiceManifestLine records."""
    raw = qs_path.read_text(encoding="utf-8")
    # Preserve line numbering while stripping <script> blocks
    def _blank_script(m: re.Match[str]) -> str:
        return "\n" * m.group(0).count("\n")

    cleaned = SCRIPT_BLOCK_RE.sub(_blank_script, raw)
    lines = cleaned.splitlines()

    chapter_id = qs_path.stem
    scene_id = qs_path.stem
    char_expr: dict[str, str] = {}

    pending_line_id: str | None = None
    pending_play_voice: str | None = None
    pending_voice_act: dict[str, Any] | None = None

    rolling_ctx: list[str] = []
    manifest_lines: list[VoiceManifestLine] = []
    seq = 0

    for lineno, raw_line in enumerate(lines, 1):
        s = raw_line.strip()
        if not s or s.startswith("//") or s.startswith("#"):
            continue

        dm = DECORATOR_RE.match(s)
        if dm:
            name = dm.group("name")
            args = dm.group("args")
            strs = _extract_quoted_strings(args)
            obj = _parse_js_object_lite(args)

            if name in {"Chapter", "AudioChapter", "Node"} and strs:
                chapter_id = strs[0]
            elif name == "Scene" and strs:
                scene_id = strs[0]
            elif name == "HideAllCharacters":
                char_expr.clear()
            elif name == "ShowCharacter" and strs:
                cid = strs[0].lower()
                if "expression" in obj:
                    char_expr[cid] = str(obj["expression"]).lower()
            elif name == "SetExpression" and len(strs) >= 2:
                # QuaEngine syntax: @SetExpression('smile', 'haruka')
                expr, cid = strs[0].lower(), strs[1].lower()
                char_expr[cid] = expr
            elif name == "SetSprite" and len(strs) >= 2:
                # Alternative syntax: @SetSprite('xiao_kui', 'crying')
                cid, expr = strs[0].lower(), strs[1].lower()
                char_expr[cid] = expr
            elif name == "LineId" and strs:
                pending_line_id = strs[0]
            elif name == "PlayVoice" and strs:
                pending_play_voice = strs[0]
            elif name == "VoiceAct":
                pending_voice_act = obj
            continue

        # Dialogue vs Narration line
        sm = SPEAKER_LINE_RE.match(s)
        if sm:
            speaker = sm.group("speaker").strip()
            utterance = sm.group("text").strip()
            is_narration = False
        else:
            speaker = "_narrator"
            utterance = s
            is_narration = True

        if is_narration and not include_narration:
            rolling_ctx.append(utterance[:80])
            pending_line_id = None
            pending_play_voice = None
            pending_voice_act = None
            continue

        spk_key = (speaker_alias_map or {}).get(speaker, _normalize_speaker_alias(speaker))
        expr_state = char_expr.get(spk_key)
        default_act = dict(EXPRESSION_TO_ACTING.get(expr_state or "neutral", EXPRESSION_TO_ACTING["neutral"]))
        resolved_act = dict(default_act)
        if pending_voice_act:
            resolved_act.update(pending_voice_act)

        expanded = _expand_scope_pick(utterance)
        for bkey, bidx, variant_text in expanded:
            seq += 1
            parsed: ParsedQVML = parse_qvml(variant_text)
            if not parsed.subtitle_clean:
                continue
            base_id = pending_line_id or f"{chapter_id}-L{lineno:04d}"
            lid = f"{base_id}-opt{bidx}" if bidx is not None else base_id
            prev_2 = list(rolling_ctx[-2:])
            chash = _compute_content_hash(speaker, variant_text, resolved_act, prev_2, parsed.lang)

            manifest_lines.append(
                VoiceManifestLine(
                    line_id=lid,
                    source_file=qs_path.name,
                    line_number=lineno,
                    chapter_id=chapter_id,
                    scene_id=scene_id,
                    speaker=speaker,
                    is_narration=is_narration,
                    branch_key=bkey,
                    branch_index=bidx,
                    expression_state=expr_state,
                    voice_act=resolved_act,
                    existing_play_voice=pending_play_voice,
                    lang=parsed.lang,
                    qvml_raw=variant_text,
                    subtitle_clean=parsed.subtitle_clean,
                    subtitle_ruby_html=parsed.subtitle_ruby_html,
                    tts_plain=parsed.tts_plain,
                    tts_reading_applied=parsed.tts_reading_applied,
                    events=parsed.events,
                    has_emotion_flip=parsed.has_emotion_flip,
                    segments=[asdict(seg) for seg in parsed.segments],
                    prev_context=prev_2,
                    content_hash=chash,
                )
            )

        rolling_ctx.append(f"{speaker}: {utterance[:80]}" if not is_narration else utterance[:80])
        pending_line_id = None
        pending_play_voice = None
        pending_voice_act = None

    return manifest_lines


def extract_qs_directory(
    scenes_dir: Path,
    *,
    include_narration: bool = False,
) -> dict[str, Any]:
    qs_files = sorted(scenes_dir.rglob("*.qs"))
    all_lines: list[VoiceManifestLine] = []
    for f in qs_files:
        all_lines.extend(extract_qs_file(f, include_narration=include_narration))

    return {
        "schema_version": "1.0",
        "source_dir": str(scenes_dir),
        "num_files": len(qs_files),
        "total_lines": len(all_lines),
        "by_speaker": dict(Counter(l.speaker for l in all_lines).most_common()),
        "by_lang": dict(Counter(l.lang for l in all_lines)),
        "by_inferred_mode": dict(Counter(l.voice_act.get("mode", "normal") for l in all_lines)),
        "branch_expanded_lines": sum(1 for l in all_lines if l.branch_key is not None),
        "lines": [l.to_dict() for l in all_lines],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("target", type=Path, help=".qs file or scenes directory")
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    ap.add_argument("--include-narration", action="store_true")
    args = ap.parse_args()

    if args.target.is_file():
        lines = extract_qs_file(args.target, include_narration=args.include_narration)
        res = {"file": str(args.target), "total_lines": len(lines), "lines": [l.to_dict() for l in lines]}
    else:
        res = extract_qs_directory(args.target, include_narration=args.include_narration)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[qs_extractor] Wrote {res['total_lines']} voice lines -> {args.out}")
    else:
        summary = {k: v for k, v in res.items() if k != "lines"}
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
