#!/usr/bin/env python3
"""Unit & real-script integration tests for QVML bilingual compiler & QuaEngine .qs extractor."""

from __future__ import annotations

import tempfile
from pathlib import Path

from .qs_extractor import extract_qs_directory, extract_qs_file
from .qvml import parse_qvml


def test_qvml_zh_and_ja_full() -> None:
    # 1. Japanese Kanji ruby + Ateji + intra-line emotion flip + paralinguistics
    raw_ja = "<whisper>振り向かないで……</whisper> [pause:0.4s] [gasp] <shout>明日{あした}の運命{さだめ}を変えるんだっ！</shout>"
    p = parse_qvml(raw_ja)
    assert p.lang == "ja"
    assert p.has_emotion_flip is True
    assert p.subtitle_clean == "振り向かないで…… 明日の運命を変えるんだっ！"
    assert "<ruby>明日<rt>あした</rt></ruby>" in p.subtitle_ruby_html
    assert "<ruby>運命<rt>さだめ</rt></ruby>" in p.subtitle_ruby_html
    assert p.tts_reading_applied == "振り向かないで…… あしたのさだめを変えるんだっ！"
    assert p.events == ["[pause:0.4s]", "[gasp]"]
    assert len(p.segments) == 2
    assert p.segments[0].span == "whisper" and p.segments[0].pause_after_sec == 0.4
    assert p.segments[1].span == "shout" and "[gasp]" in p.segments[1].leading_events

    # 2. Chinese polyphone override + inline sob/breath
    raw_zh = "[breath] 这场沉重的梦境又一次重{chóng}演…… [sob] <tremble>我真的不能再失去你了。</tremble>"
    pz = parse_qvml(raw_zh)
    assert pz.lang == "zh"
    assert pz.subtitle_clean == "这场沉重的梦境又一次重演…… 我真的不能再失去你了。"
    assert "<ruby>" not in pz.subtitle_ruby_html  # Chinese pinyin must NOT render ugly <ruby> in UI subtitles
    assert len(pz.overrides) == 1 and pz.overrides[0].reading == "chóng" and pz.overrides[0].kind == "pinyin_ipa"
    assert pz.events == ["[breath]", "[sob]"]


def test_qs_decorators_and_branch_expansion() -> None:
    sample_qs = """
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
"""
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "test_scene.qs"
        p.write_text(sample_qs, encoding="utf-8")
        lines = extract_qs_file(p)
        assert len(lines) == 4  # 2 normal + 2 branch-expanded!
        # Expression auto-inference on line 1
        assert lines[0].expression_state == "laugh-soft"
        assert lines[0].voice_act["mode"] == "tease" and lines[0].voice_act["emotion"] == "happy"
        # Explicit @VoiceAct override on line 2
        assert lines[1].line_id == "ch01-hk-002"
        assert lines[1].voice_act["mode"] == "cry_intense" and lines[1].voice_act["intensity"] == 0.95
        assert lines[1].existing_play_voice == "voice/ch01/ch01-hk-002.ogg"
        # Branch expansion + distinct deterministic content hashes
        assert lines[2].branch_key == "verify-notice" and lines[2].branch_index == 0 and lines[2].subtitle_clean == "我去查通知。"
        assert lines[3].branch_key == "verify-notice" and lines[3].branch_index == 1 and lines[3].subtitle_clean == "先看原轨吧。"
        assert lines[2].content_hash != lines[3].content_hash


def test_real_quaengine_demo_extraction() -> None:
    import os
    demo_scenes = Path(
        os.environ.get(
            "QUAENGINE_DEMO_SCENES",
            str(Path(__file__).resolve().parents[2] / "QuaEngine" / "demo" / "src" / "game" / "scenes"),
        )
    )
    if not demo_scenes.exists():
        print("[skip] QuaEngine demo scenes dir not found")
        return
    res = extract_qs_directory(demo_scenes, include_narration=False)
    assert res["num_files"] >= 5
    assert res["total_lines"] >= 100
    # Verify NO raw `${scope.pick` leaked into any extracted TTS line!
    leaked = [l for l in res["lines"] if "${scope.pick" in l["tts_plain"]]
    assert not leaked, f"Unexpanded scope.pick found: {leaked[:2]}"
    print("=== Real QuaEngine Demo Extraction Summary ===")
    print(f"  Scenes scanned      : {res['num_files']} .qs files")
    print(f"  Total dialogue lines: {res['total_lines']} (branch-expanded: {res['branch_expanded_lines']})")
    print(f"  Top speakers        : {list(res['by_speaker'].items())[:6]}")
    print(f"  Inferred act modes  : {res['by_inferred_mode']}")


def main() -> int:
    test_qvml_zh_and_ja_full()
    test_qs_decorators_and_branch_expansion()
    test_real_quaengine_demo_extraction()
    print("\nALL QVML & QUAENGINE .QS EXTRACTOR TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
