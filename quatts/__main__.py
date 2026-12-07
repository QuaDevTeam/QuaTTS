"""Unified public CLI for QuaTTS QVML & QuaEngine script extraction.

Examples:
  python -m quatts parse "<whisper>振り向かないで……</whisper> [gasp] <shout>明日{あした}へ！</shout>"
  python -m quatts extract ../QuaEngine/demo/src/game/scenes --out manifests/demo.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .qs_extractor import extract_qs_directory, extract_qs_file
from .qvml import parse_qvml


def main() -> int:
    ap = argparse.ArgumentParser(prog="quatts", description="QuaTTS QVML compiler & QuaEngine .qs voice extractor")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_parse = sub.add_parser("parse", help="Parse one QVML line and print JSON breakdown")
    p_parse.add_argument("text")
    p_parse.add_argument("--lang", default=None, choices=["zh", "ja"])

    p_ext = sub.add_parser("extract", help="Extract voice manifest from a .qs file or scenes directory")
    p_ext.add_argument("target", type=Path)
    p_ext.add_argument("--out", type=Path, default=None)
    p_ext.add_argument("--include-narration", action="store_true")

    args = ap.parse_args()
    if args.cmd == "parse":
        print(json.dumps(parse_qvml(args.text, lang=args.lang).to_dict(), ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "extract":
        if args.target.is_file():
            lines = extract_qs_file(args.target, include_narration=args.include_narration)
            res = {"file": str(args.target), "total_lines": len(lines), "lines": [l.to_dict() for l in lines]}
        else:
            res = extract_qs_directory(args.target, include_narration=args.include_narration)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"[quatts] Extracted {res['total_lines']} voice lines -> {args.out}")
        else:
            print(json.dumps({k: v for k, v in res.items() if k != "lines"}, ensure_ascii=False, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
