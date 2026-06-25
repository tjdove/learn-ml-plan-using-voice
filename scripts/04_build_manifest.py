#!/usr/bin/env python
"""Stage 1d (doc 02): assemble a JSONL manifest of {audio_path, text} pairs from the
segmented clips and their .txt transcripts. Written to MANIFESTS/manifest.jsonl.

Clips with an empty/missing transcript are skipped (and reported) — they'd be noise.

    Usage: scripts/04_build_manifest.py
"""
from __future__ import annotations

import json
import pathlib
import sys

from _config import load_config


def main() -> int:
    cfg = load_config()
    segments = pathlib.Path(cfg["SEGMENTS"])
    manifests = pathlib.Path(cfg["MANIFESTS"])
    manifests.mkdir(parents=True, exist_ok=True)
    out = manifests / "manifest.jsonl"

    clips = sorted(segments.glob("*.wav"))
    if not clips:
        print(f"No clips in {segments} — run the earlier stages first.", file=sys.stderr)
        return 1

    written = no_text = 0
    with out.open("w", encoding="utf-8") as fh:
        for clip in clips:
            txt = clip.with_suffix(".txt")
            text = txt.read_text(encoding="utf-8").strip() if txt.exists() else ""
            if not text:
                no_text += 1
                continue
            rec = {"audio_path": str(clip.resolve()), "text": text}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            written += 1

    print(f"Done: wrote {written} entries to {out}"
          + (f"  (skipped {no_text} clip(s) with no transcript)" if no_text else ""))
    return 0 if written else 1


if __name__ == "__main__":
    raise SystemExit(main())
