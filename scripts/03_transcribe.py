#!/usr/bin/env python
"""Stage 1d (doc 02): transcribe each segment clip with Whisper, writing one .txt per
clip alongside it in SEGMENTS/. The transcript is the supervision signal for fine-tuning.

Uses faster-whisper (GPU via CTranslate2). Runs on the 3090 — CUDA_VISIBLE_DEVICES is
pinned by config.sh. Models download into the shared HF cache (HF_HOME), not a custom dir.

    Usage: scripts/03_transcribe.py [--overwrite]
"""
from __future__ import annotations

import argparse
import pathlib
import sys

from _config import load_config


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--overwrite", action="store_true",
                    help="re-transcribe clips that already have a .txt")
    args = ap.parse_args()

    cfg = load_config()
    segments = pathlib.Path(cfg["SEGMENTS"])
    clips = sorted(segments.glob("*.wav"))
    if not clips:
        print(f"No clips in {segments} — run 02_normalize_segment.sh first.", file=sys.stderr)
        return 1

    from faster_whisper import WhisperModel  # imported lazily so --help needs no GPU stack

    model_id = cfg["WHISPER_MODEL"]
    print(f"Loading faster-whisper '{model_id}' on GPU "
          f"(CUDA_VISIBLE_DEVICES={cfg.get('CUDA_VISIBLE_DEVICES')})...")
    model = WhisperModel(model_id, device="cuda", compute_type=cfg["WHISPER_COMPUTE"])

    done = skipped = 0
    for clip in clips:
        txt = clip.with_suffix(".txt")
        if txt.exists() and not args.overwrite:
            skipped += 1
            continue
        segs, _ = model.transcribe(str(clip), language=cfg["WHISPER_LANG"])
        text = " ".join(s.text.strip() for s in segs).strip()
        txt.write_text(text + "\n", encoding="utf-8")
        done += 1
        print(f"[transcribe] {clip.name}: {text[:70]}{'...' if len(text) > 70 else ''}")

    print(f"Done: transcribed {done} clip(s), skipped {skipped} existing. Output in {segments}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
