#!/usr/bin/env python
"""Stage 1e (doc 02): split the manifest into train/val, holding out ~VAL_FRACTION.

CRITICAL: split BY SOURCE RECORDING, not by random clip. Adjacent clips from the same
recording are near-duplicates; a random split leaks them across train/val and your eval
lies to you. So whole source recordings go entirely to train OR entirely to val.

Source = the clip filename prefix before "__" (set by 02_normalize_segment.sh).
Outputs MANIFESTS/manifest.train.jsonl and manifest.val.jsonl. Deterministic (SPLIT_SEED).

    Usage: scripts/05_split.py
"""
from __future__ import annotations

import json
import pathlib
import random
import sys
from collections import defaultdict

from _config import load_config


def source_of(audio_path: str) -> str:
    stem = pathlib.Path(audio_path).stem
    return stem.split("__", 1)[0] if "__" in stem else stem


def main() -> int:
    cfg = load_config()
    manifests = pathlib.Path(cfg["MANIFESTS"])
    src = manifests / "manifest.jsonl"
    if not src.exists():
        print(f"{src} not found — run 04_build_manifest.py first.", file=sys.stderr)
        return 1

    rows = [json.loads(line) for line in src.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_source: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_source[source_of(r["audio_path"])].append(r)

    sources = sorted(by_source)
    val_frac = float(cfg["VAL_FRACTION"])
    n_val = round(len(sources) * val_frac)

    if len(sources) < 2:
        print(f"WARNING: only {len(sources)} source recording(s) found. A leak-free "
              f"train/val split needs >=2 recordings. Writing all data to train and an "
              f"empty val. Add more source recordings for a trustworthy evaluation.",
              file=sys.stderr)
        n_val = 0
    elif n_val == 0:
        n_val = 1  # ensure at least one held-out source when we have >=2

    rng = random.Random(int(cfg["SPLIT_SEED"]))
    shuffled = sources[:]
    rng.shuffle(shuffled)
    val_sources = set(shuffled[:n_val])

    train = [r for s in sources if s not in val_sources for r in by_source[s]]
    val = [r for s in sources if s in val_sources for r in by_source[s]]

    for name, data in (("manifest.train.jsonl", train), ("manifest.val.jsonl", val)):
        with (manifests / name).open("w", encoding="utf-8") as fh:
            for r in data:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Sources: {len(sources)} total -> {len(val_sources)} val, "
          f"{len(sources) - len(val_sources)} train")
    print(f"Clips:   {len(train)} train / {len(val)} val "
          f"({len(val) / max(len(rows), 1):.0%} held out)")
    print(f"Val sources: {sorted(val_sources) or '(none)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
