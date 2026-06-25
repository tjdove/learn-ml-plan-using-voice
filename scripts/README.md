# scripts/

Stage 1 dataset-prep pipeline (doc [`02_voice-finetuning-playbook.md`](../docs/02_voice-finetuning-playbook.md)).
Turns raw recordings into a clean, transcribed, leak-free train/val dataset for the LoRA
fine-tune (Stage 2, not in these scripts).

**All inputs and outputs live under `/home/dove/voice-data` — OUTSIDE this repo, untracked.**
Nothing here ever reads from or writes into the repo. Paths and params come from a single
source of truth, [`config.sh`](config.sh), which every script sources (shell directly;
Python via [`_config.py`](_config.py)).

## Conventions

- **GPU:** all GPU work is pinned to the **RTX 3090** (the 3060 drives the desktop).
  `config.sh` auto-detects the 3090's index and exports `CUDA_VISIBLE_DEVICES`.
- **Models:** Whisper models download into the shared HF cache (`HF_HOME=/home/dove/models/hf`).
  No custom cache dirs.
- **Source-aware naming:** segments are named `<source>__0001.wav` so the train/val split can
  group by recording.

## Run order

| # | Script | Does | In → Out |
|---|---|---|---|
| 1 | `01_extract.sh` | extract audio → mono 16-bit WAV @ 24 kHz | `raw/*.mp4` → `wav/*.wav` |
| 2 | `02_normalize_segment.sh` | loudnorm + silence-split into short clips | `wav/*.wav` → `segments/<src>__NNNN.wav` |
| 3 | `03_transcribe.py` | Whisper transcript per clip | `segments/*.wav` → `segments/*.txt` |
| 4 | `04_build_manifest.py` | assemble `{audio_path, text}` JSONL | `segments/*` → `manifests/manifest.jsonl` |
| 5 | `05_split.py` | train/val split **by source recording** | `manifest.jsonl` → `manifest.{train,val}.jsonl` |

```bash
# From the repo root, with the project venv present (see ../SETUP.md):
scripts/01_extract.sh
scripts/02_normalize_segment.sh
.venv/bin/python scripts/03_transcribe.py
.venv/bin/python scripts/04_build_manifest.py
.venv/bin/python scripts/05_split.py
```

## Tunables

Override any default inline, e.g. a more accurate transcription pass:

```bash
WHISPER_MODEL=large-v3 .venv/bin/python scripts/03_transcribe.py
SEG_MAX_SECONDS=10 SILENCE_THRESH=-30dB scripts/02_normalize_segment.sh
```

See [`config.sh`](config.sh) for all knobs (sample rate, segmentation, loudnorm, val
fraction, seed).

## Notes

- **Segmentation is the doc's naive normalize + silence + fixed-cut pass.** If clips come out
  cutting mid-word, swap step 2 for a VAD splitter (e.g. `silero-vad`) — the rest of the
  pipeline is unaffected.
- **`05_split.py` splits by source recording, not random clips** (doc 02 Stage 1e): adjacent
  clips are near-duplicates and would leak across the split. A trustworthy val set needs
  **≥2 source recordings**; with one, the script warns and writes train-only.
