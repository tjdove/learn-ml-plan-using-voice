#!/usr/bin/env bash
# Single source of truth for paths/params used by the Stage 1 dataset-prep scripts.
# Every script (shell + python) sources this — no hardcoded paths live in the scripts.
#
#   Shell:  source "$(dirname "$0")/config.sh"
#   Python: handled by scripts/_config.py, which sources THIS file.
#
# NOTE: voice data and models live OUTSIDE this (public) repo and are never tracked.

# --- Repo + project venv (the only thing that lives in the repo) ---
CONFIG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
REPO_ROOT="$(dirname "$CONFIG_DIR")"
VENV="${VENV:-$REPO_ROOT/.venv}"
PY="${PY:-$VENV/bin/python}"

# --- Voice data tree (OUTSIDE the repo, untracked) ---
VOICE_DATA="${VOICE_DATA:-/home/dove/voice-data}"
RAW="${RAW:-$VOICE_DATA/raw}"             # source MP4s (input)
WAV="${WAV:-$VOICE_DATA/wav}"             # full-length extracted WAVs
SEGMENTS="${SEGMENTS:-$VOICE_DATA/segments}"   # per-utterance clips + transcripts
MANIFESTS="${MANIFESTS:-$VOICE_DATA/manifests}" # jsonl manifests + train/val splits

# --- Audio params (Qwen3-TTS expects 24 kHz mono; confirmed against the Voicebox backend) ---
SAMPLE_RATE="${SAMPLE_RATE:-24000}"
CHANNELS="${CHANNELS:-1}"

# --- Segmentation knobs (doc 02 Stage 1c) ---
SEG_MAX_SECONDS="${SEG_MAX_SECONDS:-12}"      # max clip length before a hard cut
SILENCE_DURATION="${SILENCE_DURATION:-0.6}"   # min silence (s) to treat as a gap
SILENCE_THRESH="${SILENCE_THRESH:--35dB}"     # below this is "silence"
LOUDNORM="${LOUDNORM:-loudnorm=I=-23:LRA=7:TP=-2}"  # EBU R128 target

# --- Transcription (doc 02 Stage 1d) ---
WHISPER_MODEL="${WHISPER_MODEL:-medium}"      # faster-whisper model id (e.g. medium, large-v3)
WHISPER_LANG="${WHISPER_LANG:-en}"
WHISPER_COMPUTE="${WHISPER_COMPUTE:-float16}" # float16 on GPU; use int8 to save VRAM

# --- Train/val split (doc 02 Stage 1e) ---
VAL_FRACTION="${VAL_FRACTION:-0.1}"           # ~10% held out, BY SOURCE recording
SPLIT_SEED="${SPLIT_SEED:-42}"

# --- GPU pinning: ALL voice work runs on the RTX 3090 (24GB), NOT the 3060 desktop GPU ---
# Auto-detect the 3090's index from nvidia-smi; fall back to 0.
if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
    VOICE_GPU="$(nvidia-smi --query-gpu=index,name --format=csv,noheader 2>/dev/null \
        | awk -F', ' '/3090/{print $1; exit}')"
    export CUDA_VISIBLE_DEVICES="${VOICE_GPU:-0}"
fi
