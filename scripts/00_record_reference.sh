#!/usr/bin/env bash
# Stage 0 helper (doc 02): record a zero-shot *reference* clip from the default mic.
#
# Produces a clean mono 16-bit WAV at the engine's sample rate (Qwen3-TTS = 24 kHz),
# ready to drop into Voicebox as a voice-profile sample for the zero-shot clone test.
# This is NOT dataset prep — it's the single short reference the cloning engine conditions on.
#
#   Usage:  ./scripts/00_record_reference.sh [seconds]   # default 25s
#
# The clip is voice data, so it lands under $VOICE_DATA (outside the repo, untracked).
set -euo pipefail
source "$(dirname "$0")/config.sh"

DUR="${1:-25}"                                   # seconds to record (10-30s is the sweet spot)
REF_DIR="${REF_DIR:-$VOICE_DATA/reference}"
mkdir -p "$REF_DIR"

SRC="$(pactl get-default-source)"
OUT="$REF_DIR/ref_$(date +%Y%m%d_%H%M%S).wav"

echo "Mic:      $SRC"
echo "Format:   ${SAMPLE_RATE} Hz / ${CHANNELS}ch / 16-bit"
echo "Duration: ${DUR}s"
echo "Output:   $OUT"
echo
echo "Tip: speak naturally — a few varied sentences in your normal voice, no background"
echo "     music or other speakers. That's exactly the timbre the clone conditions on."
echo
for n in 3 2 1; do printf '\r  starting in %s... ' "$n"; sleep 1; done
printf '\r  RECORDING — speak now!        \n'

ffmpeg -hide_banner -loglevel error -f pulse -i "$SRC" -t "$DUR" \
  -ac "$CHANNELS" -ar "$SAMPLE_RATE" -sample_fmt s16 "$OUT" -y

echo
echo "Done. Level check (aim: mean roughly -18 to -24 dB, max below -1 dB = no clipping):"
ffmpeg -hide_banner -loglevel info -i "$OUT" -af volumedetect -f null - 2>&1 \
  | grep -iE 'mean_volume|max_volume' | sed 's/.*] //'
echo
echo "Saved → $OUT"
echo "Load this into Voicebox as a voice-profile sample (Qwen3-TTS engine) for the Stage 0 clone."
