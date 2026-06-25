#!/usr/bin/env bash
# Stage 1b+1c (doc 02): loudness-normalize each full WAV, strip long silences, then cut
# into short per-utterance clips in SEGMENTS/. Clip names keep their SOURCE prefix
# ("<source>__0001.wav") so 05_split.py can split by recording without leakage.
#
#   Usage: scripts/02_normalize_segment.sh
#
# NOTE: this is the doc's naive normalize+silence+fixed-cut pass. If clips come out
# cutting mid-word, swap in a VAD splitter (e.g. silero-vad) — see scripts/README.md.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/config.sh"

mkdir -p "$SEGMENTS"
shopt -s nullglob

count=0
for wav in "$WAV"/*.wav; do
    [ -e "$wav" ] || continue
    base="$(basename "${wav%.wav}")"
    echo "[segment] $base.wav -> ${base}__*.wav"
    # loudnorm -> remove silences longer than SILENCE_DURATION -> hard-cut at SEG_MAX.
    ffmpeg -nostdin -y -loglevel error -i "$wav" \
        -af "${LOUDNORM},silenceremove=stop_periods=-1:stop_duration=${SILENCE_DURATION}:stop_threshold=${SILENCE_THRESH}" \
        -ar "$SAMPLE_RATE" -ac "$CHANNELS" -sample_fmt s16 \
        -f segment -segment_time "$SEG_MAX_SECONDS" -reset_timestamps 1 \
        "$SEGMENTS/${base}__%04d.wav"
    count=$((count + 1))
done

if [ "$count" -eq 0 ]; then
    echo "No WAVs found in $WAV — run 01_extract.sh first." >&2
    exit 1
fi
n_clips=$(find "$SEGMENTS" -name '*.wav' | wc -l)
echo "Done: segmented $count recording(s) into $n_clips clip(s) in $SEGMENTS"
