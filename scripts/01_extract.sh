#!/usr/bin/env bash
# Stage 1a (doc 02): batch-extract every source video in RAW/ to mono 16-bit WAV
# at the model's sample rate, written to WAV/. Reuses the system ffmpeg.
#
#   Usage: scripts/01_extract.sh
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/config.sh"

mkdir -p "$WAV"
shopt -s nullglob nocaseglob

count=0
for f in "$RAW"/*.mp4 "$RAW"/*.mov "$RAW"/*.mkv "$RAW"/*.m4a "$RAW"/*.webm; do
    [ -e "$f" ] || continue
    base="$(basename "${f%.*}")"
    out="$WAV/${base}.wav"
    echo "[extract] $(basename "$f") -> ${base}.wav"
    ffmpeg -nostdin -y -loglevel error \
        -i "$f" -vn -ac "$CHANNELS" -ar "$SAMPLE_RATE" -sample_fmt s16 "$out"
    count=$((count + 1))
done

if [ "$count" -eq 0 ]; then
    echo "No source media found in $RAW (expected .mp4/.mov/.mkv/.m4a/.webm)." >&2
    exit 1
fi
echo "Done: extracted $count file(s) to $WAV  (mono, ${SAMPLE_RATE} Hz, s16)"
