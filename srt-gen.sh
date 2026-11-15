#!/usr/bin/env bash
set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: $0 <input_media> [model] [output_srt] [lang]"
    exit 1
fi

INPUT="$1"
MODEL="${2:-base}"
OUTPUT="${3:-output.srt}"
LANG="${4:-}"

# Install ffmpeg if missing
if ! command -v ffmpeg >/dev/null 2>&1; then
    echo "[INFO] Installing ffmpeg..."
    sudo apt-get update -y && sudo apt-get install -y ffmpeg
fi

# Install faster-whisper if missing
if ! python3 -c "import faster_whisper" >/dev/null 2>&1; then
    echo "[INFO] Installing faster-whisper..."
    pip3 install --quiet faster-whisper || pip3 install --quiet --break-system-packages faster-whisper
fi

LANG_ARG=""
if [ -n "$LANG" ]; then
    LANG_ARG="-l $LANG"
fi

python3 srt_gen.py "$INPUT" -o "$OUTPUT" -m "$MODEL" $LANG_ARG
echo "[DONE] $OUTPUT"
