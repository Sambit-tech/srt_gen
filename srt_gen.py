#!/usr/bin/env python3
import sys
import argparse
from faster_whisper import WhisperModel


def fmt_time(seconds: float) -> str:
    ms = int(seconds * 1000)
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input")
    p.add_argument("-o", "--output", default="output.srt")
    p.add_argument("-m", "--model", default="base")
    p.add_argument("-l", "--language", default=None)
    args = p.parse_args()

    print(f"Loading model: {args.model}")
    model = WhisperModel(args.model, device="cpu", compute_type="int8")

    print(f"Transcribing: {args.input}")
    segments, info = model.transcribe(
        args.input,
        beam_size=5,
        language=args.language,
        vad_filter=True,
        word_timestamps=True,
    )
    print(f"Language: {info.language} ({info.language_probability:.2f})")

    count = 0
    with open(args.output, "w", encoding="utf-8") as f:
        for seg in segments:
            text = seg.text.strip()
            if not text:
                continue
            count += 1
            f.write(f"{count}\n{fmt_time(seg.start)} --> {fmt_time(seg.end)}\n{text}\n\n")

    print(f"Wrote {count} blocks to {args.output}")


if __name__ == "__main__":
    main()
