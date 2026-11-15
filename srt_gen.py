#!/usr/bin/env python3
"""
Accurate Audio/Video to SRT Generator
Usage: python srt_gen.py <input_media_file> [--model large-v3]
"""
import sys
import argparse
from faster_whisper import WhisperModel

def format_time(seconds: float) -> str:
    """Convert seconds to SRT timestamp format (HH:MM:SS,mmm)."""
    millis = int(seconds * 1000)
    hours = millis // 3600000
    minutes = (millis % 3600000) // 60000
    secs = (millis % 60000) // 1000
    ms = millis % 1000
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"

def transcribe_to_srt(media_path: str, output_srt: str, model_size: str = "base"):
    """Transcribe media and write SRT file."""
    print(f"Loading model '{model_size}'...")
    # device="cpu" for GitHub runners; use "cuda" if GPU available
    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    
    print(f"Transcribing: {media_path}")
    segments, info = model.transcribe(media_path, beam_size=5, word_timestamps=True)
    
    # Convert generator to list to reuse if needed[reference:1]
    segments = list(segments) 
    print(f"Detected language: {info.language} (prob: {info.language_probability:.2f})")

    with open(output_srt, "w", encoding="utf-8") as f:
        for i, seg in enumerate(segments, start=1):
            start = format_time(seg.start)
            end = format_time(seg.end)
            text = seg.text.strip()
            f.write(f"{i}\n{start} --> {end}\n{text}\n\n")
    
    print(f"Successfully created: {output_srt}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate SRT from audio/video")
    parser.add_argument("input", help="Input media file (mp3, mp4, wav, etc.)")
    parser.add_argument("--model", default="base", help="Whisper model size (tiny, base, small, medium, large-v3)")
    parser.add_argument("-o", "--output", help="Output SRT filename")
    
    args = parser.parse_args()
    output_file = args.output or args.input.rsplit(".", 1)[0] + ".srt"
    
    transcribe_to_srt(args.input, output_file, args.model)
