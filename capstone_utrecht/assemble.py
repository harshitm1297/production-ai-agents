"""Validate ten Wan clips and concatenate them, optionally adding the original Sound score."""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import imageio_ffmpeg

from evaluate import load_rows
from run import HERE, STATE


def command(*args: str) -> None:
    result = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), *args],
                            capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(result.stderr[-1200:])


def inspect_clip(path: Path) -> dict:
    if not path.is_file() or path.stat().st_size < 1024:
        raise FileNotFoundError(path)
    frames = imageio_ffmpeg.read_frames(str(path))
    try:
        meta = next(frames)
    finally:
        frames.close()
    if tuple(meta["size"]) != (832, 480):
        raise ValueError(f"Unexpected video dimensions for {path.name}: {meta['size']}")
    command("-v", "error", "-i", str(path), "-f", "null", "-")
    return {"bytes": path.stat().st_size, "duration_s": round(meta["duration"], 3),
            "fps": meta["fps"], "size": meta["size"], "decode_ok": True}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="utrecht-birthday-02")
    parser.add_argument("--music", type=Path, help="Original soundtrack WAV saved from Sound")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    root = STATE / args.run_id / "assets"
    records = load_rows()
    clips = [root / row["id"] / "video.mp4" for row in records]
    checks = {row["id"]: inspect_clip(path) for row, path in zip(records, clips)}
    total_s = sum(value["duration_s"] for value in checks.values())
    checks_path = STATE / args.run_id / "video_checks.json"
    checks_path.parent.mkdir(parents=True, exist_ok=True)
    checks_path.write_text(json.dumps({"run_id": args.run_id, "clips": checks,
                                       "total_duration_s": round(total_s, 3)}, indent=2) + "\n")
    if args.validate_only:
        print(f"Validated {len(checks)} clips; total duration {total_s:.2f} seconds")
        return
    output = HERE / "samples" / "utrecht-birthday-story-silent.mp4"
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", encoding="utf-8",
                                     delete=True) as listing:
        for path in clips:
            listing.write(f"file '{path.resolve().as_posix()}'\n")
        listing.flush()
        command("-v", "error", "-y", "-f", "concat", "-safe", "0",
                "-i", listing.name, "-an", "-c:v", "libx264", "-crf", "23",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output))
    print(output)
    if args.music:
        if not args.music.is_file():
            raise FileNotFoundError(args.music)
        scored = HERE / "samples" / "utrecht-birthday-story-with-music.mp4"
        fade_start = max(0.0, total_s - 1.5)
        command("-v", "error", "-y", "-i", str(output), "-stream_loop", "-1",
                "-i", str(args.music), "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
                "-c:a", "aac", "-b:a", "128k", "-af",
                f"volume=0.32,afade=t=out:st={fade_start:.2f}:d=1.5",
                "-t", f"{total_s:.3f}", "-movflags", "+faststart", str(scored))
        print(scored)


if __name__ == "__main__":
    main()
