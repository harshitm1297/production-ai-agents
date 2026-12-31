"""Nebius Job worker: reuse each GPU model across the entire scene batch.

Injected into the course santa-worker image; /data is the mounted Object Storage bucket.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from PIL import Image, ImageOps


def now() -> str:
    return datetime.now(UTC).isoformat()


def save_json(path: Path, value: dict) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def trace(path: Path, record_id: str, stage: str, event: str) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"at": now(), "record_id": record_id,
                                 "stage": stage, "event": event}) + "\n")


def prompt_for(row: dict) -> str:
    setting = (
        "Utrecht, Netherlands, recognisable Dutch canal-side brick townhouse, "
        "small blooming front garden, believable Dutch streetscape, birthday in spring. "
        "The couple's outfits stay consistent: man in navy jacket and cream shirt; "
        "girlfriend in a soft green dress. "
    )
    if row["kind"] == "human":
        style = (
            "Photorealistic editorial photograph, natural anatomy, authentic expressions, "
            "realistic adult fictional couple, soft cinematic daylight, landscape composition. "
        )
    else:
        style = (
            "Whimsical hand-painted storybook illustration of anthropomorphic hamsters, "
            "same navy jacket and cream shirt for the male hamster and same soft green dress "
            "for the female hamster, expressive animal faces, landscape composition. "
        )
    return (
        style + setting + row["shot"] +
        " No readable text, numbers, logos, brand marks, signatures or watermarks."
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-records", type=int, default=10)
    parser.add_argument("--stage", choices=["image", "video"], required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line]
    rows = rows[: args.max_records]
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    metrics_path = args.out / "metrics.json"
    trace_path = args.out / "traces.jsonl"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {"records": {}}
    metrics[f"{args.stage}_started_at"] = now()
    metrics["model_image"] = "Efficient-Large-Model/Sana_1600M_1024px_diffusers"
    metrics["model_video"] = "Wan-AI/Wan2.2-I2V-A14B-Diffusers"

    # The course container has batch_inference.py, models.py and the GPU stack installed.
    sys.path.insert(0, "/app")
    import torch

    image_pending = [r for r in rows if not (args.out / r["id"] / "image.png").is_file()] if args.stage == "image" else []
    if image_pending:
        from batch_inference import load_image_model
        from models import SANA

        loaded_at = time.monotonic()
        image_pipe = load_image_model()
        metrics["image_load_s"] = round(time.monotonic() - loaded_at, 2)
        save_json(metrics_path, metrics)
        for i, row in enumerate(image_pending):
            folder = args.out / row["id"]
            folder.mkdir(exist_ok=True)
            trace(trace_path, row["id"], "image", "started")
            t = time.monotonic()
            seed = 2027 + int(row["id"].split("-")[0])
            generator = torch.Generator(device="cuda").manual_seed(seed)
            image = image_pipe(prompt=prompt_for(row), **SANA.params, generator=generator).images[0]
            temp = folder / "image.tmp.png"
            image.save(temp, format="PNG")
            temp.replace(folder / "image.png")
            metrics["records"].setdefault(row["id"], {})["image_s"] = round(time.monotonic() - t, 2)
            metrics["records"][row["id"]]["image_finished_at"] = now()
            save_json(metrics_path, metrics)
            trace(trace_path, row["id"], "image", "completed")
            print(f"image {row['id']} finished", flush=True)
        del image_pipe
        gc.collect()
        torch.cuda.empty_cache()

    video_pending = [r for r in rows if not (args.out / r["id"] / "video.mp4").is_file()] if args.stage == "video" else []
    if video_pending:
        from batch_inference import load_video_model
        from models import WAN_I2V
        from diffusers.utils import export_to_video

        loaded_at = time.monotonic()
        video_pipe = load_video_model()
        metrics["video_load_s"] = round(time.monotonic() - loaded_at, 2)
        save_json(metrics_path, metrics)
        for row in video_pending:
            folder = args.out / row["id"]
            trace(trace_path, row["id"], "video", "started")
            with Image.open(folder / "image.png") as still:
                first_frame = ImageOps.fit(still.convert("RGB"), WAN_I2V.size)
            t = time.monotonic()
            seed = 4040 + int(row["id"].split("-")[0])
            generator = torch.Generator(device="cuda").manual_seed(seed)
            frames = video_pipe(image=first_frame, prompt=row["motion"] + " Preserve subjects, outfits and setting. No text or watermarks.", **WAN_I2V.params, generator=generator).frames[0]
            temp = folder / "video.tmp.mp4"
            export_to_video(frames, str(temp), fps=WAN_I2V.fps)
            temp.replace(folder / "video.mp4")
            metrics["records"].setdefault(row["id"], {})["video_s"] = round(time.monotonic() - t, 2)
            metrics["records"][row["id"]]["video_finished_at"] = now()
            save_json(metrics_path, metrics)
            trace(trace_path, row["id"], "video", "completed")
            print(f"video {row['id']} finished", flush=True)
        del video_pipe
        gc.collect()
        torch.cuda.empty_cache()
    metrics[f"{args.stage}_finished_at"] = now()
    metrics[f"{args.stage}_worker_runtime_s"] = round(time.monotonic() - started, 2)
    save_json(metrics_path, metrics)


if __name__ == "__main__":
    main()
