"""Nebius Job worker: reuse each GPU model across the entire scene batch.

Injected into the course santa-worker image; /data is the mounted Object Storage bucket.
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

from PIL import Image, ImageEnhance, ImageFilter, ImageOps


def now() -> str:
    return datetime.now(UTC).isoformat()


def save_json(path: Path, value: dict) -> None:
    raw = (json.dumps(value, indent=2) + "\n").encode("utf-8")
    with tempfile.NamedTemporaryFile(suffix=".json") as temp:
        temp.write(raw)
        temp.flush()
        shutil.copyfile(temp.name, path)
    if path.stat().st_size != len(raw):
        raise OSError(f"Incomplete Object Storage write: {path}")


def trace(path: Path, record_id: str, stage: str, event: str) -> None:
    folder = path / record_id
    folder.mkdir(exist_ok=True)
    save_json(folder / f"{stage}-{event}.json", {"at": now(), "record_id": record_id,
                                                "stage": stage, "event": event})


def valid_image(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 1024:
        return False
    try:
        with Image.open(path) as image:
            image.verify()
        return True
    except OSError:
        return False


def valid_video(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 1024:
        return False
    with path.open("rb") as stream:
        return b"ftyp" in stream.read(32)


def landscape_frame(still: Image.Image, size: tuple[int, int]) -> Image.Image:
    """Keep the whole square keyframe visible in a 16:9 frame."""
    rgb = still.convert("RGB")
    backdrop = ImageOps.fit(rgb, size).filter(ImageFilter.GaussianBlur(radius=24))
    backdrop = ImageEnhance.Brightness(backdrop).enhance(0.65)
    foreground = ImageOps.contain(rgb, size)
    backdrop.paste(foreground, ((size[0] - foreground.width) // 2,
                                (size[1] - foreground.height) // 2))
    return backdrop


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
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--stop-after", type=int, default=0,
                        help="For resume evidence: intentionally fail after N new images")
    parser.add_argument("--stage", choices=["image", "video"], required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line]
    rows = rows[: args.max_records]
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    metrics_path = args.out / "metrics.json"
    trace_path = args.out / "traces"
    trace_path.mkdir(exist_ok=True)
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {"records": {}}
    metrics[f"{args.stage}_started_at"] = now()
    metrics["model_image"] = "Efficient-Large-Model/Sana_1600M_1024px_diffusers"
    metrics["model_video"] = "Wan-AI/Wan2.2-I2V-A14B-Diffusers"

    # The course container has batch_inference.py, models.py and the GPU stack installed.
    sys.path.insert(0, "/app")
    import torch

    image_pending = [r for r in rows if not valid_image(args.out / r["id"] / "image.png")] if args.stage == "image" else []
    if image_pending:
        from batch_inference import load_image_model, staged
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
            seed = 2027 + args.seed_offset + int(row["id"].split("-")[0])
            generator = torch.Generator(device="cuda").manual_seed(seed)
            image = image_pipe(prompt=prompt_for(row), **SANA.params, generator=generator).images[0]
            with staged(folder / "image.png") as temp:
                image.save(temp, format="PNG")
            if not valid_image(folder / "image.png"):
                raise OSError(f"Invalid image write for {row['id']}")
            metrics["records"].setdefault(row["id"], {})["image_s"] = round(time.monotonic() - t, 2)
            metrics["records"][row["id"]]["image_finished_at"] = now()
            save_json(metrics_path, metrics)
            trace(trace_path, row["id"], "image", "completed")
            print(f"image {row['id']} finished", flush=True)
            if args.stop_after and i + 1 >= args.stop_after:
                metrics["intentional_interruption_after_images"] = i + 1
                save_json(metrics_path, metrics)
                raise RuntimeError(f"intentional_interruption_after_{i + 1}_images")
        del image_pipe
        gc.collect()
        torch.cuda.empty_cache()

    video_pending = [r for r in rows if not valid_video(args.out / r["id"] / "video.mp4")] if args.stage == "video" else []
    if video_pending:
        from batch_inference import load_video_model, staged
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
                first_frame = landscape_frame(still, WAN_I2V.size)
            with staged(folder / "video_input.png") as temp:
                first_frame.save(temp, format="PNG")
            t = time.monotonic()
            seed = 4040 + args.seed_offset + int(row["id"].split("-")[0])
            generator = torch.Generator(device="cuda").manual_seed(seed)
            frames = video_pipe(image=first_frame, prompt=row["motion"] + " Preserve subjects, outfits and setting. No text or watermarks.", **WAN_I2V.params, generator=generator).frames[0]
            with staged(folder / "video.mp4") as temp:
                export_to_video(frames, str(temp), fps=WAN_I2V.fps)
            if not valid_video(folder / "video.mp4"):
                raise OSError(f"Invalid video write for {row['id']}")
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
