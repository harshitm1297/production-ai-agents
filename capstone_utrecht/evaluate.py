"""Evaluate generated keyframes against a human-labelled sample and report run metrics."""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import math
import mimetypes
import os
import urllib.request
from pathlib import Path

from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
RECORDS = HERE / "records.jsonl"
LABELS = HERE / "human_labels.csv"
JUDGE_MODEL = "moonshotai/Kimi-K3"


def load_rows() -> list[dict]:
    return [json.loads(s) for s in RECORDS.read_text(encoding="utf-8").splitlines() if s]


def judge_one(image: Path, row: dict, key: str) -> dict:
    mime = mimetypes.guess_type(image.name)[0] or "image/png"
    encoded = base64.b64encode(image.read_bytes()).decode("ascii")
    prompt = (
        "Review this generated keyframe against the brief. Return only JSON with keys "
        "verdict (PASS or RETRY), score (integer 0 to 100), and reason (brief string). "
        "PASS requires: the principal subjects and gifts/house described in the shot, "
        "correct human photorealistic or hamster storybook style, recognisable Utrecht "
        "canal and garden where called for, no readable text or logo, plausible anatomy "
        "and a keyframe suitable for a 5-second video. Do not infer missing elements. "
        f"Brief: {row['shot']} Style: {row['kind']}."
    )
    body = {
        "model": JUDGE_MODEL,
        "temperature": 0,
        "max_tokens": 2000,
        "response_format": {"type": "json_object"},
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}},
        ]}],
    }
    request = urllib.request.Request(
        "https://api.tokenfactory.nebius.com/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        payload = json.load(response)
    raw = payload["choices"][0]["message"].get("content")
    if raw is None:
        raise ValueError(f"Judge returned no content: finish_reason={payload['choices'][0].get('finish_reason')}")
    if isinstance(raw, list):
        raw = "".join(p.get("text", "") for p in raw if isinstance(p, dict))
    raw = raw.strip()
    decoder = json.JSONDecoder()
    result = None
    for position, character in enumerate(raw):
        if character != "{":
            continue
        try:
            candidate, _ = decoder.raw_decode(raw[position:])
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict) and candidate.get("verdict") in {"PASS", "RETRY"}:
            result = candidate
            break
    if result is None:
        raise ValueError("Judge response lacked verdict JSON: "
                         f"finish_reason={payload['choices'][0].get('finish_reason')}, "
                         f"content_length={len(raw)}")
    if result["verdict"] not in {"PASS", "RETRY"}:
        raise ValueError(f"Invalid judge verdict for {row['id']}: {result}")
    result["model"] = JUDGE_MODEL
    result["image"] = str(image)
    return result


def run_judge(run_id: str, env_file: Path | None = None) -> None:
    if env_file:
        load_dotenv(env_file, override=False)
    key = os.getenv("TOKEN_FACTORY_API_KEY")
    if not key:
        key = os.getenv("NEBIUS_API_KEY")
    if not key:
        raise RuntimeError("Set TOKEN_FACTORY_API_KEY in WSL; never put the key in this repository")
    root = HERE / "state" / run_id / "assets"
    reviews_path = root / "judge.json"
    reviews = json.loads(reviews_path.read_text(encoding="utf-8")) if reviews_path.exists() else {}
    errors_path = root / "judge_errors.json"
    errors = json.loads(errors_path.read_text(encoding="utf-8")) if errors_path.exists() else {}
    for row in load_rows():
        image = root / row["id"] / "image.png"
        if not image.is_file():
            print(f"Missing {image}; skipping")
            continue
        image_sha256 = hashlib.sha256(image.read_bytes()).hexdigest()
        if (reviews.get(row["id"], {}).get("image_sha256") == image_sha256
                and reviews[row["id"]].get("model") == JUDGE_MODEL):
            continue
        if (errors.get(row["id"], {}).get("image_sha256") == image_sha256
                and errors[row["id"]].get("model") == JUDGE_MODEL):
            print(row["id"], "unscored (cached judge error)")
            continue
        try:
            reviews[row["id"]] = judge_one(image, row, key)
        except (ValueError, OSError) as exc:
            errors[row["id"]] = {"image_sha256": image_sha256, "model": JUDGE_MODEL,
                                 "error": type(exc).__name__}
            errors_path.write_text(json.dumps(errors, indent=2) + "\n", encoding="utf-8")
            print(row["id"], "unscored", type(exc).__name__)
            continue
        reviews[row["id"]]["image_sha256"] = image_sha256
        reviews_path.write_text(json.dumps(reviews, indent=2) + "\n", encoding="utf-8")
        print(row["id"], reviews[row["id"]]["verdict"])


def list_models(env_file: Path | None = None) -> None:
    if env_file:
        load_dotenv(env_file, override=False)
    key = os.getenv("TOKEN_FACTORY_API_KEY") or os.getenv("NEBIUS_API_KEY")
    if not key:
        raise RuntimeError("Set TOKEN_FACTORY_API_KEY or NEBIUS_API_KEY")
    request = urllib.request.Request(
        "https://api.tokenfactory.nebius.com/v1/models",
        headers={"Authorization": f"Bearer {key}"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = json.load(response)
    for model in payload.get("data", []):
        name = model.get("id", "")
        if any(part in name.lower() for part in ("gemma", "kimi", "nemotron", "glm", "qwen")):
            print(name)


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    i = math.ceil(q * len(ordered)) - 1
    return round(ordered[max(0, i)], 2)


def report(run_id: str, hourly_rate: float | None) -> None:
    root = HERE / "state" / run_id / "assets"
    records = load_rows()
    metrics_path = root / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    review_path = root / "judge.json"
    reviews = json.loads(review_path.read_text(encoding="utf-8")) if review_path.exists() else {}
    labels = {}
    if LABELS.exists():
        with LABELS.open(newline="", encoding="utf-8") as stream:
            labels = {row["id"]: row["human_verdict"].strip().upper()
                      for row in csv.DictReader(stream) if row["human_verdict"].strip()}
    completed = [r["id"] for r in records if (root / r["id"] / "video.mp4").is_file()]
    judged = [(ident, reviews[ident]["verdict"], labels[ident])
              for ident in labels if ident in reviews and labels[ident] in {"PASS", "RETRY"}]
    agreement = sum(pred == human for _, pred, human in judged) / len(judged) if judged else None
    human_pass = sum(v == "PASS" for v in labels.values()) / len(labels) if labels else None
    latencies = [float(v["video_s"]) for v in metrics.get("records", {}).values() if "video_s" in v]
    # Worker runtime excludes provisioning and image-pull overhead. The Nebius bill is authoritative.
    video_worker_hours = float(metrics.get("video_worker_runtime_s", 0)) / 3600
    estimated_video_worker_gpu = round(video_worker_hours * hourly_rate, 2) if hourly_rate is not None else None
    accepted = [ident for ident in completed if labels.get(ident) == "PASS"]
    costs_path = HERE / "state" / run_id / "costs.json"
    costs = json.loads(costs_path.read_text(encoding="utf-8")) if costs_path.exists() else {}
    measured_compute = costs.get("estimated_compute_usd_including_attempts")
    cost_complete = costs.get("estimate_complete", False)
    summary = {
        "run_id": run_id,
        "inputs": len(records), "completed_videos": len(completed),
        "success_rate": round(len(completed) / len(records), 3),
        "video_model_load_s": metrics.get("video_load_s"),
        "video_worker_runtime_s": metrics.get("video_worker_runtime_s"),
        "video_p95_generation_s": percentile(latencies, 0.95),
        "human_labelled": len(labels), "human_quality_baseline_pass_rate": human_pass,
        "judge_labelled_overlap": len(judged), "judge_human_agreement": agreement,
        "estimated_video_worker_gpu_usd_excludes_job_overhead": estimated_video_worker_gpu,
        "estimated_compute_usd_from_job_windows": measured_compute,
        "compute_estimate_complete": cost_complete,
        "compute_estimate_is_lower_bound": costs.get("estimate_is_lower_bound"),
        "estimated_compute_usd_per_human_accepted_video":
            round(measured_compute / len(accepted), 3)
            if measured_compute is not None and cost_complete and accepted else None,
        "slo": {"success_rate_at_least": 0.8, "video_p95_generation_s_at_most": 600},
        "slo_met": len(completed) / len(records) >= 0.8 and
            bool(latencies) and percentile(latencies, 0.95) <= 600,
        "limitations": "Compute estimate uses Nebius Job running windows and excludes storage, attached disk, API, image edits, taxes and billing adjustments. Compare with Nebius billing for actual cost.",
    }
    (root / "report.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["judge", "report", "models"])
    parser.add_argument("--run-id", default="utrecht-birthday-01")
    parser.add_argument("--hourly-rate", type=float)
    parser.add_argument("--env-file", type=Path)
    args = parser.parse_args()
    if args.command == "judge":
        run_judge(args.run_id, args.env_file)
    elif args.command == "models":
        list_models(args.env_file)
    else:
        report(args.run_id, args.hourly_rate)


if __name__ == "__main__":
    main()
