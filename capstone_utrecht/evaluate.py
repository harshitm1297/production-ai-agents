"""Evaluate generated keyframes against a human-labelled sample and report run metrics."""

from __future__ import annotations

import argparse
import base64
import csv
import json
import math
import mimetypes
import os
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECORDS = HERE / "records.jsonl"
LABELS = HERE / "human_labels.csv"
JUDGE_MODEL = "google/gemma-3-27b-it"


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
        "max_tokens": 240,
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
    raw = payload["choices"][0]["message"]["content"]
    if isinstance(raw, list):
        raw = "".join(p.get("text", "") for p in raw if isinstance(p, dict))
    raw = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    result = json.loads(raw)
    if result["verdict"] not in {"PASS", "RETRY"}:
        raise ValueError(f"Invalid judge verdict for {row['id']}: {result}")
    result["model"] = JUDGE_MODEL
    result["image"] = str(image)
    return result


def run_judge(run_id: str) -> None:
    key = os.getenv("TOKEN_FACTORY_API_KEY")
    if not key:
        raise RuntimeError("Set TOKEN_FACTORY_API_KEY in WSL; never put the key in this repository")
    root = HERE / "state" / run_id / "assets"
    reviews_path = root / "judge.json"
    reviews = json.loads(reviews_path.read_text(encoding="utf-8")) if reviews_path.exists() else {}
    for row in load_rows():
        if row["id"] in reviews:
            continue
        image = root / row["id"] / "image.png"
        if not image.is_file():
            print(f"Missing {image}; skipping")
            continue
        reviews[row["id"]] = judge_one(image, row, key)
        reviews_path.write_text(json.dumps(reviews, indent=2) + "\n", encoding="utf-8")
        print(row["id"], reviews[row["id"]]["verdict"])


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
    image_worker_hours = float(metrics.get("image_worker_runtime_s", 0)) / 3600
    video_worker_hours = float(metrics.get("video_worker_runtime_s", 0)) / 3600
    # Worker runtime excludes the Job's provision/image pull overhead. The Nebius bill is authoritative.
    estimated_worker_gpu = round(image_worker_hours * 1.35 + video_worker_hours * hourly_rate, 2) if hourly_rate is not None else None
    accepted = [ident for ident in completed if labels.get(ident) == "PASS"]
    summary = {
        "run_id": run_id,
        "inputs": len(records), "completed_videos": len(completed),
        "success_rate": round(len(completed) / len(records), 3),
        "video_p95_generation_s": percentile(latencies, 0.95),
        "human_labelled": len(labels), "human_quality_baseline_pass_rate": human_pass,
        "judge_labelled_overlap": len(judged), "judge_human_agreement": agreement,
        "estimated_worker_gpu_usd_excludes_job_overhead": estimated_worker_gpu,
        "estimated_worker_gpu_usd_per_human_accepted":
            round(estimated_worker_gpu / len(accepted), 3)
            if estimated_worker_gpu is not None and accepted else None,
        "slo": {"success_rate_at_least": 0.8, "video_p95_generation_s_at_most": 600},
        "slo_met": len(completed) / len(records) >= 0.8 and
            bool(latencies) and percentile(latencies, 0.95) <= 600,
        "limitations": "Cost estimate excludes provisioning, image pulling, storage, and API charges. Compare with Nebius billing before claiming actual total cost.",
    }
    (root / "report.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["judge", "report"])
    parser.add_argument("--run-id", default="utrecht-birthday-01")
    parser.add_argument("--hourly-rate", type=float)
    args = parser.parse_args()
    if args.command == "judge":
        run_judge(args.run_id)
    else:
        report(args.run_id, args.hourly_rate)


if __name__ == "__main__":
    main()
