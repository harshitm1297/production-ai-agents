"""Write sanitized, reproducible per-input traces and run metrics for the public repo."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from evaluate import load_rows
from run import HERE, STATE


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="utrecht-birthday-02")
    args = parser.parse_args()
    root = STATE / args.run_id / "assets"
    output = HERE / "evidence"
    output.mkdir(exist_ok=True)
    selection = {item["id"]: item for item in read_json(root / "selection.json").get("selections", [])}
    judge = read_json(root / "judge.json")
    metrics = read_json(root / "metrics.json").get("records", {})
    with (HERE / "human_labels.csv").open(newline="", encoding="utf-8") as stream:
        human = {row["id"]: row["human_verdict"].strip().upper()
                 for row in csv.DictReader(stream)}
    video_receipts = [read_json(path) for path in sorted(STATE.glob(f"{args.run_id}-videos-a*.json"))]
    job_ids = [receipt["job_id"] for receipt in video_receipts if receipt.get("job_id")]
    lines = []
    for row in load_rows():
        ident = row["id"]
        folder = root / "traces" / ident
        events = [read_json(path) for path in sorted(folder.glob("*.json"))] if folder.is_dir() else []
        selected = selection.get(ident, {})
        video = root / ident / "video.mp4"
        item = {
            "run_id": args.run_id, "input_id": ident, "pair": row["pair"], "kind": row["kind"],
            "shot": row["shot"], "motion": row["motion"],
            "selected_image_sha256": selected.get("selected_sha256"),
            "selected_image_source": selected.get("source"),
            "image_model": "Efficient-Large-Model/Sana_1600M_1024px_diffusers",
            "video_model": "Wan-AI/Wan2.2-I2V-A14B-Diffusers",
            "image_object_key": selected.get("object_key"),
            "video_object_key": selected.get("object_key", "").removesuffix("image.png") + "video.mp4",
            "human_image_verdict": human.get(ident),
            "judge_image_verdict": judge.get(ident, {}).get("verdict"),
            "judge_model": judge.get(ident, {}).get("model"),
            "video_job_ids": job_ids,
            "video_exists": video.is_file(),
            "video_sha256": hashlib.sha256(video.read_bytes()).hexdigest() if video.is_file() else None,
            "worker_metrics": metrics.get(ident, {}),
            "worker_events": events,
        }
        lines.append(json.dumps(item, sort_keys=True))
    (output / "input_traces.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    comparison = [
        {"id": row["id"], "kind": row["kind"], "human_verdict": human.get(row["id"]),
         "judge_verdict": judge.get(row["id"], {}).get("verdict"),
         "judge_reason": judge.get(row["id"], {}).get("reason"),
         "judge_model": judge.get(row["id"], {}).get("model")}
        for row in load_rows()
    ]
    (output / "judge_comparison.json").write_text(
        json.dumps(comparison, indent=2) + "\n", encoding="utf-8")
    for name, source in (("report.json", root / "report.json"),
                         ("costs.json", STATE / args.run_id / "costs.json"),
                         ("video_checks.json", STATE / args.run_id / "video_checks.json"),
                         ("agent_decision.json", STATE / args.run_id / "agent_decision.json"),
                         ("agent_events.jsonl", STATE / args.run_id / "agent_events.jsonl"),
                         ("resume_proof.json", STATE / "utrecht-resume-demo" / "resume_proof.json")):
        if source.is_file():
            (output / name).write_bytes(source.read_bytes())
    print(f"Published {len(lines)} per-input traces to {output}")


if __name__ == "__main__":
    main()
