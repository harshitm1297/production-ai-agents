"""Write sanitized, reproducible per-input traces and run metrics for the public repo."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from shutil import copyfile

from evaluate import load_rows
from run import HERE, RECORDS, STATE, WORKER_IMAGE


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
    all_metrics = read_json(root / "metrics.json")
    metrics = all_metrics.get("records", {})
    costs = read_json(STATE / args.run_id / "costs.json")
    completed_video_jobs = [job for job in costs.get("jobs", [])
                            if job["run_id"] == args.run_id and job["phase"] == "videos"
                            and job["state"] == "COMPLETED"]
    if len(completed_video_jobs) != 1:
        raise ValueError("Expected one completed Wan Job for per-input cost attribution")
    successful_job = completed_video_jobs[0]
    n = len(load_rows())
    video_total = sum(float(metrics[row["id"]]["video_s"]) for row in load_rows())
    shared_runtime_s = (float(successful_job["running_s"]) - video_total) / n
    successful_cost = float(successful_job["estimated_compute_usd"])
    project_total = float(costs["estimated_compute_usd_including_attempts"])
    other_jobs_share = (project_total - successful_cost) / n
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
        generation_s = float(metrics[ident]["video_s"])
        successful_job_share = successful_cost * (
            generation_s + shared_runtime_s) / float(successful_job["running_s"])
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
            "latency_breakdown": {
                "measured_video_generation_s": generation_s,
                "shared_completed_job_runtime_s": round(shared_runtime_s, 3),
                "batch_model_load_s": all_metrics.get("video_load_s"),
                "note": "Shared runtime includes model load and worker overhead; it is allocated evenly, not observed separately for this input.",
            },
            "compute_cost_allocation": {
                "completed_wan_job_usd": round(successful_job_share, 5),
                "other_project_jobs_usd": round(other_jobs_share, 5),
                "total_estimated_lower_bound_usd": round(successful_job_share + other_jobs_share, 5),
                "method": "Completed Wan Job cost is weighted by measured generation seconds plus equal shared runtime; all other project Job costs are allocated evenly across ten final videos.",
            },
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
    provenance = {
        "run_id": args.run_id,
        "input_manifest_sha256": hashlib.sha256(RECORDS.read_bytes()).hexdigest(),
        "worker_script_sha256": hashlib.sha256((HERE / "worker.py").read_bytes()).hexdigest(),
        "requirements_sha256": hashlib.sha256((HERE / "requirements.txt").read_bytes()).hexdigest(),
        "worker_container_tag": WORKER_IMAGE,
        "image_model": "Efficient-Large-Model/Sana_1600M_1024px_diffusers",
        "video_model": "Wan-AI/Wan2.2-I2V-A14B-Diffusers",
        "historical_model_weight_revision": "not recorded by the 2026 run",
        "selection_manifest_sha256": hashlib.sha256((root / "selection.json").read_bytes()).hexdigest(),
        "selected_keyframe_sha256": {row["id"]: selection[row["id"]]["selected_sha256"]
                                     for row in load_rows()},
    }
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    for name, source in (("report.json", root / "report.json"),
                         ("costs.json", STATE / args.run_id / "costs.json"),
                         ("video_checks.json", STATE / args.run_id / "video_checks.json"),
                         ("agent_decision.json", STATE / args.run_id / "agent_decision.json"),
                         ("agent_events.jsonl", STATE / args.run_id / "agent_events.jsonl"),
                         ("resume_proof.json", STATE / "utrecht-resume-demo" / "resume_proof.json")):
        if source.is_file():
            (output / name).write_bytes(source.read_bytes())
    pilot_run = "utrecht-agent-pilot-01"
    pilot_receipt = read_json(STATE / f"{pilot_run}-images-a1.json")
    pilot_image = STATE / pilot_run / "assets" / "01-human-reveal" / "image.png"
    pilot_events_path = STATE / pilot_run / "agent_events.jsonl"
    if pilot_receipt and pilot_image.is_file() and pilot_events_path.is_file():
        pilot_events = [json.loads(line) for line in pilot_events_path.read_text(encoding="utf-8").splitlines() if line]
        submissions = [event for event in pilot_events if event["tool"] == "submit_sana_images"
                       and event["result"].get("submitted") is True]
        if len(submissions) != 1 or submissions[0]["result"]["job_id"] != pilot_receipt.get("job_id"):
            raise ValueError("Agent pilot submission is not supported by exactly one matching tool event")
        pilot_job = next((job for job in costs["jobs"] if job["job_id"] == pilot_receipt["job_id"]), None)
        if not pilot_job or pilot_job["state"] != "COMPLETED":
            raise ValueError("Agent pilot Job is not complete in the cost evidence")
        sample_path = HERE / "samples" / "agent-pilot-image.png"
        copyfile(pilot_image, sample_path)
        proof = {
            "run_id": pilot_run, "input_id": "01-human-reveal",
            "manifest_sha256": pilot_receipt["manifest_sha256"],
            "job": pilot_job, "object_key": f"{pilot_receipt['prefix']}/01-human-reveal/image.png",
            "image_sha256": hashlib.sha256(pilot_image.read_bytes()).hexdigest(),
            "matches_original_selected_keyframe": pilot_image.read_bytes() ==
                (HERE / "samples" / "selected-keyframes" / "01-human-reveal.png").read_bytes(),
            "agent_tool_events": pilot_events,
            "agent_decision": read_json(STATE / pilot_run / "agent_decision.json"),
            "worker_metrics": read_json(STATE / pilot_run / "assets" / "metrics.json"),
        }
        (output / "agent_pilot_proof.json").write_text(json.dumps(proof, indent=2) + "\n", encoding="utf-8")
    print(f"Published {len(lines)} per-input traces to {output}")


if __name__ == "__main__":
    main()
