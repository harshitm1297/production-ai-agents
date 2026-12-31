"""Submit, inspect and report the Utrecht capstone's Nebius GPU Jobs.

Run inside the same WSL environment used for Homework 3. No GPU Job is submitted
unless the explicit `pilot`, `images` or `videos` command is given.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECORDS = HERE / "records.jsonl"
STATE = HERE / "state"
WORKER_IMAGE = "docker.io/mnrozhkov/santa-worker:v0.1.0"


def cli(*args: str) -> str:
    result = subprocess.run(["nebius", *args], text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip())
    return result.stdout.strip()


def rows(path: Path = RECORDS, *, full: bool = True) -> list[dict]:
    loaded = [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s]
    assert loaded, "Expected at least one input"
    assert len({r["id"] for r in loaded}) == len(loaded), "Duplicate input ID"
    if full:
        assert len(loaded) == 10, "Expected exactly ten video inputs"
        for pair in {r["pair"] for r in loaded}:
            assert {r["kind"] for r in loaded if r["pair"] == pair} == {"human", "hamster"}
    return loaded


def account(bucket: str) -> tuple[str, str, str]:
    project = cli("config", "get", "parent-id")
    info = json.loads(cli("storage", "bucket", "get-by-name", "--name", bucket,
                          "--parent-id", project, "--format", "json"))
    return project, info["metadata"]["id"], info["status"]["region"]


def receipt_file(run_id: str, phase: str, attempt: int) -> Path:
    return STATE / f"{run_id}-{phase}-a{attempt}.json"


def write_receipt(path: Path, receipt: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def submit(bucket: str, run_id: str, phase: str, attempt: int,
           manifest: Path = RECORDS, seed_offset: int = 0,
           quality_source: str = "human", stop_after: int = 0) -> None:
    import boto3

    if not run_id.replace("-", "").isalnum() or len(run_id) > 24:
        raise ValueError("Run ID must be short ASCII letters, digits and hyphens")
    if stop_after and phase != "images":
        raise ValueError("--stop-after is only for the image resume demonstration")
    records = rows(manifest, full=phase == "videos" or manifest == RECORDS)
    if phase == "videos":
        if quality_source == "human":
            labels_path = HERE / "human_labels.csv"
            import csv
            with labels_path.open(newline="", encoding="utf-8") as stream:
                labels = {r["id"]: r["human_verdict"].strip().upper() for r in csv.DictReader(stream)}
            pending = [r["id"] for r in records if labels.get(r["id"]) != "PASS"]
            if pending:
                raise RuntimeError(f"All ten images need human PASS before video Job. Pending: {pending}")
        elif quality_source == "assistant-preflight":
            selected = STATE / run_id / "assets" / "selection.json"
            if not selected.is_file():
                raise RuntimeError("Run prepare.py before assistant-preflight video submission")
            data = json.loads(selected.read_text(encoding="utf-8"))
            selected_ids = {item["id"] for item in data["selections"] if item["status"] == "selected"}
            if selected_ids != {row["id"] for row in records}:
                raise RuntimeError("Selection manifest must contain all ten video records")
            for item in data["selections"]:
                image = STATE / run_id / "assets" / item["id"] / "image.png"
                if not image.is_file() or hashlib.sha256(image.read_bytes()).hexdigest() != item["selected_sha256"]:
                    raise RuntimeError(f"Selected keyframe changed: {item['id']}")
        else:
            raise ValueError(f"Unknown quality source: {quality_source}")
    manifest_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()
    receipt_path = receipt_file(run_id, phase, attempt)
    if receipt_path.exists():
        saved = json.loads(receipt_path.read_text(encoding="utf-8"))
        if saved["manifest_sha256"] != manifest_hash:
            raise RuntimeError("Manifest changed after submission; use a new run ID")
        print(json.dumps(saved, indent=2))
        print("Existing receipt retained. No duplicate Job submitted.")
        return
    project, bucket_id, region = account(bucket)
    endpoint = f"https://storage.{region}.nebius.cloud"
    boto3.client("s3", endpoint_url=endpoint, region_name=region).head_bucket(Bucket=bucket)
    prefix = f"runs/capstone-utrecht/{run_id}/{'pilot' if phase == 'pilot' else 'assets'}"
    name = f"capstone-{run_id}-{phase}-a{attempt}"
    timeout = {"pilot": "20m", "images": "30m", "videos": "3h"}[phase]
    disk_size = "250Gi" if phase == "videos" else "100Gi"
    max_records = "1" if phase == "pilot" else str(len(records))
    args = (
        f"/inputs/worker.py --manifest /inputs/records.jsonl --out /data/{prefix} "
        f"--max-records {max_records} --seed-offset {seed_offset} "
        f"--stop-after {stop_after} "
        f"--stage {'video' if phase == 'videos' else 'image'}"
    )
    # H100 also runs images: L40S capacity was unavailable for this project.
    gpu_platform = "gpu-h100-sxm"
    gpu_preset = "1gpu-16vcpu-200gb"
    request = [
        "ai", "job", "create", "--parent-id", project, "--name", name,
        "--image", WORKER_IMAGE, "--container-command", "python", "--args", args,
        "--platform", gpu_platform, "--preset", gpu_preset,
        "--disk-size", disk_size, "--timeout", timeout, "--restart-policy", "never",
        "--inject-file", f"{HERE / 'worker.py'}:/inputs/worker.py",
        "--inject-file", f"{manifest}:/inputs/records.jsonl",
        "--volume", f"{bucket_id}:/data:rw",
    ]
    subnet = os.getenv("NEBIUS_SUBNET_ID")
    if subnet:
        request += ["--subnet-id", subnet]
    cli(*request, "--dry-run")
    saved = {
        "run_id": run_id, "phase": phase, "attempt": attempt, "job_name": name, "bucket": bucket,
        "region": region, "prefix": prefix, "manifest_sha256": manifest_hash,
        "state": "intent", "created_at": datetime.now(UTC).isoformat(),
        "timeout": timeout, "disk_size": disk_size, "seed_offset": seed_offset,
        "quality_source": quality_source, "stop_after": stop_after,
    }
    write_receipt(receipt_path, saved)
    # An ambiguous CLI failure leaves an intent receipt for manual reconciliation.
    operation = json.loads(cli(*request, "--async", "--format", "json"))
    saved["job_id"] = operation["resource_id"]
    saved["state"] = "submitted"
    write_receipt(receipt_path, saved)
    print(json.dumps(saved, indent=2))


def status(run_id: str, phase: str, attempt: int) -> dict:
    saved = json.loads(receipt_file(run_id, phase, attempt).read_text(encoding="utf-8"))
    if "job_id" not in saved:
        raise RuntimeError("Intent receipt has no Job ID. Find the Job by name in Nebius before retrying.")
    job = json.loads(cli("ai", "job", "get", saved["job_id"], "--format", "json"))
    state = job["status"]["state"]
    print(json.dumps({"job_id": saved["job_id"], "state": state, "prefix": saved["prefix"]}, indent=2))
    return saved


def fetch(run_id: str, phase: str, attempt: int) -> None:
    import boto3

    saved = status(run_id, phase, attempt)
    s3 = boto3.client("s3", endpoint_url=f"https://storage.{saved['region']}.nebius.cloud",
                      region_name=saved["region"])
    out = STATE / run_id / ("pilot" if phase == "pilot" else "assets")
    out.mkdir(parents=True, exist_ok=True)
    count = 0
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=saved["bucket"], Prefix=saved["prefix"] + "/"):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            relative = key.removeprefix(saved["prefix"] + "/")
            if not relative or relative.startswith("/") or ".." in Path(relative).parts:
                continue
            target = out / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            s3.download_file(saved["bucket"], key, str(target))
            count += 1
    print(f"Downloaded {count} objects into {out}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["validate", "pilot", "images", "videos", "status", "fetch"])
    parser.add_argument("--bucket", default=os.getenv("NEBIUS_BUCKET"))
    parser.add_argument("--run-id", default="utrecht-birthday-01")
    parser.add_argument("--phase", choices=["pilot", "images", "videos"], default="pilot")
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument("--records", type=Path, default=RECORDS)
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--stop-after", type=int, default=0)
    parser.add_argument("--quality-source", choices=["human", "assistant-preflight"],
                        default="human")
    args = parser.parse_args()
    if args.command == "validate":
        selected = rows(args.records, full=args.records == RECORDS)
        print(f"Valid: {len(selected)} scenes")
    elif args.command in ("pilot", "images", "videos"):
        if not args.bucket:
            parser.error("Set NEBIUS_BUCKET or pass --bucket")
        submit(args.bucket, args.run_id, args.command, args.attempt,
               args.records.resolve(), args.seed_offset, args.quality_source,
               args.stop_after)
    elif args.command == "status":
        status(args.run_id, args.phase, args.attempt)
    else:
        fetch(args.run_id, args.phase, args.attempt)


if __name__ == "__main__":
    main()
