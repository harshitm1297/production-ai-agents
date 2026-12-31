"""Build a selected ten-keyframe set without changing the original Nebius assets."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import boto3
from botocore.exceptions import ClientError
from PIL import Image

from run import HERE, RECORDS, STATE, rows

ORIGINAL_RUN = "utrecht-birthday-01"
FINAL_RUN = "utrecht-birthday-02"
EDIT_DIR = STATE / "utrecht-edits-v1"
EDITED = {
    "05-human-door": "05-human-door.png",
    "06-hamster-door": "06-hamster-door.png",
    "07-human-gold": "07-human-gold.png",
    "08-hamster-gold": "08-hamster-gold-v2.png",
    "09-human-celebration": "09-human-celebration.png",
    "10-hamster-celebration": "10-hamster-celebration.png",
}
EDIT_SOURCES = {
    "05-human-door": "utrecht-repair-01",
    "06-hamster-door": ORIGINAL_RUN,
    "07-human-gold": "utrecht-repair-01",
    "08-hamster-gold": ORIGINAL_RUN,
    "09-human-celebration": ORIGINAL_RUN,
    "10-hamster-celebration": ORIGINAL_RUN,
}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bucket")
    parser.add_argument("--region", default="eu-north1")
    parser.add_argument("--run-id", default=FINAL_RUN)
    parser.add_argument("--from-samples", action="store_true",
                        help="Use the ten checked-in keyframes from a fresh clone")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if not args.check_only and not args.bucket:
        parser.error("--bucket is required unless --check-only is set")
    if args.run_id == ORIGINAL_RUN:
        parser.error("Use a new run ID; original assets must remain intact")
    root = STATE / args.run_id / "assets"
    root.mkdir(parents=True, exist_ok=True)
    prefix = f"runs/capstone-utrecht/{args.run_id}/assets"
    s3 = None if args.check_only else boto3.client(
        "s3", region_name=args.region,
        endpoint_url=f"https://storage.{args.region}.nebius.cloud")
    if s3:
        s3.head_bucket(Bucket=args.bucket)
    selections = []
    sample_manifest = json.loads((HERE / "samples" / "selection.json").read_text(encoding="utf-8")) if args.from_samples else None
    sample_rows = {item["id"]: item for item in sample_manifest["selections"]} if sample_manifest else {}
    for row in rows(RECORDS):
        ident = row["id"]
        if args.from_samples:
            prior = sample_rows[ident]
            chosen = HERE / "samples" / "selected-keyframes" / f"{ident}.png"
            source_run = prior["source_run"]
            source_sha = prior["source_sha256"]
            source_label = prior["source"]
        else:
            source_run = EDIT_SOURCES.get(ident, ORIGINAL_RUN)
            original = STATE / source_run / "assets" / ident / "image.png"
            chosen = EDIT_DIR / EDITED[ident] if ident in EDITED else original
            if not original.is_file():
                raise FileNotFoundError(original)
            source_sha = sha256(original.read_bytes())
            source_label = "OpenAI imagegen edit of Nebius Sana keyframe" if ident in EDITED else "Nebius Sana keyframe"
        if not chosen.is_file():
            raise FileNotFoundError(chosen)
        with Image.open(chosen) as image:
            image.verify()
        raw = chosen.read_bytes()
        if args.from_samples and sha256(raw) != prior["selected_sha256"]:
            raise ValueError(f"Checked-in sample differs from provenance manifest: {ident}")
        target = root / ident / "image.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_file() and sha256(target.read_bytes()) != sha256(raw):
            raise RuntimeError(f"Existing local selection differs: {target}")
        if not target.is_file():
            target.write_bytes(raw)
        key = f"{prefix}/{ident}/image.png"
        if s3:
            try:
                existing = s3.get_object(Bucket=args.bucket, Key=key)["Body"].read()
            except ClientError as exc:
                if exc.response.get("Error", {}).get("Code") not in {"NoSuchKey", "404", "NotFound"}:
                    raise
                existing = None
            if existing is not None and sha256(existing) != sha256(raw):
                raise RuntimeError(f"Existing bucket selection differs: {key}")
            if existing is None:
                s3.put_object(Bucket=args.bucket, Key=key, Body=raw, ContentType="image/png")
        selections.append({
            "id": ident,
            "status": "selected",
            "source": source_label,
            "source_run": source_run,
            "source_sha256": source_sha,
            "selected_sha256": sha256(raw),
            "object_key": key,
        })
    manifest = {
        "run_id": args.run_id,
        "prepared_at": datetime.now(UTC).isoformat(),
        "selection_method": "assistant visual preflight; human evaluation pending",
        "records_sha256": sha256(RECORDS.read_bytes()),
        "selections": selections,
    }
    encoded = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    (root / "selection.json").write_bytes(encoded)
    if s3:
        s3.put_object(Bucket=args.bucket, Key=f"{prefix}/selection.json", Body=encoded,
                      ContentType="application/json")
        print(f"Prepared {len(selections)} versioned images at s3://{args.bucket}/{prefix}")
    else:
        print(f"Validated {len(selections)} versioned images locally at {root}")


if __name__ == "__main__":
    main()
