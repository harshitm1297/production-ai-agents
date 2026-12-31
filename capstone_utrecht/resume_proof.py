"""Snapshot and verify actual Object Storage outputs across an interrupted Job."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime

from run import STATE


def hashes(root):
    return {folder.name: hashlib.sha256((folder / "image.png").read_bytes()).hexdigest()
            for folder in root.iterdir() if folder.is_dir() and (folder / "image.png").is_file()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["snapshot", "verify"])
    parser.add_argument("--run-id", default="utrecht-resume-demo")
    args = parser.parse_args()
    root = STATE / args.run_id / "assets"
    root.mkdir(parents=True, exist_ok=True)
    before_path = STATE / args.run_id / "before_resume.json"
    current = hashes(root)
    if args.command == "snapshot":
        if before_path.exists():
            raise RuntimeError("Snapshot already exists; preserve the first interruption evidence")
        if not current or len(current) >= 3:
            raise RuntimeError("Expected a partial run with one or two saved images")
        before_path.write_text(json.dumps({"at": datetime.now(UTC).isoformat(),
                                           "image_sha256": current}, indent=2) + "\n")
        print(f"Saved snapshot of {len(current)} completed images")
        return
    before = json.loads(before_path.read_text(encoding="utf-8"))["image_sha256"]
    changed = [ident for ident, digest in before.items() if current.get(ident) != digest]
    added = sorted(set(current) - set(before))
    proof = {"run_id": args.run_id, "before_count": len(before),
             "after_count": len(current), "preserved_ids": sorted(set(before) - set(changed)),
             "new_ids": added, "redrawn_finished_ids": changed,
             "resume_pass": len(current) == 3 and not changed and bool(added)}
    (STATE / args.run_id / "resume_proof.json").write_text(json.dumps(proof, indent=2) + "\n")
    print(json.dumps(proof, indent=2))


if __name__ == "__main__":
    main()
