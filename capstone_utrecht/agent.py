"""Token Factory agent that inspects, judges, and schedules two Nebius GPU media tools.

Default mode is advisory. `--apply` permits only idempotent Job submissions through
run.py; its quality and receipt checks still apply.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path

from dotenv import load_dotenv
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

from evaluate import JUDGE_MODEL, judge_one, load_rows
from run import HERE, RECORDS, STATE, cli, receipt_file, submit

MODEL = "zai-org/GLM-5.3-Flash"


def now() -> str:
    return datetime.now(UTC).isoformat()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="utrecht-birthday-02")
    parser.add_argument("--bucket", default=os.getenv("NEBIUS_BUCKET"))
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--apply", action="store_true", help="Allow idempotent paid Job submissions")
    parser.add_argument("--question", default="Assess the capstone run and state the next required action.")
    args = parser.parse_args()
    if args.env_file:
        load_dotenv(args.env_file, override=False)
    key = os.getenv("TOKEN_FACTORY_API_KEY") or os.getenv("NEBIUS_API_KEY")
    if not key:
        parser.error("Token Factory key missing; use --env-file or set NEBIUS_API_KEY")
    root = STATE / args.run_id / "assets"
    root.mkdir(parents=True, exist_ok=True)
    events_path = STATE / args.run_id / "agent_events.jsonl"

    def event(tool: str, result: dict) -> dict:
        with events_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"at": now(), "tool": tool, "result": result}) + "\n")
        return result

    model = OpenAIChatModel(
        model_name=MODEL,
        provider=OpenAIProvider(
            base_url="https://api.tokenfactory.nebius.com/v1/",
            api_key=key,
        ),
    )
    agent = Agent(
        name="utrecht_media_agent",
        model=model,
        instructions=(
            "You coordinate a ten-record birthday media project. Call inspect_assets and "
            "inspect_labels before giving a decision. Call inspect_job to check for existing "
            "GPU work. For a visual quality check, call judge_keyframe for one representative "
            "scene. You can use submit_sana_images and submit_wan_videos only when needed. "
            "Never call submit_wan_videos while a video Job is already submitted or running. "
            "Never claim human labels unless inspect_labels shows them. State the next action "
            "and any missing evidence clearly."
        ),
    )

    @agent.tool_plain
    def inspect_assets() -> dict:
        """Count images and videos produced for the ten input records."""
        records = load_rows()
        images = [r["id"] for r in records if (root / r["id"] / "image.png").is_file()]
        videos = [r["id"] for r in records if (root / r["id"] / "video.mp4").is_file()]
        return event("inspect_assets", {
            "images": len(images), "videos": len(videos),
            "missing_images": [r["id"] for r in records if r["id"] not in images],
            "missing_videos": [r["id"] for r in records if r["id"] not in videos],
        })

    @agent.tool_plain
    def inspect_labels() -> dict:
        """Read the user's human image labels and the cached visual judge verdicts."""
        import csv
        with (HERE / "human_labels.csv").open(newline="", encoding="utf-8") as stream:
            labels = {row["id"]: row["human_verdict"].strip().upper()
                      for row in csv.DictReader(stream)}
        judge_path = root / "judge.json"
        reviews = json.loads(judge_path.read_text(encoding="utf-8")) if judge_path.exists() else {}
        return event("inspect_labels", {
            "human_pass": sum(value == "PASS" for value in labels.values()),
            "human_retry": [ident for ident, value in labels.items() if value == "RETRY"],
            "human_missing": [ident for ident, value in labels.items() if not value],
            "judge_verdicts": {ident: review["verdict"] for ident, review in reviews.items()},
        })

    @agent.tool_plain
    def inspect_job() -> dict:
        """Read saved asynchronous Job IDs without starting new GPU work."""
        receipts = []
        for path in sorted(STATE.glob(f"{args.run_id}-*-a*.json")):
            receipt = json.loads(path.read_text(encoding="utf-8"))
            state = receipt["state"]
            if receipt.get("job_id"):
                try:
                    job = json.loads(cli("ai", "job", "get", receipt["job_id"],
                                         "--format", "json"))
                    state = job["status"]["state"]
                except (RuntimeError, KeyError, json.JSONDecodeError):
                    state = "UNKNOWN"
            receipts.append({"phase": receipt["phase"], "attempt": receipt["attempt"],
                             "job_id": receipt.get("job_id"), "state": state})
        return event("inspect_job", {"receipts": receipts})

    @agent.tool_plain
    def judge_keyframe(scene_id: str) -> dict:
        """Use a vision model on one selected image and its scene brief; cache the verdict."""
        records = {row["id"]: row for row in load_rows()}
        if scene_id not in records:
            return event("judge_keyframe", {"error": "unknown scene ID"})
        image = root / scene_id / "image.png"
        if not image.is_file():
            return event("judge_keyframe", {"error": "image missing", "id": scene_id})
        review_file = root / "judge.json"
        reviews = json.loads(review_file.read_text(encoding="utf-8")) if review_file.exists() else {}
        digest = hashlib.sha256(image.read_bytes()).hexdigest()
        saved = reviews.get(scene_id)
        if not saved or saved.get("image_sha256") != digest or saved.get("model") != JUDGE_MODEL:
            try:
                saved = judge_one(image, records[scene_id], key)
            except (ValueError, OSError) as exc:
                return event("judge_keyframe", {"id": scene_id, "error": type(exc).__name__})
            saved["image_sha256"] = digest
            reviews[scene_id] = saved
            review_file.write_text(json.dumps(reviews, indent=2) + "\n", encoding="utf-8")
        return event("judge_keyframe", {"id": scene_id, "verdict": saved["verdict"],
                                       "reason": saved.get("reason"), "model": saved["model"]})

    @agent.tool_plain
    def submit_sana_images(attempt: int = 1) -> dict:
        """Submit an asynchronous Nebius Sana GPU image Job; receipt prevents duplicates."""
        if not args.apply:
            return event("submit_sana_images", {"submitted": False, "reason": "advisory mode"})
        if not args.bucket:
            return event("submit_sana_images", {"submitted": False, "reason": "bucket missing"})
        submit(args.bucket, args.run_id, "images", attempt, RECORDS)
        saved = json.loads(receipt_file(args.run_id, "images", attempt).read_text(encoding="utf-8"))
        return event("submit_sana_images", {"submitted": True, "job_id": saved.get("job_id")})

    @agent.tool_plain
    def submit_wan_videos(attempt: int = 1) -> dict:
        """Submit an asynchronous Nebius Wan video Job after the human quality gate."""
        if not args.apply:
            return event("submit_wan_videos", {"submitted": False, "reason": "advisory mode"})
        if not args.bucket:
            return event("submit_wan_videos", {"submitted": False, "reason": "bucket missing"})
        if all((root / row["id"] / "video.mp4").is_file() for row in load_rows()):
            return event("submit_wan_videos", {"submitted": False, "reason": "all videos already present"})
        for path in STATE.glob(f"{args.run_id}-videos-a*.json"):
            receipt = json.loads(path.read_text(encoding="utf-8"))
            if not receipt.get("job_id"):
                return event("submit_wan_videos", {"submitted": False,
                                                    "reason": "unresolved video intent receipt"})
            try:
                job = json.loads(cli("ai", "job", "get", receipt["job_id"],
                                     "--format", "json"))
                state = job["status"]["state"]
            except (RuntimeError, KeyError, json.JSONDecodeError):
                return event("submit_wan_videos", {"submitted": False,
                                                    "reason": "cannot confirm existing video Job state"})
            if state not in {"COMPLETED", "ERROR", "FAILED", "CANCELLED", "CANCELED"}:
                return event("submit_wan_videos", {"submitted": False,
                                                    "reason": f"video Job already {state}"})
        submit(args.bucket, args.run_id, "videos", attempt, RECORDS, quality_source="human")
        saved = json.loads(receipt_file(args.run_id, "videos", attempt).read_text(encoding="utf-8"))
        return event("submit_wan_videos", {"submitted": True, "job_id": saved.get("job_id")})

    response = agent.run_sync(args.question)
    output = str(response.output)
    decision = {"at": now(), "model": MODEL, "run_id": args.run_id,
                "apply": args.apply, "output": output}
    (STATE / args.run_id / "agent_decision.json").write_text(
        json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
