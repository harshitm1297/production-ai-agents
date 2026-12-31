"""Estimate capstone compute charges from Nebius Job running windows and listed rates."""

from __future__ import annotations

import argparse
import json
from datetime import datetime

from run import STATE, cli

# Public on-demand rates for eu-north1; update if Nebius changes its price list.
HOURLY_USD = {
    "gpu-h100-sxm": 4.50,
    "gpu-l40s-a": 1.35 + 8 * 0.01 + 32 * 0.0032,
}


def parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="utrecht-birthday-02")
    args = parser.parse_args()
    jobs = []
    seen = set()
    for path in sorted(STATE.glob("utrecht-*-a*.json")):
        receipt = json.loads(path.read_text(encoding="utf-8"))
        job_id = receipt.get("job_id")
        if not job_id or job_id in seen:
            continue
        seen.add(job_id)
        job = json.loads(cli("ai", "job", "get", job_id, "--format", "json"))
        status = job.get("status", {})
        platform = job["spec"]["platform"]
        started = status.get("started_at")
        finished = status.get("finished_at") or receipt.get("cancel_requested_at")
        seconds = max(0.0, (parse_time(finished) - parse_time(started)).total_seconds()) if started and finished else None
        hourly = HOURLY_USD.get(platform)
        estimate = round(seconds * hourly / 3600, 4) if seconds is not None and hourly is not None else None
        jobs.append({"job_id": job_id, "run_id": receipt["run_id"],
                     "phase": receipt["phase"], "attempt": receipt["attempt"],
                     "state": status.get("state"), "platform": platform,
                     "started_at": started, "finished_at_or_cancel_requested_at": finished,
                     "end_time_source": "job.finished_at" if status.get("finished_at") else
                         "cancel request (minimum duration)" if receipt.get("cancel_requested_at") else None,
                     "running_s": round(seconds, 3) if seconds is not None else None,
                     "on_demand_hourly_usd": hourly,
                     "estimated_compute_usd": estimate})
    completed_estimates = [j["estimated_compute_usd"] for j in jobs
                           if j["estimated_compute_usd"] is not None]
    report = {
        "target_run_id": args.run_id,
        "jobs": jobs,
        "estimated_compute_usd_including_attempts": round(sum(completed_estimates), 4),
        "estimate_is_lower_bound": any(j["end_time_source"] == "cancel request (minimum duration)"
                                       for j in jobs),
        "estimate_complete": all(j["state"] in {"COMPLETED", "ERROR", "FAILED", "CANCELLED"}
                                 and (j["estimated_compute_usd"] is not None or not j["started_at"])
                                 for j in jobs),
        "active_or_unpriced_jobs": [j["job_id"] for j in jobs
                                    if j["estimated_compute_usd"] is None
                                    and j["state"] not in {"COMPLETED", "ERROR", "FAILED", "CANCELLED"}],
        "terminal_jobs_without_running_window": [j["job_id"] for j in jobs
                                                 if j["estimated_compute_usd"] is None
                                                 and j["state"] in {"COMPLETED", "ERROR", "FAILED", "CANCELLED"}],
        "scope": "On-demand compute using Job status.started_at to finished_at; a cancelled Job may use cancel request time as a lower-bound end. Includes pilot, image retries, repair and video Jobs.",
        "excludes": "Object Storage, attached disk, Token Factory API, image edits, taxes and any billing adjustments. Use Nebius usage data for the final invoice total.",
        "price_source": "https://docs.nebius.com/compute/resources/pricing",
    }
    target = STATE / args.run_id / "costs.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"estimated_compute_usd_including_attempts": report["estimated_compute_usd_including_attempts"],
                      "jobs": len(jobs), "active_or_unpriced_jobs": report["active_or_unpriced_jobs"],
                      "terminal_jobs_without_running_window": report["terminal_jobs_without_running_window"]}, indent=2))


if __name__ == "__main__":
    main()
