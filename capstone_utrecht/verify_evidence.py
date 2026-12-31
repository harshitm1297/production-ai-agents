"""Check that public capstone evidence reconciles without cloud credentials."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from run import HERE


def load(name: str):
    return json.loads((HERE / "evidence" / name).read_text(encoding="utf-8"))


def main() -> None:
    traces = [json.loads(line) for line in (HERE / "evidence" / "input_traces.jsonl")
              .read_text(encoding="utf-8").splitlines() if line]
    assert len(traces) == len({row["input_id"] for row in traces}) == 10
    assert all(row["video_exists"] and row["video_sha256"] for row in traces)
    assert all({event["event"] for event in row["worker_events"]} >= {"started", "completed"}
               for row in traces)
    costs = load("costs.json")
    assert costs["estimate_complete"] and not costs["active_or_unpriced_jobs"]
    allocated = sum(row["compute_cost_allocation"]["total_estimated_lower_bound_usd"]
                    for row in traces)
    assert math.isclose(allocated, costs["estimated_compute_usd_including_attempts"],
                        abs_tol=0.0001)
    assert load("report.json")["slo_met"] is True
    assert load("resume_proof.json")["resume_pass"] is True
    pilot = load("agent_pilot_proof.json")
    assert pilot["job"]["state"] == "COMPLETED"
    submissions = [event["result"] for event in pilot["agent_tool_events"]
                   if event["tool"] == "submit_sana_images"]
    assert len([result for result in submissions if result["submitted"]]) == 1
    assert any(not result["submitted"] for result in submissions)
    sample = HERE / "samples" / "agent-pilot-image.png"
    assert hashlib.sha256(sample.read_bytes()).hexdigest() == pilot["image_sha256"]
    selected = HERE / "samples" / "selected-keyframes" / "01-human-reveal.png"
    assert sample.read_bytes() == selected.read_bytes()
    dashboard = (HERE / "evidence" / "dashboard.html").read_text(encoding="utf-8")
    assert dashboard.count('<tr data-kind="') == 10 and "__RECORD_ROWS__" not in dashboard
    print(f"Verified ten traces, {allocated:.4f} USD allocated, agent pilot and resume proof")


if __name__ == "__main__":
    main()
