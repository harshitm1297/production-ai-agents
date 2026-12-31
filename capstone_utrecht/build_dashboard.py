"""Build a self-contained HTML dashboard from public, sanitized run evidence."""

from __future__ import annotations

import html
import json
import math
from collections import defaultdict

from run import HERE

EVIDENCE = HERE / "evidence"


def load_json(name: str):
    return json.loads((EVIDENCE / name).read_text(encoding="utf-8"))


def escape(value: object) -> str:
    return html.escape(str(value))


def money(value: float) -> str:
    return f"${value:.4f}"


def main() -> None:
    traces = [json.loads(line) for line in (EVIDENCE / "input_traces.jsonl")
              .read_text(encoding="utf-8").splitlines() if line]
    costs = load_json("costs.json")
    report = load_json("report.json")
    resume = load_json("resume_proof.json")
    if len(traces) != 10 or report["completed_videos"] != 10:
        raise ValueError("Dashboard requires ten completed traces")
    if not costs["estimate_complete"]:
        raise ValueError("Cost estimate still has active or unpriced running Jobs")
    video_jobs = [job for job in costs["jobs"] if job["phase"] == "videos"
                  and job["run_id"] == report["run_id"] and job["state"] == "COMPLETED"]
    if len(video_jobs) != 1:
        raise ValueError("Expected one completed Wan Job for the final ten clips")
    video_job = video_jobs[0]
    video_cost = float(video_job["estimated_compute_usd"])
    running_s = float(video_job["running_s"])
    total_cost = float(costs["estimated_compute_usd_including_attempts"])
    total_generation_s = sum(float(trace["worker_metrics"]["video_s"]) for trace in traces)
    shared_job_s = max(0.0, running_s - total_generation_s) / len(traces)
    other_project_usd = (total_cost - video_cost) / len(traces)
    if total_generation_s > running_s:
        raise ValueError("Per-clip generation times exceed completed Job runtime")

    entries = []
    for trace in traces:
        generation_s = float(trace["worker_metrics"]["video_s"])
        video_share_usd = video_cost * (generation_s + shared_job_s) / running_s
        allocated_usd = video_share_usd + other_project_usd
        entries.append((trace, generation_s, video_share_usd, allocated_usd))
    if not math.isclose(sum(row[3] for row in entries), total_cost, abs_tol=0.0002):
        raise ValueError("Per-input cost allocations do not reconcile to the Job total")

    max_s = max(row[1] for row in entries)
    rows = []
    for trace, generation_s, video_share_usd, allocated_usd in entries:
        kind = trace["kind"]
        events = sorted(trace.get("worker_events", []), key=lambda event: event.get("at", ""))
        event_lines = "<br>".join(
            f"{escape(event['at'])} · {escape(event['stage'])} {escape(event['event'])}"
            for event in events) or "No worker events"
        rows.append(
            f'<tr data-kind="{escape(kind)}"><td><a href="../samples/selected-keyframes/{escape(trace["input_id"])}.png">'
            f'<img class="thumb" src="../samples/selected-keyframes/{escape(trace["input_id"])}.png" alt="Selected keyframe"></a>'
            f'<strong>{escape(trace["input_id"])}</strong>'
            f'<br><small>{escape(trace["pair"])}</small></td>'
            f'<td>{escape(kind)}</td><td>{escape(trace["selected_image_source"])}</td>'
            f'<td>{escape(trace["human_image_verdict"])}</td>'
            f'<td class="{("retry" if trace["judge_image_verdict"] == "RETRY" else "pass")}">'
            f'{escape(trace["judge_image_verdict"])}</td>'
            f'<td><div class="bar" style="width:{100 * generation_s / max_s:.1f}%"></div>'
            f'{generation_s:.2f} s</td><td>{money(video_share_usd)}</td>'
            f'<td>{money(other_project_usd)}</td><td><strong>{money(allocated_usd)}</strong></td>'
            f'<td><details><summary>Trace</summary><p>{event_lines}</p>'
            f'<p>Selected image SHA256: <code>{escape(trace["selected_image_sha256"])}</code></p>'
            f'<p>Video SHA256: <code>{escape(trace["video_sha256"])}</code></p>'
            f'<p>Video Job: <code>{escape(video_job["job_id"])}</code></p>'
            f'<p>Allocated completed Wan Job time: {generation_s:.2f} s generation + '
            f'{shared_job_s:.2f} s shared load/overhead.</p></details></td></tr>'
        )

    grouped = defaultdict(float)
    job_rows = []
    for job in costs["jobs"]:
        amount = job["estimated_compute_usd"]
        if amount is not None:
            grouped[job["phase"]] += float(amount)
        job_rows.append(
            f'<tr><td><code>{escape(job["job_id"])}</code></td>'
            f'<td>{escape(job["phase"])}</td><td>{escape(job["state"])}</td>'
            f'<td>{escape(job["running_s"] if job["running_s"] is not None else "unavailable")}</td>'
            f'<td>{money(float(amount)) if amount is not None else "unpriced"}</td></tr>'
        )
    phase_rows = "".join(f'<span class="pill">{escape(phase)} {money(amount)}</span>'
                         for phase, amount in sorted(grouped.items()))
    source = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Utrecht birthday media run · dashboard</title>
<style>
:root { color-scheme: light; font-family: system-ui, Segoe UI, sans-serif; background:#f7f5f0; color:#1e2931; }
body { max-width:1420px; margin:auto; padding:24px; } h1 { margin-bottom:4px; } p { line-height:1.55; }
.cards { display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:12px; margin:24px 0; }
.card { background:white; padding:18px; border-radius:14px; box-shadow:0 2px 12px #20304013; }
.card strong { display:block; font-size:1.6rem; color:#165b69; } .card span { font-size:.86rem; color:#52616a; }
section { background:white; border-radius:14px; padding:18px; margin:16px 0; box-shadow:0 2px 12px #20304013; }
.scroll { overflow-x:auto; } table { width:100%; border-collapse:collapse; font-size:.9rem; }
th,td { text-align:left; vertical-align:top; border-bottom:1px solid #e6e9e9; padding:10px 8px; }
th { background:#eff5f3; white-space:nowrap; } small { color:#6b7981; }
.bar { display:block; height:7px; background:#48a698; border-radius:9px; min-width:8px; margin-bottom:5px; }
.thumb { width:52px; height:52px; object-fit:cover; border-radius:6px; float:left; margin-right:8px; }
.retry { color:#a54d1b; font-weight:700; } .pass { color:#198365; font-weight:700; }
.pill { display:inline-block; padding:7px 11px; background:#e9f4f1; border-radius:18px; margin:3px; }
code { overflow-wrap:anywhere; } details { max-width:300px; } details p { font-size:.8rem; }
select { padding:8px; border:1px solid #b7c8c6; border-radius:7px; }
</style></head><body>
<header><h1>Utrecht birthday media run</h1><p>Ten paired human and hamster video records · Nebius Serverless AI · Standard capstone</p></header>
<div class="cards">
<div class="card"><strong>__COMPLETED__ / 10</strong><span>Decodable videos</span></div>
<div class="card"><strong>__P95__ s</strong><span>p95 generation per clip; target ≤600 s</span></div>
<div class="card"><strong>__LOAD__ s</strong><span>Wan model load; shared across the batch</span></div>
<div class="card"><strong>__COST__</strong><span>Project compute lower bound</span></div>
<div class="card"><strong>__UNIT_COST__</strong><span>Allocated compute per accepted video</span></div>
<div class="card"><strong>__AGREEMENT__%</strong><span>Judge–human image agreement</span></div>
</div>
<section><h2>Why each clip took time and incurred cost</h2>
<p>Green bars show measured video generation time. The completed Wan Job's GPU cost is allocated by generation time plus an equal share of its loading and other runtime. All other project Jobs, including image generation, the cancelled video attempt and the resume demonstration, are allocated equally across the ten accepted outputs. These are <strong>estimated accounting allocations</strong>, not measured per-request bills.</p>
<p>The user labelled all ten selected <em>keyframes</em> PASS. Clips passed technical decode checks; there are no separate human video labels. The image judge disagreed on five human scenes. The compute total is a lower bound because the cancelled Job lacks a finish timestamp; storage, disk, model API, image edits and taxes are excluded.</p>
<label for="filter">Show scenes: </label><select id="filter"><option value="all">All</option><option value="human">Human</option><option value="hamster">Hamster</option></select>
<div class="scroll"><table id="records"><thead><tr><th>Input</th><th>Kind</th><th>Keyframe source</th><th>Human image</th><th>Judge image</th><th>Video generation</th><th>Wan Job allocation</th><th>Other Jobs allocation</th><th>Total allocation</th><th>Evidence</th></tr></thead><tbody>__RECORD_ROWS__</tbody></table></div></section>
<section><h2>Job cost and reliability</h2><p>__PHASE_ROWS__</p>
<p>Resume proof: <strong>__RESUME__</strong>. Two finished image hashes were preserved; only the missing third image was generated by the replacement Job.</p>
<div class="scroll"><table><thead><tr><th>Job ID</th><th>Phase</th><th>State</th><th>Running seconds</th><th>Estimated compute</th></tr></thead><tbody>__JOB_ROWS__</tbody></table></div></section>
<section><h2>Method and source</h2><p>Generated by <code>build_dashboard.py</code> from <code>evidence/input_traces.jsonl</code>, <code>evidence/costs.json</code>, <code>evidence/report.json</code> and <code>evidence/resume_proof.json</code>. Input IDs, hashes, model names, Job IDs, worker events and timings remain in those source files. Open this HTML file locally to filter records.</p></section>
<script>document.getElementById('filter').addEventListener('change', function () { const value=this.value; document.querySelectorAll('#records tbody tr').forEach(row => row.hidden = value !== 'all' && row.dataset.kind !== value); });</script>
</body></html>"""
    replacements = {
        "__COMPLETED__": report["completed_videos"],
        "__P95__": report["video_p95_generation_s"],
        "__LOAD__": report["video_model_load_s"],
        "__COST__": money(total_cost),
        "__UNIT_COST__": money(total_cost / len(traces)),
        "__AGREEMENT__": round(100 * report["judge_human_agreement"]),
        "__RECORD_ROWS__": "".join(rows),
        "__PHASE_ROWS__": phase_rows,
        "__RESUME__": "PASS" if resume["resume_pass"] else "FAIL",
        "__JOB_ROWS__": "".join(job_rows),
    }
    for key, value in replacements.items():
        source = source.replace(key, str(value))
    output = EVIDENCE / "dashboard.html"
    output.write_text(source, encoding="utf-8")
    print(f"Built {output}; {len(traces)} traces; allocated {money(total_cost)}")


if __name__ == "__main__":
    main()
