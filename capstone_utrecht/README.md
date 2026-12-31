# Utrecht birthday gift: Standard capstone

This fictional birthday story has five paired moments: a human couple and their anthropomorphic hamster counterparts. A taller bearded man gives his shorter girlfriend a canal-side Utrecht house, then gold jewelry. The scenes show the reveal, key, doorway, necklace/bracelet/nose ring, and celebration. Human frames aim for photorealism; hamster frames use storybook art. The target is ten video records in Nebius Object Storage.

## Architecture and provenance

`agent.py` is a PydanticAI multimodal agent using Nebius Token Factory. Its tools inspect assets, labels and Jobs, review images with a vision model, and submit paid image/video Jobs when `--apply` is passed. `run.py` submits asynchronous Nebius GPU Jobs and saves IDs and state in local receipts. `worker.py` runs Sana (`Efficient-Large-Model/Sana_1600M_1024px_diffusers`) for images and Wan (`Wan-AI/Wan2.2-I2V-A14B-Diffusers`) for videos. Every output and per-input trace is saved to Object Storage before proceeding. H100 GPUs were used because L40S capacity was unavailable for this run.

The input manifest is [`records.jsonl`](records.jsonl). The first Sana run is `utrecht-birthday-01`; the repair run is `utrecht-repair-01`. The selected set is `utrecht-birthday-02`. Four selected keyframes came directly from Sana. Six were edited from Sana keyframes with OpenAI imagegen to improve doors, jewelry and celebration details. [`samples/selection.json`](samples/selection.json) gives source runs and SHA256 hashes. The edits are identified separately from the two Nebius GPU media models. See the [contact sheet](samples/keyframes-contact-sheet.jpg).

The first video attempt used a 100 GiB disk and ran out of space while fetching the [126 GB Wan model](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B-Diffusers/tree/main). It was cancelled. The retry configuration uses a 250 GiB disk and a three-hour timeout. A Job can still stop earlier when it completes; watch its status and costs while it runs.

## Setup and reproduction

In Ubuntu/WSL, from this directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py validate
```

Configure the Nebius CLI with your project and set S3-compatible Object Storage credentials for `boto3`. Set `NEBIUS_BUCKET` to your own bucket. Set `TOKEN_FACTORY_API_KEY` (or `NEBIUS_API_KEY`) outside Git for the agent and judge. The model API is `https://api.tokenfactory.nebius.com/v1`; the object endpoint is `https://storage.<region>.nebius.cloud`. Never commit credentials or tokens.

The ten selected keyframes are included under [`samples/selected-keyframes`](samples/selected-keyframes). A fresh clone can verify their hashes without cloud access:

```bash
python prepare.py --from-samples --check-only --run-id utrecht-sample-check
python make_evidence.py
```

To upload them to your bucket, omit `--check-only`, supply `--bucket YOUR_BUCKET`, and choose a new run ID. Once all ten IDs in `human_labels.csv` are PASS, submit `python run.py videos --run-id YOUR_RUN --bucket YOUR_BUCKET`. Inspect with `python run.py status --run-id YOUR_RUN --phase videos`; download after termination with `python run.py fetch --run-id YOUR_RUN --phase videos`. Attempt 2 uses the same run ID and `--attempt 2`; the worker skips valid assets. Do not start a replacement while the earlier Job is active.

For the historical run, the video Job was submitted under an assistant preflight gate before human labels arrived; its receipt says `assistant-preflight`. The user subsequently reviewed all ten selected images and labelled all ten PASS.

## Evaluation and production checks

Run `python agent.py --help` for agent options. Paid submissions require `--apply`. The user's image labels are in [`human_labels.csv`](human_labels.csv). `python evaluate.py judge --run-id utrecht-birthday-02` scores images with Token Factory Kimi-K3. `python evaluate.py report --run-id utrecht-birthday-02` compares the judge with human labels and reports completion, p95 video generation time and cost per accepted video. On the ten selected images, the human baseline is 10/10 PASS; the judge marked all five hamster frames PASS and all five human frames RETRY, giving 50% judge-human agreement. The disagreement is retained in the report.

See [`evidence/judge_comparison.json`](evidence/judge_comparison.json) for each verdict and reason. The user's explicit ten PASS labels are the final human decision; the judge disagreement remains visible for evaluation.

The SLO is at least 80% completed video records and p95 per-video generation time no more than 600 seconds. Model cold start is reported separately. `python cost_report.py --run-id utrecht-birthday-02` estimates compute from Job running windows and listed on-demand GPU prices. It is not the Nebius invoice: storage, API use, image edits and taxes are excluded.

The completed Wan attempt produced **10/10 decodable clips**, each 832 × 480 at 16 fps, for 50.6 seconds in total. Video model load took 1,054.04 seconds; p95 per-clip generation took 77.94 seconds, so both SLO thresholds passed. See the [silent story preview](samples/utrecht-birthday-story-silent.mp4) and [`evidence/video_checks.json`](evidence/video_checks.json). The preview has no audio track. In the human key clip, the key and hand become less distinct as the camera moves; the original keyframe and user's PASS label remain unchanged.

Across all ten recorded capstone Jobs, including failed provisioning, the cancelled small-disk video attempt and the resume demonstration, the estimated compute lower bound is **$4.5435**, or **$0.454 per human-accepted video**. The cancelled Job has no `finished_at` in Nebius, so its cancellation request time is used as a lower-bound end. See [`evidence/costs.json`](evidence/costs.json) for each Job and the exclusions.

`python publish_evidence.py --run-id utrecht-birthday-02` writes one sanitized trace per input to [`evidence/input_traces.jsonl`](evidence/input_traces.jsonl), joining the selection hash, human and judge verdicts, asynchronous video Job IDs, worker events and timing. Run it again after fetching final assets and writing the evaluation report.

`python assemble.py --run-id utrecht-birthday-02 --validate-only` checks dimensions, duration and full video decode for all ten clips. Without `--validate-only`, it makes a silent story compilation in `samples/`. `--music /path/to/original-track.wav` adds an optional original soundtrack if a WAV is available locally.

## Resume proof

[`resume_demo.jsonl`](resume_demo.jsonl) contains three test inputs. On a new run ID, `--stop-after 2` deliberately interrupts the image worker after two saved images. Snapshot their hashes, then submit attempt 2 to the same prefix. The verifier checks that finished images were not redrawn:

```bash
python run.py images --run-id utrecht-resume-demo --records resume_demo.jsonl --stop-after 2 --bucket YOUR_BUCKET
python run.py fetch --run-id utrecht-resume-demo --phase images
python resume_proof.py snapshot
python run.py images --run-id utrecht-resume-demo --records resume_demo.jsonl --attempt 2 --bucket YOUR_BUCKET
python run.py fetch --run-id utrecht-resume-demo --phase images --attempt 2
python resume_proof.py verify
```

Wait for each Job to terminate before the next step. The first Job intentionally ends in FAILED. Keep receipts, traces and `resume_proof.json` as evidence.

The recorded demonstration passed: two images were saved before the intentional failure; attempt 2 added only the third, preserving both original SHA256 hashes. See [`evidence/resume_proof.json`](evidence/resume_proof.json).

## Licence

The source code is released under the repository's [MIT licence](../LICENSE). Model weights and the course worker container retain their own licences. Generated media samples are project examples.
