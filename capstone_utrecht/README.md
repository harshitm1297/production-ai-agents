# Utrecht birthday gift: Standard capstone

**Track:** Standard. Ten five-second silent video records form five paired moments: fictional human couple and matching anthropomorphic hamsters. The story is a birthday surprise in a canal-side Utrecht home and garden, followed by a key, a gold necklace, bracelet and nose ring, and a celebration. Human frames aim for photorealism; hamster frames aim for storybook art. Final editorial soundtrack is a separate step.

This project uses **Sana** on an L40S for keyframes and **Wan2.2 I2V** on an H100 for videos, both via Nebius GPU Jobs. A Nebius Object Storage bucket holds all generated images, videos and worker metrics. `run.py` is the submit/status/fetch tool; `worker.py` is the image/video tool. The input file is [`records.jsonl`](records.jsonl). Each completed asset is saved before the worker starts the next record, so a replacement Job can reuse finished assets. The local receipt records the asynchronous Nebius Job ID and prevents accidental duplicate submission. `evaluate.py` compares Token Factory image reviews with human labels.

## Cost and pilot gate

The runner uses **on-demand GPUs** to avoid uncapped Spot price changes. The pilot makes one *human image* with a 20-minute L40S Job timeout; the image batch has a 30-minute L40S timeout; the video batch has a 60-minute H100 timeout. The listed GPU prices are $1.35/L40S-hour and $4.50/H100-hour, so these time limits imply at most about **$5.63 in GPU charges** if all three Jobs run to timeout. L40S CPU/RAM, storage, Token Factory, taxes and reruns cost extra; the $10 ceiling is a user spending limit, not a cloud billing guarantee. **Check the pilot, current prices and remaining credit before each subsequent Job.** If the human Sana keyframe is insufficiently photorealistic, change the image model/workflow before making ten videos. This code has not been run on Nebius yet.

The video Job stops after one hour even if it has fewer than ten videos. A later replacement Job with `--attempt 2` uses the same object-storage output prefix and skips files already present, but that additional paid run needs a fresh cost check. `run.py` intentionally does not auto-resubmit an ambiguous Job.

## WSL setup

Open Ubuntu/WSL, then change to this directory in your existing clone. Example:

```bash
cd /mnt/c/Users/Harshit\ Mangwani/OneDrive/Documents/Generative_Media_Zoomcamp/submission_repo/capstone_utrecht
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export NEBIUS_BUCKET='YOUR_EXISTING_BUCKET_NAME'
python run.py validate
nebius profile current
nebius config get parent-id
```

Your existing Homework 3 AWS/S3 credentials must be available to `boto3` in this WSL environment. `run.py pilot` checks bucket access before creating a Job. Keep all secrets out of Git.

## Run order

1. Check the [Nebius price page](https://docs.nebius.com/compute/resources/pricing), your account credits, GPU quota, and that no old Endpoint/Job is still active.
2. Submit the one-image pilot: `python run.py pilot --run-id utrecht-birthday-01`.
3. Check: `python run.py status --run-id utrecht-birthday-01 --phase pilot`. When terminal, fetch: `python run.py fetch --run-id utrecht-birthday-01 --phase pilot`.
4. Open `state/utrecht-birthday-01/pilot/01-human-reveal/image.png`. Check adult anatomy, visual realism, Utrecht house/canal/garden, clothing and composition. Inspect Nebius billing. **Do not launch the full batch if the pilot fails.**
5. Submit the ten keyframes: `python run.py images --run-id utrecht-birthday-01`. Poll with `python run.py status --run-id utrecht-birthday-01 --phase images`, then fetch with `python run.py fetch --run-id utrecht-birthday-01 --phase images`.
6. Review all ten images. Fill `human_labels.csv` with `PASS` or `RETRY` and a brief note for each. Check the human realism, animal style, couple consistency, house, canal, garden, and jewellery. If any image fails, revise the prompt/image workflow before spending on video.
7. Set your existing Token Factory key in the shell, without putting it in the repository: `export TOKEN_FACTORY_API_KEY='...'`. Run `python evaluate.py judge --run-id utrecht-birthday-01`. The results are cached in ignored `state/`. Compare these reviews with your human labels.
8. After **all ten** images receive human `PASS`, check billing and submit: `python run.py videos --run-id utrecht-birthday-01`. Poll `python run.py status --run-id utrecht-birthday-01 --phase videos`, then `python run.py fetch --run-id utrecht-birthday-01 --phase videos`. Check that ten `video.mp4` files exist in the bucket and locally.
9. Run `python evaluate.py report --run-id utrecht-birthday-01 --hourly-rate 4.50`. This reports success rate, p95 **video generation** time, human keyframe quality baseline, and judge agreement. Replace the estimated cost with the actual Nebius billing total before submission; the worker-only estimate excludes Job startup and storage.
10. Add an original soft romantic instrumental soundtrack in editing. The ten generated clips are silent source assets. Export a final compilation only after accepting the clips.

## Submission evidence still to collect from the live run

- Nebius Job IDs, statuses and Object Storage paths from the receipt, Job console and bucket.
- Ten playable clips and at least one visual contact sheet.
- Human labels, cached judge verdicts, `report.json`, traces and observed actual cost.
- An interruption/resume demonstration: rerun a stopped Job with the same output prefix after recording which files existed before and verifying they were not regenerated. This needs a controlled extra Job and extra budget; do not do it solely to meet the rubric until the ten-video run is complete.
- Licence, reproducible setup and a public write-up.

## Known limitations

The first implementation uses fixed, reviewed scene plans instead of a live LLM planner. It supplies two media generation stages, persisted Job IDs, Object Storage, a human gate before video, per-input trace events, and an image judge. A full agent decision loop, automatic judge-driven retries, actual bill reconciliation, an executed interruption test, and soundtrack assembly are follow-up work. The runner is deliberately explicit about this so its offline scaffold is not mistaken for completed capstone evidence.
