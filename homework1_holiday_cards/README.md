# Homework 1: holiday-card illustrations

This folder contains a ten-image Sana Endpoint run for the [2026 Module 1 homework](https://github.com/DataTalksClub/production-ai-agents-for-media-generation/blob/main/cohorts/2026/homework/01-consistent-media-generation-on-serverless-gpus/homework.md).

## Before running

1. Apply the **Nebius AI Cloud** promo code under Billing and confirm the credit in Transactions. The Token Factory code is not needed for this homework.
2. Create the [Sana Endpoint](https://console.nebius.com/serverless/endpoint/create?template=sana). Record the time you click **Create**. Copy the token before creating the Endpoint; it is shown once. Record the GPU, region, preset, billing type and hourly rate.
3. Wait until the Endpoint is ready. `RUNNING` can precede model readiness. The course notebook's `/v1/models` check verifies readiness. Record when it first succeeds. The difference between Create and readiness is the fixed startup plus load estimate.

## Run ten images

From this directory in PowerShell:

```powershell
python run.py --dry-run
python run.py --check-only
python run.py
```

Enter the Endpoint URL and token when prompted. The token is hidden and is never saved by this script. The run writes ten PNGs and `metrics.json` to a new `runs/<timestamp>/` folder. Each prompt has the same watercolor holiday-card style and a different gift. Each request uses a recorded seed.

**Stop the Endpoint immediately after the run**, including if it fails. A running Endpoint bills while idle. Do not share `metrics.json` if you add private information to it later.

## Calculate the homework answers

Use the GPU hourly price for your region and billing type, and the measured seconds from Create to model readiness:

```powershell
python cost.py "runs\<timestamp>\metrics.json" --rate <USD-per-hour> --fixed-seconds <seconds>
```

The formula is `F/N + c`, where `F = rate * fixed_seconds / 3600` and `c = rate * median_request_seconds / 3600`. `cost.py` reports the projected cost per image at `N=1000`. Endpoint request timing includes network and response transfer, so label it honestly as client-observed latency. For actual spend, check Nebius Billing → Usage.

## Submission

The creative idea: ten personalized holiday-card illustrations featuring different gifts in one consistent watercolor style. The illustration has no generated lettering, so names and greetings could be added cleanly later with a text renderer.

Use your run's numbers for questions 6 and 7. Submit only after checking all ten PNGs and the Endpoint's `STOPPED` status. Never include your token or promo code in the submission or a public post.
