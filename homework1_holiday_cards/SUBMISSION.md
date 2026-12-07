# Homework 1 submission draft

Run evidence: `runs/20261207-224647/metrics.json` and ten PNG files in the same folder.

## Question 1 — creative idea

I generated a set of ten watercolor holiday-card illustrations, each featuring a different gift in the same cozy winter style. I chose this idea because the images can become personalized cards when names and greetings are added later as clean text overlays.

## Question 2 — model

`Efficient-Large-Model/Sana_1600M_1024px_diffusers`

## Question 3 — modality

Image

## Question 4 — execution method

Endpoint

## Question 5 — GPU

L40S **(confirm in the Nebius Endpoint configuration before submitting)**

## Question 6 — median generation time

**1.804 seconds** (median of ten client-observed request times). This includes HTTP and image transfer, so it is an approximation of pure model generation time. The first request took 5.740 seconds; the other nine took 1.779–1.860 seconds.

## Question 7 — projected cost per image at N = 1000

**Pending:** obtain the hourly rate actually paid and the seconds from Endpoint creation to successful model readiness. Then run:

```powershell
python cost.py "runs\20261207-224647\metrics.json" --rate <USD-per-hour> --fixed-seconds <seconds>
```

The calculation is `rate / 3600 * (fixed_seconds / 1000 + 1.804)`. The fixed time includes provisioning and model load. Label the value as a projection; Nebius Billing → Usage is the source for actual spend.

## Final checks

- Confirm the Endpoint is STOPPED or deleted.
- Confirm GPU, region, preset, billing type and hourly rate in Nebius.
- Fill in Question 7 with the calculated value.
- Never submit an Endpoint token or promo code.
