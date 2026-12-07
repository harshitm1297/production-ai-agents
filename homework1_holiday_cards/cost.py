"""Calculate Homework 1 costs from one completed ten-image run."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path, help="Path to the run's metrics.json")
    parser.add_argument("--rate", type=float, required=True, help="USD per GPU hour for your run")
    parser.add_argument(
        "--fixed-seconds", type=float, required=True,
        help="Seconds from Endpoint creation to first successful model readiness",
    )
    parser.add_argument("--gpu", default="L40S", help="GPU shown in the Endpoint configuration")
    args = parser.parse_args()
    if args.rate <= 0 or args.fixed_seconds < 0:
        parser.error("Rate must be positive and fixed seconds cannot be negative")

    data = json.loads(args.metrics.read_text(encoding="utf-8"))
    assets = data["assets"]
    if len(assets) != 10:
        parser.error(f"Expected 10 completed assets in one run; found {len(assets)}")
    median_s = statistics.median(a["request_seconds"] for a in assets)
    fixed_cost = args.rate * args.fixed_seconds / 3600
    marginal_cost = args.rate * median_s / 3600
    projected_1000 = fixed_cost / 1000 + marginal_cost
    print(f"Model: {data['model']}")
    print("Modality: Image")
    print("Method: Endpoint")
    print(f"GPU: {args.gpu}")
    print(f"Images in the run: {len(assets)}")
    print(f"Median client request time: {median_s:.3f} s")
    print(f"Fixed startup + load estimate: {args.fixed_seconds:.1f} s = ${fixed_cost:.6f}")
    print(f"Marginal estimate: ${marginal_cost:.6f} per image")
    print(f"Projected cost per image at N=1000: ${projected_1000:.6f}")
    print("Client request time includes network overhead; actual billed usage is in Nebius Billing.")


if __name__ == "__main__":
    main()
