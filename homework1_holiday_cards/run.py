"""Generate ten holiday-card illustrations with the Nebius Sana Endpoint.

Uses only Python's standard library. The Endpoint token is entered with getpass
and is never written to disk or included in the saved run metadata.
"""

from __future__ import annotations

import argparse
import base64
import json
import statistics
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from getpass import getpass
from pathlib import Path

MODEL = "Efficient-Large-Model/Sana_1600M_1024px_diffusers"
GIFTS = (
    "a brass telescope",
    "a wooden toy train",
    "a red bicycle",
    "a plush puppy",
    "a colorful kite",
    "a carved music box",
    "a pair of ice skates",
    "an illustrated storybook",
    "a friendly toy robot",
    "a glass snow globe",
)


def prompt_for(gift: str) -> str:
    return (
        "A warm watercolor holiday card illustration for a child: "
        f"{gift} displayed as a special gift beside a small decorated evergreen tree, "
        "soft falling snow outside a window, glowing golden lights, deep blue and cream "
        "palette, hand-painted storybook texture, gentle and joyful, centered composition, "
        "no people, no faces, no letters, no text, no logo, no watermark"
    )


def post_image(url: str, token: str, prompt: str, seed: int) -> tuple[bytes, float]:
    body = {
        "model": MODEL,
        "prompt": prompt,
        "size": "512x512",
        "n": 1,
        "response_format": "b64_json",
        "num_inference_steps": 20,
        "guidance_scale": 4.5,
        "negative_prompt": "",
        "seed": seed,
    }
    request = urllib.request.Request(
        f"{url}/v1/images/generations",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=300) as response:
        payload = json.load(response)
    elapsed = time.perf_counter() - start
    png = base64.b64decode(payload["data"][0]["b64_json"], validate=True)
    if not png.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("The Endpoint did not return a PNG")
    return png, elapsed


def wait_for_sana(url: str, token: str, deadline_seconds: int = 600) -> None:
    """Check the Sana API before starting a ten-image run."""
    deadline = time.monotonic() + deadline_seconds
    while True:
        request = urllib.request.Request(
            f"{url}/v1/models", headers={"Authorization": f"Bearer {token}"}
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                models = json.load(response)
            names = [item.get("id", "") for item in models.get("data", [])]
            if not names:
                raise ValueError("/v1/models returned no models; check the Endpoint logs")
            if not any("sana" in name.lower() for name in names):
                raise ValueError(
                    f"This Endpoint serves {names}, not Sana. Select the Sana template."
                )
            print(f"Endpoint ready. Models: {', '.join(names)}")
            return
        except urllib.error.HTTPError as error:
            if error.code == 404:
                raise ValueError(
                    "404 at /v1/models: this URL does not expose the Sana API. "
                    "In the Endpoint configuration, check that the container image is "
                    "sana-serve, not nginx or another template, and target port is 8000. "
                    "Copy the public Endpoint URL, not the container image path."
                ) from error
            if error.code in (401, 403):
                raise ValueError("Endpoint authentication failed; check the token") from error
            if error.code not in (429, 502, 503, 504):
                raise
            print(f"Model is not ready yet (HTTP {error.code}); waiting...", flush=True)
        except urllib.error.URLError as error:
            print(f"Endpoint not reachable yet ({error.reason}); waiting...", flush=True)
        if time.monotonic() >= deadline:
            raise TimeoutError("Sana was not ready after 10 minutes; inspect Endpoint logs")
        time.sleep(5)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Print prompts without calling Nebius")
    parser.add_argument("--check-only", action="store_true", help="Check the Sana API without generating images")
    parser.add_argument("--url", help="Endpoint HTTPS URL; prompted if omitted")
    args = parser.parse_args()

    if args.dry_run:
        for i, gift in enumerate(GIFTS, 1):
            print(f"{i:02d}: {prompt_for(gift)}")
        return

    url = (args.url or input("Endpoint HTTPS URL: ")).strip().rstrip("/").removesuffix("/v1")
    if not url.startswith("https://"):
        parser.error("The Endpoint URL must start with https://")
    token = getpass("Endpoint token (hidden): ").strip()
    if not token:
        parser.error("An Endpoint token is required")

    try:
        wait_for_sana(url, token)
    except (ValueError, TimeoutError, urllib.error.HTTPError) as error:
        parser.exit(1, f"Endpoint check failed: {error}\n")
    if args.check_only:
        return

    started_at = datetime.now(timezone.utc).isoformat()
    folder = Path(__file__).parent / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S")
    folder.mkdir(parents=True, exist_ok=False)
    metrics = {
        "model": MODEL,
        "method": "Nebius Serverless AI Endpoint",
        "size": "512x512",
        "steps": 20,
        "guidance_scale": 4.5,
        "started_at_utc": started_at,
        "measure": "End-to-end client request time, including network and response transfer",
        "assets": [],
    }
    metrics_path = folder / "metrics.json"

    try:
        for i, gift in enumerate(GIFTS, 1):
            prompt = prompt_for(gift)
            seed = 1000 + i
            print(f"Generating {i}/10: {gift}...", flush=True)
            png, seconds = post_image(url, token, prompt, seed)
            name = f"card-{i:02d}.png"
            (folder / name).write_bytes(png)
            metrics["assets"].append(
                {"file": name, "gift": gift, "prompt": prompt, "seed": seed,
                 "request_seconds": round(seconds, 3)}
            )
            metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
            print(f"  saved {name} in {seconds:.2f} s", flush=True)
    except (urllib.error.URLError, KeyError, ValueError) as error:
        print(f"Run stopped after {len(metrics['assets'])} successful images: {error}")
        print("Stop the Endpoint in Nebius if you are not immediately retrying.")
        raise SystemExit(1) from error

    metrics["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    metrics["median_request_seconds"] = round(
        statistics.median(a["request_seconds"] for a in metrics["assets"]), 3
    )
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\nTen images saved in: {folder.resolve()}")
    print(f"Median request time: {metrics['median_request_seconds']:.3f} s")
    print("STOP the Endpoint in the Nebius console now, then run cost.py.")


if __name__ == "__main__":
    main()
