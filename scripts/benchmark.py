"""Measure model startup and CPU inference in a fresh Codespaces process."""
import argparse
import json
from pathlib import Path
import resource
import time

import numpy as np

from surfacecheck.engine import Engine
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--image", type=Path, required=True, help="Authorized evaluation image in the Codespace")
    parser.add_argument("--max-rss-mib", type=float, default=750)
    parser.add_argument("--max-p95-ms", type=float, default=5000)
    args = parser.parse_args()
    start = time.perf_counter()
    engine = Engine({"MODEL_MODE": "real", "MODEL_PATH": str(args.artifacts / "model.keras"),
                     "MODEL_METADATA_PATH": str(args.artifacts / "metadata.json")})
    engine.load()
    if not engine.ready:
        raise SystemExit("Model startup failed. No benchmark success was recorded.")
    startup = time.perf_counter() - start
    with Image.open(args.image) as source:
        image = source.convert("RGB")
    image.thumbnail((1024, 1024))
    times = []
    for _ in range(12):
        start = time.perf_counter()
        engine.predict(image)
        times.append((time.perf_counter() - start) * 1000)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    p95 = float(np.percentile(times[1:], 95))
    report = {"startup_seconds": startup, "first_inference_ms": times[0],
              "steady_median_ms": float(np.median(times[1:])), "steady_p95_ms": p95,
              "peak_rss_mib": peak, "runs": 12,
              "rss_budget_mib": args.max_rss_mib, "latency_budget_ms": args.max_p95_ms,
              "within_budget": bool(peak <= args.max_rss_mib and p95 <= args.max_p95_ms),
              "environment": "Codespaces CPU; does not establish hosted performance"}
    (args.artifacts / "benchmark.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if not report["within_budget"]:
        raise SystemExit("Configured resource budget exceeded; keep hosted demo mode.")


if __name__ == "__main__":
    main()
