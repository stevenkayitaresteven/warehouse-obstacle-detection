"""
List the files the in-browser demo (web/index.html) downloads.

The browser version runs the project's own Python code with Pyodide, so it
needs the simulator and perception code, the PPO policy, the ONNX detector
and the real-image asset bank, but none of the datasets or training code.

    python scripts/make_web_manifest.py      # writes web/manifest.json
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

INCLUDE = ("src/", "models/ppo_warehouse_policy.npz", "weights/yolo/best.onnx",
           "assets/sim/")
# Modules that need PyTorch / Gradio and are never imported by the simulation
EXCLUDE = ("src/app/app.py", "src/app/selfcheck.py",
           "src/perception/yolo_detector.py",
           "src/perception/depth_estimator.py",
           "src/perception/live_pipeline.py")


def main():
    files = subprocess.run(["git", "ls-files"], cwd=ROOT, check=True,
                           capture_output=True, text=True).stdout.split()
    keep = [f for f in files if f.startswith(INCLUDE)
            and not f.startswith(EXCLUDE)
            and (not f.startswith("src/") or f.endswith(".py"))]
    size = sum((ROOT / f).stat().st_size for f in keep)
    out = ROOT / "web" / "manifest.json"
    out.write_text(json.dumps({"files": keep, "bytes": size}, indent=0) + "\n")
    print(f"{len(keep)} files, {size / 1e6:.1f} MB -> {out}")


if __name__ == "__main__":
    main()
