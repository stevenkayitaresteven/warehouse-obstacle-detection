"""
Hugging Face Space launcher for the full Gradio app (server-side).

Gradio Spaces on Hugging Face need a PRO account. The free way to share the
demo is the static Space built from web/index.html, which runs everything in
the visitor's browser (see "Play with it online" in the README).

The Space holds only this file, requirements.txt and README.md. On start it
downloads the project code, the PPO policy, the ONNX detector and the
real-image assets from the public GitHub repository at a fixed commit, then
starts the same Gradio app that `python app.py` starts locally.

To show a newer version of the project, set the Space variable DEMO_REF
(Settings -> Variables and secrets) to a commit SHA, tag or branch name,
then restart the Space.
"""

from __future__ import annotations

import io
import os
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

REPO = "stevenkayitaresteven/warehouse-obstacle-detection"
DEFAULT_REF = "main"   # the deployed Space pins a commit SHA here
REF = os.environ.get("DEMO_REF", "").strip() or DEFAULT_REF

# Only what the demo needs at run time (not the datasets or training code).
KEEP = ("src/", "models/", "weights/yolo/best.onnx", "assets/sim/",
        "results/metrics/", "configs/")

HERE = Path(__file__).resolve().parent
PROJECT = HERE / "project"

# Limits for a shared public server (read by src/app/app.py).
os.environ.setdefault("DEMO_MAX_RUN_SECONDS", "300")
os.environ.setdefault("DEMO_MAX_BENCH_EPISODES", "40")


def fetch_project() -> Path:
    stamp = PROJECT / ".ref"
    if stamp.exists() and stamp.read_text() == REF:
        return PROJECT
    url = f"https://codeload.github.com/{REPO}/zip/{REF}"
    print(f"Downloading the project ({REF}) from GitHub ...", flush=True)
    with urllib.request.urlopen(url, timeout=120) as r:
        data = r.read()
    shutil.rmtree(PROJECT, ignore_errors=True)
    PROJECT.mkdir(parents=True)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for info in z.infolist():
            parts = info.filename.split("/", 1)   # drop "<repo>-<ref>/"
            if len(parts) < 2 or not parts[1] or info.is_dir():
                continue
            rel = parts[1]
            if not rel.startswith(KEEP):
                continue
            dest = PROJECT / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(z.read(info))
    stamp.write_text(REF)
    print(f"Project ready in {PROJECT}", flush=True)
    return PROJECT


root = fetch_project()
sys.path.insert(0, str(root))
os.chdir(root)

from src.app.app import build_ui  # noqa: E402

demo = build_ui()
demo.queue(default_concurrency_limit=8)

if __name__ == "__main__":
    demo.launch()
