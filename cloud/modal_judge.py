"""Deploy the pinned judge. Base URL is the printed host plus `/v1`."""

from __future__ import annotations

import subprocess

import modal

image = (
    modal.Image.debian_slim(python_version="3.11")
    # Same pins as cloud/modal_train.py, and no cu124 index, for the same reason.
    .pip_install(
        "torch==2.15.0",
        "transformers==5.25.0",
        "jinja2==3.1.6",
        "accelerate==1.16.0",
        "fastapi==0.165.0",
        "uvicorn==0.55.0",
    )
    .add_local_file("cloud/judge_server.py", "/root/judge_server.py")
)
app = modal.App("proctor-judge")


@app.function(image=image, gpu="L4", timeout=60 * 60, scaledown_window=180)
@modal.web_server(port=8000, startup_timeout=900)
def serve() -> None:
    subprocess.Popen(["python", "/root/judge_server.py"])
