"""Modal L4 entry. `modal run cloud/modal_train.py::probe` checks the GPU. Training is `::train`."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import modal

image = (
    modal.Image.debian_slim(python_version="3.11")
    # The original training pins are what the unpinned list resolved to on 2026-12-02 for
    # cp311 on Linux; jinja2 was pinned on 2026-12-09 because apply_chat_template requires it.
    # The cu124 index is gone: its newest torch is 2.6.0, so it no longer chose the build.
    .pip_install(
        "torch==2.15.0",
        "transformers==5.25.0",
        "jinja2==3.1.6",
        "peft==0.22.0",
        "bitsandbytes==0.50.2",
        "trl==1.19.0",
        "datasets==5.2.0",
        "accelerate==1.16.0",
        "pydantic==2.14.4",
    )
    .add_local_dir(
        ".",
        remote_path="/root/proctor",
        ignore=[
            ".venv",
            ".git",
            "artifacts",
            ".worktrees",
            "build",
            "dist",
            "**/__pycache__",
            "**/*.pyc",
        ],
    )
)

app = modal.App("proctor-train")
volume = modal.Volume.from_name("proctor-artifacts", create_if_missing=True)
_PATHS = [
    "/root/proctor/schema",
    "/root/proctor/forge",
    "/root/proctor/oracle",
    "/root/proctor/eval",
    "/root/proctor/baselines/schema_check",
    "/root/proctor/baselines/judge",
    "/root/proctor/model",
]


def _mount_path() -> None:
    for path in reversed(_PATHS):
        if path not in sys.path:
            sys.path.insert(0, path)


@app.function(image=image, gpu="L4", timeout=600)
def probe() -> dict:
    _mount_path()
    from proctor_model.effort import gpu, versions

    return {"gpu": gpu(), "versions": versions()}


@app.function(image=image, gpu="L4", timeout=60 * 60 * 6, volumes={"/artifacts": volume})
def train_seed(seed: int, split: str = "test", population: str = "1.0") -> dict:
    """Train one seed, decode `split`, and return the manifest with the completions text."""
    _mount_path()
    from proctor_model.train import ROOT, train

    dest = Path("/artifacts") / f"seed-{seed}"

    def _keep(adapter_path: Path) -> None:
        if (dest / "adapter").exists():
            shutil.rmtree(dest / "adapter")
        shutil.copytree(adapter_path, dest / "adapter")
        volume.commit()

    payload = train(seed, "qlora-grpo", on_adapter=_keep, eval_split=split, population=population)
    local = ROOT / "artifacts" / "train" / f"seed-{seed}"
    for name in ("manifest.json", f"{split}.completions.jsonl", "grpo.completions.jsonl"):
        shutil.copyfile(local / name, dest / name)
    volume.commit()
    return {"completions": (local / f"{split}.completions.jsonl").read_text(), "manifest": payload}


@app.local_entrypoint()
def main(mode: str = "probe", seed: int = 0, split: str = "test", population: str = "1.0") -> None:
    if mode == "probe":
        print(probe.remote())
        return
    if mode != "train":
        raise SystemExit("mode is probe or train")
    if type(population) is not str or population not in ("1.0", "2.0"):
        raise SystemExit("training population is exactly 1.0 or 2.0")
    for item in (seed,) if seed else (11, 22, 33, 44):
        if population == "2.0":
            if split == "dev" and item != 11:
                raise SystemExit("protocol 2.0 dev pilot is seed 11 only")
            if split not in ("dev", "eval"):
                raise SystemExit("protocol 2.0 decode split is dev or eval")
        out = train_seed.remote(item, split, population)
        if population == "2.0":
            stage = "pilot" if split == "dev" else "train"
            folder = Path("evidence") / "protocol20" / stage / f"seed-{item}"
        else:
            folder = Path("artifacts") / "train" / f"seed-{item}"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{split}.completions.jsonl").write_text(out["completions"])
        text = json.dumps(out["manifest"], indent=2, sort_keys=True) + "\n"
        (folder / "manifest.json").write_text(text)
        print({key: out["manifest"][key] for key in ("model_seed", "eval", "effort")})
