"""No-reference image quality scores (pyiqa: MUSIQ, CLIP-IQA, MANIQA, TOPIQ-NR) on a Modal GPU,
for the walkthrough benchmark (walkthrough.py score --modal). CPU scoring on a Mac takes ~1 h.

    env -u MODAL_TOKEN_ID -u MODAL_TOKEN_SECRET uv run --frozen modal run --env main \
        scripts/quality/iqa_app.py --stem results/quality/walkthrough_0_live
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import modal

METRICS = ("musiq", "clipiqa", "maniqa", "topiq_nr")
image = (modal.Image.debian_slim(python_version="3.11")
         .apt_install("libgl1", "libglib2.0-0", "git")
         .pip_install("torch==2.5.1", "torchvision==0.20.1", "pyiqa==0.1.13", "setuptools<70")
         .run_commands("python -c \"import pyiqa; [pyiqa.create_metric(m, device='cpu')"
                       " for m in ('musiq', 'clipiqa', 'maniqa', 'topiq_nr')]\""))
app = modal.App("litereality-iqa")


@app.function(image=image, gpu="L4", timeout=1800)
def score(pngs: dict[str, bytes]) -> dict:
    import pyiqa
    import torch
    from PIL import Image
    from torchvision.transforms.functional import to_tensor

    out: dict = {}
    for m in METRICS:
        f = pyiqa.create_metric(m, device="cuda")
        for k, b in pngs.items():
            x = to_tensor(Image.open(io.BytesIO(b)).convert("RGB"))[None].cuda()
            with torch.no_grad():
                out.setdefault(k, {})[m] = round(float(f(x)), 4)
    return out


@app.local_entrypoint()
def main(stem: str):
    files = sorted(Path(stem).glob("*.png"))
    res = score.remote({p.stem: p.read_bytes() for p in files})
    Path(stem + "_raw.json").write_text(json.dumps(res))
    print(len(res), "scored")
