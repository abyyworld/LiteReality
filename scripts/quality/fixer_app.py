"""NVIDIA Fixer (github.com/nv-tlabs/Fixer, weights huggingface.co/nvidia/Fixer: Apache-2.0 code,
NVIDIA Open Model License weights) as an ephemeral Modal function: one-step diffusion repair of
splat renders. Pretrained weights only (level 1: no fine-tuning).

    env -u MODAL_TOKEN_ID -u MODAL_TOKEN_SECRET MODAL_IMAGE_BUILDER_VERSION=2025.06 uv run --frozen \
        modal run --env main scripts/quality/fixer_app.py --src DIR_OF_PNGS --dst OUT_DIR

Images are fixed at 1024 x 576 (Fixer's native 16:9 size); other sizes are resized in and back.
`fix_images` is also called from make_room_real.py's progressive loop.
"""
from __future__ import annotations

import io
from pathlib import Path

import modal

# nvcr.io's cosmos-predict2 container needs an NGC login, so the same stack is built here:
# CUDA 12.6, torch 2.6, Transformer Engine 1.13, cosmos-predict2 1.0.9 (as Fixer's Dockerfile).
image = (
    modal.Image.from_registry("nvidia/cuda:12.6.3-cudnn-devel-ubuntu22.04", add_python="3.10")
    .apt_install("git", "build-essential", "clang", "ninja-build", "libgl1", "libglib2.0-0", "ffmpeg")
    .env({"CUDA_HOME": "/usr/local/cuda", "MAX_JOBS": "16", "NVTE_FRAMEWORK": "pytorch",
          "TORCH_CUDA_ARCH_LIST": "8.0;9.0", "NVTE_CUDA_ARCHS": "80;90", "PIP_NO_CACHE_DIR": "1"})
    .pip_install("torch==2.6.0", "torchvision==0.21.0",
                 index_url="https://download.pytorch.org/whl/cu126")
    .pip_install("pybind11", "wheel", "setuptools<75", "packaging", "numpy==1.26.4")
    .run_commands("pip install --no-build-isolation 'transformer_engine[pytorch]==1.13.0'",
                  gpu="H100")
    .pip_install("cosmos-predict2==1.0.9", "lpips", "natsort")
    .run_commands("python -c 'import torch; print(\"ABI\", torch._C._GLIBCXX_USE_CXX11_ABI)'")
    .pip_install("https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/"
                 "flash_attn-2.7.4.post1+cu12torch2.6cxx11abiTRUE-cp310-cp310-linux_x86_64.whl")
    .run_commands(
        "git clone -q https://github.com/nv-tlabs/Fixer /work",
        "python -c \"from huggingface_hub import snapshot_download;"
        " snapshot_download('nvidia/Fixer', local_dir='/work/models')\"",
    )
)
app = modal.App("litereality-fixer")
SIZE = (1024, 576)
NATIVE = {(1024, 576), (1360, 768), (960, 544)}   # sizes Fixer's own script runs at


@app.cls(image=image, gpu="H100", timeout=3600, scaledown_window=120)
class Fixer:
    @modal.enter()
    def load(self):
        import sys

        import torch

        sys.path.insert(0, "/work/src")
        import transformer_engine  # noqa: F401  (the reference script imports it first)
        from pix2pix_turbo_nocond_cosmos_base_faster_tokenizer import Pix2Pix_Turbo

        self.torch = torch
        self.model = Pix2Pix_Turbo(pretrained_path="/work/models/pretrained/pretrained_fixer.pkl",
                                   timestep=250, vae_skip_connection=False, batch_size=1
                                   ).to(device="cuda", dtype=torch.bfloat16)
        self.model.eval()

    @modal.method()
    def fix(self, pngs: list[bytes]) -> list[bytes]:
        from PIL import Image
        from torchvision import transforms

        torch = self.torch
        out = []
        for b in pngs:
            im = Image.open(io.BytesIO(b)).convert("RGB")
            size = im.size
            work = im if size in NATIVE else im.resize(SIZE, Image.BICUBIC)
            x = transforms.Normalize([0.5], [0.5])(transforms.ToTensor()(work))
            x = x.unsqueeze(0).to("cuda", torch.bfloat16)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                y = self.model(x)
            y = (y.float()[0].cpu() * 0.5 + 0.5).clamp(0, 1)
            r = transforms.ToPILImage()(y).resize(size, Image.BICUBIC)
            buf = io.BytesIO()
            r.save(buf, "PNG")
            out.append(buf.getvalue())
        return out


@app.local_entrypoint()
def main(src: str, dst: str):
    files = sorted(Path(src).glob("*.png"))
    res = Fixer().fix.remote([f.read_bytes() for f in files])
    Path(dst).mkdir(parents=True, exist_ok=True)
    for f, b in zip(files, res):
        (Path(dst) / f.name).write_bytes(b)
    print(len(res), "fixed ->", dst)
