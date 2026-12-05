"""Step 2: MoGe-2 depth for every one of the 693 benchmark frames, once, on one Modal GPU.

    MODAL_IMAGE_BUILDER_VERSION=2025.06 uv run --env-file ~/LiteReality/.env modal run --detach \
        --env main scripts/poses/rooms/depth_moge.py
    # then, when /rooms/moge/done.json exists on the volume:
    uv run --env-file ~/LiteReality/.env modal volume get litereality-poses /rooms/moge/depth.npz ...

Model: MoGe-2 ViT-L, `Ruicheng/moge-2-vitl` (code github.com/microsoft/MoGe MIT, weights
"license: mit"), no focal given (it estimates its own; that estimate is kept per frame as a
by-product). Each frame is fed at 540 x 960 (the 1080 x 1920 photo halved; MoGe works at about
its own token budget anyway) and its depth is sampled onto the scan format's 144 x 256 grid at
the cell centres (nearest), as the video importer does for MapAnything's maps.

Confidence (the scan format's 0/1/2, rgbd and the splat dataset seed only from 2): MoGe-2 has
no confidence output, only a validity mask. So: 0 outside the mask; 1 inside it but within ~2
photo px (at 540) of a depth discontinuity (relative depth step > 5 % between neighbouring
pixels); 2 elsewhere. This depends on the images only, so it is identical for both pose arms.

The depth here is MoGe's own scale; each arm rescales every frame to its world in build_scan.py.

IN : /atrium/frames.tar on volume litereality-poses
OUT: /rooms/moge/depth.npz (names, depth float32 (693, 256, 144), conf uint8, fx_moge, mask_frac),
     /rooms/moge/done.json (timing, GPU, MoGe commit, weights revision, cost estimate)
"""

from __future__ import annotations

import json
import subprocess
import tarfile
import time
from pathlib import Path

import modal

MOGE_REPO = "https://github.com/microsoft/MoGe.git"
MODEL_ID = "Ruicheng/moge-2-vitl"
GPU = ["L4", "A10G"]
FEED = (540, 960)            # (W, H) fed to MoGe
OUT_SIZE = (144, 256)        # (W, H) of depth_/conf_ PNGs
EDGE_REL = 0.05              # relative depth step marking a discontinuity
EDGE_DILATE = 2              # px at FEED

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install("torch==2.8.0", "torchvision==0.23.0", "numpy<2.3", "pillow",
                 "opencv-python-headless<5", "huggingface_hub", "scipy")
    .run_commands(f"git clone {MOGE_REPO} /opt/moge && cd /opt/moge && git rev-parse HEAD "
                  "> /opt/moge_commit && pip install /opt/moge")
)
app = modal.App("rooms-moge", image=image)
vol = modal.Volume.from_name("litereality-poses")


@app.function(gpu=GPU, cpu=4, memory=16384, timeout=3600, volumes={"/vol": vol})
def moge_job():
    import traceback

    t0 = time.time()
    out = Path("/vol/rooms/moge")
    out.mkdir(parents=True, exist_ok=True)
    try:
        _job(out, t0)
    except Exception:  # noqa: BLE001
        (out / "done.json").write_text(json.dumps({"ok": False, "error": traceback.format_exc(),
                                                   "container_seconds": round(time.time() - t0, 1)}))
        vol.commit()
        raise


def _job(out: Path, t0: float):
    import cv2
    import numpy as np
    import torch
    from huggingface_hub import HfApi
    from moge.model.v2 import MoGeModel
    from PIL import Image

    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    print("gpu", gpu, flush=True)
    work = Path("/tmp/frames")
    with tarfile.open("/vol/atrium/frames.tar") as tf:
        tf.extractall(work, filter="data")
    paths = sorted(p for p in work.rglob("*.jpg") if not p.name.startswith("._"))
    if len(paths) != 693:
        raise RuntimeError(f"expected 693 frames, found {len(paths)}")
    info = HfApi().model_info(MODEL_ID)
    t_load = time.time()
    model = MoGeModel.from_pretrained(MODEL_ID).to("cuda").eval()
    t_load = time.time() - t_load
    Wf, Hf = FEED
    Wo, Ho = OUT_SIZE
    xs = np.round((np.arange(Wo) + 0.5) * Wf / Wo - 0.5).astype(int)
    ys = np.round((np.arange(Ho) + 0.5) * Hf / Ho - 0.5).astype(int)
    depth = np.zeros((len(paths), Ho, Wo), np.float32)
    conf = np.zeros((len(paths), Ho, Wo), np.uint8)
    fx = np.zeros(len(paths), np.float64)
    mask_frac = np.zeros(len(paths), np.float64)
    kern = np.ones((2 * EDGE_DILATE + 1, 2 * EDGE_DILATE + 1), np.uint8)
    t_inf = time.time()
    for i, p in enumerate(paths):
        with Image.open(p) as im:
            rgb = np.asarray(im.convert("RGB"))
        if rgb.shape[:2] != (1920, 1080):
            raise RuntimeError(f"{p.name}: {rgb.shape}")
        small = cv2.resize(rgb, FEED, interpolation=cv2.INTER_AREA)
        x = torch.tensor(small / 255.0, dtype=torch.float32, device="cuda").permute(2, 0, 1)
        with torch.no_grad():
            o = model.infer(x, use_fp16=True)
        d = o["depth"].float().cpu().numpy()
        m = o["mask"].cpu().numpy().astype(bool) & np.isfinite(d) & (d > 0)
        d = np.where(m, d, 0.0).astype(np.float32)
        fx[i] = float(o["intrinsics"][0, 0].item()) * 1080.0     # normalised -> 1080-wide px
        mask_frac[i] = float(m.mean())
        with np.errstate(all="ignore"):
            gx = np.abs(np.diff(d, axis=1, append=d[:, -1:])) / np.maximum(d, 1e-6)
            gy = np.abs(np.diff(d, axis=0, append=d[-1:, :])) / np.maximum(d, 1e-6)
        edge = ((gx > EDGE_REL) | (gy > EDGE_REL)) & m
        edge = cv2.dilate(edge.astype(np.uint8), kern) > 0
        edge_cell = cv2.resize(edge.astype(np.float32), OUT_SIZE, interpolation=cv2.INTER_AREA) > 0
        dd = d[ys][:, xs]
        mm = m[ys][:, xs]
        depth[i] = np.where(mm, dd, 0.0)
        conf[i] = np.where(mm, np.where(edge_cell, 1, 2), 0).astype(np.uint8)
        if i % 50 == 0:
            print(f"{i}/{len(paths)} {p.name} fx_moge {fx[i]:.1f} mask {mask_frac[i]:.3f} "
                  f"median depth {np.median(dd[mm]) if mm.any() else 0:.2f}", flush=True)
    t_inf = time.time() - t_inf
    np.savez_compressed(out / "depth.npz", names=np.array([p.name for p in paths]),
                        depth=depth, conf=conf, fx_moge=fx, mask_frac=mask_frac)
    secs = time.time() - t0
    done = {"ok": True, "frames": len(paths), "gpu": gpu, "feed": FEED, "out_size": OUT_SIZE,
            "moge_commit": Path("/opt/moge_commit").read_text().strip(),
            "model": MODEL_ID, "model_revision": info.sha,
            "model_license": (info.card_data or {}).get("license") if info.card_data else None,
            "load_s": round(t_load, 1), "inference_s": round(t_inf, 1),
            "container_seconds": round(secs, 1),
            "fx_moge_median": round(float(np.median(fx)), 1),
            "fx_moge_p10_p90": [round(float(np.quantile(fx, q)), 1) for q in (0.1, 0.9)],
            "edge_rel": EDGE_REL, "edge_dilate_px_at_feed": EDGE_DILATE}
    (out / "done.json").write_text(json.dumps(done, indent=1))
    vol.commit()
    print(json.dumps(done), flush=True)


@app.local_entrypoint()
def main():
    call = moge_job.spawn()
    print("spawned", call.object_id)
