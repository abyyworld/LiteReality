"""Realistic heads for the room call: LAM on one Modal GPU, one webcam frame in, a Gaussian head out.

    env -u MODAL_TOKEN_ID -u MODAL_TOKEN_SECRET uv run --frozen modal deploy --env main deploy/modal/lam/app.py
    ... modal run --env main deploy/modal/lam/app.py --image face.jpg --out head.lamh   # try it

LAM (github.com/aigc3d/LAM, SIGGRAPH 2025, Apache-2.0 code, LAM-20K weights) turns one photo
into ~20k Gaussians bound to a once-subdivided FLAME head. Expressions are FLAME blendshapes added
to the canonical Gaussians; LAM ships the 52 ARKit blendshapes on FLAME's topology
(`flame_arkit_bs.npy`), which are exactly what MediaPipe's FaceLandmarker outputs in the browser.
So the head is sent as: canonical Gaussians + those 52 shapes upsampled to the Gaussians (sparse,
int8). Every receiver deforms it per frame on the CPU (web/lamhead.js) from 52 numbers a sender
sends over the data channel, no Blender, FBX or LAM_WebRender needed.

FLAME is a non-commercial research licence: research demo only.

Its own app, `litereality-lam`, looked up by name by the room server (avatars.py, `LamBuilder`);
without it people keep their live-video face.

Request ``{"image_b64": JPEG/PNG, "id"}``; reply ``{"head_b64", "seconds", "id", "stats"}`` or
``{"error", "id"}`` (never raises). The file is LAMH v1, see `pack` below.
"""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import struct
import sys
import time
import traceback
from pathlib import Path

import modal

APP_NAME = "litereality-lam"
FUNCTION_NAME = "head"
LAM_REPO = "https://github.com/aigc3d/LAM"
LAM_COMMIT = "339573649dd93df4cba8093a964e85a80d1b61f3"
LAM_DIR = Path("/opt/lam")
MODEL_DIR = "model_zoo/lam_models/releases/lam/lam-20k/step_045500"
CONFIG = "configs/inference/lam-20k-8gpu.yaml"
GPU = ["L4", "A10G", "L40S"]
MAX_IMAGE_BYTES = 4 * 1024 * 1024
ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,64}")

CUDA_IMAGE = "nvidia/cuda:12.1.1-cudnn8-devel-ubuntu22.04"
TORCH_INDEX = "https://download.pytorch.org/whl/cu121"
PYTORCH3D_INDEX = (
    "https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py310_cu121_pyt230/download.html"
)
DGR = "git+https://github.com/ashawkey/diff-gaussian-rasterization.git@8829d14f814fccdaf840b7b0f3021a616583c0a1"
NVDIFFRAST = "git+https://github.com/ShenhanQian/nvdiffrast@backface-culling"
REQUIREMENTS = (
    "omegaconf==2.3.0", "transformers==4.41.2", "numpy==1.23.0", "trimesh==4.4.9",
    "opencv-python-headless==4.10.0.84", "scikit-image==0.20.0", "huggingface_hub==0.23.2",
    "Cython==3.0.11", "accelerate==0.34.2", "tyro==0.8.14", "einops==0.8.0", "diffusers==0.32.0",
    "plyfile==1.0.3", "jaxtyping==0.2.38", "typeguard==2.13.3", "loguru==0.7.3", "ninja",
    "safetensors==0.4.5", "pandas==2.2.3", "moviepy==1.0.3", "PyYAML==6.0.1", "Pillow==10.4.0",
    "scipy==1.11.4", "tqdm==4.66.4", "matplotlib==3.7.5", "imageio==2.34.1", "kornia==0.7.2",
    "face-alignment==1.4.1", "timm==1.0.15", "roma==1.5.1", "tensorboard==2.16.2",
)

image = (
    modal.Image.from_registry(CUDA_IMAGE, add_python="3.10")
    .env({"CUDA_HOME": "/usr/local/cuda", "TORCH_CUDA_ARCH_LIST": "8.6;8.9;9.0",
          "FORCE_CUDA": "1", "MAX_JOBS": "4", "PIP_NO_CACHE_DIR": "1",
          "TORCH_EXTENSIONS_DIR": "/opt/torch_ext", "HF_HUB_ENABLE_HF_TRANSFER": "0"})
    .apt_install("git", "curl", "ca-certificates", "build-essential", "clang", "ninja-build",
                 "libgl1", "libglib2.0-0", "libsm6", "libxext6", "libxrender1", "libgomp1",
                 "ffmpeg", "libegl1", "libgles2")
    .pip_install("torch==2.3.0", "torchvision==0.18.0", index_url=TORCH_INDEX)
    .pip_install("xformers==0.0.26.post1", index_url=TORCH_INDEX)
    .pip_install(*REQUIREMENTS, "torch==2.3.0", "torchvision==0.18.0", extra_index_url=TORCH_INDEX)
    .run_commands("python -m pip install wheel setuptools==74.0.0 && python -m pip install --no-build-isolation chumpy==0.70")
    .pip_install("fvcore==0.1.5.post20221221", "iopath==0.1.10")
    .run_commands(f"python -m pip install --no-index pytorch3d==0.7.6 -f {PYTORCH3D_INDEX}")
    .run_commands(f"python -m pip install --no-build-isolation '{DGR}'")
    .run_commands(f"python -m pip install --no-build-isolation '{NVDIFFRAST}'")
    .run_commands(
        f"git init -q {LAM_DIR} && cd {LAM_DIR} && git remote add origin {LAM_REPO}"
        f" && git fetch -q --depth 1 origin {LAM_COMMIT} && git checkout -q --detach FETCH_HEAD",
        f"cd {LAM_DIR}/external/landmark_detection/FaceBoxesV2/utils && sh make.sh",
    )
    # Weights and assets, baked in (about 4 GB): LAM-20K, FLAME + ARKit shapes, the trackers.
    .run_commands(
        f"cd {LAM_DIR} && python -c \"from huggingface_hub import hf_hub_download as d;"
        " [d('3DAIGC/LAM-assets', f, local_dir='./tmp') for f in"
        " ('LAM_assets.tar', 'thirdparty_models.tar', 'LAM_human_model.tar')]\""
        " && tar -xf tmp/LAM_assets.tar && tar -xf tmp/thirdparty_models.tar"
        " && tar -xf tmp/LAM_human_model.tar && rm -rf tmp",
        f"cd {LAM_DIR} && python -c \"from huggingface_hub import snapshot_download as s;"
        f" s('3DAIGC/LAM-20K', local_dir='{MODEL_DIR}')\"",
        f"cd {LAM_DIR} && ls model_zoo model_zoo/* pretrained_models 2>&1 | head -60",
    )
    # LAM_human_model.tar unpacks to pretrained_models/human_model_files; LAM expects it here.
    .run_commands(
        f"cd {LAM_DIR} && mkdir -p model_zoo/human_parametric_models"
        " && cp -rn pretrained_models/human_model_files/* model_zoo/human_parametric_models/"
        " && ls -R model_zoo/human_parametric_models | head -40"
    )
    # Everything inference imports must import (no GPU needed for that).
    .pip_install("PyMCubes==0.1.6", "numpy==1.23.0")
    .run_commands(
        f"cd {LAM_DIR} && python -c \"import sys; sys.path[:0] = ['.', 'tools'];"
        " import flame_tracking_single_image, lam.models, lam.runners.infer.head_utils;"
        " print('imports ok')\""
    )
    # nvdiffrast compiles its CUDA plugin at first use: do it once here, on a GPU.
    .run_commands(
        "python -c \"import torch, nvdiffrast.torch as dr; dr.RasterizeCudaContext();"
        " print('nvdiffrast ok')\"", gpu="L4",
    )
)
app = modal.App(APP_NAME)

# MediaPipe FaceLandmarker's blendshape names (its index 0 '_neutral' dropped), which are the
# ARKit names; LAM's flame_arkit_bs.npy is in ARKit's alphabetical order, the same 52 with
# tongueOut last (all zero there; MediaPipe has no tongue).
ARKIT = (
    "browDownLeft browDownRight browInnerUp browOuterUpLeft browOuterUpRight cheekPuff "
    "cheekSquintLeft cheekSquintRight eyeBlinkLeft eyeBlinkRight eyeLookDownLeft "
    "eyeLookDownRight eyeLookInLeft eyeLookInRight eyeLookOutLeft eyeLookOutRight eyeLookUpLeft "
    "eyeLookUpRight eyeSquintLeft eyeSquintRight eyeWideLeft eyeWideRight jawForward jawLeft "
    "jawOpen jawRight mouthClose mouthDimpleLeft mouthDimpleRight mouthFrownLeft mouthFrownRight "
    "mouthFunnel mouthLeft mouthLowerDownLeft mouthLowerDownRight mouthPressLeft "
    "mouthPressRight mouthPucker mouthRight mouthRollLower mouthRollUpper mouthShrugLower "
    "mouthShrugUpper mouthSmileLeft mouthSmileRight mouthStretchLeft mouthStretchRight "
    "mouthUpperUpLeft mouthUpperUpRight noseSneerLeft noseSneerRight tongueOut"
).split()
MAGIC = b"LAMH"


def pack(fields: dict, meta: dict) -> bytes:
    """LAMH v1: b"LAMH", u32 version 1, u32 header length, a JSON header (padded to 4 bytes), then
    the sections it lists by byte offset from the start of the body (all little endian):
    pos f32 n*3 (metres, FLAME frame: +Y up, +Z out of the face), scale f32 n*3 (linear),
    rot f32 n*4 (w,x,y,z), rgba u8 n*4 (colour 0..255, opacity 0..255), and per blendshape
    k: idx u32 m_k, d i8 m_k*3 (times header bs[k].s metres)."""
    import numpy as np

    parts, sections, at = [], {}, 0

    def add(name, arr):
        nonlocal at
        b = np.ascontiguousarray(arr).tobytes()
        sections[name] = [at, len(b)]
        parts.append(b)
        pad = (-len(b)) % 4
        parts.append(b"\0" * pad)
        at += len(b) + pad

    add("pos", fields["pos"].astype("<f4"))
    add("scale", fields["scale"].astype("<f4"))
    add("rot", fields["rot"].astype("<f4"))
    add("rgba", fields["rgba"].astype("u1"))
    bs = []
    for k, name in enumerate(ARKIT):
        d = fields["bs"][:, k, :]
        mag = np.abs(d).max(axis=1)
        idx = np.nonzero(mag > 5e-5)[0].astype("<u4")
        s = float(np.abs(d[idx]).max()) / 127.0 if len(idx) else 1.0
        q = np.clip(np.round(d[idx] / s), -127, 127).astype("i1")
        add(f"i{k}", idx)
        add(f"d{k}", q)
        bs.append({"name": name, "s": s, "m": int(len(idx))})
    header = dict(meta, v=1, n=int(len(fields["pos"])), sections=sections, bs=bs)
    hb = json.dumps(header, separators=(",", ":")).encode()
    hb += b" " * ((-len(hb)) % 4)
    return MAGIC + struct.pack("<II", 1, len(hb)) + hb + b"".join(parts)


class Lam:
    """LAM-20K + its FLAME tracker, loaded once per container."""

    def __init__(self):
        os.chdir(LAM_DIR)
        sys.path.insert(0, str(LAM_DIR))
        sys.path.insert(0, str(LAM_DIR / "tools"))
        sys.argv = sys.argv[:1]
        import numpy as np
        import torch
        from flame_tracking_single_image import FlameTrackingSingleImage
        from lam.models import ModelLAM
        from omegaconf import OmegaConf
        from safetensors.torch import load_file

        cfg = OmegaConf.load(CONFIG)
        self.source_size = cfg.dataset.source_image_res
        model = ModelLAM(**cfg.model)
        ckpt = load_file(f"{MODEL_DIR}/model.safetensors", device="cpu")
        state = model.state_dict()
        loaded = 0
        for k, v in ckpt.items():
            if k in state and state[k].shape == v.shape:
                state[k].copy_(v)
                loaded += 1
        print(f"[lam] loaded {loaded}/{len(state)} tensors")
        # The 52 ARKit shapes on FLAME, upsampled the way LAM upsamples its own expression basis
        # (on the CPU, before the model moves to the GPU).
        fm = model.renderer.flame_model
        arkit = np.load("model_zoo/human_parametric_models/flame_assets/flame/flame_arkit_bs.npy")
        feat = torch.from_numpy(arkit.astype(np.float32)).permute(1, 0, 2).reshape(
            arkit.shape[1], -1)
        _, up = fm.upsample_mesh_cpu(fm.v_template.float().cpu(), [feat])
        self.bs = up.reshape(up.shape[0], 52, 3).numpy()
        print(f"[lam] arkit basis {self.bs.shape}")
        self.model = model.to("cuda").eval()
        self.tracker = FlameTrackingSingleImage(
            output_dir="output/tracking",
            alignment_model_path="./model_zoo/flame_tracking_models/68_keypoints_model.pkl",
            vgghead_model_path="./model_zoo/flame_tracking_models/vgghead/vgg_heads_l.trcd",
            human_matting_path="./model_zoo/flame_tracking_models/matting/stylematte_synth.pt",
            facebox_model_path="./model_zoo/flame_tracking_models/FaceBoxesV2.pth",
            detect_iris_landmarks=False)

    def build(self, image_bytes: bytes) -> tuple[bytes, dict]:
        import io

        import numpy as np
        import torch
        from lam.runners.infer.head_utils import preprocess_image
        from PIL import Image

        t0 = time.monotonic()
        work = LAM_DIR / "output"
        shutil.rmtree(work, ignore_errors=True)
        (work / "in").mkdir(parents=True)
        raw = work / "in" / "raw.png"
        Image.open(io.BytesIO(image_bytes)).convert("RGB").save(raw)
        if self.tracker.preprocess(str(raw)) != 0:
            raise ValueError("no face found in the photo")
        if self.tracker.optimize() != 0:
            raise ValueError("face tracking failed")
        code, out_dir = self.tracker.export()
        if code != 0:
            raise ValueError("face tracking export failed")
        t1 = time.monotonic()
        image, _, _, shape_param = preprocess_image(
            os.path.join(out_dir, "images/00000_00.png"),
            mask_path=os.path.join(out_dir, "fg_masks/00000_00.png"), intr=None, pad_ratio=0,
            bg_color=1., max_tgt_size=None, aspect_standard=1.0, enlarge_ratio=[1.0, 1.0],
            render_tgt_size=self.source_size, multiply=14, need_mask=True, get_shape_param=True)
        Image.fromarray((image[0].permute(1, 2, 0).numpy() * 255).astype(np.uint8)).save(
            work / "input_crop.jpg")
        m = self.model
        with torch.no_grad():
            img = image.unsqueeze(0).to("cuda", torch.float32)
            flame = {"betas": shape_param.unsqueeze(0).to("cuda")}
            qp, flame = m.renderer.get_query_points(flame, device=img.device)
            latent, feats = m.forward_latent_points(img[:, 0], camera=None, query_points=qp)
            import math

            from einops import rearrange
            fb = rearrange(feats, "b (h w) c -> b c h w", h=int(math.sqrt(feats.shape[1])))
            gs, _, _, _ = m.renderer.forward_gs(
                gs_hidden_features=latent, query_points=qp, flame_data=flame,
                additional_features={"image_feats": feats, "image": img[:, 0],
                                     "image_feats_bchw": fb})
        g = gs[0]
        pos = g.xyz.float().cpu().numpy()
        n = len(pos)
        if n != self.bs.shape[0]:
            raise RuntimeError(f"{n} Gaussians but {self.bs.shape[0]} basis vertices")
        shs = g.shs.float().cpu().numpy().reshape(n, -1)[:, :3]
        rgb = np.clip(shs, 0, 1)
        op = g.opacity.float().cpu().numpy().reshape(n)
        rot = g.rotation.float().cpu().numpy().reshape(n, 4)
        rot /= np.linalg.norm(rot, axis=1, keepdims=True) + 1e-12
        scale = g.scaling.float().cpu().numpy().reshape(n, 3)
        rgba = np.concatenate([rgb * 255, op[:, None] * 255], 1).round().clip(0, 255)
        # Landmarks for fitting the head onto a body, in the same frame: the eyeballs' centres
        # (FLAME 3931..4476 left, 4477..5022 right; the subdivision keeps the original
        # vertices first) and the top and bottom of the head.
        eye_l = pos[3931:4477].mean(0)
        eye_r = pos[4477:5023].mean(0)
        visible = op > 0.05
        meta = {"eyeL": eye_l.round(5).tolist(), "eyeR": eye_r.round(5).tolist(),
                "top": float(pos[visible, 1].max()), "bottom": float(pos[visible, 1].min()),
                "model": "LAM-20K"}
        stats = {"n": n, "track_s": round(t1 - t0, 2), "lam_s": round(time.monotonic() - t1, 2),
                 "rgb_range": [float(shs.min()), float(shs.max())],
                 "scale_median": float(np.median(scale)), "op_mean": float(op.mean()),
                 "eye_l": meta["eyeL"], "eye_r": meta["eyeR"], "top": meta["top"],
                 "bottom": meta["bottom"]}
        data = pack({"pos": pos, "scale": scale, "rot": rot, "rgba": rgba, "bs": self.bs}, meta)
        crop = (work / "input_crop.jpg").read_bytes()
        stats["bytes"] = len(data)
        return data, stats, crop


_LAM = None


def handle(request: dict) -> dict:
    global _LAM
    started = time.monotonic()
    rid = request.get("id") if isinstance(request, dict) else None
    if not isinstance(rid, str) or not ID_PATTERN.fullmatch(rid):
        return {"error": "bad request: id", "id": None}
    try:
        data = base64.b64decode(request.get("image_b64") or "", validate=True)
    except Exception:  # noqa: BLE001
        return {"error": "bad request: image_b64", "id": rid}
    if not 1 <= len(data) <= MAX_IMAGE_BYTES:
        return {"error": "bad request: image size", "id": rid}
    try:
        if _LAM is None:
            _LAM = Lam()
        head, stats, crop = _LAM.build(data)
    except ValueError as exc:
        return {"error": str(exc), "id": rid}
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        return {"error": f"internal: {type(exc).__name__}: {exc}"[:300], "id": rid}
    reply = {"head_b64": base64.b64encode(head).decode("ascii"),
             "seconds": round(time.monotonic() - started, 2), "id": rid, "stats": stats}
    if request.get("debug"):
        reply["crop_b64"] = base64.b64encode(crop).decode("ascii")
    return reply


@app.function(name=FUNCTION_NAME, image=image, gpu=GPU, timeout=600, scaledown_window=300,
              max_containers=2, retries=0, memory=24576)
def head(request: dict) -> dict:
    """One webcam frame -> one LAMH head (see the module docstring)."""
    return handle(request)


@app.local_entrypoint()
def main(image: str, out: str = "head.lamh", deployed: bool = False) -> None:
    payload = {"image_b64": base64.b64encode(Path(image).read_bytes()).decode(), "id": "cli",
               "debug": True}
    fn = modal.Function.from_name(APP_NAME, FUNCTION_NAME, environment_name="main") \
        if deployed else head
    reply = fn.remote(payload)
    if "error" in reply:
        raise SystemExit(reply["error"])
    Path(out).write_bytes(base64.b64decode(reply["head_b64"]))
    if "crop_b64" in reply:
        Path(out).with_suffix(".crop.jpg").write_bytes(base64.b64decode(reply["crop_b64"]))
    print(json.dumps({"seconds": reply["seconds"], **reply["stats"]}, indent=1))
