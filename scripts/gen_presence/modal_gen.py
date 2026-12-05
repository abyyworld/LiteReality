"""Generators for the telepresence guide (`litereality-genpresence-gen` on Modal). Inference only,
pretrained weights, no training:

(a) StreamDiffusionV2 (chenfengxu714/StreamDiffusionV2, Apache-2.0; Wan2.1-T2V-1.3B causal DMD
    v2v): the guide video (room + LHM++ body + real face) re-rendered with a prompt, timed with
    its own --profile.
(b) Wan2.2-Animate-14B (Wan-Video/Wan2.2, Apache-2.0), replacement mode with the relighting
    LoRA: the person in the guide replaced by the webcam person, pose from the body render, face
    motion from the REAL webcam face crops, background = the room render.

    env -u MODAL_TOKEN_ID -u MODAL_TOKEN_SECRET uv run --frozen modal run --env main \
        scripts/gen_presence/modal_gen.py::populate --which sdv2|wan
    ... modal_gen.py::sdv2 --run g2 --variants '...'
    ... modal_gen.py::wan --run g2

Products go to the `litereality-genpresence` Volume next to the guide (/data/<run>/).
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
app = modal.App("litereality-genpresence-gen")
data_vol = modal.Volume.from_name("litereality-genpresence", create_if_missing=True)
models_vol = modal.Volume.from_name("litereality-genpresence-models", create_if_missing=True)
DATA, MODELS = "/data", "/models"
CUDA_IMAGE = "nvidia/cuda:12.4.1-devel-ubuntu22.04"
TORCH = ("torch==2.6.0", "torchvision==0.21.0", "torchaudio==2.6.0")
TORCH_INDEX = "https://download.pytorch.org/whl/cu124"
FLASH = ("https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/"
         "flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl")
SDV2_COMMIT = "6961a5cf2045d1dda05a04ef229698bdc04e873a"
WAN_COMMIT = "1ea34ff48f87168174e12956e200b1d908b1c5ff"

dl_image = modal.Image.debian_slim(python_version="3.10").pip_install(
    "huggingface_hub[hf_transfer]==0.34.4").env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})

sdv2_image = (
    modal.Image.from_registry(CUDA_IMAGE, add_python="3.10")
    .apt_install("git", "ffmpeg", "libgl1", "libglib2.0-0")
    .pip_install(*TORCH, index_url=TORCH_INDEX)
    .run_commands(f"git clone https://github.com/chenfengxu714/StreamDiffusionV2 /opt/sdv2 && "
                  f"cd /opt/sdv2 && git checkout {SDV2_COMMIT} && pip install -e .")
    .pip_install(FLASH)
    .pip_install("opencv-python-headless==4.10.0.84")
    .run_commands("ln -s /models/wan_models /opt/sdv2/wan_models && "
                  "ln -s /models/sdv2_ckpts /opt/sdv2/ckpts")
)

wan_image = (
    modal.Image.from_registry(CUDA_IMAGE, add_python="3.10")
    .apt_install("git", "ffmpeg", "libgl1", "libglib2.0-0", "build-essential", "clang")
    .pip_install(*TORCH, index_url=TORCH_INDEX)
    .run_commands(f"git clone https://github.com/Wan-Video/Wan2.2 /opt/wan && cd /opt/wan && "
                  f"git checkout {WAN_COMMIT}")
    .pip_install(FLASH)
    .run_commands("cd /opt/wan && grep -v flash_attn requirements.txt > /tmp/req.txt && "
                  "pip install -r /tmp/req.txt")
    .env({"SAM2_BUILD_CUDA": "0"})
    .pip_install("decord", "peft", "onnxruntime-gpu==1.20.2", "pandas", "matplotlib", "loguru",
                 "sentencepiece", "moviepy==1.0.3", "hydra-core", "iopath", "wheel", "librosa",
                 "setuptools<75")
    .run_commands("TORCH_CUDA_ARCH_LIST=9.0 SAM2_BUILD_ALLOW_ERRORS=1 pip install --no-build-isolation --no-deps "
                  "git+https://github.com/facebookresearch/sam2.git@0e78a118995e66bb27d78518c4bd9a3e95b4e266")
    .pip_install("opencv-python-headless==4.10.0.84")
    .env({"LD_LIBRARY_PATH": ":".join(
        f"/usr/local/lib/python3.10/site-packages/nvidia/{x}/lib"
        for x in ("cudnn", "cublas", "cuda_runtime", "cufft", "curand", "cuda_nvrtc"))})
    .add_local_file(HERE / "wan_prep.py", "/opt/wan/wan/modules/animate/preprocess/wan_prep.py")
)


@app.function(image=dl_image, volumes={MODELS: models_vol}, timeout=3 * 3600, cpu=4,
              memory=8192)
def download(which: str) -> dict:
    from huggingface_hub import snapshot_download
    t0 = time.time()
    if which == "sdv2":
        snapshot_download("Wan-AI/Wan2.1-T2V-1.3B", local_dir=f"{MODELS}/wan_models/Wan2.1-T2V-1.3B")
        snapshot_download("jerryfeng/StreamDiffusionV2", allow_patterns=["wan_causal_dmd_v2v/*"],
                          local_dir=f"{MODELS}/sdv2_ckpts")
    elif which == "wan":
        snapshot_download("Wan-AI/Wan2.2-Animate-14B", local_dir=f"{MODELS}/Wan2.2-Animate-14B",
                          ignore_patterns=["*flax_model*", "*.h5", "*onnx/model.onnx*",
                                           "*pytorch_model.bin", "relighting_lora.ckpt"])
    elif which == "wan_lora":
        from huggingface_hub import hf_hub_download
        hf_hub_download("Wan-AI/Wan2.2-Animate-14B", "relighting_lora.ckpt",
                        local_dir=f"{MODELS}/Wan2.2-Animate-14B")
    models_vol.commit()
    out = subprocess.run(["du", "-sh", MODELS], capture_output=True, text=True).stdout
    return {"which": which, "s": round(time.time() - t0), "du": out}


@app.local_entrypoint()
def populate(which: str = "sdv2"):
    print(download.remote(which))


# ------------------------------------------------------------------ (a) StreamDiffusionV2
PROMPT = ("A real photograph-quality video of a woman with long wavy light brown hair in a light "
          "grey knit sweater, sitting on an office chair in a bright office, talking and "
          "gesturing with her hands, natural skin, realistic fabric, soft fluorescent light")


@app.function(image=sdv2_image, gpu="H100", timeout=3600,
              volumes={MODELS: models_vol, DATA: data_vol})
def sdv2_run(run: str, variants: list[dict], src: str = "guide_face.mp4") -> list[dict]:
    import re
    import subprocess as sp
    d = Path(DATA) / run
    out = []
    for v in variants:
        name = v["name"]
        od = Path("/tmp/sdv2") / name
        od.mkdir(parents=True, exist_ok=True)
        (od / "prompt.txt").write_text(v.get("prompt", PROMPT) + "\n")
        cmd = ["python", "-m", "streamv2v.inference",
               "--config_path", "configs/wan_causal_dmd_v2v.yaml",
               "--checkpoint_folder", "ckpts/wan_causal_dmd_v2v",
               "--output_folder", str(od), "--prompt_file_path", str(od / "prompt.txt"),
               "--video_path", str(d / v.get("src", src)), "--height", str(v.get("h", 480)),
               "--width", str(v.get("w", 832)), "--fps", "24", "--step", str(v.get("step", 2)),
               "--noise_scale", str(v.get("noise", 0.6)), "--profile"]
        cmd += v.get("extra", [])
        t0 = time.time()
        p = sp.run(cmd, cwd="/opt/sdv2", capture_output=True, text=True)
        log = p.stdout + p.stderr
        wall = time.time() - t0
        res = {"name": name, "rc": p.returncode, "wall_s": round(wall, 1)}
        for key, pat in (("fps", r"Average FPS: ([\d.]+)\s*$"), ("dit_fps", r"DiT Average FPS: ([\d.]+)"),
                         ("enc_fps", r"VAE Encode Average FPS: ([\d.]+)"),
                         ("dec_fps", r"VAE Decode Average FPS: ([\d.]+)")):
            m = re.findall(pat, log, re.M)
            if m:
                res[key] = float(m[-1])
        lat = re.findall(r"Processed \d+, time: ([\d.]+) s", log)
        if lat:
            res["chunk_s_median"] = sorted(map(float, lat))[len(lat) // 2]
        if p.returncode == 0 and (od / "output_000.mp4").exists():
            (d / f"sdv2_{name}.mp4").write_bytes((od / "output_000.mp4").read_bytes())
        else:
            res["log_tail"] = log[-3000:]
        out.append(res)
        print(res, flush=True)
    data_vol.commit()
    return out


@app.local_entrypoint()
def sdv2(run: str = "g1", variants: str = "", src: str = "guide_face.mp4"):
    vs = json.loads(variants) if variants else [{"name": "n06_s2", "noise": 0.6, "step": 2}]
    for r in sdv2_run.remote(run, vs, src):
        print(r)


# ------------------------------------------------------------------ (b) Wan2.2-Animate replace
@app.function(image=wan_image, gpu="H100", timeout=2 * 3600, memory=131072, cpu=8,
              volumes={MODELS: models_vol, DATA: data_vol})
def wan_run(run: str, ref_jpg: bytes, clip: bytes, track: bytes, src: str = "guide_face.mp4",
            steps: int = 20, use_mask: bool = True, refert: int = 1, prep_only: bool = False,
            tag: str = "wan", skip_prep: bool = False) -> dict:
    import io
    import cv2
    import numpy as np
    d = Path(DATA) / run
    wi = d / f"{tag}_in"
    wi.mkdir(exist_ok=True)
    (wi / "ref.jpg").write_bytes(ref_jpg)
    ck = f"{MODELS}/Wan2.2-Animate-14B"
    Path("/tmp/clip.mp4").write_bytes(clip)
    Path("/tmp/track.npz").write_bytes(track)
    t0 = time.time()
    p = subprocess.run(["true"] if skip_prep else ["python", "wan_prep.py", str(d), str(wi), "/tmp/clip.mp4", "/tmp/track.npz",
                        str(wi / "ref.jpg"), "--src", src],
                       cwd="/opt/wan/wan/modules/animate/preprocess", capture_output=True, text=True)
    res = {"prep_rc": p.returncode, "prep_s": round(time.time() - t0),
           "prep_out": p.stdout[-300:]}
    if p.returncode:
        res["log"] = (p.stdout + p.stderr)[-4000:]
        return res
    n_guide = 0 if skip_prep else int(p.stdout.split("frames ")[-1].split()[0])
    data_vol.commit()
    if prep_only:
        return res
    t1 = time.time()
    out = d / f"{tag}_out.mp4"
    p = subprocess.run(["python", "generate.py", "--task", "animate-14B", "--ckpt_dir", ck,
                        "--src_root_path", str(wi), "--refert_num", str(refert),
                        "--replace_flag", "--use_relighting_lora", "--sample_steps", str(steps),
                        "--offload_model", "False", "--save_file", str(out)],
                       cwd="/opt/wan", capture_output=True, text=True)
    res.update(gen_rc=p.returncode, gen_s=round(time.time() - t1), frames=n_guide)
    if p.returncode:
        res["log"] = (p.stdout + p.stderr)[-4000:]
    data_vol.commit()
    return res


@app.local_entrypoint()
def wan(run: str = "g1", ref: str = "run/gen_presence/input/join_photo.jpg",
        clip: str = "run/gen_presence/input/clip.mp4", track: str = "run/gen_presence/track.npz",
        steps: int = 20, prep_only: bool = False, use_mask: bool = True, tag: str = "wan",
        src: str = "guide_face.mp4", skip_prep: bool = False):
    print(wan_run.remote(run, Path(ref).read_bytes(), Path(clip).read_bytes(),
                         Path(track).read_bytes(), src=src, steps=steps, use_mask=use_mask,
                         prep_only=prep_only, tag=tag, skip_prep=skip_prep))
