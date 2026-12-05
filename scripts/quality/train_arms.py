"""The atrium quality study's screening arms as DETACHED Modal jobs, one GPU container an arm,
all in parallel (scripts/difix/train_difix.py generalised; no Difix code).

    # free, local: the control's command rebuilt by app.py's own _command == results/difix C's
    uv run --env-file .env python scripts/quality/train_arms.py --mode check
    # upload a dataset built by scripts/quality/prepare.py (litereality-quality /data/<name>/)
    uv run --env-file .env python scripts/quality/train_arms.py --mode upload --dataset sharp
    # train (detached: the jobs carry on when this machine's link drops)
    MODAL_IMAGE_BUILDER_VERSION=2025.06 uv run --env-file .env modal run --detach --env main \
        scripts/quality/train_arms.py --run screen --arms colour_affine,budget,...
    ... --run smoke --arms budget,pose_opt --steps 300           # a smoke run
    # then: scripts/quality/fetch_arm.py RUN ARM  -> run/atrium_stray_q/q_<arm>

Volumes (env main):
    litereality-difix   /atrium/dataset.tar, options.json   the v2 tar C trained on (read in place)
                        /atrium/C/point_cloud.ply           C's float splats (export_sh3 re-exports)
    litereality-quality /data/<dataset>/dataset.tar, options.json   other training sets
                        /arms/<run>/<arm>/                  each arm's output:
        spec.json           what was launched (arms.spec)
        progress.json       step, steps, it/s, seconds; rewritten every 30 s
        trainer.log         the trainer's own output (copied every 30 s)
        snap_<step>.spz     the snapshot at the arm's export SH degree (what the room call draws)
        point_cloud.ply     the float splats as the trainer saved them (SH 3), for re-exports
        stats/*.json        gsplat's train/val stats (held-out PSNR / SSIM / LPIPS, cc_*)
        val/                a quarter of the held-out photos beside their renders
        pose_deltas.json    pose_opt: the learned per-photo corrections (deg, mm)
        done.json           last: exit code, timings, splat count, SPZ size, stats

The image is deploy/modal/splat/app.py's, layer for layer (its cached CUDA builds are reused:
the build-time GPU stays H100, since fused-ssim compiles for the device it is built on), plus
app.py itself as `splat_app.py`, so options and the trainer command are app.py's own
(`_options`, `_command`). Ephemeral app only: nothing is deployed. The budget check reads the
spend file (QUALITY_SPEND_FILE) and refuses a launch that would pass SPEND_CAP_USD.
"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
SPLAT = REPO / "deploy" / "modal" / "splat"
SPEND_FILE = Path(os.environ.get(
    "QUALITY_SPEND_FILE",
    str(Path("~/LiteReality-scans/quality/work/quality_spend.json").expanduser())))

# ---- deploy/modal/splat/app.py's image, verbatim (same layers -> same cache) ----------------
CUDA_IMAGE = "nvidia/cuda:12.4.1-devel-ubuntu22.04"
TORCH_INDEX = "https://download.pytorch.org/whl/cu124"
GSPLAT_VERSION = "1.5.3"
GSPLAT_INDEX = "https://docs.gsplat.studio/whl/pt24cu124"
GSPLAT_REPO = "https://github.com/nerfstudio-project/gsplat"
GSPLAT_DIR = Path("/opt/gsplat")
TRAINER = GSPLAT_DIR / "examples" / "simple_trainer.py"
PATCH = "/opt/litereality/patch_trainer.py"
BUILD_GPU = "H100"

image = (
    modal.Image.from_registry(CUDA_IMAGE, add_python="3.10")
    .env({
        "CUDA_HOME": "/usr/local/cuda",
        "TORCH_CUDA_ARCH_LIST": "8.0;8.6;8.9;9.0",
        "FORCE_CUDA": "1",
        "MAX_JOBS": "8",
        "PIP_NO_CACHE_DIR": "1",
    })
    .apt_install("git", "build-essential", "clang", "ninja-build", "libgl1", "libglib2.0-0")
    .pip_install("torch==2.4.1", "torchvision==0.19.1", index_url=TORCH_INDEX)
    .pip_install("wheel==0.45.1", "setuptools==75.8.0")
    .pip_install(f"gsplat=={GSPLAT_VERSION}+pt24cu124", extra_index_url=GSPLAT_INDEX)
    .run_commands(
        f"git clone -q --depth 1 --branch v{GSPLAT_VERSION} {GSPLAT_REPO} {GSPLAT_DIR}",
        f"cd {GSPLAT_DIR}/examples && python -m pip install --no-build-isolation -r requirements.txt",
        "python -c \"import torch, gsplat; assert torch.__version__.startswith('2.4.1');"
        f" assert gsplat.__version__.startswith('{GSPLAT_VERSION}'), gsplat.__version__\"",
        "python -c \"import torch; from fused_ssim import fused_ssim;"
        " x = torch.rand(1, 3, 64, 64, device='cuda'); print('fused_ssim', float(fused_ssim(x, x)))\"",
        "python -c \"from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity as L;"
        " L(net_type='alex')\"",
        gpu=BUILD_GPU,
    )
    .add_local_file(SPLAT / "litereality_dense.py", str(TRAINER.parent / "litereality_dense.py"),
                    copy=True)
    .add_local_file(SPLAT / "patch_trainer.py", PATCH, copy=True)
    .run_commands(f"python {PATCH} {TRAINER}",
                  f"cd {TRAINER.parent} && python -c 'import litereality_dense'")
    # ---- ours: app.py itself, for its `_options` and `_command` ----
    .add_local_file(SPLAT / "app.py", "/root/splat_app.py")
    .add_local_python_source("litereality_agent")
)

QUALITY = modal.Volume.from_name("litereality-quality", create_if_missing=True)
DIFIX = modal.Volume.from_name("litereality-difix")
MOUNTS = {"quality": Path("/vol"), "difix": Path("/difix")}
VOLUMES = {MOUNTS["quality"]: QUALITY, MOUNTS["difix"]: DIFIX}
app = modal.App("litereality-quality-arms")

STEP_RE = re.compile(r"(\d+)/(\d+) \[[^\]]*?([\d.]+)(it/s|s/it)\]")


def _progress(text: str) -> dict:
    """The last tqdm line of the trainer's log: step, steps, rate."""
    last = None
    for m in STEP_RE.finditer(text.replace("\r", "\n")):
        last = m
    if last is None:
        return {}
    rate = float(last.group(3))
    return {"step": int(last.group(1)), "steps": int(last.group(2)),
            "it_s": rate if last.group(4) == "it/s" else (1.0 / rate if rate else 0.0)}


def _extract(tar_path: Path, dest: Path) -> None:
    with tarfile.open(fileobj=io.BytesIO(tar_path.read_bytes())) as tf:
        for m in tf.getmembers():
            if not m.isfile() or m.name.startswith("/") or ".." in m.name:
                raise ValueError(f"unexpected entry in the dataset: {m.name}")
        tf.extractall(dest)


def _rot6d(d):
    """gsplat's 6D rotation (pytorch3d convention) -> 3x3, numpy, batched."""
    import numpy as np

    a1, a2 = d[:, :3], d[:, 3:]
    b1 = a1 / np.linalg.norm(a1, axis=1, keepdims=True)
    b2 = a2 - (b1 * a2).sum(1, keepdims=True) * b1
    b2 /= np.linalg.norm(b2, axis=1, keepdims=True)
    return np.stack([b1, b2, np.cross(b1, b2)], axis=1)


def _pose_deltas(ckpt: Path) -> dict:
    """The learned CameraOptModule corrections: rotation angle (deg) and translation (mm)."""
    import numpy as np
    import torch

    data = torch.load(ckpt, map_location="cpu", weights_only=False)
    emb = data["pose_adjust"]["embeds.weight"].numpy().astype(np.float64)
    R = _rot6d(emb[:, 3:] + np.array([1.0, 0, 0, 0, 1.0, 0]))
    ang = np.degrees(np.arccos(np.clip((np.trace(R, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    mm = np.linalg.norm(emb[:, :3], axis=1) * 1000.0
    q = lambda x: {k: round(float(v), 3) for k, v in  # noqa: E731
                   (("median", np.median(x)), ("p90", np.percentile(x, 90)), ("max", x.max()))}
    return {"photos": int(len(emb)), "rotation_deg": q(ang), "translation_mm": q(mm),
            "mean_translation_mm": [round(float(v) * 1000, 2) for v in emb[:, :3].mean(0)]}


# A one-cell (1x1x1) unfused bilateral grid (arm colour_affine) through F.grid_sample: every pixel
# samples the one cell at weight 1 (align_corners, border padding; no gradient reaches the
# coordinates), so the output is that cell exactly, but the backward is ~6M atomic adds onto the
# same 12 floats an image: 6 it/s on an H200 against the control's 18 (screen/colour_affine timed
# out at step ~7.9k of 10k). Broadcasting the cell instead gives the same output and colour
# gradient bit for bit, and the cell's gradient as a sum (float summation order only: 3e-8 on
# 2.5e-2 in a CPU check against gsplat 1.5.3's lib_bilagrid). Applied in the container, only to a
# run with that grid; every other arm's trainer is untouched.
AFFINE_ANCHOR = (
    "        affine_mats = F.grid_sample(\n"
    '            grids, grid_xyz, mode="bilinear", align_corners=True, padding_mode="border"\n'
    "        )  # (N, 12, m, h, w)\n"
    "        affine_mats = affine_mats.permute(0, 2, 3, 4, 1)  # (N, m, h, w, 12)\n")
AFFINE_FAST = (
    "        if tuple(grids.shape[2:]) == (1, 1, 1):  # litereality: a one-cell grid samples\n"
    "            # to that cell exactly (weight 1, no gradient to the coordinates): broadcast it\n"
    "            # (its gradient a sum, not 6M atomic adds onto 12 floats an image)\n"
    "            affine_mats = grids[:, :, 0, 0, 0][:, None, None, None, :].expand(\n"
    "                *grid_xyz.shape[:-1], grids.shape[1])\n"
    "        else:\n"
    "            affine_mats = F.grid_sample(\n"
    '                grids, grid_xyz, mode="bilinear", align_corners=True, padding_mode="border"\n'
    "            ).permute(0, 2, 3, 4, 1)  # (N, m, h, w, 12)\n")


def affine_fast_source(source: str) -> str:
    """gsplat's lib_bilagrid.py with the one-cell fast path (ValueError if the anchor moved)."""
    if source.count(AFFINE_ANCHOR) != 1:
        raise ValueError("lib_bilagrid.py: the grid_sample anchor is not there exactly once")
    out = source.replace(AFFINE_ANCHOR, AFFINE_FAST)
    compile(out, "lib_bilagrid.py", "exec")
    return out


@app.function(image=image, gpu="H100", volumes=VOLUMES, cpu=8, memory=32768,
              scaledown_window=2, timeout=3000)
def train_arm(run: str, spec: dict) -> dict:
    sys.path.insert(0, "/root")
    import splat_app  # deploy/modal/splat/app.py, added to the image above
    import torch

    from litereality_agent.models.splat import ply, spz

    t0 = time.perf_counter()
    arm = spec["arm"]
    out = MOUNTS["quality"] / "arms" / run / arm
    QUALITY.reload()
    DIFIX.reload()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    (out / "spec.json").write_text(json.dumps(spec, indent=1))
    src = MOUNTS[spec["data"]["volume"]]
    options = {**json.loads((src / spec["data"]["options"]).read_text()), **spec["options"]}
    opt = splat_app._options(options)
    work = Path("/tmp/splat")
    data_dir, result_dir = work / "data", work / "result"
    _extract(src / spec["data"]["tar"], data_dir)
    images = len(list((data_dir / "images").glob("*")))
    depths = len(list((data_dir / "depths").glob("*.png")))
    cmd = splat_app._command(data_dir, result_dir, opt)
    if spec.get("no_sparse_depth"):
        # A photo-only set (the cubicle): app.py always adds gsplat's sparse --depth-loss, made
        # for our LiDAR sets' fixed 4000 points a photo. SfM tracks give each photo a different
        # number of points, which the batch-4 DataLoader cannot stack ("Trying to resize storage
        # that is not resizable", annolieberto 2026-11-27): off, as gsplat's own default.
        i = cmd.index("--depth-loss")
        if cmd[i + 1] != "--depth-lambda":
            raise ValueError(f"unexpected command around --depth-loss: {cmd[i:i + 3]}")
        del cmd[i:i + 3]
    gpu = torch.cuda.get_device_name(0)
    result = {"run": run, "arm": arm, "gpu": gpu, "images": images, "depths": depths,
              "options": opt, "command": cmd[2:], "setup_s": round(time.perf_counter() - t0, 1)}
    if (opt.get("bilateral_grid") and not opt.get("fused_bilagrid")
            and tuple(opt.get("bilateral_grid_shape") or ()) == (1, 1, 1)):
        lib = TRAINER.parent / "lib_bilagrid.py"
        lib.write_text(affine_fast_source(lib.read_text()))
        result["affine_fast_path"] = True
    print(f"[{arm}] {gpu}; {images} photos, {depths} depth maps; {' '.join(cmd[2:])}", flush=True)
    log_path = work / "trainer.log"
    stop = threading.Event()
    lock = threading.Lock()
    t1 = time.perf_counter()

    def save_progress(final: bool = False) -> None:
        text = log_path.read_text(errors="replace") if log_path.exists() else ""
        prog = {**_progress(text), "seconds": round(time.perf_counter() - t0, 1),
                "train_s": round(time.perf_counter() - t1, 1), "gpu": gpu, "final": final,
                "time": time.time()}
        with lock:
            if log_path.exists():
                shutil.copyfile(log_path, out / "trainer.log")
            (out / "progress.json").write_text(json.dumps(prog))
            QUALITY.commit()

    def heartbeat() -> None:
        while not stop.wait(30):
            try:
                save_progress()
            except Exception as exc:  # noqa: BLE001
                print(f"[{arm}] heartbeat: {exc}", flush=True)

    hb = threading.Thread(target=heartbeat, daemon=True)
    with open(log_path, "w") as log:
        proc = subprocess.Popen(cmd, cwd=TRAINER.parent, stdout=log, stderr=subprocess.STDOUT,
                                env={**os.environ, "PYTHONUNBUFFERED": "1"})
        hb.start()
        try:
            code = proc.wait(timeout=int(spec["max_train_s"]))
        except subprocess.TimeoutExpired:
            proc.kill()
            code = "timeout"
    stop.set()
    result["train_s"] = round(time.perf_counter() - t1, 1)
    result["exit"] = code
    result["snapshots"] = {}
    plys = sorted((result_dir / "ply").glob("point_cloud_*.ply"),
                  key=lambda p: int(p.stem.rsplit("_", 1)[1]))
    if plys:
        # The float splats first, so a failed export below never loses the training.
        with lock:
            shutil.copyfile(plys[-1], out / "point_cloud.ply")
            QUALITY.commit()
    for path in plys:
        step = int(path.stem.rsplit("_", 1)[1]) + 1
        try:
            splats = ply.read(path.read_bytes(), max_sh_degree=opt["export_sh_degree"])
            # SPZ's 24-bit fixed point (12 fractional bits) reaches +-2048 m; a splat past it (or
            # not finite) cannot be written. The cubicle's attempt 2 (2026-11-27) had one: MCMC
            # pushed a stray splat > 2 km out of a 5 m room. Dropped here, and counted.
            import numpy as np

            pos = np.asarray(splats.positions, np.float64)
            far = ~(np.abs(pos) < 2000.0).all(axis=1)
            if far.any():
                splats = splats.subset(~far)
            data = spz.encode(splats, antialiased=bool(opt["antialiased"]))
        except Exception as exc:  # noqa: BLE001 — record it; done.json is still written
            result.setdefault("export_errors", {})[str(step)] = f"{type(exc).__name__}: {exc}"
            continue
        with lock:
            (out / f"snap_{step}.spz").write_bytes(data)
        result["snapshots"][str(step)] = {"splats": len(splats), "mb": round(len(data) / 1e6, 2),
                                          "sh_degree": opt["export_sh_degree"],
                                          "dropped_past_2km": int(far.sum())}
    (out / "stats").mkdir(exist_ok=True)
    result["stats"] = {}
    for f in sorted((result_dir / "stats").glob("*.json")):
        shutil.copyfile(f, out / "stats" / f.name)
        if f.name.startswith("val_step"):
            result["stats"] = json.loads(f.read_text())
    renders = sorted((result_dir / "renders").glob("val_step*_*.png"))
    if renders:
        from PIL import Image

        (out / "val").mkdir(exist_ok=True)
        for p in renders[::4]:
            Image.open(p).convert("RGB").save(out / "val" / (p.stem + ".jpg"), quality=90)
    ckpts = sorted((result_dir / "ckpts").glob("ckpt_*_rank0.pt"))
    if "--pose-opt" in opt["trainer_args"] and ckpts:
        try:
            result["pose_deltas"] = _pose_deltas(ckpts[-1])
            (out / "pose_deltas.json").write_text(json.dumps(result["pose_deltas"], indent=1))
        except Exception as exc:  # noqa: BLE001 — a diagnostic only
            result["pose_deltas_error"] = f"{type(exc).__name__}: {exc}"
    result["log_tail"] = log_path.read_text(errors="replace").replace("\r", "\n")[-4000:]
    result["total_s"] = round(time.perf_counter() - t0, 1)
    with lock:
        (out / "done.json").write_text(json.dumps(result, indent=1))
    save_progress(final=True)
    print(f"[{arm}] done in {result['total_s']} s: exit {code}, {result['snapshots']}, "
          f"{result['stats']}", flush=True)
    return {k: v for k, v in result.items() if k != "log_tail"}


@app.function(image=image, volumes=VOLUMES, cpu=2, memory=16384, scaledown_window=2,
              timeout=1200)
def reexport_arm(run: str, spec: dict) -> dict:
    """An existing run's float ply exported again at another SH degree (no GPU, no training)."""
    from litereality_agent.models.splat import ply, spz

    t0 = time.perf_counter()
    rx = spec["reexport"]
    out = MOUNTS["quality"] / "arms" / run / spec["arm"]
    QUALITY.reload()
    DIFIX.reload()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    (out / "spec.json").write_text(json.dumps(spec, indent=1))
    src = MOUNTS[rx["volume"]]
    splats = ply.read((src / rx["ply"]).read_bytes(), max_sh_degree=int(rx["sh_degree"]))
    data = spz.encode(splats, antialiased=True)
    step = int(rx["step"])
    (out / f"snap_{step}.spz").write_bytes(data)
    source = json.loads((src / rx["done"]).read_text()) if rx.get("done") else {}
    result = {"run": run, "arm": spec["arm"], "gpu": None, "exit": 0,
              "reexport_of": f"{rx['volume']}:{rx['ply']}", "options": spec["options"],
              "source_command": source.get("command"), "stats": source.get("stats", {}),
              "train_s": source.get("train_s"), "source_gpu": source.get("gpu"),
              "snapshots": {str(step): {"splats": len(splats), "mb": round(len(data) / 1e6, 2),
                                        "sh_degree": int(rx["sh_degree"])}},
              "total_s": round(time.perf_counter() - t0, 1)}
    (out / "done.json").write_text(json.dumps(result, indent=1))
    (out / "progress.json").write_text(json.dumps({"final": True, "time": time.time()}))
    QUALITY.commit()
    print(f"[{spec['arm']}] re-exported: {result['snapshots']} in {result['total_s']} s",
          flush=True)
    return result


# ---- local ---------------------------------------------------------------------------------


def _arms_module():
    sys.path.insert(0, str(HERE))
    import arms

    return arms


def spent_usd() -> float:
    try:
        return float(sum(float(e.get("usd") or 0) for e in json.loads(SPEND_FILE.read_text())))
    except FileNotFoundError:
        return 0.0


def check_control() -> int:
    """The control's command, rebuilt locally with app.py's `_command`, against arm C's."""
    import importlib.util

    sys.path.insert(0, str(REPO / "src"))
    s = importlib.util.spec_from_file_location("splat_app_local", SPLAT / "app.py")
    splat_app = importlib.util.module_from_spec(s)
    s.loader.exec_module(splat_app)
    arms = _arms_module()
    done_c = json.loads((REPO / "results/difix/done_C.json").read_text())
    v2_opts = json.loads((arms.DATASETS["v2"]["local"] / "options.json").read_text())
    bad = 0
    for name in arms.ARMS:
        sp = arms.spec(name)
        ds = arms.DATASETS[sp["dataset"]]
        try:
            base = json.loads((ds["local"] / "options.json").read_text())
        except FileNotFoundError:
            base = v2_opts
            print(f"  ({name}: {ds['local']}/options.json not built yet; v2's used)")
        opt = splat_app._options({**base, **sp["options"]})
        cmd = splat_app._command(Path("/tmp/splat/data"), Path("/tmp/splat/result"), opt)[2:]
        if name == "control":
            same = cmd == done_c["command"]
            bad += not same
            print(f"control == results/difix C: {same}")
        else:
            ref = splat_app._command(Path("/tmp/splat/data"), Path("/tmp/splat/result"),
                                     splat_app._options({**v2_opts, **arms.CONTROL_OPTIONS}))[2:]
            added = [a for a in cmd if a not in ref]
            gone = [a for a in ref if a not in cmd]
            print(f"{name:14s} vs control: +{added} -{gone}  export SH {opt['export_sh_degree']}")
    return bad


def upload(dataset: str) -> None:
    arms = _arms_module()
    ds = arms.DATASETS[dataset]
    if ds["volume"] != "quality":
        raise SystemExit(f"{dataset} lives on {ds['volume']}; nothing to upload")
    for key in ("options", "tar"):
        local = ds["local"] / Path(ds[key]).name
        for k in range(6):
            t = time.perf_counter()
            r = subprocess.run(["modal", "volume", "put", "--force", "--env", "main",
                                "litereality-quality", str(local), "/" + ds[key]],
                               capture_output=True, text=True)
            if r.returncode == 0:
                print(f"uploaded {local} ({local.stat().st_size / 1e6:.0f} MB) in "
                      f"{time.perf_counter() - t:.0f} s", flush=True)
                break
            print(f"  upload failed (try {k + 1}): {r.stderr.strip()[-300:]}", flush=True)
            time.sleep(15 * (k + 1))
        else:
            raise SystemExit(f"could not upload {local}")


@app.local_entrypoint()
def main(run: str = "screen", arms: str = "", steps: int = 0, gpu: str = "H100",
         mode: str = "train"):
    if mode == "check":
        raise SystemExit(check_control())
    mod = _arms_module()
    names = [a for a in arms.split(",") if a]
    if not names:
        raise SystemExit("--arms a,b,... (known: " + ", ".join(mod.ARMS) + ")")
    est = {a: mod.est_usd(a, steps=steps or None) for a in names}
    spent = spent_usd()
    total = spent + sum(est.values())
    print(f"spent so far ${spent:.3f}; these arms ~${sum(est.values()):.2f} ({est}); "
          f"after: ~${total:.2f} of the ${mod.SPEND_CAP_USD:.0f} cap", flush=True)
    if total > mod.SPEND_CAP_USD:
        raise SystemExit("over the Modal budget: not launched")
    calls = {}
    for a in names:
        sp = mod.spec(a, steps or None)
        if sp["reexport"]:
            calls[a] = reexport_arm.spawn(run, sp)
        else:
            fn = train_arm if gpu == "H100" else train_arm.with_options(gpu=gpu)
            calls[a] = fn.spawn(run, sp)
        print(f"spawned {run}/{a}: {calls[a].object_id}", flush=True)
    # Waited on only for the log; detached, so a lost connection here never stops the jobs.
    for a, call in calls.items():
        while True:
            try:
                print(a, json.dumps(call.get(timeout=60), indent=1), flush=True)
                break
            except (TimeoutError, modal.exception.TimeoutError):
                continue
            except Exception as exc:  # noqa: BLE001 — the job carries on; read the volume
                print(f"{a}: {type(exc).__name__}: {exc}", flush=True)
                break


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--mode", choices=("check", "upload"), required=True)
    p.add_argument("--dataset", default=None)
    a = p.parse_args()
    if a.mode == "check":
        raise SystemExit(check_control())
    upload(a.dataset)
