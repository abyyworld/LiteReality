"""COLMAP 4 (ALIKED + LightGlue, exhaustive) on the 197-photo cubicle capture: our own alignment.

Adapted from scripts/poses/colmap/run_colmap.py (atrium video: sequential matching, 693 frames). Same
official COLMAP docker image and the same image definition (so Modal reuses the cached build).

    photos   : ~/LiteReality-scans/cubicle_photos/jpg_1920 (1440x1920, upright portrait), minus the 2
               photos with a hand and the 2 badly motion-blurred ones -> 193; uploaded as one tar to
               the volume litereality-poses at /cubicle/images_1920.tar (make_tar.py)
    features : ALIKED n16rot, max 4096 per photo, fed at 1920 px long side
    matching : LightGlue for ALIKED, EXHAUSTIVE (193*192/2 = 18,528 pairs)
    camera   : ONE shared SIMPLE_RADIAL camera. The RealityScan XMP says FocalLength35mm = 24 (iPhone 1x).
               35 mm equivalence is defined on the diagonal (43.27 mm), so at 1440x1920 (diagonal
               2400 px) f = 24 / 43.267 * 2400 = 1331.3 px (= 2795.6 px at 3024x4032); cx, cy = 720, 960.
               Refined by bundle adjustment.
    mappers  : global_mapper (GLOMAP in COLMAP 4); if its largest model misses photos, the incremental
               mapper as a second try on the same database. Both are kept; models.json compares them.

DETACHED Modal job; results on the volume litereality-poses under /cubicle_colmap/<run>/:

    MODAL_IMAGE_BUILDER_VERSION=2025.06 uv run --env-file ~/LiteReality/.env modal run --detach \
        --env main scripts/cubicle/colmap_photos.py --run aliked_exh

    OUT: progress.json, run.log, database.db, <mapper>/<i>/ (BIN) and <mapper>_txt/<i>/ (TXT),
         models.json, done.json (last)

Re-map only, CPU container, reusing an earlier run's database:
    ... colmap_photos.py --run incr2 --db-from aliked_exh --mappers incremental --mapper-args "..."
"""

from __future__ import annotations

import json
import math
import re
import shlex
import shutil
import subprocess
import tarfile
import threading
import time
from pathlib import Path

import modal

COLMAP_IMAGE = "colmap/colmap:20261109.9263"
GPU = ["A10G", "L4", "T4"]  # A10 matched the atrium 3x faster than a T4: cheaper per job
W, H = 1440, 1920
F35 = 24.0
FX0 = round(F35 / math.hypot(36.0, 24.0) * math.hypot(W, H), 1)  # 1331.3
N_EXPECTED = 193
CUDNN_LIB = "/usr/local/lib/python3.12/site-packages/nvidia/cudnn/lib"

image = (
    modal.Image.from_registry(COLMAP_IMAGE, add_python="3.12")
    # ONNX Runtime's CUDA provider needs cuDNN 9, which the CUDA *runtime* image lacks.
    .pip_install("nvidia-cudnn-cu12==9.10.2.21", "numpy")
    .env({"LD_LIBRARY_PATH": f"{CUDNN_LIB}:/usr/local/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64",
          # the CUDA 12.9 base image demands driver >= 12.9 via NVIDIA_REQUIRE_CUDA; skip that gate
          "NVIDIA_DISABLE_REQUIRE": "1"})
)
app = modal.App("cubicle-colmap", image=image)
vol = modal.Volume.from_name("litereality-poses")


@app.function(gpu=GPU, cpu=8, memory=16384, timeout=2 * 3600, volumes={"/vol": vol})
def job_gpu(run_name: str, max_features: int = 4096, mappers: str = "global,incremental_if_missing",
            mapper_args: str = "", max_image_size: int = 1920):
    _wrap(run_name, max_features, mappers, "", mapper_args, max_image_size)


@app.function(cpu=8, memory=16384, timeout=2 * 3600, volumes={"/vol": vol})
def job_cpu(run_name: str, db_from: str, mappers: str = "incremental", mapper_args: str = ""):
    _wrap(run_name, 0, mappers, db_from, mapper_args, 0)


def _wrap(run_name, max_features, mappers, db_from, mapper_args, max_image_size):
    import traceback

    t = time.time()
    out = Path("/vol/cubicle_colmap") / run_name
    out.mkdir(parents=True, exist_ok=True)
    try:
        _job(out, max_features, mappers, db_from, mapper_args, max_image_size, t)
    except Exception:  # noqa: BLE001
        tb = traceback.format_exc()
        print(tb, flush=True)
        (out / "done.json").write_text(json.dumps({"ok": False, "error": tb,
                                                   "container_seconds": round(time.time() - t, 1)}))
        vol.commit()
        raise


def _job(out: Path, max_features: int, mappers: str, db_from: str, mapper_args: str,
         max_image_size: int, t_container: float):
    log = open(out / "run.log", "a")
    stages: dict = {}

    def say(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    def progress(stage, **kw):
        stages[stage] = round(time.time() - t_container, 1)
        (out / "progress.json").write_text(json.dumps({"stage": stage, "stages": stages, **kw}))
        say(f"{stage} {kw}")
        vol.commit()

    stop = threading.Event()

    def committer():
        while not stop.wait(60):
            try:
                vol.commit()
            except Exception as e:  # noqa: BLE001
                print("commit failed", e, flush=True)

    threading.Thread(target=committer, daemon=True).start()

    def colmap(*args, capture=False):
        cmd = ["colmap", *map(str, args)]
        say("$ " + shlex.join(cmd))
        t0 = time.time()
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        text = []
        for line in p.stdout:
            log.write(line)
            print(line, end="", flush=True)
            text.append(line)
        log.flush()
        if p.wait() != 0:
            raise RuntimeError(f"colmap {args[0]} exited {p.returncode}")
        return ("".join(text), time.time() - t0) if capture else time.time() - t0

    gpu_name = subprocess.run("nvidia-smi --query-gpu=name,driver_version --format=csv,noheader "
                              "2>/dev/null || echo cpu", shell=True, capture_output=True,
                              text=True).stdout.strip()
    say(f"gpu {gpu_name}")
    work = Path("/tmp/work")
    imgs = work / "images"
    imgs.mkdir(parents=True, exist_ok=True)
    with tarfile.open("/vol/cubicle/images_1920.tar") as tf:
        tf.extractall(work / "raw", filter="data")
    for p in sorted((work / "raw").rglob("*.jpg")):
        if not p.name.startswith("._"):  # macOS AppleDouble entries in the tar
            (imgs / p.name).symlink_to(p)
    names = sorted(p.name for p in imgs.iterdir())
    if len(names) != N_EXPECTED:
        raise RuntimeError(f"expected {N_EXPECTED} photos, found {len(names)}")
    progress("untarred", n=len(names), first=names[0], last=names[-1], fx0=FX0)

    db = work / "database.db"
    t_ext = t_match = 0.0
    if db_from:  # re-map only: reuse the features + matches of an earlier run
        shutil.copy(Path("/vol/cubicle_colmap") / db_from / "database.db", db)
    else:
        t_ext = colmap("feature_extractor", "--database_path", db, "--image_path", imgs,
                       "--ImageReader.single_camera", 1, "--ImageReader.camera_model", "SIMPLE_RADIAL",
                       "--ImageReader.camera_params", f"{FX0},{W / 2},{H / 2},0",
                       "--FeatureExtraction.use_gpu", 1,
                       "--FeatureExtraction.max_image_size", max_image_size,
                       "--FeatureExtraction.type", "ALIKED_N16ROT",
                       "--AlikedExtraction.max_num_features", max_features)
        progress("features", seconds=round(t_ext, 1))
        t_match = colmap("exhaustive_matcher", "--database_path", db, "--FeatureMatching.use_gpu", 1,
                         "--FeatureMatching.type", "ALIKED_LIGHTGLUE")
        shutil.copy(db, out / "database.db")  # so the mappers can be re-run without re-matching
        progress("matched", seconds=round(t_match, 1))


    def analyze(mdir: Path) -> dict:
        text, _ = colmap("model_analyzer", "--path", mdir, capture=True)
        st = {}
        for key, pat in [("registered", r"Registered images:\s*(\d+)"), ("points3D", r"Points:\s*(\d+)"),
                         ("observations", r"Observations:\s*(\d+)"),
                         ("mean_track_length", r"Mean track length:\s*([\d.]+)"),
                         ("mean_obs_per_image", r"Mean observations per image:\s*([\d.]+)"),
                         ("mean_reproj_px", r"Mean reprojection error:\s*([\d.]+)")]:
            m = re.search(pat, text)
            if m:
                st[key] = float(m.group(1)) if "." in m.group(1) else int(m.group(1))
        return st

    def export(tag: str, sparse: Path, seconds: float) -> list:
        models = []
        for mdir in sorted((p for p in sparse.iterdir() if p.is_dir()), key=lambda p: int(p.name)):
            dst = out / tag / mdir.name
            dst.mkdir(parents=True, exist_ok=True)
            for f in mdir.iterdir():
                shutil.copy(f, dst / f.name)
            txt = out / f"{tag}_txt" / mdir.name
            txt.mkdir(parents=True, exist_ok=True)
            colmap("model_converter", "--input_path", mdir, "--output_path", txt, "--output_type", "TXT")
            cams = {}
            for line in (txt / "cameras.txt").read_text().splitlines():
                if line and not line.startswith("#"):
                    f = line.split()
                    cams[int(f[0])] = {"model": f[1], "w": int(f[2]), "h": int(f[3]),
                                       "params": [float(x) for x in f[4:]]}
            reg = []
            lines = [x for x in (txt / "images.txt").read_text().splitlines() if not x.startswith("#")]
            for line in lines[::2]:
                f = line.split()
                if len(f) >= 10:
                    reg.append(f[9])
            st = analyze(mdir)
            models.append({"mapper": tag, "id": mdir.name, "registered": len(reg), **st,
                           "cameras": cams, "images": sorted(reg), "mapper_seconds": round(seconds, 1)})
            say(f"{tag} model {mdir.name}: {len(reg)} images, {st}, cameras {cams}")
        models.sort(key=lambda m: -m["registered"])
        return models

    all_models: list = []
    timing = {"features_s": round(t_ext, 1), "matching_s": round(t_match, 1)}
    todo = [m.strip() for m in mappers.split(",") if m.strip()]
    for mp in todo:
        if mp == "incremental_if_missing":
            best = max((m["registered"] for m in all_models), default=0)
            if best >= N_EXPECTED:
                say("global mapper registered every photo: no incremental run")
                continue
            mp = "incremental"
        sparse = work / mp
        sparse.mkdir(exist_ok=True)
        if mp == "global":
            t_map = colmap("global_mapper", "--database_path", db, "--image_path", imgs,
                           "--output_path", sparse, "--GlobalMapper.ba_refine_focal_length", 1,
                           *shlex.split(mapper_args))
        elif mp == "incremental":
            t_map = colmap("mapper", "--database_path", db, "--image_path", imgs,
                           "--output_path", sparse, "--Mapper.ba_refine_focal_length", 1,
                           "--Mapper.num_threads", 8, *shlex.split(mapper_args))
        else:
            raise ValueError(mp)
        timing[f"{mp}_s"] = round(t_map, 1)
        progress(f"mapped_{mp}", seconds=round(t_map, 1))
        all_models += export(mp, sparse, t_map)
        (out / "models.json").write_text(json.dumps(all_models, indent=1))
        vol.commit()

    container_s = time.time() - t_container
    stop.set()
    (out / "models.json").write_text(json.dumps(all_models, indent=1))
    progress("done", timing=timing)
    (out / "done.json").write_text(json.dumps({
        "ok": True, "models": [(m["mapper"], m["id"], m["registered"]) for m in all_models],
        "container_seconds": round(container_s, 1), "timing": timing, "gpu": gpu_name,
        "colmap_image": COLMAP_IMAGE, "fx0": FX0, "max_features": max_features,
        "max_image_size": max_image_size, "db_from": db_from, "mapper_args": mapper_args,
        "mappers": mappers}))
    vol.commit()


@app.local_entrypoint()
def main(run: str = "aliked_exh", max_features: int = 4096, mappers: str = "global,incremental_if_missing",
         db_from: str = "", mapper_args: str = "", max_image_size: int = 1920):
    if db_from:
        call = job_cpu.spawn(run, db_from, mappers, mapper_args)
    else:
        call = job_gpu.spawn(run, max_features, mappers, mapper_args, max_image_size)
    print("spawned", call.object_id)


@app.function(cpu=1, memory=2048, timeout=600)
def probe():
    cmd = ("colmap -h 2>&1 | head -2; "
           "for c in feature_extractor exhaustive_matcher global_mapper mapper model_analyzer; do echo == $c; "
           "colmap $c -h 2>&1 | grep -- '--' | grep -i -E 'type|ImageReader\\.(camera|single)|max_image|"
           "max_num_features|aliked|lightglue|block|refine|min_num_matches|num_threads|use_gpu|"
           "multiple_models|init_|abs_pose|filter|max_reg|ignore|min_model|extract_colors|ba_global|"
           "global_positioning|rotation|track|max_num|min_inlier|path' ; done")
    subprocess.run(cmd, shell=True)


@app.local_entrypoint()
def probe_main():
    probe.remote()
