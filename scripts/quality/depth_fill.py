"""PromptDA dense depth for a scan's uncached frames, as a DETACHED ephemeral Modal job.

    uv run --env-file .env python scripts/quality/depth_fill.py put SCAN        # requests -> volume
    MODAL_IMAGE_BUILDER_VERSION=2025.06 uv run --env-file .env modal run --detach --env main \
        scripts/quality/depth_fill.py --name NAME                                # refine on a GPU
    uv run --env-file .env python scripts/quality/depth_fill.py get SCAN        # volume -> cache

The pipeline refines dense depth by calling the deployed `litereality-depth` function from this
machine (models/splat/promptda.ModalDepthRefiner), a held-open call the local link may drop. Here
the very same requests (`promptda.request_item`) go up to the litereality-quality volume, an
ephemeral app runs the deployed app's own `refine` body (deploy/modal/depth/app.py: its image,
layer for layer, and its code; nothing is deployed) and writes the replies back, and `get`
caches them exactly as ModalDepthRefiner would (`promptda.save_dense`, keyed to the local LiDAR
map and photo). Frames to refine: the scan's depth_cache_fill.json "missing" (sharp_frames.py).
"""

from __future__ import annotations

import json
import pickle
import subprocess
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
DEPTH_APP = REPO / "deploy" / "modal" / "depth" / "app.py"
VOLUME_NAME = "litereality-quality"
MOUNT = Path("/vol")
BATCH = 16

if DEPTH_APP.is_file():                 # here: deploy/modal/depth/app.py (its image, `refine`)
    sys.path.insert(0, str(DEPTH_APP.parent))
    import app as _depth_app
    sys.path.pop(0)
else:                                   # inside the container: the same file at /root
    sys.path.insert(0, "/root")
    import depth_app as _depth_app
# add_local_file is lazy: in the container the local path is never read.
image = _depth_app.image.add_local_file(DEPTH_APP, "/root/depth_app.py")
GPUS = _depth_app.GPUS

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
app = modal.App("litereality-quality-depth")


@app.function(image=image, gpu=GPUS, volumes={MOUNT: volume}, cpu=4, memory=16384,
              scaledown_window=2, timeout=1200)
def refine_job(name: str) -> dict:
    sys.path.insert(0, "/root")
    import depth_app
    import torch

    t0 = time.perf_counter()
    folder = MOUNT / "depth" / name
    volume.reload()
    items = pickle.loads((folder / "requests.pkl").read_bytes())
    run = depth_app.refine.local if hasattr(depth_app.refine, "local") else depth_app.refine
    out = []
    for i in range(0, len(items), BATCH):
        out += run(items[i:i + BATCH], {"width": 960})
        print(f"[{name}] {len(out)} / {len(items)} frames", flush=True)
    (folder / "results.pkl").write_bytes(pickle.dumps(out))
    done = {"frames": len(items), "refined": len(out), "gpu": torch.cuda.get_device_name(0),
            "seconds": round(time.perf_counter() - t0, 1),
            "gpu_ms_mean": round(sum(r["ms"] for r in out) / max(1, len(out)), 1)}
    (folder / "done.json").write_text(json.dumps(done, indent=1))
    volume.commit()
    print(json.dumps(done), flush=True)
    return done


@app.local_entrypoint()
def main(name: str):
    call = refine_job.spawn(name)
    print(f"spawned depth fill {name}: {call.object_id}", flush=True)
    while True:
        try:
            print(json.dumps(call.get(timeout=60)), flush=True)
            return
        except (TimeoutError, modal.exception.TimeoutError):
            continue
        except Exception as exc:  # noqa: BLE001 — detached: the job carries on
            print(f"wait: {type(exc).__name__}: {exc}", flush=True)
            return


def _volume_cmd(*args: str, tries: int = 6) -> None:
    for k in range(tries):
        r = subprocess.run(["modal", "volume", *args, "--env", "main"], capture_output=True,
                           text=True)
        if r.returncode == 0:
            return
        print(f"  modal volume {args[0]} failed (try {k + 1}): {r.stderr.strip()[-300:]}",
              flush=True)
        time.sleep(10 * (k + 1))
    raise SystemExit(f"modal volume {' '.join(args)} failed {tries} times")


def _missing(scan: Path):
    sys.path.insert(0, str(REPO / "src"))
    from litereality_agent.models.splat import promptda, rgbd

    fill = json.loads((scan / "depth_cache_fill.json").read_text())
    want = set(fill["missing"])
    return promptda, [f for f in rgbd.load_frames(scan) if f.index in want]


def put(scan: Path, scratch: Path) -> None:
    promptda, frames = _missing(scan)
    items = [promptda.request_item(f) for f in frames]
    scratch.mkdir(parents=True, exist_ok=True)
    local = scratch / f"{scan.name}_requests.pkl"
    local.write_bytes(pickle.dumps(items))
    print(f"{len(items)} requests, {local.stat().st_size / 1e6:.1f} MB", flush=True)
    _volume_cmd("put", "--force", VOLUME_NAME, str(local), f"/depth/{scan.name}/requests.pkl")


def get(scan: Path, scratch: Path) -> None:
    promptda, frames = _missing(scan)
    local = scratch / f"{scan.name}_results.pkl"
    _volume_cmd("get", "--force", VOLUME_NAME, f"/depth/{scan.name}/results.pkl", str(local))
    by_name = {f"frame_{f.index:05d}": f for f in frames}
    saved = 0
    for r in pickle.loads(local.read_bytes()):
        f = by_name.get(r["name"])
        if f is not None:
            promptda.save_dense(f, promptda.decode_depth(r["depth"]))
            saved += 1
    still = [f.index for f in frames if not promptda.is_cached(f, 960)]
    fill = json.loads((scan / "depth_cache_fill.json").read_text())
    fill.update({"refined_on_modal": saved, "missing": still})
    (scan / "depth_cache_fill.json").write_text(json.dumps(fill, indent=1) + "\n")
    print(f"cached {saved} refined maps; still missing {len(still)}", flush=True)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("cmd", choices=("put", "get"))
    p.add_argument("scan")
    p.add_argument("--scratch", default=str(Path("~/LiteReality-scans/quality/depth_fill")
                                            .expanduser()))
    a = p.parse_args()
    (put if a.cmd == "put" else get)(Path(a.scan).expanduser(), Path(a.scratch).expanduser())
