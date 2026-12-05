"""Make a scanned room look real from anywhere a person can walk: one command per stage, or `all`.

    P="env -u MODAL_TOKEN_ID -u MODAL_TOKEN_SECRET MODAL_IMAGE_BUILDER_VERSION=2025.06 uv run --frozen"
    $P python scripts/quality/make_room_real.py all --room atrium_stray --run f1 \
        --bundle LIVE_BUNDLE_DIR --scene LIVE_SCENE.xml --dataset data/all1920.tar \
        --work ~/LiteReality-scans/real [--publish]

Stages (each reads what the last one wrote under WORK/RUN):
  bench    the walkthrough benchmark of the live bundle (walkthrough.py: fixed poses over the
           free floor at eye height, plus near-door and spawn views, Spark render, MUSIQ /
           CLIP-IQA / MANIQA / TOPIQ scored on Modal by scripts/quality/iqa_app.py)
  train    a full retrain on Modal (scripts/retrain/train_difix_room.py, H100): the r3_cap recipe
           (all sharp frames at full res, ARKit poses refined, LiDAR seeds, MCMC to 2.6M,
           antialiased, bilateral grid, dense depth + normal losses, 40k steps) plus eight
           progressive pseudo-view rounds repaired by NVIDIA Fixer with coverage-aware targets
           (scripts/difix/litereality_fixer.py; Fixer served by scripts/quality/fixer_app.py)
  finish   SH 1 snapshot -> finish_room.py (instance recut so bodies and the chair move test
           work, clean-up, splat budget, photo-textured door, wall / carpet repaint, spawn on the
           open floor) -> walkthrough of the new bundle -> the gate: no textured view worse than
           the published one and the mean clearly better
  publish  only when the gate passed: upload_bundle to the hosted room call's volume

Levels used (owner's rule: pretrained first, LoRA only if needed, no generative training from
scratch): Fixer is used with its pretrained weights; only the splats are optimised per scene.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
Q = REPO / "scripts" / "quality"
VOL = "litereality-retrain"
UV = ["uv", "run", "--frozen"]
OPTIONS = {"dense_depth": True, "normal_lambda": 0.05, "cap_max": 2600000, "steps": 40000,
           "snapshots": [40000], "export_sh_degree": 1, "batch_size": 2,
           "trainer_args": ["--pose-opt", "--pose-opt-lr", "1e-5", "--pose-opt-reg", "1e-6"]}
# eight progressive Fixer rounds, pseudo views drawn on 85% of steps at full weight; targets keep the
# Fixer output where the splats were never observed (WL / HF floors) and drop hallucinated patches
# (LPIPS gate); 160 walk views plus 24 near-door views a round (walkthrough.py train-poses)
FIXER = {"steps": [12000, 15000, 18000, 22000, 26000, 30000, 34000, 37000], "prob": 0.85,
         "lambda": 1.0, "env": {"LR_REPAIR": "fixer", "LR_HF_MIN": "1.0", "LR_WL_MIN": "0.9",
                                "LR_LP_VIEW": "0.40", "LR_LP_LO": "0.33", "LR_LP_HI": "0.45"}}
POSES = ["--rounds", "8", "--scale", "1.25", "--door", "24"]


def env() -> dict:
    e = {k: v for k, v in os.environ.items() if k not in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET")}
    e.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")
    return e


def run(cmd: list, **kw) -> None:
    print("+", " ".join(map(str, cmd)), flush=True)
    subprocess.run(list(map(str, cmd)), check=True, cwd=REPO, env=env(), **kw)


def modal(*args) -> None:
    run([*UV, "modal", *args])


def views_for(room: str) -> Path:
    return REPO / "results" / "quality" / (
        "walkthrough_views.json" if room == "atrium_stray" else f"walkthrough_views_{room}.json")


def bench(bundle: Path, scene: Path, room: str, stem: Path, against: Path | None) -> dict:
    v = views_for(room)
    if not v.exists():
        run([*UV, "python", Q / "walkthrough.py", "poses", bundle, scene, v])
    run([*UV, "--with", "playwright", "python", Q / "walkthrough.py", "render", bundle, scene, v,
         stem])
    modal("deploy", "--env", "main", Q / "iqa_app.py")
    run([*UV, "python", Q / "walkthrough.py", "score", stem, "--modal",
         *(["--against", against] if against else [])])
    return json.loads(stem.with_suffix(".json").read_text())


def gate(new: dict, old: dict) -> tuple[bool, str]:
    """Every textured view no worse (walkthrough.py's worse_combined: the relative change averaged
    over the four metrics above -3.5%; plain walls left out), the mean better on most metrics and
    MUSIQ up 2% or more."""
    worse = new["worse_combined"]
    better = sum(new["mean"][m] > old["mean"][m] for m in old["mean"] if m in new["mean"])
    ok = not worse and better >= max(1, len(new["mean"]) - 1) and \
        new["mean"]["musiq"] > old["mean"]["musiq"] * 1.02
    return ok, f"worse views {worse}; {better}/{len(new['mean'])} metrics better"


def train(a) -> None:
    work = a.work / a.run
    work.mkdir(parents=True, exist_ok=True)
    poses = work / "novel_poses.npy"
    if not poses.exists():
        run([*UV, "python", Q / "walkthrough.py", "train-poses", a.bundle, a.scene, poses, *POSES])
    (work / "options.json").write_text(json.dumps(OPTIONS))
    (work / "difix.json").write_text(json.dumps(FIXER))
    (work / "dataset_ref").write_text(a.dataset)
    for f in ("dataset_ref", "options.json", "novel_poses.npy", "difix.json"):
        modal("volume", "put", "--force", "--env", "main", VOL, work / f, f"/{a.run}/{f}")
    modal("deploy", "--env", "main", Q / "fixer_app.py")
    modal("run", "--detach", "--env", "main", REPO / "scripts/retrain/train_difix_room.py",
          "--mode", "arm", "--run", a.run)
    while True:                                   # the job writes done.json last
        time.sleep(120)
        r = subprocess.run([*UV, "modal", "volume", "get", "--force", "--env", "main", VOL,
                            f"/{a.run}/done.json", str(work)], cwd=REPO, env=env(),
                           capture_output=True)
        if r.returncode == 0 and (work / "done.json").exists():
            break
    for f in ("snap.spz", "point_cloud.ply"):
        modal("volume", "get", "--force", "--env", "main", VOL, f"/{a.run}/{f}", work)
    modal("volume", "get", "--force", "--env", "main", VOL, f"/{a.run}/difix", work)
    print(json.loads((work / "done.json").read_text()).get("stats"))


def finish(a) -> Path:
    work = a.work / a.run
    run([*UV, "python", REPO / "scripts/retrain/finish_room.py", work / "snap.spz", work / "b",
         "--scene", a.finish_scene, "--max-room", a.max_room, "--door-from", "none",
         "--photo-door", a.photos, "--spawn"])
    return work / "b" / "final"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["bench", "train", "finish", "publish", "all"])
    ap.add_argument("--room", default="atrium_stray")
    ap.add_argument("--label", default="big cubicle room")
    ap.add_argument("--run", required=True)
    ap.add_argument("--bundle", type=Path, required=True, help="the live bundle dir")
    ap.add_argument("--scene", type=Path, required=True, help="the live bundle's physics XML")
    ap.add_argument("--finish-scene", type=Path,
                    default=REPO / "run/atrium_stray_q/v2/physics/scene.xml",
                    help="the scanned physics scene the recut uses")
    ap.add_argument("--dataset", default="data/all1920.tar", help="the training set on the volume")
    ap.add_argument("--photos", type=Path,
                    default=Path("~/LiteReality-scans/quality/data/all1920/dataset.tar").expanduser(),
                    help="local copy of the training set: photos for the photo-textured door")
    ap.add_argument("--against", type=Path, default=None,
                    help="score stem of the published bundle to gate against (default: the first "
                         "live benchmark)")
    ap.add_argument("--max-room", type=int, default=1_150_000)
    ap.add_argument("--work", type=Path, default=Path("~/LiteReality-scans/real").expanduser())
    ap.add_argument("--publish", action="store_true")
    a = ap.parse_args()
    qdir = REPO / "results" / "quality"
    live = qdir / f"walkthrough_{a.room}_live"
    if a.stage in ("bench", "all") and not live.with_suffix(".json").exists():
        bench(a.bundle, a.scene, a.room, live, None)
    if a.stage in ("train", "all"):
        train(a)
    if a.stage in ("finish", "all"):
        out = finish(a)
        new = bench(out, out.parent / "cut" / "physics" / "scene_splat.xml", a.room,
                    qdir / f"walkthrough_{a.room}_{a.run}", a.against or live)
        ok, why = gate(new, json.loads((a.against or live).with_suffix(".json").read_text()))
        print("gate:", "PASS" if ok else "FAIL", why)
        (a.work / a.run / "gate.json").write_text(json.dumps({"pass": ok, "why": why}))
    if a.stage == "publish" or (a.stage == "all" and a.publish):
        g = json.loads((a.work / a.run / "gate.json").read_text())
        if not g["pass"]:
            sys.exit(f"gate failed: {g['why']}")
        publish(a.room, a.work / a.run / "b" / "final",
                a.work / a.run / "b" / "cut" / "physics" / "scene_splat.xml", a.label)


def publish(room: str, out: Path, scene: Path, label: str) -> None:
    """The bundle to /splats/<room>/ and, as the recut moved the bodies, its physics as the
    library's version of the room (stage objects)."""
    os.environ.pop("MODAL_TOKEN_ID", None)
    os.environ.pop("MODAL_TOKEN_SECRET", None)
    import modal as m

    from litereality_agent.pipeline import splatroom
    from litereality_agent.room_ops.roomcall import hosted

    vol = m.Volume.from_name(hosted.SCENES_VOLUME, environment_name="main")
    sent = splatroom.upload_bundle(vol, room, out, json.loads((out / "splat.json").read_text()))
    print(f"published {out} as {room}: {sent / 1e6:.1f} MB sent")
    print(hosted.add_to_library(scene, name=room, volume=vol, label=label, stage="objects"))
    shutil.copytree(out, out.parent / "published", dirs_exist_ok=True)


if __name__ == "__main__":
    main()
