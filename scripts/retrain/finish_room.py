"""A retrained room snapshot -> a served bundle: cut the bodies out against the scanned physics
(instances, as q_pose_opt_sh3_cut was), then the free clean-up (clean_room.py) and the wall and
carpet repaint (fix_walls.py), each a bundle dir of its own.

    uv run --frozen python scripts/retrain/finish_room.py SNAP.spz OUT_DIR [--report REPORT.json]
        [--scene run/atrium_stray_q/v2/physics/scene.xml] [--max-room 1450000] [--faint 0.03]

Writes OUT_DIR/cut (recut bundle + physics/scene_splat.xml), OUT_DIR/clean, OUT_DIR/final.
--max-room keeps the room splat under a splat budget (lowest opacity x volume dropped first).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from litereality_agent.models.splat import spz
from litereality_agent.pipeline import splatroom

REPO = Path(__file__).resolve().parents[2]


def cap_room(d: Path, most: int) -> None:
    meta = json.loads((d / "splat.json").read_text())
    s = spz.decode((d / meta["room"]).read_bytes())
    if len(s) <= most:
        return
    sc = np.exp(s.scales) if s.scales.max() < 5 and s.scales.min() < -1 else s.scales
    weight = s.opacities * np.cbrt(np.prod(sc, 1))          # how much a splat can show
    keep = np.sort(np.argsort(-weight)[:most])
    data = spz.encode(s.subset(keep))
    (d / meta["room"]).unlink()
    meta["room"] = f"room-{hashlib.sha256(data).hexdigest()[:16]}.spz"
    (d / meta["room"]).write_bytes(data)
    meta["counts"]["room"] = int(len(keep))
    (d / "splat.json").write_text(json.dumps(meta, indent=1))
    print(f"capped room {len(s)} -> {len(keep)}")


def clear_leaf(d: Path, scene: Path, door_from: Path | None) -> None:
    """Drop the room's splats in front of and inside each door leaf (up to PLATE_HALF on the room
    side): left in the room, they cover the door's own face in the call and stay hanging in the
    doorway when it opens. With `door_from` (a served bundle whose door stands where this scene
    has it), that bundle's door body replaces this one's: this capture's door trained with a dark
    lower half (the door stood open in part of the walk), the live one's is clean."""
    import importlib

    import mujoco

    sp = importlib.import_module("litereality_agent.pipeline.splatroom.split")
    meta = json.loads((d / "splat.json").read_text())
    s = spz.decode((d / meta["room"]).read_bytes())
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    floor = float(np.percentile(s.positions[:, 2], 1))
    pos = s.positions.astype(np.float64)
    drop = np.zeros(len(s), bool)
    other = json.loads((door_from / "splat.json").read_text()) if door_from else None
    for name in list(meta["bodies"]):
        b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        g = sp._doorway(pos, model, data, b, floor)
        if g is None:
            continue
        with np.errstate(all="ignore"):
            behind = (pos - g["c"]) @ g["back"]
        drop |= (np.abs(g["along"]) < g["half_u"] + 0.01) & (behind > -sp.PLATE_HALF) \
            & (behind < g["half_t"] + sp.DOOR_CLEAR) & (pos[:, 2] > floor + 0.03) \
            & (pos[:, 2] < g["top"])
        if other and name in other["bodies"]:
            (d / meta["bodies"][name]).unlink()
            meta["bodies"][name] = other["bodies"][name]
            shutil.copyfile(door_from / other["bodies"][name], d / other["bodies"][name])
            meta["counts"][name] = other["counts"][name]
            print(f"door {name}: body from {door_from}", flush=True)
    if drop.any():
        blob = spz.encode(s.subset(np.nonzero(~drop)[0]))
        (d / meta["room"]).unlink()
        meta["room"] = f"room-{hashlib.sha256(blob).hexdigest()[:16]}.spz"
        (d / meta["room"]).write_bytes(blob)
        meta["counts"]["room"] = int((~drop).sum())
    (d / "splat.json").write_text(json.dumps(meta, indent=1))
    print(f"door leaves: dropped {int(drop.sum())} room splats", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("snap", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--report", type=Path,
                    default=Path("~/LiteReality-scans/quality/data/sharp1920/bundle/report.json"
                                 ).expanduser())
    ap.add_argument("--scene", type=Path, default=REPO / "run/atrium_stray_q/v2/physics/scene.xml")
    ap.add_argument("--max-room", type=int, default=1_450_000)
    ap.add_argument("--door-from", default=str(REPO / "run/atrium_stray_q/v5_repaint"),
                    help="a served bundle whose door body to use ('none': keep this cut's)")
    ap.add_argument("--photo-door", type=Path,
                    help="the training set tar: rebuild each door leaf from its photos "
                         "(scripts/quality/photo_door.py)")
    ap.add_argument("--spawn", action="store_true",
                    help="store a default spawn view (walkthrough.py spawn) in the bundle")
    ap.add_argument("--boxes", action="store_true",
                    help="cut by the --scene's body boxes as they stand (e.g. the live bundle's "
                         "fitted scene_splat.xml) instead of finding the objects again: the "
                         "physics and the bodies' places stay exactly as served")
    ap.add_argument("--faint", type=float, default=0.03, help="clean_room.py's opacity floor")
    ap.add_argument("--fill-margin", type=float, default=0.12,
                    help="drop_bright_fills.py: fill discs this much brighter than their surface go")
    a = ap.parse_args()
    src = a.out / "src"
    src.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(a.snap, src / splatroom.RAW)
    rep = json.loads(a.report.read_text())
    rep.pop("clean", None)
    (src / "report.json").write_text(json.dumps(rep, indent=1))
    if not (a.out / "cut" / "splat.json").is_file():
        splatroom.recut(src, a.out / "cut", a.scene, instances=not a.boxes)
    py = [sys.executable]
    subprocess.run([*py, str(REPO / "scripts/quality/clean_room.py"), str(a.out / "cut"),
                    str(a.out / "clean"), str(a.faint)], check=True)
    cap_room(a.out / "clean", a.max_room)
    door_from = None if a.door_from.lower() == "none" else Path(a.door_from)
    clear_leaf(a.out / "clean", a.out / "cut" / "physics" / "scene_splat.xml", door_from)
    subprocess.run([*py, str(REPO / "scripts/quality/fix_walls.py"), str(a.out / "clean"),
                    str(a.out / "repaint")], check=True)
    shutil.rmtree(a.out / "final", ignore_errors=True)
    subprocess.run([*py, str(REPO / "scripts/quality/drop_bright_fills.py"), str(a.out / "repaint"),
                    str(a.out / "final"), str(a.fill_margin)], check=True)
    scene = a.out / "cut" / "physics" / "scene_splat.xml"
    if a.photo_door:
        for body in json.loads((a.out / "final" / "splat.json").read_text())["bodies"]:
            if "Door" in body:
                subprocess.run([*py, str(REPO / "scripts/quality/photo_door.py"),
                                str(a.out / "final"), str(scene), str(a.photo_door),
                                "--body", body], check=True)
    if a.spawn:
        subprocess.run([*py, str(REPO / "scripts/quality/walkthrough.py"), "spawn",
                        str(a.out / "final"), str(scene), "--write"], check=True)
    meta = json.loads((a.out / "final" / "splat.json").read_text())
    print(json.dumps(meta["counts"]), "total", sum(v for k, v in meta["counts"].items()
                                                   if k == "room" or k in meta["bodies"]))


if __name__ == "__main__":
    main()
