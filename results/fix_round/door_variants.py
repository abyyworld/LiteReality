"""(b) The door's blotches, by elimination: the screenshot views of the opened door (4, 5) blended on
the CPU (`contrib.raster`) with the door leaf made four ways, everything else as served live:

  live      the served door (`flatten_plate`: SH baked into the colour, deep layer replaced by a
            backing)
  raw_sh    the trained splats of the leaf as the snapshot has them (every layer within 8 cm of the
            leaf's plane, SH 1 kept), swung open on the same hinge
  raw_dc    the same with the higher SH dropped (DC only)
  front_dc  only the splats live keeps (the face), at their trained DC colour, no backing

If the blotches show in raw_sh they were trained in; if raw_dc keeps them they are DC, not SH.
Sheet: views/door_variants_<view>.jpg.

    uv run --frozen python results/fix_round/door_variants.py [view ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402
import contrib as R  # noqa: E402
import diagnose as D  # noqa: E402

CACHE = Path.home() / "LiteReality-scans/fix_round"
WORK = 360


def door_frames(door_rad):
    report = json.loads((C.LIVE / "report.json").read_text())
    model = mujoco.MjModel.from_xml_path(report["corrected_scene"])
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, C.DOOR)
    R0, t0 = np.asarray(data.xmat[b]).reshape(3, 3).copy(), np.asarray(data.xpos[b]).copy()
    j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, C.DOOR + "_hinge")
    data.qpos[model.jnt_qposadr[j]] = door_rad
    mujoco.mj_forward(model, data)
    R1, t1 = np.asarray(data.xmat[b]).reshape(3, 3).copy(), np.asarray(data.xpos[b]).copy()
    return (R0, t0), (R1, t1)


def main(views):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = C.spz()
    raw = m.decode((C.LIVE / "raw.spz.bin").read_bytes())
    meta = json.loads((C.LIVE / "splat.json").read_text())
    local = m.decode((C.LIVE / meta["bodies"][C.DOOR]).read_bytes())
    dsh = np.load(CACHE / "door_sh.npz")
    for v in views:
        p = json.loads(D.SEARCH.read_text())[v]["best"]
        door_deg = p[7]
        s, labels, names, poses = C.served(C.LIVE, np.radians(door_deg))
        k_door = names.index(C.DOOR)
        others = s.subset(labels != k_door)
        (R0, t0), (R1, t1) = door_frames(np.radians(door_deg))
        # the trained leaf: raw splats within 8 cm of the leaf's plane, inside its outline (+2 cm)
        lp = (raw.positions.astype(np.float64) - t0) @ R0          # into the door's frame
        lo, hi = local.positions.min(0), local.positions.max(0)
        thin = int(np.argmin(hi - lo))
        mid = (lo + hi) / 2
        inside = np.ones(len(raw), bool)
        for a in range(3):
            reach = 0.08 if a == thin else 0.02
            inside &= (lp[:, a] >= lo[a] - reach) & (lp[:, a] <= hi[a] + reach)
        leaf = raw.subset(inside)
        # as a body: local frame, then the opened pose
        Rrel = R1 @ R0.T
        leaf_open = leaf.transformed(Rrel, t1 - Rrel @ t0)
        leaf_dc = leaf_open.subset(np.arange(len(leaf_open)))
        leaf_dc.sh = None
        front = raw.subset(dsh["raw_index"]).transformed(Rrel, t1 - Rrel @ t0)
        front.sh = None
        variants = {"live": s,
                    "raw_sh": m.Splats.concat([others, leaf_open]),
                    "raw_dc": m.Splats.concat([others.subset(np.arange(len(others))), leaf_dc]),
                    "front_dc": m.Splats.concat([others, front])}
        if variants["raw_dc"].sh is not None:
            pass
        w0, h0 = D.SIZES[v]
        k = WORK / w0
        size = (WORK, int(round(h0 * k)))
        x, y, yaw, pitch, f, cx, cy, _ = p
        pose = C.cam_pose((x, y, C.EYE_Z), np.radians(yaw), np.radians(pitch))
        imgs = {}
        for name, sp in variants.items():
            r = R.raster(sp, pose, f * k, cx * k, cy * k, size, log=lambda *a: None)
            imgs[name] = np.clip(r["rgb"], 0, 1)
            print(v, name, len(sp), flush=True)
        fig, axes = plt.subplots(1, 5, figsize=(16, 16 * h0 / w0 / 5 + 0.5))
        from PIL import Image
        shot = np.asarray(Image.open(Path("/private/tmp/claude-501/-Users-abyyworld-Desktop-llms-working-here-litereality/3dba2112-c4f5-423b-8511-99fb562955c0/images") / f"{v}.webp").convert("RGB").resize(size),
                          float) / 255
        for ax, (title, im) in zip(axes, [("screenshot", shot)] + list(imgs.items())):
            ax.imshow(im)
            ax.set_title(title, fontsize=9)
            ax.axis("off")
        fig.tight_layout()
        out = C.OUT / "views" / f"door_variants_{v}.jpg"
        fig.savefig(out, dpi=110)
        plt.close(fig)
        np.savez_compressed(CACHE / f"door_variants_{v}.npz", **imgs)
        print(out, f"leaf: {len(leaf)} trained splats in the slab, live keeps "
                   f"{len(dsh['raw_index'])} + backing", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or ["4", "5"])
