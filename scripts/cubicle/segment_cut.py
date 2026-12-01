"""Step 2 of the cubicle cut: vote the photo masks onto the splats, find the objects, build the
physics, and write a room-call bundle. No GPU, no Modal.

The cubicle has no RoomPlan and no LiDAR, so this does what `splatroom.masks` does for scanned
rooms (FlashSplat-style voting) but finds the objects from the masks' names instead of RoomPlan
boxes, and decides visibility from the splat itself (a z-buffer of its opaque centres) instead
of LiDAR depth.

    uv run --frozen python scripts/cubicle/segment_cut.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy import ndimage

from litereality_agent.models.splat import spz
from litereality_agent.models.splat.spz import Splats, quat_multiply
from litereality_agent.pipeline.splatroom import write_bundle
from litereality_agent.pipeline.splatroom.instances import floor_height
from litereality_agent.pipeline.splatroom.split import Split, _footprint, fill_floor

ROOT = Path(__file__).resolve().parents[2]
SCAN = Path.home() / "LiteReality-scans/cubicle_photos/trainset/ours"
MASKS = Path.home() / "LiteReality-scans/cubicle_seg/masks"
# CUBICLE_SPLAT=lichtfeld cuts the LichtFeld Studio splat (aligned by align_lichtfeld.py) instead.
WHICH = __import__("os").environ.get("CUBICLE_SPLAT", "ours")
RAW = ROOT / f"run/cubicle/{WHICH}/raw.spz.bin"
OUT = ROOT / ("run/cubicle/seg" if WHICH == "ours" else f"run/cubicle/seg_{WHICH}")
CAM_W = 1440
MIN_SEEN, MIN_IN, MIN_RATIO = 4, 3, 0.5
VOXEL = 0.04
# movable things: label -> (body name prefix, kg, min splats, max horizontal size m)
MOVABLE = {"chair": ("Chair", 6.0, 3000, 1.0), "computer tower": ("Tower", 8.0, 800, 0.7),
           "computer monitor": ("Monitor", 4.0, 800, 0.9), "keyboard": ("Keyboard", 0.7, 300, 0.6),
           "backpack": ("Backpack", 3.0, 800, 0.8), "laptop": ("Laptop", 1.5, 300, 0.5)}
STATIC = ("desk", "door")


def q2r(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def cameras():
    f, cx, cy, k = map(float, (SCAN / "metric_txt/cameras.txt").read_text()
                       .strip().splitlines()[-1].split()[4:8])
    out = {}
    for line in (SCAN / "metric_txt/images.txt").open():
        p = line.split()
        if len(p) == 10 and p[9].endswith(".jpg"):
            out[Path(p[9]).stem] = (q2r(list(map(float, p[1:5]))), np.array(list(map(float, p[5:8]))))
    return (f, cx, cy, k), out


def zbuffer(u, v, z, ok, h, w, grow=2):
    zb = np.full((h, w), np.inf)
    np.minimum.at(zb, (v[ok], u[ok]), z[ok])
    return ndimage.minimum_filter(zb, size=2 * grow + 1)


def vote(P, opac, labels):
    (f, cx, cy, k), cams = cameras()
    seen = np.zeros(len(P), np.int32)
    far = (np.abs(P) > 20).any(1)
    hits = np.zeros((len(P), len(labels)), np.int32)
    files = sorted(MASKS.glob("*.npz"))
    for fi in files:
        if fi.stem not in cams:
            continue
        z = np.load(fi)
        masks, labs = z["masks"], list(z["labels"])
        h, w = masks.shape[1:] if len(masks) else (640, 480)
        s = w / CAM_W
        R, t = cams[fi.stem]
        X = np.where(far[:, None], 0.0, P) @ R.T + t
        d = X[:, 2]
        front = (d > 0.05) & ~far
        xn, yn = X[:, 0] / np.where(front, d, 1), X[:, 1] / np.where(front, d, 1)
        rr = 1 + k * (xn * xn + yn * yn)
        u = np.round((f * xn * rr + cx) * s - 0.5).astype(int)
        v = np.round((f * yn * rr + cy) * s - 0.5).astype(int)
        inside = front & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        zb = zbuffer(u, v, d, inside & (opac > 0.5), h, w)
        vis = inside.copy()
        vis[inside] = d[inside] <= zb[v[inside], u[inside]] * 1.04 + 0.03
        seen += vis
        if not len(masks):
            continue
        # exclusive: a pixel two masks claim goes to the smaller one (the nearer object)
        own = np.full((h, w), -1)
        for m_i in np.argsort([-m.sum() for m in masks]):
            own[masks[m_i]] = labels.index(labs[m_i]) if labs[m_i] in labels else -1
        lab = np.full(len(P), -1)
        lab[vis] = own[v[vis], u[vis]]
        idx = np.nonzero(lab >= 0)[0]
        np.add.at(hits, (idx, lab[idx]), 1)
    ratio = hits / np.maximum(seen, 1)[:, None]
    best = ratio.argmax(1)
    ok = (seen >= MIN_SEEN) & (hits[np.arange(len(P)), best] >= MIN_IN) & \
         (ratio[np.arange(len(P)), best] >= MIN_RATIO)
    return np.where(ok, best, -1), seen, len(files)


def components(P, mask, min_n):
    """26-connected groups of `mask` splats on a VOXEL grid, biggest first."""
    idx = np.nonzero(mask)[0]
    if not len(idx):
        return []
    g = np.floor(P[idx] / VOXEL).astype(int)
    g0 = g.min(0)
    g -= g0
    occ = np.zeros(g.max(0) + 1, bool)
    occ[tuple(g.T)] = True
    lab, n = ndimage.label(ndimage.binary_closing(occ, iterations=1) | occ,
                           structure=np.ones((3, 3, 3)))
    per = lab[tuple(g.T)]
    groups = [idx[per == c] for c in range(1, n + 1)]
    return sorted([gr for gr in groups if len(gr) >= min_n], key=len, reverse=True)


def obb(P):
    """Yaw-aligned box: centre, yaw, half extents."""
    xy = P[:, :2] - P[:, :2].mean(0)
    evals, evecs = np.linalg.eigh(np.cov(xy.T))
    a = evecs[:, 1]
    yaw = math.atan2(a[1], a[0])
    c, s = math.cos(yaw), math.sin(yaw)
    loc = xy @ np.array([[c, -s], [s, c]])
    lo, hi = np.percentile(loc, 2, 0), np.percentile(loc, 98, 0)
    zlo, zhi = np.percentile(P[:, 2], 1), np.percentile(P[:, 2], 99)
    mid = (lo + hi) / 2
    centre = np.r_[P[:, :2].mean(0) + np.array([[c, -s], [s, c]]) @ mid, (zlo + zhi) / 2]
    return centre, yaw, np.r_[(hi - lo) / 2, (zhi - zlo) / 2]


def body_geoms(name, P, centre, yaw, floor, kg, bands):
    """Boxes in the body frame: one per height band (a chair's base, seat and back)."""
    c, s = math.cos(yaw), math.sin(yaw)
    loc = (P - centre) @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    zr = P[:, 2] - floor
    edges = bands or [zr.min() - 1, zr.max() + 1]
    boxes = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (zr >= lo) & (zr < hi)
        if m.sum() < 50:
            continue
        a, b = np.percentile(loc[m], 3, 0), np.percentile(loc[m], 97, 0)
        half = np.maximum((b - a) / 2, 0.01)
        boxes.append(((a + b) / 2, half))
    vol = sum(float(np.prod(h)) * 8 for _, h in boxes)
    return "\n".join(
        f'      <geom name="{name}_{i}" type="box" pos="{p[0]:.4f} {p[1]:.4f} {p[2]:.4f}" '
        f'size="{h[0]:.4f} {h[1]:.4f} {h[2]:.4f}" mass="{kg * float(np.prod(h)) * 8 / vol:.3f}" '
        f'friction="0.55 0.03 0.005" rgba="0.6 0.6 0.65 1"/>'
        for i, (p, h) in enumerate(boxes))


def walls(P, opac, floor):
    """Axis-aligned room shell: robust extents of the opaque splats between knee and head
    height (plain white walls carry few splats, so peaks are unreliable here)."""
    m = (opac > 0.5) & (P[:, 2] > floor + 0.3) & (P[:, 2] < floor + 2.2) & (np.abs(P) < 10).all(1)
    lo, hi = np.percentile(P[m, :2], 1.5, 0), np.percentile(P[m, :2], 98.5, 0)
    top = np.percentile(P[(opac > 0.5) & (np.abs(P) < 10).all(1), 2], 99.5)
    return [(lo[0], hi[0]), (lo[1], hi[1])], float(top)


def rects(occ, min_cells):
    """Greedy biggest-rectangle cover of a boolean grid."""
    occ = occ.copy()
    out = []
    while occ.sum() >= min_cells:
        best, H, W = None, *occ.shape
        hgt = np.zeros(W, int)
        for i in range(H):
            hgt = np.where(occ[i], hgt + 1, 0)
            stack = []
            for j in range(W + 1):
                cur = hgt[j] if j < W else 0
                start = j
                while stack and stack[-1][1] >= cur:
                    st, hh = stack.pop()
                    area = hh * (j - st)
                    if best is None or area > best[0]:
                        best = (area, i - hh + 1, st, i + 1, j)
                    start = st
                stack.append((start, cur))
        if best is None or best[0] < min_cells:
            break
        _, r0, c0, r1, c1 = best
        occ[r0:r1, c0:c1] = False
        out.append((r0, c0, r1, c1))
    return out


def desk_geoms(P, floor):
    if len(P) < 500:
        return "", 0.0
    zr = P[:, 2] - floor
    top = float(np.percentile(zr[(zr > 0.5) & (zr < 1.0)], 60)) if ((zr > 0.5) & (zr < 1.0)).any() else 0.74
    m = np.abs(zr - top) < 0.06
    g0 = P[m, :2].min(0)
    gi = np.floor((P[m, :2] - g0) / 0.05).astype(int)
    occ = np.zeros(gi.max(0) + 1, bool)
    occ[tuple(gi.T)] = True
    occ = ndimage.binary_closing(occ, iterations=2) | occ
    occ = ndimage.binary_opening(occ, iterations=1)
    xml = []
    for i, (r0, c0, r1, c1) in enumerate(rects(occ, 12)):
        lo, hi = g0 + np.array([r0, c0]) * 0.05, g0 + np.array([r1, c1]) * 0.05
        cx, cy = (lo + hi) / 2
        hx, hy = (hi - lo) / 2
        xml.append(f'    <geom name="Desk_top{i}" type="box" pos="{cx:.4f} {cy:.4f} '
                   f'{floor + top - 0.015:.4f}" size="{hx:.4f} {hy:.4f} 0.015" rgba="0.95 0.95 0.94 1"/>')
    return "\n".join(xml), top


def main():
    sp = spz.decode(RAW.read_bytes())
    P, op = sp.positions.astype(np.float64), sp.opacities
    floor = floor_height(P, op, 0.0)
    labels = list(MOVABLE) + list(STATIC)
    lab, seen, nphotos = vote(P, op, labels)
    print(f"floor {floor:.3f}; {nphotos} photos; labelled "
          + ", ".join(f"{l}:{int((lab == i).sum())}" for i, l in enumerate(labels)), flush=True)
    owner = np.full(len(P), -1)
    bodies = []
    for li, l in enumerate(MOVABLE):
        prefix, kg, min_n, max_size = MOVABLE[l]
        for gr in components(P, (lab == li) & (op > 0.1), min_n):
            centre, yaw, half = obb(P[gr])
            if half[:2].max() * 2 > max_size or centre[2] - half[2] > floor + 1.5:
                continue
            name = f"{prefix}{sum(b['prefix'] == prefix for b in bodies)}"
            # pull in this object's faint splats near it
            near = np.nonzero((lab == li) & (op <= 0.1) & (owner < 0))[0]
            if len(near):
                d = np.abs(P[near] - centre) <= half + 0.03
                gr = np.r_[gr, near[d.all(1)]]
            owner[gr] = len(bodies)
            bodies.append({"name": name, "prefix": prefix, "label": l, "kg": kg, "idx": gr,
                           "centre": centre, "yaw": yaw, "half": half})
    desk_xml, desk_top = desk_geoms(P[(lab == labels.index("desk")) & (op > 0.3)], floor)
    (x0, x1), (y0, y1) = walls(P, op, floor)[0]
    top = walls(P, op, floor)[1]
    cx, cy, hx, hy = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2
    wt = 0.05
    shell = [
        f'    <geom name="floor" type="box" pos="{cx:.4f} {cy:.4f} {floor - wt:.4f}" size="{hx + 0.3:.4f} {hy + 0.3:.4f} {wt}" rgba="0.3 0.3 0.32 1"/>',
        f'    <geom name="ceiling" type="box" pos="{cx:.4f} {cy:.4f} {top + wt:.4f}" size="{hx + 0.3:.4f} {hy + 0.3:.4f} {wt}" rgba="0.95 0.95 0.95 1" group="3"/>',
    ]
    zc, hz = (floor + top) / 2, (top - floor) / 2
    for i, (px, py, sx, sy) in enumerate([(x0 - wt, cy, wt, hy + 0.3), (x1 + wt, cy, wt, hy + 0.3),
                                          (cx, y0 - wt, hx + 0.3, wt), (cx, y1 + wt, hx + 0.3, wt)]):
        shell.append(f'    <geom name="Wall{i}" type="box" pos="{px:.4f} {py:.4f} {zc:.4f}" '
                     f'size="{sx:.4f} {sy:.4f} {hz:.4f}" rgba="0.9 0.9 0.88 1" group="3"/>')
    body_xml = []
    for b in bodies:
        bands = [-1, 0.30, 0.62, 5] if b["prefix"] == "Chair" else None
        c, yaw = b["centre"], b["yaw"]
        geoms = body_geoms(b["name"], P[b["idx"][op[b["idx"]] > 0.3]], c, yaw, floor, b["kg"], bands)
        body_xml.append(f'    <body name="{b["name"]}" pos="{c[0]:.4f} {c[1]:.4f} {c[2]:.4f}" '
                        f'quat="{math.cos(yaw / 2):.5f} 0 0 {math.sin(yaw / 2):.5f}">\n'
                        f'      <freejoint name="{b["name"]}_free"/>\n{geoms}\n'
                        f'      <site name="{b["name"]}_extent" type="box" size="{b["half"][0]:.4f} '
                        f'{b["half"][1]:.4f} {b["half"][2]:.4f}" group="5" rgba="0 0 0 0"/>\n    </body>')
    xml = f"""<mujoco model="cubicle_seg">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast"/>
  <visual><global offwidth="1280" offheight="960"/></visual>
  <default><geom condim="4" friction="0.55 0.03 0.005" solref="0.01 1" solimp="0.9 0.95 0.001"/></default>
  <worldbody>
    <light name="sun" directional="true" pos="0 0 5" dir="0.3 0.2 -1" diffuse="0.6 0.6 0.6" castshadow="false"/>
{chr(10).join(shell)}
{desk_xml}
{chr(10).join(body_xml)}
  </worldbody>
</mujoco>
"""
    phys = OUT / "physics"
    phys.mkdir(parents=True, exist_ok=True)
    scene = phys / "scene_splat.xml"
    scene.write_text(xml)
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    # settle test: 2 s of physics, nothing should fall through or fly away
    start = {b["name"]: data.xpos[model.body(b["name"]).id].copy() for b in bodies}
    for _ in range(1000):
        mujoco.mj_step(model, data)
    drift = {n: float(np.linalg.norm(data.xpos[model.body(n).id] - p)) for n, p in start.items()}
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    parts = Split(room=sp.subset(owner < 0))
    for bi, b in enumerate(bodies):
        bid = model.body(b["name"]).id
        R = data.xmat[bid].reshape(3, 3)
        x = data.xpos[bid]
        q = data.xquat[bid]
        q_inv = np.array([-q[1], -q[2], -q[3], q[0]])
        part = sp.subset(owner == bi)
        parts.bodies[b["name"]] = Splats(((part.positions - x) @ R).astype(np.float32),
                                         part.scales.copy(),
                                         quat_multiply(np.broadcast_to(q_inv, part.rotations.shape),
                                                       part.rotations),
                                         part.colors.copy(), part.opacities.copy(),
                                         None if part.sh is None else part.sh.copy())
        parts.counts[b["name"]] = len(part)
        parts.grabbable[b["name"]] = True
    feet = [_footprint(model, data, model.body(b["name"]).id) for b in bodies if b["prefix"] == "Chair"]
    parts.room, added = fill_floor(parts.room, feet)
    bundle = write_bundle(OUT, parts, stage="trained")
    report = {"floor": floor, "desk_top_m": desk_top, "photos": nphotos,
              "labelled": {l: int((lab == i).sum()) for i, l in enumerate(labels)},
              "bodies": {b["name"]: {"label": b["label"], "splats": int(len(b["idx"])),
                                     "size_m": (b["half"] * 2).round(3).tolist(),
                                     "settle_drift_m": round(drift[b["name"]], 3)} for b in bodies},
              "floor_fill_added": int(added), "room_splats": len(parts.room),
              "bundle_mb": round(bundle["bytes"] / 1e6, 2),
              "room_box": [[x0, y0, floor], [x1, y1, top]]}
    (OUT / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    sys.exit(main())
