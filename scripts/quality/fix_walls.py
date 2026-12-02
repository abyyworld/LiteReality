"""Repaint the badly seen parts of a served room splat with clean, plane-aligned splats.

The big cubicle room (atrium_stray) has a plain white wall right of the door that the scan saw
only at grazing angles: the trainer made it a fur of long black-and-white streaks, and a white
smear lies on the carpet in front of it. This script, per patch in PATCHES (room frame: `u`, `v`
along the walls, z up):

* wall patch: fit the wall's face (a plane, robustly) through the opaque splats near it, take the
  wall's real colour and lighting (a smooth field: per 5 cm cell the brighter half of the splats on
  the face, gaps filled, blurred), delete every splat on or just in front of the face in the patch
  (plus long thin needles reaching further into the room), and lay one flat layer of splats on
  the face with that colour and a faint paint grain;
* floor patch: delete the white smear on the carpet and, where that leaves the carpet thin, clone
  carpet splats from a clean patch of the same floor.

Everything else in the room is untouched (no global clean-up).

    uv run --frozen python scripts/quality/fix_walls.py SRC_BUNDLE_DIR OUT_DIR
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from litereality_agent.models.splat import spz
from litereality_agent.models.splat.spz import Splats, matrix_to_quat

YAW = math.radians(38.25)     # the room's walls run along u = (cos, sin), v = (-sin, cos)
FLOOR = -1.28
CELL = 0.05                   # metres: the colour field's cells
BLUR = 2.5                    # cells: the colour field's smoothing
STEP = 0.018                  # metres between fill splats
GRAIN = 0.008                 # colour noise of the fill (paint is not perfectly flat)

PATCHES = [
    # The door wall, from the window corner to just short of the light switch by the door.
    {"kind": "wall", "name": "door_wall", "axis": "v", "at": -0.58, "inward": 1.0,
     "t": (-1.49, 0.44), "z": (-1.22, 1.42), "fill_down": -1.31, "base": -0.95,
     # the heater cabinet under the window, whose end stands against this wall, stays as scanned
     "keep": [{"t": (-1.6, -1.33), "z": (-1.4, -0.38)}]},
    # The white smear on the carpet in front of it.
    # The whole carpet: back its thin parts, stamp carpet over its holes (the pale wedge by the
    # door wall is one).
    {"kind": "floor", "name": "carpet", "u": (-1.55, 2.1), "v": (-0.62, 1.85)},
]


def room_uv(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c, s = math.cos(YAW), math.sin(YAW)
    return p[:, 0] * c + p[:, 1] * s, -p[:, 0] * s + p[:, 1] * c


def to_xyz(u, v, z) -> np.ndarray:
    c, s = math.cos(YAW), math.sin(YAW)
    return np.column_stack([u * c - v * s, u * s + v * c, z])


def lum(col: np.ndarray) -> np.ndarray:
    return col @ np.array([0.299, 0.587, 0.114])


def wall_patch(room: Splats, P: dict, rng) -> tuple[np.ndarray, Splats, dict]:
    """(splat indices to delete, fill splats, stats) for one wall patch."""
    u, v = room_uv(room.positions.astype(np.float64))
    z = room.positions[:, 2].astype(np.float64)
    t, n = (u, v) if P["axis"] == "v" else (v, u)
    n = P["inward"] * (n - P["at"])                      # depth into the room from the nominal face
    (t0, t1), (z0, z1) = P["t"], P["z"]
    near = (t > t0 - 0.3) & (t < t1 + 0.3) & (z > z0 - 0.1) & (z < z1 + 0.1)

    # The face: n = a + b t + c z through the opaque splats near the nominal face, trimmed.
    sel = near & (np.abs(n) < 0.12) & (room.opacities > 0.5)
    A = np.column_stack([np.ones(sel.sum()), t[sel], z[sel]])
    y = n[sel]
    w = np.ones(len(y), bool)
    for _ in range(4):
        coef = np.linalg.lstsq(A[w], y[w], rcond=None)[0]
        r = np.abs(y - A @ coef)
        w = r < max(2.5 * np.median(r[w]), 0.01)
    d = n - (coef[0] + coef[1] * t + coef[2] * z)

    # The wall's colour and light: per cell, the brighter half of the splats on the face.
    on = near & (np.abs(d) < 0.04) & (room.opacities > 0.3) & (z > z0 + 0.06)
    gt = np.arange(t0 - 0.3, t1 + 0.3 + 1e-9, CELL)
    gz = np.arange(z0 - 0.1, z1 + 0.1 + 1e-9, CELL)
    it = np.clip(((t[on] - gt[0]) / CELL).astype(int), 0, len(gt) - 1)
    iz = np.clip(((z[on] - gz[0]) / CELL).astype(int), 0, len(gz) - 1)
    col, L = room.colors[on].astype(np.float64), lum(room.colors[on].astype(np.float64))
    field = np.full((len(gz), len(gt), 3), np.nan)
    cell = iz * len(gt) + it
    order = np.argsort(cell)
    cell, col, L = cell[order], col[order], L[order]
    starts = np.flatnonzero(np.r_[True, np.diff(cell) > 0])
    ends = np.r_[starts[1:], len(cell)]
    for a, b in zip(starts, ends):
        if b - a < 4:
            continue
        lc = L[a:b]
        bright = lc >= np.median(lc)
        field.flat[cell[a] * 3:cell[a] * 3 + 3] = np.median(col[a:b][bright], axis=0)
    have = ~np.isnan(field[..., 0])
    idx = ndimage.distance_transform_edt(~have, return_distances=False, return_indices=True)
    field = field[idx[0], idx[1]]
    for ch in range(3):
        field[..., ch] = ndimage.gaussian_filter(field[..., ch], BLUR, mode="nearest")
    # Near the floor the scan is mostly smear and carpet: carry the wall's colour down from
    # `base` with a soft, even darkening (the light a carpet lets reach a wall's foot).
    if "base" in P:
        r0 = int(np.clip((P["base"] - gz[0]) / CELL, 0, len(gz) - 1))
        for r in range(r0):
            f = 1.0 - P.get("base_dark", 0.08) * (gz[r0] - gz[r]) / max(gz[r0] - gz[0], 1e-6)
            field[r] = field[r0] * f

    def keep_box(tt, zz):
        out = np.zeros(len(tt), bool)
        for k in P.get("keep", []):
            out |= ((tt > k["t"][0]) & (tt < k["t"][1]) & (zz > k["z"][0]) & (zz < k["z"][1]))
        return out

    inside = (t > t0) & (t < t1) & (z > z0) & (z < z1) & ~keep_box(t, z)
    sc = room.scales
    big, mid = sc.max(1), np.median(sc, 1)
    needle = (big > 0.03) & (big / np.maximum(mid, 1e-5) > 4)
    drop = inside & (((d > -0.08) & (d < 0.10)) | ((d >= 0.10) & (d < 0.45) & needle))

    # The fill: one flat layer on the face.
    # down to just under the carpet, so no seam opens where the wall meets the floor
    ft, fz = np.meshgrid(np.arange(t0 + STEP / 2, t1, STEP),
                         np.arange(P.get("fill_down", z0) + STEP / 2, z1, STEP))
    ft, fz = ft.ravel(), fz.ravel()
    ok = ~keep_box(ft, fz)
    ft, fz = ft[ok], fz[ok]
    ft = ft + rng.uniform(-0.25, 0.25, len(ft)) * STEP
    fz = fz + rng.uniform(-0.25, 0.25, len(fz)) * STEP
    fn = coef[0] + coef[1] * ft + coef[2] * fz + 0.002
    nn = P["inward"] * fn + P["at"]
    fu, fv = (ft, nn) if P["axis"] == "v" else (nn, ft)
    pos = to_xyz(fu, fv, fz)
    ci = np.clip(((ft - gt[0]) / CELL), 0, len(gt) - 1)
    cz = np.clip(((fz - gz[0]) / CELL), 0, len(gz) - 1)
    colour = np.stack([ndimage.map_coordinates(field[..., ch], [cz, ci], order=1, mode="nearest")
                       for ch in range(3)], 1)
    colour *= 1.0 + rng.normal(0, GRAIN, (len(colour), 1))
    # the face's frame: tangent along the wall, z, and the normal (thin axis)
    c, s = math.cos(YAW), math.sin(YAW)
    eu, ev = np.array([c, s, 0.0]), np.array([-s, c, 0.0])
    along, normal = (eu, ev) if P["axis"] == "v" else (ev, eu)
    frame = np.column_stack([along, [0, 0, 1.0], normal])
    if np.linalg.det(frame) < 0:
        frame[:, 0] *= -1
    m = len(pos)
    fill = Splats(pos.astype(np.float32),
                  np.tile([STEP * 0.85, STEP * 0.85, 0.0015], (m, 1)).astype(np.float32),
                  np.tile(matrix_to_quat(frame), (m, 1)).astype(np.float32),
                  np.clip(colour, 0, 1).astype(np.float32), np.full(m, 0.97, np.float32))
    stats = {"face": [round(float(x), 4) for x in coef], "deleted": int(drop.sum()), "added": m}
    return np.flatnonzero(drop), fill, stats


def floor_patch(room: Splats, P: dict, wall_faces: list[dict], rng) -> tuple[np.ndarray, Splats, dict]:
    """The carpet's see-through holes (the pale "wedge": the scene background showing through a
    patch the trainer left as a haze of faint splats). Per 3 cm cell, how much of the floor the
    carpet splats cover from above; where little, a flat backing of the carpet's local colour just
    under the carpet, and over real holes a stamp: one coherent copy (a single shift) of a
    densely covered patch of the same carpet, so the hole gets the carpet's own texture with no
    tile seams. Nothing is deleted."""
    u, v = room_uv(room.positions.astype(np.float64))
    z = room.positions[:, 2].astype(np.float64)
    (u0, u1), (v0, v1) = P["u"], P["v"]
    C = 0.03
    nu, nv = int(math.ceil((u1 - u0) / C)), int(math.ceil((v1 - v0) / C))
    near = (z > FLOOR - 0.08) & (z < FLOOR + 0.06)
    ci = np.floor((u - u0) / C).astype(int)
    cj = np.floor((v - v0) / C).astype(int)
    k = near & (ci >= 0) & (ci < nu) & (cj >= 0) & (cj < nv)
    sc = np.sort(room.scales[k], 1)
    cover = np.zeros((nu, nv))
    np.add.at(cover, (ci[k], cj[k]),
              np.minimum(room.opacities[k] * 2 * np.pi * sc[:, 1] * sc[:, 2] / (C * C), 3.0))
    T = np.exp(-cover)
    # local floor height and carpet colour (opacity weighted, smoothed over ~15 cm)
    wsum, zsum, csum = np.zeros((nu, nv)), np.zeros((nu, nv)), np.zeros((nu, nv, 3))
    w = room.opacities[k].astype(np.float64)
    w = w * (np.exp(-cover[ci[k], cj[k]]) < 0.3)          # colour from well covered carpet only
    np.add.at(wsum, (ci[k], cj[k]), w)
    np.add.at(zsum, (ci[k], cj[k]), w * z[k])
    for ch in range(3):
        np.add.at(csum[..., ch], (ci[k], cj[k]), w * np.nan_to_num(room.colors[k, ch]))
    g = lambda a: ndimage.gaussian_filter(a, 8, mode="nearest")
    ws = np.maximum(g(wsum), 1e-6)
    floor_z = g(zsum) / ws
    colour = np.stack([g(csum[..., ch]) / ws for ch in range(3)], -1)
    UU, VV = np.meshgrid(u0 + (np.arange(nu) + 0.5) * C, v0 + (np.arange(nv) + 0.5) * C,
                         indexing="ij")
    inside = np.ones((nu, nv), bool)
    for W in wall_faces:
        n = W["inward"] * ((VV if W["axis"] == "v" else UU) - W["at"])
        inside &= n > 0.0
    backing = inside & (T > P.get("thin", 0.35))
    # holes: clearly see-through, a few cells together
    hole = ndimage.binary_opening(inside & (T > 0.6), iterations=1)
    lab, nlab = ndimage.label(hole)
    sizes = ndimage.sum(hole, lab, range(1, nlab + 1))
    hole = np.isin(lab, 1 + np.flatnonzero(sizes >= 12))
    hole = ndimage.binary_dilation(hole, iterations=2) & inside
    stats = {"backing_cells": int(backing.sum()), "hole_cells": int(hole.sum())}
    parts = []
    # stamp, per hole: the nearest shift whose source cells are all well covered carpet
    good = (T < 0.15) & inside & ~ndimage.binary_dilation(hole, iterations=3)
    lab, nlab = ndimage.label(hole)
    stamped, shifts = 0, []
    for h in range(1, nlab + 1):
        hi, hj = np.nonzero(lab == h)
        best = None
        for r in range(3, max(nu, nv)):
            ring = [(di, dj) for di in range(-r, r + 1)
                    for dj in ((-r, r) if abs(di) < r else range(-r, r + 1))]
            for di, dj in ring:
                si, sj = hi + di, hj + dj
                if si.min() < 0 or sj.min() < 0 or si.max() >= nu or sj.max() >= nv:
                    continue
                if good[si, sj].mean() > 0.9:
                    best = (di, dj)
                    break
            if best:
                break
        if not best:
            continue
        di, dj = best
        want = np.zeros((nu, nv), bool)
        want[hi + di, hj + dj] = True
        sid = np.flatnonzero(k)[want[ci[k], cj[k]]]
        dz = floor_z[ci[sid] - di, cj[sid] - dj] - floor_z[ci[sid], cj[sid]]
        pos = to_xyz(u[sid] - di * C, v[sid] - dj * C, z[sid] + dz)
        src = room.subset(sid)
        parts.append(Splats(pos.astype(np.float32), src.scales, src.rotations, src.colors,
                            src.opacities, src.sh))
        stamped += len(sid)
        shifts.append([len(hi), round(-di * C, 2), round(-dj * C, 2)])
    stats.update(stamped=stamped, holes=shifts)
    # backing
    bi, bj = np.nonzero(backing)
    sub = 2                                   # 2 x 2 splats per cell
    off = (np.arange(sub) + 0.5) / sub * C
    ou, ov = np.meshgrid(off, off, indexing="ij")
    bu = (u0 + bi * C)[:, None] + ou.ravel()[None]
    bv = (v0 + bj * C)[:, None] + ov.ravel()[None]
    bz = np.repeat(floor_z[bi, bj] - 0.006, sub * sub)
    bc = np.repeat(colour[bi, bj], sub * sub, axis=0)
    bc *= 1.0 + rng.normal(0, 0.06, (len(bc), 1))        # carpet is speckled, not flat
    m = len(bz)
    parts.append(Splats(to_xyz(bu.ravel(), bv.ravel(), bz).astype(np.float32),
                        np.tile([C / sub * 0.9, C / sub * 0.9, 0.001], (m, 1)).astype(np.float32),
                        np.tile([0.0, 0.0, 0.0, 1.0], (m, 1)).astype(np.float32),
                        np.clip(bc, 0, 1).astype(np.float32), np.full(m, 0.97, np.float32)))
    stats["backing"] = m
    return np.zeros(0, int), Splats.concat(parts), stats


def main() -> None:
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    meta = json.loads((src / "splat.json").read_text())
    room = spz.decode((src / meta["room"]).read_bytes())
    rng = np.random.default_rng(7)
    drop, fills, report = [], [], {}
    walls = [P for P in PATCHES if P["kind"] == "wall"]
    for P in PATCHES:
        if P["kind"] == "wall":
            d, f, st = wall_patch(room, P, rng)
        else:
            d, f, st = floor_patch(room, P, walls, rng)
        drop.append(d)
        fills.append(f)
        report[P["name"]] = st
        print(P["name"], st, flush=True)
    gone = np.zeros(len(room), bool)
    gone[np.concatenate(drop)] = True
    new = Splats.concat([room.subset(np.flatnonzero(~gone)), *fills])
    out.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.name.startswith("body-"):
            shutil.copy2(f, out / f.name)
    data = spz.encode(new)
    name = f"room-{hashlib.sha256(data).hexdigest()[:16]}.spz"
    (out / name).write_bytes(data)
    meta["room"] = name
    meta["counts"]["room"] = len(new)
    meta["repaint"] = report
    (out / "splat.json").write_text(json.dumps(meta, indent=1))
    print(len(room), "->", len(new), "splats; wrote", out / name, round(len(data) / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
