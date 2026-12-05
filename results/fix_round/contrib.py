"""Which splats draw each pixel: a CPU (numpy) re-implementation of the splat blend the room call's
Spark renderer does, for the fix round's diagnosis. Per pixel it keeps the K splats that put the
most weight (alpha x transmittance) in it, and the weighted mean of per-splat properties over ALL
splats that touch it; per splat, the properties the diagnosis reads (shape, size, opacity, SH
energy, room or body, synthetic fill or trained).

Projection is 3DGS's EWA (the 2D covariance J W S J^T plus a 0.3 px blur, Spark's blurAmount),
cut at sqrt(5) standard deviations (the call's maxStdDev) and alpha 0.5/255 (Spark's minAlpha),
splats blended front to back by camera depth. Colour is DC + the higher SH at the direction from
the eye. It reproduces Spark's picture closely enough to say which splats make an artifact; it is
not pixel-exact (Spark's sort and its own rounding differ).

    import contrib; r = contrib.raster(splats, pose, f, cx, cy, (w, h), props=contrib.props(s, labels))
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402

MAX_STD2 = 5.0            # the room call's maxStdDev sqrt(5), squared
MIN_ALPHA = 0.5 / 255     # Spark's minAlpha
BLUR = 0.3                # Spark's blurAmount, px^2 on the 2D covariance's diagonal
GL_TO_CV = np.diag([1.0, -1.0, -1.0])

PROP_NAMES = ["log_aniso", "log_size", "opacity", "sh_swing", "body", "fill", "needle8",
              "needle20"]


# ── per-splat properties ────────────────────────────────────────────────────────────────────────


def sh_swing(sh: np.ndarray | None) -> np.ndarray:
    """RMS over view directions of the colour the higher SH adds, mean over channels, 0..1
    colour units (the real SH basis is orthonormal over the sphere: mean of (sum c_k Y_k)^2 =
    sum c_k^2 / 4 pi)."""
    if sh is None or not sh.shape[1]:
        return None
    return np.sqrt((sh.astype(np.float64) ** 2).sum(1).mean(1) / (4 * math.pi))


def sh_band_energy(sh: np.ndarray | None) -> dict:
    out = {}
    if sh is None or not sh.shape[1]:
        return out
    e = (sh.astype(np.float64) ** 2).sum(2)          # (N, K) over channels
    lo = 0
    for deg in (1, 2, 3):
        hi = (deg + 1) ** 2 - 1
        if hi <= e.shape[1]:
            out[deg] = e[:, lo:hi].sum(1)
        lo = hi
    return out


def dc_energy(colors: np.ndarray) -> np.ndarray:
    """Sum over channels of the DC coefficient squared ((colour - 0.5) / SH_C0)^2: the same
    sphere-integrated units as `sh_band_energy`."""
    from litereality_agent.models.splat.spz import SH_C0
    return (((colors.astype(np.float64) - 0.5) / SH_C0) ** 2).sum(1)


def synthetic(scales: np.ndarray) -> np.ndarray:
    """The splats split.py writes rather than trains: floor / wall / doorway fills (flat squares
    0.8 x step wide and 0.1 x step thick, step 1.5 / 2 / 4 cm) and the door's backing (0.84 cm,
    0.05 mm thick)."""
    s = scales.astype(np.float64)
    eq = np.abs(s[:, 0] - s[:, 1]) <= 1e-6 * np.maximum(s[:, 0], 1e-9) + 1e-7
    out = np.zeros(len(s), bool)
    for wide, thin in ((0.012, 0.0015), (0.016, 0.002), (0.032, 0.004), (0.0084, 0.0005)):
        out |= eq & (np.abs(np.log(s[:, 0] / wide)) < 0.07) & (np.abs(np.log(s[:, 2] / thin)) < 0.07)
    return out


def shape(scales: np.ndarray):
    s = np.sort(np.abs(scales.astype(np.float64)), axis=1)[:, ::-1]
    with np.errstate(all="ignore"):
        aniso = s[:, 0] / np.maximum(s[:, 1], 1e-9)
    return aniso, s[:, 0], s


def props(splats, labels) -> np.ndarray:
    aniso, size, _ = shape(splats.scales)
    sw = sh_swing(splats.sh)
    if sw is None:
        sw = np.zeros(len(splats))
    return np.column_stack([np.log10(np.clip(aniso, 1, 1e6)), np.log10(np.clip(size, 1e-5, 1e3)),
                            splats.opacities.astype(np.float64), sw,
                            (labels > 0).astype(float), synthetic(splats.scales).astype(float),
                            (aniso > 8).astype(float), (aniso > 20).astype(float)])


# ── the blend ───────────────────────────────────────────────────────────────────────────────────


def project(splats, pose: np.ndarray, f: float, cx: float, cy: float, size):
    """Per splat in view: index, pixel centre (u, v), depth, conic (a, b, c), cut-off m^2,
    footprint radius (px), view colour."""
    from litereality_agent.models.splat.spz import quat_to_matrices, sh_basis

    w, h = size
    w2c = np.linalg.inv(pose)
    P = splats.positions.astype(np.float64)
    ok = np.all(np.isfinite(P), 1) & np.all(np.isfinite(splats.scales), 1) \
        & np.all(np.isfinite(splats.rotations), 1) & (splats.opacities >= MIN_ALPHA)
    with np.errstate(all="ignore"):
        pc = P @ w2c[:3, :3].T + w2c[:3, 3]
    Z = -pc[:, 2]
    ok &= Z > 0.05
    lim = 1.3 * max(w, h) / (2 * f)
    with np.errstate(all="ignore"):
        ok &= (np.abs(pc[:, 0] / Z) < 2 * lim) & (np.abs(pc[:, 1] / Z) < 2 * lim)
    idx = np.nonzero(ok)[0]
    pc, Z = pc[idx], Z[idx]
    X, Y = pc[:, 0], -pc[:, 1]
    u, v = cx + f * X / Z, cy + f * Y / Z
    Xc = np.clip(X / Z, -lim, lim) * Z
    Yc = np.clip(Y / Z, -lim, lim) * Z
    Rq = quat_to_matrices(splats.rotations[idx])
    M = Rq * np.abs(splats.scales[idx].astype(np.float64))[:, None, :]
    S = M @ np.transpose(M, (0, 2, 1))
    W = GL_TO_CV @ w2c[:3, :3]
    J = np.zeros((len(idx), 2, 3))
    J[:, 0, 0] = f / Z
    J[:, 0, 2] = -f * Xc / Z ** 2
    J[:, 1, 1] = f / Z
    J[:, 1, 2] = -f * Yc / Z ** 2
    T = J @ W
    S2 = T @ S @ np.transpose(T, (0, 2, 1))
    a = S2[:, 0, 0] + BLUR
    b = S2[:, 0, 1]
    c = S2[:, 1, 1] + BLUR
    det = a * c - b * b
    good = det > 1e-12
    op = splats.opacities[idx].astype(np.float64)
    m2 = np.minimum(MAX_STD2, 2 * np.log(np.maximum(op / MIN_ALPHA, 1.0)))
    lam = 0.5 * (a + c) + np.sqrt(0.25 * (a - c) ** 2 + b * b)
    r = np.sqrt(m2 * lam)
    vis = good & (u + r >= 0) & (u - r < w) & (v + r >= 0) & (v - r < h) & (m2 > 0)
    sel = np.nonzero(vis)[0]
    eye = pose[:3, 3]
    col = splats.colors[idx[sel]].astype(np.float64)
    if splats.sh is not None and splats.sh.shape[1]:
        d = P[idx[sel]] - eye
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        basis = sh_basis(d, splats.sh_degree)
        col = col + np.einsum("nk,nkc->nc", basis, splats.sh[idx[sel]].astype(np.float64))
    col = np.clip(col, 0.0, 1.0)
    inv = 1.0 / det[sel]
    return {"idx": idx[sel], "u": u[sel], "v": v[sel], "z": Z[sel], "A": c[sel] * inv,
            "B": -b[sel] * inv, "C": a[sel] * inv, "m2": m2[sel], "r": r[sel], "col": col,
            "op": op[sel]}


def raster(splats, pose, f, cx, cy, size, *, prop: np.ndarray | None = None, k: int = 12,
           tile: int = 16, chunk: int = 768, log=print) -> dict:
    """Blend `splats` seen from `pose` (camera -> room, GL axes) with pinhole f, cx, cy (px) on a
    `size` = (w, h) image. Returns rgb (h, w, 3) over the call's background, alpha (h, w),
    top (h, w, k) splat indices (-1 none) and topw their weights, and with `prop` (N, p) the
    weighted sum of each property per pixel (h, w, p) (divide by alpha for the mean)."""
    import time

    t0 = time.time()
    w, h = size
    pr = project(splats, pose, f, cx, cy, size)
    n = len(pr["idx"])
    ntx, nty = -(-w // tile), -(-h // tile)
    r = np.minimum(pr["r"], 4.0 * max(w, h))
    tx0 = np.clip(np.floor((pr["u"] - r) / tile), 0, ntx - 1).astype(np.int64)
    tx1 = np.clip(np.floor((pr["u"] + r) / tile), 0, ntx - 1).astype(np.int64)
    ty0 = np.clip(np.floor((pr["v"] - r) / tile), 0, nty - 1).astype(np.int64)
    ty1 = np.clip(np.floor((pr["v"] + r) / tile), 0, nty - 1).astype(np.int64)
    wx, wy = tx1 - tx0 + 1, ty1 - ty0 + 1
    cnt = wx * wy
    total = int(cnt.sum())
    owner = np.repeat(np.arange(n), cnt)
    start = np.repeat(np.cumsum(cnt) - cnt, cnt)
    local = np.arange(total) - start
    tid = (ty0[owner] + local // wx[owner]) * ntx + tx0[owner] + local % wx[owner]
    del local, start
    order = np.lexsort((pr["z"][owner], tid))
    tid, owner = tid[order], owner[order]
    bounds = np.searchsorted(tid, np.arange(ntx * nty + 1))
    log(f"    raster {w}x{h}: {n} splats in view, {total} tile pairs ({time.time() - t0:.1f} s)")
    rgb = np.zeros((h, w, 3))
    alpha = np.zeros((h, w))
    top = np.full((h, w, k), -1, np.int64)
    topw = np.zeros((h, w, k))
    pp = None if prop is None else prop[pr["idx"]]
    acc = None if prop is None else np.zeros((h, w, prop.shape[1]))
    for ty in range(nty):
        for tx in range(ntx):
            t = ty * ntx + tx
            ids = owner[bounds[t]:bounds[t + 1]]
            x0, y0 = tx * tile, ty * tile
            x1, y1 = min(x0 + tile, w), min(y0 + tile, h)
            gx, gy = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
            gx, gy = gx.ravel(), gy.ravel()
            npx = len(gx)
            T = np.ones(npx)
            c_acc = np.zeros((npx, 3))
            p_acc = None if pp is None else np.zeros((npx, pp.shape[1]))
            kw = np.zeros((npx, k))
            ki = np.full((npx, k), -1, np.int64)
            for s0 in range(0, len(ids), chunk):
                sid = ids[s0:s0 + chunk]
                dx = gx[None, :] - pr["u"][sid, None]
                dy = gy[None, :] - pr["v"][sid, None]
                m = pr["A"][sid, None] * dx * dx + 2 * pr["B"][sid, None] * dx * dy \
                    + pr["C"][sid, None] * dy * dy
                a = np.minimum(pr["op"][sid, None] * np.exp(-0.5 * m), 0.99)
                a[(m > pr["m2"][sid, None]) | (a < MIN_ALPHA)] = 0.0
                if not a.any():
                    continue
                cp = np.cumprod(1.0 - a, axis=0)
                tb = np.vstack([np.ones((1, npx)), cp[:-1]]) * T[None, :]
                wgt = a * tb
                T = T * cp[-1]
                c_acc += wgt.T @ pr["col"][sid]
                if p_acc is not None:
                    p_acc += wgt.T @ pp[sid]
                cw = np.concatenate([kw, wgt.T], 1)
                ci = np.concatenate([ki, np.broadcast_to(pr["idx"][sid], (npx, len(sid)))], 1)
                part = np.argpartition(-cw, k - 1, axis=1)[:, :k]
                kw = np.take_along_axis(cw, part, 1)
                ki = np.take_along_axis(ci, part, 1)
                if T.max() < 1e-3:
                    break
            sl = (slice(y0, y1), slice(x0, x1))
            hh, ww = y1 - y0, x1 - x0
            rgb[sl] = c_acc.reshape(hh, ww, 3)
            alpha[sl] = (1.0 - T).reshape(hh, ww)
            srt = np.argsort(-kw, axis=1)
            topw[sl] = np.take_along_axis(kw, srt, 1).reshape(hh, ww, k)
            top[sl] = np.take_along_axis(ki, srt, 1).reshape(hh, ww, k)
            if acc is not None:
                acc[sl] = p_acc.reshape(hh, ww, -1)
    rgb = rgb + (1.0 - alpha)[..., None] * C.BG
    log(f"    raster done ({time.time() - t0:.1f} s)")
    return {"rgb": rgb, "alpha": alpha, "top": top, "topw": topw, "acc": acc}


# ── how many training photos see a splat ────────────────────────────────────────────────────────


def training_cameras(scan: Path = C.SCAN, test_every: int = 8):
    """(name, cam -> room pose, K at photo size, photo size, depth path, trained?) for every
    frame of the capture, in name order; every `test_every`-th from the first is the trainer's
    held-out set (models/splat/clean.py `training_frames`)."""
    import json

    from litereality_agent.pipeline.evaluate import fidelity
    out = []
    for i, meta in enumerate(sorted(scan.glob("frame_*.json"))):
        d = json.loads(meta.read_text())
        K = np.asarray(d["intrinsics"], float).reshape(3, 3)
        pose = fidelity.camera_pose(d["cameraPoseARFrame"])
        stem = meta.stem[len("frame_"):]
        out.append({"name": meta.stem, "pose": pose, "K": K, "size": (1920, 1440),
                    "depth": scan / "depth_dense" / f"frame_{stem}.png",
                    "trained": i % test_every != 0})
    return out


def seen_counts(points: np.ndarray, cams, *, tol_abs: float = 0.05, tol_rel: float = 0.04,
                trained_only: bool = True, log=print) -> np.ndarray:
    """Per point: how many photos have it inside the frame, in front, and not behind the photo's
    depth (PromptDA dense depth, `depth_dense/`) by more than tol_abs + tol_rel x depth."""
    from PIL import Image

    pts = np.asarray(points, np.float64)
    good = np.all(np.isfinite(pts), 1)
    count = np.zeros(len(pts), np.int32)
    use = [c for c in cams if c["trained"] or not trained_only]
    for j, cam in enumerate(use):
        w2c = np.linalg.inv(cam["pose"])
        pc = pts @ w2c[:3, :3].T + w2c[:3, 3]
        Z = -pc[:, 2]
        K = cam["K"]
        with np.errstate(all="ignore"):
            u = K[0, 2] + K[0, 0] * pc[:, 0] / Z
            v = K[1, 2] - K[1, 1] * pc[:, 1] / Z
        W, H = cam["size"]
        inside = good & (Z > 0.05) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        if not inside.any():
            continue
        with Image.open(cam["depth"]) as im:
            dm = np.asarray(im, np.float64) / 1000.0
        dh, dw = dm.shape
        iu = np.clip((u[inside] * dw / W).astype(int), 0, dw - 1)
        iv = np.clip((v[inside] * dh / H).astype(int), 0, dh - 1)
        d = dm[iv, iu]
        ok = (d <= 0) | (Z[inside] <= d * (1 + tol_rel) + tol_abs)
        sel = np.nonzero(inside)[0][ok]
        count[sel] += 1
        if log and j % 100 == 0:
            log(f"    seen: photo {j}/{len(use)}")
    return count
