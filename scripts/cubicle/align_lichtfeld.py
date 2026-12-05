"""Put the user's LichtFeld Studio splat (its own SfM frame) into our levelled metric cubicle frame.

Similarity fit of its opaque centres onto ours (`run/cubicle/ours/raw.spz.bin`): scale from the
robust spread, rotation from 24 axis-permutation starts, then scaled ICP. Writes the transformed
splat (SH rotated too) as spz, optionally thinned to the room-call budget.

    uv run --frozen python scripts/cubicle/align_lichtfeld.py "<ply>" [--keep 1500000]
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from litereality_agent.models.splat import ply, spz

ROOT = Path(__file__).resolve().parents[2]
OURS = ROOT / "run/cubicle/ours/raw.spz.bin"
OUT = ROOT / "run/cubicle/lichtfeld"


def voxel(p, size):
    k = np.floor(p / size).astype(np.int64)
    _, inv = np.unique(k, axis=0, return_inverse=True)
    n = np.bincount(inv.ravel())
    return np.stack([np.bincount(inv.ravel(), p[:, i]) / n for i in range(3)], 1)


def core(p, o):
    m = o > 0.5
    lo, hi = np.percentile(p[m], 3, 0), np.percentile(p[m], 97, 0)
    return p[m & (p >= lo).all(1) & (p <= hi).all(1)]


def umeyama(a, b):
    ma, mb = a.mean(0), b.mean(0)
    A, B = a - ma, b - mb
    U, S, Vt = np.linalg.svd(B.T @ A / len(a))
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / (A ** 2).sum(1).mean()
    return s, R, mb - s * R @ ma


def icp(src, tree, dst, s, R, t, iters=40, trim=0.7, s_range=None):
    """Trimmed ICP. Scale is held fixed unless `s_range` (lo, hi) lets it move inside it, so
    the fit cannot shrink everything onto a dense patch."""
    for _ in range(iters):
        x = s * src @ R.T + t
        d, j = tree.query(x)
        keep = d <= np.quantile(d, trim)
        s2, R, t = umeyama(src[keep], dst[j[keep]])
        if s_range is None:
            _, R, t = umeyama(s * src[keep], dst[j[keep]])
        else:
            s = float(np.clip(s2, *s_range))
            _, R, t = umeyama(s * src[keep], dst[j[keep]])
    d, _ = tree.query(s * src @ R.T + t)
    return s, R, t, float(np.median(d))


def manhattan(p, k=20, seed=0):
    """Rotation whose rows are the room's three dominant surface normals (walls, floor)."""
    tree = cKDTree(p)
    _, nb = tree.query(p, k)
    q = p[nb] - p[nb].mean(1, keepdims=True)
    w, v = np.linalg.eigh(np.einsum("nki,nkj->nij", q, q))
    n = v[:, :, 0]
    flat = w[:, 0] < 0.05 * w[:, 1]                 # planar neighbourhoods only
    n = n[flat]
    rng = np.random.default_rng(seed)

    def mode(cands, pool):
        c = np.abs(cands @ pool.T) > np.cos(np.radians(5))
        best = cands[c.sum(1).argmax()]
        sel = pool[np.abs(pool @ best) > np.cos(np.radians(5))]
        sel = sel * np.sign(sel @ best)[:, None]
        m = sel.mean(0)
        return m / np.linalg.norm(m)

    n1 = mode(n[rng.choice(len(n), 1500)], n)
    perp = n[np.abs(n @ n1) < 0.1]
    n2 = mode(perp[rng.choice(len(perp), 1500)], perp)
    n2 = n2 - (n2 @ n1) * n1
    n2 /= np.linalg.norm(n2)
    return np.stack([n1, n2, np.cross(n1, n2)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ply")
    ap.add_argument("--keep", type=int, default=1_500_000)
    a = ap.parse_args()
    with open(a.ply, "rb") as fh:
        raw = fh.read(20000)
    off = raw.index(b"end_header\n") + 11
    n_in = int(raw.split(b"element vertex ")[1].split()[0])
    cols = raw[:off].count(b"property float")
    mm = np.memmap(a.ply, dtype="<f4", mode="r", offset=off, shape=(n_in, cols))
    # thin on the raw columns first (opacity logit, log scales), never loading the whole file
    opac = 1 / (1 + np.exp(-np.asarray(mm[:, cols - 8])))
    size = np.exp(np.asarray(mm[:, cols - 7:cols - 4]).mean(1))
    pos = np.asarray(mm[:, :3])
    lo0, hi0 = np.percentile(pos[opac > 0.5], 1, 0), np.percentile(pos[opac > 0.5], 99, 0)
    span = hi0 - lo0
    inside = ((pos >= lo0 - 0.15 * span) & (pos <= hi0 + 0.15 * span)).all(1)
    idx = np.nonzero(inside)[0]
    if len(idx) > a.keep:
        idx = np.sort(idx[np.argsort(-(opac[idx] * size[idx]))[: a.keep]])
    head = raw[:off].replace(f"element vertex {n_in}".encode(), f"element vertex {len(idx)}".encode())
    lf = ply.read(head + np.ascontiguousarray(mm[idx]).tobytes())
    del mm, pos
    ours = spz.decode(OURS.read_bytes())
    dst = voxel(core(ours.positions.astype(float), ours.opacities), 0.05)
    src_all = core(lf.positions.astype(float), lf.opacities)
    scale0 = np.sqrt(np.trace(np.cov(dst.T)) / np.trace(np.cov(src_all.T)))
    src = voxel(src_all, 0.05 / scale0)
    M_src, M_dst = manhattan(src), manhattan(dst)
    tree = cKDTree(dst)
    tree_src = cKDTree(src)
    ext = lambda q: np.percentile(q, 98, 0) - np.percentile(q, 2, 0)   # noqa: E731
    best = None
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            R0 = np.zeros((3, 3))
            R0[range(3), perm] = signs
            if np.linalg.det(R0) < 0:
                continue
            R0 = M_dst.T @ R0 @ M_src
            s0 = float(np.median(ext(dst) / ext(src @ R0.T)))
            t0 = np.median(dst, 0) - s0 * R0 @ np.median(src, 0)
            s1, R1, t1, _ = icp(src, tree, dst, s0, R0, t0, iters=20)
            d1, _ = tree.query(s1 * src @ R1.T + t1)
            d2, _ = tree_src.query((dst - t1) @ R1 / s1)
            score = float(np.median(d1) + np.median(d2) * s1)
            if best is None or score < best[3]:
                best = (s1, R1, t1, score)
    print(f"best symmetric score {best[3] * 100:.1f} cm at scale {best[0]:.4f}", flush=True)
    s, R, t, med = icp(src, tree, dst, *best[:3], iters=60, trim=0.6,
                       s_range=(0.9 * best[0], 1.1 * best[0]))
    print(f"scale0 {scale0:.4f} scale {s:.4f}  median residual {med * 100:.1f} cm", flush=True)
    # transform the full splat (positions, scales, rotations, SH)
    out = lf
    out.positions = (s * out.positions.astype(float) @ R.T + t).astype(np.float32)
    out.scales = (out.scales * s).astype(np.float32)
    qR = Rotation.from_matrix(R)
    out.rotations = (qR * Rotation.from_quat(out.rotations)).as_quat().astype(np.float32)
    if out.sh is not None:
        # keep SH degree 1, rotated: its colour term is C1 * d . w with w = (-c2, -c0, c1)
        c = out.sh[:, :3, :].astype(float)
        w = np.stack([-c[:, 2], -c[:, 0], c[:, 1]], 1)          # (N, 3 xyz, 3 rgb)
        w = np.einsum("ij,njc->nic", R, w)
        out.sh = np.stack([-w[:, 1], w[:, 2], -w[:, 0]], 1).astype(np.float32)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "raw.spz.bin").write_bytes(spz.encode(out))
    (OUT / "align.json").write_text(json.dumps(
        {"scale": s, "R": R.tolist(), "t": t.tolist(), "median_residual_m": med,
         "splats_in": n_in, "splats_out": len(out),
         "source": str(a.ply)}, indent=1))
    print(f"wrote {len(out)} splats")


if __name__ == "__main__":
    main()
