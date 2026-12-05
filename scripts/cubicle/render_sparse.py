"""Three views of a COLMAP sparse model (points + camera frustums), levelled with the photos' gravity.

    .venv/bin/python scripts/cubicle/render_sparse.py --model ~/LiteReality-scans/cubicle_photos/our_colmap/sparse_txt/0 \
        --out results/realityscan/cubicle_ours --title "COLMAP 4 global, ALIKED + LightGlue"

Reads the TXT model directly (no pycolmap). Up = minus the mean of R_wc * g_cam over the photos (XMP gravity);
the yaw is chosen so the walls line up with the axes (sharpest XY histograms). CPU only (matplotlib Agg).
Writes plan_top.png, oblique_a.png, oblique_b.png and walls.json (wall positions and thickness).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RAW = Path.home() / "LiteReality-scans/cubicle_photos/raw"
SESSION2_FIRST = "IMG_1795634658273.jpg"


def qvec2rot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def load(model: Path):
    cam = None
    for line in (model / "cameras.txt").read_text().splitlines():
        if line and not line.startswith("#"):
            f = line.split()
            cam = {"model": f[1], "w": int(f[2]), "h": int(f[3]), "params": [float(x) for x in f[4:]]}
    imgs = {}
    lines = [x for x in (model / "images.txt").read_text().splitlines() if not x.startswith("#")]
    for line in lines[::2]:
        f = line.split()
        if len(f) < 10:
            continue
        r = qvec2rot([float(x) for x in f[1:5]])
        t = np.array([float(x) for x in f[5:8]])
        imgs[f[9]] = {"R": r, "C": -r.T @ t}
    pts, cols, errs, tl = [], [], [], []
    for line in (model / "points3D.txt").read_text().splitlines():
        if line and not line.startswith("#"):
            f = line.split()
            pts.append([float(x) for x in f[1:4]])
            cols.append([int(x) for x in f[4:7]])
            errs.append(float(f[7]))
            tl.append((len(f) - 8) // 2)
    return cam, imgs, np.array(pts), np.array(cols) / 255.0, np.array(errs), np.array(tl)


def gravity_up(imgs):
    gs = []
    for n, im in imgs.items():
        x = RAW / (Path(n).stem + ".xmp")
        if x.exists():
            g = np.array([float(v) for v in re.search(r"<xcr:Gravity>([^<]+)<", x.read_text()).group(1).split()])
            g = g / np.linalg.norm(g)
            if abs(g[2]) < 0.35:  # steep XMP gravity values often contradict the photo: use level shots
                gs.append(im["R"].T @ g)
    v = np.array(gs)
    d = np.median(v, 0)
    d /= np.linalg.norm(d)
    for _ in range(5):  # robust mean
        a = np.degrees(np.arccos(np.clip(v @ d, -1, 1)))
        d = v[a < 3].mean(0)
        d /= np.linalg.norm(d)
    return -d


def frame(up):
    z = up
    a = np.array([1.0, 0, 0]) if abs(z[0]) < 0.9 else np.array([0, 1.0, 0])
    x = a - z * (a @ z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z])  # rows: world -> levelled


def best_yaw(xy):
    best = (1e18, 0.0)
    for deg in np.arange(0, 90, 0.5):
        c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
        p = xy @ np.array([[c, -s], [s, c]])
        score = 0.0
        for k in range(2):
            h, _ = np.histogram(p[:, k], bins=200)
            q = h[h > 0] / h.sum()
            score += -(q * np.log(q)).sum()
        best = min(best, (score, deg))
    return best[1]


def walls(xy, lo, hi):
    """Peaks of the x and y histograms near the extremes = the four walls; width = 10-90% spread."""
    out = {}
    for k, ax in enumerate("xy"):
        v = xy[:, k]
        h, e = np.histogram(v, bins=np.arange(lo[k], hi[k] + 0.02, 0.02))
        c = 0.5 * (e[1:] + e[:-1])
        n = len(h)
        for side, rng in (("min", range(0, n // 3)), ("max", range(2 * n // 3, n))):
            idx = max(rng, key=lambda i: h[i])
            pk = c[idx]
            near = v[np.abs(v - pk) < 0.25]
            second = [c[i] for i in rng if h[i] > 0.35 * h[idx] and abs(c[i] - pk) > 0.15]
            out[f"{ax}_{side}"] = {"pos": round(float(pk), 3), "count": int(h[idx]),
                                   "width_10_90": round(float(np.percentile(near, 90) - np.percentile(near, 10)), 3),
                                   "secondary_peaks": [round(float(s), 3) for s in second][:5]}
    return out


def frustum(cam, im, depth, M):
    f, cx, cy = cam["params"][0], cam["params"][1], cam["params"][2]
    w, h = cam["w"], cam["h"]
    corners = []
    for u, v in ((0, 0), (w, 0), (w, h), (0, h)):
        ray = np.array([(u - cx) / f, (v - cy) / f, 1.0])
        corners.append(im["C"] + im["R"].T @ ray * depth)
    return (M @ im["C"]), [M @ c for c in corners]


def render(path, title, P, cols, cams_l, view, extent, note):
    fig, ax = plt.subplots(figsize=(9, 9), dpi=130)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#f4f4f4")
    proj = P @ view.T
    depth = proj[:, 2]
    o = np.argsort(depth)
    ax.scatter(proj[o, 0], proj[o, 1], s=0.6, c=cols[o], linewidths=0)
    for c, corners, s2 in cams_l:
        c2 = view @ c
        k = [view @ q for q in corners]
        col = "#d1495b" if s2 else "#2e86ab"
        for q in k:
            ax.plot([c2[0], q[0]], [c2[1], q[1]], color=col, lw=0.35, alpha=0.8)
        ring = k + [k[0]]
        ax.plot([q[0] for q in ring], [q[1] for q in ring], color=col, lw=0.45, alpha=0.8)
    ax.set_aspect("equal")
    if extent is not None:
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
    ax.set_title(title, fontsize=10)
    ax.text(0.01, 0.01, note, transform=ax.transAxes, fontsize=7, va="bottom")
    ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def view_matrix(az, el):
    az, el = np.radians(az), np.radians(el)
    fwd = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), -np.sin(el)])  # looking direction
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    upv = np.cross(right, fwd)
    return np.stack([right, upv, -fwd])  # x right, y up, z towards viewer (bigger = nearer)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="")
    ap.add_argument("--max-err", type=float, default=2.0)
    a = ap.parse_args()
    model = Path(a.model).expanduser()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cam, imgs, pts, cols, errs, tl = load(model)
    up = gravity_up(imgs)
    M = frame(up)
    P = pts @ M.T
    C = np.array([M @ im["C"] for im in imgs.values()])
    keep = (errs < a.max_err) & (tl >= 3)
    med = np.median(P[keep], 0)
    rad = np.percentile(np.linalg.norm(P[keep] - med, axis=1), 95)
    keep &= np.linalg.norm(P - med, axis=1) < 2.5 * rad
    yaw = best_yaw(P[keep, :2])
    c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    Rz = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]])
    M = Rz @ M
    P = pts @ M.T
    C = np.array([M @ im["C"] for im in imgs.values()])
    Pk, ck = P[keep], cols[keep]
    lo, hi = np.percentile(Pk, 0.5, 0), np.percentile(Pk, 99.5, 0)
    span = hi - lo
    zfloor, zceil = np.percentile(Pk[:, 2], 2), np.percentile(Pk[:, 2], 98)
    # room height ~2.6 m assumed only for the label of the scale: COLMAP is up to scale
    depth = 0.035 * float(np.max(span[:2]))
    cams_l = []
    for n, im in imgs.items():
        cc, corners = frustum(cam, im, depth, M)
        cams_l.append((cc, corners, n >= SESSION2_FIRST))
    # wall analysis in plan, without floor and ceiling
    mid = (Pk[:, 2] > zfloor + 0.15 * (zceil - zfloor)) & (Pk[:, 2] < zceil - 0.15 * (zceil - zfloor))
    wl = walls(Pk[mid, :2], lo[:2], hi[:2])
    n_far_cams = int((np.linalg.norm(C - med, axis=1) > 2.5 * rad).sum())
    note = (f"{len(imgs)} cameras (blue: session 1, red: session 2), {keep.sum()} of {len(pts)} points shown "
            f"(err<{a.max_err}px, track>=3); units: COLMAP (arbitrary scale)")
    pad = 0.08 * span
    ext = (lo[0] - pad[0], hi[0] + pad[0], lo[1] - pad[1], hi[1] + pad[1])
    plan = mid  # wall-height band only: floor and ceiling removed so the walls read
    cams_plan = [(cc, [cc + 0.5 * (q - cc) for q in corners], s2) for cc, corners, s2 in cams_l]
    render(out / "plan_top.png", f"{a.title} | top-down, wall band only", Pk[plan], ck[plan], cams_plan,
           np.eye(3), ext, note)
    for name, az, el in (("oblique_a", 35, 32), ("oblique_b", 215, 32)):
        render(out / f"{name}.png", f"{a.title} | oblique az {az} el {el}", Pk, ck, cams_l,
               view_matrix(az, el), None, note)
    info = {"model": str(model), "cameras": len(imgs), "points": int(len(pts)), "points_shown": int(keep.sum()),
            "up_world": up.round(5).tolist(), "yaw_deg": float(yaw), "extent_xyz": span.round(3).tolist(),
            "room_plan_aspect": round(float(span[0] / span[1]), 3), "walls": wl,
            "cameras_far_outside_cloud": n_far_cams}
    (out / "walls.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
