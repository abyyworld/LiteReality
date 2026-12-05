"""(a) The needle streaks, wisps and haze, pixel by pixel. For each screenshot view with a CPU
blend cached by diagnose.py (`raster_<view>_live.npz`: per pixel the 12 splats that put the most
weight in it), split every hand-drawn region (rois.json) into thin-structure pixels (the blend's
luminance off its 5 x 5 median by > 0.05: streaks, wisps, cable lines) and the rest, and give the
weight share by splat class: 3D anisotropy (max / mid scale), drawn as a needle in THIS view (2D
ratio > 8 and long axis > 12 px at the 400 px work size), size, opacity, higher-SH strength,
training photos that see it (seen.py), part (room trained / synthetic fill / body), and in front
of the pixel's surface (a floater: > 5 cm nearer than the weighted median depth of its top 12).

    uv run --frozen python results/fix_round/streaks.py [view ...]
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402
import contrib as R  # noqa: E402
import diagnose as D  # noqa: E402

BINS = {
    "aniso3d": [1, 4, 8, 12, 20, 50, 1e9],
    "sigma_long_cm": [0, 0.5, 1, 2, 5, 1e9],
    "opacity": [0, 0.1, 0.3, 0.6, 1.01],
    "seen": [-1, 9.5, 29.5, 59.5, 1e9],
    "sh_swing_255": [0, 5, 10, 25, 1e9],
}


def per_splat(s, labels, seen, pose, f, cx, cy, size):
    an, big, sc = R.shape(s.scales)
    sw = R.sh_swing(s.sh)
    sw = np.zeros(len(s)) if sw is None else sw
    syn = R.synthetic(s.scales)
    part = np.where(syn, -1, labels.astype(int))          # -1 synthetic fill, 0 room, k body
    pr = R.project(s, pose, f, cx, cy, size)
    ratio2 = np.zeros(len(s))
    len2 = np.zeros(len(s))
    z = np.full(len(s), np.nan)
    # 2D covariance from the conic (A B; B C) = inverse covariance
    A, B, Cc = pr["A"], pr["B"], pr["C"]
    det = A * Cc - B * B
    a, b, c = Cc / det, -B / det, A / det
    l1 = 0.5 * (a + c) + np.sqrt(0.25 * (a - c) ** 2 + b * b)
    l2 = 0.5 * (a + c) - np.sqrt(0.25 * (a - c) ** 2 + b * b)
    ratio2[pr["idx"]] = np.sqrt(l1 / np.maximum(l2, 1e-9))
    len2[pr["idx"]] = 2 * np.sqrt(l1)
    z[pr["idx"]] = pr["z"]
    return {"aniso3d": an, "sigma_long_cm": big * 100, "opacity": s.opacities.astype(float),
            "seen": seen.astype(float), "sh_swing_255": sw * 255, "part": part,
            "needle_in_view": (ratio2 > 8) & (len2 > 12), "ratio2": ratio2, "len2": len2,
            "z": z, "sh_deg": int(s.sh_degree) if s.sh is not None else 0}


def thin_mask(rgb):
    g = rgb @ np.array([0.299, 0.587, 0.114])
    return np.abs(g - ndimage.median_filter(g, 5)) > 0.05


def summarise(ids, w, zpix, P, names):
    """ids, w: (n, 12) top splats and weights for the pixels; zpix: (n,) surface depth."""
    ok = ids >= 0
    i, ww = ids[ok], w[ok]
    tot = ww.sum()
    out = {"pixels": int(len(ids)), "weight_in_top12": round(float(tot / max(len(ids), 1)), 3)}
    for k, edges in BINS.items():
        x = P[k][i]
        h = np.histogram(x, edges, weights=ww)[0] / tot
        out[k] = {f"{edges[j]:g}-{edges[j + 1]:g}": round(float(h[j]), 4)
                  for j in range(len(edges) - 1)}
    out["needle_in_view"] = round(float(ww[P["needle_in_view"][i]].sum() / tot), 4)
    parts = {"synthetic_fill": -1, "room": 0}
    parts.update({n: k for k, n in enumerate(names) if k})
    out["part"] = {n: round(float(ww[P["part"][i] == k].sum() / tot), 4) for n, k in parts.items()}
    zz = P["z"][ids.clip(0)]
    front = ok & (zz < zpix[:, None] - 0.05)
    out["floater_in_front_5cm"] = round(float(w[front].sum() / tot), 4)
    return out


def main(views):
    report = json.loads((C.OUT / "streaks.json").read_text()) if (C.OUT / "streaks.json").is_file() else {}
    rois = json.loads(D.ROIS_FILE.read_text())
    for v in views:
        d = D.load(v)
        k, size = D.work(v)
        pose, f, cx, cy, door = D.cam(v, k)
        s, labels, names, _poses, seen, _prop = D.served("live", door)
        P = per_splat(s, labels, seen, pose, f, cx, cy, size)
        top, topw = d["top"], d["topw"]
        h, w = top.shape[:2]
        # the pixel's surface depth: weighted median depth of its top 12
        zt = P["z"][top.clip(0)]
        zt = np.where(top >= 0, zt, np.inf)
        o = np.argsort(zt, axis=2)
        zs = np.take_along_axis(zt, o, 2)
        ws = np.take_along_axis(topw, o, 2)
        cw = np.cumsum(ws, 2)
        half = cw[..., -1:] / 2
        j = np.clip((cw < half).sum(2), 0, 11)
        zsurf = np.take_along_axis(zs, j[..., None], 2)[..., 0]
        thin = thin_mask(d["rgb"])
        rv = {"thin_share_whole_view": round(float(thin.mean()), 4),
              "sh_degree": P["sh_deg"], "regions": {}}
        whole = np.ones((h, w), bool)
        rv["whole_view"] = {"thin": summarise(top[thin], topw[thin], zsurf[thin], P, names),
                            "rest": summarise(top[~thin], topw[~thin], zsurf[~thin], P, names)}
        for name, (x0, y0, x1, y1) in rois[v].items():
            m = np.zeros((h, w), bool)
            m[int(y0 * k):int(y1 * k), int(x0 * k):int(x1 * k)] = True
            rv["regions"][name] = {
                "thin_share": round(float(thin[m].mean()), 4),
                "all": summarise(top[m], topw[m], zsurf[m], P, names),
                "thin": summarise(top[m & thin], topw[m & thin], zsurf[m & thin], P, names)
                if (m & thin).sum() > 20 else None}
        # the heaviest needle-in-view splats over the thin pixels of the artifact regions
        art = np.zeros((h, w), bool)
        for name, (x0, y0, x1, y1) in rois[v].items():
            if not name.startswith("control"):
                art[int(y0 * k):int(y1 * k), int(x0 * k):int(x1 * k)] = True
        sel = art & thin
        ids, ww = top[sel].ravel(), topw[sel].ravel()
        keep = ids >= 0
        wsum = np.bincount(ids[keep], ww[keep], minlength=len(s))
        cand = np.nonzero(wsum)[0]
        heavy = cand[np.argsort(-wsum[cand])][:400]
        rv["heaviest_400_on_thin_artifact_pixels"] = {
            "weight_share": round(float(wsum[heavy].sum() / wsum.sum()), 4),
            "needle_in_view": round(float(P["needle_in_view"][heavy].mean()), 3),
            "aniso3d_q50_q90": np.percentile(P["aniso3d"][heavy], [50, 90]).round(2).tolist(),
            "sigma_long_cm_q50_q90": np.percentile(P["sigma_long_cm"][heavy], [50, 90]).round(2).tolist(),
            "opacity_q50": round(float(np.median(P["opacity"][heavy])), 3),
            "seen_q10_50_90": np.percentile(P["seen"][heavy], [10, 50, 90]).round().tolist(),
            "sh_swing_255_q50_q90": np.percentile(P["sh_swing_255"][heavy], [50, 90]).round(1).tolist(),
            "len_in_view_px_q50_q90_at_400w": np.percentile(P["len2"][heavy], [50, 90]).round(1).tolist(),
        }
        report[v] = rv
        (C.OUT / "streaks.json").write_text(json.dumps(report, indent=1))
        print(v, json.dumps(rv["whole_view"], indent=None)[:1500], flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or ["2", "3", "5"])
