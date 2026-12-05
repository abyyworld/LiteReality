"""(d) The chairs: what each chair body is made of and which of its sides the capture saw.

Each chair body of the live bundle, alone, at its rest pose (corrected physics), is blended on the
CPU (`contrib.raster`) from 8 directions around it at the room call's eye height (1.6 m), in colour
and coded by how many training photos see the splats there (`seen.py`), plus where its splats lie
against the cut: the share of its weight in the carpet's first 4 cm, below the seat, and outside the
object box the cut fitted (`report.json` instances). Sheet: views/chairs_<tag>.jpg, numbers:
chairs.json.

    uv run --frozen python results/fix_round/chairs.py [live|poseopt]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402
import contrib as R  # noqa: E402
import seen as SEEN  # noqa: E402

SIZE = (220, 220)
AZ = np.arange(0, 360, 45)


def look(eye, target):
    f = np.asarray(target, float) - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    p = np.eye(4)
    p[:3, 0], p[:3, 1], p[:3, 2], p[:3, 3] = r, u, -f, eye
    return p


def main(tag="live"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s, labels, names, poses = C.served(SEEN.BUNDLES[tag])
    seen = SEEN.load(tag)
    aniso, size, _ = R.shape(s.scales)
    rep = {}
    rows = []
    cams = R.training_cameras()
    for k, n in enumerate(names):
        if not n.startswith("Chair"):
            continue
        sel = labels == k
        part = s.subset(sel)
        sc = seen[sel]
        op = part.opacities.astype(float)
        p = part.positions.astype(np.float64)
        lo, hi = np.percentile(p, 1, 0), np.percentile(p, 99, 0)
        centre = (lo + hi) / 2
        floor = C.FLOOR_Z
        height = hi[2] - floor
        # photos that had the chair's centre in frame and in front, by azimuth they looked from
        az_seen = []
        for cam in cams:
            if not cam["trained"]:
                continue
            w2c = np.linalg.inv(cam["pose"])
            pc = w2c[:3, :3] @ centre + w2c[:3, 3]
            Z = -pc[2]
            K = cam["K"]
            if Z < 0.1:
                continue
            u, v = K[0, 2] + K[0, 0] * pc[0] / Z, K[1, 2] - K[1, 1] * pc[1] / Z
            if 0 <= u < 1920 and 0 <= v < 1440:
                d = cam["pose"][:3, 3] - centre
                az_seen.append(np.degrees(np.arctan2(d[1], d[0])) % 360)
        hist = np.histogram(az_seen, bins=8, range=(0, 360))[0]
        rep[n] = {"splats": int(sel.sum()), "centre": centre.round(3).tolist(),
                  "height_m": round(float(height), 3),
                  "median_colour_rgb255": (np.median(part.colors, 0) * 255).round().tolist(),
                  "seen_q10_50_90": np.percentile(sc, [10, 50, 90]).tolist(),
                  "share_seen_lt10": round(float((sc < 10).mean()), 4),
                  "opacity_weighted_share_seen_lt10": round(float(op[sc < 10].sum() / op.sum()), 4),
                  "needle8_share": round(float((aniso[sel] > 8).mean()), 4),
                  "weight_in_carpet_4cm": round(float(op[p[:, 2] < floor + 0.04].sum() / op.sum()), 4),
                  "photos_by_azimuth_45deg_bins_from_east": hist.tolist(),
                  "photos_total": int(len(az_seen)),
                  "sh_swing_median_255": round(float(np.median(255 * R.sh_swing(part.sh))), 2)
                  if part.sh is not None else None}
        # sheet: colour and coverage from 8 sides
        rgbs, covs = [], []
        prop = np.column_stack([np.log10(1 + sc)])
        dist = 1.6
        for a in AZ:
            eye = centre + dist * np.array([np.cos(np.radians(a)), np.sin(np.radians(a)), 0])
            eye[2] = floor + 1.6
            pose = look(eye, centre)
            f = SIZE[1] / 2 / np.tan(np.radians(35))
            r = R.raster(part, pose, f, SIZE[0] / 2, SIZE[1] / 2, SIZE, prop=prop,
                         log=lambda *x: None)
            rgbs.append(np.clip(r["rgb"], 0, 1))
            covs.append(r["acc"][..., 0] / np.maximum(r["alpha"], 1e-6))
            covs[-1][r["alpha"] < 0.05] = np.nan
        rows.append((n, rgbs, covs, hist))
        print(n, json.dumps(rep[n]), flush=True)
    fig, axes = plt.subplots(2 * len(rows), len(AZ), figsize=(len(AZ) * 1.6, 2 * len(rows) * 1.75))
    for i, (n, rgbs, covs, hist) in enumerate(rows):
        for j, a in enumerate(AZ):
            ax = axes[2 * i, j]
            ax.imshow(rgbs[j])
            ax.set_title(f"{n} from {a} deg ({hist[j]} photos)", fontsize=5)
            ax.axis("off")
            ax = axes[2 * i + 1, j]
            im = ax.imshow(10 ** covs[j] - 1, cmap="viridis", vmin=0, vmax=120)
            ax.axis("off")
    fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.01, pad=0.01,
                 label="training photos seeing the splat")
    out = C.OUT / "views" / f"chairs_{tag}.jpg"
    fig.savefig(out, dpi=150)
    (C.OUT / f"chairs_{tag}.json").write_text(json.dumps(rep, indent=1))
    print(out)


if __name__ == "__main__":
    main(*(sys.argv[1:] or ["live"]))
