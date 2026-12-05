"""Fix-round diagnosis, part 2: which splats make each artifact in the user's screenshots.

For every screenshot view (camera from match2.py, `views/match2_search.json`) the served live room
(room + bodies at the corrected physics poses, door at the fitted hinge angle) is blended on the
CPU by `contrib.raster`, which keeps per pixel the splats that put the most weight in it and the
weighted mean of per-splat properties. Then, per hand-drawn region of each artifact (and a clean
control region per view):

- the weight share by part (room trained, synthetic fill, each body),
- weighted quantiles of anisotropy (max/mid scale), long axis, opacity, SH swing, and the number
  of training photos that see the splat (`seen.py`),
- the share of the region's weight from needles (ratio > 8 / > 20),
- for the region's top splats: how their long axis lines up with the rays of the photos that saw
  them (|cos|; uniform random orientation gives a mean of 0.5 and 13 % under 30 deg), and how long
  they look (px) in those photos versus in the screenshot view.

    uv run --frozen python results/fix_round/diagnose.py raster [view ...]
    uv run --frozen python results/fix_round/diagnose.py maps [view ...]
    uv run --frozen python results/fix_round/diagnose.py rois [view ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402
import contrib as R  # noqa: E402
import seen as SEEN  # noqa: E402

CACHE = Path.home() / "LiteReality-scans/fix_round"
VIEWS = C.OUT / "views"
SEARCH = VIEWS / "match2_search.json"
SIZES = {"2": (940, 1134), "3": (1012, 956), "4": (1070, 1468), "5": (1032, 1272)}
WORK_W = 400
EXTRA = ["log_seen", "seen_lt10", "seen_lt30"]
NAMES = R.PROP_NAMES + EXTRA
# Regions in screenshot pixels (x0, y0, x1, y1); "control" is a clean surface for comparison.
ROIS: dict[str, dict[str, tuple]] = {}
ROIS_FILE = C.OUT / "rois.json"


def bundle_for(tag):
    return SEEN.BUNDLES[tag]


def cam(view: str, scale: float):
    p = json.loads(SEARCH.read_text())[view]["best"]
    x, y, yaw, pitch, f, cx, cy, door = p
    pose = C.cam_pose((x, y, C.EYE_Z), np.radians(yaw), np.radians(pitch))
    return pose, f * scale, cx * scale, cy * scale, door


def work(view: str):
    w0, h0 = SIZES[view]
    k = WORK_W / w0
    return k, (WORK_W, int(round(h0 * k)))


def served(tag: str, door_deg: float):
    s, labels, names, poses = C.served(bundle_for(tag), np.radians(door_deg))
    seen = SEEN.load(tag)
    extra = np.column_stack([np.log10(1 + seen), seen < 10, seen < 30]).astype(float)
    return s, labels, names, poses, seen, np.column_stack([R.props(s, labels), extra])


def cache(view: str, tag: str) -> Path:
    return CACHE / f"raster_{view}_{tag}.npz"


def do_raster(views, tag="live"):
    for v in views:
        if cache(v, tag).is_file():
            print(v, tag, "cached")
            continue
        k, size = work(v)
        pose, f, cx, cy, door = cam(v, k)
        s, labels, names, poses, seen, prop = served(tag, door)
        r = R.raster(s, pose, f, cx, cy, size, prop=prop)
        np.savez_compressed(cache(v, tag), rgb=r["rgb"].astype(np.float32),
                            alpha=r["alpha"].astype(np.float32), top=r["top"].astype(np.int32),
                            topw=r["topw"].astype(np.float32), acc=r["acc"].astype(np.float32),
                            names=np.array(names))
        print(v, tag, "saved", flush=True)


def load(view, tag="live"):
    return dict(np.load(cache(view, tag)))


# ── maps ────────────────────────────────────────────────────────────────────────────────────────


def do_maps(views, tag="live"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for v in views:
        d = load(v, tag)
        a = np.maximum(d["alpha"], 1e-6)[..., None]
        mean = d["acc"] / a
        shot = np.asarray(Image.open(Path(VIEWS / f"{v}_{tag}.jpg")).convert("RGB").resize(
            d["rgb"].shape[1::-1]), float) / 255 if (VIEWS / f"{v}_{tag}.jpg").is_file() else None
        panels = [("screenshot", np.asarray(Image.open(
            "/private/tmp/claude-501/-Users-abyyworld-Desktop-llms-working-here-litereality/"
            "3dba2112-c4f5-423b-8511-99fb562955c0/images/" + f"{v}.webp").convert("RGB").resize(
            d["rgb"].shape[1::-1]), float) / 255, None, None)]
        if shot is not None:
            panels.append(("Spark render (live)", shot, None, None))
        panels += [
            ("CPU blend (live)", np.clip(d["rgb"], 0, 1), None, None),
            ("share from needles, ratio > 8", mean[..., NAMES.index("needle8")], 0, 0.6),
            ("share from needles, ratio > 20", mean[..., NAMES.index("needle20")], 0, 0.3),
            ("long axis (cm, weighted geo-mean)", 100 * 10 ** mean[..., NAMES.index("log_size")],
             0, 4),
            ("SH swing (0-255 colour units)", 255 * mean[..., NAMES.index("sh_swing")], 0, 25),
            ("share seen by < 30 training photos", mean[..., NAMES.index("seen_lt30")], 0, 1),
            ("share from bodies (chairs, door)", mean[..., NAMES.index("body")], 0, 1),
            ("share from synthetic fills", mean[..., NAMES.index("fill")], 0, 1),
        ]
        n = len(panels)
        cols = 4 if n > 9 else 5
        rows = -(-n // cols)
        h, w = d["rgb"].shape[:2]
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 3.2 * h / w + 0.4))
        for ax in axes.ravel():
            ax.axis("off")
        for ax, (title, img, lo, hi) in zip(axes.ravel(), panels):
            if img.ndim == 3:
                ax.imshow(img)
            else:
                im = ax.imshow(img, cmap="magma", vmin=lo, vmax=hi)
                fig.colorbar(im, ax=ax, fraction=0.04, pad=0.01)
            ax.set_title(title, fontsize=8)
        for name, (x0, y0, x1, y1) in json.loads(ROIS_FILE.read_text()).get(v, {}).items() \
                if ROIS_FILE.is_file() else []:
            k = w / SIZES[v][0]
            for ax in axes.ravel()[:n]:
                ax.add_patch(plt.Rectangle((x0 * k, y0 * k), (x1 - x0) * k, (y1 - y0) * k,
                                           fill=False, ec="cyan", lw=0.8))
            axes.ravel()[0].text(x0 * k, y0 * k - 2, name, color="cyan", fontsize=6)
        fig.tight_layout()
        out = VIEWS / f"maps_{v}_{tag}.jpg"
        fig.savefig(out, dpi=110)
        plt.close(fig)
        print(out)


# ── regions ─────────────────────────────────────────────────────────────────────────────────────


def wq(x, w, qs=(0.1, 0.5, 0.9)):
    o = np.argsort(x)
    x, w = x[o], w[o]
    c = np.cumsum(w)
    c /= c[-1]
    return [float(x[min(np.searchsorted(c, q), len(x) - 1)]) for q in qs]


def ray_alignment(s, rest, ids, cams, view_pose, view_f):
    """Per splat in `ids`: mean |cos(long axis, ray)| over the trained photos that see it, the
    median length (px) of its long axis (2 sigma) in those photos, and that length in the view."""
    from PIL import Image as Im

    from litereality_agent.models.splat.spz import quat_to_matrices

    sc = np.abs(s.scales[ids].astype(np.float64))
    j = np.argmax(sc, 1)
    length = 2 * sc[np.arange(len(ids)), j]
    axis = quat_to_matrices(s.rotations[ids])[np.arange(len(ids)), :, j]      # in the view
    # The photos saw each splat where it was at rest (door shut): its axis there.
    rest_axis = quat_to_matrices(rest.rotations[ids])[np.arange(len(ids)), :, j]
    pts = rest.positions[ids].astype(np.float64)
    cos_sum = np.zeros(len(ids))
    lens = [[] for _ in ids]
    n = np.zeros(len(ids))
    for cam in cams:
        if not cam["trained"]:
            continue
        w2c = np.linalg.inv(cam["pose"])
        pc = pts @ w2c[:3, :3].T + w2c[:3, 3]
        Z = -pc[:, 2]
        K = cam["K"]
        with np.errstate(all="ignore"):
            u = K[0, 2] + K[0, 0] * pc[:, 0] / Z
            v = K[1, 2] - K[1, 1] * pc[:, 1] / Z
        inside = (Z > 0.05) & (u >= 0) & (u < 1920) & (v >= 0) & (v < 1440)
        if not inside.any():
            continue
        with Im.open(cam["depth"]) as im:
            dm = np.asarray(im, np.float64) / 1000.0
        iu = np.clip((u * 0.5).astype(int), 0, 959)
        iv = np.clip((v * 0.5).astype(int), 0, 719)
        dd = np.where(inside, dm[iv, iu], 0)
        vis = inside & ((dd <= 0) | (Z <= dd * 1.04 + 0.05))
        sel = np.nonzero(vis)[0]
        if not len(sel):
            continue
        ray = pts[sel] - cam["pose"][:3, 3]
        ray /= np.linalg.norm(ray, axis=1, keepdims=True)
        c = np.abs((ray * rest_axis[sel]).sum(1))
        cos_sum[sel] += c
        n[sel] += 1
        px = K[0, 0] * length[sel] * np.sqrt(np.maximum(0, 1 - c * c)) / Z[sel]
        for a, b in zip(sel, px):
            lens[a].append(b)
    mean_cos = np.where(n > 0, cos_sum / np.maximum(n, 1), np.nan)
    med_len = np.array([np.median(x) if x else np.nan for x in lens])
    # in the view
    w2c = np.linalg.inv(view_pose)
    P = s.positions[ids].astype(np.float64)
    ray = P - view_pose[:3, 3]
    Zv = np.linalg.norm(ray, axis=1)
    ray /= Zv[:, None]
    cv = np.abs((ray * axis).sum(1))
    view_len = view_f * length * np.sqrt(np.maximum(0, 1 - cv * cv)) / Zv
    return mean_cos, med_len, view_len, n


def do_rois(views, tag="live"):
    rois = json.loads(ROIS_FILE.read_text())
    cams = R.training_cameras()
    out = json.loads((C.OUT / "rois_stats.json").read_text()) if (C.OUT / "rois_stats.json").is_file() \
        else {}
    for v in views:
        d = load(v, tag)
        k, size = work(v)
        pose, f, cx, cy, door = cam(v, k)
        s, labels, names, poses, seen, prop = served(tag, door)
        rest, *_ = C.served(bundle_for(tag), 0.0)
        aniso, size_m, _ = R.shape(s.scales)
        swing = R.sh_swing(s.sh) if s.sh is not None else np.zeros(len(s))
        fill = R.synthetic(s.scales)
        res, keep = {}, {}
        for name, (x0, y0, x1, y1) in rois[v].items():
            sl = (slice(int(y0 * k), int(y1 * k)), slice(int(x0 * k), int(x1 * k)))
            a = d["alpha"][sl]
            acc = d["acc"][sl].reshape(-1, len(NAMES)).sum(0) / max(a.sum(), 1e-9)
            top = d["top"][sl].reshape(-1)
            tw = d["topw"][sl].reshape(-1)
            ok = top >= 0
            ids, inv = np.unique(top[ok], return_inverse=True)
            wsum = np.bincount(inv, weights=tw[ok])
            captured = float(wsum.sum() / max(a.sum(), 1e-9))
            lab = labels[ids]
            share = {}
            for kk, nm in enumerate(names):
                m = (lab == kk) & ~fill[ids]
                share[nm] = round(float(wsum[m].sum() / wsum.sum()), 4)
            share["synthetic_fill"] = round(float(wsum[fill[ids]].sum() / wsum.sum()), 4)
            st = {"pixels": int(a.size), "mean_alpha": round(float(a.mean()), 3),
                  "topk_captures": round(captured, 3), "splats": int(len(ids)),
                  "weight_share": share,
                  "needle8_share": round(float(acc[NAMES.index("needle8")]), 4),
                  "needle20_share": round(float(acc[NAMES.index("needle20")]), 4),
                  "seen_lt10_share": round(float(acc[NAMES.index("seen_lt10")]), 4),
                  "seen_lt30_share": round(float(acc[NAMES.index("seen_lt30")]), 4),
                  "sh_swing_mean_255": round(255 * float(acc[NAMES.index("sh_swing")]), 2)}
            for key, val in (("aniso", aniso[ids]), ("long_axis_cm", 100 * size_m[ids]),
                             ("opacity", s.opacities[ids].astype(float)),
                             ("sh_swing_255", 255 * swing[ids]), ("seen", seen[ids].astype(float))):
                st[key + "_q10_50_90"] = [round(x, 3) for x in wq(val, wsum)]
            # top splats by weight: ray alignment, length in photos vs in the view
            order = np.argsort(-wsum)[:4000]
            tid = ids[order]
            keep[name], keep[name + "_w"] = tid, wsum[order]
            mc, ml, vl, nn = ray_alignment(s, rest, tid, cams, pose, f / k)
            needles = aniso[tid] > 8
            ww = wsum[order]
            has = nn > 0
            def summ(m):
                m = m & has
                if not m.any():
                    return None
                return {"weight": round(float(ww[m].sum() / wsum.sum()), 4),
                        "mean_abs_cos": round(float(np.average(mc[m], weights=ww[m])), 3),
                        "share_axis_within_30deg_of_rays": round(float(
                            np.average(mc[m] > np.cos(np.radians(30)), weights=ww[m])), 3),
                        "len_px_photos_median": round(float(np.nanmedian(ml[m])), 2),
                        "len_px_view_median": round(float(np.median(vl[m])), 2),
                        "photos_median": float(np.median(nn[m]))}
            st["top4000_needles"] = summ(needles)
            st["top4000_others"] = summ(~needles)
            st["top4000_unseen_weight"] = round(float(ww[~has].sum() / wsum.sum()), 4)
            res[name] = st
            print(v, name, json.dumps({kk: st[kk] for kk in ("weight_share", "needle8_share",
                                                             "needle20_share", "seen_lt30_share",
                                                             "aniso_q10_50_90",
                                                             "long_axis_cm_q10_50_90",
                                                             "seen_q10_50_90",
                                                             "top4000_needles")}), flush=True)
        np.savez_compressed(CACHE / f"roi_ids_{v}.npz", **keep)
        out[v] = res
        (C.OUT / "rois_stats.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    mode, rest = sys.argv[1], sys.argv[2:]
    tag = "live"
    if rest and rest[0] in ("live", "poseopt"):
        tag, rest = rest[0], rest[1:]
    views = rest or ["2", "3", "4", "5"]
    {"raster": do_raster, "maps": do_maps, "rois": do_rois}[mode](views, tag)
