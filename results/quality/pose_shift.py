"""Is q_pose_opt's PSNR loss against C a small global misregistration? (results/quality/pose_opt_sh3.md)

    # 1. each run's renders of an eval set, score.py's way (Spark on Metal, the call's options, each
    #    view drawn twice and the second kept, 1:1 at the photo's 1920 x 1440), saved as PNG to
    #    ~/LiteReality-scans/quality/work/pose_shift/<set>/<NAME>/<row>.png
    uv run --frozen --with playwright python results/quality/pose_shift.py render --eval-set sharp \
        C=run/atrium_stray_q/difix_C P=run/atrium_stray_q/q_pose_opt
    # 2. the rigid transform between two runs' worlds: ICP (point-to-plane, trimmed) on their
    #    opaque, small splats, voxel-thinned (x_B = T x_A, the room's Z-up frame, metres)
    uv run --frozen python results/quality/pose_shift.py icp run/atrium_stray_q/difix_C \
        run/atrium_stray_q/q_pose_opt --out results/quality/scores/icp_C_to_pose_opt.json
    # 3. per view: the image shift (phase correlation, grey, central 80 %) of each render against
    #    the photo and of B's render against A's, the shift B's world offset predicts there (from
    #    the photo's own depth map), and PSNR on the central 80 % before / after moving each
    #    render onto the photo by its own measured shift
    uv run --frozen python results/quality/pose_shift.py shifts --eval-set sharp --a C --b P \
        [--icp results/quality/scores/icp_C_to_pose_opt.json] --out OUT.json
    # 4. score.py's eval of a run with every eval camera moved by a rigid transform (T @ pose:
    #    the camera put into the run's world; masks, photos and metrics untouched)
    uv run --frozen --with playwright --with lpips==0.1.4 python results/quality/pose_shift.py \
        rescore q_pose_opt_icp run/atrium_stray_q/q_pose_opt --transform ICP.json --eval-set sharp \
        --results results/quality/scores
    # 5. paired per-view stats of two score files (mean +- se, t, wins / n)
    uv run --frozen python results/quality/pose_shift.py paired ARM.json CONTROL.json --json OUT
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "results" / "stray_quality"))
import score  # noqa: E402

WORK = Path("~/LiteReality-scans/quality/work/pose_shift").expanduser()
KEEP = 0.8                    # central fraction (score.sharpness's region)
UPSAMPLE = 20                 # phase correlation refined to 1/20 px
LOWPASS = 0.12                # cycles/px: Gaussian weight on the whitened spectrum (noise)
TILES = 3                     # B-vs-A tile grid (TILES x TILES over the central region)


# ── phase correlation ────────────────────────────────────────────────────────────────────────


def _grey(img: np.ndarray) -> np.ndarray:
    return img[..., 0] * 0.299 + img[..., 1] * 0.587 + img[..., 2] * 0.114


def _crop(a: np.ndarray, keep: float = KEEP) -> np.ndarray:
    h, w = a.shape[:2]
    dy, dx = int(round(h * (1 - keep) / 2)), int(round(w * (1 - keep) / 2))
    return a[dy:h - dy, dx:w - dx]


def _upsampled_dft(data: np.ndarray, region: int, factor: int, offsets: np.ndarray) -> np.ndarray:
    for n, off in list(zip(data.shape, offsets))[::-1]:
        kernel = np.exp(-2j * np.pi * (np.arange(region) - off)[:, None]
                        * np.fft.fftfreq(n, factor)[None, :])
        data = np.tensordot(kernel, data, axes=(1, -1))
    return data


def displacement(ref: np.ndarray, img: np.ndarray) -> dict:
    """Where `img`'s content sits relative to `ref`'s (img(x) ~ ref(x - d)), grey images of the
    same size: d = (dx right, dy down) in pixels, by phase correlation (Hann window, whitened,
    Gaussian low-pass LOWPASS, refined by an upsampled DFT to 1/UPSAMPLE px), and the peak's
    height (1 = a perfect match, ~0 = no match)."""
    h, w = ref.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    A = np.fft.fft2((ref - ref.mean()) * win)
    B = np.fft.fft2((img - img.mean()) * win)
    prod = np.conj(A) * B
    prod /= np.maximum(np.abs(prod), 1e-12)
    fy, fx = np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None, :]
    prod *= np.exp(-(fy ** 2 + fx ** 2) / (2 * LOWPASS ** 2))
    corr = np.fft.ifft2(prod)
    peak = np.array(np.unravel_index(np.argmax(np.abs(corr)), corr.shape), float)
    shape = np.array(corr.shape, float)
    peak[peak > shape // 2] -= shape[peak > shape // 2]
    shifts = np.round(peak * UPSAMPLE) / UPSAMPLE
    region = int(np.ceil(UPSAMPLE * 1.5))
    centre = np.fix(region / 2.0)
    up = _upsampled_dft(np.conj(prod), region, UPSAMPLE, centre - shifts * UPSAMPLE).conj()
    m = np.array(np.unravel_index(np.argmax(np.abs(up)), up.shape), float) - centre
    shifts = shifts + m / UPSAMPLE
    norm = float(np.exp(-(fy ** 2 + fx ** 2) / (2 * LOWPASS ** 2)).sum())
    height = float(np.abs(up).max() / norm)
    return {"dx": round(float(shifts[1]), 3), "dy": round(float(shifts[0]), 3),
            "peak": round(height, 4)}


def fourier_shift(img: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """`img` (h, w, c) moved by (dx, dy) px, band-limited (no interpolation blur)."""
    from scipy.ndimage import fourier_shift as fs

    out = np.empty_like(img)
    for c in range(img.shape[2]):
        out[..., c] = np.real(np.fft.ifft2(fs(np.fft.fft2(img[..., c]), (dy, dx))))
    return np.clip(out, 0.0, 1.0)


# ── renders ──────────────────────────────────────────────────────────────────────────────────


def _views(run_dir: Path, eval_set: str) -> list:
    report = score.load_run(run_dir)
    rows_file, pool = score.EVAL_SETS[eval_set]
    views, _ = score.eval_views(Path(report["scan"]).expanduser(), pool, rows_file)
    return views


def render_cmd(eval_set: str, runs: list[str]) -> None:
    fd = score._fd()
    for item in runs:
        name, _, path = item.partition("=")
        run_dir = Path(path) if Path(path).is_absolute() else REPO / path
        views = _views(run_dir, eval_set)
        out = WORK / eval_set / name
        out.mkdir(parents=True, exist_ok=True)
        renderer = fd.SplatRenderer(timeout_s=3600, spark=score.spark_settings(), gl="metal",
                                    settle_ms=1000)
        spz_bytes = (run_dir / "raw.spz.bin").read_bytes()
        todo = [v for v in views if not (out / f"{v.index}.png").is_file()]
        for at in range(0, len(todo), score.FULL_CHUNK):
            part = todo[at:at + score.FULL_CHUNK]
            size = tuple(part[0].full)
            cams = [c for v in part for c in [fd.three_camera(v, size)] * 2]
            renders = renderer.render(spz_bytes, cams, size)[1::2]
            for v, rgba in zip(part, renders, strict=True):
                rgb, _ = fd.composite(rgba, size)
                Image.fromarray(np.clip(rgb * 255 + 0.5, 0, 255).astype(np.uint8)).save(
                    out / f"{v.index}.png")
                print(f"  {name} row {v.index}", flush=True)
        (out / "source.json").write_text(json.dumps({"run_dir": str(run_dir),
                                                     "eval_set": eval_set}) + "\n")


def _load(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.float64) / 255.0


# ── ICP between two runs' worlds ─────────────────────────────────────────────────────────────


def splat_points(path: Path, min_opacity: float = 0.5, max_scale: float = 0.01,
                 voxel: float = 0.01) -> np.ndarray:
    """Opaque, small splats' centres, one (the mean) per `voxel` cell."""
    from litereality_agent.models.splat import spz

    s = spz.decode(path.read_bytes())
    keep = (s.opacities > min_opacity) & (s.scales.max(1) < max_scale)
    p = np.asarray(s.positions[keep], np.float64)
    key = np.floor(p / voxel).astype(np.int64)
    _, inv, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    out = np.stack([np.bincount(inv, p[:, k]) for k in range(3)], 1) / counts[:, None]
    return out


def _normals(points: np.ndarray, tree, k: int = 16) -> np.ndarray:
    _, idx = tree.query(points, k=k)
    nb = points[idx] - points[idx].mean(1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", nb, nb)
    _, vec = np.linalg.eigh(cov)
    return vec[:, :, 0]


def _rotvec(w: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(w))
    if th < 1e-15:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def icp(src: np.ndarray, dst: np.ndarray, iters: int = 40, trim: float = 0.02) -> dict:
    """T (4 x 4) with dst ~ T src: point-to-plane ICP, pairs farther than `trim` m dropped."""
    from scipy.spatial import cKDTree

    tree = cKDTree(dst)
    normals = _normals(dst, tree)
    T = np.eye(4)
    hist = []
    for it in range(iters):
        moved = src @ T[:3, :3].T + T[:3, 3]
        d, j = tree.query(moved, distance_upper_bound=trim)
        ok = np.isfinite(d)
        p, q, n = moved[ok], dst[j[ok]], normals[j[ok]]
        r = ((p - q) * n).sum(1)
        A = np.concatenate([np.cross(p, n), n], 1)
        x = np.linalg.solve(A.T @ A, -A.T @ r)
        step = np.eye(4)
        step[:3, :3], step[:3, 3] = _rotvec(x[:3]), x[3:]
        T = step @ T
        hist.append({"iter": it, "pairs": int(ok.sum()),
                     "rms_plane_mm": round(float(np.sqrt((r ** 2).mean())) * 1000, 3)})
        if np.linalg.norm(x) < 1e-8:
            break
    moved = src @ T[:3, :3].T + T[:3, 3]
    d, j = tree.query(moved, distance_upper_bound=trim)
    ok = np.isfinite(d)
    r = ((moved[ok] - dst[j[ok]]) * normals[j[ok]]).sum(1)
    return {"T": T, "pairs": int(ok.sum()), "history": hist,
            "rms_plane_mm": round(float(np.sqrt((r ** 2).mean())) * 1000, 3)}


def _describe(T: np.ndarray, centre: np.ndarray) -> dict:
    ang = math.degrees(math.acos(np.clip((np.trace(T[:3, :3]) - 1) / 2, -1, 1)))
    w = np.array([T[2, 1] - T[1, 2], T[0, 2] - T[2, 0], T[1, 0] - T[0, 1]]) / 2
    moved = T[:3, :3] @ centre + T[:3, 3] - centre
    return {"rotation_deg": round(ang, 4),
            "rotation_axis_deg_xyz": [round(math.degrees(float(v)), 4) for v in w],
            "translation_mm": [round(float(v) * 1000, 2) for v in T[:3, 3]],
            "room_centre_moves_mm": [round(float(v) * 1000, 2) for v in moved],
            "room_centre_moves_mm_norm": round(float(np.linalg.norm(moved)) * 1000, 2)}


def icp_cmd(a: Path, b: Path, out: Path | None, half_check: bool = True) -> dict:
    pa, pb = splat_points(a / "raw.spz.bin"), splat_points(b / "raw.spz.bin")
    # the walked room only: the middle 98 % of the splats on each axis
    lo, hi = np.percentile(pa, 1, 0), np.percentile(pa, 99, 0)
    pa = pa[((pa >= lo) & (pa <= hi)).all(1)]
    pb = pb[((pb >= lo - 0.05) & (pb <= hi + 0.05)).all(1)]
    centre = pa.mean(0)
    res = icp(pa, pb)
    T = res["T"]
    doc = {"a": str(a), "b": str(b), "points_a": len(pa), "points_b": len(pb),
           "centre": [round(float(v), 4) for v in centre], "T_b_from_a": T.tolist(),
           "pairs": res["pairs"], "rms_plane_mm": res["rms_plane_mm"],
           "rms_plane_mm_identity": res["history"][0]["rms_plane_mm"],
           "iterations": len(res["history"]), **_describe(T, centre)}
    if half_check:     # stability: the same fit on two disjoint halves of A's points
        rng = np.random.default_rng(0)
        mask = rng.random(len(pa)) < 0.5
        halves = [_describe(icp(pa[m], pb)["T"], centre) for m in (mask, ~mask)]
        doc["halves"] = halves
    print(json.dumps({k: v for k, v in doc.items() if k != "T_b_from_a"}, indent=1))
    if out:
        out.write_text(json.dumps(doc, indent=1) + "\n")
    return doc


# ── shifts ───────────────────────────────────────────────────────────────────────────────────


def predicted_shift(view, T: np.ndarray, keep: float = KEEP) -> dict | None:
    """The mean image displacement (full-size px) a world moved by T gives this camera, over the
    central `keep` of its depth map (the photo's own LiDAR depth, confidence >= 1)."""
    fd = score._fd()
    if view.depth is None:
        return None
    with Image.open(view.depth) as im:
        depth = np.asarray(im, dtype=np.float64) / 1000.0
    ok = depth > 0.05
    if view.conf is not None:
        with Image.open(view.conf) as im:
            ok &= np.asarray(im) >= 1
    h, w = depth.shape
    ok &= _crop_mask((h, w), keep)
    fx, fy, cx, cy = fd.intrinsics_at(view, (w, h))
    v, u = np.nonzero(ok)
    d = depth[v, u]
    cam = np.stack([(u + 0.5 - cx) / fx * d, -(v + 0.5 - cy) / fy * d, -d, np.ones_like(d)], 1)
    world = cam @ view.pose.T
    a, _ = fd.project(world[:, :3], view, view.full)
    moved = world @ T.T
    b, _ = fd.project(moved[:, :3], view, view.full)
    flow = b - a
    out = {"dx": round(float(flow[:, 0].mean()), 3), "dy": round(float(flow[:, 1].mean()), 3),
           "depth_median_m": round(float(np.median(d)), 3)}
    tiles = []
    for ty in range(TILES):
        for tx in range(TILES):
            y0, y1 = h * (1 - keep) / 2 + h * keep * ty / TILES, \
                h * (1 - keep) / 2 + h * keep * (ty + 1) / TILES
            x0, x1 = w * (1 - keep) / 2 + w * keep * tx / TILES, \
                w * (1 - keep) / 2 + w * keep * (tx + 1) / TILES
            m = (v >= y0) & (v < y1) & (u >= x0) & (u < x1)
            tiles.append([round(float(flow[m, 0].mean()), 3), round(float(flow[m, 1].mean()), 3)]
                         if m.any() else None)
    out["tiles"] = tiles
    return out


def _crop_mask(shape: tuple[int, int], keep: float) -> np.ndarray:
    h, w = shape
    m = np.zeros(shape, bool)
    dy, dx = int(round(h * (1 - keep) / 2)), int(round(w * (1 - keep) / 2))
    m[dy:h - dy, dx:w - dx] = True
    return m


def _tile_shifts(a: np.ndarray, b: np.ndarray) -> list:
    h, w = a.shape
    out = []
    for ty in range(TILES):
        for tx in range(TILES):
            sl = (slice(h * ty // TILES, h * (ty + 1) // TILES),
                  slice(w * tx // TILES, w * (tx + 1) // TILES))
            d = displacement(a[sl], b[sl])
            out.append([d["dx"], d["dy"], d["peak"]])
    return out


def _metrics(real: np.ndarray, render: np.ndarray) -> dict:
    fd = score._fd()
    r, p = _crop(render), _crop(real)
    return {"psnr": round(fd.psnr(p, r), 4), "psnr_cc": round(fd.psnr(p, score.colour_fit(r, p)), 4)}


def shifts_cmd(eval_set: str, a: str, b: str, icp_file: Path | None, out: Path) -> dict:
    fd = score._fd()
    src = json.loads((WORK / eval_set / a / "source.json").read_text())
    views = _views(Path(src["run_dir"]), eval_set)
    T = np.asarray(json.loads(icp_file.read_text())["T_b_from_a"]) if icp_file else None
    rows = []
    for v in views:
        real = fd.load_photo(v.image, v.full)
        ra, rb = _load(WORK / eval_set / a / f"{v.index}.png"), _load(WORK / eval_set / b / f"{v.index}.png")
        gp, ga, gb = _crop(_grey(real)), _crop(_grey(ra)), _crop(_grey(rb))
        row = {"row": v.index}
        for name, img, g in ((a, ra, ga), (b, rb, gb)):
            d = displacement(gp, g)
            row[f"{name}_vs_photo"] = d
            row[f"{name}_metrics"] = _metrics(real, img)
            row[f"{name}_metrics_aligned"] = _metrics(real, fourier_shift(img, -d["dx"], -d["dy"]))
            row[f"{name}_metrics_aligned_int"] = _metrics(
                real, np.roll(img, (-int(round(d["dy"])), -int(round(d["dx"]))), (0, 1)))
        row[f"{b}_vs_{a}"] = displacement(ga, gb)
        row[f"{b}_vs_{a}_tiles"] = _tile_shifts(ga, gb)
        if T is not None:
            row["predicted_from_icp"] = predicted_shift(v, T)
        rows.append(row)
        d1, d2, d3 = row[f"{a}_vs_photo"], row[f"{b}_vs_photo"], row[f"{b}_vs_{a}"]
        print(f"  row {v.index}: {a}-photo ({d1['dx']:+.2f},{d1['dy']:+.2f}) "
              f"{b}-photo ({d2['dx']:+.2f},{d2['dy']:+.2f}) {b}-{a} ({d3['dx']:+.2f},"
              f"{d3['dy']:+.2f}) peak {d3['peak']:.2f}"
              + (f" predicted ({row['predicted_from_icp']['dx']:+.2f},"
                 f"{row['predicted_from_icp']['dy']:+.2f})"
                 if row.get("predicted_from_icp") else ""), flush=True)
    doc = {"eval_set": eval_set, "a": a, "b": b, "a_run": src["run_dir"],
           "b_run": json.loads((WORK / eval_set / b / "source.json").read_text())["run_dir"],
           "region": f"central {KEEP:.0%}", "icp": str(icp_file) if icp_file else None,
           "summary": summarise(rows, a, b), "per_view": rows}
    out.write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps(doc["summary"], indent=1))
    return doc


def _ms(x) -> dict:
    x = np.asarray(x, float)
    return {"mean": round(float(x.mean()), 4), "se": round(float(x.std(ddof=1) / math.sqrt(len(x))), 4),
            "sd": round(float(x.std(ddof=1)), 4)}


def summarise(rows: list[dict], a: str, b: str) -> dict:
    s = {"views": len(rows)}
    for key in (f"{a}_vs_photo", f"{b}_vs_photo", f"{b}_vs_{a}", "predicted_from_icp"):
        if not rows[0].get(key):
            continue
        dx = np.array([r[key]["dx"] for r in rows])
        dy = np.array([r[key]["dy"] for r in rows])
        mag = np.hypot(dx, dy)
        s[key] = {"dx": _ms(dx), "dy": _ms(dy), "magnitude": _ms(mag),
                  "magnitude_median": round(float(np.median(mag)), 3),
                  "mean_vector_norm": round(float(math.hypot(dx.mean(), dy.mean())), 3)}
        if "peak" in rows[0][key]:
            s[key]["peak_median"] = round(float(np.median([r[key]["peak"] for r in rows])), 3)
    for kind in ("metrics", "metrics_aligned", "metrics_aligned_int"):
        for m in ("psnr", "psnr_cc"):
            diff = [r[f"{b}_{kind}"][m] - r[f"{a}_{kind}"][m] for r in rows]
            s[f"{b}_minus_{a}_{m}_{kind}"] = {**_ms(diff), "wins": int(sum(d > 0 for d in diff)),
                                              "n": len(diff)}
            for name in (a, b):
                s[f"{name}_{m}_{kind}"] = round(float(np.mean([r[f"{name}_{kind}"][m]
                                                               for r in rows])), 4)
    for name in (a, b):
        gain = [r[f"{name}_metrics_aligned"]["psnr"] - r[f"{name}_metrics"]["psnr"] for r in rows]
        s[f"{name}_psnr_gain_from_alignment"] = _ms(gain)
    # does the per-view gap follow the per-view misregistration?
    gap = np.array([r[f"{b}_metrics"]["psnr"] - r[f"{a}_metrics"]["psnr"] for r in rows])
    extra = np.array([math.hypot(r[f"{b}_vs_photo"]["dx"], r[f"{b}_vs_photo"]["dy"])
                      - math.hypot(r[f"{a}_vs_photo"]["dx"], r[f"{a}_vs_photo"]["dy"])
                      for r in rows])
    rel = np.array([math.hypot(r[f"{b}_vs_{a}"]["dx"], r[f"{b}_vs_{a}"]["dy"]) for r in rows])
    s["corr_gap_vs_extra_shift"] = round(float(np.corrcoef(gap, extra)[0, 1]), 3)
    s["corr_gap_vs_relative_shift"] = round(float(np.corrcoef(gap, rel)[0, 1]), 3)
    if rows[0].get("predicted_from_icp"):
        for ax in ("dx", "dy"):
            m = np.array([r[f"{b}_vs_{a}"][ax] for r in rows])
            p = np.array([r["predicted_from_icp"][ax] for r in rows])
            s[f"icp_predicts_{ax}"] = {"corr": round(float(np.corrcoef(m, p)[0, 1]), 3),
                                       "rms_residual_px": round(float(np.sqrt(((m - p) ** 2).mean())), 3),
                                       "rms_measured_px": round(float(np.sqrt((m ** 2).mean())), 3)}
    return s


# ── one rigid world offset fitted to the measured render-vs-render shifts ────────────────────


def _rigid(theta: np.ndarray, centre: np.ndarray) -> np.ndarray:
    """4 x 4 from (rotation vector about `centre`, rad; translation, m)."""
    R = _rotvec(np.asarray(theta[:3], float))
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = centre - R @ centre + np.asarray(theta[3:], float)
    return T


def fit_cmd(shift_files: list[Path], key: str, centre: np.ndarray, out: Path,
            check_files: list[Path]) -> dict:
    """The rigid T (x_b = T x_a) whose predicted tile shifts (from each photo's depth) best fit
    the measured B-vs-A tile shifts of `shift_files` (least squares, tiles weighted by their
    correlation peak; two Gauss-Newton steps), then how well it predicts `check_files`'s."""
    eps = 1e-3

    def system(files, T0):
        rows_A, rows_b, rows_w, meta = [], [], [], []
        for f in files:
            doc = json.loads(f.read_text())
            src = Path(doc["a_run"])
            views = {v.index: v for v in _views(src, doc["eval_set"])}
            for r in doc["per_view"]:
                v = views[r["row"]]
                base = predicted_shift(v, T0)
                if base is None:
                    continue
                cols = []
                for k in range(6):
                    th = np.zeros(6)
                    th[k] = eps
                    p = predicted_shift(v, _rigid(th, centre) @ T0)
                    cols.append([((np.array(t) - np.array(b0)) / eps if t and b0 else None)
                                 for t, b0 in zip(p["tiles"], base["tiles"])])
                for i, meas in enumerate(r[key]):
                    if base["tiles"][i] is None:
                        continue
                    J = np.stack([cols[k][i] for k in range(6)], 1)       # (2, 6)
                    rows_A.append(J)
                    rows_b.append(np.array(meas[:2]) - np.array(base["tiles"][i]))
                    rows_w.append(max(meas[2], 0.0))
                    meta.append((doc["eval_set"], r["row"], i))
        return np.concatenate(rows_A), np.concatenate(rows_b), np.repeat(rows_w, 2), meta

    T = np.eye(4)
    for _ in range(2):
        A, b, w, _ = system(shift_files, T)
        sw = np.sqrt(w)
        theta, *_ = np.linalg.lstsq(A * sw[:, None], b * sw, rcond=None)
        T = _rigid(theta, centre) @ T
    A, b, w, _ = system(shift_files, T)
    res_fit = float(np.sqrt(np.average(b ** 2, weights=w)))
    A0, b0, w0, _ = system(shift_files, np.eye(4))
    doc = {"fitted_on": [str(f) for f in shift_files], "key": key,
           "centre": centre.tolist(), "T_b_from_a": T.tolist(), **_describe(T, centre),
           "tiles": int(len(b) // 2),
           "rms_tile_shift_px_before": round(float(np.sqrt(np.average(b0 ** 2, weights=w0))), 3),
           "rms_tile_residual_px_after": round(res_fit, 3)}
    if check_files:
        A1, b1, w1, _ = system(check_files, np.eye(4))
        A2, b2, w2, _ = system(check_files, T)
        doc["check"] = {"files": [str(f) for f in check_files],
                        "rms_tile_shift_px_before": round(float(np.sqrt(np.average(b1 ** 2, weights=w1))), 3),
                        "rms_tile_residual_px_after": round(float(np.sqrt(np.average(b2 ** 2, weights=w2))), 3)}
    out.write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps({k: v for k, v in doc.items() if k != "T_b_from_a"}, indent=1))
    return doc


# ── rescore with moved cameras ───────────────────────────────────────────────────────────────


def rescore_cmd(variant: str, run_dir: Path, T: np.ndarray, note: str, eval_set: str,
                results: Path) -> None:
    fd = score._fd()
    orig = fd.three_camera

    def moved(view, size):     # only the render's camera moves; masks and photos do not
        return orig(dataclasses.replace(view, pose=T @ view.pose), size)

    fd.three_camera = moved
    try:
        score.score(variant, run_dir, eval_set=eval_set, full=True, results=results,
                    settle=True, gl="metal")
    finally:
        fd.three_camera = orig
    path = results / f"{score.score_name(variant, eval_set, True)}_scores.json"
    doc = json.loads(path.read_text())
    doc["camera_transform"] = {"T": T.tolist(), "note": note}
    path.write_text(json.dumps(doc, indent=1) + "\n")


# ── paired stats ─────────────────────────────────────────────────────────────────────────────

PAIRED = [("psnr", 1), ("psnr_cc", 1), ("psnr_cc_480", 1), ("ssim", 1), ("lpips", -1),
          ("hf_ratio", 1), ("lap_ratio", 1), ("half_power_cyc_px1920", 1),
          ("psnr_openings", 1), ("psnr_objects", 1)]


def paired_rows(arm: list[dict], ctl: list[dict]) -> dict:
    c = {r["row"]: r for r in ctl}
    out = {}
    for key, sign in PAIRED:
        pairs = [(r[key], c[r["row"]][key]) for r in arm
                 if r["row"] in c and r.get(key) is not None and c[r["row"]].get(key) is not None]
        if not pairs:
            continue
        d = np.array([x - y for x, y in pairs])
        n = len(d)
        se = float(d.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
        out[key] = {"mean_diff": round(float(d.mean()), 5), "se": round(se, 5),
                    "t": round(float(d.mean()) / se, 2) if se else None,
                    "wins": int((sign * d > 0).sum()), "ties": int((d == 0).sum()), "n": n,
                    "better": "higher" if sign > 0 else "lower",
                    "arm_mean": round(float(np.mean([x for x, _ in pairs])), 5),
                    "control_mean": round(float(np.mean([y for _, y in pairs])), 5)}
    return out


def paired_cmd(arm_files: list[Path], ctl_files: list[Path], out: Path | None) -> dict:
    arm_rows, ctl_rows, sets = [], [], []
    names = None
    for af, cf in zip(arm_files, ctl_files, strict=True):
        a, c = json.loads(af.read_text()), json.loads(cf.read_text())
        if (a["eval_set"], a["size"]) != (c["eval_set"], c["size"]):
            raise SystemExit(f"{af} and {cf} are on different sets")
        names = (a["variant"], c["variant"])
        sets.append(a["eval_set"])
        # rows are unique within a set, not across: key them by (set, row)
        arm_rows += [{**r, "row": (a["eval_set"], r["row"])} for r in a["per_view"]]
        ctl_rows += [{**r, "row": (c["eval_set"], r["row"])} for r in c["per_view"]]
    res = {"arm": names[0], "control": names[1], "eval_set": "+".join(sets),
           "n_arm": len(arm_rows), "n_control": len(ctl_rows),
           "all": paired_rows(arm_rows, ctl_rows)}
    unseen = [r for r in arm_rows if r.get("unseen")]
    if len(unseen) < len(arm_rows):
        res["unseen"] = paired_rows(unseen, ctl_rows)
        res["n_unseen"] = len(unseen)
    for key, r in res["all"].items():
        print(f"{key:22s} {r['mean_diff']:+.4f} +- {r['se']:.4f}  wins {r['wins']}/{r['n']}")
    if out:
        out.write_text(json.dumps(res, indent=1) + "\n")
    return res


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("render")
    s.add_argument("runs", nargs="+", metavar="NAME=RUN_DIR")
    s.add_argument("--eval-set", default="sharp", choices=sorted(score.EVAL_SETS))
    s = sub.add_parser("icp")
    s.add_argument("a")
    s.add_argument("b")
    s.add_argument("--out", default=None)
    s = sub.add_parser("shifts")
    s.add_argument("--eval-set", default="sharp", choices=sorted(score.EVAL_SETS))
    s.add_argument("--a", required=True)
    s.add_argument("--b", required=True)
    s.add_argument("--icp", default=None)
    s.add_argument("--out", required=True)
    s = sub.add_parser("fit")
    s.add_argument("shifts", nargs="+", help="shifts outputs to fit on")
    s.add_argument("--check", nargs="*", default=[], help="shifts outputs to test the fit on")
    s.add_argument("--centre", default="-0.515,0.234,-0.582", help="rotation centre (room)")
    s.add_argument("--out", required=True)
    s = sub.add_parser("rescore")
    s.add_argument("variant")
    s.add_argument("run_dir")
    s.add_argument("--transform", required=True, help="an icp json (T_b_from_a) or a 4x4 json")
    s.add_argument("--note", default="")
    s.add_argument("--eval-set", default="sharp", choices=sorted(score.EVAL_SETS))
    s.add_argument("--results", default="results/quality/scores")
    s = sub.add_parser("paired")
    s.add_argument("--arm", nargs="+", required=True)
    s.add_argument("--control", nargs="+", required=True)
    s.add_argument("--json", default=None)
    a = p.parse_args()
    rp = lambda x: Path(x) if Path(x).is_absolute() else REPO / x  # noqa: E731
    if a.cmd == "render":
        render_cmd(a.eval_set, a.runs)
    elif a.cmd == "icp":
        icp_cmd(rp(a.a), rp(a.b), rp(a.out) if a.out else None)
    elif a.cmd == "shifts":
        shifts_cmd(a.eval_set, a.a, a.b, rp(a.icp) if a.icp else None, rp(a.out))
    elif a.cmd == "fit":
        key = None
        first = json.loads(rp(a.shifts[0]).read_text())
        key = f"{first['b']}_vs_{first['a']}_tiles"
        fit_cmd([rp(x) for x in a.shifts], key,
                np.array([float(x) for x in a.centre.split(",")]), rp(a.out),
                [rp(x) for x in a.check])
    elif a.cmd == "rescore":
        doc = json.loads(rp(a.transform).read_text())
        T = np.asarray(doc["T_b_from_a"] if isinstance(doc, dict) else doc, float)
        rescore_cmd(a.variant, rp(a.run_dir), T, a.note or str(a.transform), a.eval_set,
                    rp(a.results))
    else:
        paired_cmd([rp(x) for x in a.arm], [rp(x) for x in a.control],
                   rp(a.json) if a.json else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
