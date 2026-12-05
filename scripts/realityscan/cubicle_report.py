"""RealityScan alignment of the cubicle photos -> numbers, a COLMAP folder for training, and three
views of the sparse cloud with camera frustums.

INTERNAL RESEARCH ONLY (RealityScan EULA): these poses are for a research comparison and never
feed a service path.

The run comes from `deploy/modal/realityscan/app.py::run_dir` (fetched from the Volume's
runs/<tag>: colmap.tar.gz, xmp.tar.gz, rs_log.txt, run.json). Its export is the largest component
as COLMAP text, FULL_OPENCV on the ORIGINAL photos (the recipe's calexExportUndistorted=0).
This script also writes a PINHOLE copy: the photos undistorted with OpenCV (same size,
alpha 0 crop) and the observations moved with them.

    uv run --frozen python scripts/realityscan/cubicle_report.py <run dir> \
        --images ~/LiteReality-scans/cubicle_photos/rs_input/images \
        --colmap-out ~/LiteReality-scans/cubicle_photos/rs_colmap \
        --fig-out results/realityscan/cubicle_rs

Components come from the log ("Finalizing N components", once per align and once per
mergeComponents). "Registered anywhere" counts the images RealityScan wrote an XMP pose for
(-exportXMP writes one per image in any component). The reprojection error is recomputed here by
projecting every 3D point into every image that observes it with the exported FULL_OPENCV lens.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rs_common import read_model  # noqa: E402

JPEG_QUALITY = 95


def unpack(run: Path) -> Path:
    for name in ("colmap.tar.gz", "xmp.tar.gz"):
        tgt = run / name.split(".")[0]
        if (run / name).exists() and not tgt.exists():
            with tarfile.open(run / name) as tf:
                tf.extractall(run, filter="data")
    sp = next((p.parent for p in run.rglob("images.txt")), None)
    if sp is None:
        raise SystemExit(f"{run}: no images.txt (RealityScan exported nothing)")
    return sp


def posed_xmp(run: Path) -> list[str]:
    """Images RealityScan wrote a pose for (any component)."""
    return sorted(p.stem for p in (run / "xmp").glob("*.xmp")
                  if "<xcr:Rotation>" in p.read_text(errors="replace"))


def reprojection(imgs, cams, pts, cv2) -> dict:
    """Pixel error of every observation (COLMAP pixel convention on both sides)."""
    xyz_of = dict(zip(pts["id"].tolist(), pts["xyz"]))
    errs = []
    for im in imgs.values():
        keep = im.point_ids >= 0
        if not keep.any():
            continue
        X = np.array([xyz_of[i] for i in im.point_ids[keep] if i in xyz_of])
        xy = im.xy[keep][[i in xyz_of for i in im.point_ids[keep]]]
        if not len(X):
            continue
        cam = cams[im.camera_id]
        Rw2c = im.R.T
        rvec, _ = cv2.Rodrigues(Rw2c)
        tvec = -Rw2c @ im.C
        proj, _ = cv2.projectPoints(X.reshape(-1, 1, 3), rvec, tvec, cam.K, cam.dist)
        errs.append(np.linalg.norm(proj.reshape(-1, 2) - xy, axis=1))
    e = np.concatenate(errs) if errs else np.zeros(1)
    return {"observations": int(len(e)), "mean_px": round(float(e.mean()), 3),
            "median_px": round(float(np.median(e)), 3),
            "rms_px": round(float(np.sqrt((e ** 2).mean())), 3),
            "p95_px": round(float(np.percentile(e, 95)), 3)}


def world_up(imgs) -> np.ndarray:
    """The photos are upright (portrait, gravity down the image): the mean image-up direction."""
    ups = np.array([im.R @ np.array([0.0, -1.0, 0.0]) for im in imgs.values()])
    u = ups.mean(0)
    return u / np.linalg.norm(u)


def view_basis(up: np.ndarray, azim_deg: float, elev_deg: float) -> np.ndarray:
    """Rows: screen right, screen up, toward the viewer (orthographic)."""
    a = np.array([1.0, 0.0, 0.0]) if abs(up[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = a - up * (a @ up)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    az, el = np.radians(azim_deg), np.radians(elev_deg)
    horiz = np.cos(az) * e1 + np.sin(az) * e2          # horizontal direction to the viewer
    back = np.cos(el) * horiz + np.sin(el) * up         # toward the viewer
    right = np.cross(up, back)
    if np.linalg.norm(right) < 1e-6:                    # straight down: pick e1 as screen right
        right = e1
    right /= np.linalg.norm(right)
    sup = np.cross(back, right)
    return np.stack([right, sup, back])


def frustum_lines(im, cam, size: float) -> list[np.ndarray]:
    K = cam.K
    w, h = cam.w, cam.h
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], float)
    rays = np.c_[(corners[:, 0] - K[0, 2]) / K[0, 0], (corners[:, 1] - K[1, 2]) / K[1, 1],
                 np.ones(4)]
    P = (im.R @ (rays * size).T).T + im.C
    lines = [np.stack([im.C, p]) for p in P]
    lines += [np.stack([P[i], P[(i + 1) % 4]]) for i in range(4)]
    top = (P[0] + P[1]) / 2                             # image top edge: mark it
    lines.append(np.stack([top, top - (im.R @ np.array([0, 1.0, 0])) * size * 0.25]))
    return lines


def figures(imgs, cams, pts, out: Path, title: str) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    out.mkdir(parents=True, exist_ok=True)
    X = pts["xyz"]
    rgb = pts["rgb"].astype(float) / 255
    centres = np.array([im.C for im in imgs.values()])
    lo, hi = np.percentile(X, 1, axis=0), np.percentile(X, 99, axis=0)
    keep = np.all((X >= lo - 0.1 * (hi - lo)) & (X <= hi + 0.1 * (hi - lo)), axis=1)
    X, rgb = X[keep], rgb[keep]
    up = world_up(imgs)
    extent = float(np.linalg.norm(hi - lo))
    size = 0.035 * extent
    views = [("top", 0.0, 89.9), ("oblique_a", 35.0, 35.0), ("oblique_b", 215.0, 35.0)]
    paths = []
    for name, az, el in views:
        B = view_basis(up, az, el)
        p = X @ B.T
        order = np.argsort(p[:, 2])                     # far first
        fig, ax = plt.subplots(figsize=(9, 9), dpi=150)
        ax.set_facecolor("#f4f4f2")
        ax.scatter(p[order, 0], p[order, 1], c=rgb[order], s=0.6, linewidths=0, alpha=0.9)
        segs = []
        for im in imgs.values():
            segs += [(L @ B.T)[:, :2] for L in frustum_lines(im, cams[im.camera_id], size)]
        ax.add_collection(LineCollection(segs, colors="#d0342c", linewidths=0.5, alpha=0.8))
        c = centres @ B.T
        ax.plot(c[:, 0], c[:, 1], "-", color="#2060c0", lw=0.4, alpha=0.5)
        ax.set_aspect("equal")
        allp = np.r_[p[:, :2], c[:, :2]]
        lo2, hi2 = np.percentile(allp, 0.5, axis=0), np.percentile(allp, 99.5, axis=0)
        pad = 0.08 * (hi2 - lo2).max()
        ax.set_xlim(lo2[0] - pad, hi2[0] + pad)
        ax.set_ylim(lo2[1] - pad, hi2[1] + pad)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"{title}: {name.replace('_', ' ')} ({len(imgs)} cameras, "
                     f"{len(pts['xyz']):,} points)", fontsize=10)
        f = out / f"sparse_{name}.png"
        fig.savefig(f, bbox_inches="tight")
        plt.close(fig)
        paths.append(str(f))
    return paths


def write_colmap(sp: Path, images: Path, out: Path, names: list[str]) -> None:
    """out/sparse/0/*.txt as exported (FULL_OPENCV) + out/images/ (hard links to the photos)."""
    (out / "sparse" / "0").mkdir(parents=True, exist_ok=True)
    for f in ("cameras.txt", "images.txt", "points3D.txt"):
        shutil.copy2(sp / f, out / "sparse" / "0" / f)
    (out / "images").mkdir(exist_ok=True)
    for n in names:
        dst = out / "images" / n
        if not dst.exists():
            try:
                os.link(images / n, dst)
            except OSError:
                shutil.copy2(images / n, dst)


def undistort(sp: Path, images: Path, out: Path, imgs, cams, cv2) -> dict:
    """out/undistorted/{images/*.jpg, sparse/0/*.txt}: PINHOLE, same size, alpha 0 crop."""
    from PIL import Image as PImage
    d = out / "undistorted"
    (d / "sparse" / "0").mkdir(parents=True, exist_ok=True)
    (d / "images").mkdir(exist_ok=True)
    maps, newK = {}, {}
    for cid, cam in cams.items():
        key = (cam.w, cam.h, tuple(np.round(cam.params, 9)))
        if key not in maps:
            K = cam.K.copy()
            K[0, 2] -= 0.5                              # COLMAP -> OpenCV pixel centres
            K[1, 2] -= 0.5
            nK, _ = cv2.getOptimalNewCameraMatrix(K, cam.dist, (cam.w, cam.h), 0.0)
            mx, my = cv2.initUndistortRectifyMap(K, cam.dist, None, nK, (cam.w, cam.h),
                                                 cv2.CV_32FC1)
            maps[key] = (mx, my, nK, K)
        newK[cid] = maps[key]
    lines = ["# Camera list with one line of data per camera:",
             "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]",
             f"# Number of cameras: {len(cams)}"]
    for cid, cam in sorted(cams.items()):
        nK = newK[cid][2]
        lines.append(f"{cid} PINHOLE {cam.w} {cam.h} {nK[0, 0]!r} {nK[1, 1]!r} "
                     f"{nK[0, 2] + 0.5!r} {nK[1, 2] + 0.5!r}")
    (d / "sparse" / "0" / "cameras.txt").write_text("\n".join(lines) + "\n")
    shutil.copy2(sp / "points3D.txt", d / "sparse" / "0" / "points3D.txt")
    # images.txt: same poses, observations moved into the undistorted photo.
    src = (sp / "images.txt").read_text().splitlines()
    head = [ln for ln in src if ln.startswith("#")]
    body = [ln for ln in src if not ln.startswith("#")]
    outl = list(head)
    for h, obs in zip(body[0::2], body[1::2]):
        p = h.split()
        if len(p) < 10:
            continue
        cid = int(p[8])
        mx, my, nK, K = newK[cid]
        o = np.array(obs.split(), float).reshape(-1, 3) if obs.strip() else np.zeros((0, 3))
        if len(o):
            xy = cv2.undistortPoints((o[:, :2] - 0.5).reshape(-1, 1, 2), K, cams[cid].dist,
                                     P=nK).reshape(-1, 2) + 0.5
            obs = " ".join(f"{x:.4f} {y:.4f} {int(i)}" for (x, y), i in zip(xy, o[:, 2]))
        outl += [h, obs]
        rgb = np.asarray(PImage.open(images / p[9]).convert("RGB"))
        und = cv2.remap(rgb, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        PImage.fromarray(und).save(d / "images" / p[9], quality=JPEG_QUALITY)
    (d / "sparse" / "0" / "images.txt").write_text("\n".join(outl) + "\n")
    k0 = next(iter(newK.values()))[2]
    return {"dir": str(d), "model": "PINHOLE", "fx": round(float(k0[0, 0]), 2),
            "fy": round(float(k0[1, 1]), 2), "cx": round(float(k0[0, 2] + 0.5), 2),
            "cy": round(float(k0[1, 2] + 0.5), 2), "unique_lenses": len(maps)}


def main() -> None:
    import cv2

    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--colmap-out", type=Path)
    ap.add_argument("--fig-out", type=Path)
    ap.add_argument("--no-undistort", action="store_true")
    ap.add_argument("--title", default="RealityScan 2.2, cubicle")
    a = ap.parse_args()
    run, images = a.run.expanduser(), a.images.expanduser()
    sp = unpack(run)
    imgs, cams, pts = read_model(sp)
    inputs = sorted(p.name for p in images.glob("*.jpg"))
    meta = json.loads((run / "run.json").read_text()) if (run / "run.json").exists() else {}
    log = (run / "rs_log.txt").read_text(errors="replace") if (run / "rs_log.txt").exists() else ""
    feats = [int(v) for v in re.findall(r"Detected (\d+) features in image", log)]
    posed = posed_xmp(run) if (run / "xmp").exists() else []
    lens = Counter((c.model, tuple(np.round(c.params, 4))) for c in cams.values())
    (model, params), n_main = lens.most_common(1)[0]
    w, h = next(iter(cams.values())).w, next(iter(cams.values())).h
    err_col = pts["err"]
    track = np.array([len(t) for t in pts["track"]])
    rep = {
        "run": str(run), "tag": meta.get("tag"),
        "input_images": len(inputs),
        "components_log": [int(v) for v in re.findall(r"Finalizing (\d+) components", log)],
        "registered_anywhere_xmp": len(posed),
        "registered_largest": len(imgs),
        "largest_share": round(len(imgs) / max(len(inputs), 1), 4),
        "not_in_largest": sorted(set(inputs) - set(imgs)),
        "points3D": int(len(pts["xyz"])),
        "track_length": {"mean": round(float(track.mean()), 2), "median": float(np.median(track))},
        "reprojection_recomputed": reprojection(imgs, cams, pts, cv2),
        "reprojection_points3D_error_col": {"mean": round(float(err_col.mean()), 3),
                                            "median": round(float(np.median(err_col)), 3)},
        "lens": {"model": model, "w": w, "h": h, "params": list(params),
                 "fx": params[0], "fy": params[1],
                 "focal35_equiv_rs_convention": round(params[0] * 36 / max(w, h), 3),
                 "cameras_with_this_lens": n_main, "distinct_lenses": len(lens)},
        "features_per_image": ({"median": float(np.median(feats)), "min": int(min(feats)),
                                "max": int(max(feats)), "n": len(feats)} if feats else None),
        "reconstruction_s": [float(v) for v in
                             re.findall(r"Reconstruction completed in ([\d.]+) seconds", log)],
        "seconds": meta.get("seconds"), "copy_s": meta.get("copy_s"),
        "settings": {k: meta.get(k) for k in ("focal35", "distortion_model", "extra", "post")},
    }
    if a.colmap_out:
        out = a.colmap_out.expanduser()
        write_colmap(sp, images, out, inputs)
        rep["colmap_out"] = str(out)
        if not a.no_undistort:
            rep["undistorted"] = undistort(sp, images, out, imgs, cams, cv2)
        (out / "report.json").write_text(json.dumps(rep, indent=1))
    if a.fig_out:
        rep["figures"] = figures(imgs, cams, pts, a.fig_out, a.title)
        (a.fig_out / "report.json").write_text(json.dumps(rep, indent=1))
    (run / "report.json").write_text(json.dumps(rep, indent=1))
    show = {k: v for k, v in rep.items() if k != "not_in_largest"}
    print(json.dumps(show, indent=1))
    print("not in largest:", len(rep["not_in_largest"]), rep["not_in_largest"][:40])


if __name__ == "__main__":
    main()
