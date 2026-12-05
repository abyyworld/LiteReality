"""Two alignments of the cubicle photos, compared on the photos both registered.

    ENV="uv run --no-project --python 3.10 --with pycolmap==4.2.1 --with numpy"
    $ENV python -I scripts/cubicle/compare_alignments.py \
        --a ours=~/LiteReality-scans/cubicle_photos/trainset/ours/metric_txt --a-width 1440 \
        --b rs=~/LiteReality-scans/cubicle_photos/trainset/rs/metric_txt --b-width 3024

Each model: registered photos, mean reprojection error (recomputed from the tracks: RealityScan's
export writes 0), points, focal in px at the 4032-px long side. Agreement: a Sim3 (Umeyama, trimmed
at 3x the median residual, 3 rounds) of B's camera centres onto A's; centre error in A's units
(metres when A is a levelled metric model) and relative to the room size (diagonal of the 2-98 %
box of A's points); per-photo rotation error after the Sim3's rotation; photos within 3 deg.
Writes results/realityscan/cubicle_train/compare_<a>_vs_<b>.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pycolmap

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "results/realityscan/cubicle_train"


def umeyama(src, dst):
    """s, R, t with dst ~= s R src + t (least squares)."""
    ms, md = src.mean(0), dst.mean(0)
    xs, xd = src - ms, dst - md
    U, S, Vt = np.linalg.svd(xd.T @ xs / len(src))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = float(np.trace(np.diag(S) @ D) / xs.var(0).sum())
    return s, R, md - s * R @ ms


def describe(rec, width: int) -> dict:
    errs, focal = [], []
    for p in rec.points3D.values():
        for el in p.track.elements:
            im = rec.images[el.image_id]
            xy = im.project_point(p.xyz)
            if xy is not None:
                errs.append(float(np.linalg.norm(np.asarray(xy) - im.points2D[el.point2D_idx].xy)))
    for c in rec.cameras.values():
        f = c.params[0] if c.model.name in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL") \
            else (c.params[0] + c.params[1]) / 2
        focal.append(f * 4032 / max(c.width, c.height))
    e = np.array(errs)
    return {"registered": sum(1 for im in rec.images.values() if im.has_pose),
            "points": rec.num_points3D(), "observations": len(e),
            "reproj_mean_px": round(float(e.mean()), 3),
            "reproj_rms_px": round(float(np.sqrt((e ** 2).mean())), 3),
            "reproj_at": f"{width}-px-wide photos",
            "cameras": len(focal), "focal_px_at_4032": round(float(np.median(focal)), 1),
            "focal_spread_px": round(float(np.ptp(focal)), 1)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="name=model_dir (the reference frame)")
    ap.add_argument("--b", required=True, help="name=model_dir")
    ap.add_argument("--a-width", type=int, required=True)
    ap.add_argument("--b-width", type=int, required=True)
    a = ap.parse_args()
    (na, pa), (nb, pb) = (x.split("=", 1) for x in (a.a, a.b))
    ra = pycolmap.Reconstruction(str(Path(pa).expanduser()))
    rb = pycolmap.Reconstruction(str(Path(pb).expanduser()))
    ia = {im.name: im for im in ra.images.values() if im.has_pose}
    ib = {im.name: im for im in rb.images.values() if im.has_pose}
    common = sorted(set(ia) & set(ib))
    A = np.array([ia[n].projection_center() for n in common])
    B = np.array([ib[n].projection_center() for n in common])
    keep = np.ones(len(common), bool)
    for _ in range(3):
        s, R, t = umeyama(B[keep], A[keep])
        res = np.linalg.norm(A - (s * B @ R.T + t), axis=1)
        keep = res < 3 * np.median(res[keep])
    rot = []
    for n in common:
        Ra = ia[n].cam_from_world().rotation.matrix()
        Rb = ib[n].cam_from_world().rotation.matrix() @ R.T     # B's camera in A's world
        rot.append(np.degrees(np.arccos(np.clip((np.trace(Ra @ Rb.T) - 1) / 2, -1, 1))))
    rot = np.array(rot)
    P = np.array([p.xyz for p in ra.points3D.values()])
    lo, hi = np.percentile(P, 2, 0), np.percentile(P, 98, 0)
    room = float(np.linalg.norm(hi - lo))
    q = lambda x: {"median": round(float(np.median(x)), 4), "p90": round(float(np.percentile(x, 90)), 4),  # noqa: E731
                   "max": round(float(x.max()), 4)}
    da, db = describe(ra, a.a_width), describe(rb, a.b_width)
    out = {"a": {"name": na, "model": pa, **da}, "b": {"name": nb, "model": pb, **db},
           "only_a": sorted(set(ia) - set(ib)), "only_b": sorted(set(ib) - set(ia)),
           "common": len(common), "sim3_inliers": int(keep.sum()),
           "sim3_scale_b_to_a": round(s, 6),
           "room_diag_a_units": round(room, 4),
           "centre_err_a_units": q(res), "centre_err_pct_of_room": q(100 * res / room),
           "rotation_err_deg": q(rot), "within_3deg": int((rot < 3).sum()),
           "focal_diff_pct_b_vs_a": round(100 * (db["focal_px_at_4032"]
                                                 / da["focal_px_at_4032"] - 1), 3)}
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"compare_{na}_vs_{nb}.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    # the photos both registered: build_trainset.py --common for both arms
    path.with_name(f"common_{na}_{nb}.txt").write_text("\n".join(common) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k not in ("only_a", "only_b")}, indent=1))
    print("only", na, len(out["only_a"]), "only", nb, len(out["only_b"]), "->", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
