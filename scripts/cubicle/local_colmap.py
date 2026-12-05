"""COLMAP 4.2.1 (pycolmap, CPU) on the cubicle: database from local_match.py, verification, global mapper
(GLOMAP), incremental mapper as the second try, exports, stats and a gravity check.

    ENV="uv run --no-project --python 3.10 --with pycolmap==4.2.1"
    $ENV python -I scripts/cubicle/local_colmap.py build      # database.db + geometric verification
    $ENV python -I scripts/cubicle/local_colmap.py global [--tag global]
    $ENV python -I scripts/cubicle/local_colmap.py incremental [--tag incremental]
    $ENV python -I scripts/cubicle/local_colmap.py stats      # models.json over every mapped model

Camera: ONE shared SIMPLE_RADIAL, prior f = 24 mm (35 mm equiv., on the 43.27 mm diagonal) at
1440x1920 = 24 / 43.267 * 2400 = 1331.3 px; cx, cy = 720, 960; f and k refined by BA.

Gravity check: every RealityScan XMP holds the phone's gravity vector in camera axes (x right, y down,
z forward, as COLMAP). For a correct model, R_wc * g_cam is the same world direction for every photo; the
per-photo angle to the median direction measures rotation errors (folds show up as big outliers).

Writes ~/LiteReality-scans/cubicle_photos/our_colmap/<tag>/<i>/ (BIN) and <tag>_txt/<i>/ (TXT).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import pycolmap

ROOT = Path.home() / "LiteReality-scans/cubicle_photos"
OUT = ROOT / "our_colmap"
WORK = OUT / "work"
IMGS = ROOT / "jpg_1920"
W, H = 1440, 1920
FX0 = round(24.0 / math.hypot(36.0, 24.0) * math.hypot(W, H), 1)
DB = WORK / "database.db"


def names():
    return [x for x in (WORK / "images.txt").read_text().split() if x]


def build(a):
    ns = names()
    if DB.exists():
        DB.unlink()
    ro = pycolmap.ImageReaderOptions()
    ro.camera_model = "SIMPLE_RADIAL"
    ro.camera_params = f"{FX0},{W / 2},{H / 2},0"
    pycolmap.Database.open(DB).close()  # creates the schema
    pycolmap.import_images(DB, IMGS, camera_mode=pycolmap.CameraMode.SINGLE, image_names=ns, options=ro)
    db = pycolmap.Database.open(DB)
    cams = db.read_all_cameras()
    for c in cams:
        if not c.has_prior_focal_length:
            c.has_prior_focal_length = True
            db.update_camera(c)
    print("cameras", [(c.camera_id, c.model, c.params, c.has_prior_focal_length) for c in db.read_all_cameras()])
    ids = {im.name: im.image_id for im in db.read_all_images()}
    z = np.load(WORK / "feats.npz")
    for n in ns:
        db.write_keypoints(ids[n], (z[f"kp_{n}"] + 0.5).astype(np.float32))  # COLMAP: pixel centre at +0.5
    sel = json.loads((WORK / "pairs_selected.json").read_text())
    npair = nmatch = 0
    pair_lines = []
    seen = set()
    per_file = {}
    for p in sorted(WORK.glob(f"matches_{sel['tag']}_*of*.npz")):
        m = np.load(p)
        per_file[p.name] = len(m.files)
        for key in m.files:
            if key in seen:
                continue
            seen.add(key)
            i, j = map(int, key.split("_"))
            mm = m[key].astype(np.uint32)
            db.write_matches(ids[ns[i]], ids[ns[j]], mm)
            pair_lines.append(f"{ns[i]} {ns[j]}")
            npair += 1
            nmatch += len(mm)
    db.close()
    (WORK / "pairs_matched.txt").write_text("\n".join(pair_lines) + "\n")
    print("pairs", npair, "raw matches", nmatch, flush=True)
    t = time.time()
    tv = pycolmap.TwoViewGeometryOptions()
    tv.ransac.num_threads = 1
    pycolmap.verify_matches(DB, WORK / "pairs_matched.txt", tv)
    db = pycolmap.Database.open(DB)
    id2name = {im.image_id: im.name for im in db.read_all_images()}
    pair_ids, tvgs = db.read_two_view_geometries()
    good = {}
    for pid, g in zip(pair_ids, tvgs):
        i1, i2 = pycolmap.pair_id_to_image_pair(pid)
        cfg = int(g.config)  # 0 UNDEFINED, 1 DEGENERATE, 7 WATERMARK
        ok = cfg not in (0, 1, 7) and len(g.inlier_matches) >= 15
        if ok:
            good[frozenset((id2name[i1], id2name[i2]))] = len(g.inlier_matches)
    db.close()
    calib = {frozenset((ns[i], ns[j])) for i, j in sel["calib"]}
    cal_inl = [good.get(p, 0) for p in calib]
    info = {"pairs_matched": npair, "per_file": per_file, "raw_matches": nmatch, "verified_pairs": len(good),
            "inlier_matches": int(sum(good.values())), "verify_seconds": round(time.time() - t, 1),
            "fx0": FX0, "calib_pairs": len(calib),
            "calib_verified_ge15": sum(1 for x in cal_inl if x >= 15),
            "calib_verified_ge50": sum(1 for x in cal_inl if x >= 50),
            "calib_max_inliers": max(cal_inl) if cal_inl else 0,
            "selected_verified": sum(1 for p in good if p not in calib),
            "rejected_total": sel["n_rejected"]}
    (WORK / "build.json").write_text(json.dumps(info))
    print(info)


def add_gravity(a):
    """Variant: write each photo's XMP gravity as a pose prior (rotation averaging can use it)."""
    db = pycolmap.Database.open(DB)
    db.clear_pose_priors()
    n = 0
    for im in db.read_all_images():
        x = ROOT / "raw" / (Path(im.name).stem + ".xmp")
        g = np.array([float(v) for v in re.search(r"<xcr:Gravity>([^<]+)<", x.read_text()).group(1).split()])
        if abs(g[2]) / np.linalg.norm(g) > a.max_gz:  # steep XMP gravity often contradicts the photo
            continue
        pp = pycolmap.PosePrior()
        pp.corr_data_id = im.data_id
        pp.gravity = g / np.linalg.norm(g)
        db.write_pose_prior(pp)
        n += 1
    print("gravity priors", n, db.num_pose_priors())
    db.close()


def gravity_check(rec) -> dict:
    grav = {}
    for x in (ROOT / "raw").glob("*.xmp"):
        g = re.search(r"<xcr:Gravity>([^<]+)<", x.read_text())
        grav[x.stem + ".jpg"] = np.array([float(v) for v in g.group(1).split()])
    gw = {}
    for im in rec.images.values():
        if not im.has_pose:
            continue
        r = im.cam_from_world().rotation.matrix()
        g = r.T @ grav[im.name]
        gw[im.name] = g / np.linalg.norm(g)
    if not gw:
        return {}
    v = np.array(list(gw.values()))
    med = np.median(v, 0)
    med /= np.linalg.norm(med)
    for _ in range(3):  # robust mean direction
        ang = np.degrees(np.arccos(np.clip(v @ med, -1, 1)))
        keep = ang < max(3 * np.median(ang), 2.0)
        med = v[keep].mean(0)
        med /= np.linalg.norm(med)
    ang = np.degrees(np.arccos(np.clip(v @ med, -1, 1)))
    names_ = list(gw)
    worst = sorted(zip(ang, names_), reverse=True)[:8]
    return {"down_world": med.round(5).tolist(), "median_deg": round(float(np.median(ang)), 2),
            "p90_deg": round(float(np.percentile(ang, 90)), 2), "max_deg": round(float(ang.max()), 2),
            "n_over_5deg": int((ang > 5).sum()), "worst": [(n, round(float(x), 1)) for x, n in worst]}


def summarize(rec, tag, idx, seconds=None) -> dict:
    cam = next(iter(rec.cameras.values()))
    regs = sorted(im.name for im in rec.images.values() if im.has_pose)
    ns = names()
    session2 = set(ns[ns.index("IMG_1795634658273.jpg"):]) if "IMG_1795634658273.jpg" in ns else set()
    return {"mapper": tag, "id": idx, "registered": len(regs), "of": len(ns),
            "registered_session1": sum(1 for n in regs if n not in session2),
            "registered_session2": sum(1 for n in regs if n in session2),
            "points3D": rec.num_points3D(), "observations": rec.compute_num_observations(),
            "mean_track_length": round(rec.compute_mean_track_length(), 3),
            "mean_obs_per_image": round(rec.compute_mean_observations_per_reg_image(), 1),
            "mean_reproj_px": round(rec.compute_mean_reprojection_error(), 4),
            "camera": {"model": cam.model.name, "params": [round(float(p), 4) for p in cam.params],
                       "focal_vs_prior": round(float(cam.params[0]) / FX0, 4),
                       "focal_at_4032": round(float(cam.params[0]) * 4032 / 1920, 1)},
            "gravity": gravity_check(rec), "seconds": seconds,
            "missing": sorted(set(ns) - set(regs))}


def export(recs: dict, tag: str, seconds: float):
    out = []
    for idx, rec in sorted(recs.items(), key=lambda kv: -kv[1].num_reg_images()):
        b = OUT / tag / str(idx)
        t = OUT / f"{tag}_txt" / str(idx)
        b.mkdir(parents=True, exist_ok=True)
        t.mkdir(parents=True, exist_ok=True)
        rec.write_binary(str(b))
        rec.write_text(str(t))
        s = summarize(rec, tag, idx, round(seconds, 1))
        out.append(s)
        print(json.dumps({k: v for k, v in s.items() if k != "missing"}), flush=True)
    (OUT / f"{tag}_models.json").write_text(json.dumps(out, indent=1))


def run_global(a):
    o = pycolmap.GlobalPipelineOptions()
    o.num_threads = 10
    o.mapper.bundle_adjustment.refine_focal_length = True
    o.mapper.bundle_adjustment.refine_extra_params = True
    o.min_num_matches = a.min_matches
    if a.gravity:
        o.mapper.rotation_averaging.use_gravity = True
    tmp = WORK / f"map_{a.tag}"
    tmp.mkdir(parents=True, exist_ok=True)
    t = time.time()
    recs = pycolmap.global_mapping(DB, IMGS, tmp, o)
    export(recs, a.tag, time.time() - t)


def run_incremental(a):
    o = pycolmap.IncrementalPipelineOptions()
    o.num_threads = 10
    o.ba_refine_focal_length = True
    o.ba_refine_extra_params = True
    o.min_num_matches = a.min_matches
    if a.seed >= 0:
        o.random_seed = a.seed
    tmp = WORK / f"map_{a.tag}"
    tmp.mkdir(parents=True, exist_ok=True)
    t = time.time()
    recs = pycolmap.incremental_mapping(DB, IMGS, tmp, o)
    export(recs, a.tag, time.time() - t)


def stats(a):
    for p in sorted(OUT.glob("*_models.json")):
        for m in json.loads(p.read_text()):
            print(p.name, {k: v for k, v in m.items() if k not in ("missing",)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "global", "incremental", "stats", "add_gravity"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--gravity", action="store_true")
    ap.add_argument("--min-matches", type=int, default=15, help="mappers: ignore pairs with fewer inliers")
    ap.add_argument("--seed", type=int, default=-1)
    ap.add_argument("--max-gz", type=float, default=1.01, help="add_gravity: only photos with |g_z| below this")
    a = ap.parse_args()
    a.tag = a.tag or a.cmd
    {"build": build, "global": run_global, "incremental": run_incremental, "stats": stats,
     "add_gravity": add_gravity}[a.cmd](a)


if __name__ == "__main__":
    main()
