"""One cubicle alignment -> a gsplat training set in the layout our Modal trainer reads
(scripts/quality/train_arms.py: dataset.tar = images/ + sparse/0/{cameras,images,points3D}.bin,
options.json), levelled with the photos' XMP gravity and set to metres. The same code and settings
serve every alignment arm (ours: COLMAP ALIKED+LightGlue; rs: RealityScan, when it exists).

    ENV="uv run --no-project --python 3.10 --with pycolmap==4.2.1 --with numpy \
         --with opencv-python-headless --with matplotlib"
    $ENV python -I scripts/cubicle/build_trainset.py --arm ours \
        --model ~/LiteReality-scans/cubicle_photos/our_colmap/sparse/0 --model-width 1440

Steps (identical for every arm):
 1. Photos: the arm's registered photos minus the excluded ones (2 hand + 2 badly blurred,
    EXCLUDE below), optionally intersected with --common (the other arm's registered set) so both
    arms train and score on the same photos.
 2. Level: each photo's XMP gravity (camera axes x right, y down, z ahead) taken to the world by
    the arm's own rotation; "down" = robust mean (3 deg inlier loop) over the LEVEL shots
    (|g_cam z| < 0.35: steep shots' XMP gravity disagrees with the photo by up to 70 deg, see
    results/realityscan/cubicle_ours/summary.json). Consistency is reported over every photo.
 3. Yaw: walls on the x / y axes (the yaw in [0, 90) deg minimising the entropy of the x and y
    histograms of the points between floor and ceiling).
 4. Floor and metres: a plane fitted to the floor points (z = 0 there at the origin); scale =
    mean of two references measured as heights above that plane, in boxes given in the levelled
    frame (FloorDeskDoor below): desk top 0.735 m (standard 0.72-0.75) and door leaf 2.05 m
    (task's 2.0-2.1; 8 mm undercut added). Both, their spread and the camera height are reported.
 5. Images: undistorted to one PINHOLE camera at 1080 x 1440 (1440 long side), from the
    full-resolution JPEGs (remap at full resolution, then area-downsampled), centred principal
    point, focal zoomed just enough that no output pixel falls outside the photo.
 6. Seeds: the arm's own sparse points, kept if seen by >= 2 TRAINING photos with mean
    reprojection error <= 2 px and within 15 m of the camera centroid; colours re-sampled from
    the training photos only. Held-out photos (every 8th by name, gsplat's test_every 8) are
    listed with no points, as litereality_agent.models.splat.dataset does.

Writes ~/LiteReality-scans/quality/data/cubicle_<arm>/{dataset.tar, options.json,
bundle/report.json}, the levelled metric model (all photos) as TXT beside the work images in
~/LiteReality-scans/cubicle_photos/trainset/<arm>/, and figures to
results/realityscan/cubicle_train/<arm>_*.png.
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import re
import struct
import tarfile
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", message=".*encountered in matmul")  # macOS Accelerate noise

HOME = Path.home()
ROOT = HOME / "LiteReality-scans/cubicle_photos"
RAW = ROOT / "raw"
FULL = ROOT / "jpg_full"
OUT_DATA = HOME / "LiteReality-scans/quality/data"
REPO = Path(__file__).resolve().parents[2]
FIGS = REPO / "results/realityscan/cubicle_train"

EXCLUDE = {  # identical for every arm
    "IMG_1795621048824.jpg": "hand in frame",
    "IMG_1795634680121.jpg": "hand in frame",
    "IMG_1795634696001.jpg": "severe motion blur",
    "IMG_1795634702121.jpg": "severe motion blur",
}
OUT_W, OUT_H = 1080, 1440
TEST_EVERY = 8
JPEG_QUALITY = 95
LEVEL_GZ = 0.35
DESK_M, DOOR_LEAF_M, UNDERCUT_M = 0.735, 2.05, 0.008
SEED_MIN_TRAIN_OBS, SEED_MAX_ERR_PX, SEED_MAX_DIST_M = 2, 2.0, 15.0

# Reference boxes in the arm's levelled + yawed frame, model units, BEFORE the floor shift and
# scale (x0, x1, y0, y1, z0, z1). Found for "ours" by projecting the points into the photos
# (door: IMG_1795634677606, leaf top edge under the frame head; desk: IMG_1795621172124,
# keyboard / cables / monitor foot lying on the desk). Another arm's boxes are these mapped
# through its Sim3 to ours on the common photos (--boxes-from).
BOXES_OURS = {
    "floor": (-7.0, 8.0, -3.0, 3.2, -4.9, -4.6),
    "desk": (-7.0, 8.0, -6.0, -2.4, -2.25, -1.70),
    "leaf_top": (-4.4, -1.1, 2.7, 3.3, 2.80, 2.895),
    "door_floor": (-4.4, -1.1, 1.5, 3.0, -4.9, -4.5),
}


# ---- model I/O --------------------------------------------------------------------------------

def load_model(path: Path):
    import pycolmap

    rec = pycolmap.Reconstruction(str(path))
    cams = {cid: c for cid, c in rec.cameras.items()}
    imgs = {}
    for im in rec.images.values():
        if not im.has_pose:
            continue
        T = im.cam_from_world()
        obs = [(i, p.xy.copy(), p.point3D_id) for i, p in enumerate(im.points2D) if p.has_point3D()]
        imgs[im.name] = {"R": T.rotation.matrix(), "t": np.asarray(T.translation, float),
                         "camera_id": im.camera_id, "obs": obs}
    pts = {pid: {"xyz": np.asarray(p.xyz, float), "err": float(p.error),
                 "track": [(e.image_id, e.point2D_idx) for e in p.track.elements]}
           for pid, p in rec.points3D.items()}
    id2name = {im.image_id: im.name for im in rec.images.values()}
    return rec, cams, imgs, pts, id2name


def reproj_errors(rec, pts):
    """Mean reprojection error per point, recomputed (RealityScan's export writes 0)."""
    out = {}
    for pid, p in pts.items():
        e = []
        for iid, k in p["track"]:
            im = rec.images[iid]
            xy = im.project_point(p["xyz"]) if hasattr(im, "project_point") else None
            if xy is not None:
                e.append(np.linalg.norm(np.asarray(xy) - im.points2D[k].xy))
        out[pid] = float(np.mean(e)) if e else np.inf
    return out


# ---- levelling -----------------------------------------------------------------------------

def xmp_gravity(name: str) -> np.ndarray:
    t = (RAW / (Path(name).stem + ".xmp")).read_text()
    g = np.array([float(v) for v in re.search(r"<xcr:Gravity>([^<]+)<", t).group(1).split()])
    return g / np.linalg.norm(g)


def robust_dir(v: np.ndarray, thr: float = 3.0) -> np.ndarray:
    d = np.median(v, 0)
    d /= np.linalg.norm(d)
    for _ in range(10):
        a = np.degrees(np.arccos(np.clip(v @ d, -1, 1)))
        d = v[a < thr].mean(0)
        d /= np.linalg.norm(d)
    return d


def ang_stats(a: np.ndarray) -> dict:
    return {"n": int(len(a)), "median_deg": round(float(np.median(a)), 2),
            "p90_deg": round(float(np.percentile(a, 90)), 2), "max_deg": round(float(a.max()), 2),
            "n_over_5deg": int((a > 5).sum())}


def gravity_level(imgs: dict) -> tuple[np.ndarray, dict]:
    names = sorted(imgs)
    gc = np.array([xmp_gravity(n) for n in names])
    gw = np.array([imgs[n]["R"].T @ g for n, g in zip(names, gc)])
    level = np.abs(gc[:, 2]) < LEVEL_GZ
    down = robust_dir(gw[level])
    down_all = robust_dir(gw)
    a = np.degrees(np.arccos(np.clip(gw @ down, -1, 1)))
    rep = {"rule": f"robust mean (3 deg inlier loop) of R_wc g_cam over level shots |g_z|<{LEVEL_GZ}",
           "down_model": down.round(6).tolist(), "level_shots": int(level.sum()),
           "level_shot_inliers_3deg": int((a[level] < 3).sum()),
           "agree_level": ang_stats(a[level]), "agree_steep": ang_stats(a[~level]),
           "agree_all": ang_stats(a),
           "all_photo_mean_vs_level_mean_deg": round(float(np.degrees(np.arccos(
               np.clip(down @ down_all, -1, 1)))), 3)}
    z = -down
    x = np.cross([0.0, 1.0, 0.0], z)      # the yaw search below fixes the heading anyway
    if np.linalg.norm(x) < 1e-3:
        x = np.cross([1.0, 0.0, 0.0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z]), rep


def manhattan_yaw(P: np.ndarray, zlo: float, zhi: float) -> float:
    m = (P[:, 2] > zlo) & (P[:, 2] < zhi)
    best = (np.inf, 0.0)
    c0 = np.median(P[m, :2], 0)
    span = np.percentile(np.linalg.norm(P[m, :2] - c0, axis=1), 99)
    # bins of 1/200 of the room's height (~1.3 cm): fine enough to see one wall as one bin
    bins = np.arange(-span, span, (zhi - zlo) / 160)
    for yaw in np.arange(0, 90, 0.25):
        t = np.radians(yaw)
        xy = (P[m, :2] - c0) @ np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]).T
        e = 0.0
        for k in range(2):
            c, _ = np.histogram(xy[:, k], bins)
            p = c[c > 0] / c.sum()
            e -= float((p * np.log(p)).sum())
        if e < best[0]:
            best = (e, float(yaw))
    return best[1]


def rotz(deg: float) -> np.ndarray:
    t = np.radians(deg)
    return np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1.0]])


def in_box(P, b):
    return ((P[:, 0] > b[0]) & (P[:, 0] < b[1]) & (P[:, 1] > b[2]) & (P[:, 1] < b[3])
            & (P[:, 2] > b[4]) & (P[:, 2] < b[5]))


def fit_floor(P: np.ndarray) -> np.ndarray:
    """z = a x + b y + c, iteratively trimmed (3 sigma)."""
    keep = np.ones(len(P), bool)
    for _ in range(5):
        A = np.c_[P[keep, 0], P[keep, 1], np.ones(keep.sum())]
        co, *_ = np.linalg.lstsq(A, P[keep, 2], rcond=None)
        r = P[:, 2] - (np.c_[P[:, 0], P[:, 1], np.ones(len(P))] @ co)
        keep = np.abs(r) < 3 * np.std(r[keep])
    return co


def height_above(P, co):
    n = np.array([-co[0], -co[1], 1.0])
    return (P[:, 2] - (co[0] * P[:, 0] + co[1] * P[:, 1] + co[2])) / np.linalg.norm(n)


def umeyama(src: np.ndarray, dst: np.ndarray):
    """s, R, t with dst ~= s R src + t (least squares)."""
    ms, md = src.mean(0), dst.mean(0)
    xs, xd = src - ms, dst - md
    U, S, Vt = np.linalg.svd(xd.T @ xs / len(src))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = float(np.trace(np.diag(S) @ D) / xs.var(0).sum())
    return s, R, md - s * R @ ms


def mapped_boxes(ref_arm: str, imgs: dict, R2: np.ndarray):
    """BOXES_OURS (in the reference arm's levelled frame, its units) carried into this arm's
    levelled frame: a Sim3 of the camera centres on the common photos (trimmed at 3x the median
    residual), each box's 8 corners mapped, their axis-aligned bounds kept."""
    rep = json.loads((ROOT / "trainset" / ref_arm / "report.json").read_text())
    _, _, ref_imgs, _, _ = load_model(Path(rep["model"]).expanduser())
    Rr = np.array(rep["transform"]["R"])
    names = sorted(set(ref_imgs) & set(imgs))
    src = np.array([Rr @ (-ref_imgs[n]["R"].T @ ref_imgs[n]["t"]) for n in names])
    dst = np.array([R2 @ (-imgs[n]["R"].T @ imgs[n]["t"]) for n in names])
    keep = np.ones(len(names), bool)
    for _ in range(3):
        s, R, t = umeyama(src[keep], dst[keep])
        res = np.linalg.norm(dst - (s * src @ R.T + t), axis=1)
        keep = res < max(3 * np.median(res[keep]), 1e-9)
    out = {}
    for k, b in BOXES_OURS.items():
        c = np.array([[x, y, z] for x in b[:2] for y in b[2:4] for z in b[4:]])
        m = s * c @ R.T + t
        lo, hi = m.min(0), m.max(0)
        out[k] = (lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])
    yaw_resid = float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
    tilt = float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))
    info = {"ref_arm": ref_arm, "common": len(names), "inliers": int(keep.sum()),
            "scale_this_per_ref": s, "yaw_deg": round(yaw_resid, 3), "tilt_deg": round(tilt, 3),
            "median_residual_this_units": float(np.median(res[keep]))}
    print(f"boxes mapped from {ref_arm}: {info}", flush=True)
    return out, info


# ---- images --------------------------------------------------------------------------------

def undistort_maps(cam, model_w: int, src_w: int, src_h: int):
    """Maps from the full-res photo to an intermediate PINHOLE image at the source resolution
    (same aspect as OUT), and the PINHOLE intrinsics at OUT_W x OUT_H. Centred principal point;
    the focal is zoomed until every border pixel samples inside the photo."""
    import cv2

    s_src = src_w / model_w                       # model px -> source px
    k_int = src_w / OUT_W                         # output px -> intermediate px
    W, H = OUT_W * k_int, OUT_H * k_int
    assert abs(W - src_w) < 1e-6 and abs(H - src_h) < 1e-6, "aspect mismatch"
    p = cam.params
    f0 = (p[0] if len(p) in (3, 4) else (p[0] + p[1]) / 2) * OUT_W / cam.width

    def src_coords(f_out, u, v):
        x = ((u + 0.5) - OUT_W / 2) / f_out
        y = ((v + 0.5) - OUT_H / 2) / f_out
        img = cam.img_from_cam(np.c_[x, y, np.ones_like(x)], check_cheirality=False)
        return img * s_src                         # colmap coords at source res

    bu = np.r_[np.arange(OUT_W), np.arange(OUT_W), np.zeros(OUT_H), np.full(OUT_H, OUT_W - 1)]
    bv = np.r_[np.zeros(OUT_W), np.full(OUT_W, OUT_H - 1), np.arange(OUT_H), np.arange(OUT_H)]
    lo, hi = 0.9, 1.2
    for _ in range(40):                            # smallest zoom with all borders valid
        z = (lo + hi) / 2
        s = src_coords(f0 * z, bu, bv)
        ok = (s[:, 0] >= 0.5) & (s[:, 0] <= src_w - 0.5) & (s[:, 1] >= 0.5) & (s[:, 1] <= src_h - 0.5)
        lo, hi = (lo, z) if ok.all() else (z, hi)
    zoom = hi
    f_out = f0 * zoom
    uu, vv = np.meshgrid(np.arange(int(W)), np.arange(int(H)))
    s = src_coords(f_out, (uu.ravel() + 0.5) / k_int - 0.5, (vv.ravel() + 0.5) / k_int - 0.5)
    mapx = (s[:, 0] - 0.5).reshape(int(H), int(W)).astype(np.float32)
    mapy = (s[:, 1] - 0.5).reshape(int(H), int(W)).astype(np.float32)
    mapx, mapy = cv2.convertMaps(mapx, mapy, cv2.CV_16SC2)
    return (mapx, mapy), (f_out, f_out, OUT_W / 2, OUT_H / 2), zoom


def undistort(path: Path, maps) -> np.ndarray:
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    und = cv2.remap(img, maps[0], maps[1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    return cv2.resize(und, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)


# ---- COLMAP binary (the classic format the trainer's pycolmap fork reads) -------------------

def quat_wxyz(R):
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2
    y = np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2
    z = np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2
    x = np.copysign(x, R[2, 1] - R[1, 2])
    y = np.copysign(y, R[0, 2] - R[2, 0])
    z = np.copysign(z, R[1, 0] - R[0, 1])
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


def write_bin(files: dict, Ks: dict, poses: dict, obs: dict, points: dict):
    """Ks: camera_id -> PINHOLE (fx, fy, cx, cy) at OUT_W x OUT_H; poses: name -> (image_id, R,
    t, camera_id); obs: name -> [(xy, pid)]; points: pid -> (xyz, rgb, err, [(image_id, idx)])."""
    files["sparse/0/cameras.bin"] = struct.pack("<Q", len(Ks)) + b"".join(
        struct.pack("<iiQQdddd", int(cid), 1, OUT_W, OUT_H, *K) for cid, K in sorted(Ks.items()))
    out = [struct.pack("<Q", len(poses))]
    for name, (iid, R, t, cid) in sorted(poses.items(), key=lambda kv: kv[1][0]):
        o = obs.get(name, [])
        b = struct.pack("<i4d3di", iid, *quat_wxyz(R), *t, int(cid)) + name.encode() + b"\0"
        b += struct.pack("<Q", len(o))
        if o:
            arr = np.zeros(len(o), dtype=[("x", "<f8"), ("y", "<f8"), ("id", "<i8")])
            arr["x"] = [p[0][0] for p in o]
            arr["y"] = [p[0][1] for p in o]
            arr["id"] = [p[1] for p in o]
            b += arr.tobytes()
        out.append(b)
    files["sparse/0/images.bin"] = b"".join(out)
    out = [struct.pack("<Q", len(points))]
    for pid, (xyz, rgb, err, track) in sorted(points.items()):
        b = struct.pack("<Q3d3Bd", pid, *xyz, *rgb, err) + struct.pack("<Q", len(track))
        b += np.array(track, dtype="<i4").tobytes()
        out.append(b)
    files["sparse/0/points3D.bin"] = b"".join(out)


def tar_gz(files: dict) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name, data in sorted(files.items()):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mtime = 0
            tf.addfile(info, io.BytesIO(data))
    return gzip.compress(buf.getvalue(), compresslevel=1, mtime=0)


# ---- main ----------------------------------------------------------------------------------

def main() -> int:
    import cv2

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arm", required=True)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--model-width", type=int, required=True, help="photo width the model's "
                    "cameras refer to (ours 1440, RealityScan 3024)")
    ap.add_argument("--common", type=Path, default=None, help="text file: photo names both arms "
                    "registered (train on these only)")
    ap.add_argument("--boxes-from", default=None, metavar="ARM", help="map the reference boxes "
                    "from that already-built arm (normally ours) by a Sim3 fit of the two "
                    "levelled frames' camera centres on the common photos (default: the boxes "
                    "are BOXES_OURS, i.e. this is ours)")
    a = ap.parse_args()
    t0 = time.time()
    work = ROOT / "trainset" / a.arm
    out = OUT_DATA / f"cubicle_{a.arm}"
    for d in (work / "images", out / "bundle", FIGS):
        d.mkdir(parents=True, exist_ok=True)

    rec, cams, imgs, pts, id2name = load_model(a.model.expanduser())
    registered = sorted(imgs)
    excluded = {n: EXCLUDE[n] for n in registered if n in EXCLUDE}
    keep = [n for n in registered if n not in EXCLUDE]
    common = None
    if a.common:
        common = {l.strip() for l in a.common.read_text().split() if l.strip()}
        keep = [n for n in keep if n in common]
    keep = sorted(keep)
    held = {n for i, n in enumerate(keep) if i % TEST_EVERY == 0}
    train = [n for n in keep if n not in held]

    # 2-3: level and yaw (all registered photos vote; the transform is the model's)
    R1, grav = gravity_level(imgs)
    P_ids = np.array(sorted(pts))
    P = np.array([pts[i]["xyz"] for i in P_ids])
    errs = np.array([pts[i]["err"] for i in P_ids])
    if not np.isfinite(errs).all() or errs.max() == 0:
        e = reproj_errors(rec, pts)
        errs = np.array([e[i] for i in P_ids])
    tl = np.array([len(pts[i]["track"]) for i in P_ids])
    good = (errs < 2) & (tl >= 3)
    P1 = P @ R1.T
    zc = np.percentile(P1[good, 2], [2, 98])
    yaw = manhattan_yaw(P1[good], zc[0] + 0.1 * (zc[1] - zc[0]), zc[1] - 0.1 * (zc[1] - zc[0]))
    R2 = rotz(yaw) @ R1
    Q = P @ R2.T

    # 4: floor plane and metres
    box_map = None
    boxes = BOXES_OURS
    if a.boxes_from:
        boxes, box_map = mapped_boxes(a.boxes_from, imgs, R2)
    counts ={k: int((good & in_box(Q, b)).sum()) for k, b in boxes.items()}
    print(f"yaw {yaw:.2f} deg; reference box points {counts}", flush=True)
    if min(counts.values()) < 30:
        raise SystemExit("a reference box is (nearly) empty: wrong frame for these boxes")
    fl = good & in_box(Q, boxes["floor"])
    co = fit_floor(Q[fl])
    tilt = float(np.degrees(np.arctan(np.hypot(co[0], co[1]))))
    desk_h = height_above(Q[good & in_box(Q, boxes["desk"])], co)
    desk_u = float(np.percentile(desk_h, 5))
    dfl = good & in_box(Q, boxes["door_floor"])
    co_door = fit_floor(Q[dfl]) if dfl.sum() > 50 else co
    leaf_h = height_above(Q[good & in_box(Q, boxes["leaf_top"])], co_door)
    leaf_u = float(np.median(leaf_h))
    s_desk = DESK_M / desk_u
    s_door = (DOOR_LEAF_M + UNDERCUT_M) / leaf_u
    scale = (s_desk + s_door) / 2
    C = np.array([-imgs[n]["R"].T @ imgs[n]["t"] for n in registered])
    Cq = C @ R2.T
    cxy = np.median(Cq[:, :2], 0)
    floor_z = co[0] * cxy[0] + co[1] * cxy[1] + co[2]
    origin = np.array([cxy[0], cxy[1], floor_z])
    # world_metric = scale * (R2 @ x - origin)
    Rw, tw = scale * R2, -scale * origin
    cam_h = (Cq[:, 2] - (co[0] * Cq[:, 0] + co[1] * Cq[:, 1] + co[2])) * scale
    metric = {"scale_m_per_unit": round(scale, 6), "s_desk": round(s_desk, 6),
              "s_door": round(s_door, 6),
              "desk_vs_door_spread_pct": round(100 * (s_desk - s_door) / scale, 2),
              "desk_top_units": round(desk_u, 4), "desk_top_rule": "5th percentile of the heights "
              "above the floor plane of points on objects lying on the desks (keyboards, cables, "
              "monitor feet; the white desk top itself has no features)",
              "desk_assumed_m": DESK_M,
              "desk_m_at_final_scale": round(desk_u * scale, 4),
              "door_leaf_top_units": round(leaf_u, 4),
              "door_rule": "median height of the leaf's top edge (under the frame head) above "
                           "the floor plane near the door, + 8 mm undercut",
              "door_leaf_assumed_m": DOOR_LEAF_M,
              "door_leaf_m_at_final_scale": round(leaf_u * scale - UNDERCUT_M, 4),
              "n_points": {"floor": int(fl.sum()), "desk": int(len(desk_h)),
                           "leaf_top": int(len(leaf_h)), "door_floor": int(dfl.sum())},
              "floor_plane_tilt_vs_gravity_deg": round(tilt, 3),
              "camera_height_m": {"p5": round(float(np.percentile(cam_h, 5)), 3),
                                  "median": round(float(np.median(cam_h)), 3),
                                  "p95": round(float(np.percentile(cam_h, 95)), 3)},
              "ceiling_m_p99_of_points": round(float(np.percentile(
                  height_above(Q[good], co), 99.5) * scale), 3)}

    # 5: images
    # one output PINHOLE camera per input camera (ours: one shared; RealityScan: one a photo)
    cids = sorted({imgs[n]["camera_id"] for n in keep})
    src0 = cv2.imread(str(FULL / keep[0]))
    sh, sw = src0.shape[:2]
    Ks, zooms, cur = {}, {}, {}

    def maps_for(cid):
        if cur.get("cid") != cid:            # per-photo cameras: one map pair in memory at a time
            cur["cid"] = cid
            cur["maps"], Ks[cid], zooms[cid] = undistort_maps(cams[cid], a.model_width, sw, sh)
        return cur["maps"]

    maps_for(cids[0])
    K = Ks[cids[0]]
    zoom = zooms[cids[0]]
    cam = cams[cids[0]]
    # sanity: full-res and the model's photos are the same framing
    small = ROOT / "jpg_1920" / keep[0]
    if a.model_width == 1440 and small.exists():
        ref = cv2.imread(str(small)).astype(np.float32)
        dn = cv2.resize(src0, (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_AREA)
        mad = float(np.abs(dn.astype(np.float32) - ref).mean())
        assert mad < 6, f"jpg_full and jpg_1920 differ (mean abs {mad:.1f})"
    files: dict[str, bytes] = {}
    rgb_imgs = {}
    for n in sorted(keep, key=lambda n: (imgs[n]["camera_id"], n)):
        und = undistort(FULL / n, maps_for(imgs[n]["camera_id"]))
        ok, enc = cv2.imencode(".jpg", und, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        files[f"images/{n}"] = enc.tobytes()
        (work / "images" / n).write_bytes(enc.tobytes())
        if n not in held:
            rgb_imgs[n] = und[:, :, ::-1]

    # poses in the metric world
    poses = {}
    for i, n in enumerate(keep, start=1):
        R = imgs[n]["R"] @ R2.T                  # x_cam_m = R' x_world_m + t'
        t = scale * imgs[n]["t"] - R @ tw
        poses[n] = (i, R, t, imgs[n]["camera_id"])

    def project(n, X):
        _, R, t, cid = poses[n]
        fx, fy, cx, cy = Ks[cid]
        Xc = X @ R.T + t
        return np.c_[fx * Xc[:, 0] / Xc[:, 2] + cx, fy * Xc[:, 1] / Xc[:, 2] + cy], Xc[:, 2]

    # 6: seeds
    name2id = {n: poses[n][0] for n in keep}
    train_set = set(train)
    Xw = (P @ Rw.T) + tw
    cam_centres = np.array([-(poses[n][1].T @ poses[n][2]) for n in keep])
    cc = cam_centres.mean(0)
    obs_by_img: dict[str, list] = {n: [] for n in train}
    points = {}
    dropped = {"train_obs": 0, "err": 0, "dist": 0, "behind": 0}
    for j, pid in enumerate(P_ids):
        tv = [id2name[iid] for iid, _ in pts[pid]["track"] if id2name.get(iid) in train_set]
        tv = sorted(set(tv))
        if len(tv) < SEED_MIN_TRAIN_OBS:
            dropped["train_obs"] += 1
            continue
        if errs[j] > SEED_MAX_ERR_PX:
            dropped["err"] += 1
            continue
        if np.linalg.norm(Xw[j] - cc) > SEED_MAX_DIST_M:
            dropped["dist"] += 1
            continue
        cols, track = [], []
        for n in tv:
            uv, z = project(n, Xw[j:j + 1])
            u, v = uv[0]
            if z[0] <= 0 or not (0 <= u < OUT_W and 0 <= v < OUT_H):
                continue
            cols.append(rgb_imgs[n][int(v), int(u)])
            track.append((name2id[n], len(obs_by_img[n])))
            obs_by_img[n].append(((u, v), int(pid)))
        if len(track) < SEED_MIN_TRAIN_OBS:
            dropped["behind"] += 1
            for n in tv:                 # roll back the observations just added
                if obs_by_img[n] and obs_by_img[n][-1][1] == int(pid):
                    obs_by_img[n].pop()
            continue
        rgb = np.mean(cols, 0).round().astype(np.uint8)
        points[int(pid)] = (Xw[j], rgb, float(errs[j]), track)
    few = {n: len(o) for n, o in obs_by_img.items() if len(o) < 20}
    if few:
        raise SystemExit(f"training photos with < 20 seed points: {few}")
    # tracks from the final observation lists (point2D idx = position in the photo's list)
    tracks: dict[int, list] = {}
    for n, o in obs_by_img.items():
        for k, (_, pid) in enumerate(o):
            tracks.setdefault(pid, []).append((name2id[n], k))
    points = {pid: (v[0], v[1], v[2], tracks[pid]) for pid, v in points.items() if pid in tracks}
    write_bin(files, Ks, poses, obs_by_img, points)
    tar = tar_gz(files)
    (out / "dataset.tar").write_bytes(tar)
    options: dict = {}                       # no dense depth (MoGe not run): plain + sparse depth
    (out / "options.json").write_text(json.dumps(options, indent=1))
    (work / "sparse/0").mkdir(parents=True, exist_ok=True)
    for k, v in files.items():
        if k.startswith("sparse/"):
            (work / k).write_bytes(v)

    # the full levelled metric model (every registered photo), TXT, for later use
    import pycolmap

    T = pycolmap.Sim3d(scale, pycolmap.Rotation3d(R2), tw)
    rec_m = pycolmap.Reconstruction(rec)
    rec_m.transform(T)
    (work / "metric_txt").mkdir(exist_ok=True)
    rec_m.write_text(str(work / "metric_txt"))
    # check: the written dataset reads back and its poses match the transformed model
    back = pycolmap.Reconstruction(str(work / "sparse/0"))
    dmax = 0.0
    for im in back.images.values():
        ref = rec_m.find_image_with_name(im.name)
        dmax = max(dmax, float(np.linalg.norm(im.projection_center() - ref.projection_center())))
    report = {
        "arm": a.arm, "model": str(a.model), "what": "cubicle training set (scripts/cubicle/"
        "build_trainset.py)", "scan": None,
        "photos": {"registered": len(registered), "excluded": excluded,
                   "common_with_other_arm": len(common) if common else None,
                   "used": len(keep), "train": len(train), "held_out": len(held),
                   "held_out_names": sorted(held), "test_every": TEST_EVERY},
        "gravity": grav, "yaw_deg": yaw, "metric": metric, "boxes": boxes,
        "boxes_mapped_from": box_map,
        "transform": {"world_metric = scale * (R @ x_model - origin)": True,
                      "R": R2.round(8).tolist(), "origin_model": origin.round(6).tolist(),
                      "scale": scale},
        "images": {"size": [OUT_W, OUT_H], "camera": "PINHOLE", "cameras": len(Ks),
                   "K": [round(v, 3) for v in K], "zoom_vs_model_focal": round(zoom, 5),
                   "f_range": [round(min(k[0] for k in Ks.values()), 3),
                               round(max(k[0] for k in Ks.values()), 3)],
                   "zoom_range": [round(min(zooms.values()), 5), round(max(zooms.values()), 5)],
                   "source": "jpg_full 3024x4032, remap (cubic) at full res, INTER_AREA to "
                             "1080x1440", "jpeg_quality": JPEG_QUALITY,
                   "model_camera": {"model": cam.model.name, "params": [round(float(v), 5)
                                    for v in cam.params], "width": cam.width}},
        "seeds": {"points": len(points), "of": len(pts), "dropped": dropped,
                  "rule": f">= {SEED_MIN_TRAIN_OBS} training-photo observations, mean reproj "
                          f"<= {SEED_MAX_ERR_PX} px, <= {SEED_MAX_DIST_M} m from the camera "
                          f"centroid; colour = mean over training photos only",
                  "observations": int(sum(len(o) for o in obs_by_img.values()))},
        "options": options, "dense_depth": "skipped for every arm: MoGe-2 needs a Modal GPU and "
        "the workspace is paused (and the weights are not on this Mac)",
        "tar_mb": round(len(tar) / 1e6, 2), "readback_max_centre_diff_m": dmax,
        "seconds": round(time.time() - t0, 1),
    }
    (out / "bundle/report.json").write_text(json.dumps(report, indent=1) + "\n")
    (work / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    figures(a.arm, Xw, good, cam_centres, poses, scale)
    print(json.dumps({k: report[k] for k in ("photos", "gravity", "yaw_deg", "metric", "images",
                                             "seeds", "tar_mb", "readback_max_centre_diff_m",
                                             "seconds")}, indent=1))
    return 0


def figures(arm, X, good, C, poses, scale):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    X = X[good]
    fig, ax = plt.subplots(1, 3, figsize=(21, 7))
    m = (X[:, 2] > 0.05) & (X[:, 2] < 2.4)
    ax[0].scatter(X[m, 0], X[m, 1], s=0.3, c="k", alpha=0.4)
    ax[0].scatter(C[:, 0], C[:, 1], s=6, c="tab:red")
    ax[0].set_title(f"{arm}: top view (0.05-2.4 m), cameras red")
    ax[1].scatter(X[:, 0], X[:, 2], s=0.3, c="k", alpha=0.4)
    ax[1].set_title("elevation x-z (m)")
    ax[2].scatter(X[:, 1], X[:, 2], s=0.3, c="k", alpha=0.4)
    ax[2].set_title("elevation y-z (m)")
    for a in ax:
        a.set_aspect("equal")
        a.grid(True)
    ax[0].set_xlim(-3, 3)
    ax[0].set_ylim(-3, 3)
    for a in ax[1:]:
        a.set_xlim(-3, 3)
        a.set_ylim(-0.3, 3.0)
        a.axhline(0.735, c="tab:blue", lw=0.6)
    plt.tight_layout()
    plt.savefig(FIGS / f"{arm}_metric_views.png", dpi=80)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
