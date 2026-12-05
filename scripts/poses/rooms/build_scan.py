"""Step 4: write the two scan folders (one per pose arm) and check them.

    uv run --frozen python scripts/poses/rooms/build_scan.py [--arms vipe,droid] \
        --moge DEPTH.npz --tri-dir DIR_WITH_<arm>/points.npz

Inputs: results/poses/rooms/<arm>_world.json (fit_world.py), MoGe-2 depth (depth_moge.py) and
each arm's triangulation (triangulate.py), both fetched from the Modal volume. The layout and
every per-frame key follow the video importer (src/litereality_agent/models/capture/video.py,
reusing its stray.* writers), so `rgbd.load_frames`, splatroom and score.py read it unchanged:

    frame_NNNNN.jpg     the benchmark frame, byte for byte (all 693, the same in both arms)
    frame_NNNNN.json    cameraPoseARFrame (ARKit / OpenGL camera -> world, row-major 4x4: the
                        arm's OpenCV c2w in atrium_1059's world with the camera's y, z flipped),
                        intrinsics (fx = fy = the arm's, cx, cy = 540, 960), time (video s),
                        averageVelocity / averageAngularVelocity, video {...}, videoCheck
    depth_NNNNN.png     uint16 mm at 144 x 256: MoGe-2's depth times this arm's scale for the
                        frame (median ratio of the arm's triangulated depth to MoGe's at the
                        frame's own observations; frames with too few: interpolated in log
                        scale from the nearest frames that have them)
    conf_NNNNN.png      0/1/2 from MoGe-2 alone (depth_moge.py), identical in both arms
    pointcloud.pcd      the arm's triangulated points (track >= 3, error <= 2 px), ARKit world
    scene_alignment.json  atrium_1059's, with a 'videoImport' block (the similarity)
    room.usdz, roomplan/  copied from atrium_phone (atrium_1059's RoomPlan)
    scan_label.json, import_report.json

Checks written to results/poses/rooms/: <arm>_build.json (per-frame scale, depth vs LiDAR) and
checks/<arm>_<frame>.jpg overlays (LiDAR depth edges through the written pose, magenta; through
the reference pose, green).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    ARMS,
    BENCH,
    CV_TO_GL4,
    DEPTH_SIZE,
    PHONE,
    RESULTS,
    TARGET,
    H,
    K_of,
    W,
    load_poses,
    write_json,
)

from litereality_agent.models.capture import stray, video_eval  # noqa: E402

LIDAR = Path("~/LiteReality-scans/stray_atrium_q600/pointcloud.pcd").expanduser()
MIN_TRACK, MAX_ERR = 3, 2.0          # triangulated points used (scale, pointcloud.pcd)
MIN_OBS = 15                         # observations a frame needs for its own depth scale
CHECK_FRAMES = ("00040.jpg", "00300.jpg", "00404.jpg", "00600.jpg")   # 3 reference frames + 1 unchecked
METHOD_NAME = {"vipe": "ViPE (pose-only, own focal)", "droid": "DROID-SLAM (fx 1604 given)"}


def _bilinear_valid(depth: np.ndarray, conf: np.ndarray, u: np.ndarray, v: np.ndarray):
    """Bilinear depth at grid coordinates (u, v); NaN unless all four neighbours have depth and
    the nearest cell is confidence 2 (off MoGe's depth edges)."""
    h, w = depth.shape
    u0, v0 = np.floor(u).astype(int), np.floor(v).astype(int)
    ok = (u0 >= 0) & (v0 >= 0) & (u0 + 1 < w) & (v0 + 1 < h)
    out = np.full(len(u), np.nan)
    u0, v0, fu, fv = u0[ok], v0[ok], (u - np.floor(u))[ok], (v - np.floor(v))[ok]
    d00, d01 = depth[v0, u0], depth[v0, u0 + 1]
    d10, d11 = depth[v0 + 1, u0], depth[v0 + 1, u0 + 1]
    good = (d00 > 0) & (d01 > 0) & (d10 > 0) & (d11 > 0)
    un, vn = np.clip(np.round(u[ok]).astype(int), 0, w - 1), np.clip(np.round(v[ok]).astype(int), 0, h - 1)
    good &= conf[vn, un] >= 2
    val = (d00 * (1 - fu) * (1 - fv) + d01 * fu * (1 - fv) + d10 * (1 - fu) * fv + d11 * fu * fv)
    out[np.where(ok)[0][good]] = val[good]
    return out


def frame_scales(names, poses_cv, tri, depth, conf):
    """Per frame: the arm-world / MoGe depth ratio (median over the frame's good observations)."""
    good_pt = (tri["track"] >= MIN_TRACK) & (tri["error"] <= MAX_ERR)
    tri_names = list(tri["names"])
    idx_tri = {n: i for i, n in enumerate(tri_names)}
    sw, sh = DEPTH_SIZE[0] / W, DEPTH_SIZE[1] / H
    rows = []
    for i, n in enumerate(names):
        ti = idx_tri[n]
        sel = (tri["obs_img"] == ti)
        sel[sel] = good_pt[tri["obs_pt"][sel]]
        X = tri["xyz"][tri["obs_pt"][sel]]
        xy = tri["obs_xy"][sel].astype(np.float64)
        c2w = poses_cv[n]
        z = (X - c2w[:3, 3]) @ c2w[:3, :3][:, 2]
        # COLMAP pixel coords (centre of the first pixel at 0.5) -> depth grid (centre at 0)
        d = _bilinear_valid(depth[i], conf[i], xy[:, 0] * sw - 0.5, xy[:, 1] * sh - 0.5)
        ok = np.isfinite(d) & (z > 0.05)
        r = z[ok] / d[ok]
        if len(r) >= MIN_OBS:
            lr = np.log(r)
            med = float(np.median(lr))
            rows.append({"n": int(len(r)), "scale": float(np.exp(med)),
                         "mad_log": float(np.median(np.abs(lr - med))), "own": True})
        else:
            rows.append({"n": int(len(r)), "scale": None, "mad_log": None, "own": False})
    have = np.array([r["own"] for r in rows])
    lg = np.array([np.log(r["scale"]) if r["own"] else np.nan for r in rows])
    idx = np.arange(len(rows))
    filled = np.interp(idx, idx[have], lg[have])
    for i, r in enumerate(rows):
        if not r["own"]:
            r["scale"] = float(np.exp(filled[i]))
    return rows


def _gl(c2w_cv: np.ndarray) -> np.ndarray:
    return c2w_cv @ CV_TO_GL4


def lidar_zbuffer(points, c2w_cv, K, size):
    return video_eval.project_depth(points, _gl(c2w_cv), K, (W, H), size)


def depth_edges(z: np.ndarray, rel: float = 0.06) -> np.ndarray:
    ok = z > 0
    e = np.zeros_like(ok)
    for a, b in ((z[:, 1:], z[:, :-1]), (z[1:, :], z[:-1, :])):
        both = (a > 0) & (b > 0)
        jump = both & (np.abs(a - b) > rel * np.minimum(a, b) + 0.02)
        if a.shape[1] != z.shape[1]:
            e[:, 1:] |= jump
        else:
            e[1:, :] |= jump
    return e & ok


def _min_filter(z: np.ndarray, r: int) -> np.ndarray:
    zz = np.where(z > 0, z, np.inf)
    p = np.pad(zz, r, constant_values=np.inf)
    h, w = z.shape
    return np.min(np.stack([p[r + dy:r + dy + h, r + dx:r + dx + w]
                            for dy in range(-r, r + 1) for dx in range(-r, r + 1)]), 0)


def clean_zbuffer(z: np.ndarray) -> np.ndarray:
    """A sparse cloud's z-buffer made surface-like: samples seen through gaps in a nearer surface
    (> 10 % behind the nearest within 3 cells) dropped, then pinholes filled from the nearest
    neighbour (twice)."""
    near = _min_filter(z, 3)
    z = np.where((z > 0) & (z <= 1.10 * near), z, 0.0)
    for _ in range(2):
        nb = _min_filter(z, 1)
        z = np.where(z > 0, z, np.where(np.isfinite(nb), nb, 0.0))
    return z


def _bands(z: np.ndarray) -> np.ndarray:
    """Depth as colour: a hue cycling every 1 m (iso-depth bands), so surfaces and their
    outlines are readable against the photo."""
    import colorsys

    lut = np.array([colorsys.hsv_to_rgb(h, 0.9, 1.0) for h in np.linspace(0, 1, 64,
                                                                           endpoint=False)])
    idx = (np.floor(z / 1.0 * 64) % 64).astype(int)
    return lut[idx] * 255.0


def _panel(base: np.ndarray, lidar, P, KK, size) -> np.ndarray:
    z = clean_zbuffer(lidar_zbuffer(lidar, P, KK, size))
    z = np.repeat(np.repeat(z, 2, 0), 2, 1)
    col = _bands(z)
    e = np.repeat(np.repeat(depth_edges(clean_zbuffer(lidar_zbuffer(lidar, P, KK, size)),
                                        rel=0.08), 2, 0), 2, 1)
    arr = base.copy()
    m = z > 0
    arr[m] = 0.55 * arr[m] + 0.45 * col[m]
    arr[e] = (255, 255, 255)
    return arr


def overlay(photo: Path, lidar, pose_cv, K, gt_pose_cv, gt_K, out: Path, label: str):
    """The LiDAR cloud (stray_atrium_q600) seen through the written pose (left) and, on a
    reference frame, through the LiDAR reference pose (right): depth bands cycling every 1 m blended
    over the photo, LiDAR depth edges in white. Aligned poses put the bands' outlines on the
    photo's own edges."""
    size = (270, 480)
    with Image.open(photo) as im:
        base = np.asarray(im.convert("RGB").resize((540, 960), Image.LANCZOS)).astype(np.float32)
    panels = [("written pose", _panel(base, lidar, pose_cv, K, size))]
    if gt_pose_cv is not None:
        panels.append(("LiDAR reference pose", _panel(base, lidar, gt_pose_cv, gt_K, size)))
    panels.append(("photo", base))
    img = Image.fromarray(np.concatenate([p for _, p in panels], 1).clip(0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    for k, (name, _) in enumerate(panels):
        d.rectangle((k * 540 + 4, 4, k * 540 + 300, 36), fill=(0, 0, 0))
        d.text((k * 540 + 8, 8), label, fill=(255, 255, 255))
        d.text((k * 540 + 8, 22), name, fill=(255, 255, 0))
    img.save(out, quality=88)


def build(arm: str, moge: dict, tri: dict, lidar: np.ndarray, target_cloud, report_extra: dict):
    from scipy.spatial import cKDTree

    from litereality_agent.models.capture.align import estimate_normals

    cfg = ARMS[arm]
    out: Path = cfg["scan"]
    world = json.loads((RESULTS / f"{arm}_world.json").read_text())
    frames_doc = json.loads((BENCH / "frames.json").read_text())
    gt = load_poses("gt.json")
    gt_K = np.array([[gt["fx"], 0, gt["cx"]], [0, gt["fx"], gt["cy"]], [0, 0, 1.0]])
    fx = float(world["fx"])
    K = K_of(fx)
    names = list(moge["names"])
    if names != [f["name"] for f in frames_doc["frames"]]:
        raise ValueError("MoGe frame order differs from frames.json")
    poses_cv = {n: np.asarray(world["poses_world_cv"][n], float) for n in names}
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    scales = frame_scales(names, poses_cv, tri, moge["depth"], moge["conf"])
    times = np.array([f["time_s"] for f in frames_doc["frames"]], float)
    poses_gl = np.stack([_gl(poses_cv[n]) for n in names])
    speed, turn = stray.velocities(times, poses_gl)

    tgt = np.asarray(target_cloud, np.float64)
    tree = cKDTree(tgt)
    with np.errstate(all="ignore"):
        normals = estimate_normals(tgt, tree)

    written, per_frame = [], []
    for i, n in enumerate(names):
        stem = f"{i:05d}"
        src = BENCH / "frames" / n
        shutil.copyfile(src, out / f"frame_{stem}.jpg")
        s = scales[i]["scale"]
        d = moge["depth"][i] * s
        mm = np.clip(np.round(np.nan_to_num(d) * 1000.0), 0, 65535).astype(np.uint16)
        conf = moge["conf"][i].copy()
        conf[mm == 0] = 0
        Image.fromarray(mm).save(out / f"depth_{stem}.png")
        Image.fromarray(conf).save(out / f"conf_{stem}.png")
        fr = frames_doc["frames"][i]
        frame = stray.StrayFrame(i, stem, float(times[i]), poses_gl[i], K,
                                 out / f"depth_{stem}.png", out / f"conf_{stem}.png")
        # the importer's per-frame check: this frame's confident depth registered onto atrium_1059
        pts = stray.frame_points(frame, (W, H), stride=2)
        pts = stray.voxel_downsample(pts, 0.02).astype(np.float64)
        check = video_eval.frame_check(pts, poses_gl[i], tgt, tree, normals)
        doc = stray.frame_json(i, poses_gl[i], K, float(times[i]), speed[i], turn[i],
                               {"video": "IMG_5657.MOV (atrium_sdr.mov)",
                                "video_frame": int(fr["source_index"]),
                                "sharpness": round(float(fr["sharpness"]), 3),
                                "model": world["method"], "pick": i, "bench_frame": n})
        doc["video"] = doc.pop("stray")
        doc["videoCheck"] = {k: (round(v, 4) if isinstance(v, float) else v)
                             for k, v in check.items()}
        stray.write_json(out / f"frame_{stem}.json", doc)
        written.append(frame)
        # depth vs the LiDAR cloud seen through the written pose (on the 144 x 256 grid)
        zl = lidar_zbuffer(lidar, poses_cv[n], K, DEPTH_SIZE)
        both = (zl > 0) & (mm > 0) & (conf >= 2)
        ratio = float(np.median(d[both] / zl[both])) if both.sum() > 50 else None
        absrel = float(np.median(np.abs(d[both] - zl[both]) / zl[both])) if both.sum() > 50 else None
        per_frame.append({"frame": n, "scale": round(s, 5), "scale_obs": scales[i]["n"],
                          "scale_own": scales[i]["own"],
                          "scale_mad_log": None if scales[i]["mad_log"] is None
                          else round(scales[i]["mad_log"], 4),
                          "depth_over_lidar": None if ratio is None else round(ratio, 4),
                          "depth_absrel_vs_lidar": None if absrel is None else round(absrel, 4),
                          "check": doc["videoCheck"]})
        if i % 100 == 0:
            print(f"  {arm} {n}: scale {s:.4f} ({scales[i]['n']} obs), depth/LiDAR {ratio}, "
                  f"check {check.get('status')} {check.get('position_m')}", flush=True)

    good = (tri["track"] >= MIN_TRACK) & (tri["error"] <= MAX_ERR)
    cloud = tri["xyz"][good].astype(np.float32)
    # drop wild points far outside atrium_1059's surface (the room is ~5 x 3 x 5 m)
    lo, hi = tgt.min(0) - 1.0, tgt.max(0) + 1.0
    inside = ((cloud >= lo) & (cloud <= hi)).all(1)
    cloud = cloud[inside]
    stray.write_pcd(out / "pointcloud.pcd", cloud,
                    generator="scripts/poses/rooms/build_scan.py (COLMAP point_triangulator)")

    shutil.copyfile(PHONE / "room.usdz", out / "room.usdz")
    shutil.copytree(PHONE / "roomplan", out / "roomplan")
    alignment_doc = json.loads((TARGET / "scene_alignment.json").read_text())
    if "strayImport" in alignment_doc:
        raise ValueError("atrium_1059's alignment has a strayImport block: score.py would treat "
                         "this scan as a Stray import")
    fit = world["fit"]
    alignment_doc["note"] = (
        f"The atrium phone video (IMG_5657.MOV, 693 benchmark frames) posed by "
        f"{METHOD_NAME[arm]} ({world['source']}, fx {fx}), moved into {TARGET.name}'s ARKit world "
        "by ONE similarity fitted to the LiDAR reference poses (gt.json, 143 frames; "
        "scripts/poses/rooms/fit_world.py). The alignment came from the LiDAR reference fit, an "
        "evaluation device so the room sits where results/stray_quality/score.py's eval cameras "
        "are, not from the video alone. The copied RoomPlan room.usdz, the poses and "
        "pointcloud.pcd share one frame.")
    lo, hi = cloud.min(0), cloud.max(0)
    alignment_doc["pointCloudBounds"] = {"max": [round(float(v), 5) for v in hi],
                                         "min": [round(float(v), 5) for v in lo],
                                         "size": [round(float(v), 5) for v in hi - lo]}
    alignment_doc["videoImport"] = {
        "video": str(BENCH.parent / "atrium_sdr.mov"), "alignedTo": str(TARGET),
        "transform": [[round(float(v), 6) for v in r] for r in fit["transform"]],
        "scale": round(float(fit["scale"]), 6),
        "residual_m": fit["position_m"]["p50"],
        "rotation_residual_deg": fit["rotation_deg"]["p50"],
        "poses": world["source"], "fx": fx,
        "alignment_source": "LiDAR reference fit (gt.json, 143 frames, Umeyama on camera centres "
                            "+ view points 2 m ahead, robust); evaluation device",
    }
    stray.write_json(out / "scene_alignment.json", alignment_doc)
    label = {"createdAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
             "displayName": f"Phone video - atrium ({METHOD_NAME[arm]})",
             "scannerName": f"Phone video ({METHOD_NAME[arm]})",
             "sceneName": out.name, "uploadFolderName": out.name}
    stray.write_json(out / "scan_label.json", label)

    sc = np.array([p["scale"] for p in per_frame])
    own = np.array([p["scale_own"] for p in per_frame])
    dl = np.array([p["depth_over_lidar"] for p in per_frame if p["depth_over_lidar"] is not None])
    ar = np.array([p["depth_absrel_vs_lidar"] for p in per_frame
                   if p["depth_absrel_vs_lidar"] is not None])
    checks = [p["check"] for p in per_frame]
    measured = [c for c in checks if "position_m" in c]
    gt_idx = [i for i, n in enumerate(names) if n in gt["frames"]]
    summary = {
        "arm": arm, "scan": str(out), "frames": len(names), "fx": fx, "cx": 540.0, "cy": 960.0,
        "photo_size": [W, H], "depth_size": list(DEPTH_SIZE),
        "sim3": {k: fit[k] for k in ("scale", "kept", "left_out", "position_m", "rotation_deg")},
        "depth_scale": {"own": int(own.sum()), "interpolated": int((~own).sum()),
                        "median": round(float(np.median(sc)), 4),
                        "p10_p90": [round(float(np.quantile(sc, q)), 4) for q in (0.1, 0.9)],
                        "obs_median": int(np.median([p["scale_obs"] for p in per_frame])),
                        "mad_log_median": round(float(np.median([p["scale_mad_log"] for p in per_frame
                                                                 if p["scale_mad_log"] is not None])), 4)},
        "depth_vs_lidar": {"frames": int(len(dl)), "ratio_median": round(float(np.median(dl)), 4),
                           "ratio_p10_p90": [round(float(np.quantile(dl, q)), 4) for q in (0.1, 0.9)],
                           "absrel_median": round(float(np.median(ar)), 4),
                           "ratio_median_gt_frames": round(float(np.median(
                               [per_frame[i]["depth_over_lidar"] for i in gt_idx
                                if per_frame[i]["depth_over_lidar"] is not None])), 4),
                           "ratio_median_frames_409_on": round(float(np.median(
                               [p["depth_over_lidar"] for p in per_frame[409:]
                                if p["depth_over_lidar"] is not None])), 4),
                           "absrel_median_frames_409_on": round(float(np.median(
                               [p["depth_absrel_vs_lidar"] for p in per_frame[409:]
                                if p["depth_absrel_vs_lidar"] is not None])), 4)},
        "frame_check": {"ok": sum(c["status"] == "ok" for c in checks),
                        "degenerate": sum(c["status"] == "degenerate" for c in checks),
                        "failed": sum(c["status"] == "failed" for c in checks),
                        "position_median_m": round(float(np.median([c["position_m"] for c in measured])), 4),
                        "rotation_median_deg": round(float(np.median([c["rotation_deg"] for c in measured])), 3),
                        "position_median_m_frames_409_on": round(float(np.median(
                            [c["position_m"] for c in checks[409:] if "position_m" in c])), 4),
                        "large_over_20cm_or_10deg": sum(
                            1 for c in measured if c["position_m"] > 0.2 or c["rotation_deg"] > 10)},
        "pointcloud": {"points": int(len(cloud)), "triangulated": int(len(tri["xyz"])),
                       "kept_track_err": int(good.sum()), "min_track": MIN_TRACK,
                       "max_error_px": MAX_ERR},
        **report_extra,
    }
    stray.write_json(out / "import_report.json", {**summary, "per_frame": per_frame})
    write_json(RESULTS / f"{arm}_build.json", {**summary, "per_frame": per_frame})

    (RESULTS / "checks").mkdir(parents=True, exist_ok=True)
    for n in CHECK_FRAMES:
        g = np.asarray(gt["frames"][n]["c2w"], float) if n in gt["frames"] else None
        i = names.index(n)
        overlay(BENCH / "frames" / n, lidar, poses_cv[n], K, g, gt_K,
                RESULTS / "checks" / f"{arm}_{n[:-4]}.jpg",
                f"{arm} frame {n}  ({per_frame[i]['check'].get('status')})")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="vipe,droid")
    ap.add_argument("--moge", required=True)
    ap.add_argument("--moge-done", default=None)
    ap.add_argument("--tri-dir", required=True)
    args = ap.parse_args()
    from litereality_agent.models.capture.video import scan_cloud

    m = np.load(args.moge)
    moge = {k: m[k] for k in m.files}
    moge["names"] = [str(x) for x in moge["names"]]
    lidar = stray.read_pcd(LIDAR).astype(np.float64)
    print(f"LiDAR check cloud: {len(lidar)} points")
    target_cloud = scan_cloud(TARGET)
    extra = {"moge": json.loads(Path(args.moge_done).read_text()) if args.moge_done else None}
    for arm in args.arms.split(","):
        t = np.load(Path(args.tri_dir) / arm / "points.npz")
        tri = {k: t[k] for k in t.files}
        tri["names"] = [str(x) for x in tri["names"]]
        td = Path(args.tri_dir) / arm / "done.json"
        extra_arm = {**extra, "triangulation": json.loads(td.read_text()) if td.is_file() else None}
        s = build(arm, moge, tri, lidar, target_cloud, extra_arm)
        print(json.dumps({k: v for k, v in s.items() if k not in ("moge", "triangulation")},
                         indent=1))


if __name__ == "__main__":
    main()
