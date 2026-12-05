"""Step 3: 3-D points for each arm, triangulated with that arm's poses and focal held FIXED.

    MODAL_IMAGE_BUILDER_VERSION=2025.06 uv run --env-file ~/LiteReality/.env modal run --detach \
        --env main scripts/poses/rooms/triangulate.py
    # probe only (CLI help, database schema; CPU, ~1 min):
    ... modal run --env main scripts/poses/rooms/triangulate.py::probe_main

Same for both arms, only the poses / fx differ:

  * matches: the ALIKED (n16rot) + LightGlue matches already in the database of the shootout's
    COLMAP run `aliked_lg2` (volume litereality-poses, /colmap/aliked_lg2/database.db:
    sequential overlap 20 + quadratic + ALIKED vocab-tree loop detection, geometrically verified).
    No new matching.
  * camera: the database's one shared camera rewritten as PINHOLE fx = fy = the arm's fx,
    cx, cy = 540.5, 960.5 (COLMAP's pixel centres are at +0.5: 540, 960 in the methods' own
    OpenCV convention), no distortion.
  * poses: the arm's poses already moved into atrium_1059's world by fit_world.py (one
    similarity, so triangulating there is the same geometry as in the method's own world; COLMAP's
    thresholds are angles and pixels).
  * `colmap point_triangulator --clear_points 1 --refine_intrinsics 0`: triangulation, then its
    global bundle adjustments with every image pose fixed (only the points move), with the
    official COLMAP docker image of the shootout (colmap/colmap:20261109.9263, COLMAP 4.3.0.dev0,
    BSD-3-Clause).

CPU only (point_triangulator does not use the GPU). OUT on the volume, /rooms/tri/<arm>/:
points.npz (xyz, rgb, error, track length; observations image index / point index / x, y in
COLMAP pixel coordinates), sparse/ (the binary model), run.log, done.json.
"""

from __future__ import annotations

import json
import shlex
import sqlite3
import subprocess
import tarfile
import time
from pathlib import Path

import modal

COLMAP_IMAGE = "colmap/colmap:20261109.9263"
DB_FROM = "/vol/colmap/aliked_lg2/database.db"
W, H = 1080, 1920
CX_COLMAP, CY_COLMAP = 540.5, 960.5

image = (
    modal.Image.from_registry(COLMAP_IMAGE, add_python="3.12")
    .pip_install("numpy")
    .env({"LD_LIBRARY_PATH": "/usr/local/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64",
          "NVIDIA_DISABLE_REQUIRE": "1"})
)
app = modal.App("rooms-triangulate", image=image)
vol = modal.Volume.from_name("litereality-poses")
HERE = Path(__file__).resolve().parent


def _run(cmd: list, log) -> float:
    log.write("$ " + shlex.join(map(str, cmd)) + "\n")
    log.flush()
    print("$", shlex.join(map(str, cmd)), flush=True)
    t = time.time()
    p = subprocess.Popen(list(map(str, cmd)), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True)
    for line in p.stdout:
        log.write(line)
        print(line, end="", flush=True)
    log.flush()
    if p.wait() != 0:
        raise RuntimeError(f"{cmd[0]} {cmd[1]} exited {p.returncode}")
    return time.time() - t


def _quat_wxyz(R):
    import numpy as np

    m = R
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    q /= np.linalg.norm(q)
    return -q if q[0] < 0 else q


def _write_model(db: Path, model: Path, poses: dict, fx: float) -> dict:
    """Rewrite the database's camera(s) as the arm's PINHOLE and write the input model (TXT) with
    the arm's poses, the database's own image / frame / rig ids, and no points."""
    import numpy as np

    con = sqlite3.connect(db)
    cur = con.cursor()
    params = np.array([fx, fx, CX_COLMAP, CY_COLMAP], np.float64).tobytes()
    cams = cur.execute("SELECT camera_id, model, width, height FROM cameras").fetchall()
    for cid, _, w, h in cams:
        if (w, h) != (W, H):
            raise RuntimeError(f"camera {cid} is {w}x{h}")
        cur.execute("UPDATE cameras SET model=?, params=? WHERE camera_id=?",
                    (1, params, cid))
    con.commit()
    images = cur.execute("SELECT image_id, name, camera_id FROM images").fetchall()
    tables = {r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    frame_of = {}
    if "frame_data" in tables:
        for fid, data_id, stype, sid in cur.execute(
                "SELECT frame_id, data_id, sensor_type, sensor_id FROM frame_data"):
            frame_of[data_id] = fid
    rig_of = {}
    if "frames" in tables:
        rig_of = dict(cur.execute("SELECT frame_id, rig_id FROM frames").fetchall())
    con.close()
    model.mkdir(parents=True, exist_ok=True)
    cam_lines = [f"{cid} PINHOLE {W} {H} {fx!r} {fx!r} {CX_COLMAP} {CY_COLMAP}" for cid, *_ in cams]
    (model / "cameras.txt").write_text("# CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n"
                                       + "\n".join(cam_lines) + "\n")
    img_lines, frame_lines, missing = [], [], []
    for iid, name, cid in sorted(images):
        if name not in poses:
            missing.append(name)
            continue
        c2w = np.asarray(poses[name], float)
        R = c2w[:3, :3].T
        t = -R @ c2w[:3, 3]
        q = _quat_wxyz(R)
        pose = " ".join(repr(float(v)) for v in (*q, *t))
        img_lines.append(f"{iid} {pose} {cid} {name}\n")
        fid = frame_of.get(iid, iid)
        frame_lines.append(f"{fid} {rig_of.get(fid, cid)} {pose} 1 CAMERA {cid} {iid}")
    (model / "images.txt").write_text(
        "# IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n# POINTS2D[] as (X, Y, POINT3D_ID)\n"
        + "".join(line + "\n" for line in img_lines))
    rigs = sorted({rig_of.get(frame_of.get(iid, iid), cid) for iid, _, cid in images})
    (model / "rigs.txt").write_text(
        "# RIG_ID, NUM_SENSORS, REF_SENSOR_TYPE, REF_SENSOR_ID, SENSORS[]\n"
        + "".join(f"{r} 1 CAMERA {cams[0][0]}\n" for r in rigs))
    (model / "frames.txt").write_text(
        "# FRAME_ID, RIG_ID, RIG_FROM_WORLD[QW, QX, QY, QZ, TX, TY, TZ], NUM_DATA_IDS, DATA_IDS[]\n"
        + "\n".join(frame_lines) + "\n")
    (model / "points3D.txt").write_text("# POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[]\n")
    return {"images_in_db": len(images), "posed": len(img_lines), "missing": missing,
            "cameras": len(cams)}


def _parse(txt: Path, names: list[str]):
    import numpy as np

    idx_of_name = {n: i for i, n in enumerate(names)}
    lines = [x for x in (txt / "images.txt").read_text().splitlines() if not x.startswith("#")]
    img_index = {}
    obs_img, obs_pt, obs_xy = [], [], []
    for head, pts in zip(lines[::2], lines[1::2]):
        f = head.split()
        img_index[int(f[0])] = idx_of_name[f[9]]
        v = pts.split()
        if not v:
            continue
        a = np.array(v, dtype=np.float64).reshape(-1, 3)
        a = a[a[:, 2] >= 0]
        obs_img.append(np.full(len(a), idx_of_name[f[9]], np.int32))
        obs_pt.append(a[:, 2].astype(np.int64))
        obs_xy.append(a[:, :2].astype(np.float32))
    ids, xyz, rgb, err, tl = [], [], [], [], []
    for line in (txt / "points3D.txt").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        f = line.split()
        ids.append(int(f[0]))
        xyz.append([float(f[1]), float(f[2]), float(f[3])])
        rgb.append([int(f[4]), int(f[5]), int(f[6])])
        err.append(float(f[7]))
        tl.append((len(f) - 8) // 2)
    ids = np.array(ids, np.int64)
    order = {p: i for i, p in enumerate(ids)}
    obs_pt = np.concatenate(obs_pt) if obs_pt else np.zeros(0, np.int64)
    obs_pt = np.array([order[p] for p in obs_pt], np.int32)
    return {"xyz": np.array(xyz, np.float64), "rgb": np.array(rgb, np.uint8),
            "error": np.array(err, np.float32), "track": np.array(tl, np.int32),
            "obs_img": np.concatenate(obs_img) if obs_img else np.zeros(0, np.int32),
            "obs_pt": obs_pt,
            "obs_xy": np.concatenate(obs_xy) if obs_xy else np.zeros((0, 2), np.float32),
            "names": np.array(names)}


@app.function(cpu=8, memory=32768, timeout=3 * 3600, volumes={"/vol": vol})
def tri_job(arms: dict):
    import shutil
    import traceback

    import numpy as np

    t0 = time.time()
    work = Path("/tmp/work")
    imgs = work / "images"
    imgs.mkdir(parents=True, exist_ok=True)
    with tarfile.open("/vol/atrium/frames.tar") as tf:
        tf.extractall(work / "raw", filter="data")
    for p in sorted((work / "raw").rglob("*.jpg")):
        if not p.name.startswith("._"):
            (imgs / p.name).symlink_to(p)
    names = sorted(p.name for p in imgs.iterdir())
    results = {}
    for arm, spec in arms.items():
        out = Path("/vol/rooms/tri") / arm
        out.mkdir(parents=True, exist_ok=True)
        log = open(out / "run.log", "w")
        ta = time.time()
        try:
            db = work / f"{arm}.db"
            shutil.copy(DB_FROM, db)
            model_in, model_out = work / f"{arm}_in", work / f"{arm}_out"
            model_out.mkdir(exist_ok=True)
            info = _write_model(db, model_in, spec["poses"], float(spec["fx"]))
            log.write(json.dumps(info) + "\n")
            t_tri = _run(["colmap", "point_triangulator", "--database_path", db,
                          "--image_path", imgs, "--input_path", model_in,
                          "--output_path", model_out, "--clear_points", 1,
                          "--refine_intrinsics", 0,
                          "--Mapper.ba_refine_focal_length", 0,
                          "--Mapper.ba_refine_principal_point", 0,
                          "--Mapper.ba_refine_extra_params", 0], log)
            _run(["colmap", "model_analyzer", "--path", model_out], log)
            txt = work / f"{arm}_txt"
            txt.mkdir(exist_ok=True)
            _run(["colmap", "model_converter", "--input_path", model_out, "--output_path", txt,
                  "--output_type", "TXT"], log)
            # the pose check: COLMAP must not have moved any camera
            moved = []
            lines = [x for x in (txt / "images.txt").read_text().splitlines()
                     if not x.startswith("#")]
            for head in lines[::2]:
                f = head.split()
                q = np.array(list(map(float, f[1:5])))
                t = np.array(list(map(float, f[5:8])))
                c2w = np.asarray(spec["poses"][f[9]], float)
                R = c2w[:3, :3].T
                q0 = _quat_wxyz(R)
                dq = min(np.abs(q - q0).max(), np.abs(q + q0).max())
                dt = np.abs(t - (-R @ c2w[:3, 3])).max()
                if dq > 1e-6 or dt > 1e-6:
                    moved.append([f[9], float(dq), float(dt)])
            cams = (txt / "cameras.txt").read_text().splitlines()[-1]
            data = _parse(txt, names)
            np.savez_compressed(out / "points.npz", **data)
            shutil.copytree(model_out, out / "sparse", dirs_exist_ok=True)
            res = {"ok": True, **info, "points": int(len(data["xyz"])),
                   "observations": int(len(data["obs_pt"])),
                   "track_median": float(np.median(data["track"])) if len(data["track"]) else 0,
                   "error_median_px": float(np.median(data["error"])) if len(data["error"]) else 0,
                   "camera_out": cams, "poses_moved": len(moved), "moved_examples": moved[:5],
                   "triangulate_s": round(t_tri, 1), "seconds": round(time.time() - ta, 1)}
        except Exception:  # noqa: BLE001
            res = {"ok": False, "error": traceback.format_exc()}
            print(res["error"], flush=True)
        log.close()
        (out / "done.json").write_text(json.dumps(res, indent=1))
        results[arm] = res
        vol.commit()
        print(arm, json.dumps({k: v for k, v in res.items() if k != "missing"}), flush=True)
    summary = {"arms": results, "container_seconds": round(time.time() - t0, 1),
               "colmap_image": COLMAP_IMAGE, "db_from": DB_FROM, "cpu": 8, "memory_mb": 32768}
    Path("/vol/rooms/tri/done.json").write_text(json.dumps(summary, indent=1))
    vol.commit()
    return summary


@app.function(cpu=2, memory=4096, timeout=600, volumes={"/vol": vol})
def probe():
    subprocess.run("colmap -h | head -3; colmap point_triangulator -h 2>&1 | head -40; "
                   "head -c 600 /vol/colmap/aliked_lg2/sparse/0/images.txt", shell=True)
    con = sqlite3.connect(DB_FROM)
    for (sql,) in con.execute("SELECT sql FROM sqlite_master WHERE type='table'"):
        print(sql)
    print("images", con.execute("SELECT * FROM images LIMIT 3").fetchall())
    print("cameras", con.execute("SELECT camera_id, model, width, height, source, length(params) "
                                 "FROM cameras").fetchall())
    for t in ("frames", "frame_data", "rigs", "rig_sensors"):
        try:
            print(t, con.execute(f"SELECT * FROM {t} LIMIT 3").fetchall(),
                  con.execute(f"SELECT COUNT(*) FROM {t}").fetchone())
        except sqlite3.Error as e:
            print(t, e)
    print("two_view_geometries", con.execute("SELECT COUNT(*) FROM two_view_geometries "
                                             "WHERE rows > 0").fetchone())


@app.local_entrypoint()
def probe_main():
    probe.remote()


@app.local_entrypoint()
def main(arms: str = "vipe,droid"):
    from pathlib import Path as P

    res = P(__file__).resolve().parents[3] / "results/poses/rooms"
    payload = {}
    for arm in arms.split(","):
        doc = json.loads((res / f"{arm}_world.json").read_text())
        payload[arm] = {"fx": doc["fx"], "poses": doc["poses_world_cv"]}
    call = tri_job.spawn(payload)
    print("spawned", call.object_id)
