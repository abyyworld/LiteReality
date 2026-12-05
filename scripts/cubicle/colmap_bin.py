"""Minimal COLMAP binary model reader (cameras.bin, images.bin, points3D.bin), numpy only, for the
evaluation scripts that run in the project env (no pycolmap there)."""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

N_PARAMS = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12, 7: 5, 8: 4, 9: 5, 10: 12}


def qvec_to_R(q) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def read_cameras(path: Path) -> dict:
    out = {}
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        for _ in range(n):
            cid, model, w, h = struct.unpack("<iiQQ", f.read(24))
            k = N_PARAMS[model]
            params = struct.unpack(f"<{k}d", f.read(8 * k))
            out[cid] = {"model": model, "width": w, "height": h, "params": np.array(params)}
    return out


def read_images(path: Path, with_points: bool = False) -> dict:
    """name -> {id, R (world->cam), t, camera_id[, xy, pid]}"""
    out = {}
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        for _ in range(n):
            iid, *rest = struct.unpack("<i4d3di", f.read(64))
            q, t, cid = rest[:4], rest[4:7], rest[7]
            name = b""
            while (c := f.read(1)) != b"\0":
                name += c
            (m,) = struct.unpack("<Q", f.read(8))
            raw = f.read(24 * m)
            rec = {"id": iid, "R": qvec_to_R(q), "t": np.array(t), "camera_id": cid}
            if with_points and m:
                arr = np.frombuffer(raw, dtype=np.dtype([("x", "<f8"), ("y", "<f8"), ("p", "<i8")]))
                rec["xy"] = np.stack([arr["x"], arr["y"]], 1)
                rec["pid"] = arr["p"].copy()
            out[name.decode()] = rec
    return out


def read_points(path: Path) -> dict:
    """{'id','xyz','rgb','err','track_len','track'(list of (image_id, idx) arrays)}"""
    ids, xyz, rgb, err, tl, tracks = [], [], [], [], [], []
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        for _ in range(n):
            pid, x, y, z, r, g, b, e, L = struct.unpack("<Q3d3BdQ", f.read(51))
            tr = np.frombuffer(f.read(8 * L), dtype="<i4").reshape(-1, 2)
            ids.append(pid)
            xyz.append((x, y, z))
            rgb.append((r, g, b))
            err.append(e)
            tl.append(L)
            tracks.append(tr)
    return {"id": np.array(ids), "xyz": np.array(xyz, float).reshape(-1, 3),
            "rgb": np.array(rgb, np.uint8).reshape(-1, 3), "err": np.array(err),
            "track_len": np.array(tl), "track": tracks}


def centre(img: dict) -> np.ndarray:
    return -img["R"].T @ img["t"]
