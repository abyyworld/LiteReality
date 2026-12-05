"""Bake real motion capture into the room call's motion clips (web/motions.json).

Avatars walk, turn, sit down, stand up and pick things up with motion captured from real people:
the CMU Graphics Lab Motion Capture Database (mocap.cs.cmu.edu; "free for all uses"), retargeted to
the SMPL-X body skeleton every LHM++ body has (joints 0-21: pelvis, hips, spine, knees, ankles,
feet, neck, collars, head, shoulders, elbows, wrists).

    uv run python scripts/roomcall/bake_motions.py CMU_DIR [OUT.json]

CMU_DIR holds the ASF/AMC files below (download them from http://mocap.cs.cmu.edu/subjects/<n>/).

Retargeting is by global rotation: every CMU bone's world rotation relative to its rest (T-) pose
is the same quantity as an SMPL-X joint's world rotation (both skeletons: +Y up, the person faces
+Z, +X their left, rest rotations identity), up to the small difference in rest bone directions,
which the browser removes with the avatar's own rest skeleton (`motion.js`, `rest` here is each
mapped CMU bone's rest direction). Positions (the hip centre, ankles, wrists) are stored in metres
in the clip's heading frame and scaled at run time by the avatar's leg length over this subject's.
"""

from __future__ import annotations

import base64
import json
import math
import sys
from pathlib import Path

import numpy as np

INCH = 0.0254
# SMPL-X joint -> (CMU bone whose world rotation it takes, the SMPL-X child joint its bone points to)
MAP = {
    0: ("root", None), 1: ("lfemur", 4), 2: ("rfemur", 5), 3: ("lowerback", 6), 4: ("ltibia", 7),
    5: ("rtibia", 8), 6: ("upperback", 9), 7: ("lfoot", 10), 8: ("rfoot", 11), 9: ("thorax", 12),
    10: ("ltoes", None), 11: ("rtoes", None), 12: ("lowerneck", 15), 13: ("lclavicle", 16),
    14: ("rclavicle", 17), 15: ("upperneck", None), 16: ("lhumerus", 18), 17: ("rhumerus", 19),
    18: ("lradius", 20), 19: ("rradius", 21), 20: ("lhand", None), 21: ("rhand", None),
}
# The clips: (name, subject, trial, how to cut it)
CLIPS = [
    ("walk", "69", "69_01", "cycle"),       # walk forward: one steady cycle, looped
    ("sit", "113", "113_15", "sit"),        # sit in a chair ...
    ("stand", "113", "113_15", "stand"),    # ... and get up
    ("pick", "69", "69_72", "pick"),        # walk up to an object, bend, pick it up (left hand)
    ("idle", "69", "69_01", "idle"),        # standing still before the walk
]
FPS = 30


def euler(ax: float, ay: float, az: float) -> np.ndarray:
    """XYZ Euler (degrees) as ASF/AMC use it: R = Rz Ry Rx."""
    x, y, z = np.deg2rad([ax, ay, az])
    cx, sx, cy, sy, cz, sz = math.cos(x), math.sin(x), math.cos(y), math.sin(y), math.cos(z), math.sin(z)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz @ ry @ rx


def read_asf(path: Path) -> dict:
    lines = [ln.strip() for ln in path.read_text(errors="ignore").splitlines()]
    bones, hier, unit, i = {}, {}, 1.0, 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("length") and unit == 1.0 and not bones:
            unit = 1.0 / float(ln.split()[1]) * INCH
        if ln == "begin" and ":hierarchy" not in lines[i - 1]:
            b = {"dof": []}
            i += 1
            while lines[i] != "end":
                p = lines[i].split()
                if p[0] == "name":
                    b["name"] = p[1]
                elif p[0] == "direction":
                    b["dir"] = np.array([float(v) for v in p[1:4]])
                elif p[0] == "length":
                    b["len"] = float(p[1]) * unit
                elif p[0] == "axis":
                    b["C"] = euler(*[float(v) for v in p[1:4]])
                elif p[0] == "dof":
                    b["dof"] = p[1:]
                i += 1
            bones[b["name"]] = b
        if ln == ":hierarchy":
            i += 2
            while lines[i] != "end":
                p = lines[i].split()
                for c in p[1:]:
                    hier[c] = p[0]
                i += 1
        i += 1
    bones["root"] = {"name": "root", "dir": np.zeros(3), "len": 0.0, "C": np.eye(3), "dof": []}
    order, seen = [], {"root"}
    while len(order) < len(hier):          # parents first
        for c, p in hier.items():
            if c not in seen and p in seen:
                order.append(c)
                seen.add(c)
    return {"bones": bones, "parent": hier, "order": order, "unit": unit}


def read_amc(path: Path) -> list[dict]:
    frames, cur = [], None
    for ln in path.read_text(errors="ignore").splitlines():
        p = ln.split()
        if not p or p[0].startswith(("#", ":")):
            continue
        if len(p) == 1 and p[0].isdigit():
            cur = {}
            frames.append(cur)
        elif cur is not None:
            cur[p[0]] = [float(v) for v in p[1:]]
    return frames


def fk(asf: dict, fr: dict) -> tuple[dict, dict]:
    """World rotation (relative to rest) and the END position of every bone (root: its origin)."""
    B, unit = asf["bones"], asf["unit"]
    r = fr["root"]
    M = {"root": euler(*r[3:6])}
    P = {"root": np.array(r[:3]) * unit}
    for name in asf["order"]:
        b, par = B[name], asf["parent"][name]
        vals = dict(zip(b["dof"], fr.get(name, [])))
        R = euler(vals.get("rx", 0.0), vals.get("ry", 0.0), vals.get("rz", 0.0))
        M[name] = M[par] @ b["C"] @ R @ b["C"].T
        P[name] = P[par] + b["len"] * (M[name] @ b["dir"])
    return M, P


def quat(m: np.ndarray) -> np.ndarray:
    """Rotation matrix -> [x, y, z, w] (w >= 0)."""
    t = np.trace(m)
    if t > 0:
        s = 0.5 / math.sqrt(t + 1)
        q = [(m[2, 1] - m[1, 2]) * s, (m[0, 2] - m[2, 0]) * s, (m[1, 0] - m[0, 1]) * s, 0.25 / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2 * math.sqrt(1 + m[0, 0] - m[1, 1] - m[2, 2])
        q = [0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    elif m[1, 1] > m[2, 2]:
        s = 2 * math.sqrt(1 + m[1, 1] - m[0, 0] - m[2, 2])
        q = [(m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    else:
        s = 2 * math.sqrt(1 + m[2, 2] - m[0, 0] - m[1, 1])
        q = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s]
    q = np.array(q)
    q /= np.linalg.norm(q)
    return -q if q[3] < 0 else q


def roty(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def trial(asf: dict, amc: list[dict], fps_in: int = 120) -> dict:
    """Every frame at FPS: rotations, the hip centre, ankles, toes, wrists, knees (CMU world, m)."""
    step = fps_in // FPS
    out = {"M": [], "hip": [], "ank": [], "toe": [], "wr": [], "knee": []}
    for fr in amc[::step]:
        M, P = fk(asf, fr)
        out["M"].append(M)
        out["hip"].append((P["lhipjoint"] + P["rhipjoint"]) / 2)
        out["ank"].append([P["ltibia"], P["rtibia"]])
        out["toe"].append([P["lfoot"], P["rfoot"]])
        out["wr"].append([P["lradius"], P["rradius"]])
        out["knee"].append([P["lfemur"], P["rfemur"]])
    for k in ("hip", "ank", "toe", "wr", "knee"):
        out[k] = np.array(out[k])
    out["n"] = len(out["M"])
    return out


def heading(T: dict, i: int) -> float:
    """The body's facing at frame i: +Z of the pelvis rotation, flattened (yaw about +Y)."""
    f = T["M"][i]["root"] @ np.array([0.0, 0, 1])
    return math.atan2(f[0], f[2])


def contacts(T: dict, floor: float, speed_ok: float = 0.25) -> np.ndarray:
    """Foot i planted at a frame: its lowest point (toe or ankle) near the floor and it is slow."""
    n = T["n"]
    c = np.zeros((n, 2), bool)
    for i in range(2):
        low = np.minimum(T["ank"][:, i, 1] - ANKLE_H, T["toe"][:, i, 1]) - floor
        v = np.zeros(n)
        v[1:] = np.linalg.norm(np.diff(T["ank"][:, i, [0, 2]], axis=0), axis=1) * FPS
        c[:, i] = (low < 0.05) & (v < speed_ok)
    return c


ANKLE_H = 0.08


def pack(T: dict, a: int, b: int, yaw: float, origin: np.ndarray, floor: float, extra: dict | None = None) -> dict:
    """Frames a..b-1 in the clip's heading frame (origin on the floor, facing +Z)."""
    R = roty(-yaw)
    q = []
    for i in range(a, b):
        for j in range(22):
            q.extend(quat(R @ T["M"][i][MAP[j][0]]))
    q = np.clip(np.round(np.array(q) * 32767), -32767, 32767).astype("<i2")

    def pts(arr):
        p = (arr[a:b] - origin) @ R.T
        p[..., 1] = arr[a:b][..., 1] - floor
        return np.round(p, 4).tolist()
    c = contacts(T, floor)[a:b]
    clip = {"n": b - a, "fps": FPS, "q": base64.b64encode(q.tobytes()).decode(),
            "hip": pts(T["hip"]), "ank": pts(T["ank"]), "wr": pts(T["wr"]), "knee": pts(T["knee"]),
            "toe": pts(T["toe"]), "c": [int(x[0]) | (int(x[1]) << 1) for x in c]}
    clip.update(extra or {})
    return clip


def floor_of(T: dict) -> float:
    return float(np.percentile(np.minimum(T["toe"][:, :, 1], T["ank"][:, :, 1] - ANKLE_H), 2))


def cut_cycle(T: dict) -> dict:
    """One steady walk cycle from left heel strike to the next, in the middle of the trial."""
    floor = floor_of(T)
    c = contacts(T, floor, 0.6)
    on = [i for i in range(1, T["n"]) if c[i, 0] and not c[i - 1, 0]]
    mid = [i for i in on if 0.25 * T["n"] < i < 0.8 * T["n"]]
    a, b = mid[0], next(i for i in on if i > mid[0] + 10)
    d = T["hip"][b] - T["hip"][a]
    yaw = math.atan2(d[0], d[2])
    stride = float(math.hypot(d[0], d[2]))
    clip = pack(T, a, b, yaw, T["hip"][a] * [1, 0, 1], floor, {"loop": True, "stride": round(stride, 4)})
    # Take the forward travel out of the positions: what stays is the sway relative to steady motion.
    n = b - a
    for k in ("hip", "ank", "wr", "knee", "toe"):
        arr = np.array(clip[k])
        arr[..., 2] -= (np.arange(n) / n * stride).reshape((n,) + (1,) * (arr.ndim - 2))
        clip[k] = np.round(arr, 4).tolist()
    clip["c"] = [int(x[0]) | (int(x[1]) << 1) for x in contacts(T, floor, 1.6)[a:b]]
    return clip


def cut_sit(T: dict, which: str) -> dict:
    floor = floor_of(T)
    h = T["hip"][:, 1] - floor
    stand, seat = np.percentile(h, 95), np.percentile(h, 5)
    lo = h < seat + 0.25 * (stand - seat)
    hi = h > stand - 0.10 * (stand - seat)
    pitch = [math.degrees(math.acos(min(1.0, (M["thorax"] @ np.array([0.0, 1, 0]))[1]))) for M in T["M"]]
    if which == "sit":
        i_low = int(np.argmax(lo))                              # first seated frame
        a = i_low                                               # back to upright (people bend first)
        while a > 0 and (pitch[a] > 14 or i_low - a < int(0.4 * FPS)):
            a -= 1
        b = min(T["n"], i_low + int(0.6 * FPS))
        yaw = heading(T, min(T["n"] - 1, i_low + 10))           # facing as seated (the chair's)
        feet = (T["ank"][a, 0] + T["ank"][a, 1]) / 2
    else:
        i_low = int(len(lo) - 1 - np.argmax(lo[::-1]))           # last seated frame
        a = max(0, i_low - int(0.5 * FPS))
        up = next(i for i in range(i_low, T["n"]) if hi[i])
        b = min(T["n"], next((i for i in range(up, T["n"]) if pitch[i] < 12), up) + int(0.1 * FPS))
        yaw = heading(T, a)
        feet = (T["ank"][b - 1, 0] + T["ank"][b - 1, 1]) / 2
    return pack(T, a, b, yaw, feet * [1, 0, 1], floor, {"loop": False})


def cut_pick(T: dict) -> dict:
    """From standing still in front of the object, down to the grasp (lowest wrist), back up."""
    floor = floor_of(T)
    w = np.minimum(T["wr"][:, 0, 1], T["wr"][:, 1, 1])
    g = int(np.argmin(w))
    v = np.zeros(T["n"])
    v[1:] = np.linalg.norm(np.diff(T["hip"][:, [0, 2]], axis=0), axis=1) * FPS
    a = g
    while a > 0 and not (v[a] > 0.35):
        a -= 1
    a = min(g - int(0.5 * FPS), a + int(0.15 * FPS))
    b = g
    while b < T["n"] - 1 and not (v[b] > 0.35 and T["hip"][b, 1] - floor > 0.85 * (T["hip"][a, 1] - floor)):
        b += 1
    b = min(T["n"], b)
    hand = 0 if T["wr"][g, 0, 1] < T["wr"][g, 1, 1] else 1
    feet = (T["ank"][a, 0] + T["ank"][a, 1]) / 2
    yaw = heading(T, a)
    return pack(T, a, b, yaw, feet * [1, 0, 1], floor, {"loop": False, "grasp": g - a, "hand": hand})


def cut_idle(T: dict) -> dict:
    floor = floor_of(T)
    v = np.zeros(T["n"])
    v[1:] = np.linalg.norm(np.diff(T["hip"][:, [0, 2]], axis=0), axis=1) * FPS
    b = int(np.argmax(v > 0.15))
    a = 0
    feet = (T["ank"][a, 0] + T["ank"][a, 1]) / 2
    return pack(T, a, max(b, 2), heading(T, a), feet * [1, 0, 1], floor, {"loop": False})


def main(src: Path, out: Path) -> None:
    cache: dict[str, dict] = {}
    asfs: dict[str, dict] = {}
    res = {"version": 1, "fps": FPS, "joints": 22,
           "source": "CMU Graphics Lab Motion Capture Database, mocap.cs.cmu.edu (subjects 69, 113)",
           "clips": {}, "rest": {}, "leg": {}}
    for name, subj, tri, how in CLIPS:
        asf = asfs.setdefault(subj, read_asf(src / f"{subj}.asf"))
        T = cache.setdefault(tri, trial(asf, read_amc(src / f"{tri}.amc")))
        clip = {"cycle": cut_cycle, "pick": cut_pick, "idle": cut_idle}.get(how)
        clip = clip(T) if clip else cut_sit(T, how)
        clip["subject"] = subj
        res["clips"][name] = clip
        B = asf["bones"]
        res["leg"][subj] = round(B["lfemur"]["len"] + B["ltibia"]["len"], 4)
        res["rest"][subj] = {str(j): np.round(B[b]["dir"], 4).tolist() for j, (b, c) in MAP.items() if c is not None}
        print(name, tri, clip["n"], "frames", {k: clip[k] for k in ("stride", "grasp", "hand") if k in clip})
    out.write_text(json.dumps(res, separators=(",", ":")))
    print(out, out.stat().st_size, "bytes")


if __name__ == "__main__":
    here = Path(__file__).resolve().parents[2] / "src/litereality_agent/room_ops/roomcall/web/motions.json"
    main(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else here)
