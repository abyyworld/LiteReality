"""Webcam tracking (track.py's npz) -> per-frame SMPL-X local rotations for an LHM++ body (LRAV
skeleton: joints 0..21 body, 22 jaw, 23/24 eyes, 25..39 left hand, 40..54 right hand), seated on
a chair of the room (AvatarPilot-style: arms, head and hands one-to-one from the tracker, hips and
legs replaced by a seated pose whose feet reach the floor).

Conventions: canonical body frame = SMPL-X (metres, +Y up, faces +Z, +X the person's LEFT).
MediaPipe world/image coordinates (x right, y down, z away from... toward the camera is negative)
of an unmirrored webcam map to canonical as (x, -y, -z): the person faces the camera.

Pure numpy; imported by the Modal render function too.
"""
from __future__ import annotations

import numpy as np

# SMPL-X hand order in the LRAV file: index, middle, pinky, ring, thumb (3 joints each).
HAND_CHAINS = {"index": (5, 6, 7, 8), "middle": (9, 10, 11, 12), "pinky": (17, 18, 19, 20),
               "ring": (13, 14, 15, 16), "thumb": (1, 2, 3, 4)}
HAND_ORDER = ("index", "middle", "pinky", "ring", "thumb")
L_HAND0, R_HAND0 = 25, 40


# ---------------------------------------------------------------- rotation helpers
def unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-9)


def rotvec_to_mat(v):
    v = np.asarray(v, float).reshape(3)
    a = np.linalg.norm(v)
    if a < 1e-12:
        return np.eye(3)
    k = v / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def mat_to_rotvec(R):
    R = np.asarray(R, float)
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    a = np.arccos(c)
    if a < 1e-9:
        return np.zeros(3)
    if np.pi - a < 1e-4:   # near 180 degrees
        w, V = np.linalg.eigh((R + np.eye(3)) / 2)
        return V[:, np.argmax(w)] * a
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(a))
    return v * a


def swing(a, b):
    """Smallest rotation taking direction a to direction b."""
    a, b = unit(a), unit(b)
    ax = np.cross(a, b)
    s, c = np.linalg.norm(ax), float(np.dot(a, b))
    if s < 1e-9:
        if c > 0:
            return np.eye(3)
        p = unit(np.cross(a, [1, 0, 0] if abs(a[0]) < 0.9 else [0, 1, 0]))
        return rotvec_to_mat(p * np.pi)
    return rotvec_to_mat(ax / s * np.arctan2(s, c))


def frame(a, c):
    """Orthonormal frame with first axis a and second axis c made orthogonal to it."""
    a = unit(a)
    c = unit(c - np.dot(c, a) * a)
    return np.stack([a, c, np.cross(a, c)], 1)


def mat_to_quat(R):
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2
    y = np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2
    z = np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2
    x = np.copysign(x, R[2, 1] - R[1, 2])
    y = np.copysign(y, R[0, 2] - R[2, 0])
    z = np.copysign(z, R[1, 0] - R[0, 1])
    return np.array([x, y, z, w])


def quat_to_mat(q):
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def smooth_rotations(local: np.ndarray, sigma: float) -> np.ndarray:
    """(T, J, 3) rotation vectors -> the same, Gaussian-filtered in time on quaternions."""
    if sigma <= 0:
        return local
    T, J, _ = local.shape
    r = int(3 * sigma) + 1
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    out = np.zeros_like(local)
    for j in range(J):
        q = np.stack([mat_to_quat(rotvec_to_mat(local[t, j])) for t in range(T)])
        for t in range(1, T):
            if np.dot(q[t], q[t - 1]) < 0:
                q[t] = -q[t]
        qp = np.pad(q, ((r, r), (0, 0)), mode="edge")
        qs = np.stack([(qp[t:t + 2 * r + 1] * k[:, None]).sum(0) for t in range(T)])
        out[:, j] = [mat_to_rotvec(quat_to_mat(x)) for x in qs]
    return out


def smooth_points(x: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian filter along axis 0, NaN-aware (NaN frames are filled from neighbours)."""
    x = np.array(x, float)
    T = len(x)
    flat = x.reshape(T, -1)
    for c in range(flat.shape[1]):
        col = flat[:, c]
        ok = np.isfinite(col)
        if ok.sum() == 0:
            continue
        col[~ok] = np.interp(np.nonzero(~ok)[0], np.nonzero(ok)[0], col[ok])
    if sigma <= 0:
        return flat.reshape(x.shape)
    r = int(3 * sigma) + 1
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    p = np.pad(flat, ((r, r), (0, 0)), mode="edge")
    out = np.stack([(p[t:t + 2 * r + 1] * k[:, None]).sum(0) for t in range(T)])
    return out.reshape(x.shape)


def to_canon(p):
    p = np.asarray(p, float)
    return np.stack([p[..., 0], -p[..., 1], -p[..., 2]], -1)


# ---------------------------------------------------------------- forward kinematics
def global_rotations(local: np.ndarray, parents) -> np.ndarray:
    G = np.zeros((len(parents), 3, 3))
    for j, p in enumerate(parents):
        L = rotvec_to_mat(local[j])
        G[j] = L if p < 0 else G[p] @ L
    return G


def joint_positions(local, parents, rest):
    G = global_rotations(local, parents)
    P = np.zeros((len(parents), 3))
    for j, p in enumerate(parents):
        P[j] = rest[j] if p < 0 else P[p] + G[p] @ (rest[j] - rest[p])
    return P, G


# ---------------------------------------------------------------- seated legs
def seated_legs(knee: float = 1.5, spread: float = 0.12) -> dict[int, np.ndarray]:
    out = {}
    for hip, kn, s in ((1, 4, 1.0), (2, 5, -1.0)):
        out[hip] = mat_to_rotvec(rotvec_to_mat([0, s * spread, 0]) @ rotvec_to_mat([-1.5, 0, 0]))
        out[kn] = np.array([knee, 0.0, 0.0])
    return out


# ---------------------------------------------------------------- retarget
def retarget(track: dict, rest: np.ndarray, parents, *, sigma: float = 1.5,
             lean: float = 0.06, depth_damp: float = 0.5) -> dict:
    """Per-frame local rotation vectors (T, J, 3) for the upper body, head and hands, plus
    diagnostics (which hand was tracked in which frame)."""
    rest = np.asarray(rest, float)
    J = len(parents)
    p3 = smooth_points(to_canon(track["pose3d"]), sigma)          # (T, 33, 3) metres
    T = len(p3)
    vis = track["pose2d"][..., 3]
    face = track["face2d"]                                         # pixels + z
    hand3 = track["hand3d"]                                        # (T, 2, 21, 3), 0 = person's L
    hand_ok = track["hand_ok"].astype(bool)
    # re-assign hands by nearest pose wrist in the image (handedness labels can flip)
    h2 = track["hand2d"]
    for t in range(T):
        for s in range(2):
            if not hand_ok[t, s]:
                continue
            w = h2[t, s, 0, :2]
            dl = np.linalg.norm(w - track["pose2d"][t, 15, :2])
            dr = np.linalg.norm(w - track["pose2d"][t, 16, :2])
            want = 0 if dl < dr else 1
            if want != s and not hand_ok[t, want]:
                hand3[t, want], hand_ok[t, want] = hand3[t, s], True
                hand_ok[t, s] = False
    local = np.zeros((T, J, 3))
    legs = seated_legs()
    up0 = np.array([0, 1.0, 0])
    arms = {"L": (16, 18, 20, 11, 13, 15, L_HAND0, 0), "R": (17, 19, 21, 12, 14, 16, R_HAND0, 1)}
    face_up = None
    for t in range(T):
        P = p3[t]
        # torso: shoulder line gives yaw and roll, a fixed small forward lean
        s = P[11] - P[12]
        Gt = frame(s, up0) @ frame(np.array([1.0, 0, 0]), up0).T
        Gt = Gt @ rotvec_to_mat([lean, 0, 0])
        part = mat_to_rotvec(Gt) / 3
        for j in (3, 6, 9):
            local[t, j] = part
        for j, v in legs.items():
            local[t, j] = v
        G = global_rotations(local[t], parents)
        Gs3 = G[9]
        # head from the face mesh (eye corners and forehead-chin), in canonical axes
        if np.isfinite(face[t]).all():
            f = to_canon(face[t])
            right = f[263] - f[33]          # person's right eye corner -> left eye corner
            up = f[10] - f[152]             # chin -> forehead
            Gh = frame(right, up) @ frame(np.array([1.0, 0, 0]), up0).T
            rel = mat_to_rotvec(Gs3.T @ Gh)
            local[t, 12] = rel * 0.4
            local[t, 15] = rel * 0.6
        # arms
        for side, (sh, el, wr, ms, me, mw, h0, hi) in arms.items():
            # MediaPipe's world depth of the arms is exaggerated for a desk webcam (hands in
            # front of the chest come out half a metre forward); damp the depth part.
            dmp = np.array([1.0, 1.0, depth_damp])
            u, fdir = unit((P[me] - P[ms]) * dmp), unit((P[mw] - P[me]) * dmp)
            u0 = unit(rest[el] - rest[sh])
            f0 = unit(rest[wr] - rest[el])
            b = fdir - np.dot(fdir, u) * u
            if np.linalg.norm(b) < 0.15:
                b = np.array([0, 0, 1.0]) - u[2] * u
            Gp = G[parents[sh]]
            Gu = frame(u, b) @ frame(u0, np.array([0, 0, 1.0])).T
            local[t, sh] = mat_to_rotvec(Gp.T @ Gu)
            Ge = swing(Gu @ f0, fdir) @ Gu
            local[t, el] = mat_to_rotvec(Gu.T @ Ge)
            # hand: wrist orientation and finger bones when the hand tracker saw it
            if hand_ok[t, hi]:
                H = to_canon(hand3[t, hi])
                mid = h0 + 3 * HAND_ORDER.index("middle")
                idx = h0 + 3 * HAND_ORDER.index("index")
                pky = h0 + 3 * HAND_ORDER.index("pinky")
                Gw = frame(H[9] - H[0], H[5] - H[17]) @ frame(rest[mid] - rest[wr],
                                                               rest[idx] - rest[pky]).T
                local[t, wr] = mat_to_rotvec(Ge.T @ Gw)
                for k, name in enumerate(HAND_ORDER):
                    a, b1, c, d = HAND_CHAINS[name]
                    j1 = h0 + 3 * k
                    js = (j1, j1 + 1, j1 + 2)
                    rdir = [rest[js[1]] - rest[js[0]], rest[js[2]] - rest[js[1]],
                            rest[js[2]] - rest[js[1]]]
                    tdir = [H[b1] - H[a], H[c] - H[b1], H[d] - H[c]]
                    Gpar = Gw
                    for jj, r0, td in zip(js, rdir, tdir):
                        Gj = swing(Gpar @ r0, td) @ Gpar
                        local[t, jj] = mat_to_rotvec(Gpar.T @ Gj)
                        Gpar = Gj
            else:
                curl = 0.35 if side == "L" else -0.35
                for k in range(4):         # fingers relaxed, thumb at rest
                    for m in range(3):
                        local[t, h0 + 3 * k + m] = [0, 0, -curl]
    local = smooth_rotations(local, sigma)
    return {"local": local, "hand_ok": hand_ok, "wrist_vis": vis[:, 15:17]}


def seat_transform(seat, front, pelvis_offset, pelvis_rest) -> np.ndarray:
    """4x4 canonical -> world (z up) that puts the canonical pelvis joint (after posing) on the
    chair: faces `front` (horizontal), `pelvis_offset` = (back, up) metres from the seat centre."""
    f = unit(np.array([front[0], front[1], 0.0]))
    z = np.array([0, 0, 1.0])
    R = np.stack([np.cross(z, f), z, f], 1)
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = (np.asarray(seat, float) - f * pelvis_offset[0] + z * pelvis_offset[1]
                - R @ np.asarray(pelvis_rest, float))
    return M


# ---------------------------------------------------------------- keypoints for maps
JOINT_NAMES = ["Pelvis", "L_Hip", "R_Hip", "Spine_1", "L_Knee", "R_Knee", "Spine_2", "L_Ankle",
               "R_Ankle", "Spine_3", "L_Foot", "R_Foot", "Neck", "L_Collar", "R_Collar", "Head",
               "L_Shoulder", "R_Shoulder", "L_Elbow", "R_Elbow", "L_Wrist", "R_Wrist", "Jaw",
               "L_Eye", "R_Eye"] + [f"{s}_{f}_{k}" for s in "LR" for f in
                                    ("Index", "Middle", "Pinky", "Ring", "Thumb") for k in (1, 2, 3)]
KEYPOINTS = JOINT_NAMES + ["nose", "L_ear", "R_ear"] + \
    [f"{s}_hand{k}" for s in "LR" for k in range(21)]
# OpenPose hand order: wrist, thumb 1-4, index 5-8, middle 9-12, ring 13-16, pinky 17-20
_OP_FINGERS = ("Thumb", "Index", "Middle", "Ring", "Pinky")


def keypoints(local, parents, rest) -> np.ndarray:
    """(len(KEYPOINTS), 3) canonical points of a posed body."""
    rest = np.asarray(rest, float)
    Pj, G = joint_positions(local, parents, rest)
    ix = {n: i for i, n in enumerate(JOINT_NAMES)}
    head = ix["Head"]

    def on_head(p_rest):
        return Pj[head] + G[head] @ (np.asarray(p_rest) - rest[head])
    eyes = (rest[ix["L_Eye"]] + rest[ix["R_Eye"]]) / 2
    extra = [on_head(eyes + [0, -0.035, 0.035]),
             on_head(rest[head] + [0.075, 0.03, -0.01]),
             on_head(rest[head] + [-0.075, 0.03, -0.01])]
    hands = []
    for s in "LR":
        pts = [Pj[ix[f"{s}_Wrist"]]]
        for f in _OP_FINGERS:
            j = [ix[f"{s}_{f}_{k}"] for k in (1, 2, 3)]
            tip = Pj[j[2]] + (Pj[j[2]] - Pj[j[1]]) * 0.9
            pts += [Pj[j[0]], Pj[j[1]], Pj[j[2]], tip]
        hands += pts
    return np.concatenate([Pj, np.array(extra), np.array(hands)], 0)
