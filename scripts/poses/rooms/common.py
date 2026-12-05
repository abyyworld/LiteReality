"""Shared bits of the two-arm room build (fit_world -> depth_moge -> triangulate -> build_scan -> instant_view).

Two scan folders that differ ONLY in camera poses and focal length:

    vipe   ~/LiteReality-scans/atrium_video_vipe    poses_vipe.json         fx 1536.69
    droid  ~/LiteReality-scans/atrium_video_droid   poses_droid_f1604.json  fx 1604

Both use cx, cy = 540, 960 at 1080 x 1920, the principal point both methods assumed (ViPE's own
note: "cx=540.0 cy=960.0"; DROID was given cx=540, cy=960), in their OpenCV convention (pixel
centres at integer coordinates, the same as ARKit's and the scan format's `intrinsics`).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
BENCH = Path("~/LiteReality-scans/poses_bench/atrium").expanduser()
SCANS = Path("~/LiteReality-scans").expanduser()
TARGET = SCANS / "atrium_1059"           # the ARKit world gt.json is in
PHONE = SCANS / "atrium_phone"           # the old video scan: layout and RoomPlan copied from it
RESULTS = REPO / "results/poses/rooms"
W, H = 1080, 1920
CX, CY = 540.0, 960.0                    # both methods' principal point (OpenCV / ARKit convention)
DEPTH_SIZE = (144, 256)                  # depth_/conf_ PNGs (W, H), as atrium_phone
VIEW_DEPTH_M = 2.0                       # the Sim3 fit's lever arm (see fit_sim3)

ARMS = {
    "vipe": {"poses": "poses_vipe.json", "scan": SCANS / "atrium_video_vipe"},
    "droid": {"poses": "poses_droid_f1604.json", "scan": SCANS / "atrium_video_droid"},
}
CV_TO_GL4 = np.diag([1.0, -1.0, -1.0, 1.0])


def load_poses(name: str) -> dict:
    return json.loads((BENCH / name).read_text())


def K_of(fx: float) -> np.ndarray:
    return np.array([[fx, 0.0, CX], [0.0, fx, CY], [0.0, 0.0, 1.0]])


def umeyama(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """s, R, t with dst ~ s R src + t (least squares; scripts/poses/score.py's)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    a, b = src - mu_s, dst - mu_d
    cov = b.T @ a / len(src)
    u, d, vt = np.linalg.svd(cov)
    sign = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[2, 2] = -1
    r = u @ sign @ vt
    var = (a ** 2).sum() / len(src)
    s = float(np.trace(np.diag(d) @ sign) / var)
    return s, r, mu_d - s * r @ mu_s


def sim3_matrix(s: float, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = s * R
    T[:3, 3] = t
    return T


def apply_pose(T: np.ndarray, c2w: np.ndarray) -> np.ndarray:
    """A camera -> world pose moved by the similarity T (rotation kept orthonormal)."""
    s = np.cbrt(np.linalg.det(T[:3, :3]))
    out = np.eye(4)
    out[:3, :3] = (T[:3, :3] / s) @ c2w[:3, :3]
    out[:3, 3] = T[:3, :3] @ c2w[:3, 3] + T[:3, 3]
    return out


def rot_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    d = Ra.T @ Rb
    return float(np.degrees(np.arccos(np.clip((np.trace(d) - 1) / 2, -1, 1))))


def _view_points(P: np.ndarray, D: float) -> np.ndarray:
    """Each camera's centre and the points D ahead of it along its z, x and y axes."""
    C = P[:, :3, 3]
    return np.concatenate([C, C + D * P[:, :3, 2], C + D * P[:, :3, 0], C + D * P[:, :3, 1]])


def residuals(T: np.ndarray, E: np.ndarray, G: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    moved = np.stack([apply_pose(T, e) for e in E])
    pos = np.linalg.norm(moved[:, :3, 3] - G[:, :3, 3], axis=1)
    rot = np.array([rot_deg(g[:3, :3], m[:3, :3]) for g, m in zip(G, moved)])
    return pos, rot


def fit_sim3(E: np.ndarray, G: np.ndarray, D: float = VIEW_DEPTH_M, rounds: int = 5,
             reject: float = 3.0) -> dict:
    """The similarity T (world_gt <- world_method) for camera poses E onto G (c2w, OpenCV axes).

    Umeyama on the camera centres alone leaves the rotation poorly pinned by the reference's
    small spread of camera centres (0.2-0.4 m std): it disagrees with the cameras' own
    orientations by 2.4-3.5 deg here, i.e. 10-18 cm at 3 m. So the fit is Umeyama on 'view
    points': each camera's centre and the points D metres ahead / right / down of it (D/s in
    the method's units), which weighs a rotation error at a scene distance of D against a
    position error. Robust: cameras whose combined error hypot(pos, rot * D) exceeds `reject` x
    the median are left out and the fit repeated."""
    s, R, t = umeyama(E[:, :3, 3], G[:, :3, 3])
    T_centres = sim3_matrix(s, R, t)
    keep = np.ones(len(E), bool)
    for _ in range(rounds):
        s, R, t = umeyama(_view_points(E[keep], D / s), _view_points(G[keep], D))
        T = sim3_matrix(s, R, t)
        pos, rot = residuals(T, E, G)
        comb = np.hypot(pos, np.radians(rot) * D)
        new = comb <= reject * np.median(comb)
        if (new == keep).all():
            break
        keep = new
    pc, rc = residuals(T_centres, E, G)
    return {"T": T, "scale": s, "keep": keep, "pos": pos, "rot": rot, "comb": comb,
            "centres_only": {"T": T_centres, "pos": pc, "rot": rc}}


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=1) + "\n")
    tmp.replace(path)
