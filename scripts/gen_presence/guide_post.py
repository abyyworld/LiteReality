"""Guide post-processing (CPU, in the Modal container): the sender's real face composited onto the
rendered body's head, an OpenPose-style skeleton map, depth and normal maps, and mp4s.

Reads /data/<run>/{rgb,bg,mask}/NNNN.* and render.npz (joints2d: pose.KEYPOINTS in pixels plus
camera depth), writes face/, skel/, depthvis/, normal/, input/ and *.mp4 next to them.
"""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378,
             400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54,
             103, 67, 109]
OP18 = ["nose", "neck", "R_Shoulder", "R_Elbow", "R_Wrist", "L_Shoulder", "L_Elbow", "L_Wrist",
        "R_Hip", "R_Knee", "R_Ankle", "L_Hip", "L_Knee", "L_Ankle", "R_Eye", "L_Eye", "R_ear",
        "L_ear"]
LIMBS = [(1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (1, 8), (8, 9), (9, 10), (1, 11),
         (11, 12), (12, 13), (1, 0), (0, 14), (14, 16), (0, 15), (15, 17)]
COLORS = [(255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0), (170, 255, 0), (85, 255, 0),
          (0, 255, 0), (0, 255, 85), (0, 255, 170), (0, 255, 255), (0, 170, 255), (0, 85, 255),
          (0, 0, 255), (85, 0, 255), (170, 0, 255), (255, 0, 255), (255, 0, 170), (255, 0, 85)]
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10),
              (10, 11), (11, 12), (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18),
              (18, 19), (19, 20)]


def read_clip(clip: bytes) -> list[np.ndarray]:
    with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
        f.write(clip)
        f.flush()
        cap = cv2.VideoCapture(f.name)
        out = []
        while True:
            ok, x = cap.read()
            if not ok:
                break
            out.append(x)
    return out


def similarity(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """2x3 similarity (scale, rotation, shift) taking the 2 points src to dst."""
    vs, vd = src[1] - src[0], dst[1] - dst[0]
    scale = np.linalg.norm(vd) / max(np.linalg.norm(vs), 1e-6)
    ang = np.arctan2(vd[1], vd[0]) - np.arctan2(vs[1], vs[0])
    A = scale * np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    return np.hstack([A, (dst[0] - A @ src[0])[:, None]])


def color_transfer(src, ref, mask, strength=0.6):
    """Move src's LAB mean (and half its spread) inside mask toward ref's."""
    m = mask > 0.5
    if m.sum() < 50:
        return src
    a = cv2.cvtColor(src, cv2.COLOR_BGR2LAB).astype(np.float32)
    b = cv2.cvtColor(ref, cv2.COLOR_BGR2LAB).astype(np.float32)
    out = a.copy()
    for c in range(3):
        ms, ss = a[..., c][m].mean(), a[..., c][m].std() + 1e-3
        mr, sr = b[..., c][m].mean(), b[..., c][m].std() + 1e-3
        tgt = (a[..., c] - ms) * (0.5 + 0.5 * sr / ss) + mr
        out[..., c] = a[..., c] * (1 - strength) + tgt * strength
    return cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def face_composite(guide, mask, webcam, lm, eyes_dst, tone=0.5):
    """Paste the webcam face (MediaPipe landmarks `lm`, pixels) onto `guide` with its irises on
    `eyes_dst` ((R_eye, L_eye) pixels in the guide)."""
    H, W = guide.shape[:2]
    src_eyes = np.array([lm[468, :2], lm[473, :2]])
    A = similarity(src_eyes, np.asarray(eyes_dst, float))
    warped = cv2.warpAffine(webcam, A, (W, H), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REFLECT)
    poly = lm[FACE_OVAL, :2]
    c = poly.mean(0)
    poly = c + (poly - c) * np.array([0.90, 0.94])
    m = np.zeros(webcam.shape[:2], np.float32)
    cv2.fillPoly(m, [poly.astype(np.int32)], 1.0)
    mw = cv2.warpAffine(m, A, (W, H), flags=cv2.INTER_LINEAR)
    face_px = np.linalg.norm(eyes_dst[1] - eyes_dst[0]) * 2.5
    k = max(3, int(face_px * 0.15) | 1)
    mw = cv2.GaussianBlur(cv2.erode(mw, np.ones((3, 3))), (k, k), 0)
    mw = mw * np.clip(cv2.GaussianBlur(mask, (5, 5), 0), 0, 1)
    warped = color_transfer(warped, guide, mw, tone)
    out = guide.astype(np.float32) * (1 - mw[..., None]) + warped.astype(np.float32) * mw[..., None]
    return np.clip(out, 0, 255).astype(np.uint8), mw


def draw_skeleton(H, W, kp: dict, hands, scale=1.0):
    img = np.zeros((H, W, 3), np.uint8)
    pts = [kp.get(n) for n in OP18]
    sw = max(2, int(4 * scale))
    for i, (a, b) in enumerate(LIMBS):
        if pts[a] is None or pts[b] is None:
            continue
        pa, pb = pts[a], pts[b]
        mx, my = (pa + pb) / 2
        L = np.linalg.norm(pa - pb)
        ang = np.degrees(np.arctan2(pa[1] - pb[1], pa[0] - pb[0]))
        poly = cv2.ellipse2Poly((int(mx), int(my)), (int(L / 2), sw), int(ang), 0, 360, 1)
        cv2.fillConvexPoly(img, poly, [int(c * 0.6) for c in COLORS[i][::-1]])
    for i, p in enumerate(pts):
        if p is not None:
            cv2.circle(img, (int(p[0]), int(p[1])), sw + 1, COLORS[i][::-1], -1)
    for h in hands:
        if h is None:
            continue
        for e, (a, b) in enumerate(HAND_EDGES):
            hsv = np.uint8([[[int(180 * e / len(HAND_EDGES)), 255, 255]]])
            col = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0].tolist()
            cv2.line(img, tuple(int(v) for v in h[a]), tuple(int(v) for v in h[b]), col,
                     max(1, sw // 2))
        for p in h:
            cv2.circle(img, tuple(int(v) for v in p), max(1, sw // 2), (0, 0, 255), -1)
    return img


def normals_from_depth(depth, K):
    H, W = depth.shape
    v, u = np.mgrid[0:H, 0:W].astype(np.float32)
    z = cv2.medianBlur(depth.astype(np.float32), 5)
    X = np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], -1)
    n = np.cross(np.gradient(X, axis=1), np.gradient(X, axis=0))
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
    n[n[..., 2] > 0] *= -1
    return ((n * np.array([1, -1, -1]) + 1) / 2 * 255).astype(np.uint8)


def write_mp4(d: Path, pattern: str, out: Path, fps: float):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", f"{fps}", "-i",
                    str(d / pattern), "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
                    "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", str(out)], check=True)


def build(d: Path, clip: bytes, track: bytes, fps: float, face: bool = True) -> dict:
    import io
    import pose as P
    tr = dict(np.load(io.BytesIO(track)))
    R = dict(np.load(d / "render.npz"))
    cam = read_clip(clip)
    j2d = R["joints2d"]
    depth = R["depth"].astype(np.float32)
    T = len(j2d)
    ix = {n: i for i, n in enumerate(P.KEYPOINTS)}
    for sub in ("face", "skel", "depthvis", "normal", "input", "face_alpha"):
        (d / sub).mkdir(exist_ok=True)
    Kh = R["K"].copy()
    Kh[:2] /= 2
    eye_px = []
    for t in range(T):
        g = cv2.imread(str(d / "rgb" / f"{t:04d}.jpg"))
        H, W = g.shape[:2]
        m = cv2.imread(str(d / "mask" / f"{t:04d}.png"), 0).astype(np.float32) / 255
        dz = depth[t]

        def vis(i):
            u, v, z = j2d[t, i]
            if not (0 <= u < W and 0 <= v < H and z > 0):
                return False
            zr = dz[min(int(v / 2), dz.shape[0] - 1), min(int(u / 2), dz.shape[1] - 1)]
            return z < zr + 0.3
        out, fa = g, np.zeros(g.shape[:2], np.float32)
        if face and tr["face_ok"][t] > 0:
            eyes = np.array([j2d[t, ix["R_Eye"], :2], j2d[t, ix["L_Eye"], :2]])
            out, fa = face_composite(g, m, cam[t], tr["face2d"][t], eyes)
            eye_px.append(float(np.linalg.norm(eyes[1] - eyes[0])))
        cv2.imwrite(str(d / "face_alpha" / f"{t:04d}.png"), (fa * 255).astype(np.uint8))
        cv2.imwrite(str(d / "face" / f"{t:04d}.jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, 95])
        kp = {}
        for n in OP18:
            if n == "neck":
                a, b = ix["L_Shoulder"], ix["R_Shoulder"]
                if vis(a) or vis(b):
                    kp[n] = (j2d[t, a, :2] + j2d[t, b, :2]) / 2
            elif vis(ix[n]):
                kp[n] = j2d[t, ix[n], :2]
        hands = []
        for side in "LR":
            ids = [ix[f"{side}_hand{k}"] for k in range(21)]
            hands.append(j2d[t, ids, :2] if vis(ids[0]) else None)
        cv2.imwrite(str(d / "skel" / f"{t:04d}.png"), draw_skeleton(H, W, kp, hands, W / 1280))
        inv = 1 / np.maximum(dz, 0.1)
        dv = cv2.applyColorMap((np.clip((inv - 0.15) / 0.85, 0, 1) * 255).astype(np.uint8),
                               cv2.COLORMAP_INFERNO)
        cv2.imwrite(str(d / "depthvis" / f"{t:04d}.jpg"), cv2.resize(dv, (W, H)))
        cv2.imwrite(str(d / "normal" / f"{t:04d}.jpg"),
                    cv2.resize(normals_from_depth(dz, Kh)[..., ::-1], (W, H)))
        cv2.imwrite(str(d / "input" / f"{t:04d}.jpg"), cv2.resize(cam[t], (W, H)))
    for name, pat in (("guide_rgb", "rgb/%04d.jpg"), ("guide_face", "face/%04d.jpg"),
                      ("bg", "bg/%04d.jpg"), ("mask", "mask/%04d.png"), ("skel", "skel/%04d.png"),
                      ("depth", "depthvis/%04d.jpg"), ("normal", "normal/%04d.jpg"),
                      ("input", "input/%04d.jpg"), ("face_alpha", "face_alpha/%04d.png")):
        write_mp4(d, pat, d / f"{name}.mp4", fps)
    return {"frames": T, "eye_dist_px_median": float(np.median(eye_px or [0]))}
