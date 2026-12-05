"""Wan2.2-Animate replacement inputs from our own guide (runs in the Wan container, cwd = the
preprocess folder of Wan2.2): the pose skeleton from Wan's own ViTPose-H on the rendered body,
the FACE crops from the real webcam (the preprocessor's crop rule on MediaPipe landmarks), and
the mask / background from our renderer (exact body mask, dilated; the clean room), so SAM2 is
not needed.

    python wan_prep.py RUN_DIR OUT_DIR CLIP.mp4 TRACK.npz REF.jpg [--src guide_face.mp4]
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
from human_visualization import draw_aapose_by_meta_new
from pose2d import Pose2d
from pose2d_utils import AAPoseMeta
from utils import resize_by_area


def read(path):
    cap = cv2.VideoCapture(str(path))
    out = []
    while True:
        ok, x = cap.read()
        if not ok:
            return out, cap.get(cv2.CAP_PROP_FPS)
        out.append(x)


def write(path, frames_bgr, fps):
    h, w = frames_bgr[0].shape[:2]
    p = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                          "-s", f"{w}x{h}", "-r", f"{fps}", "-i", "-", "-c:v", "libx264", "-crf", "12",
                          "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE)
    for f in frames_bgr:
        p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close()
    p.wait()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("clip", type=Path)
    ap.add_argument("track", type=Path)
    ap.add_argument("ref", type=Path)
    ap.add_argument("--src", default="guide_face.mp4")
    ap.add_argument("--ckpt", default="/models/Wan2.2-Animate-14B/process_checkpoint")
    ap.add_argument("--dilate", type=int, default=25)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    guide, fps = read(a.run / a.src)
    frames = [resize_by_area(f[..., ::-1], 1280 * 720, divisor=16) for f in guide]   # RGB
    H, W = frames[0].shape[:2]
    pose2d = Pose2d(checkpoint=f"{a.ckpt}/pose2d/vitpose_h_wholebody.onnx",
                    detector_checkpoint=f"{a.ckpt}/det/yolov10m.onnx")
    metas = pose2d(frames)
    cond = [draw_aapose_by_meta_new(np.zeros_like(frames[0]), AAPoseMeta.from_humanapi_meta(m))
            for m in metas]
    write(a.out / "src_pose.mp4", [c[..., ::-1] for c in cond], fps)
    # real face crops
    tr = dict(np.load(a.track))
    cam, _ = read(a.clip)
    faces = []
    for t in range(len(frames)):
        lm = tr["face2d"][min(t, len(cam) - 1), :, :2]
        img = cam[min(t, len(cam) - 1)]
        x0, y0 = lm.min(0)
        x1, y1 = lm.max(0)
        w, h = x1 - x0, y1 - y0
        area = w * h * 1.3
        nw, nh = np.sqrt(area * w / h), np.sqrt(area * h / w)
        dw, dh = (nw - w) / 2, (nh - h) / 4
        bx0, bx1 = int(max(x0 - dw, 0)), int(min(x1 + dw, img.shape[1]))
        by0, by1 = int(max(y0 - 3 * dh, 0)), int(min(y1 + dh, img.shape[0]))
        faces.append(cv2.resize(img[by0:by1, bx0:bx1], (512, 512)))
    write(a.out / "src_face.mp4", faces, fps)
    # mask and background from the renderer
    k = np.ones((a.dilate, a.dilate), np.uint8)
    masks, bgs = [], []
    for t in range(len(frames)):
        m = cv2.imread(str(a.run / "mask" / f"{t:04d}.png"), 0)
        m = cv2.dilate((cv2.resize(m, (W, H)) > 60).astype(np.uint8), k)
        b = cv2.resize(cv2.imread(str(a.run / "bg" / f"{t:04d}.jpg")), (W, H))
        masks.append(np.repeat(m[..., None] * 255, 3, 2).astype(np.uint8))
        bgs.append((b * (1 - m[..., None])).astype(np.uint8))
    write(a.out / "src_mask.mp4", masks, fps)
    write(a.out / "src_bg.mp4", bgs, fps)
    shutil.copy(a.ref, a.out / "src_ref.png")
    print("frames", len(frames), "size", W, H, "fps", fps)


if __name__ == "__main__":
    main()
