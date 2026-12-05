"""Composite a generated video into the room render and build the side-by-side deliverables:
input webcam | avatar guide | generated composite.

    uv run --frozen python scripts/gen_presence/composite.py run/gen_presence/g3 sdv2_n06_s2.mp4 \
        results/gen_presence/sdv2_n06 [--post-face] [--dilate 9] [--label "..."]

The generated frames are kept only inside the body mask (dilated, feathered); outside it the
clean room render shows, so the room never flickers. --post-face pastes the real webcam face
again after generation (the guide's face layer).
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import cv2
import numpy as np


def read(path: Path, size=None) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    out = []
    while True:
        ok, x = cap.read()
        if not ok:
            return out
        out.append(cv2.resize(x, size, interpolation=cv2.INTER_AREA) if size else x)


def label(img, text):
    cv2.rectangle(img, (0, 0), (len(text) * 11 + 12, 26), (0, 0, 0), -1)
    cv2.putText(img, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def write(frames, path: Path, fps: float):
    h, w = frames[0].shape[:2]
    p = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                          "-s", f"{w}x{h}", "-r", f"{fps}", "-i", "-", "-c:v", "libx264", "-crf", "20",
                          "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(f.tobytes())
    p.stdin.close()
    p.wait()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("gen")
    ap.add_argument("out", type=Path)
    ap.add_argument("--post-face", action="store_true")
    ap.add_argument("--dilate", type=int, default=9)
    ap.add_argument("--feather", type=int, default=9)
    ap.add_argument("--label", default="generated composite")
    ap.add_argument("--guide", default="guide_face.mp4")
    ap.add_argument("--fps", type=float, default=23.976)
    ap.add_argument("--offset", type=int, default=0, help="generated frame k = guide frame k+offset")
    ap.add_argument("--raw", action="store_true", help="use the generated frame as is (no room mask)")
    ap.add_argument("--match", action="store_true",
                    help="match the generated colours to the room in a ring around the body")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    W, H = 1280, 720
    inp = read(a.run / "input.mp4", (W, H))
    guide = read(a.run / a.guide, (W, H))
    bg = read(a.run / "bg.mp4", (W, H))
    mask = [cv2.cvtColor(m, cv2.COLOR_BGR2GRAY) for m in read(a.run / "mask.mp4", (W, H))]
    fal = [cv2.cvtColor(m, cv2.COLOR_BGR2GRAY) for m in read(a.run / "face_alpha.mp4", (W, H))] \
        if (a.run / "face_alpha.mp4").exists() else None
    gen = read(a.run / a.gen, (W, H))
    n = min(len(gen) - max(0, -a.offset), len(guide) - max(0, a.offset))
    comps, panels = [], []
    k = np.ones((a.dilate, a.dilate), np.uint8)
    for i in range(n):
        t, g = i + max(0, a.offset), i + max(0, -a.offset)
        if a.raw:
            comp = gen[g].copy()
        else:
            m = cv2.dilate((mask[t] > 40).astype(np.uint8) * 255, k)
            if a.match:
                ring = (cv2.dilate(m, np.ones((41, 41), np.uint8)) > 0) & (m == 0)
                if ring.sum() > 500:
                    gf = gen[g].astype(np.float32)
                    for c in range(3):
                        gm, gs = gf[..., c][ring].mean(), gf[..., c][ring].std() + 1e-3
                        bm, bs = bg[t][..., c][ring].mean(), bg[t][..., c][ring].std() + 1e-3
                        gf[..., c] = (gf[..., c] - gm) * (0.5 + 0.5 * bs / gs) + bm
                    gen[g] = np.clip(gf, 0, 255).astype(np.uint8)
            al = cv2.GaussianBlur(m, (a.feather | 1, a.feather | 1), 0).astype(np.float32)[..., None] / 255
            comp = (bg[t] * (1 - al) + gen[g] * al).astype(np.uint8)
        if a.post_face and fal is not None:
            fa = fal[t].astype(np.float32)[..., None] / 255
            comp = (comp * (1 - fa) + guide[t] * fa).astype(np.uint8)
        comps.append(comp)
        s = (640, 360)
        panels.append(np.hstack([label(cv2.resize(inp[t], s), "input webcam (Zoom)"),
                                 label(cv2.resize(guide[t], s), "avatar guide (LHM++ + real face)"),
                                 label(cv2.resize(comp, s), a.label)]))
    write(comps, a.out / "composite.mp4", a.fps)
    write(panels, a.out / "side_by_side.mp4", a.fps)
    picks = np.linspace(0, n - 1, 4).astype(int)
    cv2.imwrite(str(a.out / "side_by_side_frames.jpg"),
                np.vstack([panels[i] for i in picks]), [cv2.IMWRITE_JPEG_QUALITY, 90])
    cv2.imwrite(str(a.out / "composite_frame.jpg"), comps[picks[1]], [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(a.out, n, "frames")


if __name__ == "__main__":
    main()
