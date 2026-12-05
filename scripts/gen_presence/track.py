"""Track a webcam clip per frame with MediaPipe (the trackers the room call's browser runs):
pose (33 image + world landmarks), both hands (21 image + world landmarks), face (478 landmarks,
52 ARKit blendshapes, head transform). Optionally RTMW whole-body 2D (133 keypoints, rtmlib) on
the same frames, as a stronger reference tracker.

    uv run --no-project --python 3.11 --with "mediapipe<0.10.22" --with opencv-python-headless \
        [--with rtmlib --with onnxruntime] python scripts/gen_presence/track.py CLIP.mp4 OUT.npz \
        --models run/gen_presence/models [--rtmw]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("clip", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--models", type=Path, default=Path("run/gen_presence/models"))
    ap.add_argument("--rtmw", action="store_true")
    a = ap.parse_args()

    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    V = vision.RunningMode.VIDEO
    pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(a.models / "pose_landmarker_heavy.task")),
        running_mode=V, num_poses=1))
    hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(a.models / "hand_landmarker.task")),
        running_mode=V, num_hands=2, min_hand_detection_confidence=0.4,
        min_tracking_confidence=0.4))
    face = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(a.models / "face_landmarker.task")),
        running_mode=V, num_faces=1, output_face_blendshapes=True,
        output_facial_transformation_matrixes=True))
    rtmw = None
    if a.rtmw:
        from rtmlib import Wholebody
        rtmw = Wholebody(mode="performance", backend="onnxruntime", device="cpu")

    cap = cv2.VideoCapture(str(a.clip))
    fps = cap.get(cv2.CAP_PROP_FPS)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    rec = {k: [] for k in ("pose2d", "pose3d", "hand2d", "hand3d", "hand_ok", "hand_score",
                           "face2d", "blend", "head", "face_ok", "rtmw", "rtmw_score")}
    t = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ms = int(round(t * 1000 / fps))
        p = pose.detect_for_video(img, ms)
        if p.pose_landmarks:
            rec["pose2d"].append([[l.x * W, l.y * H, l.z * W, l.visibility] for l in p.pose_landmarks[0]])
            rec["pose3d"].append([[l.x, l.y, l.z] for l in p.pose_world_landmarks[0]])
        else:
            rec["pose2d"].append(np.full((33, 4), np.nan).tolist())
            rec["pose3d"].append(np.full((33, 3), np.nan).tolist())
        h = hands.detect_for_video(img, ms)
        h2, h3, hok, hs = np.full((2, 21, 3), np.nan), np.full((2, 21, 3), np.nan), [0, 0], [0.0, 0.0]
        for lm, wl, hd in zip(h.hand_landmarks, h.hand_world_landmarks, h.handedness):
            # Index 0 = person's left. On this unmirrored clip MediaPipe's "Left" was the
            # person's left (checked against the pose wrists); pose.retarget re-assigns by the
            # nearest pose wrist anyway.
            side = 0 if hd[0].category_name == "Left" else 1
            if hok[side] and hd[0].score < hs[side]:
                continue
            h2[side] = [[l.x * W, l.y * H, l.z * W] for l in lm]
            h3[side] = [[l.x, l.y, l.z] for l in wl]
            hok[side], hs[side] = 1, hd[0].score
        rec["hand2d"].append(h2); rec["hand3d"].append(h3)
        rec["hand_ok"].append(hok); rec["hand_score"].append(hs)
        f = face.detect_for_video(img, ms)
        if f.face_landmarks:
            rec["face2d"].append([[l.x * W, l.y * H, l.z * W] for l in f.face_landmarks[0]])
            rec["blend"].append([c.score for c in f.face_blendshapes[0]])
            rec["head"].append(np.asarray(f.facial_transformation_matrixes[0]))
            rec["face_ok"].append(1)
        else:
            rec["face2d"].append(np.full((478, 3), np.nan)); rec["blend"].append(np.zeros(52))
            rec["head"].append(np.eye(4)); rec["face_ok"].append(0)
        if rtmw is not None:
            kp, sc = rtmw(bgr)
            if len(kp):
                i = int(np.argmax(sc.mean(1)))
                rec["rtmw"].append(kp[i]); rec["rtmw_score"].append(sc[i])
            else:
                rec["rtmw"].append(np.full((133, 2), np.nan)); rec["rtmw_score"].append(np.zeros(133))
        t += 1
        if t % 25 == 0:
            print("frame", t, flush=True)
    out = {k: np.asarray(v, np.float32) for k, v in rec.items() if v}
    np.savez_compressed(a.out, fps=fps, size=np.array([W, H]), **out)
    print("frames", t, "hands seen L/R", out["hand_ok"].sum(0), "face", out["face_ok"].sum())


if __name__ == "__main__":
    main()
