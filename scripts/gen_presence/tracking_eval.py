"""How good is webcam tracking for driving the body? MediaPipe (what the browser runs) against
RTMW-x whole-body (rtmlib, a stronger 2D model) on the same clip, plus detection rates and jitter.

    uv run --frozen python scripts/gen_presence/tracking_eval.py run/gen_presence/track.npz \
        run/gen_presence/input/clip.mp4 results/gen_presence/tracking
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

MP_BODY = {"L_shoulder": 11, "R_shoulder": 12, "L_elbow": 13, "R_elbow": 14, "L_wrist": 15,
           "R_wrist": 16}
RT_BODY = {"L_shoulder": 5, "R_shoulder": 6, "L_elbow": 7, "R_elbow": 8, "L_wrist": 9,
           "R_wrist": 10}
RT_HAND = {0: 91, 1: 112}          # person's left, right hand: 21 keypoints each
THR = 0.5                          # RTMW SimCC confidence threshold, body joints
HAND_THR = 3.0                     # mean over a hand's 21 keypoints; below it RTMW is guessing
                                   # (hands out of frame still get ~0.9)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("track", type=Path)
    ap.add_argument("clip", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    d = dict(np.load(a.track))
    W, H = d["size"]
    T = len(d["pose2d"])
    p2, rt, rs = d["pose2d"], d["rtmw"], d["rtmw_score"]
    # MediaPipe hands: index 0 = the person's left, assigned by the nearest pose wrist
    h2, hok = d["hand2d"].copy(), d["hand_ok"].astype(bool).copy()
    for t in range(len(h2)):
        for s in range(2):
            if hok[t, s]:
                w = h2[t, s, 0, :2]
                want = 0 if (np.linalg.norm(w - p2[t, 15, :2]) < np.linalg.norm(w - p2[t, 16, :2])) else 1
                if want != s and not hok[t, want]:
                    h2[t, want], hok[t, want], hok[t, s] = h2[t, s], True, False
    d["hand2d"], d["hand_ok"] = h2, hok.astype(np.float32)
    sw = np.linalg.norm(p2[:, 11, :2] - p2[:, 12, :2], axis=1)            # shoulder width px
    res = {"frames": int(T), "fps": float(d["fps"]), "image": [int(W), int(H)],
           "shoulder_width_px_median": float(np.median(sw))}
    inside = lambda xy: (xy[..., 0] >= 0) & (xy[..., 0] < W) & (xy[..., 1] >= 0) & (xy[..., 1] < H)
    res["face_detected"] = float(d["face_ok"].mean())
    res["mp_hand_detected"] = {"L": float(d["hand_ok"][:, 0].mean()), "R": float(d["hand_ok"][:, 1].mean())}
    res["rtmw_hand_detected"] = {s: float((rs[:, RT_HAND[i]:RT_HAND[i] + 21].mean(1) > HAND_THR).mean())
                                 for i, s in enumerate("LR")}
    res["wrist_in_image_rtmw"] = {s: float((inside(rt[:, RT_BODY[f"{s}_wrist"]])
                                           & (rs[:, RT_BODY[f"{s}_wrist"]] > THR)).mean()) for s in "LR"}
    res["mp_wrist_visibility_gt_0.5"] = {s: float((p2[:, MP_BODY[f"{s}_wrist"], 3] > 0.5).mean())
                                         for s in "LR"}
    # 2D agreement where both trackers are confident
    agree = {}
    for k in MP_BODY:
        m = p2[:, MP_BODY[k], :2]
        r = rt[:, RT_BODY[k]]
        ok = (p2[:, MP_BODY[k], 3] > 0.5) & (rs[:, RT_BODY[k]] > THR) & inside(r)
        if ok.sum() >= 5:
            e = np.linalg.norm(m[ok] - r[ok], axis=1) / sw[ok]
            agree[k] = {"frames": int(ok.sum()), "median_pct_shoulder": round(100 * float(np.median(e)), 1),
                        "p90_pct_shoulder": round(100 * float(np.percentile(e, 90)), 1)}
        else:
            agree[k] = {"frames": int(ok.sum())}
    res["mp_vs_rtmw_body"] = agree
    hand = {}
    for i, s in enumerate("LR"):
        ok = d["hand_ok"][:, i].astype(bool) & (rs[:, RT_HAND[i]:RT_HAND[i] + 21].mean(1) > HAND_THR)
        if ok.sum() >= 3:
            m = d["hand2d"][ok, i, :, :2]
            r = rt[ok, RT_HAND[i]:RT_HAND[i] + 21]
            size = np.linalg.norm(r[:, 0] - r[:, 9], axis=1)             # wrist -> middle MCP
            e = np.linalg.norm(m - r, axis=2) / size[:, None]
            hand[s] = {"frames": int(ok.sum()), "median_pct_palm": round(100 * float(np.median(e)), 1),
                       "fingertips_median_pct_palm": round(100 * float(np.median(e[:, [4, 8, 12, 16, 20]])), 1)}
        else:
            hand[s] = {"frames": int(ok.sum())}
    res["mp_vs_rtmw_hands"] = hand
    # jitter: second difference of the wrist track, px/frame^2 (raw), on confident frames
    jit = {}
    for s in "LR":
        for name, xy, conf in (("mediapipe", p2[:, MP_BODY[f"{s}_wrist"], :2], p2[:, MP_BODY[f"{s}_wrist"], 3] > 0.5),
                               ("rtmw", rt[:, RT_BODY[f"{s}_wrist"]], rs[:, RT_BODY[f"{s}_wrist"]] > THR)):
            acc = np.linalg.norm(xy[2:] - 2 * xy[1:-1] + xy[:-2], axis=1)
            ok = conf[2:] & conf[1:-1] & conf[:-2]
            if ok.sum() > 3:
                jit[f"{name}_{s}"] = round(float(np.median(acc[ok]) / np.median(sw) * 100), 2)
    res["wrist_jitter_pct_shoulder_per_frame2"] = jit
    # head: yaw/pitch range from the face mesh (degrees), a sanity measure of head motion
    f = d["face2d"]
    right = f[:, 263] - f[:, 33]
    yaw = np.degrees(np.arctan2(-right[:, 2], right[:, 0]))
    res["head_yaw_range_deg"] = [round(float(np.percentile(yaw, 5)), 1), round(float(np.percentile(yaw, 95)), 1)]
    (a.out / "tracking_metrics.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))

    # overlay sheet: MediaPipe (green) vs RTMW (magenta) on 6 frames
    cap = cv2.VideoCapture(str(a.clip))
    frames = []
    while True:
        ok, x = cap.read()
        if not ok:
            break
        frames.append(x)
    tiles = []
    for t in np.linspace(0, T - 1, 6).astype(int):
        img = frames[t].copy()
        for k in MP_BODY:
            m = p2[t, MP_BODY[k]]
            if m[3] > 0.5:
                cv2.circle(img, (int(m[0]), int(m[1])), 9, (0, 255, 0), -1)
            r, c = rt[t, RT_BODY[k]], rs[t, RT_BODY[k]]
            if c > THR:
                cv2.circle(img, (int(r[0]), int(r[1])), 9, (255, 0, 255), 3)
        for i in range(2):
            if d["hand_ok"][t, i]:
                for p in d["hand2d"][t, i, :, :2]:
                    cv2.circle(img, (int(p[0]), int(p[1])), 4, (0, 255, 0), -1)
            sc = rs[t, RT_HAND[i]:RT_HAND[i] + 21]
            if sc.mean() > HAND_THR:
                for p in rt[t, RT_HAND[i]:RT_HAND[i] + 21]:
                    cv2.circle(img, (int(p[0]), int(p[1])), 5, (255, 0, 255), 1)
        cv2.putText(img, f"frame {t}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
        tiles.append(cv2.resize(img, (640, 360)))
    sheet = np.vstack([np.hstack(tiles[i:i + 3]) for i in (0, 3)])
    cv2.imwrite(str(a.out / "tracking_overlay.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])


if __name__ == "__main__":
    main()
