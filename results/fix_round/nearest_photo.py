"""The training photo nearest each screenshot camera (position + view direction), so the
artifacts can be checked against what was really there. Writes views/photo_<view>.jpg (the
photo, downsized) and prints its name, distance and angle.

    uv run --frozen python results/fix_round/nearest_photo.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402
import contrib as R  # noqa: E402


def main():
    poses = json.loads((C.OUT / "views/poses.json").read_text())
    cams = R.training_cameras()
    out = {}
    for v, p in poses.items():
        P = np.asarray(p["cam_to_room"])
        eye, fwd = P[:3, 3], -P[:3, 2]
        best = []
        for cam in cams:
            e = cam["pose"][:3, 3]
            f = -cam["pose"][:3, 2]
            ang = np.degrees(np.arccos(np.clip(f @ fwd, -1, 1)))
            d = np.linalg.norm(e - eye)
            best.append((d + ang / 30.0, d, ang, cam["name"], cam["trained"]))
        best.sort()
        out[v] = [{"photo": b[3], "dist_m": round(b[1], 2), "angle_deg": round(b[2], 1),
                   "trained": bool(b[4])} for b in best[:3]]
        im = Image.open(C.SCAN / f"{best[0][3]}.jpg").convert("RGB")
        im = im.rotate(-90, expand=True)          # the phone filmed upright: stored on its side
        im.thumbnail((960, 960))
        im.save(C.OUT / f"views/photo_{v}.jpg", quality=88)
    (C.OUT / "views/nearest_photos.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
