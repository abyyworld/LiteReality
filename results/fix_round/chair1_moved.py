"""(d) Chair1's body holds a piece of the monitor stand (chair_pieces: piece 7, 2,601 splats,
1.0 m above the floor, 0.6 m from the chair). Views 2 and 3 redrawn from their fitted cameras
(Spark on Metal, the room call's options) with Chair1 as served, then with Chair1 pushed 0.6 m
away from the desk and turned 40 deg about its vertical axis (as a user moving it would), to see
what that piece and the hole it leaves look like. views/<view>_chair1_moved.jpg: as served |
moved.

    uv run --frozen --with playwright python results/fix_round/chair1_moved.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402
import match as M  # noqa: E402


def moved():
    s, labels, names, poses = C.served(C.LIVE)
    k = names.index("Chair1")
    sel = labels == k
    R0, t0 = poses["Chair1"]
    a = np.radians(40)
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])
    shift = np.array([-0.45, -0.4, 0.0])          # away from the desk, into the room
    part = s.subset(sel)
    centre = t0
    part2 = part.transformed(np.eye(3), -centre).transformed(Rz, centre + shift)
    rest = s.subset(~sel)
    return s, C.spz().Splats.concat([rest, part2])


def main():
    served, mv = moved()
    routes = {"/served.spz": C.encode(served), "/moved.spz": C.encode(mv)}
    poses = json.loads((M.VIEWS / "poses.json").read_text())
    with C.spark_session(routes, label="chair1 moved") as render:
        for v in ("2", "3"):
            p = poses[v]
            pose = np.asarray(p["cam_to_room"])
            size = tuple(p["size"])
            cam = C.three_cam(pose, p["f_px"], p["cx_px"], p["cy_px"], size)
            a = render("/served.spz", [cam], size, settle_ms=400)[0]
            b = render("/moved.spz", [cam], size, settle_ms=400)[0]
            ims = [Image.fromarray(np.clip(C.over_bg(x) * 255 + .5, 0, 255).astype(np.uint8))
                   for x in (a, b)]
            out = Image.new("RGB", (ims[0].width * 2 + 10, ims[0].height), "white")
            out.paste(ims[0], (0, 0))
            out.paste(ims[1], (ims[0].width + 10, 0))
            out.thumbnail((1600, 1600))
            out.save(M.VIEWS / f"{v}_chair1_moved.jpg", quality=88)
            print(v, "saved", flush=True)


if __name__ == "__main__":
    main()
