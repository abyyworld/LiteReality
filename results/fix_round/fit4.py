"""View 4's camera from the doorway box's lines (the image search in match2.py drifts to a frontal
view: the box is flat grey, the leaf and jamb dominate the edge score). The box is fill_doorways'
(geometry from split._doorway on the live room); the screenshot shows its far corner (side wall
meets back wall), the two floor lines from it, and the right jamb of the opening. Intrinsics: the
call's vertical FOV 70 deg over the 1395 px canvas under the toolbar (f 996, cx 545, cy 697).

    uv run --frozen python results/fix_round/fit4.py
"""
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).parent))
import importlib  # noqa: E402

import common as C  # noqa: E402

S = importlib.import_module("litereality_agent.pipeline.splatroom.split")

F, CX, CY = 996.0, 545.0, 697.0
# screenshot 4 pixels (1070 x 1468)
CORNER = (500, 838)            # floor corner: back wall x side wall
CORNER_UP_X = 500              # the corner's vertical edge stays at x 500 up to y ~130
SIDE_FLOOR = (250, 955)        # on the side wall's floor line
BACK_FLOOR = (675, 910)        # on the back wall's floor line
JAMB = [(690, 500), (675, 1300)]   # on the opening's right edge


def geometry():
    m = C.spz()
    meta = json.loads((C.LIVE / "splat.json").read_text())
    room = m.decode((C.LIVE / meta["room"]).read_bytes())
    report = json.loads((C.LIVE / "report.json").read_text())
    model = mujoco.MjModel.from_xml_path(report["corrected_scene"])
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, C.DOOR)
    g = S._doorway(room.positions.astype(np.float64), model, data, body, C.FLOOR_Z)
    return g


def line_dist(p, a, b):
    d = b - a
    n = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9)
    return float((np.asarray(p, float) - a) @ n)


def main():
    g = geometry()
    c, nu, back = g["c"], g["nu"], g["back"]
    base = np.array([c[0], c[1], C.FLOOR_Z])
    up = np.array([0, 0, 1.0])
    best = None
    for sgn in (-1.0, 1.0):                  # which side wall is the image's left one
        side_floor0 = base + back * g["start"] + sgn * nu * g["wide"]
        far = side_floor0 + back * g["depth"]
        jamb = base - sgn * nu * g["half_u"]  # the opening's edge on the other side
        def res(q):
            x, y, yaw, pitch = q
            pose = C.cam_pose((x, y, C.EYE_Z), np.radians(yaw), np.radians(pitch))
            def pr(P):
                uv, d = C.project(np.atleast_2d(P), pose, F, CX, CY)
                return uv[0], d[0]
            r = []
            uv, d = pr(far)
            r += list((uv - CORNER) / 10)
            uv2, _ = pr(far + up * 2.0)
            # x of the vertical edge at y=300: interpolate along the projected edge
            t = (300 - uv[1]) / (uv2[1] - uv[1] + 1e-9)
            r.append(((uv + t * (uv2 - uv))[0] - CORNER_UP_X) / 10)
            a, _ = pr(side_floor0)
            r.append(line_dist(SIDE_FLOOR, uv, a) / 10)
            b, _ = pr(far - sgn * nu * 2 * g["wide"])
            r.append(line_dist(BACK_FLOOR, uv, b) / 10)
            j0, _ = pr(jamb)
            j1, _ = pr(jamb + up * 2.0)
            for p in JAMB:
                r.append(line_dist(p, j0, j1) / 10)
            if d <= 0:
                r = [1e3] * len(r)
            return np.array(r)
        n = -back                             # into the room
        for dist in (0.6, 1.0, 1.5, 2.0):
            for lat in (-0.8, -0.4, 0.0, 0.4, 0.8):
                for dyaw in (-40, -20, 0, 20, 40):
                    e = base[:2] + n[:2] * dist + nu[:2] * lat
                    yaw0 = np.degrees(np.arctan2(back[1], back[0])) + dyaw
                    sol = least_squares(res, [e[0], e[1], yaw0, -10.0], method="lm")
                    cost = float((sol.fun ** 2).sum())
                    if best is None or cost < best[0]:
                        best = (cost, sol.x.tolist(), sgn, (sol.fun * 10).round(1).tolist())
    cost, q, sgn, r = best
    print("best", round(cost, 3), np.round(q, 4).tolist(), "side sign", sgn, "residual px", r)
    out = C.OUT / "views/fit4.json"
    out.write_text(json.dumps({"x": q[0], "y": q[1], "yaw_deg": q[2], "pitch_deg": q[3],
                               "f": F, "cx": CX, "cy": CY, "residual_px": r,
                               "side_sign": sgn, "door": {k: (v.tolist() if hasattr(v, "tolist")
                                                               and np.ndim(v) == 1 and len(v) <= 3
                                                               else v) for k, v in g.items()
                                                          if k in ("c", "nu", "back", "half_u",
                                                                   "wide", "depth", "start",
                                                                   "high")}}, indent=1,
                              default=float))


if __name__ == "__main__":
    main()
