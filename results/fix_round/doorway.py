"""(c) The grey box behind the opened door: what split.py's `fill_doorways` built there in the
live bundle (geometry of the space from `_doorway`, its splats, their colours), and what the
capture knows about that space (photos that look through the doorway: none, the door was shut).

    uv run --frozen python results/fix_round/doorway.py
"""
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import importlib  # noqa: E402

import common as C  # noqa: E402
import contrib as R  # noqa: E402

S = importlib.import_module("litereality_agent.pipeline.splatroom.split")


def main():
    m = C.spz()
    meta = json.loads((C.LIVE / "splat.json").read_text())
    room = m.decode((C.LIVE / meta["room"]).read_bytes())
    report = json.loads((C.LIVE / "report.json").read_text())
    model = mujoco.MjModel.from_xml_path(report["corrected_scene"])
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, C.DOOR)
    floor = report["instances"]["floor"] if isinstance(report.get("instances"), dict) else C.FLOOR_Z
    g = S._doorway(room.positions.astype(np.float64), model, data, body, floor)
    sc = room.scales.astype(np.float64)
    fill = (np.abs(np.log(sc[:, 0] / 0.032)) < 0.07) & (np.abs(sc[:, 0] - sc[:, 1]) < 1e-6) \
        & (np.abs(np.log(sc[:, 2] / 0.004)) < 0.07)
    cols = np.round(room.colors[fill] * 255).astype(int)
    uniq, cnt = np.unique(cols, axis=0, return_counts=True)
    rel = room.positions[fill].astype(np.float64) - g["c"]
    behind = rel @ g["back"]
    along = rel @ g["nu"]
    rep = {"code": "src/litereality_agent/pipeline/splatroom/split.py: clear_doorways (lines ~788-810) "
                   "then fill_doorways (~927-992), geometry from _doorway (~751-785)",
           "door_leaf_half_width_m": round(float(g["half_u"]), 3),
           "space": {"wide_m": round(float(2 * g["wide"]), 3), "deep_m": round(float(g["depth"]), 3),
                     "high_m": round(float(g["high"]), 3),
                     "starts_behind_leaf_m": round(float(g["start"]), 3)},
           "fill_splats": int(fill.sum()),
           "fill_scale_m": sc[fill][0].round(4).tolist(),
           "fill_opacity": float(np.round(np.median(room.opacities[fill]), 3)),
           "fill_has_sh": bool(room.sh is not None and np.abs(room.sh[fill]).max() > 0) if room.sh is not None else False,
           "distinct_colours_rgb255": [[c.tolist(), int(n)] for c, n in zip(uniq, cnt)],
           "behind_range_m": [round(float(behind.min()), 3), round(float(behind.max()), 3)],
           "along_range_m": [round(float(along.min()), 3), round(float(along.max()), 3)],
           "door_clear_removed": json.loads((C.LIVE / "splat.json").read_text())["counts"].get("door_clear"),
           "door_fill_count_in_bundle": json.loads((C.LIVE / "splat.json").read_text())["counts"].get("door_fill")}
    # photos that see past the door plane (into the space): a ray from the camera through the
    # opening must reach behind the leaf -- with the door shut in every photo, none can; count the
    # photos whose frustum contains the space's centre at all, and their depth there.
    cams = R.training_cameras()
    centre = np.array([g["c"][0], g["c"][1], floor + 1.0]) + g["back"] * (g["start"] + g["depth"] / 2)
    n_frustum, n_depth = 0, 0
    from PIL import Image
    for cam in cams:
        w2c = np.linalg.inv(cam["pose"])
        pc = w2c[:3, :3] @ centre + w2c[:3, 3]
        Z = -pc[2]
        K = cam["K"]
        if Z <= 0.05:
            continue
        u, v = K[0, 2] + K[0, 0] * pc[0] / Z, K[1, 2] - K[1, 1] * pc[1] / Z
        if 0 <= u < 1920 and 0 <= v < 1440:
            n_frustum += 1
            d = np.asarray(Image.open(cam["depth"]), float)[int(v / 2), int(u / 2)] / 1000
            n_depth += int(d > 0 and Z <= d * 1.04 + 0.05)
    rep["photos_with_space_centre_in_frame"] = n_frustum
    rep["photos_whose_depth_reaches_it"] = n_depth
    (C.OUT / "doorway.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


main()
