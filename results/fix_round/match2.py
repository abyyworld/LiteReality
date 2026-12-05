"""Second pass of the screenshot-camera search (match.py's first pass is the seed), then the final
renders: each of the user's screenshots of the live atrium redrawn from its fitted room-call camera,
in the live room (`v2_door_fix`) and in `q_pose_opt_sh3` cut the same way
(`run/atrium_stray_q/q_pose_opt_sh3_cut`, `litereality splatcut`), by Spark on Metal with the room
call's SparkRenderer options, at the screenshot's own size.

Differences from the first pass: the chairs the user had moved (and a blue blob over the desk in
view 3 that no body or room splat draws at any rest pose) are masked out of the score, the door has
more hinge angles, and the search restarts from the first pass's eight best.

    uv run --frozen --with playwright python results/fix_round/match2.py opt [view ...]
    uv run --frozen --with playwright python results/fix_round/match2.py final [view ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402
import match as M  # noqa: E402

POSEOPT_CUT = C.RUNS / "q_pose_opt_sh3_cut"
M.DOOR_ANGLES = (0, 30, 45, 55, 62, 70, 80, 90)
# Screenshot pixels left out of the score: the call's toolbar and bars (as match.py), and the
# chairs the user had moved away from their rest pose (x0, y0, x1, y1).
M.MASKS = {
    "2": [(0, 760, 560, 1134)],
    "3": [(0, 0, 30, 956), (30, 430, 660, 956), (580, 270, 770, 430)],
    "4": [(0, 0, 1070, 130), (0, 1395, 1070, 1468), (0, 0, 20, 1468)],
    "5": [(0, 1245, 1032, 1272), (0, 870, 510, 1245)],
}
SEARCH = M.VIEWS / "match2_search.json"


def _door_seeds():
    """View 4 looks through the doorway from the room: eyes on the room's side of the shut leaf's
    centre (1.318, 0.265), along its normal (-0.617, 0.787), 1.0-2.0 m out, shifted along the
    leaf, facing the doorway (yaw -52 deg); f, cx, cy as a full phone viewport (vertical FOV 70
    over the 1395 px under the call's bar); the leaf swung 75-95 deg."""
    c, n, u = np.array([1.318, 0.265]), np.array([-0.617, 0.787]), np.array([-0.787, -0.617])
    out = []
    for d in (0.6, 0.9, 1.3):              # second try: right of the opening, turned left
        for lat in (0.2, 0.45, 0.7):           # (the screenshot looks into the box's far-left
            for dyaw in (8, 18, 28):           # corner past the leaf)
                e = c + n * d + u * lat
                out.append((float(e[0]), float(e[1]), -52.0 + dyaw, -10.0, 996.0, 545.0, 697.0,
                            85.0))
    return out


def door_routes_for(views, bundle=C.LIVE) -> dict[str, bytes]:
    angles = {0} | ({a for a in M.DOOR_ANGLES} if {"4", "5"} & set(views) else set())
    routes = {}
    for a in sorted(angles):
        s, *_ = C.served(bundle, np.radians(a))
        routes[f"/door{a}.spz"] = C.encode(s)
    return routes


def opt(views):
    first = json.loads((M.VIEWS / "match_search.json").read_text())
    found = json.loads(SEARCH.read_text()) if SEARCH.is_file() else {}
    routes = door_routes_for(views)
    with C.spark_session(routes, label="match2") as render:
        for v in views:
            seeds = [tuple(c) for _, c in first[v]["top"][:8]] + [tuple(s) for s in M.SEEDS[v]]
            if v in found:
                seeds = [tuple(found[v]["best"])] + seeds
            if v == "4" and "--door-seeds" in sys.argv:
                seeds = _door_seeds() + seeds[:2]
            tgt = M.Target(v)
            base = M.render_params(render, tgt, seeds[:1])
            print(f"view {v}: first-pass best scores {tgt.score(base[0]):.4f} under the new mask",
                  flush=True)
            scored, tgt = M.optimise(render, v, seeds, rounds=6, first=48, per=40, keep=6)
            top = [c for _, c in scored[:4]]
            imgs = M.render_params(render, tgt, top)
            M.sheet([[tgt.rgb] + [C.over_bg(im) for im in imgs]], M.VIEWS / f"match2_{v}.jpg")
            found[v] = {"best": list(scored[0][1]), "score": scored[0][0],
                        "top": [[s, list(c)] for s, c in scored[:8]]}
            SEARCH.write_text(json.dumps(found, indent=1))


def final(views):
    found = json.loads(SEARCH.read_text())
    poses = json.loads((M.VIEWS / "poses.json").read_text()) if (M.VIEWS / "poses.json").is_file() \
        else {}
    for tag, bundle in (("live", C.LIVE), ("poseopt", POSEOPT_CUT)):
        routes = {}
        for v in views:                       # the door at the fitted hinge angle exactly
            s, *_ = C.served(bundle, np.radians(found[v]["best"][7]))
            routes[f"/{tag}_{v}.spz"] = C.encode(s)
        with C.spark_session(routes, label=f"final {tag}") as render:
            for v in views:
                tgt = M.Target(v)
                p = found[v]["best"]
                im = render(f"/{tag}_{v}.spz", [tgt.cam(p, tgt.full, 1.0)], tgt.full,
                            settle_ms=400)[0]
                C.save_jpg(C.over_bg(im), M.VIEWS / f"{v}_{tag}.jpg")
                Image.fromarray(im).save(Path.home() / "LiteReality-scans/fix_round" /
                                         f"{v}_{tag}.png")
                print(v, tag, "saved", flush=True)
    for v in views:
        x, y, yaw, pitch, f, cx, cy, door = found[v]["best"]
        tgt = M.Target(v)
        pose = C.cam_pose((x, y, C.EYE_Z), np.radians(yaw), np.radians(pitch))
        poses[v] = {"x": x, "y": y, "eye_z": C.EYE_Z, "yaw_deg": yaw, "pitch_deg": pitch,
                    "f_px": f, "cx_px": cx, "cy_px": cy, "door_deg": door,
                    "size": list(tgt.full), "score": found[v]["score"],
                    "cam_to_room": pose.tolist(),
                    "note": "room frame = MuJoCo Z up; camera looks down -Z, +Y up; f, cx, cy in "
                            "the screenshot's pixels; door_deg = Wall0_Door_0 hinge"}
    (M.VIEWS / "poses.json").write_text(json.dumps(poses, indent=1))


if __name__ == "__main__":
    mode = sys.argv[1]
    views = [a for a in sys.argv[2:] if not a.startswith("--")] or ["2", "3", "4", "5"]
    {"opt": opt, "final": final}[mode](views)
