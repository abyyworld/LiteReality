"""Walkthrough benchmark: where a person can stand in a room, what they see at eye height, and how
real it looks. Fixed poses (made once per room with `poses`), rendered with Spark on this Mac's GPU
(the room call's renderer, bodies at rest), scored with no-reference image quality models.

    # 1. once per room: sample the poses from the room's free floor (saved, then never changed)
    uv run --frozen python scripts/quality/walkthrough.py poses BUNDLE_DIR SCENE.xml VIEWS.json
    # 2. each iteration: render + contact sheet (+ the per-view PNGs for scoring)
    uv run --frozen --with playwright python scripts/quality/walkthrough.py render BUNDLE_DIR \
        SCENE.xml VIEWS.json OUT_STEM            # -> OUT_STEM.jpg, OUT_STEM/*.png
    # 3. scores (MUSIQ, CLIP-IQA, ...) in a separate torch env; compare with an earlier iteration
    uv run --no-project --with pyiqa==0.1.13 --with "setuptools<70" python \
        scripts/quality/walkthrough.py score OUT_STEM [--against OLD_STEM]

Pose kinds (48 in all): `roam` (free floor, any heading, slight down tilt), `wall` (0.45 to 0.6 m
from a wall or furniture, facing it), `down` (looking 55 degrees down at the furniture beside you),
`up` (35 degrees up), `crouch` (eyes at 0.8 m, looking under desks and chairs).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

EYE = 1.64          # standing eye height above the floor, metres
CROUCH = 0.8
CELL = 0.05
BODY = 0.25         # a person's radius: eyes stay this far from anything
SIZE = (800, 600)
F = 525.0           # same 74 degree horizontal field of view as render_bundle.py


def floor_z(scene: Path) -> float:
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(scene))
    g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return float(d.geom_xpos[g][2] + m.geom_size[g][2])


def free_floor(splats, fz: float):
    """2D grid over the room: obstacle cells (splats from knee to head height), the free cells
    connected to the room's middle, and each free cell's distance to the nearest obstacle."""
    from scipy import ndimage

    p, o = splats.positions, splats.opacities
    p = p[o > 0.3]
    lo, hi = np.percentile(p[:, :2], 0.5, 0), np.percentile(p[:, :2], 99.5, 0)
    shape = np.ceil((hi - lo) / CELL).astype(int) + 1
    ij = np.clip(((p[:, :2] - lo) / CELL).astype(int), 0, shape - 1)
    h = p[:, 2] - fz
    occ = np.zeros(shape, int)
    np.add.at(occ, tuple(ij[(h > 0.15) & (h < 1.9)].T), 1)
    floor = np.zeros(shape, int)
    np.add.at(floor, tuple(ij[np.abs(h) < 0.1].T), 1)
    obstacle = occ >= 3
    tall = np.zeros(shape, int)
    np.add.at(tall, tuple(ij[(h > 1.2) & (h < 1.9)].T), 1)
    furniture = obstacle & (tall < 3)          # desks, chairs: things below 1.2 m
    clear = ndimage.distance_transform_edt(~obstacle) * CELL
    ok = (clear > BODY) & ndimage.binary_closing(floor > 0, iterations=2)
    lab, _ = ndimage.label(ok)
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    free = lab == sizes.argmax()
    # direction to the nearest obstacle, for facing walls
    _, near = ndimage.distance_transform_edt(~obstacle, return_indices=True)
    fclear, fnear = ndimage.distance_transform_edt(~furniture, return_indices=True)
    return lo, free, clear, near, (fclear * CELL, fnear)


def spawn_view(bundle: Path, scene: Path) -> dict:
    """A default spawn for the bundle's `view` (the room call starts newcomers there): the free
    floor cell farthest from anything (the middle of the open floor), facing the furniture's
    centre (desks, chairs: what the room is about), looking 11 degrees down."""
    sys.path.insert(0, str(Path(__file__).parent))
    import render_bundle as rb
    from scipy import ndimage

    s = rb.bundle_splats(bundle, scene)
    fz = floor_z(scene)
    lo, free, clear, near, (fclear, fnear) = free_floor(s, fz)
    furniture = fclear == 0
    c = np.unravel_index(np.argmax(np.where(free, ndimage.gaussian_filter(clear, 2), -1)),
                         free.shape)
    xy = lo + (np.asarray(c) + 0.5) * CELL
    f = lo + (np.argwhere(furniture).mean(0) + 0.5) * CELL
    yaw0 = float(np.arctan2(f[1] - xy[1], f[0] - xy[0]))
    # within 25 degrees of the furniture, turn to the widest view: the longest mean ray to the
    # first obstacle at head height over a 70 degree field (so windows and the room fill the frame)
    blocked = clear < CELL

    def depth(a):
        r = np.arange(1, 160) * CELL / 2
        g = ((xy + r[:, None] * [np.cos(a), np.sin(a)] - lo) / CELL).astype(int)
        inside = (g >= 0).all(1) & (g < blocked.shape).all(1)
        hit = ~inside | blocked[np.clip(g[:, 0], 0, blocked.shape[0] - 1),
                                np.clip(g[:, 1], 0, blocked.shape[1] - 1)]
        return r[hit.argmax()] if hit.any() else r[-1]

    yaws = yaw0 + np.radians(np.arange(-25, 26, 5))
    yaw = float(max(yaws, key=lambda y: np.mean([depth(y + np.radians(d))
                                                 for d in range(-35, 36, 5)])))
    return {"pos": [round(float(xy[0]), 3), round(float(xy[1]), 3), round(fz + EYE, 3)],
            "yaw": round(yaw, 4), "pitch": -0.12}


COUNTS = {"roam": 24, "wall": 10, "down": 6, "up": 4, "crouch": 4}


def make_poses(bundle: Path, scene: Path, seed: int = 7, counts: dict | None = None,
               splats=None) -> list[dict]:
    counts = {**{k: 0 for k in COUNTS}, **(counts or COUNTS)}
    sys.path.insert(0, str(Path(__file__).parent))
    import render_bundle as rb

    s = splats if splats is not None else rb.bundle_splats(bundle, scene)
    fz = floor_z(scene)
    lo, free, clear, near, (fclear, fnear) = free_floor(s, fz)
    rng = np.random.default_rng(seed)
    cells = np.argwhere(free)
    xy = lambda c: lo + (np.asarray(c) + 0.5) * CELL  # noqa: E731

    def fps(cand, k):
        """farthest-point sampling: spread k picks over the candidate cells"""
        if k == 0:
            return []
        pick = [cand[rng.integers(len(cand))]]
        d = np.linalg.norm(cand - pick[0], axis=1)
        for _ in range(k - 1):
            pick.append(cand[d.argmax()])
            d = np.minimum(d, np.linalg.norm(cand - pick[-1], axis=1))
        return pick

    def pose(name, kind, c, yaw, pitch, height=EYE):
        e = [*xy(c), fz + height]
        look = [e[0] + np.cos(yaw) * np.cos(pitch), e[1] + np.sin(yaw) * np.cos(pitch),
                e[2] + np.sin(pitch)]
        return {"name": name, "kind": kind, "eye": [round(float(v), 4) for v in e],
                "look": [round(float(v), 4) for v in look]}

    def facing(c, near=near):
        n = near[:, c[0], c[1]]
        d = (n - c) * CELL
        return float(np.arctan2(d[1], d[0]))

    out = []
    for k, c in enumerate(fps(cells, counts['roam'])):
        out.append(pose(f"roam{k:02d}", "roam", c, rng.uniform(-np.pi, np.pi),
                        np.radians(rng.uniform(-20, 5))))
    walls = cells[(clear[tuple(cells.T)] > 0.42) & (clear[tuple(cells.T)] < 0.62)]
    for k, c in enumerate(fps(walls, counts['wall'])):
        out.append(pose(f"wall{k:02d}", "wall", c, facing(c), np.radians(rng.uniform(-12, 8))))
    # furniture: obstacle cells below 1 m (desks, chairs) are what people look down at
    low = cells[fclear[tuple(cells.T)] < 0.5]
    for k, c in enumerate(fps(low, counts['down'])):
        out.append(pose(f"down{k:02d}", "down", c, facing(c, fnear), np.radians(-50)))
    for k, c in enumerate(fps(cells, counts['up'])):
        out.append(pose(f"up{k:02d}", "up", c, rng.uniform(-np.pi, np.pi), np.radians(35)))
    mid = cells[(fclear[tuple(cells.T)] > 0.6) & (fclear[tuple(cells.T)] < 1.2)]
    for k, c in enumerate(fps(mid, counts['crouch'])):
        out.append(pose(f"crouch{k:02d}", "crouch", c, facing(c, fnear), np.radians(-12), CROUCH))
    out = door_poses(scene, counts.get("door", 0), rng, lo, clear, fz) + out
    return out


def door_poses(scene: Path, k: int, rng, lo, clear, fz) -> list[dict]:
    """`door`: 0.3 to 1.1 m in front of each hinged door, looking at the leaf, its frame and the
    wall beside it (the spots right by the entrance that the walk rarely films closely)."""
    import mujoco

    sys.path.insert(0, str(Path(__file__).parent))
    import photo_door as pd

    if k == 0:
        return []
    m = mujoco.MjModel.from_xml_path(str(scene))
    doors = [m.body(b).name for b in range(m.nbody) if "Door" in m.body(b).name
             and any(m.jnt_bodyid[j] == b and m.jnt_type[j] == 3 for j in range(m.njnt))]
    out = []
    for i in range(k * 20):
        if len(out) == k or not doors:
            break
        R, t, gp, gs, centre = pd.leaf(scene, doors[i % len(doors)])
        c = R @ gp + t
        nrm = R[:, 1].copy()
        if np.linalg.norm((c + nrm * 0.3)[:2] - centre) > np.linalg.norm((c - nrm * 0.3)[:2] - centre):
            nrm = -nrm
        across = R[:, 0]
        e = c + nrm * rng.uniform(0.3, 1.1) + across * rng.uniform(-1.2, 1.2) * gs[0]
        g = ((e[:2] - lo) / CELL).astype(int)
        if not (0 <= g[0] < clear.shape[0] and 0 <= g[1] < clear.shape[1]) or clear[g[0], g[1]] < 0.1:
            continue
        e[2] = fz + rng.choice([EYE, EYE, CROUCH])
        look = c + across * rng.uniform(-2.0, 2.0) * gs[0]
        look[2] = e[2] + rng.uniform(-0.6, 0.3)
        out.append({"name": f"door{len(out):02d}", "kind": "door",
                    "eye": [round(float(v), 4) for v in e], "look": [round(float(v), 4) for v in look]})
    return out


def opencv_c2w(v: dict) -> np.ndarray:
    """An upright OpenCV camera-to-world (x right, y down, z forward) for a pose dict."""
    eye, look = np.asarray(v["eye"], float), np.asarray(v["look"], float)
    fwd = (look - eye) / np.linalg.norm(look - eye)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    c2w = np.eye(4)
    c2w[:3, :3] = np.stack([right, np.cross(fwd, right), fwd], 1)
    c2w[:3, 3] = eye
    return c2w


ROUNDS = [  # the progressive pseudo-view rounds: further from the walk each round
    {"roam": 96},
    {"roam": 60, "wall": 36},
    {"roam": 40, "wall": 28, "down": 16, "up": 12},
    {"roam": 32, "wall": 24, "down": 16, "up": 8, "crouch": 16},
]


ROUNDS6 = [
    {"roam": 128},
    {"roam": 88, "wall": 40},
    {"roam": 64, "wall": 40, "down": 12, "up": 12},
    {"roam": 48, "wall": 40, "down": 16, "up": 8, "crouch": 16},
    {"roam": 48, "wall": 40, "down": 16, "up": 8, "crouch": 16},
    {"roam": 48, "wall": 40, "down": 16, "up": 8, "crouch": 16},
]


def train_poses(bundle: Path, scene: Path, out: Path, n_rounds: int = 4,
                scale: float = 1.0, door: int = 0) -> None:
    """[rounds, views, 4, 4] OpenCV poses for the Fixer rounds (seeds apart from the benchmark's);
    6 or more rounds follow ROUNDS6, the last plan repeated; `scale` multiplies the view counts."""
    plan = ROUNDS if n_rounds == 4 else (ROUNDS6 + [ROUNDS6[-1]] * n_rounds)[:n_rounds]
    plan = [{**{k: int(round(v * scale)) for k, v in c.items()}, "door": door} for c in plan]
    sys.path.insert(0, str(Path(__file__).parent))
    import render_bundle as rb

    s = rb.bundle_splats(bundle, scene)
    rounds = [[opencv_c2w(v) for v in make_poses(bundle, scene, 100 + r, c, s)]
              for r, c in enumerate(plan)]
    n = min(len(r) for r in rounds)
    np.save(out, np.asarray([r[:n] for r in rounds], np.float32))
    print(out, (len(rounds), n))


def render(bundle: Path, scene: Path, views: list[dict], stem: Path) -> None:
    from PIL import Image, ImageDraw

    sys.path.insert(0, str(Path(__file__).parent))
    import render_bundle as rb
    from litereality_agent.pipeline.evaluate import fidelity as fd

    rb.SIZE, rb.F = SIZE, F
    renderer = fd.SplatRenderer(gl="metal", timeout_s=1800, settle_ms=1000)
    imgs = rb.render(rb.bundle_splats(bundle, scene), views, renderer)
    stem.mkdir(parents=True, exist_ok=True)
    w, h = SIZE[0] // 2, SIZE[1] // 2
    cols = 8
    sheet = Image.new("RGB", (w * cols, h * -(-len(views) // cols)), (255, 255, 255))
    for k, (v, img) in enumerate(zip(views, imgs)):
        im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
        im.save(stem / f"{v['name']}.png")
        t = im.resize((w, h))
        ImageDraw.Draw(t).text((4, 4), v["name"], fill=(255, 0, 0))
        sheet.paste(t, ((k % cols) * w, (k // cols) * h))
    sheet.save(stem.with_suffix(".jpg"), quality=88)
    print(stem.with_suffix(".jpg"))


METRICS = ("musiq", "clipiqa", "maniqa", "topiq_nr")
# The per-view check: a view is worse when its relative change averaged over METRICS is below
# -TOL. Plain-wall views (mean pixel gradient of the reference below FLAT) are left out of it:
# no-reference models score a cleaner plain wall lower (nothing left to score), which by eye is
# equal or better; they still count in the means.
TOL, FLAT = 0.035, 0.6


def score(stem: Path, against: Path | None, on_modal: bool = False) -> None:
    files = sorted(stem.glob("*.png"))
    out = {}
    if on_modal:   # scripts/quality/iqa_app.py on an L4 (a minute; the Mac's CPU takes an hour)
        import modal

        f = modal.Function.from_name("litereality-iqa", "score", environment_name="main")
        out = f.remote({p.stem: p.read_bytes() for p in files})
    for m in ([] if on_modal else METRICS):
        import pyiqa
        import torch

        dev = torch.device("cpu")   # MPS lacks some pooling sizes these models use
        try:
            f = pyiqa.create_metric(m, device=dev)
        except Exception as e:  # noqa: BLE001: a metric whose weights fail to load is skipped
            print("skip", m, e)
            continue
        for p in files:
            with torch.no_grad():
                out.setdefault(p.stem, {})[m] = round(float(f(str(p))), 4)
        print(m, "done", flush=True)
    from PIL import Image

    for p in files:   # mean absolute pixel gradient: below FLAT a view is a plain wall
        g = np.asarray(Image.open(p).convert("L"), float)
        out[p.stem]["grad"] = round(float(np.abs(np.diff(g, axis=0)).mean()
                                          + np.abs(np.diff(g, axis=1)).mean()), 3)
    mean = {m: round(float(np.mean([v[m] for v in out.values() if m in v])), 4)
            for m in METRICS if any(m in v for v in out.values())}
    res = {"mean": mean, "views": out}
    if against is not None:
        old = json.loads(against.with_suffix(".json").read_text())
        res["against"] = str(against)
        res["worse"] = {m: [k for k in out if m in out[k] and k in old["views"]
                            and out[k][m] < old["views"][k][m] - 0.01 * abs(old["views"][k][m])]
                        for m in mean}
        res["delta"] = {m: round(mean[m] - old["mean"][m], 4) for m in mean if m in old["mean"]}
        # one number per view: the relative change averaged over the metrics (MUSIQ alone marks
        # a cleaner plain wall down: no texture left to score)
        rel = {k: float(np.mean([out[k][m] / old["views"][k][m] - 1 for m in mean
                                 if m in old["views"].get(k, {}) and old["views"][k][m] > 0]))
               for k in out if k in old["views"]}
        res["rel"] = {k: round(v, 4) for k, v in rel.items()}
        flat = {k for k in rel if old["views"][k].get("grad", 1e9) < FLAT}
        res["flat"] = sorted(flat)
        res["worse_combined"] = sorted(k for k, v in rel.items() if v < -TOL and k not in flat)
    stem.with_suffix(".json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "views"}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("poses")
    p.add_argument("bundle", type=Path)
    p.add_argument("scene", type=Path)
    p.add_argument("views", type=Path)
    r = sub.add_parser("render")
    r.add_argument("bundle", type=Path)
    r.add_argument("scene", type=Path)
    r.add_argument("views", type=Path)
    r.add_argument("stem", type=Path)
    t = sub.add_parser("train-poses")
    t.add_argument("bundle", type=Path)
    t.add_argument("scene", type=Path)
    t.add_argument("out", type=Path)
    t.add_argument("--rounds", type=int, default=4)
    t.add_argument("--scale", type=float, default=1.0)
    t.add_argument("--door", type=int, default=0, help="near-door views added to every round")
    sv = sub.add_parser("spawn", help="print (or with --write, store) the bundle's spawn view")
    sv.add_argument("bundle", type=Path)
    sv.add_argument("scene", type=Path)
    sv.add_argument("--write", action="store_true")
    s = sub.add_parser("score")
    s.add_argument("stem", type=Path)
    s.add_argument("--against", type=Path)
    s.add_argument("--modal", action="store_true", help="score on Modal (iqa_app.py, deployed)")
    a = ap.parse_args()
    if a.cmd == "poses":
        v = make_poses(a.bundle, a.scene)
        a.views.write_text(json.dumps(v, indent=1))
        print(len(v), "poses ->", a.views)
    elif a.cmd == "spawn":
        v = spawn_view(a.bundle, a.scene)
        if a.write:
            meta = json.loads((a.bundle / "splat.json").read_text())
            meta["view"] = v
            (a.bundle / "splat.json").write_text(json.dumps(meta, indent=1))
        print(json.dumps(v))
    elif a.cmd == "train-poses":
        train_poses(a.bundle, a.scene, a.out, a.rounds, a.scale, a.door)
    elif a.cmd == "render":
        render(a.bundle, a.scene, json.loads(a.views.read_text()), a.stem)
    else:
        score(a.stem, a.against, a.modal)


if __name__ == "__main__":
    main()
