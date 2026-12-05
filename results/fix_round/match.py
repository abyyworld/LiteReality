"""Find the room-call camera behind each of the user's screenshots of the live atrium.

The call's walker: eye 1.6 m over the floor, yaw/pitch, no roll, vertical FOV 70 deg on a canvas
the screenshot only crops, so the fit is (x, y, yaw, pitch) plus the crop's focal length and
principal point (f, cx, cy in the screenshot's own pixels), and for the door views the door's
hinge angle. Each candidate is drawn by Spark on Metal (the room call's SparkRenderer options)
from the SERVED room (room splat + bodies at the corrected physics poses) and scored against the
screenshot by local-contrast and edge correlation at a small size (colour and tone differ).

    uv run --frozen --with playwright python results/fix_round/match.py seeds   # contact sheet
    uv run --frozen --with playwright python results/fix_round/match.py opt [view ...]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402

SHOTS = Path("/private/tmp/claude-501/-Users-abyyworld-Desktop-llms-working-here-litereality/"
             "3dba2112-c4f5-423b-8511-99fb562955c0/images")
VIEWS = C.OUT / "views"
WORK_W = 168
DOOR_ANGLES = (0, 30, 50, 70, 90)          # degrees: the served bundles the door search draws from
# Screenshot pixels that are not the room (the call's toolbar, phone bars, a dark margin).
MASKS = {
    "2": [],
    "3": [(0, 0, 30, 956)],
    "4": [(0, 0, 1070, 130), (0, 1395, 1070, 1468), (0, 0, 20, 1468)],
    "5": [(0, 1245, 1032, 1272)],
}
# Hand seeds: x, y, yaw deg, pitch deg, f, cx, cy (screenshot px), door deg.
SEEDS = {
    "2": [(0.00, 0.10, 138, -33, 1100, 470, 567, 0), (0.10, 0.20, 140, -30, 1100, 470, 567, 0),
          (-0.10, 0.00, 135, -35, 1100, 470, 567, 0), (0.05, 0.30, 145, -30, 1100, 470, 567, 0),
          (-0.15, 0.25, 138, -33, 1100, 470, 567, 0)],
    "3": [(0.30, 0.30, 165, -25, 1100, 506, 400, 0), (0.50, 0.20, 163, -22, 1100, 506, 400, 0),
          (0.60, 0.50, 168, -22, 1100, 506, 400, 0), (0.40, 0.60, 170, -22, 1100, 506, 400, 0)],
    "4": [(-0.20, 0.40, -8, -8, 1100, 550, 625, 70), (-0.30, 0.30, -5, -8, 1100, 550, 625, 80),
          (-0.10, 0.50, -10, -8, 1100, 550, 625, 60)],
    "5": [(-0.50, 0.10, 48, -12, 1100, 516, 500, 90), (-0.60, 0.00, 50, -12, 1100, 516, 500, 90),
          (-0.40, 0.20, 52, -12, 1100, 516, 500, 80), (-0.70, 0.20, 45, -10, 1100, 516, 500, 90)],
}
# The room's floor outline (physics floor_photo_0), for keeping candidate eyes inside.
ROOM = np.array([(0.5232, 2.6491), (1.9705, 0.8054), (-0.8075, -1.3755), (-2.2549, 0.4681)])


def inside_room(x, y, margin=0.15) -> bool:
    n = len(ROOM)
    for i in range(n):
        a, b = ROOM[i], ROOM[(i + 1) % n]
        e = b - a
        nrm = np.array([-e[1], e[0]]) / np.linalg.norm(e)
        centre = ROOM.mean(0)
        if (centre - a) @ nrm < 0:
            nrm = -nrm
        if (np.array([x, y]) - a) @ nrm < margin:
            return False
    return True
BOUNDS = {"x": (-2.0, 1.8), "y": (-1.2, 2.4)}


def shot(view: str) -> tuple[np.ndarray, np.ndarray]:
    im = Image.open(SHOTS / f"{view}.webp").convert("RGB")
    arr = np.asarray(im, float) / 255.0
    mask = np.ones(arr.shape[:2], bool)
    for x0, y0, x1, y1 in MASKS[view]:
        mask[y0:y1, x0:x1] = False
    return arr, mask


def work_size(full) -> tuple[int, int]:
    w, h = full
    return WORK_W, int(round(h * WORK_W / w))


def small(arr: np.ndarray, size) -> np.ndarray:
    img = Image.fromarray(np.clip(arr * 255 + 0.5, 0, 255).astype(np.uint8))
    return np.asarray(img.resize(size, Image.BOX), float) / 255.0


def feats(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    g = rgb @ np.array([0.299, 0.587, 0.114])
    g = ndimage.gaussian_filter(g, 0.8)
    m = ndimage.gaussian_filter(g, 6)
    d = g - m
    s = np.sqrt(ndimage.gaussian_filter(d * d, 6) + 1e-4)
    ln = d / s
    gx, gy = ndimage.sobel(g, 1), ndimage.sobel(g, 0)
    mag = np.hypot(gx, gy)
    return ln, mag


def ncc(a, b, m):
    a, b = a[m], b[m]
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9))


class Target:
    def __init__(self, view: str):
        self.view = view
        self.full_arr, self.full_mask = shot(view)
        self.full = (self.full_arr.shape[1], self.full_arr.shape[0])
        self.size = work_size(self.full)
        self.k = self.size[0] / self.full[0]
        self.rgb = small(self.full_arr, self.size)
        m = np.asarray(Image.fromarray(self.full_mask.astype(np.uint8) * 255).resize(
            self.size, Image.BOX)) > 250
        self.mask = ndimage.binary_erosion(m, iterations=3)
        self.ln, self.mag = feats(self.rgb)

    def cam(self, p, size=None, scale=None):
        x, y, yaw, pitch, f, cx, cy, _door = p
        size = size or self.size
        k = scale if scale is not None else self.k
        pose = C.cam_pose((x, y, C.EYE_Z), np.radians(yaw), np.radians(pitch))
        return C.three_cam(pose, f * k, cx * k, cy * k, size)

    def score(self, rgba) -> float:
        rgb = C.over_bg(rgba)
        ln, mag = feats(rgb)
        return 0.5 * ncc(ln, self.ln, self.mask) + 0.5 * ncc(mag, self.mag, self.mask)


def door_routes(bundle=C.LIVE) -> dict[str, bytes]:
    routes = {}
    for a in DOOR_ANGLES:
        s, *_ = C.served(bundle, np.radians(a))
        routes[f"/door{a}.spz"] = C.encode(s)
    return routes


def nearest_door(a: float) -> int:
    return min(DOOR_ANGLES, key=lambda d: abs(d - a))


def render_params(render, tgt: Target, params, size=None, scale=None, settle_ms=0):
    out = [None] * len(params)
    by_door = {}
    for i, p in enumerate(params):
        by_door.setdefault(nearest_door(p[7]), []).append(i)
    for d, idx in by_door.items():
        imgs = render(f"/door{d}.spz", [tgt.cam(params[i], size, scale) for i in idx],
                      size or tgt.size, settle_ms)
        for i, im in zip(idx, imgs):
            out[i] = im
    return out


def sheet(rows, path: Path, h=300):
    tiles = []
    for row in rows:
        ims = [Image.fromarray(np.clip(r * 255 + .5, 0, 255).astype(np.uint8)) for r in row]
        ims = [im.resize((int(im.width * h / im.height), h)) for im in ims]
        w = sum(im.width for im in ims)
        t = Image.new("RGB", (w, h))
        x = 0
        for im in ims:
            t.paste(im, (x, 0))
            x += im.width
        tiles.append(t)
    W = max(t.width for t in tiles)
    out = Image.new("RGB", (W, h * len(tiles)))
    for k, t in enumerate(tiles):
        out.paste(t, (0, k * h))
    out.save(path, quality=88)


def perturb(p, s, rng, door_free):
    for _ in range(50):
        q = _perturb(p, s, rng, door_free)
        if inside_room(q[0], q[1]):
            return q
    return tuple(p)


def _perturb(p, s, rng, door_free):
    q = list(p)
    q[0] += rng.normal(0, 0.25 * s)
    q[1] += rng.normal(0, 0.25 * s)
    q[2] += rng.normal(0, 10 * s)
    q[3] += rng.normal(0, 7 * s)
    q[4] *= float(np.exp(rng.normal(0, 0.12 * s)))
    q[5] += rng.normal(0, 60 * s)
    q[6] += rng.normal(0, 80 * s)
    if door_free:
        q[7] = float(np.clip(q[7] + rng.normal(0, 25 * s), 0, 100))
    q[0] = float(np.clip(q[0], *BOUNDS["x"]))
    q[1] = float(np.clip(q[1], *BOUNDS["y"]))
    q[3] = float(np.clip(q[3], -77, 77))
    q[4] = float(np.clip(q[4], 650, 1900))
    return tuple(q)


def optimise(render, view: str, seeds, rounds=7, first=72, per=40, keep=6, seed=0):
    tgt = Target(view)
    rng = np.random.default_rng(seed)
    door_free = view in ("4", "5")
    cands = list(seeds)
    for s in seeds:
        cands += [perturb(s, 1.6, rng, door_free) for _ in range(first // len(seeds))]
    scored = []
    t0 = time.time()
    for r in range(rounds):
        imgs = render_params(render, tgt, cands)
        scored += [(tgt.score(im), c) for im, c in zip(imgs, cands)]
        scored.sort(key=lambda t: -t[0])
        best = [c for _, c in scored[:keep]]
        sc = 1.0 * 0.6 ** r
        print(f"  view {view} round {r}: best {scored[0][0]:.4f} {np.round(scored[0][1], 3)} "
              f"({len(scored)} drawn, {time.time() - t0:.0f} s)", flush=True)
        cands = [perturb(best[i % keep], sc, rng, door_free) for i in range(per)]
    return scored, tgt


def main():
    mode = sys.argv[1]
    views = sys.argv[2:] or list(SEEDS)
    routes = door_routes()
    with C.spark_session(routes, label="match") as render:
        if mode == "seeds":
            for v in views:
                tgt = Target(v)
                imgs = render_params(render, tgt, SEEDS[v])
                rows = [[tgt.rgb] + [C.over_bg(im) for im in imgs]]
                print(v, [round(tgt.score(im), 4) for im in imgs])
                sheet(rows, VIEWS / f"seeds_{v}.jpg")
        elif mode == "opt":
            found = {}
            path = VIEWS / "match_search.json"
            if path.is_file():
                found = json.loads(path.read_text())
            for v in views:
                seeds = [tuple(s) for s in SEEDS[v]]
                if v in found:
                    seeds = [tuple(found[v]["best"])] + seeds
                scored, tgt = optimise(render, v, seeds)
                top = [c for _, c in scored[:4]]
                imgs = render_params(render, tgt, top)
                sheet([[tgt.rgb] + [C.over_bg(im) for im in imgs]], VIEWS / f"match_{v}.jpg")
                found[v] = {"best": list(scored[0][1]), "score": scored[0][0],
                            "top": [[s, list(c)] for s, c in scored[:8]]}
                path.write_text(json.dumps(found, indent=1))


if __name__ == "__main__":
    main()
