"""Where an avatar can walk in a room: an occupancy grid from the room's MuJoCo geoms, and paths.

AvatarPilot moves a person's avatar to the remote room's own places (a free chair, the door, an
object to pick up); its locomotion "follows the horizontal direction towards the target ...
avoiding obstacles in its environment" (Wang et al., ISMAR 2024 Adjunct, sec. 2.1.2). Here the
obstacles are the room's physics: every colliding geom that stands in the body's height band
(walls, desks, chairs, cabinets) is rasterized from its oriented box onto a 5 cm floor grid,
inflated by the body's radius, and A* finds the way; the path is then pulled tight (line of
sight) and its corners rounded, so the avatar walks smooth curves around desks and chairs.

The grid is rebuilt when things move (a chair pushed away), cheaply: it is keyed on the bodies'
rounded positions.
"""

from __future__ import annotations

import heapq
import math

import mujoco
import numpy as np
from scipy import ndimage

CELL = 0.05            # m
RADIUS = 0.22          # the body's half width (with a little air)
BAND = (0.05, 1.7)     # what can block a walking body, over the floor (m)


def floor_height(model: mujoco.MjModel, data: mujoco.MjData) -> float:
    """The top of the room's floor geom ("floor" in its name, or a plane), else the lowest body."""
    tops = []
    for g in range(model.ngeom):
        name = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "").lower()
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
            tops.append(float(data.geom_xpos[g][2]))
        elif name == "floor" or name.startswith("floor") and model.geom_contype[g]:
            lo, hi = _box(model, data, g)
            tops.append(float(hi[2]))
    if tops:
        return min(tops)
    zs = [_box(model, data, g)[0][2] for g in range(model.ngeom) if model.geom_bodyid[g] > 0]
    return float(min(zs)) if zs else 0.0


def _box(model, data, g) -> tuple[np.ndarray, np.ndarray]:
    c, h = model.geom_aabb[g, :3], model.geom_aabb[g, 3:]
    R = data.geom_xmat[g].reshape(3, 3)
    wc = data.geom_xpos[g] + R @ c
    wh = np.abs(R) @ h
    return wc - wh, wc + wh


def _root_body(model, b: int) -> int:
    while b > 0 and model.body_parentid[b] != 0:
        b = int(model.body_parentid[b])
    return b


class Grid:
    """Free (True) / blocked cells over the room's floor; x = MuJoCo x, y = MuJoCo y."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, *, ignore: set[str] = frozenset(),
                 radius: float = RADIUS) -> None:
        self._src, self.ignore, self.radius = (model, data), set(ignore), radius
        self.floor = floor_height(model, data)
        lo_b, hi_b = self.floor + BAND[0], self.floor + BAND[1]
        feet = []
        allpts = []
        for g in range(model.ngeom):
            if model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0:
                continue                                   # visual only (photo surfaces)
            if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
                continue
            b = int(model.geom_bodyid[g])
            root = _root_body(model, b) if b > 0 else 0
            if root and (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, root) or "") in ignore:
                continue
            gname = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "").lower()
            lo, hi = _box(model, data, g)
            if gname.startswith("floor") or gname.startswith("ceiling"):
                continue
            allpts += [lo[:2], hi[:2]]
            if hi[2] < lo_b or lo[2] > hi_b:
                continue
            c, h = model.geom_aabb[g, :3], model.geom_aabb[g, 3:]
            R = data.geom_xmat[g].reshape(3, 3)
            wc = data.geom_xpos[g] + R @ c
            corners = np.array([wc + R @ (h * s) for s in
                                ((1, 1, 1), (1, -1, 1), (-1, -1, 1), (-1, 1, 1),
                                 (1, 1, -1), (1, -1, -1), (-1, -1, -1), (-1, 1, -1))])[:, :2]
            feet.append(corners)
        pts = np.array(allpts) if allpts else np.zeros((2, 2))
        self.lo = pts.min(axis=0) - 0.3
        hi = pts.max(axis=0) + 0.3
        self.shape = (int(math.ceil((hi[0] - self.lo[0]) / CELL)), int(math.ceil((hi[1] - self.lo[1]) / CELL)))
        blocked = np.zeros(self.shape, bool)
        xs = self.lo[0] + (np.arange(self.shape[0]) + 0.5) * CELL
        ys = self.lo[1] + (np.arange(self.shape[1]) + 0.5) * CELL
        for corners in feet:
            hull = _hull(corners)
            i0, j0 = self.cell(corners.min(axis=0))
            i1, j1 = self.cell(corners.max(axis=0))
            i0, j0 = max(i0, 0), max(j0, 0)
            i1, j1 = min(i1 + 1, self.shape[0] - 1), min(j1 + 1, self.shape[1] - 1)
            if i1 < i0 or j1 < j0:
                continue
            X, Y = np.meshgrid(xs[i0:i1 + 1], ys[j0:j1 + 1], indexing="ij")
            inside = np.ones(X.shape, bool)
            for k in range(len(hull)):
                a, b = hull[k], hull[(k + 1) % len(hull)]
                inside &= (b[0] - a[0]) * (Y - a[1]) - (b[1] - a[1]) * (X - a[0]) >= -1e-9
            blocked[i0:i1 + 1, j0:j1 + 1] |= inside
        self.blocked = blocked
        dist = ndimage.distance_transform_edt(~blocked) * CELL
        self.clear = dist                                  # m to the nearest blocked cell
        self.free = dist > radius

    def without(self, names: set[str]) -> Grid:
        """The same room with these bodies left out (the chair one is about to sit on)."""
        return Grid(*self._src, ignore=self.ignore | set(names), radius=self.radius)

    def cell(self, p) -> tuple[int, int]:
        return int((p[0] - self.lo[0]) // CELL), int((p[1] - self.lo[1]) // CELL)

    def centre(self, c) -> np.ndarray:
        return self.lo + (np.array(c, float) + 0.5) * CELL

    def inside(self, c) -> bool:
        return 0 <= c[0] < self.shape[0] and 0 <= c[1] < self.shape[1]

    def is_free(self, p) -> bool:
        c = self.cell(p)
        return self.inside(c) and bool(self.free[c])

    def nearest_free(self, p, max_m: float = 2.0) -> np.ndarray | None:
        c = self.cell(p)
        r = int(max_m / CELL)
        i0, i1 = max(c[0] - r, 0), min(c[0] + r + 1, self.shape[0])
        j0, j1 = max(c[1] - r, 0), min(c[1] + r + 1, self.shape[1])
        if i1 <= i0 or j1 <= j0:
            return None
        win = self.free[i0:i1, j0:j1]
        if not win.any():
            return None
        ii, jj = np.nonzero(win)
        d = (ii + i0 - c[0]) ** 2 + (jj + j0 - c[1]) ** 2
        k = int(np.argmin(d))
        return self.centre((ii[k] + i0, jj[k] + j0))

    def line_free(self, a, b) -> bool:
        n = max(2, int(np.linalg.norm(np.asarray(b) - np.asarray(a)) / (CELL * 0.5)))
        for t in np.linspace(0, 1, n):
            if not self.is_free(np.asarray(a) + (np.asarray(b) - np.asarray(a)) * t):
                return False
        return True

    def astar(self, a, b) -> list[np.ndarray] | None:
        s, g = self.cell(a), self.cell(b)
        if not (self.inside(s) and self.inside(g) and self.free[s] and self.free[g]):
            return None
        free, clear = self.free, self.clear
        open_ = [(0.0, 0.0, s)]
        came = {s: None}
        cost = {s: 0.0}
        steps = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
                 (1, 1, 1.4142), (1, -1, 1.4142), (-1, 1, 1.4142), (-1, -1, 1.4142)]

        def h(c):
            dx, dy = abs(c[0] - g[0]), abs(c[1] - g[1])
            return max(dx, dy) + 0.4142 * min(dx, dy)
        while open_:
            _, cs, c = heapq.heappop(open_)
            if c == g:
                break
            if cs > cost.get(c, 1e18):
                continue
            for dx, dy, w in steps:
                n = (c[0] + dx, c[1] + dy)
                if not (0 <= n[0] < self.shape[0] and 0 <= n[1] < self.shape[1]) or not free[n]:
                    continue
                # Keep a little away from furniture where there is room (cost near walls).
                nc = cs + w * (1.0 + 0.6 * max(0.0, 0.45 - float(clear[n])))
                if nc < cost.get(n, 1e18):
                    cost[n], came[n] = nc, c
                    heapq.heappush(open_, (nc + h(n), nc, n))
        if g not in came:
            return None
        out, c = [], g
        while c is not None:
            out.append(self.centre(c))
            c = came[c]
        return out[::-1]


def _hull(p: np.ndarray) -> np.ndarray:
    """Convex hull (counter-clockwise) of 2D points."""
    pts = sorted(set(map(tuple, np.round(p, 6))))
    if len(pts) <= 2:
        return np.array(pts)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for q in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], q) <= 0:
            lower.pop()
        lower.append(q)
    for q in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], q) <= 0:
            upper.pop()
        upper.append(q)
    return np.array(lower[:-1] + upper[:-1])


def _pull(grid: Grid, pts: list[np.ndarray]) -> list[np.ndarray]:
    """String pulling: drop every waypoint the previous kept one can see past."""
    if len(pts) <= 2:
        return pts
    out = [pts[0]]
    i = 0
    while i < len(pts) - 1:
        j = len(pts) - 1
        while j > i + 1 and not grid.line_free(pts[i], pts[j]):
            j -= 1
        out.append(pts[j])
        i = j
    return out


def _round(pts: list[np.ndarray], r: float = 0.35) -> list[np.ndarray]:
    """Round each corner with a quadratic arc of radius ~r, sampled every ~10 cm."""
    if len(pts) <= 2:
        return pts
    out = [pts[0]]
    for k in range(1, len(pts) - 1):
        a, b, c = pts[k - 1], pts[k], pts[k + 1]
        la, lc = np.linalg.norm(b - a), np.linalg.norm(c - b)
        d = min(r, 0.45 * la, 0.45 * lc)
        p0 = b + (a - b) / (la or 1) * d
        p2 = b + (c - b) / (lc or 1) * d
        for t in np.linspace(0, 1, 6):
            out.append((1 - t) ** 2 * p0 + 2 * (1 - t) * t * b + t * t * p2)
    out.append(pts[-1])
    return out


def plan(grid: Grid, start, goal) -> tuple[list[list[float]], bool]:
    """A walkable path start -> goal (MuJoCo xy), corners rounded. When the goal itself is in the
    inflated zone (a chair tucked under a desk), the path goes to the nearest free cell and the
    last metre is a straight step in. Returns (points, ok) where ok is False only when no way
    was found at all (then the straight line)."""
    start, goal = np.asarray(start[:2], float), np.asarray(goal[:2], float)
    if np.linalg.norm(goal - start) < 0.05:
        return [_r(start), _r(goal)], True
    if grid.line_free(start, goal):
        return [_r(start), _r(goal)], True
    s = start if grid.is_free(start) else grid.nearest_free(start, 1.0)
    g = goal if grid.is_free(goal) else grid.nearest_free(goal, 1.2)
    if s is None or g is None:
        return [_r(start), _r(goal)], False
    pts = grid.astar(s, g)
    if pts is None:
        return [_r(start), _r(goal)], False
    pts[0], pts[-1] = s, g
    pts = _pull(grid, pts)
    if np.linalg.norm(start - s) > 0.02:
        pts.insert(0, start)
    if np.linalg.norm(goal - g) > 0.02:
        pts.append(goal)
    pts = _round(pts)
    # drop near-duplicates
    out = [pts[0]]
    for p in pts[1:]:
        if np.linalg.norm(p - out[-1]) > 0.03:
            out.append(p)
    if len(out) == 1:
        out.append(goal)
    return [_r(p) for p in out], True


def _r(p) -> list[float]:
    return [round(float(p[0]), 3), round(float(p[1]), 3)]


def path_length(path) -> float:
    return float(sum(math.dist(path[i], path[i + 1]) for i in range(len(path) - 1)))
