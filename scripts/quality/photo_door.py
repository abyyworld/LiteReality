"""A door leaf rebuilt from the scan's own photos: the leaf is flat, so its room-side face is the
photos rectified onto its plane (a per-pixel median of the sharpest, most frontal views, views
that disagree with the median dropped: those caught the door open or a person in front), laid
out as a grid of thin splats. Crisp from 30 cm, where the trained leaf smears (it is a large
plain surface seen mostly from afar and at an angle). The corridor face, never filmed, gets the
same veneer mirrored at a coarser grid; the four edges a darker veneer.

    uv run --frozen python scripts/quality/photo_door.py BUNDLE_DIR SCENE.xml DATASET.tar \
        [--body Wall0_Door_0] [--mm 4] [--sheet OUT.jpg]

Replaces the body's SPZ in BUNDLE_DIR (content-hashed name) and its count in splat.json.
Colours are matched to the trained leaf's (median per channel), so it sits in the room's
exposure.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import struct
import sys
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image

from litereality_agent.models.splat import spz
from litereality_agent.models.splat.spz import Splats

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "difix"))
from poses import read_images_bin  # noqa: E402

TEX_MM = 2.0
CAM_PARAMS = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12}


def read_cameras_bin(data: bytes) -> dict[int, tuple[int, int, np.ndarray]]:
    f = io.BytesIO(data)
    (n,) = struct.unpack("<Q", f.read(8))
    out = {}
    for _ in range(n):
        cid, model, w, h = struct.unpack("<iiQQ", f.read(24))
        p = np.frombuffer(f.read(8 * CAM_PARAMS[model]), "<f8")
        fx, fy = (p[0], p[0]) if model in (0, 2, 3) else (p[0], p[1])
        cx, cy = (p[1], p[2]) if model in (0, 2, 3) else (p[2], p[3])
        out[cid] = (int(w), int(h), np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]))
    return out


def leaf(scene: Path, body: str):
    """World pose of the body and its leaf box (centre, half size) in the body's frame."""
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(scene))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body)
    g = [i for i in range(m.ngeom) if m.geom_bodyid[i] == b and m.geom_type[i] == 6]
    g = max(g, key=lambda i: np.prod(m.geom_size[i]))
    floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    centre = d.geom_xpos[floor][:2] if floor >= 0 else np.zeros(2)
    return (d.xmat[b].reshape(3, 3).copy(), d.xpos[b].copy(), m.geom_pos[g].copy(),
            m.geom_size[g].copy(), centre)


def homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    A = []
    for (x, y), (u, v) in zip(src, dst):
        A += [[x, y, 1, 0, 0, 0, -u * x, -u * y, -u], [0, 0, 0, x, y, 1, -v * x, -v * y, -v]]
    _, _, vt = np.linalg.svd(np.asarray(A))
    return vt[-1].reshape(3, 3) / vt[-1, -1]


def rectify(img: np.ndarray, H: np.ndarray, tw: int, th: int) -> np.ndarray:
    """Texture pixel (i, j) <- image at H @ (j + 0.5, i + 0.5, 1), bilinear."""
    jj, ii = np.meshgrid(np.arange(tw) + 0.5, np.arange(th) + 0.5)
    p = H @ np.stack([jj.ravel(), ii.ravel(), np.ones(jj.size)])
    u, v = p[0] / p[2] - 0.5, p[1] / p[2] - 0.5
    u0, v0 = np.clip(np.floor(u).astype(int), 0, img.shape[1] - 2), \
        np.clip(np.floor(v).astype(int), 0, img.shape[0] - 2)
    fu, fv = np.clip(u - u0, 0, 1)[:, None], np.clip(v - v0, 0, 1)[:, None]
    c = (img[v0, u0] * (1 - fu) * (1 - fv) + img[v0, u0 + 1] * fu * (1 - fv)
         + img[v0 + 1, u0] * (1 - fu) * fv + img[v0 + 1, u0 + 1] * fu * fv)
    return c.reshape(th, tw, 3)


def texture(scene: Path, body: str, dataset: Path, top: int = 24):
    R, t, gp, gs, centre = leaf(scene, body)
    # the two broad faces: local y = gp.y -+ gs.y; the room side is the one nearer the centre
    faces = []
    for sgn in (-1, 1):
        c = R @ (gp + np.array([0, sgn * gs[1], 0])) + t
        faces.append((np.linalg.norm(c[:2] - centre), sgn))
    sgn = min(faces)[1]
    normal = R[:, 1] * sgn
    y = gp[1] + sgn * gs[1]
    # face corners in body frame: x across (0 = hinge side as stored), z up
    def world(x, z):
        return R @ np.array([x, y, z]) + t
    x0, x1, z0, z1 = gp[0] - gs[0], gp[0] + gs[0], gp[2] - gs[2], gp[2] + gs[2]
    tw, th = int(round((x1 - x0) * 1000 / TEX_MM)), int(round((z1 - z0) * 1000 / TEX_MM))
    corners = np.array([world(x0, z1), world(x1, z1), world(x1, z0), world(x0, z0)])
    tex_xy = np.array([[0, 0], [tw, 0], [tw, th], [0, th]], float)
    with tarfile.open(dataset) as tf:
        cams = read_cameras_bin(tf.extractfile("sparse/0/cameras.bin").read())
        imgs = read_images_bin(tf.extractfile("sparse/0/images.bin").read())
        w, h, K = next(iter(cams.values()))
        cands = []
        jj, ii = np.meshgrid(np.linspace(0.05, 0.95, 12), np.linspace(0.05, 0.95, 24))
        probe = np.array([world(x0 + (x1 - x0) * a, z1 - (z1 - z0) * b)
                          for a, b in zip(jj.ravel(), ii.ravel())])
        for name, c2w in imgs:
            cam = c2w[:3, 3] - corners.mean(0)
            dist = np.linalg.norm(cam)
            cos = float(cam @ normal / dist)
            if cos < 0.4 or dist > 4.0 or dist < 0.5:
                continue
            pc = (probe - c2w[:3, 3]) @ c2w[:3, :3]
            if (pc[:, 2] < 0.2).any():
                continue
            uv = (K @ (pc / pc[:, 2:]).T).T[:, :2]
            seen = ((uv[:, 0] > 5) & (uv[:, 0] < w - 5) & (uv[:, 1] > 5) & (uv[:, 1] < h - 5)).mean()
            if seen < 0.3:
                continue
            pcc = (corners - c2w[:3, 3]) @ c2w[:3, :3]
            cuv = (K @ (pcc / pcc[:, 2:]).T).T[:, :2]
            cands.append((cos * seen / dist, name, cuv))
        cands.sort(key=lambda c: -c[0])
        warps = []
        for _s, name, uv in cands[:top]:
            img = np.asarray(Image.open(tf.extractfile(f"images/{name}")).convert("RGB"),
                             np.float32) / 255
            H = homography(tex_xy, uv)
            jj2, ii2 = np.meshgrid(np.arange(tw) + 0.5, np.arange(th) + 0.5)
            p = H @ np.stack([jj2.ravel(), ii2.ravel(), np.ones(jj2.size)])
            u, v = p[0] / p[2], p[1] / p[2]
            ok = ((u > 2) & (u < w - 3) & (v > 2) & (v < h - 3)).reshape(th, tw)
            r = rectify(img, H, tw, th)
            r[~ok] = np.nan
            warps.append(r)
    if len(warps) < 3:
        raise SystemExit(f"only {len(warps)} photos see the {body} face")
    W = np.stack(warps)
    med = np.nanmedian(W, 0)
    for _ in range(2):   # exposure: each photo's gain against the median where it sees the face
        g = np.nanmedian((med / np.clip(W, 1e-3, None)).reshape(len(W), -1, 3), 1)
        W = W * g[:, None, None, :]
        med = np.nanmedian(W, 0)
    err = np.nanmean(np.abs(W - med).reshape(len(W), -1), 1)
    keep = err <= np.nanpercentile(err, 70)
    tex = np.nanmedian(W[keep], 0)
    unseen = np.isnan(med[..., 0])          # no photo at all, kept or not
    tex = np.where(np.isnan(tex), med, tex)
    tex = np.where(np.isnan(tex), np.nanmedian(tex.reshape(-1, 3), 0), tex)
    cover = (~np.isnan(W[keep][..., 0])).sum(0)
    tex = fill_unseen(tex, unseen)
    tex = trim_frame(tex)
    tex = even_light(tex)
    print(f"{body}: {len(cands)} photos see the face; {int(keep.sum())} of {len(W)} kept; "
          f"texture {tw}x{th}; pixels seen by >=3 kept photos {float((cover >= 3).mean()):.2f}",
          flush=True)
    return tex, (R, t, gp, gs, sgn), [c[1] for c in cands[:top]]


def fill_unseen(tex: np.ndarray, hole: np.ndarray) -> np.ndarray:
    """Pixels no photo saw: the same veneer from further down or up the leaf (the grain runs
    vertically), the shift chosen where the source is seen and plainest, feathered in."""
    if not hole.any():
        return tex
    from scipy.ndimage import gaussian_filter

    th = tex.shape[0]
    lum = tex.mean(-1)
    edge = np.abs(np.diff(lum, axis=0, prepend=lum[:1])) + np.abs(np.diff(lum, axis=1, prepend=lum[:, :1]))
    ii, jj = np.nonzero(hole)
    best = None
    for off in list(range(-th + 1, -th // 5, 8)) + list(range(th // 5, th, 8)):
        si = ii + off
        if si.min() < 0 or si.max() >= th:
            continue
        if hole[si, jj].mean() > 0.01:
            continue
        cost = edge[si, jj].mean()
        if best is None or cost < best[0]:
            best = (cost, off)
    if best is None:
        return tex
    src = np.roll(tex, -best[1], axis=0)
    from scipy.ndimage import binary_dilation
    ring = binary_dilation(hole, iterations=10) & ~hole       # match the light around the hole
    gain = float(np.clip(tex[ring].mean() / max(src[ring].mean(), 1e-3), 0.8, 1.25))
    src = src * gain
    a = gaussian_filter(hole.astype(float), 6)[..., None]
    a = np.maximum(a, hole[..., None])
    print(f"filled {int(hole.sum())} unseen texture pixels from {best[1]} rows away", flush=True)
    return tex * (1 - a) + src * a


def even_light(tex: np.ndarray, sigma: float = 30) -> np.ndarray:
    """Seams between photos taken at other exposures: the veneer's low frequencies (8 cm and
    up, measured on veneer pixels only) replaced by a plane fit, so the grain stays and the
    blotches and wedges go. The glass, handle and closer (far from the veneer's colour) are
    left as they are."""
    from scipy.ndimage import binary_erosion, gaussian_filter

    lum = tex.mean(-1)
    # veneer by its hue (warm: red over blue), not its brightness, which is what varies
    r, g, b = tex[..., 0], tex[..., 1], tex[..., 2]
    wood = ((r - b) > 0.12) & (r >= g) & (lum > 0.15)
    wood = binary_erosion(wood, iterations=3)
    m = wood.astype(float)
    B = np.stack([gaussian_filter(tex[..., c] * m, sigma) for c in range(3)], -1) / \
        np.clip(gaussian_filter(m, sigma), 1e-3, None)[..., None]
    th, tw = lum.shape
    yy, xx = np.mgrid[0:th, 0:tw] / max(th, tw)
    A = np.stack([np.ones(wood.sum()), xx[wood], yy[wood]], 1)
    fit = np.stack([np.stack([np.ones_like(xx), xx, yy], -1)
                    @ np.linalg.lstsq(A, tex[..., c][wood], rcond=None)[0] for c in range(3)], -1)
    soft = gaussian_filter(wood.astype(float), 2)[..., None]
    out = tex * (1 - soft) + tex * fit / np.clip(B, 1e-3, None) * soft
    return np.clip(out, 0, 1)


def trim_frame(tex: np.ndarray) -> np.ndarray:
    """The fitted leaf box can overlap the dark door frame by a few cm: rows / columns at the
    border much darker than the veneer are cut and the rest stretched back to the box."""
    lum = tex.mean(-1)
    wood = np.median(lum)
    th, tw = lum.shape
    cols, rows = np.percentile(lum, 30, 0), np.percentile(lum, 30, 1)

    def run(v, limit):
        """rows / columns to cut at this border: up to the last one in the border band that is
        well below the veneer's level"""
        dark = np.nonzero(v[:limit] < 0.75 * np.median(v))[0]
        return int(dark[-1]) + 1 if len(dark) else 0
    l, r = run(cols, tw // 12), run(cols[::-1], tw // 12)
    t, b = run(rows, th // 12), run(rows[::-1], th // 12)
    if l + r + t + b == 0:
        return tex
    core = tex[t:th - b, l:tw - r]
    print(f"trimmed the frame: left {l}, right {r}, top {t}, bottom {b} px", flush=True)
    return np.asarray(Image.fromarray((np.clip(core, 0, 1) * 65535 / 65535 * 255).astype(np.uint8))
                      .resize((tw, th), Image.BICUBIC), np.float32) / 255


def grid_splats(tex: np.ndarray, x0, x1, z0, z1, y, mm: float, mirror=False) -> Splats:
    sp = mm / 1000
    xs = np.arange(x0 + sp / 2, x1, sp)
    zs = np.arange(z0 + sp / 2, z1, sp)
    X, Z = np.meshgrid(xs, zs)
    th, tw = tex.shape[:2]
    j = np.clip(((X - x0) / (x1 - x0) * tw).astype(int), 0, tw - 1)
    if mirror:
        j = tw - 1 - j
    i = np.clip(((z1 - Z) / (z1 - z0) * th).astype(int), 0, th - 1)
    # box-filter the texture to the grid so a coarse grid does not alias
    k = max(1, int(round(mm / TEX_MM)))
    if k > 1:
        from scipy.ndimage import uniform_filter
        tex = uniform_filter(tex, size=(k, k, 1))
    col = tex[i, j].reshape(-1, 3)
    n = col.shape[0]
    pos = np.stack([X.ravel(), np.full(n, y), Z.ravel()], 1)
    sc = np.tile([sp * 0.8, 0.0006, sp * 0.8], (n, 1))
    return Splats(pos.astype(np.float32), sc.astype(np.float32),
                  np.tile([0, 0, 0, 1.0], (n, 1)).astype(np.float32),
                  np.clip(col, 0, 1).astype(np.float32), np.full(n, 0.99, np.float32))


def build(tex, geo, old: Splats, mm: float) -> Splats:
    R, t, gp, gs, sgn = geo
    x0, x1, z0, z1 = gp[0] - gs[0], gp[0] + gs[0], gp[2] - gs[2], gp[2] + gs[2]
    # match the trained leaf's colour (its splats on the room face)
    face = np.abs(old.positions[:, 1] - (gp[1] + sgn * gs[1])) < 0.03
    ref = np.median(old.colors[face], 0) if face.sum() > 100 else np.median(old.colors, 0)
    tex = np.clip(tex * (ref / np.median(tex.reshape(-1, 3), 0)), 0, 1)
    front = grid_splats(tex, x0, x1, z0, z1, gp[1] + sgn * gs[1], mm)
    back = grid_splats(tex, x0, x1, z0, z1, gp[1] - sgn * gs[1], mm * 1.6, mirror=True)
    # the edges: thin strips of the veneer's mean, a little darker
    edge_col = np.median(tex.reshape(-1, 3), 0) * 0.8
    parts = [front, back]
    e = mm / 1000
    ys = np.arange(gp[1] - gs[1] + e / 2, gp[1] + gs[1], e)
    for axis, fixed, (lo, hi) in ((0, x0, (z0, z1)), (0, x1, (z0, z1)),
                                  (2, z0, (x0, x1)), (2, z1, (x0, x1))):
        a = np.arange(lo + e / 2, hi, e)
        A, Y = np.meshgrid(a, ys)
        n = A.size
        if axis == 0:
            pos = np.stack([np.full(n, fixed), Y.ravel(), A.ravel()], 1)
            sc = np.tile([0.0006, e * 0.6, e * 0.6], (n, 1))
        else:
            pos = np.stack([A.ravel(), Y.ravel(), np.full(n, fixed)], 1)
            sc = np.tile([e * 0.6, e * 0.6, 0.0006], (n, 1))
        parts.append(Splats(pos.astype(np.float32), sc.astype(np.float32),
                            np.tile([0, 0, 0, 1.0], (n, 1)).astype(np.float32),
                            np.tile(edge_col, (n, 1)).astype(np.float32),
                            np.full(n, 0.99, np.float32)))
    # (the trained leaf's splats are all dropped: the handle and closer are in the photos,
    # and what stood off the trained face was mostly smear)
    print(f"door splats: face {len(front)}, back {len(back)}, edges "
          f"{sum(len(p) for p in parts[2:])}", flush=True)
    return Splats.concat(parts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle", type=Path)
    ap.add_argument("scene", type=Path)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--body", default="Wall0_Door_0")
    ap.add_argument("--mm", type=float, default=4.0)
    ap.add_argument("--sheet", type=Path)
    a = ap.parse_args()
    tex, geo, names = texture(a.scene, a.body, a.dataset)
    if a.sheet:
        Image.fromarray((np.clip(tex, 0, 1) * 255).astype(np.uint8)).save(a.sheet, quality=90)
    meta = json.loads((a.bundle / "splat.json").read_text())
    old = spz.decode((a.bundle / meta["bodies"][a.body]).read_bytes())
    new = build(tex, geo, old, a.mm)
    data = spz.encode(new, antialiased=True)
    name = f"body-{a.body}-{hashlib.sha256(data).hexdigest()[:16]}.spz"
    if meta["bodies"][a.body] != name:
        (a.bundle / meta["bodies"][a.body]).unlink(missing_ok=True)
    (a.bundle / name).write_bytes(data)
    meta["bodies"][a.body] = name
    meta["counts"][a.body] = len(new)
    meta["photo_door"] = {"body": a.body, "photos": names, "mm": a.mm}
    (a.bundle / "splat.json").write_text(json.dumps(meta, indent=1))
    print(f"{a.body}: {len(old)} -> {len(new)} splats, {len(data) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
