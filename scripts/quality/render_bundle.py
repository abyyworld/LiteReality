"""Render a served room bundle (room + bodies) from fixed views with Spark on this Mac's GPU, the
renderer the room call uses, into one labelled sheet. Views are (eye, look) in the room's z-up frame.

    uv run --frozen --with playwright python scripts/quality/render_bundle.py OUT.jpg DIR [DIR ...]

Each DIR becomes a column, each view a row. VIEWS can be swapped with --views views.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from litereality_agent.models.splat import spz
from litereality_agent.models.splat.spz import Splats
from litereality_agent.pipeline.evaluate import fidelity as fd

SIZE = (640, 480)
F = 420.0


def look_at(eye, target) -> np.ndarray:
    """Camera -> world (z up); the camera looks down its -Z with +Y up, as `fd.View` wants."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    fwd = target - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    pose = np.eye(4)
    pose[:3, :3] = np.stack([right, up, -fwd], 1)
    pose[:3, 3] = eye
    return pose


def bundle_splats(d: Path, scene: Path | None = None) -> Splats:
    """The room, plus (with `scene`, the physics XML the bundle is served with) each body's
    splats put where that scene holds the body at rest (bodies are stored in their own frames)."""
    meta = json.loads((d / "splat.json").read_text())
    parts = [spz.decode((d / meta["room"]).read_bytes())]
    if scene is not None:
        import mujoco

        model = mujoco.MjModel.from_xml_path(str(scene))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        for name, f in meta["bodies"].items():
            b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            local = spz.decode((d / f).read_bytes())
            parts.append(local.transformed(data.xmat[b].reshape(3, 3), data.xpos[b]))
    return Splats.concat(parts)


def default_views() -> list[dict]:
    """Eye height views from two spots in the room, every 45 degrees."""
    out = []
    for name, eye in (("A", (-0.8, -0.33, 0.1)), ("B", (0.4, 0.6, 0.1))):
        for k in range(8):
            a = np.radians(45 * k)
            out.append({"name": f"{name}{k * 45}", "eye": list(eye),
                        "look": [eye[0] + np.cos(a), eye[1] + np.sin(a), eye[2] - 0.15]})
    return out


def render(splats: Splats, views: list[dict], renderer) -> list[np.ndarray]:
    K = np.array([[F, 0, SIZE[0] / 2], [0, F, SIZE[1] / 2], [0, 0, 1.0]])
    cams = [fd.three_camera(fd.View(0, Path(v["name"]), K, SIZE, look_at(v["eye"], v["look"])),
                            SIZE) for v in views]
    rgba = renderer.render(spz.encode(splats), cams, SIZE)
    return [fd.composite(x, SIZE)[0] for x in rgba]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("dirs", type=Path, nargs="+")
    ap.add_argument("--views", type=Path)
    ap.add_argument("--only", nargs="*", help="view names to keep")
    ap.add_argument("--scenes", type=Path, nargs="*",
                    help="one physics XML per DIR: draw its bodies too, at rest")
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--wrap", type=int, default=2, help="views per sheet row")
    ap.add_argument("--settle-ms", type=int, default=0,
                    help="draw each view at least this long (Spark's sort settles; 1000 is safe)")
    a = ap.parse_args()
    views = json.loads(a.views.read_text()) if a.views else default_views()
    if a.only:
        views = [v for v in views if v["name"] in a.only]
    renderer = fd.SplatRenderer(gl="metal", timeout_s=900, settle_ms=a.settle_ms)
    w, h = int(SIZE[0] * a.scale), int(SIZE[1] * a.scale)
    # Each view is a row of the dirs side by side; rows wrap into `a.wrap` columns of pairs.
    nd, nv = len(a.dirs), len(views)
    rows = -(-nv // a.wrap)
    sheet = Image.new("RGB", (w * nd * a.wrap, h * rows), (255, 255, 255))
    for c, d in enumerate(a.dirs):
        scene = a.scenes[c] if a.scenes else None
        for r, img in enumerate(render(bundle_splats(d, scene), views, renderer)):
            tile = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).resize((w, h))
            ImageDraw.Draw(tile).text((4, 4), f"{d.name} {views[r]['name']}", fill=(255, 0, 0))
            sheet.paste(tile, (((r % a.wrap) * nd + c) * w, (r // a.wrap) * h))
        print("rendered", d, flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(a.out, quality=90)
    print(a.out)


if __name__ == "__main__":
    main()
