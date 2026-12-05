"""Top-down map of the served atrium (room + bodies, door shut), ceiling cut away, with a 0.5 m
grid, the capture cameras and the physics bodies: for placing the screenshot cameras by hand.

    uv run --frozen python results/fix_round/topmap.py
"""
import json
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import common as C  # noqa: E402

RES = 0.01
X0, X1, Y0, Y1 = -2.5, 2.2, -1.6, 2.9


def main():
    s, labels, names, poses = C.served()
    p, col, op = s.positions, s.colors, s.opacities
    keep = (p[:, 2] < 0.6) & (op > 0.3)
    p, col = p[keep], col[keep]
    order = np.argsort(p[:, 2])
    p, col = p[order], col[order]
    W, H = int((X1 - X0) / RES), int((Y1 - Y0) / RES)
    img = np.full((H, W, 3), 1.0)
    u = ((p[:, 0] - X0) / RES).astype(int)
    v = ((Y1 - p[:, 1]) / RES).astype(int)
    ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    img[v[ok], u[ok]] = np.clip(col[ok], 0, 1)
    im = Image.fromarray((img * 255).astype(np.uint8)).resize((W * 2, H * 2), Image.NEAREST)
    d = ImageDraw.Draw(im)

    def px(x, y):
        return ((x - X0) / RES * 2, (Y1 - y) / RES * 2)

    for x in np.arange(-2.5, 2.21, 0.5):
        d.line([px(x, Y0), px(x, Y1)], fill=(255, 0, 0) if abs(x) < 1e-6 else (200, 200, 255))
        d.text(px(x + 0.01, Y1 - 0.02), f"x{x:+.1f}", fill=(255, 0, 0))
    for y in np.arange(-1.5, 2.91, 0.5):
        d.line([px(X0, y), px(X1, y)], fill=(255, 0, 0) if abs(y) < 1e-6 else (200, 200, 255))
        d.text(px(X0 + 0.01, y + 0.04), f"y{y:+.1f}", fill=(255, 0, 0))
    # capture cameras
    for meta in sorted(C.SCAN.glob("frame_*.json")):
        pose = np.asarray(json.loads(meta.read_text())["cameraPoseARFrame"]).reshape(4, 4)
        from litereality_agent.pipeline.evaluate import fidelity
        P = fidelity.camera_pose(pose.reshape(-1))
        e = P[:3, 3]
        fwd = -P[:3, 2]
        a, b = px(e[0], e[1]), px(e[0] + 0.12 * fwd[0], e[1] + 0.12 * fwd[1])
        d.line([a, b], fill=(0, 160, 0))
        d.ellipse([a[0] - 2, a[1] - 2, a[0] + 2, a[1] + 2], fill=(0, 120, 0))
    for name, (R, t) in poses.items():
        d.text(px(t[0], t[1]), name, fill=(255, 0, 255))
        d.ellipse([px(t[0], t[1])[0] - 4, px(t[0], t[1])[1] - 4, px(t[0], t[1])[0] + 4,
                   px(t[0], t[1])[1] + 4], outline=(255, 0, 255))
    out = C.OUT / "views/topmap.png"
    im.save(out)
    print(out, im.size)


main()
