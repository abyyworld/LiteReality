"""(b) The door leaf as the backing sees it: opacity-weighted colour maps over the leaf's plane
(1.2 cm cells, Gaussian 1 cell, as split._backing paints), from four colours per front splat
(door_sh.npz): the trained DC alone; the baked colour served now (DC + SH1 averaged over the
35 deg face-on cone); the colour the training photos were shown (DC + SH1 at each photo's
direction, averaged); the photos' own pixels. Blotch cells: hue off wood (pink/purple: blue over
green; green: green over red) by more than 0.15. Writes door_maps.json and views/door_maps.jpg.

    uv run --frozen python results/fix_round/door_maps.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402

CACHE = Path.home() / "LiteReality-scans/fix_round"
STEP = 0.012


def main():
    z = np.load(CACHE / "door_sh.npz")
    m = C.spz()
    meta = json.loads((C.LIVE / "splat.json").read_text())
    local = m.decode((C.LIVE / meta["bodies"][C.DOOR]).read_bytes())
    di = z["door_index"]
    p = local.positions[di].astype(np.float64)
    t = int(np.argmin(np.ptp(p, 0)))
    a, b = [k for k in range(3) if k != t]
    if np.ptp(p[:, a]) > np.ptp(p[:, b]):
        a, b = b, a                                  # b = the tall axis
    op = local.opacities[di].astype(np.float64)
    ua, ub = p[:, a] - p[:, a].min(), p[:, b] - p[:, b].min()
    na, nb = int(ua.max() / STEP) + 1, int(ub.max() / STEP) + 1
    ia, ib = (ua / STEP).astype(int), (ub / STEP).astype(int)
    den = np.zeros((nb, na))
    np.add.at(den, (ib, ia), op)
    dens = ndimage.gaussian_filter(den, 1.0)
    seen_cells = dens > 1e-3
    maps, stats = {}, {}
    wood = None
    for tag in ("dc", "baked", "seen", "photo"):
        col = np.nan_to_num(np.clip(z[tag], 0, 1))
        num = np.zeros((nb, na, 3))
        for k in range(3):
            np.add.at(num[..., k], (ib, ia), op * col[:, k])
        num = np.stack([ndimage.gaussian_filter(num[..., k], 1.0) for k in range(3)], -1)
        img = np.where(seen_cells[..., None], num / np.maximum(dens, 1e-9)[..., None], 1.0)
        maps[tag] = img
        c = img[seen_cells]
        w = np.median(c, 0)
        r, g, bb = c[:, 0], c[:, 1], c[:, 2]
        off = np.linalg.norm(c - w, axis=1) > 0.15
        pink = (bb > g + 0.02) & off
        green = (g > r + 0.02) & off
        stats[tag] = {"median_rgb255": (w * 255).round().tolist(),
                      "pink_purple_cells_share": round(float(pink.mean()), 4),
                      "green_cells_share": round(float(green.mean()), 4),
                      "off_wood_0.15_cells_share": round(float(off.mean()), 4)}
    stats["cells"] = int(seen_cells.sum())
    stats["leaf_m"] = [round(na * STEP, 3), round(nb * STEP, 3)]
    (C.OUT / "door_maps.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))
    tiles = []
    for tag, label in (("dc", "trained DC only"), ("baked", "baked = served now"),
                       ("seen", "DC+SH1 as the photos saw it"), ("photo", "photo pixels")):
        im = Image.fromarray((np.clip(maps[tag][::-1], 0, 1) * 255).astype(np.uint8))
        im = im.resize((im.width * 4, im.height * 4), Image.NEAREST)
        canvas = Image.new("RGB", (im.width, im.height + 22), "white")
        canvas.paste(im, (0, 22))
        ImageDraw.Draw(canvas).text((4, 4), label, fill="black")
        tiles.append(canvas)
    out = Image.new("RGB", (sum(t.width for t in tiles) + 30, tiles[0].height), "white")
    x = 0
    for tl in tiles:
        out.paste(tl, (x, 0))
        x += tl.width + 10
    out.save(C.OUT / "views/door_maps.jpg", quality=90)


if __name__ == "__main__":
    main()
