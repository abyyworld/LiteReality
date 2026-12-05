"""Step 5 check: an instant splat room (`splatroom --instant-only`) drawn from score.py's eval cameras.

    uv run --frozen --with playwright --with lpips==0.1.4 python scripts/poses/rooms/instant_view.py \
        ARM SPLAT_DIR [--rows 0,14] [--out results/poses/rooms/checks/instant_<arm>.jpg]

The served room (bundle room + bodies at the run's corrected physics, score.served_splats) is
rendered in Spark (the same renderer and settings as results/stray_quality/score.py, --gl metal,
each view drawn twice) at the chosen eval frames of the Stray held-out set, in the scan's world
exactly as score.py places them (a 'videoImport' scan: the pool poses as they are). Saved as
photo | render pairs with PSNR after the colour fit, for a look, not a score.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "results/stray_quality"))
import score as sq  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("arm")
    ap.add_argument("splat_dir")
    ap.add_argument("--views", default="0,10,20", help="indices into the eval set")
    ap.add_argument("--out")
    args = ap.parse_args()
    out_dir = Path(args.splat_dir)
    report = json.loads((out_dir / "report.json").read_text())
    scan = Path(report["scan"])
    views, drift = sq.eval_views(scan)
    pick = [views[int(i)] for i in args.views.split(",")]
    spz_bytes, scene = sq.served_splats(out_dir, report)
    fd = sq._fd()
    size = (960, 720)
    renderer = fd.SplatRenderer(timeout_s=900, spark=sq.spark_settings(), gl="metal",
                                settle_ms=1000)
    cams = [c for v in pick for c in (fd.three_camera(v, size),) * 2]
    renders = renderer.render(spz_bytes, cams, size)[1::2]
    tiles = []
    for v, rgba in zip(pick, renders):
        real = fd.load_photo(v.image, size)
        render, cover = fd.composite(rgba, size)
        p = fd.psnr(real, sq.colour_fit(render, real))
        pair = np.concatenate([real, render], 1)
        im = Image.fromarray((np.clip(pair, 0, 1) * 255).astype(np.uint8)
                             if pair.dtype != np.uint8 else pair)
        ImageDraw.Draw(im).text((8, 8), f"{args.arm} instant | eval row {v.index} | PSNR cc "
                                f"{p:.2f} | coverage {cover.mean():.2f}", fill=(255, 255, 0))
        tiles.append(im)
        print(f"row {v.index}: PSNR cc {p:.2f}, coverage {cover.mean():.3f}")
    sheet = Image.new("RGB", (tiles[0].width, sum(t.height for t in tiles)))
    y = 0
    for t in tiles:
        sheet.paste(t, (0, y))
        y += t.height
    out = Path(args.out or REPO / f"results/poses/rooms/checks/instant_{args.arm}.jpg")
    sheet.save(out, quality=85)
    print("wrote", out, "drift", drift)


if __name__ == "__main__":
    main()
