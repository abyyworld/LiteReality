"""1:1 crops of held-out eval photos next to each splat's render of the same view (results/quality).

    uv run --frozen --with playwright python results/quality/crops.py OUT.jpg \
        C=run/atrium_stray_q/difix_C long=run/atrium_stray_q/q_long \
        --crop 547:0.74,0.26 --crop 896:0.45,0.45 [--eval-set sharp] [--size 480x360]

Each --crop is ROW:CX,CY, an eval row and the crop centre as fractions of the full photo (the
photo as stored, lying on its side as in the eval sheets). The views are score.py's (same
alignment into each run's world, same renderer: Spark 2.3.1 on Metal with the call's options,
each view drawn twice and the second kept), rendered 1:1 at the photo's 1920 x 1440, then
cropped to --size at full resolution: photo | each splat, a row per crop, no colour fit.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "results" / "stray_quality"))
import score  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("runs", nargs="+", help="NAME=RUN_DIR (its raw.spz.bin is drawn)")
    ap.add_argument("--crop", action="append", required=True, metavar="ROW:CX,CY")
    ap.add_argument("--eval-set", default="sharp", choices=sorted(score.EVAL_SETS))
    ap.add_argument("--size", default="480x360")
    a = ap.parse_args()
    fd = score._fd()
    cw, ch = (int(x) for x in a.size.split("x"))
    crops = []
    for c in a.crop:
        row, xy = c.split(":")
        cx, cy = (float(x) for x in xy.split(","))
        crops.append((int(row), cx, cy))
    rows_file, pool = score.EVAL_SETS[a.eval_set]
    renderer = fd.SplatRenderer(timeout_s=3600, spark=score.spark_settings(), gl="metal",
                                settle_ms=1000)
    columns: list[list[Image.Image]] = []
    for k, item in enumerate(a.runs):
        name, run = item.split("=", 1)
        run = Path(run)
        scan = Path(score.load_run(run)["scan"]).expanduser()
        views, _ = score.eval_views(scan, pool, rows_file)
        by_row = {v.index: v for v in views}
        picked = [by_row[r] for r, _, _ in crops]
        size = tuple(picked[0].full)
        cams = [fd.three_camera(v, size) for v in picked for _ in (0, 1)]
        renders = renderer.render((run / "raw.spz.bin").read_bytes(), cams, size)[1::2]
        if k == 0:
            columns.append([])
            for v in picked:
                columns[0].append(score._to_img(fd.load_photo(v.image, size)))
        columns.append([score._to_img(fd.composite(rgba, size)[0]) for rgba in renders])
        print(f"{name}: {len(renders)} views", flush=True)
    names = ["photo"] + [r.split("=", 1)[0] for r in a.runs]
    sheet = Image.new("RGB", (cw * len(columns), ch * len(crops)), (0, 0, 0))
    for c, tiles in enumerate(columns):
        for r, img in enumerate(tiles):
            row, cx, cy = crops[r]
            x0 = int(np.clip(cx * img.width - cw / 2, 0, img.width - cw))
            y0 = int(np.clip(cy * img.height - ch / 2, 0, img.height - ch))
            tile = img.crop((x0, y0, x0 + cw, y0 + ch))
            score._label(tile, f"{names[c]} row {row}", 14)
            sheet.paste(tile, (c * cw, r * ch))
    sheet.save(a.out, quality=92)
    print(a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
