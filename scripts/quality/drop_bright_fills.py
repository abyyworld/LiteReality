"""Drop fill discs that glow: the flat round splats the cut and the repaint lay into holes take a
wall's off-white, which on a dark blind or window frame shows as small white floaters. A disc much
brighter than the trained splats around it is dropped; the trained surface shows through.

    uv run --frozen python scripts/quality/drop_bright_fills.py SRC_BUNDLE_DIR OUT_DIR [MARGIN]

MARGIN: how much brighter (0..1 luminance) than the neighbours' median a disc may be (0.12).
Only discs on dark surfaces (neighbours' median luminance under 0.45) are considered.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from litereality_agent.models.splat import spz

src, out = Path(sys.argv[1]), Path(sys.argv[2])
margin = float(sys.argv[3]) if len(sys.argv) > 3 else 0.12
DARK = 0.45
meta = json.loads((src / "splat.json").read_text())
s = spz.decode((src / meta["room"]).read_bytes())
sc = np.exp(s.scales) if s.scales.max() < 5 and s.scales.min() < -1 else s.scales
srt = np.sort(sc, 1)
disc = (srt[:, 1] > 0.006) & (srt[:, 2] < 1.15 * srt[:, 1]) & (srt[:, 0] < 0.2 * srt[:, 1]) \
    & (s.opacities > 0.9)
lum = s.colors.astype(np.float64) @ np.array([0.299, 0.587, 0.114])
trained = np.nonzero(~disc & (s.opacities > 0.3))[0]
tree = cKDTree(s.positions[trained])
idx = np.nonzero(disc)[0]
# the surface a disc sits on, or (discs laid a few cm proud of a blind) the one just behind it
near = tree.query_ball_point(s.positions[idx], 0.05)
wide = tree.query_ball_point(s.positions[idx], 0.12)
ref = np.array([np.median(lum[trained[a if len(a) >= 5 else b]]) if len(b) >= 5 else np.inf
                for a, b in zip(near, wide)])
drop = np.zeros(len(s), bool)
# only on dark surfaces (blinds, window frames, screens): on a pale wall a lighter disc is a
# repaint, not a floater
drop[idx[(lum[idx] > ref + margin) & (ref < DARK)]] = True
print(f"{len(s)} splats, {disc.sum()} fill discs: {drop.sum()} brighter than their surface by "
      f"more than {margin}, dropped")
keep = s.subset(np.nonzero(~drop)[0])
out.mkdir(parents=True, exist_ok=True)
for f in src.iterdir():
    if f.is_file() and f.name != meta["room"] and f.name != "splat.json":
        shutil.copy2(f, out / f.name)
data = spz.encode(keep)
name = f"room-{hashlib.sha256(data).hexdigest()[:16]}.spz"
(out / name).write_bytes(data)
meta["room"] = name
meta.setdefault("counts", {})["room"] = int((~drop).sum())
(out / "splat.json").write_text(json.dumps(meta, indent=1))
print("wrote", out / name, round(len(data) / 1e6, 1), "MB")
