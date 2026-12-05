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
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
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
# small islands of pale discs: linked within 3 cm, under 15 cm across. A wall's discs, even at its
# edge by a dark frame, join the wall's large patch and stay
pale = np.nonzero(disc & (lum > DARK))[0]
pairs = cKDTree(s.positions[pale]).query_pairs(0.03, output_type="ndarray")
graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), (len(pale), len(pale)))
n_comp, label = connected_components(graph, directed=False)
drop = np.zeros(len(s), bool)
for c in np.unique(label):
    members = pale[label == c]
    pts = s.positions[members]
    if len(members) > 400 or np.ptp(pts, 0).max() > 0.15:
        continue
    around = tree.query_ball_point(pts.mean(0), 0.12)
    if len(around) < 5:
        continue
    ref = np.median(lum[trained[around]])
    if ref < DARK and lum[members].mean() > ref + margin:
        drop[members] = True
print(f"{len(s)} splats, {disc.sum()} fill discs: {drop.sum()} in small pale islands on dark "
      f"surfaces (brighter by more than {margin}), dropped")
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
