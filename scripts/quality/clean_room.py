"""Free clean-up of a served room splat: drop faint splats, long thin streaks (the black and white
smears on badly seen walls) and lone floaters, then write a new bundle dir beside the old.

    uv run --frozen python scripts/quality/clean_room.py SRC_BUNDLE_DIR OUT_DIR [FAINT]

FAINT: the opacity under which a splat is dropped (default 0.03).
"""
import json, shutil, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from litereality_agent.models.splat import spz

src, out = Path(sys.argv[1]), Path(sys.argv[2])
meta = json.loads((src / "splat.json").read_text())
s = spz.decode((src / meta["room"]).read_bytes())
sc = np.exp(s.scales) if s.scales.max() < 5 and s.scales.min() < -1 else s.scales  # log or linear
big, small = sc.max(1), np.maximum(sc.min(1), 1e-5)
mid = np.median(sc, 1)
faint = s.opacities < (float(sys.argv[3]) if len(sys.argv) > 3 else 0.03)
streak = (big > 0.04) & (big / np.maximum(mid, 1e-5) > 5)        # needles: long and thin
huge = big > 0.5
tree = cKDTree(s.positions)
n = tree.query_ball_point(s.positions, 0.08, return_length=True)
lone = n < 4
drop = faint | streak | huge | lone
print(f"{len(s)} splats: faint {faint.sum()} streak {streak.sum()} huge {huge.sum()} lone {lone.sum()} -> keep {(~drop).sum()}")
keep = s.subset(np.nonzero(~drop)[0])
out.mkdir(parents=True, exist_ok=True)
for f in src.iterdir():
    if f.name.startswith("body-"):
        shutil.copy2(f, out / f.name)
data = spz.encode(keep)
import hashlib
name = f"room-{hashlib.sha256(data).hexdigest()[:16]}.spz"
(out / name).write_bytes(data)
meta["room"] = name
meta["counts"]["room"] = int((~drop).sum())
(out / "splat.json").write_text(json.dumps(meta, indent=1))
print("wrote", out / name, round(len(data) / 1e6, 1), "MB")
