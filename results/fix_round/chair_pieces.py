"""(d) What a chair body carries besides the chair: its splats split into connected pieces (3 cm
voxels, 26-neighbour, voxels holding a splat at least 0.1 opaque), each piece's size, place
relative to the chair's main piece, height above the floor, and what photos saw it.

    uv run --frozen python results/fix_round/chair_pieces.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402
import seen as SEEN  # noqa: E402


def main(tag="live"):
    s, labels, names, poses = C.served(SEEN.BUNDLES[tag])
    seen = SEEN.load(tag)
    report = json.loads((SEEN.BUNDLES[tag] / "report.json").read_text())
    rep = {}
    for k, n in enumerate(names):
        if not n.startswith("Chair"):
            continue
        sel = np.nonzero(labels == k)[0]
        p = s.positions[sel].astype(np.float64)
        op = s.opacities[sel].astype(np.float64)
        vox = 0.03
        lo = p.min(0)
        ijk = np.floor((p - lo) / vox).astype(int)
        grid = np.zeros(ijk.max(0) + 1, bool)
        solid = op >= 0.1
        grid[tuple(ijk[solid].T)] = True
        lab, nlab = ndimage.label(grid, structure=np.ones((3, 3, 3)))
        pl = lab[tuple(ijk.T)]                       # 0: a faint splat in no solid voxel
        w = np.bincount(pl, weights=op, minlength=nlab + 1)
        main_piece = int(np.argmax(w[1:]) + 1)
        mc = np.average(p[pl == main_piece], 0, weights=op[pl == main_piece])
        pieces = []
        for q in np.argsort(-w[1:])[:8] + 1:
            m = pl == q
            c = np.average(p[m], 0, weights=op[m])
            pieces.append({"piece": int(q), "splats": int(m.sum()),
                           "opacity_share": round(float(w[q] / w.sum()), 4),
                           "centre": c.round(3).tolist(),
                           "offset_from_main_m": round(float(np.linalg.norm((c - mc)[:2])), 3),
                           "height_above_floor_m": round(float(c[2] - C.FLOOR_Z), 3),
                           "extent_m": np.ptp(p[m], 0).round(3).tolist(),
                           "median_rgb255": (np.median(s.colors[sel][m], 0) * 255).round().tolist(),
                           "seen_median": float(np.median(seen[sel][m]))})
        far = np.linalg.norm((p - mc)[:, :2], axis=1)
        rep[n] = {"splats": int(len(sel)), "pieces": int(nlab), "main_centre": mc.round(3).tolist(),
                  "share_outside_main_piece_by_opacity": round(float(1 - w[main_piece] / w.sum()), 4),
                  "share_beyond_45cm_of_main_centre": round(float(op[far > 0.45].sum() / op.sum()), 4),
                  "top_pieces": pieces}
        print(n, json.dumps({kk: rep[n][kk] for kk in rep[n] if kk != "top_pieces"}))
        for pc in pieces[:5]:
            print("   ", pc)
    (C.OUT / f"chair_pieces_{tag}.json").write_text(json.dumps(rep, indent=1))


main(*(sys.argv[1:] or ["live"]))
