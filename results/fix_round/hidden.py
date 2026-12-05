"""Were an artifact's splats ever visible in a training photo? For each artifact region's top
splats (`diagnose.py rois` writes their ids to ~/LiteReality-scans/fix_round/roi_ids_<view>.npz),
the training photos that see most of them are blended on the CPU (`contrib.raster`, the served
room at rest = as photographed) and each splat's largest per-pixel weight in any of them is kept.
A splat whose weight never reaches a few percent in any photo was hidden behind other splats when
the room was trained: its colour and shape got (almost) no gradient, and only a new viewpoint (or
a moved body, or an opened door) shows it.

    uv run --frozen python results/fix_round/hidden.py [view ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402
import contrib as R  # noqa: E402
import seen as SEEN  # noqa: E402

CACHE = Path.home() / "LiteReality-scans/fix_round"
PHOTOS = 16
W, H = 200, 150


def main(views, tag="live"):
    cams = [c for c in R.training_cameras() if c["trained"]]
    rest, labels, names, _ = C.served(SEEN.BUNDLES[tag], 0.0)
    out = json.loads((C.OUT / "hidden.json").read_text()) if (C.OUT / "hidden.json").is_file() \
        else {}
    for v in views:
        roi = np.load(CACHE / f"roi_ids_{v}.npz")
        regions = [k for k in roi.files if not k.endswith("_w")]
        ids = np.unique(np.concatenate([roi[k] for k in regions]))
        pts = rest.positions[ids].astype(np.float64)
        # photos that see the most of them (in frame, in front, not behind the dense depth)
        score = []
        for j, cam in enumerate(cams):
            score.append(R.seen_counts(pts, [cam], log=None).sum())
        pick = np.argsort(-np.asarray(score))[:PHOTOS]
        best = np.zeros(len(rest), np.float32)
        for j in pick:
            cam = cams[j]
            k = W / cam["size"][0]
            K = cam["K"]
            r = R.raster(rest, cam["pose"], K[0, 0] * k, K[0, 2] * k, K[1, 2] * k, (W, H),
                         log=lambda *a: None)
            t, w = r["top"].reshape(-1), r["topw"].reshape(-1)
            ok = t >= 0
            np.maximum.at(best, t[ok], w[ok].astype(np.float32))
            print(f"  view {v}: photo {cam['name']} ({score[j]} of {len(ids)} splats in it)",
                  flush=True)
        res = {"photos": [cams[j]["name"] for j in pick]}
        for k in regions:
            sid, sw = roi[k], roi[k + "_w"]
            mw = best[sid]
            res[k] = {"weight_never_over_2pct": round(float(sw[mw < 0.02].sum() / sw.sum()), 4),
                      "weight_never_over_10pct": round(float(sw[mw < 0.10].sum() / sw.sum()), 4),
                      "splats": int(len(sid)),
                      "max_weight_q10_50_90": np.percentile(mw, [10, 50, 90]).round(3).tolist()}
            print(v, k, res[k], flush=True)
        np.savez_compressed(CACHE / f"hidden_{v}.npz", best=best[ids], ids=ids)
        out[v] = res
        (C.OUT / "hidden.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:] or ["2", "3", "4", "5"])
