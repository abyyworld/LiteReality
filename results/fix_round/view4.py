"""View 4 (looking through the opened doorway): start from fit4.py's line fit, pick the hinge
angle by the image score, then a short local search; written into views/match2_search.json as
view 4's best (the old frontal fit is kept there as "best_frontal").

    uv run --frozen --with playwright python results/fix_round/view4.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402
import match as M  # noqa: E402
import match2 as M2  # noqa: E402,F401  (sets the masks and door angles)

M.DOOR_ANGLES = (40, 50, 60, 70, 80, 90, 100)


def main():
    fit = json.loads((M.VIEWS / "fit4.json").read_text())
    base = (fit["x"], fit["y"], fit["yaw_deg"], fit["pitch_deg"], fit["f"], fit["cx"], fit["cy"])
    routes = M.door_routes()
    found = json.loads(M2.SEARCH.read_text())
    rng = np.random.default_rng(4)
    with C.spark_session(routes, label="view4") as render:
        tgt = M.Target("4")
        old = found["4"]["best"]
        cands = [base + (float(a),) for a in M.DOOR_ANGLES] + [tuple(old)]
        imgs = M.render_params(render, tgt, cands)
        scored = sorted([(tgt.score(im), c) for im, c in zip(imgs, cands)], key=lambda t: -t[0])
        for s, c in scored:
            print(f"  {s:.4f} {np.round(c, 2).tolist()}", flush=True)
        scored = [t for t in scored if t[1] != tuple(old)]
        for r, sc in enumerate((0.35, 0.25, 0.15, 0.1)):
            best = [c for _, c in scored[:4]]
            cands = [M.perturb(best[i % 4], sc, rng, True) for i in range(24)]
            imgs = M.render_params(render, tgt, cands)
            scored += [(tgt.score(im), c) for im, c in zip(imgs, cands)]
            scored.sort(key=lambda t: -t[0])
            print(f"  round {r}: {scored[0][0]:.4f} {np.round(scored[0][1], 3).tolist()}",
                  flush=True)
        top = [c for _, c in scored[:3]]
        ims = M.render_params(render, tgt, [cands[0] for cands in [[base + (90.0,)]]] + top)
        M.sheet([[tgt.rgb] + [C.over_bg(im) for im in ims]], M.VIEWS / "match3_4.jpg")
    found["4"]["best_frontal"] = old
    found["4"]["best_frontal_score"] = found["4"]["score"]
    found["4"]["best"] = list(scored[0][1])
    found["4"]["score"] = scored[0][0]
    found["4"]["top"] = [[s, list(c)] for s, c in scored[:8]]
    found["4"]["how"] = "fit4.py line fit of the doorway box, then view4.py local image search"
    M2.SEARCH.write_text(json.dumps(found, indent=1))
    print("saved", scored[0])


if __name__ == "__main__":
    main()
