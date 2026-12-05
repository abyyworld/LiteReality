"""Step 1: each arm's poses moved into atrium_1059's ARKit world by ONE similarity.

    uv run --frozen python scripts/poses/rooms/fit_world.py

The similarity is fitted to gt.json's 143 LiDAR reference frames (common.fit_sim3: Umeyama on
camera centres + view points 2 m ahead, robust). This is an evaluation device, so that both
rooms sit where results/stray_quality/score.py's eval cameras are. Writes, per arm,
results/poses/rooms/<arm>_world.json: the transform, the fit's residuals (every reference frame),
the centres-only fit for comparison, and all 693 poses in the target world (c2w, OpenCV axes).
"""

from __future__ import annotations

import numpy as np
from common import ARMS, RESULTS, apply_pose, fit_sim3, load_poses, write_json


def _q(x, qs=(0.5, 0.9)):
    return {f"p{int(q * 100)}": round(float(np.quantile(x, q)), 4) for q in qs} | {
        "max": round(float(np.max(x)), 4), "mean": round(float(np.mean(x)), 4)}


def main() -> None:
    gt = load_poses("gt.json")
    for arm, cfg in ARMS.items():
        est = load_poses(cfg["poses"])
        names = sorted(set(gt["frames"]) & set(est["frames"]))
        G = np.array([gt["frames"][n]["c2w"] for n in names], float)
        E = np.array([est["frames"][n]["c2w"] for n in names], float)
        fit = fit_sim3(E, G)
        T = fit["T"]
        co = fit["centres_only"]
        poses = {n: apply_pose(T, np.asarray(f["c2w"], float))
                 for n, f in sorted(est["frames"].items())}
        doc = {
            "arm": arm, "source": cfg["poses"], "method": est.get("method"),
            "fx": float(est["fx"]), "metric_claimed": est.get("metric"),
            "target_world": gt.get("world"),
            "fit": {
                "how": "Umeyama on view points (camera centre + points 2 m ahead/right/down), "
                       "robust: cameras with hypot(pos, rot*2m) > 3x median left out, refit",
                "reference_frames": len(names), "kept": int(fit["keep"].sum()),
                "left_out": [names[i] for i in np.where(~fit["keep"])[0]],
                "scale": round(float(fit["scale"]), 6),
                "position_m": _q(fit["pos"]), "rotation_deg": _q(fit["rot"]),
                "position_m_kept": _q(fit["pos"][fit["keep"]]),
                "rotation_deg_kept": _q(fit["rot"][fit["keep"]]),
                "transform": [[round(float(v), 8) for v in r] for r in T],
            },
            "centres_only_fit": {
                "note": "plain Umeyama on camera centres, for comparison (not used)",
                "scale": round(float(np.cbrt(np.linalg.det(co["T"][:3, :3]))), 6),
                "position_m": _q(co["pos"]), "rotation_deg": _q(co["rot"]),
            },
            "per_frame": {n: {"pos_m": round(float(p), 4), "rot_deg": round(float(r), 3),
                              "kept": bool(k)}
                          for n, p, r, k in zip(names, fit["pos"], fit["rot"], fit["keep"])},
            "poses_world_cv": {n: [[round(float(v), 8) for v in r] for r in P]
                               for n, P in poses.items()},
        }
        write_json(RESULTS / f"{arm}_world.json", doc)
        f = doc["fit"]
        print(f"{arm}: scale {f['scale']}, kept {f['kept']}/{len(names)} (out {f['left_out']}); "
              f"pos median {f['position_m']['p50']} p90 {f['position_m']['p90']} m; rot median "
              f"{f['rotation_deg']['p50']} p90 {f['rotation_deg']['p90']} deg | centres-only: "
              f"pos {doc['centres_only_fit']['position_m']['p50']} m, rot "
              f"{doc['centres_only_fit']['rotation_deg']['p50']} deg")


if __name__ == "__main__":
    main()
