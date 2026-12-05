"""Global anisotropy of the atrium's splats (fix-round diagnosis, part 3): per splat max/mid scale
(`contrib.shape`), the share above 8 / 12 / 20 / 50, by count, among the splats that show
(opacity > 0.1), and weighted by what they cover (opacity x the two big axes); for the live room as
served (room trained / synthetic fills / each body), the snapshot it was cut from, and
q_pose_opt_sh3 (raw and cut the same way).

    uv run --frozen python results/fix_round/aniso_hist.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402
import contrib as R  # noqa: E402

THRESH = (8, 12, 20, 50)
OUT = C.OUT / "aniso_hist.json"


def stats(s, mask=None) -> dict:
    sc = s.scales if mask is None else s.scales[mask]
    op = (s.opacities if mask is None else s.opacities[mask]).astype(np.float64)
    ok = np.all(np.isfinite(sc), 1) & np.isfinite(op)
    sc, op = sc[ok], op[ok]
    aniso, size, srt = R.shape(sc)
    show = op > 0.1
    cover = op * srt[:, 0] * srt[:, 1]
    out = {"n": int(len(sc)), "non_finite": int((~ok).sum()),
           "median_ratio": round(float(np.median(aniso)), 2),
           "p99_ratio": round(float(np.percentile(aniso, 99)), 1)}
    for t in THRESH:
        big = aniso > t
        out[f">{t}"] = {"count": round(float(big.mean()), 4),
                        "showing": round(float(big[show].mean()), 4) if show.any() else None,
                        "cover": round(float(cover[big].sum() / max(cover.sum(), 1e-12)), 4),
                        "long_2cm": round(float((big & (size > 0.02)).mean()), 4)}
    hist, edges = np.histogram(np.log10(np.clip(aniso, 1, 1e4)), bins=40, range=(0, 4))
    out["hist_log10"] = {"edges": edges.round(2).tolist(), "counts": hist.tolist()}
    return out


def main():
    res = {}
    for tag, bundle in (("live_v2_door_fix", C.LIVE),
                        ("poseopt_sh3_cut", C.RUNS / "q_pose_opt_sh3_cut")):
        s, labels, names, _ = C.served(bundle)
        fill = R.synthetic(s.scales)
        res[tag] = {"all": stats(s), "room_trained": stats(s, (labels == 0) & ~fill),
                    "fills_and_backing": stats(s, fill)}
        for k, n in enumerate(names[1:], 1):
            res[tag][n] = stats(s, labels == k)
        print(tag, {k: v[">20"]["count"] for k, v in res[tag].items()}, flush=True)
    for tag, path in (("v2_raw_snapshot", C.LIVE / "raw.spz.bin"),
                      ("poseopt_sh3_raw", C.POSEOPT / "raw.spz.bin")):
        s = C.spz().decode(path.read_bytes())
        res[tag] = {"all": stats(s)}
        print(tag, res[tag]["all"][">20"], flush=True)
    OUT.write_text(json.dumps(res, indent=1))
    print(OUT)


main()
