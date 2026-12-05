"""Figure for part 3: the anisotropy (max / mid scale) of every served splat, live vs
q_pose_opt_sh3 (cut the same way), from aniso_hist.json. views/aniso_hist.png.

    uv run --frozen python results/fix_round/aniso_plot.py
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402

BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1f1f1e", "#6b6a63", "#e4e3dd"


def main():
    a = json.loads((C.OUT / "aniso_hist.json").read_text())
    series = [("live (v2_door_fix)", a["live_v2_door_fix"]["all"], BLUE),
              ("q_pose_opt_sh3, same cut", a["poseopt_sh3_cut"]["all"], ORANGE)]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.4, 1]})
    for name, st, col in series:
        e = np.asarray(st["hist_log10"]["edges"])
        c = np.asarray(st["hist_log10"]["counts"], float)
        share = c / c.sum()
        mid = 10 ** ((e[:-1] + e[1:]) / 2)
        ax.plot(mid, np.maximum(share, 1e-7), color=col, lw=2, label=name)
    for t in (8, 12, 20, 50):
        ax.axvline(t, color=MUTED, lw=0.8, ls=(0, (3, 3)))
        ax.text(t * 1.04, 0.2, f"{t}", color=MUTED, fontsize=8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1, 300)
    ax.set_ylim(1e-6, 0.5)
    ax.set_xlabel("anisotropy: longest / middle scale", color=INK)
    ax.set_ylabel("share of splats per bin (log10 bins of 0.1)", color=INK)
    ax.set_title("Every served splat (room + bodies + fills)", color=INK, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=9)
    ts = [8, 12, 20, 50]
    x = np.arange(len(ts))
    for k, (name, st, col) in enumerate(series):
        v = [100 * st[f">{t}"]["count"] for t in ts]
        bars = bx.bar(x + (k - 0.5) * 0.38, v, 0.36, color=col, label=name)
        for b, val in zip(bars, v):
            bx.text(b.get_x() + b.get_width() / 2, val + 0.1, f"{val:.2f}", ha="center",
                    fontsize=7.5, color=INK)
    bx.set_xticks(x, [f"> {t}" for t in ts])
    bx.set_ylabel("% of splats", color=INK)
    bx.set_title("Share above each ratio", color=INK, fontsize=10, loc="left")
    bx.legend(frameon=False, fontsize=8)
    for axx in (ax, bx):
        axx.grid(axis="y", color=GRID, lw=0.6)
        for s in ("top", "right"):
            axx.spines[s].set_visible(False)
        axx.tick_params(colors=MUTED, labelsize=8)
    fig.tight_layout()
    fig.savefig(C.OUT / "views/aniso_hist.png", dpi=130)


if __name__ == "__main__":
    main()
