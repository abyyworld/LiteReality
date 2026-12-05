"""Paired per-view differences of one scored arm against the control C (results/quality).

    uv run --frozen python results/quality/paired.py ARM_SCORES.json C_SCORES.json [--json OUT]

Both files are score.py outputs on the same eval set and size. Views are matched by row; for
each metric: mean of (arm - C) +- its standard error (sd / sqrt(n)), and wins = views where the
arm is better (higher, or lower for LPIPS) out of the views where both have a value. On the
random set the same is also given for the unseen views alone (no training frame within 0.2 s).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

METRICS = [("psnr", "PSNR", 1), ("psnr_cc", "PSNR cc", 1), ("psnr_cc_480", "PSNR cc 480", 1),
           ("ssim", "SSIM", 1), ("lpips", "LPIPS", -1), ("hf_ratio", "sharpness hf_ratio", 1),
           ("lap_ratio", "sharpness lap_ratio", 1), ("psnr_openings", "windows/door PSNR", 1),
           ("psnr_objects", "objects PSNR", 1), ("coverage", "coverage", 1)]


def paired(arm_rows: list[dict], c_rows: list[dict]) -> dict:
    c = {r["row"]: r for r in c_rows}
    out = {}
    for key, label, sign in METRICS:
        d = [a[key] - c[a["row"]][key] for a in arm_rows
             if a["row"] in c and a.get(key) is not None and c[a["row"]].get(key) is not None]
        if not d:
            continue
        n = len(d)
        mean = sum(d) / n
        sd = math.sqrt(sum((x - mean) ** 2 for x in d) / (n - 1)) if n > 1 else 0.0
        out[key] = {"label": label, "n": n, "mean_diff": round(mean, 4),
                    "se": round(sd / math.sqrt(n), 4),
                    "wins": sum(1 for x in d if sign * x > 0),
                    "losses": sum(1 for x in d if sign * x < 0),
                    "min_diff": round(min(d), 4), "max_diff": round(max(d), 4)}
    return out


def table(res: dict) -> str:
    lines = ["| metric | arm - C (mean +- se) | arm better | worst view | best view |",
             "|---|---|---|---|---|"]
    for key, r in res.items():
        sign = -1 if key == "lpips" else 1
        worst, best = (r["max_diff"], r["min_diff"]) if sign < 0 else (r["min_diff"], r["max_diff"])
        lines.append(f"| {r['label']} | {r['mean_diff']:+.4f} +- {r['se']:.4f} | "
                     f"{r['wins']}/{r['n']} | {worst:+.4f} | {best:+.4f} |")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("arm")
    p.add_argument("control")
    p.add_argument("--json", default=None)
    a = p.parse_args()
    arm, ctl = json.loads(Path(a.arm).read_text()), json.loads(Path(a.control).read_text())
    if (arm.get("eval_set"), arm.get("size")) != (ctl.get("eval_set"), ctl.get("size")):
        raise SystemExit(f"eval sets differ: {arm.get('eval_set')} {arm.get('size')} vs "
                         f"{ctl.get('eval_set')} {ctl.get('size')}")
    res = {"arm": arm["variant"], "control": ctl["variant"], "eval_set": arm["eval_set"],
           "size": arm["size"], "all": paired(arm["per_view"], ctl["per_view"])}
    unseen = [r for r in arm["per_view"] if r.get("unseen")]
    if len(unseen) < len(arm["per_view"]):
        res["unseen"] = paired(unseen, ctl["per_view"])
    print(f"## {res['arm']} vs {res['control']} ({res['eval_set']}, {res['size']})\n")
    print(f"All {len(arm['per_view'])} views:\n\n{table(res['all'])}\n")
    if "unseen" in res:
        print(f"Unseen {len(unseen)} views:\n\n{table(res['unseen'])}\n")
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
