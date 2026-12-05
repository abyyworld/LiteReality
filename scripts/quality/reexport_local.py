"""A finished arm's float splats exported again at another SH degree ON THIS MACHINE (CPU, no
Modal compute) -> a score-ready run dir, as scripts/quality/fetch_arm.py makes one.

    uv run --env-file .env python scripts/quality/reexport_local.py screen pose_opt --sh 3 \
        [--name q_pose_opt_sh3]

The export is train_arms.reexport_arm's, line for line (`ply.read(..., max_sh_degree=SH)`, then
`spz.encode(splats, antialiased=True)`), run here instead of in a Modal container. Only file
reads touch Modal: `modal volume get` of /arms/<run>/<arm>/point_cloud.ply (and the arm's small
files, if fetch_arm.py has not already fetched them) from the litereality-quality volume, with
fetch_arm's retries. The local arm dir ~/LiteReality-scans/quality/<run>/<arm>_sh<SH>/ gets the
spec.json / done.json / snap_<step>.spz reexport_arm would have written, and the run dir
(run/atrium_stray_q/<name>/: raw.spz.bin, report.json, quality_arm.json) is fetch_arm's
make_run_dir, with the spend set to $0 (nothing ran on Modal) and nothing logged to the spend
file.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "src"))
import fetch_arm  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("run")
    p.add_argument("arm")
    p.add_argument("--sh", type=int, default=3)
    p.add_argument("--name", default=None, help="run dir name (default q_<arm>_sh<SH>)")
    p.add_argument("--stage", default="screen")
    a = p.parse_args()
    from litereality_agent.models.splat import ply, spz

    src = fetch_arm.SCANS_OUT / a.run / a.arm
    if not (src / "done.json").is_file() or not (src / "spec.json").is_file():
        src = fetch_arm.download(a.run, a.arm)
    ply_path = src / "point_cloud.ply"
    if not ply_path.is_file():
        fetch_arm.volume("get", "--force", fetch_arm.VOLUME,
                         f"/arms/{a.run}/{a.arm}/point_cloud.ply", str(ply_path))
    done = json.loads((src / "done.json").read_text())
    spec = json.loads((src / "spec.json").read_text())
    step = max(int(s) for s in done["snapshots"])

    t0 = time.perf_counter()
    splats = ply.read(ply_path.read_bytes(), max_sh_degree=a.sh)      # = reexport_arm
    data = spz.encode(splats, antialiased=True)                       # = reexport_arm
    new_arm = f"{a.arm}_sh{a.sh}"
    out = fetch_arm.SCANS_OUT / a.run / new_arm
    out.mkdir(parents=True, exist_ok=True)
    (out / f"snap_{step}.spz").write_bytes(data)
    note = (f"local re-export at SH{a.sh} of {a.run}/{a.arm} (this machine's CPU, "
            f"train_arms.reexport_arm's code; no Modal compute)")
    new_spec = {**spec, "arm": new_arm,
                "options": {**spec["options"], "export_sh_degree": a.sh},
                "reexport": {"volume": "local", "ply": str(ply_path),
                             "done": str(src / "done.json"), "step": step, "sh_degree": a.sh},
                "change": f"{spec.get('change')}; exported at SH {a.sh} "
                          f"(was {done['snapshots'][str(step)]['sh_degree']})",
                "local_reexport": note}
    result = {"run": a.run, "arm": new_arm, "gpu": None, "exit": 0,
              "reexport_of": f"litereality-quality:/arms/{a.run}/{a.arm}/point_cloud.ply",
              "local_reexport": note, "options": new_spec["options"],
              "source_command": done.get("command"), "stats": done.get("stats", {}),
              "train_s": done.get("train_s"), "source_gpu": done.get("gpu"),
              "pose_deltas": done.get("pose_deltas"),
              "snapshots": {str(step): {"splats": len(splats), "mb": round(len(data) / 1e6, 2),
                                        "sh_degree": a.sh}},
              "total_s": round(time.perf_counter() - t0, 1)}
    (out / "spec.json").write_text(json.dumps(new_spec, indent=1))
    (out / "done.json").write_text(json.dumps(result, indent=1))
    for extra in ("pose_deltas.json",):
        if (src / extra).is_file():
            (out / extra).write_bytes((src / extra).read_bytes())

    name = a.name or f"q_{new_arm}"
    run_dir = fetch_arm.make_run_dir(a.run, new_arm, out, name, a.stage, log_spend=False)
    info = json.loads((run_dir / "quality_arm.json").read_text())
    info["spend"] = {"stage": a.stage, "arm": f"{a.run}/{new_arm}", "gpu": "local cpu",
                     "gpu_seconds": 0.0, "usd": 0.0, "note": note}
    info["local_reexport"] = note
    (run_dir / "quality_arm.json").write_text(json.dumps(info, indent=1) + "\n")
    report = json.loads((run_dir / "report.json").read_text())
    report["quality_arm"]["local_reexport"] = note
    (run_dir / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"{name}: {len(splats)} splats at SH {a.sh}, {len(data) / 1e6:.2f} MB in "
          f"{result['total_s']} s -> {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
