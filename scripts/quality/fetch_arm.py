"""A finished arm (scripts/quality/train_arms.py) -> a score-ready run dir, and its spend logged.

    uv run --env-file .env python scripts/quality/fetch_arm.py RUN ARM [--name q_ARM] [--stage S]
    uv run --frozen --with playwright --with lpips==0.1.4 python results/stray_quality/score.py \
        eval q_ARM run/atrium_stray_q/q_ARM --full --settle --gl metal [--eval-set random] \
        --results results/quality/scores

Downloads /arms/<run>/<arm>/ from the litereality-quality volume (every file but the float
point_cloud.ply, which stays there for re-exports), retrying what the network drops, to
~/LiteReality-scans/quality/<run>/<arm>/, and writes run/atrium_stray_q/<name>/ as
run/atrium_stray_q/difix_C was made (results/difix):

    raw.spz.bin     the arm's snapshot (its export SH degree): what score.py renders
    report.json     the dataset build's own report (scripts/quality/prepare.py, or difix's for v2:
                    its "scan" is what the scorer aligns the eval views to and checks leaks
                    against), with this run's trainer stats, time, options, splat count, size
    quality_arm.json  the arm's spec, done.json without the log, spend

and appends {stage, arm, gpu, gpu_seconds, usd} to the spend file (QUALITY_SPEND_FILE), the
container time taken as done.json's total_s plus arms.COLD_START_S at arms.RATE_USD_S (an
estimate; `--billing` prints Modal's own report for today by app).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE))
import arms  # noqa: E402

SCANS_OUT = Path("~/LiteReality-scans/quality").expanduser()
RUNS = REPO / "run" / "atrium_stray_q"
SPEND_FILE = Path(os.environ.get(
    "QUALITY_SPEND_FILE",
    str(Path("~/LiteReality-scans/quality/work/quality_spend.json").expanduser())))
VOLUME = "litereality-quality"


def volume(*args: str, tries: int = 6, check: bool = True) -> subprocess.CompletedProcess:
    """`modal volume ...` with retries (the link to Modal drops)."""
    r = None
    for k in range(tries):
        r = subprocess.run(["modal", "volume", *args, "--env", "main"], capture_output=True,
                           text=True)
        if r.returncode == 0:
            return r
        if "No such file" in r.stderr or "not found" in r.stderr.lower():
            break
        print(f"  modal volume {args[0]} {args[-1]}: failed (try {k + 1}): "
              f"{r.stderr.strip()[-200:]}", flush=True)
        time.sleep(10 * (k + 1))
    if check:
        raise SystemExit(f"modal volume {' '.join(args)} failed: {r.stderr.strip()[-300:]}")
    return r


def listing(path: str) -> list[str]:
    r = volume("ls", "--json", VOLUME, path)
    # modal's --json key is "filename" (2026-11); older clients said "Filename" or "path"
    return [e.get("filename") or e.get("Filename") or e.get("path") for e in json.loads(r.stdout)]


def download(run: str, arm: str) -> Path:
    dest = SCANS_OUT / run / arm
    dest.mkdir(parents=True, exist_ok=True)
    remote = f"arms/{run}/{arm}"
    for name in listing(remote):
        base = Path(name).name
        if base == "point_cloud.ply":
            continue
        if base in ("stats", "val"):
            volume("get", "--force", VOLUME, f"/{remote}/{base}", str(dest))
            continue
        volume("get", "--force", VOLUME, f"/{remote}/{base}", str(dest / base))
    return dest


def dataset_report(dataset: str) -> dict:
    local = arms.DATASETS[dataset]["local"]
    report = json.loads((local / "bundle" / "report.json").read_text())
    for k in ("error", "trainer_log", "bundles", "instant_s", "masks", "images"):
        report.pop(k, None)
    return report


def make_run_dir(run: str, arm: str, src: Path, name: str, stage: str, log_spend: bool,
                 runs: Path = RUNS) -> Path:
    done = json.loads((src / "done.json").read_text())
    spec = json.loads((src / "spec.json").read_text())
    if done.get("exit") not in (0, "0"):
        print(f"warning: {arm} exited with {done.get('exit')}", flush=True)
    snaps = done.get("snapshots") or {}
    if not snaps:
        raise SystemExit(f"{arm}: no snapshot (exit {done.get('exit')})")
    step = max(int(s) for s in snaps)
    snap = snaps[str(step)]
    out = runs / name
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src / f"snap_{step}.spz", out / "raw.spz.bin")
    report = dataset_report(spec["dataset"])
    report.update({
        "stats": done.get("stats") or {},
        "trainer_s": done.get("train_s"), "gpu": done.get("gpu") or done.get("source_gpu"),
        "options": {**json.loads((arms.DATASETS[spec["dataset"]]["local"] / "options.json")
                                 .read_text()), **spec["options"]},
        "bundles": [{"stage": "trained", "step": step, "splats": snap["splats"],
                     "mb": snap["mb"], "sh_degree": snap["sh_degree"]}],
        "quality_arm": {"run": run, "arm": arm, "change": spec["change"],
                        "dataset": spec["dataset"], "smoke_steps": spec.get("smoke_steps")},
    })
    (out / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    gpu = done.get("gpu")
    secs = float(done.get("total_s") or 0) + arms.COLD_START_S
    rate = arms.RATE_USD_S["H100"] if gpu else arms.RATE_USD_S["cpu"]
    spend = {"stage": stage, "arm": f"{run}/{arm}", "gpu": gpu or "cpu",
             "gpu_seconds": round(secs, 1), "usd": round(secs * rate, 3),
             "note": "estimate: done.json total_s + cold start at list price"}
    info = {"spec": spec, "done": {k: v for k, v in done.items() if k != "log_tail"},
            "spend": spend, "spz_mb": round((out / "raw.spz.bin").stat().st_size / 1e6, 2)}
    (out / "quality_arm.json").write_text(json.dumps(info, indent=1) + "\n")
    if log_spend:
        try:
            entries = json.loads(SPEND_FILE.read_text())
        except FileNotFoundError:
            entries = []
        if not any(e.get("arm") == spend["arm"] for e in entries):
            entries.append(spend)
            SPEND_FILE.write_text(json.dumps(entries, indent=1) + "\n")
    print(json.dumps({"run_dir": str(out), "splats": snap["splats"], "spz_mb": info["spz_mb"],
                      "sh_degree": snap["sh_degree"], "exit": done.get("exit"),
                      "train_s": done.get("train_s"), "total_s": done.get("total_s"),
                      "trainer_stats": done.get("stats"), "spend": spend,
                      "pose_deltas": done.get("pose_deltas")}, indent=1))
    return out


def billing() -> None:
    r = subprocess.run(["modal", "billing", "report", "--for", "today", "--json"],
                       capture_output=True, text=True)
    rows = json.loads(r.stdout or "[]")
    for row in rows:
        if "quality" in row.get("description", ""):
            print(f"{row['description']}: ${float(row['cost']):.4f} ({row['interval_start']})")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("run", nargs="?")
    p.add_argument("arm", nargs="?")
    p.add_argument("--name", default=None, help="run dir name (default q_<arm>, or "
                                                "q_<run>_<arm> for a smoke run)")
    p.add_argument("--stage", default="screen")
    p.add_argument("--runs-dir", default=str(RUNS), help="parent of the run dir (default "
                   "run/atrium_stray_q; the cubicle: run/cubicle with --name rs / ours)")
    p.add_argument("--no-spend", action="store_true", help="do not log the spend")
    p.add_argument("--billing", action="store_true", help="Modal's own report for today")
    a = p.parse_args()
    if a.billing:
        billing()
        return 0
    src = download(a.run, a.arm)
    spec = json.loads((src / "spec.json").read_text())
    name = a.name or (f"q_{a.run}_{a.arm}" if spec.get("smoke_steps") else f"q_{a.arm}")
    make_run_dir(a.run, a.arm, src, name, a.stage, not a.no_spend,
                 Path(a.runs_dir).expanduser().resolve())
    return 0


if __name__ == "__main__":
    sys.exit(main())
