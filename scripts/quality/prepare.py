"""Build a training set exactly as `litereality splatroom` builds the live v2 room's, without
training (scripts/difix/prepare.py generalised): the pipeline runs as for v2 and its trainer is a
stand-in that keeps the tar and the options and stops.

    uv run --env-file .env python scripts/quality/prepare.py --name sharp \
        --scan ~/LiteReality-scans/quality/stray_atrium_sharp --dense-points 4000
    uv run --env-file .env python scripts/quality/prepare.py --name v2_cap3m \
        --trainer-option cap_max=3000000                 # seeds: the pipeline's half the cap

Writes ~/LiteReality-scans/quality/data/<name>/{dataset.tar, options.json, bundle/report.json}.

v2's flags (run/atrium_stray_q/v2/report.json): PromptDA depth (cached), dense depth and normal
(0.05) losses, train width 1440; --dense-points 4000 is what v2 had (2.228M seeds; the pipeline's
default is now half the trainer's cap_max shared over the seeding photos). Photo masks (SAM 2 on
Modal) are skipped by default: they only cut objects after training and never enter the tar.
Refuses to run when a frame's dense depth is not cached (the pipeline would otherwise call the
deployed depth function from this machine; fill it with sharp_frames.py / depth_fill.py first).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
OUT = Path("~/LiteReality-scans/quality/data").expanduser()


class Keep:
    name = "keep the dataset (no training)"

    def __init__(self, out: Path) -> None:
        self.out = out

    def warm(self) -> None:
        pass

    def stream(self, dataset_tar: bytes, options: dict | None = None):
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "dataset.tar").write_bytes(dataset_tar)
        (self.out / "options.json").write_text(json.dumps(options or {}, indent=1))
        print(f"    kept the dataset: {len(dataset_tar) / 1e6:.1f} MB, options {options}",
              flush=True)
        yield {"kind": "error", "error": "stand-in trainer: dataset kept, nothing trained",
               "log": ""}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="the dataset's name (arms.py DATASETS)")
    ap.add_argument("--scan", default=str(Path.home() / "LiteReality-scans/stray_atrium_q600"))
    ap.add_argument("--scene", default=str(REPO / "run/atrium_stray_q/v2/physics/scene.xml"))
    ap.add_argument("--dense-points", type=int, default=None)
    ap.add_argument("--trainer-option", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--train-width", type=int, default=1440, help="photo width in the tar")
    ap.add_argument("--masks", action="store_true", help="also ask SAM 2 for photo masks (Modal)")
    args = ap.parse_args()
    os.chdir(REPO)
    out = OUT / args.name
    scan = Path(args.scan).expanduser()

    from litereality_agent.models.splat import promptda, rgbd

    frames = rgbd.load_frames(scan)
    uncached = [f.index for f in frames if not promptda.is_cached(f, 960)]
    if uncached:
        raise SystemExit(f"{len(uncached)} of {len(frames)} frames have no cached dense depth "
                         f"(first: {uncached[:5]}); fill the cache first")
    from litereality_agent import cli

    cli._ephemeral_splat_trainer = lambda stack, modal_kw: Keep(out)
    argv = ["splatroom", str(scan), "--scene", args.scene, "--out", str(out / "bundle"),
            "--ephemeral-trainer", "--depth", "promptda", "--depth-loss-dense",
            "--normal-lambda", "0.05", "--train-width", str(args.train_width)]
    if args.dense_points:
        argv += ["--dense-points", str(args.dense_points)]
    for opt in args.trainer_option:
        argv += ["--trainer-option", opt]
    if not args.masks:
        argv.append("--no-masks")
    try:
        cli.main(argv)
    except SystemExit:
        pass
    if not (out / "dataset.tar").is_file():
        return 1
    rep = json.loads((out / "bundle" / "report.json").read_text())
    print(json.dumps({"dataset": rep.get("dataset"), "frames": rep.get("frames"),
                      "depth": rep.get("depth"), "options": rep.get("options"),
                      "tar_mb": round((out / "dataset.tar").stat().st_size / 1e6, 1)}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
