"""The screening arms for the atrium quality study: each ONE change against the control.

Pure Python (no Modal, no numpy): train_arms.py imports it locally to launch the arms (the
container only ever sees the spec dict it is handed), fetch_arm.py to describe a finished one,
and `est_usd` is what the budget check reads.

The control is the live v2 room's training, as arm C of results/difix reproduced it within noise
(litereality-difix /atrium/C, scored in results/difix/scores/): the dataset scripts/difix/prepare.py
rebuilt (637 Stray photos at 1440 wide, PromptDA dense depth, 2.228M seed points), its options
{"dense_depth": true, "normal_lambda": 0.05} and 10,000 steps, everything else at
deploy/modal/splat/app.py's DEFAULTS (gsplat 1.5.3 MCMC, cap_max 800k, fused 16x16x8 bilateral
grid, SH 3 trained and SH 1 exported, batch 4, antialiased, visible Adam, scaled schedules). Its
trainer command is in results/difix/done_C.json; `train_arms.py --mode check` rebuilds it with
app.py's own `_command` and compares (no Modal).

An arm is:
    dataset       a DATASETS name: the tar + options.json on a Modal volume, the local report
                  of the scan it came from (the run dir's report.json template, its "scan" is what
                  the scorer aligns the eval views to)
    options       app.py trainer options laid over CONTROL_OPTIONS and the dataset's options.json
                  (validated by app.py's own `_options`, the command built by its `_command`)
    reexport      instead of training: an existing run's float ply exported again (CPU only)
    max_train_s   the trainer is killed past this (a stuck run must not eat the budget)
    time_factor   expected trainer time vs the control's 574.7 s (for `est_usd`)
"""

from __future__ import annotations

import copy
from pathlib import Path

HOME = Path("~").expanduser()

# Modal list prices (2026-11): H100 $3.95/h; 8 physical cores $0.38/h; 32 GiB $0.26/h; billed for
# the container's whole life (image load included).
RATE_USD_S = {"H100": (3.95 + 0.38 + 0.26) / 3600,
              "cpu": (0.0473 * 2 + 0.008 * 16) / 3600}         # reexport: 2 cores, 16 GiB
COLD_START_S = 60                 # image load + container boot before the function starts (est.)
CONTROL_TRAIN_S = 574.7           # arm C's trainer wall time (results/difix/done_C.json)
OVERHEAD_S = 45.0                 # tar extract + ply export + SPZ + copies (C: 20.5 s, + ply copy)
SPEND_CAP_USD = 10.0              # the whole workflow's Modal budget
RESERVE_USD = 4.0                 # kept for the later stages

CONTROL_OPTIONS = {"steps": 10_000, "snapshots": [10_000]}

# Training sets. "volume" difix = litereality-difix (the v2 tar C trained on, read in place),
# quality = litereality-quality (uploaded by train_arms.py --mode upload).
DATASETS: dict[str, dict] = {
    "v2": {"volume": "difix", "tar": "atrium/dataset.tar", "options": "atrium/options.json",
           "local": HOME / "LiteReality-scans/difix/v2_data",
           "what": "the live v2 room's training set (scripts/difix/prepare.py): stray_atrium_q600, "
                   "637 photos, 4000 seeds a photo (2.228M)"},
    "v2_cap3m": {"volume": "quality", "tar": "data/v2_cap3m/dataset.tar",
                 "options": "data/v2_cap3m/options.json",
                 "local": HOME / "LiteReality-scans/quality/data/v2_cap3m",
                 "what": "v2's frames and build, seeds as the pipeline gives a 3M cap "
                         "(SEED_FRACTION 0.5: 1.5M / 557 seeding photos = 2692 a photo)"},
    "sharp": {"volume": "quality", "tar": "data/sharp/dataset.tar",
              "options": "data/sharp/options.json",
              "local": HOME / "LiteReality-scans/quality/data/sharp",
              "what": "scripts/quality/sharp_frames.py: 646 least-blurred frames (full-res blur "
                      "<= 4 px), both eval sets +-0.2 s held out, 4000 seeds a photo"},
    # The cubicle photo capture (197 iPhone photos), one set per alignment, both built by
    # scripts/cubicle/build_trainset.py with the same code and settings: XMP-gravity levelled,
    # metres (desk + door leaf), 1080 x 1440 undistorted PINHOLE, every 8th photo held out with no
    # points, seeds = the alignment's own sparse points, no dense depth.
    "cubicle_ours": {"volume": "quality", "tar": "data/cubicle_ours/dataset.tar",
                     "options": "data/cubicle_ours/options.json",
                     "local": HOME / "LiteReality-scans/quality/data/cubicle_ours",
                     "what": "cubicle photos, our COLMAP alignment (ALIKED+LightGlue, incremental)"},
    "cubicle_rs": {"volume": "quality", "tar": "data/cubicle_rs/dataset.tar",
                   "options": "data/cubicle_rs/options.json",
                   "local": HOME / "LiteReality-scans/quality/data/cubicle_rs",
                   "what": "cubicle photos, RealityScan 2.2 alignment (research only, EULA)"},
}

# The cubicle arms' trainer settings (identical for both): our gsplat defaults (fused 16x16x8
# bilateral grid for the unlocked exposure, MCMC cap 800k, batch 4, antialiased), pose_opt's
# flags exactly, SH 3 exported, 10k steps, test_every 8 (app.py default). The arms also set
# "no_sparse_depth": gsplat's sparse --depth-loss (app.py's always-on LiDAR loss) is dropped from
# the command, since SfM tracks give each photo a different point count, which batch 4 cannot stack.
CUBICLE_OPTIONS = {"trainer_args": ["--pose-opt", "--pose-opt-lr", "1e-5",
                                    "--pose-opt-reg", "1e-6"],
                   "export_sh_degree": 3}

ARMS: dict[str, dict] = {
    # The control again, in this harness (optional: C already exists and is scored). Its command
    # must equal done_C.json's (checked for free by --mode check).
    "control": {
        "change": "none: the live v2 room's training again (arm C of results/difix)",
        "dataset": "v2", "options": {}, "time_factor": 1.0,
    },
    # Per-photo colour: one global 3x4 affine map a photo (exposure, white balance) instead of the
    # 16x16x8 bilateral grid, its mean over the photos pulled to the identity: q_sh3_affine's
    # colour part only (presets.py), so local colour the grid could absorb must live in the
    # splats, which is all the export keeps. gsplat's unfused grid (lib_bilagrid) at 1x1x1.
    "colour_affine": {
        "change": "bilateral grid 16x16x8 (fused, TV 10) -> one affine colour map a photo "
                  "(1x1x1 unfused grid, TV 0, its mean over photos pulled to identity x10)",
        "dataset": "v2",
        "options": {"bilateral_grid": True, "fused_bilagrid": False,
                    "bilateral_grid_shape": [1, 1, 1], "bilateral_tv_lambda": 0.0,
                    "bilateral_mean_lambda": 10.0},
        "time_factor": 1.3,       # the unfused grid: app.py measured 66 -> 48 steps/s (fused/not)
        "max_train_s": 1300,
    },
    # The control's own float ply (SH 3 trained) exported at SH 3 instead of SH 1: no training.
    "export_sh3": {
        "change": "export SH degree 1 -> 3 of the control's trained splats (no retraining: "
                  "litereality-difix atrium/C/point_cloud.ply)",
        "dataset": "v2", "options": {"export_sh_degree": 3},
        "reexport": {"volume": "difix", "ply": "atrium/C/point_cloud.ply",
                     "done": "atrium/C/done.json", "step": 10_000, "sh_degree": 3},
        "est_usd": 0.01,
    },
    # A splat budget that grows: cap 3M (the control's 800k sits below its 2.228M seeds, so MCMC
    # never adds a splat), seeds as the pipeline gives that cap (half of it over the seeding
    # photos: presets.py's q_* runs), so MCMC doubles them where the photos need it. ~3M splats
    # exported: ~52 MB SPZ at SH 1 (the live room: 2.23M, ~40 MB).
    "budget": {
        "change": "cap_max 800k (no growth from 2.228M seeds) -> 3.0M from 1.5M seeds (MCMC "
                  "grows x2; SEED_FRACTION 0.5 as the q_* presets)",
        "dataset": "v2_cap3m", "options": {"cap_max": 3_000_000},
        "time_factor": 1.3, "max_train_s": 1300,
    },
    # gsplat's own camera refinement (CameraOptModule: a 9-dof delta per training photo,
    # zero-initialised, Adam at lr 1e-5 x sqrt(batch 4), weight decay 1e-6, lr decayed to 1% by
    # the last step: gsplat 1.5.3's defaults, stated explicitly). Held-out views keep ARKit poses.
    "pose_opt": {
        "change": "camera pose refinement on (--pose-opt, --pose-opt-lr 1e-5, "
                  "--pose-opt-reg 1e-6)",
        "dataset": "v2",
        "options": {"trainer_args": ["--pose-opt", "--pose-opt-lr", "1e-5",
                                     "--pose-opt-reg", "1e-6"]},
        "time_factor": 1.1,
    },
    # The blur-aware frame set (scripts/quality/sharp_frames.py): the same recording, frames
    # picked by full-resolution motion blur, both eval sets and 0.2 s around them held out.
    "sharp_frames": {
        "change": "training photos: v2's (Laplacian at 480 px, sharp eval set held out) -> the "
                  "least motion-blurred by full-resolution relative Laplacian (<= 4 px), both "
                  "eval sets held out",
        "dataset": "sharp", "options": {}, "time_factor": 1.02,
    },
    # The final combined room: the screen's two winners together. The blur-aware frame set
    # (sharp_frames' dataset, both eval sets +-0.2 s held out: checked from the tar before launch)
    # trained with pose_opt's camera refinement (its flags exactly), exported at SH 3 as
    # q_pose_opt_sh3 was. 10k steps. Its trainer limit keeps the worst case under the round's
    # $1.30 stage cap: (850 s + ~40 s setup/export + 60 s cold start) at the H100 rate ~= $1.21;
    # expected ~600 s (sharp_frames ran 21 it/s on an H100, pose_opt ~10% slower).
    "best_sharp": {
        "change": "sharp_frames' training photos + pose_opt's camera refinement (--pose-opt, "
                  "--pose-opt-lr 1e-5, --pose-opt-reg 1e-6), exported at SH 3 (was 1)",
        "dataset": "sharp",
        "options": {"trainer_args": ["--pose-opt", "--pose-opt-lr", "1e-5",
                                     "--pose-opt-reg", "1e-6"],
                    "export_sh_degree": 3},
        "time_factor": 1.12, "max_train_s": 850,
    },
    # The cubicle capture, one arm per alignment (run "cubicle"). Same photos (the common
    # registered set when both exist), same options. ~1.05x the control's trainer time: no dense
    # depth/normal losses, pose_opt +10%, 184 photos to load instead of 637. The limit keeps one
    # arm's worst case at ~$1.22 (850 s + setup/export + cold start at the H100 rate).
    "cubicle_ours": {
        "change": "cubicle photos, our COLMAP alignment; pose_opt flags, SH 3 export",
        "dataset": "cubicle_ours", "options": CUBICLE_OPTIONS, "no_sparse_depth": True,
        "time_factor": 1.05, "max_train_s": 850,
    },
    "cubicle_rs": {
        "change": "cubicle photos, RealityScan alignment; pose_opt flags, SH 3 export",
        "dataset": "cubicle_rs", "options": CUBICLE_OPTIONS, "no_sparse_depth": True,
        "time_factor": 1.05, "max_train_s": 850,
    },
    # Twice the steps (gsplat's schedules scaled with it: app.py "scale_schedule").
    "long": {
        "change": "10,000 -> 20,000 steps",
        "dataset": "v2", "options": {"steps": 20_000, "snapshots": [20_000]},
        "time_factor": 2.0, "max_train_s": 2100,
    },
}

SCREENING = ["colour_affine", "export_sh3", "budget", "pose_opt", "sharp_frames", "long"]


def spec(name: str, steps: int | None = None) -> dict:
    """The arm's full launch spec (a plain dict, what the container gets): its dataset, the
    options over CONTROL_OPTIONS (the dataset's options.json goes under them in the container),
    and the trainer's wall-time limit. `steps` overrides the step count (a smoke run)."""
    if name not in ARMS:
        raise KeyError(f"unknown arm {name!r} (known: {', '.join(ARMS)})")
    arm = copy.deepcopy(ARMS[name])
    ds = DATASETS[arm["dataset"]]
    options = {**CONTROL_OPTIONS, **arm.get("options", {})}
    max_train = int(arm.get("max_train_s", 1100))
    if steps:
        options["steps"] = int(steps)
        options["snapshots"] = [int(steps)]
        max_train = 600
    return {"arm": name, "dataset": arm["dataset"],
            "data": {"volume": ds["volume"], "tar": ds["tar"], "options": ds["options"]},
            "options": options, "reexport": arm.get("reexport"), "max_train_s": max_train,
            "change": arm["change"], "time_factor": float(arm.get("time_factor", 1.0)),
            "smoke_steps": int(steps) if steps else None,
            "no_sparse_depth": bool(arm.get("no_sparse_depth", False))}


def est_usd(name: str, gpu: str = "H100", steps: int | None = None) -> float:
    """Estimated Modal cost of one arm: the control's measured trainer time scaled by the arm's
    time factor (or, for a short run, data loading + eval + a few steps), plus overhead and a
    cold start, at `gpu`'s rate."""
    arm = ARMS[name]
    if "est_usd" in arm:
        return float(arm["est_usd"])
    s = spec(name, steps)
    if steps:
        # C's 574.7 s: ~25 s data load, ~15 s eval of 80 held-out photos, 10k steps at ~18 it/s.
        train = 40 + steps / 17.4 * s["time_factor"]
    else:
        train = CONTROL_TRAIN_S * s["time_factor"]
    return round((train + OVERHEAD_S + COLD_START_S) * RATE_USD_S[gpu], 3)


if __name__ == "__main__":
    total = 0.0
    for a in SCREENING:
        total += est_usd(a)
        print(f"{a:14s} ${est_usd(a):.2f}  {ARMS[a]['change']}")
    print(f"screening total ${total:.2f}; smoke (300 steps) per arm ~${est_usd('pose_opt', steps=300):.2f}")
