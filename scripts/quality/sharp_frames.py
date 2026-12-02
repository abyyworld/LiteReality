"""The blur-aware training frames for the atrium's Stray recording (the quality study's
"sharp_frames" arm): the least motion-blurred frames, measured at FULL resolution, spread evenly
over the walk, with BOTH evaluation sets and 0.2 s around each of their frames held out.

    uv run --frozen python scripts/quality/sharp_frames.py plan            # sweep, no writing
    uv run --frozen python scripts/quality/sharp_frames.py import [--frames N --max-blur-px PX]
    uv run --frozen python scripts/quality/sharp_frames.py check SCAN      # eval leak + coverage
    uv run --frozen python scripts/quality/sharp_frames.py fill-cache SCAN # PromptDA cache reuse

The picker is the one `models/capture/stray.py` already has (fix_v4): every video frame's
Laplacian variance at 1920 x 1440, RELATIVE to the sharpest frame within +-0.25 s (the same view a
few frames on, so texture cancels and only blur is left), turned into a blur length in pixels by
the curve measured on this phone's own frames box-blurred by known lengths (`blur_estimate`).
The walk is cut into windows of equal progress (half time, half camera motion) and each window
keeps its least blurred candidate (or one from half a window either side); frames blurred by
more than `--max-blur-px` are never candidates. The v2 room's picker scored the Laplacian at 480
px, where 2-4 px of motion blur at 1920 is invisible (results/diagnosis: 28% of its frames were
blurred by 4 px or more).

`import` writes the scan with `pipeline.capture.import_stray` (aligned to atrium_1059 like every
import) and then `fill-cache`: PromptDA's dense depth is cached per frame keyed by the LiDAR map
and the photo's bytes (`promptda.source_key`), so a frame another import of the same recording
already refined (q600, q206, full, b3, stray_atrium) is copied, not refined again. The frames
left uncached are listed for scripts/quality/depth_fill.py.

`check` proves no frame of either eval set (results/stray_quality/eval_frames.txt, ..._random.txt)
or within 0.2 s of one is in the scan, and compares its blur and its time / pose coverage with
the v2 room's scan (stray_atrium_q600).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

SCANS = Path("~/LiteReality-scans").expanduser()
RECORDING = SCANS / "stray_atrium_raw" / "901a305fdf"
ALIGN_TO = SCANS / "atrium_1059"
V2_SCAN = SCANS / "stray_atrium_q600"
EVAL_SHARP = REPO / "results/stray_quality/eval_frames.txt"
EVAL_RANDOM = REPO / "results/stray_quality/eval_frames_random.txt"
EVAL_ALL = REPO / "results/stray_quality/eval_frames_all.txt"      # both, one file
EXCLUDE_SPAN = 0.2
# Every import of this recording whose PromptDA cache may hold a frame this one picks.
CACHE_SCANS = ["stray_atrium_q600", "stray_atrium_full", "stray_atrium_b3", "stray_atrium_q206",
               "stray_atrium"]
# The v2 import's near-duplicate thresholds (its import_report.json), kept so only the picker
# differs.
MIN_MOVE, MIN_TURN_DEG = 0.01, 0.5
SCORES_CACHE = Path("~/LiteReality-scans/quality/sharp_scores.npz").expanduser()


def _rows(path: Path) -> list[int]:
    from litereality_agent.pipeline.capture import read_frame_list

    return read_frame_list(path)


def recording_state():
    """Everything the picker sees: times, poses, full-resolution Laplacian, usable mask (depth,
    tracking, both eval sets and 0.2 s around them held out), each frame's blur in px at 1920,
    and the odometry rows. The video scan is cached (~20 s to redo)."""
    from litereality_agent.models.capture import stray
    from litereality_agent.pipeline.capture import excluded_mask

    with stray.open_recording(RECORDING) as rec:
        if SCORES_CACHE.is_file():
            z = np.load(SCORES_CACHE)
            scores, pts = z["scores"], (z["pts"] if z["pts"].size else None)
        else:
            scan = stray.scan_video(rec.video, rec.size, width=stray.FULL_SCORE_WIDTH)
            scores, pts = scan.scores, scan.pts
            SCORES_CACHE.parent.mkdir(parents=True, exist_ok=True)
            np.savez(SCORES_CACHE, scores=scores, pts=pts if pts is not None else np.zeros(0))
        pairing = stray.pair_video(pts, [f.row for f in rec.frames],
                                   [f.timestamp for f in rec.frames], n_video_hint=len(scores))
        listed = [f for f in rec.frames if f.row in pairing.video_of_row]
        times = np.array([f.timestamp for f in listed])
        poses = np.stack([f.c2w for f in listed])
        sharp = scores[[pairing.video_of_row[f.row] for f in listed]]
        has_depth = np.array([f.depth is not None for f in listed])
        tracking = stray.tracking_ok(times, poses)
        exclude = sorted(set(_rows(EVAL_SHARP)) | set(_rows(EVAL_RANDOM)))
        held = excluded_mask(listed, times, exclude, EXCLUDE_SPAN)
        width = min(stray.FULL_SCORE_WIDTH, rec.size[0])
        blur = stray.blur_estimate(times, sharp, scored_width=width)
        rows = np.array([f.row for f in listed])
    return {"times": times, "poses": poses, "sharp": sharp, "usable": has_depth & tracking & ~held,
            "held": held, "blur": blur, "rows": rows, "exclude": exclude}


def _scan_rows(scan: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A scan's frames: odometry rows, times, and camera centres (ARKit world of the recording,
    i.e. its import transform undone, so two imports compare)."""
    doc = json.loads((scan / "scene_alignment.json").read_text())
    T = np.asarray(doc["strayImport"]["transform"], float)
    Tinv = np.linalg.inv(T)
    rows, times, c2w = [], [], []
    for meta in sorted(scan.glob("frame_*.json")):
        j = json.loads(meta.read_text())
        rows.append(int(j["stray"]["row"]))
        times.append(float(j["time"]))
        c2w.append(Tinv @ np.asarray(j["cameraPoseARFrame"], float).reshape(4, 4))
    return np.array(rows), np.array(times), np.stack(c2w)


def _angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> np.ndarray:
    cos = (np.einsum("...ij,...ij->...", Ra, Rb) - 1.0) / 2.0
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def coverage(a_pose: np.ndarray, b_pose: np.ndarray) -> dict:
    """How well set B covers set A's viewpoints: for each A camera, the nearest B camera by
    position + angle (10 cm ~ 10 deg, the picker's own progress scale)."""
    pa, pb = a_pose[:, :3, 3], b_pose[:, :3, 3]
    d = np.linalg.norm(pa[:, None] - pb[None], axis=2)
    ang = _angle_deg(a_pose[:, None, :3, :3], b_pose[None, :, :3, :3])
    cost = d / 0.10 + ang / 10.0
    j = cost.argmin(1)
    dm, da = d[np.arange(len(pa)), j], ang[np.arange(len(pa)), j]
    return {"median_cm": round(float(np.median(dm)) * 100, 1),
            "p90_cm": round(float(np.percentile(dm, 90)) * 100, 1),
            "median_deg": round(float(np.median(da)), 2),
            "p90_deg": round(float(np.percentile(da, 90)), 2),
            "frac_within_10cm_10deg": round(float(np.mean((dm < 0.10) & (da < 10.0))), 3)}


def _gaps(times: np.ndarray) -> dict:
    g = np.diff(np.sort(times))
    return {"median_s": round(float(np.median(g)), 3), "p99_s": round(float(np.percentile(g, 99)), 2),
            "max_s": round(float(g.max()), 2)}


def plan(args) -> int:
    from litereality_agent.models.capture import stray

    st = recording_state()
    usable = st["usable"]
    print(f"recording: {len(st['times'])} frames, usable {int(usable.sum())} (held out for eval "
          f"{int(st['held'].sum())}); blur px median {np.median(st['blur']):.2f}, usable "
          f"median {np.median(st['blur'][usable]):.2f}")
    v2_rows, _, v2_pose = _scan_rows(V2_SCAN)
    pos = {int(r): i for i, r in enumerate(st["rows"])}
    v2_idx = np.array([pos[int(r)] for r in v2_rows])
    b2 = st["blur"][v2_idx]
    print(f"v2 (q600) frames: {len(v2_idx)}; blur px median {np.median(b2):.2f}, p90 "
          f"{np.percentile(b2, 90):.2f}, frac > 4 px {np.mean(b2 > 4):.2f}, > 3 px "
          f"{np.mean(b2 > 3):.2f}")
    for cap in (None, 6.0, 4.0, 3.0):
        for target in (700, 800, 900, 1000, 1200, 1500):
            sel = stray.select_frames(st["times"], st["poses"], st["sharp"], usable, target,
                                      min_move=MIN_MOVE, min_turn_deg=MIN_TURN_DEG,
                                      blur_px=st["blur"], max_blur_px=cap)
            r = sel.rows
            if not len(r):
                continue
            b = st["blur"][r]
            cov = coverage(v2_pose, st["poses"][r])
            print(f"cap {cap} target {target}: kept {len(r)}; blur median {np.median(b):.2f} "
                  f"p90 {np.percentile(b, 90):.2f} max {b.max():.2f}; gaps {_gaps(st['times'][r])}; "
                  f"covers v2 {cov}")
    return 0


def do_import(args) -> int:
    from litereality_agent.pipeline.capture import import_stray

    out = Path(args.out).expanduser()
    report = import_stray(RECORDING, out, align_to=ALIGN_TO, frames=args.frames,
                          min_move=MIN_MOVE, min_turn_deg=MIN_TURN_DEG,
                          exclude=[] if args.no_holdout else
                          sorted(set(_rows(EVAL_SHARP)) | set(_rows(EVAL_RANDOM))),
                          exclude_span=EXCLUDE_SPAN, picker="blur",
                          max_blur_px=args.max_blur_px if args.max_blur_px > 0 else None,
                          overwrite=args.overwrite)
    print(json.dumps(report["selection"], indent=1))
    fill_cache(argparse.Namespace(scan=str(out)))
    if args.no_holdout:
        return 0
    return check(argparse.Namespace(scan=str(out), json=str(out / "sharp_check.json")))


def check(args) -> int:
    """No eval frame, nor one within 0.2 s of one, in the scan; blur and coverage vs v2."""
    scan = Path(args.scan).expanduser()
    rows, times, pose = _scan_rows(scan)
    v2_rows, v2_times, v2_pose = _scan_rows(V2_SCAN)
    st = recording_state()
    t_of = {int(r): float(t) for r, t in zip(st["rows"], st["times"])}
    out = {"scan": str(scan), "frames": len(rows)}
    for name, path in (("sharp", EVAL_SHARP), ("random", EVAL_RANDOM)):
        ev = _rows(path)
        named = sorted(set(ev) & set(int(r) for r in rows))
        t_eval = np.array([t_of[r] for r in ev])
        near = np.abs(times[:, None] - t_eval[None]).min(1)
        out[f"eval_{name}"] = {"rows": len(ev), "in_scan": named,
                               "nearest_training_frame_s": round(float(near.min()), 3),
                               "within_0_2s": int((near <= EXCLUDE_SPAN).sum())}
    pos = {int(r): i for i, r in enumerate(st["rows"])}
    for label, rr in (("scan", rows), ("v2", v2_rows)):
        b = st["blur"][[pos[int(r)] for r in rr]]
        out[f"blur_px_{label}"] = {"median": round(float(np.median(b)), 2),
                                   "p90": round(float(np.percentile(b, 90)), 2),
                                   "max": round(float(b.max()), 2),
                                   "frac_gt_3px": round(float(np.mean(b > 3)), 3),
                                   "frac_gt_4px": round(float(np.mean(b > 4)), 3)}
    out["time_gaps_scan"], out["time_gaps_v2"] = _gaps(times), _gaps(v2_times)
    out["scan_covers_v2"] = coverage(v2_pose, pose)
    out["v2_covers_scan"] = coverage(pose, v2_pose)
    out["shared_rows_with_v2"] = len(set(rows.tolist()) & set(v2_rows.tolist()))
    ok = all(not out[f"eval_{k}"]["in_scan"] and out[f"eval_{k}"]["within_0_2s"] == 0
             for k in ("sharp", "random"))
    out["no_eval_leak"] = ok
    text = json.dumps(out, indent=1)
    print(text)
    if getattr(args, "json", None):
        Path(args.json).write_text(text + "\n")
    return 0 if ok else 1


REKEY_MIN_PSNR = 60.0      # dB: the same video frame decoded again (JPEG re-encode noise only)


def _psnr(a: Path, b: Path) -> float:
    from PIL import Image

    with Image.open(a) as ia, Image.open(b) as ib:
        x = np.asarray(ia.convert("RGB"), np.float64)
        y = np.asarray(ib.convert("RGB"), np.float64)
    if x.shape != y.shape:
        return 0.0
    mse = float(np.mean((x - y) ** 2))
    return 99.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def fill_cache(args) -> int:
    """Reuse PromptDA maps another import of this recording made for the same odometry row:
    copied as they are when their key matches (same LiDAR PNG bytes, same photo size), else
    re-keyed when the LiDAR PNG is byte-identical and the photo is the same video frame decoded
    again (PSNR >= REKEY_MIN_PSNR: ffmpeg's decode differs by a few LSBs between imports, which
    changes the JPEG's size and so the key, not the depth). Lists the frames still missing."""
    from litereality_agent.models.splat import promptda, rgbd

    scan = Path(args.scan).expanduser()
    frames = rgbd.load_frames(scan)
    by_row: dict[int, list[tuple[Path, Path, Path]]] = {}
    for name in CACHE_SCANS:
        other = SCANS / name
        for meta in sorted(other.glob("frame_*.json")):
            j = json.loads(meta.read_text())
            p = other / promptda.DENSE_DIR / f"{meta.stem}.png"
            if p.is_file():
                n = meta.stem[len("frame_"):]
                by_row.setdefault(int(j["stray"]["row"]), []).append(
                    (p, other / f"depth_{n}.png", other / f"{meta.stem}.jpg"))
    copied, rekeyed, missing, had, psnrs = 0, 0, [], 0, []
    for f in frames:
        if promptda.is_cached(f, 960):
            had += 1
            continue
        row = int(json.loads(f.image.with_suffix(".json").read_text())["stray"]["row"])
        dest = promptda.dense_path(f)
        done = False
        for src, lidar, photo in by_row.get(row, []):
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
            if promptda.is_cached(f, 960):
                copied += 1
                done = True
                break
            dest.unlink()
        if not done:
            for src, lidar, photo in by_row.get(row, []):
                if not (lidar.is_file() and lidar.read_bytes() == f.depth.read_bytes()):
                    continue
                q = _psnr(photo, f.image)
                if q < REKEY_MIN_PSNR:
                    continue
                promptda.save_dense(f, promptda.decode_depth(src.read_bytes()))
                if promptda.is_cached(f, 960):
                    rekeyed += 1
                    psnrs.append(q)
                    done = True
                    break
        if not done:
            missing.append(f.index)
    report = {"frames": len(frames), "already": had, "copied": copied, "rekeyed": rekeyed,
              "rekeyed_photo_psnr_min": round(min(psnrs), 1) if psnrs else None,
              "missing": missing}
    (scan / "depth_cache_fill.json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"dense depth cache: {had} already, {copied} copied, {rekeyed} re-keyed (photo PSNR "
          f">= {report['rekeyed_photo_psnr_min']} dB), {len(missing)} missing")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    s = sub.add_parser("import")
    s.add_argument("--out", default=str(SCANS / "quality" / "stray_atrium_sharp"))
    s.add_argument("--frames", type=int, default=2000, help="picker windows (target)")
    s.add_argument("--max-blur-px", type=float, default=4.0, help="0 = no cap")
    s.add_argument("--overwrite", action="store_true")
    s.add_argument("--no-holdout", action="store_true",
                   help="keep the eval frames too (a served room, not a scored one)")
    for name in ("check", "fill-cache"):
        s = sub.add_parser(name)
        s.add_argument("scan")
        if name == "check":
            s.add_argument("--json", default=None)
    a = p.parse_args(argv)
    return {"plan": plan, "import": do_import, "check": check,
            "fill-cache": fill_cache}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
