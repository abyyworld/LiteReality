"""Cubicle evaluation extras, on top of eval_rooms.py (free, local):

    ENV="uv run --frozen --with playwright --with lpips==0.1.4 --with matplotlib"
    $ENV python scripts/cubicle/eval_extras.py stats    # splat shape stats, cubicle vs atrium
    $ENV python scripts/cubicle/eval_extras.py render   # tour + held-out with alpha; needles red
    $ENV python scripts/cubicle/eval_extras.py sheets   # tour.jpg, heldout_sheet.jpg, artifacts/

`stats`: per room, the fraction of splats whose largest sigma over the middle one (max/mid) is
above 8 / 12 / 20 / 50, for all splats, for splats with opacity >= 0.2, and as a share of
opacity x major sigma (how much streak length they paint); size and opacity percentiles; where
the cubicle's needles (max/mid > 20) sit. Rooms: the cubicle (run/cubicle/ours), the atrium as
served (run/atrium_stray_q/v2_door_fix) and the atrium trained with the cubicle's recipe
(pose_opt, SH 3: run/atrium_stray_q/q_pose_opt_sh3).

`render` (one hold of the Mac GPU lock): the 6 tour cameras and the 23 held-out photos' cameras,
RGBA (coverage = alpha, holes = low alpha); the tour again with every needle (max/mid > 20) painted
red, and again with every splat with max/mid > 8 painted red (colour only: same geometry and
opacity), so the redness that appears is where those splats are visible in the render.
Renders go to ~/LiteReality-scans/cubicle_eval/ours/extras/.

`sheets`: results/cubicle/tour.jpg, heldout_sheet.jpg (photo | render, 6 held-out views spread
over the psnr_cc ranking), artifacts/*.jpg (crops of each artifact type, needle crops beside the
needles-red render) and extras.json (coverage, needle pixel shares, determinism vs the earlier tour).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_rooms as E  # noqa: E402

REPO = E.REPO
OUT = E.OUT
X = E.WORK / "ours" / "extras"
RAW = E.RUNS / "ours" / "raw.spz.bin"
ROOMS = {
    "cubicle (ours, pose_opt, SH3, 10k)": RAW,
    "atrium served (v2_door_fix)": REPO / "run/atrium_stray_q/v2_door_fix/raw.spz.bin",
    "atrium pose_opt SH3 (q_pose_opt_sh3)": REPO / "run/atrium_stray_q/q_pose_opt_sh3/raw.spz.bin",
}
RATIOS = (8, 12, 20, 50)
NEEDLE = 20.0
# the cubicle's interior (eval_rooms TOUR notes): walls x -1.35..2.10, y -1.50..0.80, floor z 0
INTERIOR = (np.array([-1.35, -1.50, 0.0]), np.array([2.10, 0.80, 2.70]))


def _spz():
    from litereality_agent.models.splat import spz
    return spz


def shape(s):
    sc = np.sort(s.scales, 1)
    minor, mid, major = sc[:, 0], sc[:, 1], sc[:, 2]
    return minor, mid, major, major / np.maximum(mid, 1e-12)


# ── stats ──────────────────────────────────────────────────────────────────────────────────────


def room_stats(path: Path, where: bool) -> dict:
    s = _spz().decode(path.read_bytes())
    minor, mid, major, r = shape(s)
    op = s.opacities.astype(np.float64)
    vis = op >= 0.2
    streak = op * major
    pct = lambda x, q: round(float(np.percentile(x, q)), 2)  # noqa: E731
    out = {"file": str(path.relative_to(REPO)), "splats": len(s), "sh_degree": s.sh_degree,
           "max_over_mid": {"p50": pct(r, 50), "p90": pct(r, 90), "p99": pct(r, 99)},
           "max_over_min_p50": pct(major / np.maximum(minor, 1e-12), 50),
           "frac_max_over_mid_gt": {str(t): round(float(np.mean(r > t)), 4) for t in RATIOS},
           "frac_max_over_mid_gt_opacity_ge_0.2": {str(t): round(float(np.mean(r[vis] > t)), 4)
                                                   for t in RATIOS},
           "streak_share_max_over_mid_gt": {str(t): round(float(streak[r > t].sum() / streak.sum()), 4)
                                            for t in RATIOS},
           "opacity_ge_0.2": round(float(vis.mean()), 4),
           "major_sigma_mm": {q: pct(major * 1000, int(q[1:])) for q in ("p10", "p50", "p90", "p99")},
           "frac_major_gt_10cm": round(float(np.mean(major > 0.10)), 4),
           "opacity": {"p10": pct(op, 10), "p50": pct(op, 50), "frac_lt_0.05": round(float(np.mean(op < 0.05)), 4)}}
    n = r > NEEDLE
    out["needles_gt20"] = {"count": int(n.sum()),
                           "major_sigma_mm": {"p50": pct(major[n] * 1000, 50), "p90": pct(major[n] * 1000, 90)},
                           "length_6sigma_cm_p50": round(float(np.median(major[n]) * 6 * 100), 1),
                           "opacity_p50": pct(op[n], 50), "frac_opacity_ge_0.2": round(float(vis[n].mean()), 4)}
    if where:
        p = s.positions[n].astype(np.float64)
        lo, hi = INTERIOR
        inside = np.all((p >= lo - 0.05) & (p <= hi + 0.05), 1)
        z = p[:, 2]
        allz = s.positions[:, 2]
        bands = {"floor z<0.10": (-9, 0.10), "low 0.10-0.90": (0.10, 0.90),
                 "mid 0.90-2.10": (0.90, 2.10), "high >2.10": (2.10, 99)}
        out["needles_gt20"]["where"] = {
            "outside_room_box_(windows/walls)": round(float(np.mean(~inside)), 4),
            **{k: round(float(np.mean(inside & (z >= a) & (z < b))), 4) for k, (a, b) in bands.items()}}
        out["needles_gt20"]["needle_rate_by_band"] = {
            k: round(float(np.mean(r[(allz >= a) & (allz < b)] > NEEDLE)), 4) for k, (a, b) in bands.items()}
        # direction of the needles: vertical / horizontal share of the major axis
        q = s.rotations[n]
        R = _spz().quat_to_matrices(q)
        ax = np.argmax(s.scales[n], 1)
        d = R[np.arange(len(ax)), :, ax]
        out["needles_gt20"]["axis_abs_z_p50"] = round(float(np.median(np.abs(d[:, 2]))), 3)
        out["needles_gt20"]["frac_near_horizontal_|z|<0.3"] = round(float(np.mean(np.abs(d[:, 2]) < 0.3)), 4)
    return out


def cmd_stats():
    doc = {"rule": "max/mid = largest sigma / middle sigma of each splat; streak share = share of "
                   "sum(opacity x major sigma) carried by splats over the ratio",
           "rooms": {}}
    for name, path in ROOMS.items():
        if not path.exists():
            doc["rooms"][name] = {"missing": str(path)}
            continue
        doc["rooms"][name] = room_stats(path, where=path == RAW)
        print(name, json.dumps(doc["rooms"][name]["frac_max_over_mid_gt"]), flush=True)
    (OUT / "splat_shape_stats.json").write_text(json.dumps(doc, indent=1))
    print("wrote", OUT / "splat_shape_stats.json")


# ── render ─────────────────────────────────────────────────────────────────────────────────────


def painted(threshold: float) -> bytes:
    spz = _spz()
    s = spz.decode(RAW.read_bytes())
    r = shape(s)[3]
    m = r > threshold
    s.colors = s.colors.copy()
    s.colors[m] = (1.0, 0.0, 0.0)
    if s.sh is not None:
        s.sh = s.sh.copy()
        s.sh[m] = 0.0
    print(f"  painted {int(m.sum())} splats with max/mid > {threshold}", flush=True)
    return spz.encode(s, antialiased=True)


def cmd_render():
    X.mkdir(parents=True, exist_ok=True)
    A = E.load_arm("ours")
    hv = E.views(A, E.held_out(A))
    tv = [E.tour_view(k, p) for k, p in E.tour_poses().items()]
    raw = RAW.read_bytes()
    jobs = [("tour_rgba", raw, tv, E.TOUR_SIZE), ("tour_red20", painted(NEEDLE), tv, E.TOUR_SIZE),
            ("tour_red8", painted(8.0), tv, E.TOUR_SIZE), ("heldout_rgba", raw, hv, tuple(hv[0].full))]
    names = {"tour": list(E.TOUR), "heldout": [v.image.stem for v in hv]}
    todo = [j for j in jobs if not (X / j[0] / "done").exists()]
    if not todo:
        print("all renders exist")
        return
    with E.gpu_lock():
        rend = E.splat_renderer()
        for tag, data, vs, size in todo:
            d = X / tag
            d.mkdir(parents=True, exist_ok=True)
            rgba = E.render_splat(data, vs, size, renderer=rend)
            for nm, im in zip(names[tag.split("_")[0]], rgba, strict=True):
                Image.fromarray(np.asarray(im, np.uint8)).save(d / f"{nm}.png")
            (d / "done").write_text("ok")
            print("  rendered", tag, flush=True)


# ── sheets ─────────────────────────────────────────────────────────────────────────────────────


def _font(n):
    from litereality_agent.fonts import font
    return font(n)


def label(img: Image.Image, text: str, size=18, xy=(6, 4)) -> Image.Image:
    d = ImageDraw.Draw(img)
    f = _font(size)
    box = d.textbbox(xy, text, font=f)
    d.rectangle((box[0] - 4, box[1] - 3, box[2] + 4, box[3] + 3), fill=(0, 0, 0))
    d.text(xy, text, fill=(255, 255, 255), font=f)
    return img


def comp(path: Path):
    fd = E._fd()
    with Image.open(path) as p:
        a = np.asarray(p.convert("RGBA"))
    return fd.composite(a, (a.shape[1], a.shape[0]))


# crops on the 1440 x 1080 tour renders: (type, camera, (x0, y0, x1, y1), what)
CROPS = [
    ("needles", "corner_window", (700, 820, 1060, 1080), "dark hair-like needles on the carpet by the door"),
    ("needles", "window_wall", (760, 60, 1340, 340), "light scratches across the dark blinds"),
    ("needles", "corner_window", (680, 90, 1040, 260), "dark spikes off the door-closer and frame head"),
    ("needles", "window_wall", (560, 780, 1000, 1040), "green / purple fibres in the clothes pile"),
    ("blotches", "corner_window", (1000, 0, 1440, 720), "grey-brown smear on the white wall right of the door"),
    ("blotches", "door", (1180, 520, 1440, 820), "dark grey spot on the white wall"),
    ("holes", "door", (240, 840, 900, 1080), "carpet in front of the door is see-through: reads light grey (it is dark navy)"),
    ("holes", "door", (1020, 120, 1440, 900), "wall right of the door see-through (the light background hides it)"),
    ("holes", "corner_window", (480, 780, 1060, 1080), "carpet by the door see-through, under the needles"),
    ("holes", "corner_right_door", (960, 800, 1400, 1080), "carpet by the door see-through, mottled"),
    ("floaters", "corner_door", (470, 590, 900, 1010), "ghost chair: the desk shows through a half-transparent chair"),
    ("floaters", "corner_right_door", (250, 640, 960, 1080), "ghost chairs and bag smeared over the floor"),
    ("floaters", "door", (0, 900, 260, 1080), "blue blob near the camera (a chair seat seen from 0.3 m)"),
    ("floaters", "corner_window", (0, 680, 560, 1080), "dark mass with needles in front of the desk"),
]


def cmd_sheets():
    fd = E._fd()
    S = E._S()
    A = E.load_arm("ours")
    out_extra = {}
    # ── tour.jpg (from the fresh RGBA renders), 2 columns x 3 rows ──
    tw, th = 720, 540
    tiles = []
    cov = {}
    det = {}
    red = {}
    for k in E.TOUR:
        rgb, c = comp(X / "tour_rgba" / f"{k}.png")
        cov[k] = {"mean": round(float(c.mean()), 4), "frac_lt_0.95": round(float(np.mean(c < 0.95)), 4),
                  "frac_lt_0.5": round(float(np.mean(c < 0.5)), 4)}
        old = E.WORK / "ours" / "tour" / f"{k}.jpg"
        if old.exists():
            with Image.open(old) as p:
                o = np.asarray(p.convert("RGB"), np.float64) / 255
            det[k] = round(float(np.abs(o - rgb).mean() * 255), 2)
        base = rgb
        for t in ("20", "8"):
            pr, _ = comp(X / f"tour_red{t}" / f"{k}.png")
            redness = lambda a: a[..., 0] - a[..., 1:].max(-1)  # noqa: E731
            m = (redness(pr) - redness(base)) > 0.15
            red.setdefault(k, {})[f"max_over_mid_gt_{t}"] = round(float(m.mean()), 4)
        im = S._to_img(rgb).resize((tw, th), Image.Resampling.BOX)
        tiles.append(label(im, f"{k}: {E.TOUR[k]['what']}", 15))
    sheet = Image.new("RGB", (2 * tw, 3 * th + 30), (20, 20, 20))
    label(sheet, "cubicle (ours, raw.spz.bin, 767k splats): 6 off-walk tour cameras, room-call Spark renderer, 71 deg", 16)
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % 2) * tw, 30 + (i // 2) * th))
    sheet.save(OUT / "tour.jpg", quality=88)
    out_extra["tour_coverage"] = cov
    out_extra["tour_vs_earlier_render_mean_abs_diff_0_255"] = det
    out_extra["tour_pixels_reddened"] = red
    # ── heldout_sheet.jpg ──
    doc = json.loads((OUT / "ours_scores.json").read_text())
    rows = {r["image"]: r for r in doc["rows"]}
    vs = {v.image.name: v for v in E.views(A, E.held_out(A))}
    order = sorted(rows, key=lambda n: -rows[n]["psnr_cc"])
    ranks = [0, 4, 9, 13, 18, 22]
    pw, ph = 360, 480
    hs = Image.new("RGB", (4 * pw, 30 + 3 * (ph + 26)), (20, 20, 20))
    label(hs, "cubicle held-out photos (left) | room-call render from the same camera (right); "
              "6 of 23, spread over the psnr_cc ranking", 16)
    hcov = {}
    for j, rk in enumerate(ranks):
        n = order[rk]
        r = rows[n]
        v = vs[n]
        photo = fd.load_photo(v.image, tuple(v.full))
        rgb, c = comp(X / "heldout_rgba" / f"{Path(n).stem}.png")
        x0, y0 = (j % 2) * 2 * pw, 30 + (j // 2) * (ph + 26)
        hs.paste(S._to_img(photo).resize((pw, ph), Image.Resampling.BOX), (x0, y0))
        hs.paste(S._to_img(rgb).resize((pw, ph), Image.Resampling.BOX), (x0 + pw, y0))
        d = ImageDraw.Draw(hs)
        d.text((x0 + 4, y0 + ph + 3),
               f"#{rk + 1}/23 {Path(n).stem[-6:]}: PSNR {r['psnr']:.1f}, cc {r['psnr_cc']:.1f}, "
               f"SSIM {r['ssim']:.2f}, LPIPS {r['lpips']:.2f}, sharp {r['hf_ratio']:.2f}",
               fill=(255, 235, 0), font=_font(14))
    for n in rows:
        _, c = comp(X / "heldout_rgba" / f"{Path(n).stem}.png")
        hcov[n] = {"mean": round(float(c.mean()), 4), "frac_lt_0.5": round(float(np.mean(c < 0.5)), 4)}
    hs.save(OUT / "heldout_sheet.jpg", quality=88)
    out_extra["heldout_sheet"] = [order[k] for k in ranks]
    out_extra["heldout_coverage"] = hcov
    # where held-out coverage is lost: a sheet of the worst 4 coverage maps
    worst = sorted(hcov, key=lambda n: hcov[n]["mean"])[:4]
    cw, ch = 270, 360
    cs = Image.new("RGB", (4 * cw, 2 * ch + 30), (20, 20, 20))
    label(cs, "held-out views with the least coverage: render (top), alpha (bottom, black = hole)", 15)
    for j, n in enumerate(worst):
        rgb, c = comp(X / "heldout_rgba" / f"{Path(n).stem}.png")
        cs.paste(S._to_img(rgb).resize((cw, ch), Image.Resampling.BOX), (j * cw, 30))
        cs.paste(Image.fromarray((np.clip(c, 0, 1) * 255).astype(np.uint8)).convert("RGB")
                 .resize((cw, ch), Image.Resampling.BOX), (j * cw, 30 + ch))
        label(cs, f"{Path(n).stem[-6:]} cov {hcov[n]['mean']:.3f}", 13, (j * cw + 6, 34))
    adir = OUT / "artifacts"
    adir.mkdir(parents=True, exist_ok=True)
    cs.save(adir / "holes_heldout_coverage.jpg", quality=88)
    # ── artifact crops ──
    crops = []
    counts: dict[str, int] = {}
    for typ, cam, box, what in CROPS:
        counts[typ] = counts.get(typ, 0) + 1
        rgb, _ = comp(X / "tour_rgba" / f"{cam}.png")
        im = S._to_img(rgb).crop(box)
        parts = [im]
        if typ == "needles":
            pr, _ = comp(X / "tour_red20" / f"{cam}.png")
            parts.append(S._to_img(pr).crop(box))
        if typ == "holes":
            pm, _ = fd.composite(np.asarray(Image.open(X / "tour_rgba" / f"{cam}.png").convert("RGBA")),
                                 E.TOUR_SIZE, background=(255, 0, 255))
            parts.append(S._to_img(pm).crop(box))
        w = sum(p.width for p in parts)
        c = Image.new("RGB", (w, im.height), (0, 0, 0))
        x = 0
        for p in parts:
            c.paste(p, (x, 0))
            x += p.width
        scale = max(1.0, 520 / c.height)
        if scale > 1:
            c = c.resize((round(c.width * scale), round(c.height * scale)), Image.Resampling.LANCZOS)
        name = f"{typ}_{counts[typ]}_{cam}.jpg"
        extra = {"needles": "  | right: max/mid>20 painted red", "holes": "  | right: over magenta"}
        label(c, f"{typ}: {what}" + extra.get(typ, ""), 15)
        c.save(adir / name, quality=90)
        crops.append({"file": f"artifacts/{name}", "type": typ, "camera": cam, "box_xyxy": box, "what": what})
    # contact sheet of all crops
    thumbs = []
    for cr in crops:
        with Image.open(OUT / cr["file"]) as p:
            t = p.convert("RGB")
        t = t.resize((round(t.width * 300 / t.height), 300), Image.Resampling.BOX)
        thumbs.append(t)
    W = 1800
    rows_, cur, cw_ = [], [], 0
    for t in thumbs:
        if cw_ + t.width > W and cur:
            rows_.append(cur)
            cur, cw_ = [], 0
        cur.append(t)
        cw_ += t.width
    rows_.append(cur)
    cs = Image.new("RGB", (W, 300 * len(rows_)), (20, 20, 20))
    for i, rr in enumerate(rows_):
        x = 0
        for t in rr:
            cs.paste(t, (x, i * 300))
            x += t.width
    cs.save(adir / "all_artifacts.jpg", quality=85)
    # needle overlay of the whole tour (red = where max/mid > 20 splats show)
    tiles = []
    for k in E.TOUR:
        pr, _ = comp(X / "tour_red20" / f"{k}.png")
        tiles.append(label(S._to_img(pr).resize((tw, th), Image.Resampling.BOX),
                           f"{k}: needles (max/mid > 20) painted red, "
                           f"{red[k]['max_over_mid_gt_20'] * 100:.1f}% of pixels", 15))
    sh = Image.new("RGB", (2 * tw, 3 * th), (20, 20, 20))
    for i, t in enumerate(tiles):
        sh.paste(t, ((i % 2) * tw, (i // 2) * th))
    sh.save(adir / "needles_tour_red.jpg", quality=86)
    out_extra["crops"] = crops
    (OUT / "extras.json").write_text(json.dumps(out_extra, indent=1))
    print(json.dumps({k: out_extra[k] for k in ("tour_coverage", "tour_pixels_reddened",
                                                "tour_vs_earlier_render_mean_abs_diff_0_255")}, indent=1))


def cmd_bgtest():
    """The held-out RGBA renders composited over black (the trainer's background: gsplat's
    random_bkgd is off) vs the room call's light background: does the see-through carpet cost
    the score only in the room call?"""
    fd, S = E._fd(), E._S()
    A = E.load_arm("ours")
    lp = S.Lpips()
    rows = []
    for v in E.views(A, E.held_out(A)):
        size = tuple(v.full)
        real = fd.load_photo(v.image, size)
        a = np.asarray(Image.open(X / "heldout_rgba" / f"{v.image.stem}.png").convert("RGBA"))
        r = {"image": v.image.name}
        for name, bg in (("roomcall_bg", fd.BACKGROUND), ("black_bg", (0, 0, 0))):
            rgb, _ = fd.composite(a, size, background=bg)
            r[name] = {"psnr": round(fd.psnr(real, rgb), 3),
                       "psnr_cc": round(fd.psnr(real, S.colour_fit(rgb, real)), 3),
                       "ssim": round(float(fd.ssim_map(real, rgb).mean()), 4),
                       "lpips": round(float(lp(real, rgb)), 4)}
        rows.append(r)
    summ = {bg: {k: round(float(np.mean([r[bg][k] for r in rows])), 3)
                 for k in ("psnr", "psnr_cc", "ssim", "lpips")} for bg in ("roomcall_bg", "black_bg")}
    doc = {"what": cmd_bgtest.__doc__, "summary": summ, "rows": rows}
    (OUT / "background_test.json").write_text(json.dumps(doc, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"stats": cmd_stats, "render": cmd_render, "sheets": cmd_sheets, "bgtest": cmd_bgtest}[cmd]()
