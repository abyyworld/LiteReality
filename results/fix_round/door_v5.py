"""(b) In view 5 (door swung ~78 deg, seen from its far side) which splats draw the pink/purple
and green blotches: the CPU blend's pixels in the blotch regions whose colour is off wood, their
top splats' part (backing sheet / door front) and colour.

    uv run --frozen python results/fix_round/door_v5.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402
import contrib as R  # noqa: E402
import diagnose as D  # noqa: E402


def main():
    v = "5"
    d = D.load(v)
    k, size = D.work(v)
    pose, f, cx, cy, door = D.cam(v, k)
    s, labels, names, _p, seen, _ = D.served("live", door)
    syn = R.synthetic(s.scales)
    rois = json.loads(D.ROIS_FILE.read_text())[v]
    rgb = d["rgb"]
    out = {}
    for name in ("door_purple_pink", "door_green_top", "door_face"):
        x0, y0, x1, y1 = rois[name]
        sl = (slice(int(y0 * k), int(y1 * k)), slice(int(x0 * k), int(x1 * k)))
        px = rgb[sl].reshape(-1, 3)
        top, tw = d["top"][sl].reshape(-1, 12), d["topw"][sl].reshape(-1, 12)
        r, g, b = px.T
        if name == "door_green_top":
            off = (g > r - 0.02) & (g > b + 0.05)
        else:
            off = (b > g + 0.0) & (r > 0.25)
        res = {"pixels": int(len(px)), "off_hue_pixels": int(off.sum())}
        for tag, m in (("off_hue", off), ("wood", ~off)):
            ids, ww = top[m].ravel(), tw[m].ravel()
            ok = ids >= 0
            ids, ww = ids[ok], ww[ok]
            tot = ww.sum()
            back = syn[ids]
            col = s.colors[ids].astype(np.float64)
            res[tag] = {
                "median_pixel_rgb255": (np.median(px[m], 0) * 255).round().tolist() if m.any() else None,
                "backing_weight_share": round(float(ww[back].sum() / tot), 3) if tot else None,
                "front_weight_share": round(float(ww[~back].sum() / tot), 3) if tot else None,
                "backing_colour_rgb255_wmean": (np.average(col[back], 0, ww[back]) * 255).round().tolist() if back.any() else None,
                "front_colour_rgb255_wmean": (np.average(col[~back], 0, ww[~back]) * 255).round().tolist() if (~back).any() else None,
                "front_opacity_wmedian": round(float(np.median(s.opacities[ids[~back]])), 3) if (~back).any() else None,
            }
        out[name] = res
    (C.OUT / "door_v5.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__" and "pink" not in sys.argv:
    main()


def pink_splats():
    """The opaque pink splats behind view 5's off-hue pixels, traced back to their trained splat
    (door_sh.npz): trained DC, baked, what the photos were shown (DC + SH1), photo pixels."""
    v = "5"
    d = D.load(v)
    k, size = D.work(v)
    pose, f, cx, cy, door = D.cam(v, k)
    s, labels, names, _p, seen, _ = D.served("live", door)
    rois = json.loads(D.ROIS_FILE.read_text())[v]
    x0, y0, x1, y1 = rois["door_purple_pink"]
    sl = (slice(int(y0 * k), int(y1 * k)), slice(int(x0 * k), int(x1 * k)))
    px = d["rgb"][sl].reshape(-1, 3)
    top, tw = d["top"][sl].reshape(-1, 12), d["topw"][sl].reshape(-1, 12)
    off = (px[:, 2] > px[:, 1]) & (px[:, 0] > 0.25)
    ids, ww = top[off].ravel(), tw[off].ravel()
    keep = ids >= 0
    wsum = np.bincount(ids[keep], ww[keep], minlength=len(s))
    door_k = names.index(C.DOOR)
    start = int(np.nonzero(labels == door_k)[0][0])
    z = np.load(D.CACHE / "door_sh.npz")
    pos_in = {int(i): j for j, i in enumerate(z["door_index"])}
    heavy = np.argsort(-wsum)[:15]
    rows = []
    for i in heavy:
        if wsum[i] <= 0:
            break
        j = pos_in.get(int(i) - start)
        row = {"weight": round(float(wsum[i]), 3), "part": names[labels[i]],
               "opacity": round(float(s.opacities[i]), 3),
               "served_rgb255": (s.colors[i] * 255).round().tolist()}
        if j is not None:
            row.update({"trained_dc_rgb255": (np.clip(z["dc"][j], 0, 1) * 255).round().tolist(),
                        "photos_shown_rgb255": (np.nan_to_num(z["seen"][j]) * 255).round().tolist(),
                        "photo_pixels_rgb255": (np.nan_to_num(z["photo"][j]) * 255).round().tolist(),
                        "photos_seeing": int(z["nseen"][j]),
                        "sh1_swing_255": round(float(z["swing"][j] * 255), 1)})
        rows.append(row)
    rep = json.loads((C.OUT / "door_v5.json").read_text())
    rep["pink_pixels_top_splats"] = rows
    (C.OUT / "door_v5.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rows, indent=1))


if __name__ == "__main__" and "pink" in sys.argv:
    pink_splats()
