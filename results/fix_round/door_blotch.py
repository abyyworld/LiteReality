"""(b) follow-up: the door's off-wood blotches (pink/purple: blue over green; green: green over
red), splat by splat, from door_sh.npz (door_sh.py). For each blotch class: how many splats and
how much opacity, whether the trained DC alone already has the blotch's hue, how much of the
baked colour's departure from wood the SH bake added, what the training photos show there, how
many photos see them, their shape; and whether they cluster (the blotches the user saw) or are
scattered speckle.

    uv run --frozen python results/fix_round/door_blotch.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402

CACHE = Path.home() / "LiteReality-scans/fix_round"


def classes(c):
    r, g, b = c[:, 0], c[:, 1], c[:, 2]
    return {"pink_purple": (b > g + 0.03) & (r > 0.25),
            "green": (g > r + 0.03) & (g > b + 0.03),
            "wood": (r > g + 0.03) & (g > b + 0.03)}


def main():
    z = np.load(CACHE / "door_sh.npz")
    m = C.spz()
    meta = json.loads((C.LIVE / "splat.json").read_text())
    _, _, _, poses = C.served(C.LIVE)
    local = m.decode((C.LIVE / meta["bodies"][C.DOOR]).read_bytes())
    Rb, tb = poses[C.DOOR]
    door = local.transformed(Rb, tb)
    raw = m.decode((C.LIVE / "raw.spz.bin").read_bytes())
    di, ri = z["door_index"], z["raw_index"]
    dc, baked, photo, nseen = z["dc"], z["baked"], z["photo"], z["nseen"]
    op = door.opacities[di].astype(np.float64)
    sc = np.sort(np.abs(raw.scales[ri].astype(np.float64)), 1)
    ratio = sc[:, 2] / np.maximum(sc[:, 1], 1e-9)
    shpart = baked - np.clip(dc, 0, 1)                    # what the SH bake added
    wood = np.median(baked[classes(baked)["wood"]], 0)
    out = {"door_front_splats_matched": int(len(di)), "wood_median_baked": wood.round(3).tolist(),
           "sh_bake_shift_norm_median": round(float(np.median(np.linalg.norm(shpart, axis=1))), 4)}
    cb, cd, cp = classes(baked), classes(np.clip(dc, 0, 1)), classes(np.nan_to_num(photo))
    pos = door.positions[di].astype(np.float64)
    # depth across the leaf (local frame, thin axis), + toward the room's side, 0 = the face
    # (opacity-weighted median, as flatten_plate puts it)
    lp = local.positions[di].astype(np.float64)
    t = int(np.argmin(np.ptp(lp, 0)))
    off = lp[:, t]
    o = np.argsort(off)
    cw = np.cumsum(op[o])
    mid = off[o][np.searchsorted(cw, cw[-1] / 2)]
    # measured from the backing sheet (split._backing, exactly DOOR_BACKING = 12 mm behind the
    # face flatten_plate used): + toward the room, 0 = that face
    import contrib as R
    syn = R.synthetic(local.scales)
    bo = float(np.median(local.positions[syn][:, t]))
    side = 1.0 if mid >= bo else -1.0
    depth_mm = side * (off - bo) * 1000 - 12.0
    out["backing_offset_mm_in_body_frame"] = round(bo * 1000, 2)
    out["face_depth_mm_all_q10_50_90"] = np.percentile(depth_mm, [10, 50, 90]).round(2).tolist()
    for name in ("pink_purple", "green"):
        sel = cb[name]
        n = int(sel.sum())
        if not n:
            continue
        dep = np.linalg.norm(baked[sel] - wood, axis=1)
        dep_dc = np.linalg.norm(np.clip(dc[sel], 0, 1) - wood, axis=1)
        # cluster: share of these splats whose 8 nearest door splats (any colour) hold >= 4 of
        # the same class -- a patch, not speckle
        from scipy.spatial import cKDTree
        tree = cKDTree(pos)
        _, nb = tree.query(pos[sel], k=9)
        same = cb[name][nb[:, 1:]].sum(1)
        out[name] = {
            "splats": n, "share_of_door_splats": round(n / len(di), 4),
            "opacity_weighted_share": round(float(op[sel].sum() / op.sum()), 4),
            "same_hue_in_trained_dc": round(float(cd[name][sel].mean()), 4),
            "same_hue_in_photos_there": round(float(cp[name][sel].mean()), 4),
            "photos_there_wood": round(float(cp["wood"][sel].mean()), 4),
            "departure_from_wood_baked_median": round(float(np.median(dep)), 3),
            "departure_from_wood_dc_median": round(float(np.median(dep_dc)), 3),
            "sh_bake_share_of_departure_median": round(float(np.median(
                np.clip(1 - dep_dc / np.maximum(dep, 1e-6), -1, 1))), 3),
            "median_rgb255": {"baked": (np.median(baked[sel], 0) * 255).round().tolist(),
                              "dc": (np.median(np.clip(dc[sel], 0, 1), 0) * 255).round().tolist(),
                              "photo": (np.nanmedian(photo[sel], 0) * 255).round().tolist()},
            "photos_seeing_q10_50_90": np.percentile(nseen[sel], [10, 50, 90]).round().tolist(),
            "opacity_q10_50_90": np.percentile(op[sel], [10, 50, 90]).round(3).tolist(),
            "aniso_q50_q90": np.percentile(ratio[sel], [50, 90]).round(2).tolist(),
            "long_axis_cm_q50_q90": (np.percentile(sc[sel, 2], [50, 90]) * 100 * 3).round(2).tolist(),
            "in_a_patch_share": round(float((same >= 4).mean()), 4),
            "face_depth_mm_q10_50_90": np.percentile(depth_mm[sel], [10, 50, 90]).round(2).tolist(),
            "share_in_front_of_face_gt_2mm": round(float((depth_mm[sel] > 2).mean()), 4),
        }
    # whole door for reference
    out["all_front"] = {"share_in_front_of_face_gt_2mm": round(float((depth_mm > 2).mean()), 4),
                        "opacity_q10_50_90": np.percentile(op, [10, 50, 90]).round(3).tolist(),
                        "photos_seeing_q10_50_90": np.percentile(nseen, [10, 50, 90]).round().tolist(),
                        "aniso_q50_q90": np.percentile(ratio, [50, 90]).round(2).tolist(),
                        "photos_wood_share": round(float(cp["wood"].mean()), 4),
                        "baked_wood_share": round(float(cb["wood"].mean()), 4)}
    (C.OUT / "door_blotch.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
