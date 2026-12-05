"""(b) The door's blotches: DC or higher SH? The live door (`flatten_plate`) has no higher SH left:
each splat's colour was baked as DC + its SH averaged over a 35 deg cone about face-on from the
room's side. Here every live door splat is matched back to its trained splat in the snapshot the
door was cut from (same scales and opacity bytes, nearest in the door's plane), and its colour is
taken four ways: the trained DC alone; the baked colour served now; the colour each training photo
that sees it showed (DC + SH1 at that photo's direction, averaged over those photos); and the
photos' own pixels there. Saved to door_sh.json + door_sh.npz.

    uv run --frozen python results/fix_round/door_sh.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402
import contrib as R  # noqa: E402

CACHE = Path.home() / "LiteReality-scans/fix_round"


def main():
    from litereality_agent.models.splat.spz import sh_basis
    m = C.spz()
    meta = json.loads((C.LIVE / "splat.json").read_text())
    local = m.decode((C.LIVE / meta["bodies"][C.DOOR]).read_bytes())
    _, labels, names, poses = C.served(C.LIVE)
    Rb, tb = poses[C.DOOR]
    door = local.transformed(Rb, tb)                    # at rest, door shut: as photographed
    raw = m.decode((C.LIVE / "raw.spz.bin").read_bytes())
    fill = R.synthetic(door.scales)
    print(f"door body: {len(door)} splats, {fill.sum()} backing (synthetic), sh {door.sh is not None}")
    # candidates: raw splats near the door's box
    lo, hi = door.positions.min(0) - 0.25, door.positions.max(0) + 0.25
    near = np.nonzero(np.all((raw.positions >= lo) & (raw.positions <= hi), 1))[0]
    def key(s, i):
        q = np.round((np.log(np.abs(s.scales[i]).astype(np.float64)) + 10) * 16).astype(np.int64)
        o = np.round(s.opacities[i].astype(np.float64) * 255).astype(np.int64)
        return q[:, 0] * 256 ** 3 + q[:, 1] * 256 ** 2 + q[:, 2] * 256 + o
    rk = key(raw, near)
    front = np.nonzero(~fill)[0]
    dk = key(door, front)
    # the door's plane normal (the body's thin axis in room frame), to compare in-plane positions
    half_axes = np.ptp(local.positions[~fill], axis=0)
    t = int(np.argmin(half_axes))
    nrm = Rb[:, t]
    proj = np.eye(3) - np.outer(nrm, nrm)
    from collections import defaultdict
    by = defaultdict(list)
    for j, kk in enumerate(rk):
        by[int(kk)].append(near[j])
    match = np.full(len(front), -1)
    dist = np.full(len(front), np.inf)
    for j, kk in enumerate(dk):
        cand = by.get(int(kk))
        if not cand:
            continue
        cand = np.asarray(cand)
        d = np.linalg.norm((raw.positions[cand] - door.positions[front[j]]) @ proj, axis=1)
        b = int(np.argmin(d))
        match[j], dist[j] = cand[b], d[b]
    ok = (match >= 0) & (dist < 0.004)
    print(f"matched {ok.sum()} / {len(front)} front splats (in-plane < 4 mm); "
          f"median in-plane {np.median(dist[ok]) * 1000:.2f} mm; normal shift "
          f"{np.median(((door.positions[front[ok]] - raw.positions[match[ok]]) @ nrm)) * 1000:.1f} mm")
    fi, ri = front[ok], match[ok]
    dc = raw.colors[ri].astype(np.float64)
    baked = door.colors[fi].astype(np.float64)
    sh = raw.sh[ri].astype(np.float64)
    # colour seen by each training photo that sees the splat
    cams = R.training_cameras()
    pts = raw.positions[ri].astype(np.float64)
    seen_sum = np.zeros((len(ri), 3))
    photo_sum = np.zeros((len(ri), 3))
    nseen = np.zeros(len(ri))
    dirs_sum = np.zeros((len(ri), 3))
    for cam in cams:
        if not cam["trained"]:
            continue
        w2c = np.linalg.inv(cam["pose"])
        pc = pts @ w2c[:3, :3].T + w2c[:3, 3]
        Z = -pc[:, 2]
        K = cam["K"]
        with np.errstate(all="ignore"):
            u = K[0, 2] + K[0, 0] * pc[:, 0] / Z
            v = K[1, 2] - K[1, 1] * pc[:, 1] / Z
        inside = (Z > 0.05) & (u >= 0) & (u < 1920) & (v >= 0) & (v < 1440)
        if not inside.any():
            continue
        with Image.open(cam["depth"]) as im:
            dm = np.asarray(im, np.float64) / 1000.0
        iu = np.clip((u * 0.5).astype(int), 0, 959)
        iv = np.clip((v * 0.5).astype(int), 0, 719)
        d = np.where(inside, dm[iv, iu], 0)
        vis = inside & ((d <= 0) | (Z <= d * 1.04 + 0.05))
        if not vis.any():
            continue
        sel = np.nonzero(vis)[0]
        dvec = pts[sel] - cam["pose"][:3, 3]
        dvec /= np.linalg.norm(dvec, axis=1, keepdims=True)
        col = dc[sel] + np.einsum("nk,nkc->nc", sh_basis(dvec, 1), sh[sel])
        seen_sum[sel] += np.clip(col, 0, 1)
        dirs_sum[sel] += dvec
        nseen[sel] += 1
        photo = np.asarray(Image.open(C.SCAN / f"{cam['name']}.jpg").convert("RGB"),
                           np.float64) / 255.0
        photo_sum[sel] += photo[np.clip(v[sel].astype(int), 0, 1439),
                                np.clip(u[sel].astype(int), 0, 1919)]
    has = nseen > 0
    seen = np.where(has[:, None], seen_sum / np.maximum(nseen, 1)[:, None], np.nan)
    photo = np.where(has[:, None], photo_sum / np.maximum(nseen, 1)[:, None], np.nan)
    mean_dir = dirs_sum / np.maximum(np.linalg.norm(dirs_sum, axis=1, keepdims=True), 1e-9)
    # angle between the photos' mean view direction and the door's normal (into the door)
    into = -nrm if (mean_dir[has] @ nrm).mean() < 0 else nrm
    off_axis = np.degrees(np.arccos(np.clip(mean_dir @ into, -1, 1)))
    np.savez_compressed(CACHE / "door_sh.npz", door_index=fi, raw_index=ri, dc=dc, baked=baked,
                        seen=seen, photo=photo, nseen=nseen, off_axis=off_axis,
                        swing=R.sh_swing(raw.sh[ri]), sh=sh)
    def chroma(c):                       # distance from the door's median wood colour
        return np.linalg.norm(c - np.nanmedian(baked, 0), axis=1)
    rep = {"door_splats": int(len(door)), "backing": int(fill.sum()), "matched": int(ok.sum()),
           "photos_seeing_median": float(np.median(nseen)),
           "photos_seeing_p10_p90": [float(np.percentile(nseen, 10)), float(np.percentile(nseen, 90))],
           "unseen_share": round(float((nseen == 0).mean()), 4),
           "mean_view_off_axis_deg_median": round(float(np.nanmedian(off_axis[has])), 1),
           "median_colour": {"dc": np.median(dc, 0).round(3).tolist(),
                             "baked": np.median(baked, 0).round(3).tolist(),
                             "seen": np.nanmedian(seen, 0).round(3).tolist(),
                             "photo": np.nanmedian(photo, 0).round(3).tolist()},
           "sh1_swing_median": round(float(np.median(R.sh_swing(raw.sh[ri]))), 4)}
    for tag, c in (("dc", dc), ("baked", baked), ("seen", seen), ("photo", photo)):
        rep[f"off_wood_{tag}"] = {f">{t}": round(float(np.nanmean(chroma(c) > t)), 4)
                                  for t in (0.15, 0.25, 0.35)}
    (C.OUT / "door_sh.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


main()
