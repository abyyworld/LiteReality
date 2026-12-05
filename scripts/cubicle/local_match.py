"""ALIKED n16rot + LightGlue on the Mac CPU for the cubicle photos (local fallback for colmap_photos.py).

Used when Modal is unavailable. Same two networks COLMAP 4 runs through ONNX (ALIKED BSD-3-Clause,
LightGlue Apache-2.0; the official PyTorch originals, github.com/cvg/LightGlue @ 5a650c4). CPU only:
the Metal GPU ran out of memory at 4096 keypoints and is reserved for render jobs.

Exhaustive candidate screening: every one of the 193*192/2 = 18,528 pairs is scored by mutual nearest
neighbours of the ALIKED descriptors (cheap); LightGlue (~1 s/pair on CPU, so ~5 h for all pairs) runs on
the pairs that can overlap: each photo's top-K screened partners, every pair above a count threshold,
and its time neighbours. A random sample of the rejected pairs is also run through LightGlue to measure
what the screen missed.

    ENV="uv run --no-project --python 3.10 --with torch==2.12.1 --with torchvision==0.27.1 \
         --with lightglue@git+https://github.com/cvg/LightGlue@5a650c444718caffc2669dc0094cde908f42dd73"
    $ENV python scripts/cubicle/local_match.py extract
    $ENV python scripts/cubicle/local_match.py screen
    $ENV python scripts/cubicle/local_match.py match --shard 0 --nshards 3   # x3 in parallel

Writes under ~/LiteReality-scans/cubicle_photos/our_colmap/work/.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path.home() / "LiteReality-scans/cubicle_photos"
WORK = ROOT / "our_colmap/work"
IMGS = ROOT / "jpg_1920"
MAX_KP = 4096
DET_THR = 0.005  # low threshold, then top-4096 by score (COLMAP-style budget)


def names():
    return [x for x in (WORK / "images.txt").read_text().split() if x]


def extract(a):
    from lightglue import ALIKED
    from lightglue.utils import load_image
    torch.set_num_threads(a.threads)
    ext = ALIKED(model_name="aliked-n16rot", max_num_keypoints=MAX_KP, detection_threshold=DET_THR,
                 resize=None).eval()
    out = {}
    t = time.time()
    for i, n in enumerate(names()):
        with torch.inference_mode():
            f = ext.extract(load_image(IMGS / n))
        out[f"kp_{n}"] = f["keypoints"][0].numpy().astype(np.float32)
        out[f"desc_{n}"] = f["descriptors"][0].numpy().astype(np.float16)
        out[f"score_{n}"] = f["keypoint_scores"][0].numpy().astype(np.float16)
        if i % 20 == 0:
            print(i, n, out[f"kp_{n}"].shape, round(time.time() - t, 1), flush=True)
    np.savez(WORK / "feats.npz", **out)
    (WORK / "extract.json").write_text(json.dumps({"seconds": round(time.time() - t, 1), "n": len(names()),
                                                   "max_kp": MAX_KP, "det_thr": DET_THR}))


def screen(a):
    torch.set_num_threads(a.threads)
    ns = names()
    z = np.load(WORK / "feats.npz")
    d = [torch.from_numpy(z[f"desc_{n}"].astype(np.float32)) for n in ns]
    d = [x / x.norm(dim=1, keepdim=True).clamp_min(1e-6) for x in d]
    n = len(ns)
    thr = (0.7, 0.8, 0.9)
    cnt = np.zeros((len(thr), n, n), np.int32)
    t = time.time()
    for i in range(n):
        for j in range(i + 1, n):
            s = d[i] @ d[j].T
            v0, a0 = s.max(1)
            a1 = s.argmax(0)
            mutual = a1[a0] == torch.arange(len(a0))
            for k, th in enumerate(thr):
                c = int((mutual & (v0 > th)).sum())
                cnt[k, i, j] = cnt[k, j, i] = c
        if i % 20 == 0:
            print("screen", i, round(time.time() - t, 1), flush=True)
    np.save(WORK / "screen_counts.npy", cnt)
    (WORK / "screen.json").write_text(json.dumps({"seconds": round(time.time() - t, 1), "thr": thr}))


def pairs_file():
    return WORK / "pairs_selected.json"


def match(a):
    from lightglue import LightGlue
    torch.set_num_threads(a.threads)
    ns = names()
    sel = json.loads(pairs_file().read_text())
    pairs = [tuple(p) for p in sel["pairs"]][a.shard::a.nshards]
    suffix = "" if a.kmax >= MAX_KP else f"_kp{a.kmax}"
    out_p = WORK / f"matches_{sel['tag']}_{a.shard}of{a.nshards}{suffix}.npz"
    done = dict(np.load(out_p)) if out_p.exists() else {}
    earlier = set()  # pairs already matched by any other run (e.g. the 4096-keypoint shards)
    for p in WORK.glob(f"matches_{sel['tag']}_*of*.npz"):
        if p != out_p:
            earlier |= set(np.load(p).files)
    pairs = [q for q in pairs if f"{q[0]}_{q[1]}" not in earlier]
    z = np.load(WORK / "feats.npz")
    feats, keep = {}, {}
    for n in ns:
        # top-kmax by score; LightGlue sees the subset, matches are mapped back to the full 4096 list
        k = np.argsort(-z[f"score_{n}"].astype(np.float32), kind="stable")[:a.kmax]
        keep[n] = k
        feats[n] = {"keypoints": torch.from_numpy(z[f"kp_{n}"][k])[None],
                    "descriptors": torch.from_numpy(z[f"desc_{n}"][k].astype(np.float32))[None],
                    "image_size": torch.tensor([[1440.0, 1920.0]])}
    lg = LightGlue(features="aliked").eval()
    t = time.time()
    k0 = len(done)
    for k, (i, j) in enumerate(pairs):
        key = f"{i}_{j}"
        if key in done:
            continue
        with torch.inference_mode():
            m = lg({"image0": feats[ns[i]], "image1": feats[ns[j]]})
        m0 = m["matches0"][0].numpy()
        idx = np.nonzero(m0 >= 0)[0]
        done[key] = np.stack([keep[ns[i]][idx], keep[ns[j]][m0[idx]]], 1).astype(np.uint16)
        if (len(done) - k0) % 50 == 0:
            np.savez(out_p, **done)
            el = time.time() - t
            print(f"shard {a.shard}: {len(done)}/{len(pairs)} pairs, {el / (len(done) - k0):.2f} s/pair",
                  flush=True)
    np.savez(out_p, **done)
    print(f"shard {a.shard} done {len(done)} pairs in {time.time() - t:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["extract", "screen", "match"])
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--kmax", type=int, default=MAX_KP, help="LightGlue on the top-kmax keypoints by score")
    a = ap.parse_args()
    {"extract": extract, "screen": screen, "match": match}[a.cmd](a)


if __name__ == "__main__":
    main()
