"""Global similarity registration of the LichtFeld splat onto our metric cubicle (FPFH + RANSAC
per candidate scale, then point-to-plane ICP). Prints the best scale, fitness and the 4x4
transform; writes it to run/cubicle/lichtfeld/global.json for align_lichtfeld.py --init."""
import json
import sys
from pathlib import Path

import numpy as np
import open3d as o3d

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from litereality_agent.models.splat import spz  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
V = 0.06


def cloud(p):
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(p))
    pc = pc.voxel_down_sample(V)
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=V * 3, max_nn=30))
    f = o3d.pipelines.registration.compute_fpfh_feature(
        pc, o3d.geometry.KDTreeSearchParamHybrid(radius=V * 6, max_nn=100))
    return pc, f


def core(p, o):
    m = o > 0.5
    lo, hi = np.percentile(p[m], 3, 0), np.percentile(p[m], 97, 0)
    return p[m & (p >= lo).all(1) & (p <= hi).all(1)]


ply = sys.argv[1]
with open(ply, "rb") as fh:
    raw = fh.read(20000)
off = raw.index(b"end_header\n") + 11
n = int(raw.split(b"element vertex ")[1].split()[0])
cols = raw[:off].count(b"property float")
mm = np.memmap(ply, dtype="<f4", mode="r", offset=off, shape=(n, cols))
samp = np.asarray(mm[::10])
src = core(samp[:, :3].astype(float), 1 / (1 + np.exp(-samp[:, cols - 8])))
ours = spz.decode((ROOT / "run/cubicle/ours/raw.spz.bin").read_bytes())
dst = core(ours.positions.astype(float), ours.opacities)
pd, fd = cloud(dst)
reg = o3d.pipelines.registration
best = None
for s in np.linspace(0.09, 0.16, 15):
    ps, fs = cloud(src * s)
    r = reg.registration_ransac_based_on_feature_matching(
        ps, pd, fs, fd, True, V * 1.5, reg.TransformationEstimationPointToPoint(False), 3,
        [reg.CorrespondenceCheckerBasedOnEdgeLength(0.9), reg.CorrespondenceCheckerBasedOnDistance(V * 1.5)],
        reg.RANSACConvergenceCriteria(200000, 0.999))
    r = reg.registration_icp(ps, pd, V, r.transformation, reg.TransformationEstimationPointToPlane())
    print(f"s {s:.4f} fitness {r.fitness:.3f} rmse {r.inlier_rmse * 100:.1f} cm", flush=True)
    if best is None or r.fitness > best[1]:
        best = (s, r.fitness, r.inlier_rmse, r.transformation)
s, fit, rmse, T = best
out = ROOT / "run/cubicle/lichtfeld/global.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({"scale": s, "fitness": fit, "rmse": rmse, "T": np.asarray(T).tolist()}))
print("best", s, fit, rmse)
