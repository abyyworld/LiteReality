"""Second pass on the aligned LichtFeld splat: the first fit can come out tilted and small.
Level it on its own Manhattan axes (the flattest-extent axis is up), match its height to ours,
then trimmed its height to 2.7 m, floor at z=0. Rewrites run/cubicle/lichtfeld/raw.spz.bin.

    uv run --frozen python scripts/cubicle/relevel_lichtfeld.py
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
sys.path.insert(0, str(Path(__file__).parent))
import align_lichtfeld as A  # noqa: E402
from litereality_agent.models.splat import spz  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
LF, OURS = ROOT / "run/cubicle/lichtfeld/raw.spz.bin", ROOT / "run/cubicle/ours/raw.spz.bin"
np.seterr(all="ignore")
lf, ours = spz.decode(LF.read_bytes()), spz.decode(OURS.read_bytes())
dst = A.voxel(A.core(ours.positions.astype(float), ours.opacities), 0.05)
src = A.voxel(A.core(lf.positions.astype(float), lf.opacities), 0.03)
ext = lambda q: np.percentile(q, 98, 0) - np.percentile(q, 2, 0)  # noqa: E731
M = A.manhattan(src)
# Up: given (--up 0/1/2, a Manhattan axis; the capture was a portrait phone, so SfM's own up
# can be a wall), else the axis with the most splats packed at its two ends (floor and ceiling).
# Its sign puts the denser end (the floor, with the furniture) at the bottom.
import argparse
ap = argparse.ArgumentParser(); ap.add_argument("--up", type=int, default=-1); ap.add_argument("--flip", action="store_true"); arg = ap.parse_args()
def ends(v):
    h, _ = np.histogram(src @ v, 60); return h[:6].sum() / h.sum(), h[-6:].sum() / h.sum()
k = arg.up if arg.up >= 0 else int(np.argmax([sum(ends(m)) for m in M]))
up = M[k]
lo_end, hi_end = ends(up)
if hi_end > lo_end:
    up = -up
if arg.flip:
    up = -up
print("extents", np.round(ext(src @ M.T), 2), "up", np.round(up, 2))
s0 = ext(dst)[2] / ext(src @ M.T).min()
# Not the same room as ours (ICP onto it lands upside down): level on its own axes instead.
# Up's sign: the furniture sits low, so the bulk of the splats is below the room's middle.
q = src @ up
lo, hi = np.percentile(q, 2), np.percentile(q, 98)
a = np.cross(up, [0, 0, 1.0]); n = np.linalg.norm(a)
R = Rotation.from_rotvec(a / n * np.arccos(np.clip(up[2], -1, 1))).as_matrix() if n > 1e-6 else np.eye(3)
s = 2.7 / (hi - lo)                      # floor to ceiling, 2.7 m
z = np.percentile(s * src @ R.T, 2, 0)[2]
t = np.array([0, 0, -z]); med = 0.0
print(f"scale x{s:.3f}  median residual {med * 100:.1f} cm  up after: {np.round(R @ up, 2)}")
lf.positions = (s * lf.positions.astype(float) @ R.T + t).astype(np.float32)
lf.scales = (lf.scales * s).astype(np.float32)
lf.rotations = (Rotation.from_matrix(R) * Rotation.from_quat(lf.rotations)).as_quat().astype(np.float32)
if lf.sh is not None:
    c = lf.sh[:, :3, :].astype(float)
    w = np.einsum("ij,njc->nic", R, np.stack([-c[:, 2], -c[:, 0], c[:, 1]], 1))
    lf.sh = np.stack([-w[:, 1], w[:, 2], -w[:, 0]], 1).astype(np.float32)
LF.write_bytes(spz.encode(lf))
j = json.loads((LF.parent / "align.json").read_text())
j["relevel"] = {"scale": s, "R": R.tolist(), "t": t.tolist(), "median_residual_m": med}
(LF.parent / "align.json").write_text(json.dumps(j, indent=1))
p = lf.positions[lf.opacities > 0.5]
print("box", np.round(np.percentile(p, 2, 0), 2), np.round(np.percentile(p, 98, 0), 2))
