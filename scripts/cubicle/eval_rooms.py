"""Cubicle rooms: held-out score, off-walk tour, cleanup test. Free and local: Spark on this Mac's
GPU, with the renderer and the metric functions of results/stray_quality/score.py.

    ENV="uv run --frozen --with playwright --with lpips==0.1.4 --with matplotlib"
    $ENV python scripts/cubicle/eval_rooms.py score ours            # run/cubicle/ours/raw.spz.bin
    $ENV python scripts/cubicle/eval_rooms.py score rs
    $ENV python scripts/cubicle/eval_rooms.py paired ours rs        # common held-out photos
    $ENV python scripts/cubicle/eval_rooms.py phone-align           # phone-app mesh -> ours frame
    $ENV python scripts/cubicle/eval_rooms.py tour ours rs --phone  # 6 off-walk cameras
    $ENV python scripts/cubicle/eval_rooms.py clean ours            # cleanup rules, paired vs raw
    $ENV python scripts/cubicle/eval_rooms.py standin ours          # seed cloud as splats (harness
                                                                    # check only, NOT a room)

Inputs, per arm (ours: COLMAP ALIKED+LightGlue; rs: RealityScan), from scripts/cubicle/
build_trainset.py: ~/LiteReality-scans/cubicle_photos/trainset/<arm>/{sparse/0, images/,
report.json}, a levelled metric Z-up frame (floor z = 0, walls on x / y), one PINHOLE camera at
1080 x 1440. The trained room: run/cubicle/<arm>/raw.spz.bin (scripts/quality/fetch_arm.py
--runs-dir run/cubicle --name <arm>), in that same frame (the trainer keeps the world as given).

Held-out score (`score`): every held-out photo (every 8th by name, gsplat's test_every 8; listed
in the arm's report.json) rendered from that arm's own pose for it, at the photo's own 1080 x 1440,
1:1, by `fidelity.SplatRenderer` (Spark 2.3.1, the room call's SparkRenderer options, `--gl metal`,
each view drawn twice and the second kept, settle 1000 ms), scored against the undistorted photo:
PSNR, PSNR after a per-view 3x4 colour fit (psnr_cc), SSIM, LPIPS (AlexNet), coverage, sharpness
(hf_ratio, lap_ratio, half_power) and psnr_cc at a quarter size (psnr_cc_q, as score.py's 480).
The two arms have different held-out poses (each from its own alignment); each is judged against
the real photo from its own estimate of that camera.

Tour: 6 cameras in ours' levelled frame (TOUR), carried into another arm's frame by the Sim3 of the
camera centres on the photos both arms registered. Rendered at 1440 x 1080 (f 1009 px, ~71 deg).

Every Spark / Chromium render holds the Mac GPU lock (LOCK, `mkdir`; 30 s waits; removed after,
on failure too) so no two render jobs overlap.
"""

from __future__ import annotations

import argparse
import contextlib
import http.server
import json
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "results" / "stray_quality"))
import colmap_bin as cb  # noqa: E402

HOME = Path.home()
TRAINSET = HOME / "LiteReality-scans/cubicle_photos/trainset"
WORK = HOME / "LiteReality-scans/cubicle_eval"
RUNS = REPO / "run" / "cubicle"
OUT = REPO / "results" / "cubicle"
LOCK = HOME / "LiteReality-scans/quality/work/metal_render.lock"
PHONE_DIR = HOME / "LiteReality-scans/realityscan_cubicle/raw"
PHONE_OBJ = PHONE_DIR / "Test_Cubicle.obj"
PHONE_TEX = PHONE_DIR / "tex_u1_v1_diffuse.jpg"
PHONE_ALIGN = OUT / "phone_mesh_alignment.json"

CHUNK = 4                       # views per renderer call (bounds memory at full size)
TOUR_SIZE = (1440, 1080)
TOUR_F = 1009.14                # the training camera's focal (px at 1440 long side)
SHEET_W = 480                   # tile width in the side-by-sides
# Off-walk tour, ours' levelled frame (Z up, metres; floor z 0, ceiling ~2.70). Room interior
# x -1.35..2.10, y -1.50..0.80 (walls), the photos taken from x -1.2..1.9, y -1.5..0.5, median
# height 1.37 m. Door: wooden leaf in the y = +0.80 wall at x -1.05..-0.15. Window walls (blinds):
# y = -1.5 (behind the long desk) and x = +2.1 (right). Desk with monitors along y -1.5..-0.9.
TOUR = {
    "corner_door": {"eye": (-1.15, 0.62, 1.55), "look": (2.0, -1.4, 0.9),
                    "what": "door corner at eye height, across to the window corner"},
    "corner_window": {"eye": (1.85, -0.75, 1.55), "look": (-1.3, 0.75, 1.0),
                      "what": "window-side corner, back across to the door and left wall"},
    "corner_right_door": {"eye": (1.9, 0.6, 1.55), "look": (-1.3, -1.4, 0.9),
                          "what": "right door-wall corner, across the long desk"},
    "door": {"eye": (0.6, -0.7, 1.5), "look": (-0.6, 0.8, 1.05),
             "what": "the door from the middle of the room"},
    "desk": {"eye": (0.75, -0.45, 1.3), "look": (0.8, -1.35, 0.8),
             "what": "desk close-up (monitors, keyboard), ~0.9 m away"},
    "window_wall": {"eye": (0.35, 0.55, 1.5), "look": (0.35, -1.6, 1.25),
                    "what": "straight at the window wall and blinds"},
}


# ── the Mac GPU lock ───────────────────────────────────────────────────────────────────────────


@contextlib.contextmanager
def gpu_lock(log=print):
    waited = 0
    while True:
        try:
            LOCK.mkdir()
            break
        except FileExistsError:
            if waited % 300 == 0:
                log(f"  waiting for {LOCK} ({waited} s)")
            time.sleep(30)
            waited += 30
    try:
        yield
    finally:
        try:
            LOCK.rmdir()
        except OSError:
            pass


# ── an arm's cameras ───────────────────────────────────────────────────────────────────────────


def _fd():
    from litereality_agent.pipeline.evaluate import fidelity
    return fidelity


def _S():
    import score as S  # noqa: I001  results/stray_quality/score.py: metrics, Lpips, spark options
    return S


CV_TO_GL = np.diag([1.0, -1.0, -1.0, 1.0])


def load_arm(arm: str) -> dict:
    root = TRAINSET / arm
    report = json.loads((root / "report.json").read_text())
    cams = cb.read_cameras(root / "sparse/0/cameras.bin")
    ims = cb.read_images(root / "sparse/0/images.bin", with_points=True)
    return {"arm": arm, "root": root, "report": report, "cams": cams, "images": ims}


def pose_gl(img: dict) -> np.ndarray:
    """camera -> world (Z up), the camera looking down its -Z with +Y up (fidelity.View)."""
    T = np.eye(4)
    T[:3, :3] = img["R"].T
    T[:3, 3] = -img["R"].T @ img["t"]
    return T @ CV_TO_GL


def views(A: dict, names: list[str]) -> list:
    fd = _fd()
    out = []
    for i, name in enumerate(names):
        img = A["images"][name]
        cam = A["cams"][img["camera_id"]]
        if cam["model"] != 1:
            raise SystemExit(f"{A['arm']}: camera {img['camera_id']} is not PINHOLE")
        fx, fy, cx, cy = cam["params"]
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
        out.append(fd.View(i, A["root"] / "images" / name, K, (cam["width"], cam["height"]),
                           pose_gl(img)))
    return out


def held_out(A: dict) -> list[str]:
    return list(A["report"]["photos"]["held_out_names"])


def training_names(A: dict) -> list[str]:
    h = set(held_out(A))
    return sorted(n for n in A["images"] if n not in h)


def look_at(eye, target) -> np.ndarray:
    return _S().look_at(eye, target)


def tour_view(name: str, pose: np.ndarray, size=TOUR_SIZE, f=TOUR_F):
    fd = _fd()
    K = np.array([[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1.0]])
    return fd.View(0, Path(name), K, tuple(size), pose)


# ── Sim3 between two arms' frames ──────────────────────────────────────────────────────────────


def umeyama(src: np.ndarray, dst: np.ndarray):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    U, D, Vt = np.linalg.svd(xd.T @ xs / len(src))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = np.trace(np.diag(D) @ S) / xs.var(0).sum()
    return s, R, mu_d - s * R @ mu_s


def sim3_between(a: str, b: str) -> dict:
    """x_b = s R x_a + t, from the camera centres on the photos both arms registered (trimmed at
    3x the median residual, as build_trainset's box mapping)."""
    A, B = load_arm(a), load_arm(b)
    common = sorted(set(A["images"]) & set(B["images"]))
    ca = np.array([cb.centre(A["images"][n]) for n in common])
    cbb = np.array([cb.centre(B["images"][n]) for n in common])
    keep = np.ones(len(common), bool)
    for _ in range(3):
        s, R, t = umeyama(ca[keep], cbb[keep])
        res = np.linalg.norm(cbb - (s * ca @ R.T + t), axis=1)
        keep = res <= max(3 * np.median(res[keep]), 1e-3)
    return {"s": float(s), "R": R.tolist(), "t": t.tolist(), "common": len(common),
            "used": int(keep.sum()), "median_res_m": float(np.median(res[keep]))}


def map_pose(pose: np.ndarray, sim: dict | None) -> np.ndarray:
    if sim is None:
        return pose
    R, t, s = np.asarray(sim["R"]), np.asarray(sim["t"]), sim["s"]
    out = np.eye(4)
    out[:3, :3] = R @ pose[:3, :3]
    out[:3, 3] = s * R @ pose[:3, 3] + t
    return out


# ── rendering ──────────────────────────────────────────────────────────────────────────────────


def splat_renderer():
    fd = _fd()
    return fd.SplatRenderer(timeout_s=3600, spark=_S().spark_settings(), gl="metal",
                            settle_ms=1000)


def render_splat(spz_bytes: bytes, vs: list, size: tuple[int, int], renderer=None) -> list:
    """RGBA renders (h, w, 4 uint8) of `vs` at `size`, each drawn twice and the second kept."""
    fd = _fd()
    renderer = renderer or splat_renderer()
    out = []
    for at in range(0, len(vs), CHUNK):
        part = vs[at:at + CHUNK]
        cams = [c for v in part for c in (fd.three_camera(v, size),) * 2]
        r = renderer.render(spz_bytes, cams, size)
        out.extend(r[1::2])
    return out


PHONE_PAGE = """<!doctype html><html><head><meta charset="utf-8">
<script type="importmap">{ "imports": {
  "three": "https://cdn.jsdelivr.net/npm/three@0.168.0/build/three.module.js",
  "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.168.0/examples/jsm/"}}</script>
<style>html,body{margin:0;background:transparent}canvas{display:block}</style></head><body>
<canvas id="view"></canvas>
<script type="module">
// The RealityScan phone app's textured mesh, unlit (its texture as baked), placed by a 4x4 matrix
// (mesh -> three's Y-up world) and drawn from fidelity.three_camera cameras.
import * as THREE from 'three';
import { OBJLoader } from 'three/addons/loaders/OBJLoader.js';
const canvas = document.getElementById('view');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true,
                                           preserveDrawingBuffer: true });
renderer.setPixelRatio(1);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.setClearColor(0x000000, 0);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(60, 1, 0.05, 200);
camera.matrixAutoUpdate = false;
scene.add(camera);
let obj = null;
async function load(matrix) {
  if (!obj) {
    const tex = await new THREE.TextureLoader().loadAsync('tex.jpg');
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.anisotropy = 8;
    obj = await new OBJLoader().loadAsync('mesh.obj');
    obj.traverse((o) => { if (o.isMesh) o.material = new THREE.MeshBasicMaterial(
      { map: tex, side: THREE.DoubleSide, toneMapped: false }); });
    obj.matrixAutoUpdate = false;
    scene.add(obj);
  }
  obj.matrix.fromArray(matrix);
  obj.matrixWorldNeedsUpdate = true;
}
window.renderViews = async (job) => {
  await load(job.matrix);
  renderer.setSize(job.width, job.height, false);
  const out = [];
  for (const v of job.views) {
    camera.matrix.fromArray(v.matrixWorld);
    camera.matrixWorld.copy(camera.matrix);
    camera.matrixWorldInverse.copy(camera.matrixWorld).invert();
    camera.projectionMatrix.fromArray(v.projection);
    camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
    renderer.render(scene, camera);
    out.push(canvas.toDataURL('image/png'));
  }
  return out;
};
window.renderReady = true;
</script></body></html>"""


def render_phone(vs: list, size: tuple[int, int], T_room_from_mesh: np.ndarray) -> list:
    """The phone mesh from `vs` (Z-up room frame), RGBA at `size`."""
    import base64
    import io

    from playwright.sync_api import sync_playwright

    fd = _fd()
    M = fd.Z_UP_TO_THREE @ T_room_from_mesh
    tmp = Path(tempfile.mkdtemp(prefix="phone_page_", dir=str(WORK)))
    try:
        (tmp / "index.html").write_text(PHONE_PAGE)
        (tmp / "mesh.obj").symlink_to(PHONE_OBJ)
        (tmp / "tex.jpg").symlink_to(PHONE_TEX)

        class H(http.server.SimpleHTTPRequestHandler):
            def __init__(self, *a, **k):
                super().__init__(*a, directory=str(tmp), **k)

            def log_message(self, *_a):
                pass

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        out = []
        try:
            with sync_playwright() as pw:
                br = pw.chromium.launch(args=list(fd.GL_ARGS["metal"]), headless=True)
                try:
                    pg = br.new_page(viewport={"width": size[0], "height": size[1]})
                    pg.set_default_timeout(600_000)
                    pg.goto(f"http://127.0.0.1:{srv.server_address[1]}/")
                    pg.wait_for_function("window.renderReady === true", timeout=60_000)
                    cams = [fd.three_camera(v, size) for v in vs]
                    for i in range(0, len(cams), 6):
                        job = {"width": size[0], "height": size[1], "views": cams[i:i + 6],
                               "matrix": M.T.reshape(-1).tolist()}
                        for url in pg.evaluate("job => window.renderViews(job)", job):
                            png = base64.b64decode(url.split(",", 1)[1])
                            with Image.open(io.BytesIO(png)) as im:
                                out.append(np.asarray(im.convert("RGBA")))
                finally:
                    br.close()
        finally:
            srv.shutdown()
            srv.server_close()
        return out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ── score ──────────────────────────────────────────────────────────────────────────────────────


def score_views(spz_bytes: bytes, vs: list, *, keep_renders: Path | None = None) -> list[dict]:
    fd, S = _fd(), _S()
    lp = S.Lpips()
    size = tuple(vs[0].full)
    q = (size[0] // 4, size[1] // 4)
    with gpu_lock():
        rgba = render_splat(spz_bytes, vs, size)
    rows = []
    if keep_renders:
        keep_renders.mkdir(parents=True, exist_ok=True)
    for v, r in zip(vs, rgba, strict=True):
        real = fd.load_photo(v.image, size)
        render, cover = fd.composite(r, size)
        fitted = S.colour_fit(render, real)
        rq, pq = S._box(render, q), S._box(real, q)
        row = {"image": v.image.name, "psnr": fd.psnr(real, render),
               "psnr_cc": fd.psnr(real, fitted), "ssim": float(fd.ssim_map(real, render).mean()),
               "lpips": lp(real, render), "coverage": float(cover.mean()),
               "psnr_cc_q": fd.psnr(pq, S.colour_fit(rq, pq)), **S.sharpness(render, real)}
        rows.append({k: (round(x, 4) if isinstance(x, float) else x) for k, x in row.items()})
        if keep_renders:
            S._to_img(render).save(keep_renders / (v.image.stem + ".jpg"), quality=92)
        print(f"  {v.image.name}: PSNR {row['psnr']:.2f}, cc {row['psnr_cc']:.2f}, "
              f"LPIPS {row['lpips']:.3f}", flush=True)
    return rows


KEYS = ("psnr", "psnr_cc", "psnr_cc_q", "ssim", "lpips", "coverage", "hf_ratio", "lap_ratio")


def summary(rows: list[dict]) -> dict:
    out = {"n": len(rows)}
    for k in KEYS:
        v = np.array([r[k] for r in rows if r.get(k) is not None], float)
        if len(v):
            out[k] = {"mean": round(float(v.mean()), 4), "median": round(float(np.median(v)), 4)}
    return out


def sheet(rows: list[dict], vs: list, render_dir: Path, path: Path, title: str, most: int = 8):
    from PIL import ImageDraw

    from litereality_agent.fonts import font

    pick = np.linspace(0, len(vs) - 1, min(most, len(vs))).round().astype(int)
    w = 240
    h = int(round(w * vs[0].full[1] / vs[0].full[0]))
    im = Image.new("RGB", (len(pick) * w, 2 * h + 34), (20, 20, 20))
    d = ImageDraw.Draw(im)
    d.text((6, 6), title, fill=(255, 255, 255), font=font(18))
    for j, i in enumerate(pick):
        v, r = vs[i], rows[i]
        with Image.open(v.image) as p:
            im.paste(p.convert("RGB").resize((w, h), Image.Resampling.BOX), (j * w, 34))
        rp = render_dir / (v.image.stem + ".jpg")
        if rp.exists():
            with Image.open(rp) as p:
                im.paste(p.convert("RGB").resize((w, h), Image.Resampling.BOX), (j * w, 34 + h))
        d.text((j * w + 4, 36 + h), f"{r['psnr_cc']:.1f} dB cc / {r['lpips']:.2f}",
               fill=(255, 255, 0), font=font(14))
    im.save(path, quality=88)


def cmd_score(arm: str, spz: Path | None, tag: str | None):
    A = load_arm(arm)
    spz = spz or RUNS / arm / "raw.spz.bin"
    tag = tag or arm
    names = held_out(A)
    vs = views(A, names)
    t0 = time.time()
    renders = WORK / tag / "heldout"
    rows = score_views(spz.read_bytes(), vs, keep_renders=renders)
    doc = {"arm": arm, "tag": tag, "spz": str(spz), "spz_mb": round(spz.stat().st_size / 2**20, 2),
           "renderer": "fidelity.SplatRenderer gl=metal settle_ms=1000, each view drawn twice",
           "spark": _S().spark_settings(), "size": list(vs[0].full),
           "seconds": round(time.time() - t0, 1), "summary": summary(rows), "rows": rows}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{tag}_scores.json").write_text(json.dumps(doc, indent=1))
    sheet(rows, vs, renders, OUT / f"{tag}_eval_sheet.jpg", f"{tag}: held-out photo (top) / render")
    print(json.dumps(doc["summary"], indent=1))
    return doc


def paired_rows(ra: list[dict], rb: list[dict]) -> dict:
    a = {r["image"]: r for r in ra}
    b = {r["image"]: r for r in rb}
    common = sorted(set(a) & set(b))
    rng = np.random.default_rng(0)
    out = {"common": len(common), "images": common}
    for k in KEYS:
        d = np.array([b[n][k] - a[n][k] for n in common if a[n].get(k) is not None
                      and b[n].get(k) is not None], float)
        if not len(d):
            continue
        boot = rng.choice(d, (10000, len(d))).mean(1)
        better = (d < 0) if k == "lpips" else (d > 0)
        out[k] = {"mean_b_minus_a": round(float(d.mean()), 4),
                  "median": round(float(np.median(d)), 4),
                  "ci95": [round(float(np.percentile(boot, 2.5)), 4),
                           round(float(np.percentile(boot, 97.5)), 4)],
                  "b_better": int(better.sum()), "of": len(d)}
    return out


def cmd_paired(a: str, b: str):
    ra = json.loads((OUT / f"{a}_scores.json").read_text())["rows"]
    rb = json.loads((OUT / f"{b}_scores.json").read_text())["rows"]
    doc = {"a": a, "b": b, **paired_rows(ra, rb)}
    (OUT / f"paired_{a}_{b}.json").write_text(json.dumps(doc, indent=1))
    print(json.dumps({k: v for k, v in doc.items() if k != "images"}, indent=1))


# ── the phone mesh in ours' frame ──────────────────────────────────────────────────────────────


def read_obj(path: Path):
    v, f = [], []
    with open(path) as fh:
        for line in fh:
            if line.startswith("v "):
                v.append(line.split()[1:4])
            elif line.startswith("f "):
                f.append([int(t.split("/")[0]) - 1 for t in line.split()[1:4]])
    return np.asarray(v, float), np.asarray(f, int)


def sample_mesh(v, f, n, rng):
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    i = rng.choice(len(f), n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    return (1 - s)[:, None] * a[i] + (s * (1 - r2))[:, None] * b[i] + (s * r2)[:, None] * c[i]


Y_UP_TO_Z_UP = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])


def _occupancy(xy, lo, cell, shape):
    ij = np.floor((xy - lo) / cell).astype(int)
    ok = (ij[:, 0] >= 0) & (ij[:, 1] >= 0) & (ij[:, 0] < shape[0]) & (ij[:, 1] < shape[1])
    g = np.zeros(shape)
    np.add.at(g, (ij[ok, 0], ij[ok, 1]), 1.0)
    return np.minimum(g, 3.0)


def cmd_phone_align():
    """The phone-app mesh (ModelIO OBJ: Y roughly up but tilted ~6 deg, centred and NOT in metres)
    into ours' levelled metric frame, x_ours = s R x_obj + t:
     1. level: the area-weighted normal of the faces within 8 deg of the dominant near-Y direction
        (the floor) taken to +Z; the floor (2nd percentile of height) to z 0;
     2. search: scale 0.7-1.5 x yaw 0-358 (2 deg), the top-view occupancy of the mesh's WALL
        samples (vertical faces, 0.9-2.3 m) cross-correlated (FFT) with ours' seed points at the
        same heights, which gives the x / y shift;
     3. the 12 best distinct starts refined by trimmed ICP (Sim3, ours' seeds -> nearest mesh
        sample, threshold 25 -> 4 cm);
     4. kept: the refined fit whose floor stays level (< 2 deg) with the most seeds lying on the
        mesh (fraction within 5 cm x sqrt(seeds in the mesh's footprint)).
    Checked by eye: the mesh drawn from training photos' poses beside the photos."""
    from scipy.ndimage import gaussian_filter
    from scipy.spatial import cKDTree

    np.seterr(all="ignore")
    rng = np.random.default_rng(0)
    v, f = read_obj(PHONE_OBJ)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    nrm = np.cross(b - a, c - a)
    area = 0.5 * np.linalg.norm(nrm, axis=1)
    nrm /= np.maximum(2 * area, 1e-12)[:, None]
    # 1. level
    dirs = _fibonacci(4000)
    hits = [(area * (np.abs(nrm @ d) > np.cos(np.radians(8)))).sum() for d in dirs]
    cand = dirs[np.argsort(hits)[::-1]]
    up0 = next(d for d in cand if abs(d[1]) > 0.9)          # the floor: near the OBJ's +-Y
    up0 = up0 if up0[1] > 0 else -up0
    m = np.abs(nrm @ up0) > np.cos(np.radians(8))
    up = (nrm[m] * np.sign(nrm[m] @ up0)[:, None] * area[m, None]).sum(0)
    up /= np.linalg.norm(up)
    x0 = np.array([1.0, 0, 0]) - up[0] * up
    x0 /= np.linalg.norm(x0)
    R0 = np.stack([x0, np.cross(up, x0), up])               # rows: the levelled axes
    P_all = sample_mesh(v, f, 200_000, rng) @ R0.T
    fl = float(np.percentile(P_all[:, 2], 2))
    cen = (a + b + c) / 3 @ R0.T
    wall = (np.abs(nrm @ up) < 0.25) & (cen[:, 2] - fl > 0.9) & (cen[:, 2] - fl < 2.3)
    W_raw = sample_mesh(v, f[wall], 60_000, rng)
    W = W_raw @ R0.T
    W[:, 2] -= fl
    X = cb.read_points(TRAINSET / "ours/sparse/0/points3D.bin")["xyz"]
    Xw = X[(X[:, 2] > 0.9) & (X[:, 2] < 2.3)]
    tree_x = cKDTree(X)
    # 2. search
    cell, lo, shape = 0.03, np.array([-4.0, -4.0]), (267, 267)
    gx = gaussian_filter(_occupancy(Xw[:, :2], lo, cell, shape), 1.0)
    FX = np.fft.rfft2((gx - gx.mean()) / gx.std())
    starts = []
    for s in (0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.35, 1.5):
        for yaw in np.arange(0, 360, 2.0):
            cz, sz = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
            xy = s * W[:, :2] @ np.array([[cz, -sz], [sz, cz]]).T
            mu = xy.mean(0)
            gm = gaussian_filter(_occupancy(xy - mu, lo, cell, shape), 1.0)
            cc = np.fft.irfft2(FX * np.conj(np.fft.rfft2((gm - gm.mean()) / gm.std())), s=shape)
            k = np.unravel_index(np.argmax(cc), shape)
            sh = np.array([k[0] if k[0] < shape[0] // 2 else k[0] - shape[0],
                           k[1] if k[1] < shape[1] // 2 else k[1] - shape[1]]) * cell
            starts.append((float(cc.max()), s, float(yaw), -mu + sh))
    starts.sort(key=lambda r: -r[0])
    picked = []
    for st in starts:
        if all(abs((st[2] - p[2] + 180) % 360 - 180) > 10 or abs(st[1] - p[1]) > 0.15
               for p in picked):
            picked.append(st)
        if len(picked) == 12:
            break
    # 3. refine
    pts = sample_mesh(v, f, 150_000, rng)
    fits = []
    for corr, s, yaw, txy in picked:
        cz, sz = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
        R = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1.0]]) @ R0
        t, sc = np.array([txy[0], txy[1], -s * fl]), s
        for thr in (0.25, 0.15, 0.10, 0.07, 0.05, 0.04, 0.04, 0.04):
            d, j = cKDTree(sc * pts @ R.T + t).query(X)
            ok = d < thr
            if ok.sum() < 300:
                break
            sc, R, t = umeyama(pts[j[ok]], X[ok])
        M = sc * pts @ R.T + t
        d, _ = cKDTree(M).query(X)
        foot = cKDTree(M[:, :2]).query(X[:, :2])[0] < 0.05
        dw, _ = tree_x.query(sc * W_raw @ R.T + t)
        fits.append({"start": [round(corr / gm.size, 4), s, yaw], "scale": float(sc),
                     "R": R.tolist(), "t": t.tolist(),
                     "floor_tilt_deg": float(np.degrees(np.arccos(np.clip((R @ up)[2], -1, 1)))),
                     "seeds_in_footprint": int(foot.sum()),
                     "seed_within_5cm": float((d[foot] < 0.05).mean()),
                     "seed_median_m": float(np.median(d[foot])),
                     "wall_samples_within_6cm_of_a_seed": float((dw < 0.06).mean())})
        print({k: (round(x, 3) if isinstance(x, float) else x) for k, x in fits[-1].items()
               if k not in ("R", "t")}, flush=True)
    # 4. pick
    level = [q for q in fits if q["floor_tilt_deg"] < 2.0] or fits
    best = max(level, key=lambda q: q["seed_within_5cm"] * np.sqrt(q["seeds_in_footprint"]))
    T = np.eye(4)
    T[:3, :3] = best["scale"] * np.asarray(best["R"])
    T[:3, 3] = best["t"]
    doc = {"what": "phone-app mesh (Test_Cubicle.obj) -> ours' levelled metric frame: x_ours = "
                   "T[:3,:3] @ x_obj + T[:3,3] (scale folded into T); method: eval_rooms.py "
                   "cmd_phone_align docstring",
           "T_room_from_mesh": T.tolist(), "mesh_up_in_obj": up.round(4).tolist(),
           "obj_tilt_from_y_deg": round(float(np.degrees(np.arccos(up[1]))), 2),
           "chosen": {k: x for k, x in best.items() if k not in ("R", "t")},
           "mesh_height_m_at_this_scale": round(float(np.ptp(P_all[:, 2]) * best["scale"]), 3),
           "all_starts": [{k: x for k, x in q.items() if k not in ("R", "t")} for q in fits]}
    OUT.mkdir(parents=True, exist_ok=True)
    PHONE_ALIGN.write_text(json.dumps(doc, indent=1))
    print(json.dumps(doc["chosen"], indent=1), doc["mesh_height_m_at_this_scale"])
    return doc


def _fibonacci(k: int) -> np.ndarray:
    i = np.arange(k) + 0.5
    phi, th = np.arccos(1 - 2 * i / k), np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)


# ── tour ───────────────────────────────────────────────────────────────────────────────────────


def tour_poses(sim: dict | None = None) -> dict:
    return {k: map_pose(look_at(c["eye"], c["look"]), sim) for k, c in TOUR.items()}


def _tile(arr_rgb: np.ndarray, label: str) -> Image.Image:
    S = _S()
    im = S._to_img(arr_rgb)
    im = im.resize((SHEET_W, int(round(SHEET_W * im.height / im.width))), Image.Resampling.BOX)
    return S._label(im, label, 16)


def cmd_tour(arms: list[str], tags: list[str] | None, phone: bool, spz_names: list[str] | None):
    fd = _fd()
    tags = tags or arms
    spz_names = spz_names or ["raw.spz.bin"] * len(arms)
    cols: dict[str, list] = {}
    sims = {}
    for arm, tag, spz in zip(arms, tags, spz_names, strict=True):
        sim = None if arm == "ours" else sim3_between("ours", arm)
        sims[arm] = sim
        poses = tour_poses(sim)
        vs = [tour_view(k, p) for k, p in poses.items()]
        path = RUNS / arm / spz if not Path(spz).is_absolute() else Path(spz)
        with gpu_lock():
            rgba = render_splat(path.read_bytes(), vs, TOUR_SIZE)
        cols[tag] = [fd.composite(r, TOUR_SIZE)[0] for r in rgba]
        d = WORK / tag / "tour"
        d.mkdir(parents=True, exist_ok=True)
        for k, img in zip(poses, cols[tag], strict=True):
            _S()._to_img(img).save(d / f"{k}.jpg", quality=92)
    if phone:
        T = np.asarray(json.loads(PHONE_ALIGN.read_text())["T_room_from_mesh"])
        vs = [tour_view(k, p) for k, p in tour_poses().items()]
        with gpu_lock():
            rgba = render_phone(vs, TOUR_SIZE, T)
        cols["phone app mesh"] = [fd.composite(r, TOUR_SIZE)[0] for r in rgba]
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, k in enumerate(TOUR):
        tiles = [_tile(c[i], f"{name}: {k}") for name, c in cols.items()]
        row = Image.new("RGB", (SHEET_W * len(tiles), tiles[0].height))
        for j, t in enumerate(tiles):
            row.paste(t, (j * SHEET_W, 0))
        row.save(OUT / f"tour_{k}.jpg", quality=88)
        rows.append(row)
    full = Image.new("RGB", (rows[0].width, sum(r.height for r in rows)))
    y = 0
    for r in rows:
        full.paste(r, (0, y))
        y += r.height
    name = "tour_" + "_".join(t.replace(" ", "") for t in cols) + ".jpg"
    full.save(OUT / name, quality=85)
    (OUT / "tour_cameras.json").write_text(json.dumps(
        {"frame": "ours levelled metric, Z up", "size": TOUR_SIZE, "f_px": TOUR_F,
         "cameras": TOUR, "sim3_ours_to_arm": sims}, indent=1))
    print("wrote", OUT / name)


# ── cleanup ────────────────────────────────────────────────────────────────────────────────────


def room_box(A: dict, pct=(0.5, 99.5)) -> tuple[np.ndarray, np.ndarray]:
    P = cb.read_points(A["root"] / "sparse/0/points3D.bin")
    X = P["xyz"]
    lo, hi = np.percentile(X, pct[0], 0), np.percentile(X, pct[1], 0)
    lo[2] = min(lo[2], 0.0)
    return lo, hi


def sparse_depth_frames(A: dict, cell: int = 8):
    """Per training photo: (w2c R, t, K, depth grid (H/cell, W/cell), min over the SfM points the
    photo observed in each cell; 0 = none)."""
    P = cb.read_points(A["root"] / "sparse/0/points3D.bin")
    xyz = dict(zip(P["id"].tolist(), P["xyz"]))
    out = []
    for name in training_names(A):
        img = A["images"][name]
        cam = A["cams"][img["camera_id"]]
        W, H = cam["width"], cam["height"]
        fx, fy, cx, cy = cam["params"]
        g = np.full((H // cell + 1, W // cell + 1), np.inf)
        if "pid" in img:
            ok = img["pid"] >= 0
            pts = np.array([xyz[p] for p in img["pid"][ok] if p in xyz])
            xy = img["xy"][ok][[p in xyz for p in img["pid"][ok]]]
            if len(pts):
                z = (pts @ img["R"].T + img["t"])[:, 2]
                ij = (xy[:, 1] // cell).astype(int), (xy[:, 0] // cell).astype(int)
                np.minimum.at(g, ij, z)
        g[~np.isfinite(g)] = 0
        out.append((img["R"], img["t"], (fx, fy, cx, cy, W, H), g))
    return out


def carve_sparse(positions: np.ndarray, frames, cell: int = 8, votes: int = 2) -> np.ndarray:
    """clean.py's carving vote with SfM depth instead of LiDAR: a splat in front of the nearest
    SfM point a training photo saw in its 8x8 px cell by more than max(5 cm, 3 %) was seen through
    by that photo; carved if seen through by >= `votes` photos and by >= half of the photos with
    a depth in its cell. Returns the carve mask."""
    from litereality_agent.models.splat.clean import CARVE_ABSOLUTE, CARVE_RELATIVE

    through = np.zeros(len(positions), np.int32)
    seen = np.zeros(len(positions), np.int32)
    for R, t, (fx, fy, cx, cy, W, H), g in frames:
        c = positions @ R.T + t
        z = c[:, 2]
        front = z > 0.05
        u = np.where(front, fx * c[:, 0] / np.maximum(z, 1e-6) + cx, -1)
        v = np.where(front, fy * c[:, 1] / np.maximum(z, 1e-6) + cy, -1)
        inside = front & (u >= 0) & (v >= 0) & (u < W) & (v < H)
        idx = np.flatnonzero(inside)
        d = g[(v[idx] // cell).astype(int), (u[idx] // cell).astype(int)]
        has = d > 0
        seen[idx[has]] += 1
        thr = np.maximum(CARVE_ABSOLUTE, CARVE_RELATIVE * d[has])
        through[idx[has][z[idx[has]] < d[has] - thr]] += 1
    return (through >= votes) & (2 * through >= seen)


def cmd_clean(arm: str, margin: float, min_opacity: float, huge_frac: float,
              raw_path: Path | None = None, tag: str | None = None):
    """(a) splats outside the room box (ours' levelled seed points, 0.5-99.5 percentiles, floor
    at most z 0) grown by `margin`; (b) faint (opacity < `min_opacity`) or huge (largest sigma >
    `huge_frac` x the room's largest box side); (c) clean.py's carving vote with SfM depth
    (`carve_sparse`). Each alone and all three together, scored paired against the raw room on
    the held-out photos and rendered from the tour. A rule passes if the held-out PSNR does not
    drop (mean paired >= -0.02 dB), LPIPS does not rise (<= +0.002) and it changes the tour
    (>= 0.2 % of the pixels of some view by > 0.1); the passing rules together are written to
    clean.spz.bin beside raw.spz.bin. Look at the before/after tour images before trusting it."""
    from litereality_agent.models.splat import spz as SPZ

    A = load_arm(arm)
    raw_path = raw_path or RUNS / arm / "raw.spz.bin"
    tag = tag or arm
    raw = SPZ.decode(raw_path.read_bytes())
    n = len(raw)
    lo, hi = room_box(A)
    side = float(np.max(hi - lo))
    big = np.max(raw.scales, axis=1)
    rules = {
        "a_box": np.all((raw.positions >= lo - margin) & (raw.positions <= hi + margin), axis=1),
        "b_faint_huge": (raw.opacities >= min_opacity) & (big <= side * huge_frac),
    }
    t0 = time.time()
    rules["c_carve_sfm"] = ~carve_sparse(raw.positions.astype(np.float64), sparse_depth_frames(A))
    carve_s = time.time() - t0
    rules["abc"] = rules["a_box"] & rules["b_faint_huge"] & rules["c_carve_sfm"]
    base_doc = OUT / f"{tag}_scores.json"
    base = (json.loads(base_doc.read_text()) if base_doc.exists()
            else cmd_score(arm, raw_path, tag))
    vs = views(A, held_out(A))
    poses = tour_poses(None if arm == "ours" else sim3_between("ours", arm))
    tvs = [tour_view(k, p) for k, p in poses.items()]
    report = {"arm": arm, "splats": n, "box_lo": lo.round(3).tolist(), "box_hi": hi.round(3).tolist(),
              "margin_m": margin, "min_opacity": min_opacity,
              "huge_m": round(side * huge_frac, 3), "carve_seconds": round(carve_s, 1), "rules": {}}
    fd = _fd()
    with gpu_lock():
        base_tour = [fd.composite(r, TOUR_SIZE)[0] for r in
                     render_splat(raw_path.read_bytes(), tvs, TOUR_SIZE)]
    passing = []
    for name, keep in rules.items():
        if keep.all():
            report["rules"][name] = {"dropped": 0}
            continue
        sub = raw.subset(keep)
        data = SPZ.encode(sub)
        p = WORK / tag / f"clean_{name}.spz.bin"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        rows = score_views(data, vs)
        pr = paired_rows(base["rows"], rows)
        with gpu_lock():
            tour = [fd.composite(r, TOUR_SIZE)[0] for r in render_splat(data, tvs, TOUR_SIZE)]
        changed = [float((np.abs(a - b).max(2) > 0.1).mean()) for a, b in zip(base_tour, tour)]
        ok = (pr["psnr"]["mean_b_minus_a"] >= -0.02 and pr["lpips"]["mean_b_minus_a"] <= 0.002
              and max(changed) >= 0.002)
        report["rules"][name] = {"dropped": int(n - keep.sum()),
                                 "dropped_pct": round(100 * (n - keep.sum()) / n, 2),
                                 "spz_mb": round(len(data) / 2**20, 2),
                                 "paired_vs_raw": {k: pr[k] for k in KEYS if k in pr},
                                 "tour_pixels_changed": dict(zip(TOUR, np.round(changed, 4))),
                                 "keeps_heldout": ok}
        for k, img in zip(TOUR, tour, strict=True):
            row = Image.new("RGB", (2 * SHEET_W, int(SHEET_W * TOUR_SIZE[1] / TOUR_SIZE[0])))
            row.paste(_tile(base_tour[list(TOUR).index(k)], f"raw: {k}"), (0, 0))
            row.paste(_tile(img, f"{name}: {k}"), (SHEET_W, 0))
            row.save(WORK / tag / f"clean_{name}_{k}.jpg", quality=88)
        if ok and name != "abc":
            passing.append(name)
        print(name, json.dumps(report["rules"][name]["paired_vs_raw"].get("psnr")), flush=True)
    keep = np.ones(n, bool)
    for name in passing:
        keep &= rules[name]
    report["passing_rules"] = passing
    if passing:
        out = raw_path.parent / "clean.spz.bin"
        out.write_bytes(SPZ.encode(raw.subset(keep)))
        report["clean_spz"] = str(out)
        report["clean_splats"] = int(keep.sum())
    (OUT / f"{tag}_cleanup.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "rules"}, indent=1))


# ── stand-in (harness check) ───────────────────────────────────────────────────────────────────


def cmd_standin(arm: str):
    """The arm's seed points as small round splats: NOT a room, only a check that the cameras,
    the frame and the renderer line up (a seed drawn from a training photo's pose must land on
    the keypoint that photo observed it at)."""
    from scipy.spatial import cKDTree

    from litereality_agent.models.splat import spz as SPZ

    A = load_arm(arm)
    P = cb.read_points(A["root"] / "sparse/0/points3D.bin")
    X = P["xyz"].astype(np.float32)
    d, _ = cKDTree(X).query(X, k=4)
    sig = np.clip(0.6 * d[:, 3], 0.004, 0.04).astype(np.float32)
    n = len(X)
    sp = SPZ.Splats(X, np.repeat(sig[:, None], 3, 1), np.tile(np.float32([0, 0, 0, 1]), (n, 1)),
                    P["rgb"].astype(np.float32) / 255.0, np.full(n, 0.95, np.float32))
    out = RUNS / f"_standin_{arm}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "raw.spz.bin").write_bytes(SPZ.encode(sp))
    (out / "README.txt").write_text("Seed points as splats: a renderer/camera check, NOT a "
                                    "trained room. scripts/cubicle/eval_rooms.py standin\n")
    # keypoint check on 3 training photos: alpha at the observed keypoints vs 25 px away
    names = training_names(A)
    pick = [names[i] for i in np.linspace(0, len(names) - 1, 3).round().astype(int)]
    vs = views(A, pick)
    size = tuple(vs[0].full)
    with gpu_lock():
        rgba = render_splat((out / "raw.spz.bin").read_bytes(), vs, size)
    ids = set(P["id"].tolist())
    check = []
    for name, v, r in zip(pick, vs, rgba, strict=True):
        img = A["images"][name]
        ok = np.array([p in ids for p in img["pid"]]) & (img["pid"] >= 0)
        xy = img["xy"][ok]
        alpha = r[..., 3].astype(float) / 255

        def at(q):
            q = np.round(q - 0.5).astype(int)
            m = (q[:, 0] >= 0) & (q[:, 1] >= 0) & (q[:, 0] < size[0]) & (q[:, 1] < size[1])
            return float((alpha[q[m, 1], q[m, 0]] > 0.5).mean())

        check.append({"image": name, "keypoints": int(ok.sum()), "alpha_at_keypoints": at(xy),
                      "alpha_25px_right": at(xy + [25, 0]), "alpha_25px_down": at(xy + [0, 25]),
                      "alpha_mean": float(alpha.mean())})
        print(check[-1])
    (OUT / f"standin_{arm}_check.json").write_text(json.dumps(check, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("score")
    p.add_argument("arm")
    p.add_argument("--spz", type=Path)
    p.add_argument("--tag")
    p = sub.add_parser("paired")
    p.add_argument("a")
    p.add_argument("b")
    sub.add_parser("phone-align")
    p = sub.add_parser("tour")
    p.add_argument("arms", nargs="+")
    p.add_argument("--tags", nargs="+")
    p.add_argument("--spz", nargs="+")
    p.add_argument("--phone", action="store_true")
    p = sub.add_parser("clean")
    p.add_argument("arm")
    p.add_argument("--margin", type=float, default=0.15)
    p.add_argument("--min-opacity", type=float, default=0.05)
    p.add_argument("--huge-frac", type=float, default=0.1)
    p.add_argument("--spz", type=Path)
    p.add_argument("--tag")
    p = sub.add_parser("standin")
    p.add_argument("arm")
    a = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    if a.cmd == "score":
        cmd_score(a.arm, a.spz, a.tag)
    elif a.cmd == "paired":
        cmd_paired(a.a, a.b)
    elif a.cmd == "phone-align":
        cmd_phone_align()
    elif a.cmd == "tour":
        cmd_tour(a.arms, a.tags, a.phone, a.spz)
    elif a.cmd == "clean":
        cmd_clean(a.arm, a.margin, a.min_opacity, a.huge_frac, a.spz, a.tag)
    elif a.cmd == "standin":
        cmd_standin(a.arm)


if __name__ == "__main__":
    main()
