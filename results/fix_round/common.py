"""Shared helpers for the fix round's diagnosis: the served atrium (room + bodies at the corrected
physics poses, the door swung open on its hinge if asked), the room call's walking camera, a
persistent Spark-on-Metal render session (the room call's own SparkRenderer options, the
evaluate page `render_splat.html`), and the Mac's Metal render lock.

Room frame: MuJoCo, Z up, metres (atrium_1059's). The room call's camera: eye 1.6 m over the
floor (floor_z -1.2677), yaw about +Z (0 looks along +X), pitch > 0 up, no roll, vertical FOV 70.
"""
from __future__ import annotations

import base64
import contextlib
import http.server
import io
import json
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path.home() / "LiteReality"
RUNS = REPO / "run/atrium_stray_q"
LIVE = RUNS / "v2_door_fix"
POSEOPT = RUNS / "q_pose_opt_sh3"
SCAN = Path.home() / "LiteReality-scans/stray_atrium_q600"
OUT = REPO / "results/fix_round"
FLOOR_Z = -1.2677
EYE_Z = FLOOR_Z + 1.6
LOCK = Path("/Users/abyyworld/LiteReality-scans/quality/work/metal_render.lock")
DOOR = "Wall0_Door_0"
RENDER_PAGE = REPO / "src/litereality_agent/pipeline/evaluate/render_splat.html"
GL_METAL = ["--use-gl=angle", "--use-angle=metal", "--ignore-gpu-blocklist",
            "--enable-gpu-rasterization"]
Z_UP_TO_THREE = np.array([[1.0, 0, 0, 0], [0, 0, 1.0, 0], [0, -1.0, 0, 0], [0, 0, 0, 1.0]])


def spz():
    from litereality_agent.models.splat import spz as m
    return m


# ── the room ────────────────────────────────────────────────────────────────────────────────────


def served(bundle: Path = LIVE, door_rad: float = 0.0):
    """(Splats, part label per splat, part names, body poses): the bundle's room splat plus each
    body's splat at its pose in the corrected physics, as `score.served_splats`; the door's hinge
    joint set to `door_rad` first (0 = shut, positive opens it into the room)."""
    import mujoco

    m = spz()
    meta = json.loads((bundle / "splat.json").read_text())
    report = json.loads((bundle / "report.json").read_text())
    scene = report.get("corrected_scene") or report["scene"]
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    if door_rad:
        j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, DOOR + "_hinge")
        data.qpos[model.jnt_qposadr[j]] = door_rad
    mujoco.mj_forward(model, data)
    parts = [m.decode((bundle / meta["room"]).read_bytes())]
    names, poses = ["room"], {}
    for name, file in (meta.get("bodies") or {}).items():
        b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        R = np.asarray(data.xmat[b]).reshape(3, 3)
        t = np.asarray(data.xpos[b]).copy()
        local = m.decode((bundle / file).read_bytes())
        parts.append(local.transformed(R, t))
        names.append(name)
        poses[name] = (R, t)
    labels = np.concatenate([np.full(len(p), k, np.int8) for k, p in enumerate(parts)])
    return m.Splats.concat(parts), labels, names, poses


def raw(bundle: Path = POSEOPT):
    return spz().decode((bundle / "raw.spz.bin").read_bytes())


def encode(splats) -> bytes:
    return spz().encode(splats)


# ── the camera ──────────────────────────────────────────────────────────────────────────────────


def cam_pose(eye, yaw: float, pitch: float) -> np.ndarray:
    """Camera -> room (Z up), looking down its -Z with +Y up, no roll: the room call's walker."""
    f = np.array([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), np.sin(pitch)])
    r = np.cross(f, [0.0, 0.0, 1.0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    pose = np.eye(4)
    pose[:3, 0], pose[:3, 1], pose[:3, 2], pose[:3, 3] = r, u, -f, eye
    return pose


def projection(f: float, cx: float, cy: float, size, near=0.05, far=200.0) -> np.ndarray:
    w, h = size
    return np.array([[2 * f / w, 0, 1 - 2 * cx / w, 0], [0, 2 * f / h, 2 * cy / h - 1, 0],
                     [0, 0, -(far + near) / (far - near), -2 * far * near / (far - near)],
                     [0, 0, -1, 0]])


def three_cam(pose: np.ndarray, f: float, cx: float, cy: float, size) -> dict:
    world = Z_UP_TO_THREE @ pose
    return {"matrixWorld": world.T.reshape(-1).tolist(),
            "projection": projection(f, cx, cy, size).T.reshape(-1).tolist()}


def project(points: np.ndarray, pose: np.ndarray, f: float, cx: float, cy: float):
    """(n, 2) pixels (v down) and (n,) depth in front of the camera."""
    w2c = np.linalg.inv(pose)
    cam = points @ w2c[:3, :3].T + w2c[:3, 3]
    d = -cam[:, 2]
    safe = np.where(np.abs(d) > 1e-9, d, 1e-9)
    return np.column_stack([cx + f * cam[:, 0] / safe, cy - f * cam[:, 1] / safe]), d


# ── rendering ───────────────────────────────────────────────────────────────────────────────────


@contextlib.contextmanager
def metal_lock(wait_s: float = 30.0, label: str = ""):
    """The Mac's one-at-a-time GPU render lock (mkdir is atomic)."""
    t0 = time.time()
    while True:
        try:
            LOCK.mkdir()
            break
        except FileExistsError:
            print(f"  metal lock busy ({time.time() - t0:.0f} s), waiting {wait_s:.0f} s",
                  flush=True)
            time.sleep(wait_s)
    try:
        (LOCK / "owner").write_text(f"fix_round diagnose {label} {time.ctime()}\n")
        yield
    finally:
        with contextlib.suppress(OSError):
            (LOCK / "owner").unlink()
        with contextlib.suppress(OSError):
            LOCK.rmdir()


class _Quiet(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass


@contextlib.contextmanager
def serve(routes: dict[str, bytes]):
    page = RENDER_PAGE.read_bytes()

    class Handler(_Quiet):
        def do_GET(self):  # noqa: N802
            route = self.path.split("?", 1)[0]
            if route in ("/", "/index.html"):
                body, ctype = page, "text/html"
            elif route in routes:
                body, ctype = routes[route], "application/octet-stream"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


def spark_options() -> dict:
    from litereality_agent.pipeline.evaluate import fidelity
    return fidelity.room_call_spark_options()


@contextlib.contextmanager
def spark_session(routes: dict[str, bytes], label: str = "", lock: bool = True):
    """Yields render(route, cams, size, settle_ms=0) -> list of (h, w, 4) uint8, from one
    Chromium page on Metal with the room call's SparkRenderer options."""
    from playwright.sync_api import sync_playwright

    opts = spark_options()
    cm = metal_lock(label=label) if lock else contextlib.nullcontext()
    with cm, serve(routes) as base, sync_playwright() as pw:
        browser = pw.chromium.launch(args=GL_METAL, headless=True)
        try:
            page = browser.new_page(viewport={"width": 1600, "height": 1600})
            page.set_default_timeout(600_000)
            page.goto(base + "/")
            page.wait_for_function("window.renderReady === true", timeout=120_000)

            def render(route, cams, size, settle_ms=0):
                out = []
                for i in range(0, len(cams), 6):
                    job = {"glb": route, "width": int(size[0]), "height": int(size[1]),
                           "views": cams[i:i + 6], "spark": opts, "settleMs": settle_ms}
                    for url in page.evaluate("job => window.renderViews(job)", job):
                        png = base64.b64decode(url.split(",", 1)[1])
                        with Image.open(io.BytesIO(png)) as im:
                            out.append(np.asarray(im.convert("RGBA")))
                return out

            yield render
        finally:
            browser.close()


BG = np.array([0xDF, 0xE5, 0xE8], float) / 255.0     # the call's light-theme background


def over_bg(rgba: np.ndarray) -> np.ndarray:
    a = rgba[..., 3:4].astype(float) / 255.0
    return rgba[..., :3].astype(float) / 255.0 * a + BG * (1 - a)


def save_jpg(arr: np.ndarray, path: Path, quality: int = 92) -> None:
    Image.fromarray(np.clip(arr * 255 + 0.5, 0, 255).astype(np.uint8)).save(path, quality=quality)
