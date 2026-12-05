"""Generative telepresence prototype on Modal (`litereality-genpresence`): render the guide (room
splats + a posed LHM++ body seated on a chair, with shading and a contact shadow) and run the
video generators on it. Every product goes to the Volume `litereality-genpresence` under
/data/<run>/ so the GPU steps chain without round trips through the laptop.

    env -u MODAL_TOKEN_ID -u MODAL_TOKEN_SECRET uv run --frozen modal run --env main \
        scripts/gen_presence/modal_app.py::scout          # candidate room views, one still each
    ... modal_app.py::guide --run r1 --chair Chair2 ...  # the full guide video set

Room: the live "big cubicle room" bundle (splats/atrium_stray on litereality-roomcall-scenes,
read only, never written).
"""
from __future__ import annotations

import io
import json
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
APP = "litereality-genpresence"
app = modal.App(APP)
data_vol = modal.Volume.from_name("litereality-genpresence", create_if_missing=True)
scenes_vol = modal.Volume.from_name("litereality-roomcall-scenes")
models_vol = modal.Volume.from_name("litereality-genpresence-models", create_if_missing=True)

CUDA_IMAGE = "nvidia/cuda:12.4.1-devel-ubuntu22.04"
render_image = (
    modal.Image.from_registry(CUDA_IMAGE, add_python="3.10")
    .apt_install("ffmpeg", "libgl1", "libglib2.0-0")
    .pip_install("torch==2.4.1", "torchvision==0.19.1",
                 index_url="https://download.pytorch.org/whl/cu124")
    .pip_install("gsplat==1.5.3+pt24cu124", extra_index_url="https://docs.gsplat.studio/whl/pt24cu124")
    .pip_install("numpy<2", "packaging", "jaxtyping", "rich", "opencv-python-headless==4.10.0.84", "imageio==2.36.0",
                 "imageio-ffmpeg==0.5.1")
    .add_local_file(REPO / "src/litereality_agent/models/splat/spz.py", "/opt/gp/spz.py")
    .add_local_file(REPO / "src/litereality_agent/room_ops/roomcall/avatar_format.py",
                    "/opt/gp/avatar_format.py")
    .add_local_file(HERE / "pose.py", "/opt/gp/pose.py")
    .add_local_file(HERE / "guide_post.py", "/opt/gp/guide_post.py")
)
SCENES = "/scenes"
DATA = "/data"


def look_at(eye, target):
    import numpy as np
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    fwd = target - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    pose = np.eye(4)
    pose[:3, :3] = np.stack([right, up, -fwd], 1)
    pose[:3, 3] = eye
    return pose


class Scene:
    """Room + chairs on the GPU, and an LHM++ body that can be posed per frame."""

    def __init__(self, bodies: dict, lrav: bytes | None):
        import sys
        sys.path.insert(0, "/opt/gp")
        import numpy as np
        import torch
        import avatar_format as af
        import spz
        root = Path(SCENES) / "splats" / "atrium_stray"
        meta = json.loads((root / "splat.json").read_text())
        parts = [spz.decode((root / meta["room"]).read_bytes())]
        for name, f in meta["bodies"].items():
            b = bodies[name]
            parts.append(spz.decode((root / f).read_bytes()).transformed(np.array(b["R"]),
                                                                       np.array(b["t"])))
        S = spz.Splats.concat(parts)
        dev = "cuda"
        self.np, self.torch, self.dev = np, torch, dev
        self.SH_C0 = spz.SH_C0
        dc = (S.colors - 0.5) / spz.SH_C0
        sh = np.concatenate([dc[:, None], S.sh], 1) if S.sh is not None else dc[:, None]
        self.room = dict(
            means=torch.tensor(S.positions, dtype=torch.float32, device=dev),
            quats=torch.tensor(S.rotations[:, [3, 0, 1, 2]], dtype=torch.float32, device=dev),
            scales=torch.tensor(S.scales, dtype=torch.float32, device=dev),
            opacities=torch.tensor(S.opacities, dtype=torch.float32, device=dev),
            sh=torch.tensor(sh, dtype=torch.float32, device=dev))
        self.K = sh.shape[1]
        self.room_pos = S.positions
        self.room_rgb = S.colors
        self.avatar = af.unpack(lrav) if lrav else None
        if self.avatar is not None:
            a = self.avatar
            self.a_pos = torch.tensor(a.positions, dtype=torch.float32, device=dev)
            self.a_rot = torch.tensor(a.rotations, dtype=torch.float32, device=dev)  # xyzw
            self.a_scale = torch.tensor(a.scales, dtype=torch.float32, device=dev)
            self.a_rgb = torch.tensor(a.colors[:, :3] / 255.0, dtype=torch.float32, device=dev)
            self.a_op = torch.tensor(a.colors[:, 3] / 255.0, dtype=torch.float32, device=dev)
            self.a_j = torch.tensor((a.skin >> 8).astype(np.int64), device=dev)
            self.a_w = torch.tensor((a.skin & 0xFF) / 255.0, dtype=torch.float32, device=dev)
            self.a_w = self.a_w / self.a_w.sum(1, keepdim=True).clamp(min=1e-6)

    # -------------------------------------------------------------- posing
    def pose_avatar(self, local, M):
        """World-space avatar splats for one frame: local (J,3) rotvecs, M 4x4 canon->world."""
        import pose as P
        np, torch = self.np, self.torch
        a = self.avatar
        Pj, G = P.joint_positions(local, a.parents, a.rest)
        A = np.einsum("ij,njk->nik", M[:3, :3], G)                      # world rotation per joint
        b = (M[:3, :3] @ (Pj - np.einsum("njk,nk->nj", G, a.rest)).T).T + M[:3, 3]
        At = torch.tensor(A, dtype=torch.float32, device=self.dev)
        bt = torch.tensor(b, dtype=torch.float32, device=self.dev)
        Aw = (At[self.a_j] * self.a_w[..., None, None]).sum(1)          # (N,3,3)
        bw = (bt[self.a_j] * self.a_w[..., None]).sum(1)
        pos = torch.einsum("nij,nj->ni", Aw, self.a_pos) + bw
        qj = torch.tensor(np.stack([P.mat_to_quat(r) for r in A]), dtype=torch.float32,
                          device=self.dev)                               # xyzw per joint
        q = quat_mul(qj[self.a_j[:, 0]], self.a_rot)
        joints_w = (M[:3, :3] @ Pj.T).T + M[:3, 3]
        return pos, q, joints_w, Aw

    # -------------------------------------------------------------- one frame
    def render(self, c2w_gl, K, W, H, avatar=None, shade=None, shadow=None, gain=(1, 1, 1),
               layers=("rgb", "bg", "mask", "depth")):
        """avatar = (pos, q_xyzw, joints_world, Aw) or None."""
        from gsplat import rasterization
        np, torch = self.np, self.torch
        dev = self.dev
        r = self.room
        means, quats, scales, opac, sh = [r["means"]], [r["quats"]], [r["scales"]], [r["opacities"]], [r["sh"]]
        kind = [torch.zeros(len(r["means"]), device=dev)]
        if avatar is not None and shadow is not None:
            sm, sq, ss, so = shadow
            means.append(sm); quats.append(sq); scales.append(ss); opac.append(so)
            sh.append(self._flat_sh(torch.zeros(len(sm), 3, device=dev)))
            kind.append(torch.zeros(len(sm), device=dev))
        n_bg = sum(len(m) for m in means)
        if avatar is not None:
            pos, q, joints_w, Aw = avatar
            rgb = self.a_rgb * torch.tensor(gain, dtype=torch.float32, device=dev)
            if shade is not None:
                rgb = rgb * shade[:, None]
            means.append(pos); quats.append(q[:, [3, 0, 1, 2]]); scales.append(self.a_scale)
            opac.append(self.a_op); sh.append(self._flat_sh(rgb.clamp(0, 1)))
            kind.append(torch.ones(len(pos), device=dev))
        c2w = np.asarray(c2w_gl, float) @ np.diag([1, -1, -1, 1.0])
        view = torch.tensor(np.linalg.inv(c2w), dtype=torch.float32, device=dev)[None]
        Kt = torch.tensor(K, dtype=torch.float32, device=dev)[None]
        out = {}
        allm, allq, alls, allo, allsh = (torch.cat(x) for x in (means, quats, scales, opac, sh))
        kind = torch.cat(kind)

        def go(sel, colors, deg, mode):
            img, alpha, _ = rasterization(allm[sel], allq[sel], alls[sel], allo[sel], colors,
                                          view, Kt, W, H, sh_degree=deg, near_plane=0.05,
                                          render_mode=mode, rasterize_mode="antialiased",
                                          packed=False)
            return img[0], alpha[0, ..., 0]
        deg = int(round(self.K ** 0.5)) - 1
        everything = torch.ones(len(allm), dtype=torch.bool, device=dev)
        if "rgb" in layers:
            img, _ = go(everything, allsh, deg, "RGB+ED")
            out["rgb"] = img[..., :3].clamp(0, 1)
            out["depth"] = img[..., 3]
        if "bg" in layers:
            sel = torch.arange(len(allm), device=dev) < n_bg
            img, _ = go(sel, allsh[sel], deg, "RGB")
            out["bg"] = img.clamp(0, 1)
        if "mask" in layers and avatar is not None:
            col = kind[:, None].repeat(1, 3)
            img, _ = go(everything, col, None, "RGB")
            out["mask"] = img[..., 0].clamp(0, 1)
        return {k: v.float().cpu().numpy() for k, v in out.items()}

    def _flat_sh(self, rgb):
        torch = self.torch
        out = torch.zeros(len(rgb), self.K, 3, device=self.dev)
        out[:, 0] = (rgb - 0.5) / self.SH_C0
        return out

    # -------------------------------------------------------------- light, shading, shadow
    def light_dir(self, centre, radius=4.0):
        """Direction from `centre` to the brightest splats above it (the ceiling lights)."""
        np = self.np
        p, c = self.room_pos, self.room_rgb
        lum = c @ np.array([0.2126, 0.7152, 0.0722])
        sel = (np.linalg.norm(p[:, :2] - centre[:2], axis=1) < radius) & (p[:, 2] > centre[2] + 0.8)
        top = sel & (lum > np.quantile(lum[sel], 0.995))
        d = p[top].mean(0) - centre
        return d / np.linalg.norm(d), int(top.sum())

    def shading(self, pos, Aw, joints_w, light, ambient=0.72):
        torch = self.torch
        # each splat's normal: its shortest axis, turned by the skinning; pointed away from
        # the joint it hangs on
        idx = self.a_scale.argmin(1)
        q = self.a_rot
        R0 = quat_to_mat_t(q)                                            # (N,3,3) canon
        n = R0[torch.arange(len(q)), :, idx]
        n = torch.einsum("nij,nj->ni", Aw, n)
        jw = torch.tensor(joints_w, dtype=torch.float32, device=self.dev)[self.a_j[:, 0]]
        flip = ((pos - jw) * n).sum(1) < 0
        n[flip] = -n[flip]
        n = n / n.norm(dim=1, keepdim=True).clamp(min=1e-6)
        l = torch.tensor(light, dtype=torch.float32, device=self.dev)
        return ambient + (1 - ambient) * (n @ l).clamp(min=0) * 1.15

    def shadow(self, pos, light, floor_z, seat=None, every=3, opacity=0.012, size=0.05):
        torch = self.torch
        p = pos[::every]
        l = torch.tensor(light, dtype=torch.float32, device=self.dev)
        z = torch.full((len(p),), floor_z + 0.004, device=self.dev)
        if seat is not None:
            lo, hi, sz = seat
            inside = ((p[:, 0] > lo[0]) & (p[:, 0] < hi[0]) & (p[:, 1] > lo[1]) & (p[:, 1] < hi[1])
                      & (p[:, 2] > sz))
            z = torch.where(inside, torch.full_like(z, sz + 0.012), z)
        t = (p[:, 2] - z) / l[2].clamp(min=0.2)
        sm = torch.stack([p[:, 0] - l[0] * t, p[:, 1] - l[1] * t, z], 1)
        ss = torch.tensor([size, size, 0.002], device=self.dev).repeat(len(p), 1)
        sq = torch.tensor([1.0, 0, 0, 0], device=self.dev).repeat(len(p), 1)
        so = torch.full((len(p),), opacity, device=self.dev)
        return sm, sq, ss, so


def quat_mul(a, b):
    import torch
    ax, ay, az, aw = a.unbind(-1)
    bx, by, bz, bw = b.unbind(-1)
    return torch.stack([aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw,
                        aw * bw - ax * bx - ay * by - az * bz], -1)


def quat_to_mat_t(q):
    import torch
    q = q / q.norm(dim=-1, keepdim=True)
    x, y, z, w = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
                       -1).reshape(*q.shape[:-1], 3, 3)


def seat_pose(scene, local0, chair, back=0.07, lift=0.0):
    """Canonical->world transform putting the posed pelvis on `chair` and the lowest thigh
    splat on the seat; knee angle chosen so the soles reach the floor."""
    import sys
    sys.path.insert(0, "/opt/gp")
    import numpy as np
    import pose as P
    a = scene.avatar
    seat, front, floor = np.array(chair["seat"]), np.array(chair["front"]), chair["floor"]
    best = None
    for knee in np.linspace(1.2, 1.65, 10):
        loc = local0.copy()
        for j, v in P.seated_legs(knee=knee).items():
            loc[j] = v
        M = P.seat_transform(seat, front, (back, 0.0), a.rest[0])
        pos, _, _, _ = scene.pose_avatar(loc, M)
        pos = pos.cpu().numpy()
        thigh = (np.isin(a.skin[:, 0] >> 8, [0, 1, 2]))
        dz = seat[2] - pos[thigh, 2].min() + lift       # lift so the thighs rest on the seat
        sole = pos[:, 2].min() + dz
        err = abs(sole - (floor + 0.01))
        if best is None or err < best[0]:
            best = (err, knee, dz)
    _, knee, dz = best
    M = P.seat_transform(seat, front, (back, 0.0), a.rest[0])
    M[2, 3] += dz
    return M, float(knee)


def encode_jpg(x, q=93):
    import cv2
    import numpy as np
    ok, b = cv2.imencode(".jpg", cv2.cvtColor((np.clip(x, 0, 1) * 255).astype(np.uint8),
                                              cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
    return b.tobytes()


@app.function(image=render_image, gpu="L40S", timeout=1800,
              volumes={SCENES: scenes_vol, DATA: data_vol})
def scout_views(bodies: dict, lrav: bytes, local0: list, views: list[dict], W: int = 832,
                H: int = 480, f: float = 560.0) -> list[bytes]:
    import numpy as np
    scene = Scene(bodies, lrav)
    out = []
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
    cache = {}
    for v in views:
        ch = v["chair"]
        if ch not in cache:
            M, knee = seat_pose(scene, np.array(local0), bodies["_chairs"][ch])
            loc = np.array(local0)
            import pose as P
            for j, r in P.seated_legs(knee=knee).items():
                loc[j] = r
            av = scene.pose_avatar(loc, M)
            cache[ch] = av
        r = scene.render(look_at(v["eye"], v["look"]), K, W, H, avatar=cache[ch],
                         layers=("rgb",))
        out.append(encode_jpg(r["rgb"]))
    return out


@app.function(image=render_image, gpu="L40S", timeout=3600,
              volumes={SCENES: scenes_vol, DATA: data_vol})
def render_guide(run: str, bodies: dict, lrav: bytes, local: bytes, chair: str, eye: list,
                 look: list, W: int = 1280, H: int = 720, f: float = 860.0, gain=(1, 1, 1),
                 ambient: float = 0.72, shadow_opacity: float = 0.012,
                 no_shade: bool = False) -> dict:
    """Render every frame: rgb (room + body + shadow), bg (room + shadow), mask, depth, and the
    body's joints in the image. Writes /data/<run>/render.npz-style frame folders."""
    import sys
    sys.path.insert(0, "/opt/gp")
    import numpy as np
    import pose as P
    t0 = time.time()
    scene = Scene(bodies, lrav)
    loc = np.load(io.BytesIO(local))
    ch = bodies["_chairs"][chair]
    M, knee = seat_pose(scene, loc[0], ch)
    for j, r in P.seated_legs(knee=knee).items():
        loc[:, j] = r
    light, nl = scene.light_dir(np.array(ch["seat"]))
    seat_box = (np.array(ch["lo"]) + 0.05, np.array(ch["hi"]) - 0.05, ch["seat"][2])
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
    c2w = look_at(eye, look)
    out = Path(DATA) / run
    (out / "rgb").mkdir(parents=True, exist_ok=True)
    (out / "bg").mkdir(exist_ok=True)
    (out / "mask").mkdir(exist_ok=True)
    import cv2
    depths, joints2d, times = [], [], []
    for t in range(len(loc)):
        ts = time.time()
        av = scene.pose_avatar(loc[t], M)
        pos, q, jw, Aw = av
        shade = None if no_shade else scene.shading(pos, Aw, jw, light, ambient)
        sh = scene.shadow(pos, light, ch["floor"], seat_box, opacity=shadow_opacity)
        r = scene.render(c2w, K, W, H, avatar=av, shade=shade, shadow=sh, gain=gain)
        scene.torch.cuda.synchronize()
        times.append(time.time() - ts)
        (out / "rgb" / f"{t:04d}.jpg").write_bytes(encode_jpg(r["rgb"], 95))
        (out / "bg" / f"{t:04d}.jpg").write_bytes(encode_jpg(r["bg"], 95))
        cv2.imwrite(str(out / "mask" / f"{t:04d}.png"), (r["mask"] * 255).astype(np.uint8))
        depths.append(cv2.resize(r["depth"], (W // 2, H // 2)).astype(np.float16))
        # keypoints to pixels (OpenCV camera)
        kc = P.keypoints(loc[t], scene.avatar.parents, scene.avatar.rest)
        kw = (M[:3, :3] @ kc.T).T + M[:3, 3]
        w2c = np.linalg.inv(c2w @ np.diag([1, -1, -1, 1.0]))
        pc = (w2c[:3, :3] @ kw.T).T + w2c[:3, 3]
        uv = (K @ pc.T).T
        joints2d.append(np.concatenate([uv[:, :2] / uv[:, 2:3], pc[:, 2:3]], 1))
    np.savez_compressed(out / "render.npz", depth=np.stack(depths), joints2d=np.stack(joints2d),
                        K=K, c2w=c2w, M=M, light=light, knee=knee, local=loc)
    data_vol.commit()
    return {"frames": len(loc), "light": light.tolist(), "light_splats": nl, "knee": knee,
            "render_ms_median": 1000 * float(np.median(times)), "total_s": time.time() - t0}


@app.function(image=render_image, timeout=3600, volumes={DATA: data_vol}, cpu=4)
def build_guide(run: str, clip: bytes, track: bytes, fps: float, face: bool = True) -> dict:
    """CPU: real face composited onto the body's head, skeleton / normal / depth maps, mp4s."""
    import sys
    sys.path.insert(0, "/opt/gp")
    import guide_post
    data_vol.reload()
    res = guide_post.build(Path(DATA) / run, clip, track, fps, face=face)
    data_vol.commit()
    return res


def swivel(bodies: dict, chair: str, toward) -> dict:
    """Turn a chair about the vertical axis through its seat so its sitter faces `toward`."""
    import copy
    import numpy as np
    b = copy.deepcopy(bodies)
    c = b["_chairs"][chair]
    seat = np.array(c["seat"])
    f0 = np.array(c["front"]) / np.linalg.norm(c["front"])
    f1 = np.array(toward[:2], float) - seat[:2]
    f1 /= np.linalg.norm(f1)
    ang = np.arctan2(f1[1], f1[0]) - np.arctan2(f0[1], f0[0])
    Rz = np.array([[np.cos(ang), -np.sin(ang), 0], [np.sin(ang), np.cos(ang), 0], [0, 0, 1.0]])
    R, t = np.array(b[chair]["R"]), np.array(b[chair]["t"])
    piv = np.array([seat[0], seat[1], 0.0])
    b[chair]["R"] = (Rz @ R).tolist()
    b[chair]["t"] = (Rz @ (t - piv) + piv).tolist()
    c["front"] = f1.tolist()
    r = 0.22                                     # seat footprint for the contact shadow
    c["lo"] = [seat[0] - r, seat[1] - r, c["lo"][2]]
    c["hi"] = [seat[0] + r, seat[1] + r, c["hi"][2]]
    return b


@app.local_entrypoint()
def scout(lrav: str = "run/gen_presence/bernadette.lrav", local: str = "run/gen_presence/local.npy",
          out: str = "run/gen_presence/dbg/scout.jpg", frame: int = 60, chair: str = "Chair1",
          eyes: str = "0.5,0.4;0.6,0.0;0.3,-0.3;-0.3,-0.6;0.9,0.3;0.2,0.9", height: float = 1.25,
          toward: str = ""):
    import numpy as np
    from PIL import Image, ImageDraw
    bodies0 = json.loads((HERE / "room_atrium_stray.json").read_text())
    loc = np.load(local)[frame]
    c = bodies0["_chairs"][chair]
    seat = np.array(c["seat"])
    views, tiles = [], []
    for e in eyes.split(";"):
        x, y = map(float, e.split(","))
        eye = [x, y, c["floor"] + height]
        b = swivel(bodies0, chair, [float(v) for v in toward.split(",")] if toward else eye)
        look = (seat + np.array([0, 0, 0.3])).tolist()
        v = {"chair": chair, "eye": eye, "look": look}
        img = scout_views.remote(b, Path(lrav).read_bytes(), loc.tolist(), [v])[0]
        views.append(v)
        tiles.append(Image.open(io.BytesIO(img)))
    w, h = tiles[0].size
    sheet = Image.new("RGB", (w * 3, h * (-(-len(tiles) // 3))))
    for i, (im, v) in enumerate(zip(tiles, views)):
        ImageDraw.Draw(im).text((6, 6), f"{i} eye {v['eye'][:2]}", fill=(255, 0, 0))
        sheet.paste(im, ((i % 3) * w, (i // 3) * h))
    sheet.save(out, quality=88)
    json.dump(views, open(out.replace(".jpg", ".json"), "w"), indent=1)
    print(out)


@app.function(image=render_image, gpu="L40S", timeout=900,
              volumes={SCENES: scenes_vol, DATA: data_vol})
def debug_views(bodies: dict, lrav: bytes, views: list[dict], with_avatar: bool) -> list[bytes]:
    import numpy as np
    scene = Scene(bodies, lrav if with_avatar else None)
    K = np.array([[420.0, 0, 320], [0, 420.0, 240], [0, 0, 1.0]])
    out = []
    for v in views:
        av = None
        if with_avatar:
            M = np.eye(4)
            M[:3, :3] = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.0]])   # canon y-up -> z-up
            M[:3, 3] = v["look"]
            av = scene.pose_avatar(np.zeros((55, 3)), M)
            scene.room = {k: x[:1] for k, x in scene.room.items()}
        out.append(encode_jpg(scene.render(look_at(v["eye"], v["look"]), K, 640, 480, avatar=av,
                                           layers=("rgb",))["rgb"]))
    return out


@app.local_entrypoint()
def debug():
    from PIL import Image
    bodies = json.loads((HERE / "room_atrium_stray.json").read_text())
    views = [{"eye": [-0.8, -0.33, 0.1], "look": [-0.8 + 0.52, -0.33 + 0.85, -0.05]},
             {"eye": [0.4, 0.6, 0.1], "look": [-0.6, 0.6, -0.2]}]
    a = debug_views.remote(bodies, b"", views, False)
    b = debug_views.remote(bodies, (REPO / "run/gen_presence/bernadette.lrav").read_bytes(),
                           [{"eye": [0, -2.5, 0.0], "look": [0, 0, 0.0]}], True)
    ims = [Image.open(io.BytesIO(x)) for x in a + b]
    s = Image.new("RGB", (640 * len(ims), 480))
    for i, im in enumerate(ims):
        s.paste(im, (640 * i, 0))
    s.save(REPO / "run/gen_presence/dbg/debug.jpg")


def fetch(remote: str, local: Path) -> None:
    """Volume file -> laptop (small files only)."""
    local.parent.mkdir(parents=True, exist_ok=True)
    with open(local, "wb") as f:
        for chunk in data_vol.read_file(remote):
            f.write(chunk)


@app.local_entrypoint()
def guide(run: str = "g1", chair: str = "Chair1", eye: str = "1.1,0.3", height: float = 1.35,
          lrav: str = "run/gen_presence/bernadette.lrav", track: str = "run/gen_presence/track.npz",
          clip: str = "run/gen_presence/input/clip.mp4", f: float = 860.0, width: int = 1280,
          rows: int = 720, ambient: float = 0.72, shadow: float = 0.012, gain: str = "1,1,1",
          face: bool = True, look_up: float = 0.45):
    import sys
    import numpy as np
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(REPO / "src"))
    import pose as P
    from litereality_agent.room_ops.roomcall import avatar_format as af
    av = af.unpack(Path(lrav).read_bytes())
    tr = dict(np.load(track))
    r = P.retarget(tr, av.rest, av.parents)
    buf = io.BytesIO()
    np.save(buf, r["local"])
    bodies0 = json.loads((HERE / "room_atrium_stray.json").read_text())
    c = bodies0["_chairs"][chair]
    x, y = map(float, eye.split(","))
    e = [x, y, c["floor"] + height]
    bodies = swivel(bodies0, chair, e)
    look = (np.array(c["seat"]) + [0, 0, look_up]).tolist()
    res = render_guide.remote(run, bodies, Path(lrav).read_bytes(), buf.getvalue(), chair, e, look,
                              W=width, H=rows, f=f, gain=tuple(map(float, gain.split(","))),
                              ambient=ambient, shadow_opacity=shadow)
    print("render", res)
    res2 = build_guide.remote(run, Path(clip).read_bytes(), Path(track).read_bytes(),
                              float(tr["fps"]), face)
    print("guide", res2)
    for name in ("guide_rgb", "guide_face", "skel", "normal", "depth", "mask", "bg", "input",
                 "face_alpha"):
        fetch(f"{run}/{name}.mp4", REPO / f"run/gen_presence/{run}/{name}.mp4")
    print("fetched to", REPO / f"run/gen_presence/{run}")


@app.local_entrypoint()
def post(run: str = "g3", track: str = "run/gen_presence/track.npz",
         clip: str = "run/gen_presence/input/clip.mp4", face: bool = True,
         files: str = "guide_face,face_alpha"):
    """Re-run only the CPU guide step, then fetch the named mp4s."""
    import numpy as np
    tr = dict(np.load(track))
    print(build_guide.remote(run, Path(clip).read_bytes(), Path(track).read_bytes(),
                             float(tr["fps"]), face))
    for name in files.split(","):
        fetch(f"{run}/{name}.mp4", REPO / f"run/gen_presence/{run}/{name}.mp4")


@app.local_entrypoint()
def get(run: str = "g3", files: str = "sdv2_n06_s2"):
    for name in files.split(","):
        fetch(f"{run}/{name}.mp4", REPO / f"run/gen_presence/{run}/{name}.mp4")
        print("fetched", name)
