"""The progressive pseudo-view update with NVIDIA Fixer (scripts/quality/fixer_app.py, deployed as
`litereality-fixer`) and coverage-aware targets, in place of Difix (litereality_difix.py switches
to this class when LR_REPAIR=fixer).

Each round (at a step of `--difix-steps`):
  1. Observation map: every Gaussian's nearest distance to a training camera that saw it (its
     depth there matched the rendered depth); never seen = far away (100 m).
  2. Each novel pose (walkthrough poses on the free floor at eye height, upright, 1024 x 576) is
     rendered: colour, alpha, depth and the alpha-blended observation distance.
  3. Fixer repairs all renders in one remote call (pretrained weights, one step).
  4. The target keeps the splat's own colours where the photos saw the surface from as close
     as this view (w = 0) and takes Fixer's where the view is much closer or the surface was
     never seen (w = 1): low frequencies blend by w (holes and unseen: Fixer's), high
     frequencies by max(w, HF_MIN) (Fixer's sharper detail everywhere), and a chroma guard
     keeps the render's hue wherever Fixer shifts it on a covered surface (no wall stains).
The novel set replaces the last round's; `sample()` (DifixLoop's) mixes them into training.
"""
from __future__ import annotations

import io
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from litereality_difix import DifixLoop as _Base

W, H = int(os.environ.get("LR_W", "1024")), int(os.environ.get("LR_H", "576"))
FOCAL = 731.0 * W / 1024          # 70 degrees across, close to the phone's
HF_MIN = float(os.environ.get("LR_HF_MIN", "0.85"))
# Fixer's low frequencies on covered surfaces too (its clean-up of blotches and streaks is mostly
# there); the LPIPS gate and the chroma guard still keep the render where Fixer invents or tints.
WL_MIN = float(os.environ.get("LR_WL_MIN", "0.6"))
NEAR, FAR = float(os.environ.get("LR_W_NEAR", "0.7")), float(os.environ.get("LR_W_FAR", "1.3"))
CHROMA = float(os.environ.get("LR_CHROMA", "0.05"))
# Fixer sometimes invents content (a chair seen from 0.4 m became a car tyre): 96 px patches
# whose LPIPS to the render passes LP_HI keep the render; views whose 90th percentile patch
# passes LP_VIEW are dropped (measured on the walkthrough: clean-ups <= 0.33, inventions 0.37+).
LP_LO, LP_HI = float(os.environ.get("LR_LP_LO", "0.30")), float(os.environ.get("LR_LP_HI", "0.40"))
LP_VIEW = float(os.environ.get("LR_LP_VIEW", "0.33"))
PATCH = 96 * W // 1024
SIGMA = 5.0


def _blur(x: torch.Tensor, sigma: float = SIGMA) -> torch.Tensor:
    """[H, W, C] gaussian blur (reflect padding)."""
    r = int(3 * sigma)
    k = torch.exp(-torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) ** 2 / (2 * sigma ** 2))
    k = k / k.sum()
    c = x.shape[-1]
    y = x.permute(2, 0, 1)[None]
    y = F.conv2d(F.pad(y, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1).expand(c, 1, 1, -1),
                 groups=c)
    y = F.conv2d(F.pad(y, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1).expand(c, 1, -1, 1),
                 groups=c)
    return y[0].permute(1, 2, 0)


def _lpips_net(dev):
    try:
        from torchmetrics.functional.image.lpips import _NoTrainLpips
        return _NoTrainLpips(net="alex").to(dev).eval()
    except ImportError:  # older torchmetrics: the metric's own network
        from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity as L
        return L(net_type="alex").net.to(dev).eval()


def patch_lpips(net, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """[H, W, 3] in [0, 1] -> [H // PATCH, W // PATCH] LPIPS of each patch."""
    h, w = a.shape[0] // PATCH, a.shape[1] // PATCH

    def tiles(x):
        x = x[:h * PATCH, :w * PATCH].permute(2, 0, 1)
        return x.unfold(1, PATCH, PATCH).unfold(2, PATCH, PATCH).permute(1, 2, 0, 3, 4) \
            .reshape(h * w, 3, PATCH, PATCH)
    return net(tiles(a) * 2 - 1, tiles(b) * 2 - 1).reshape(h, w)


class FixerLoop(_Base):
    def __init__(self, runner, cfg) -> None:
        super().__init__(runner, cfg)
        self.K = np.array([[FOCAL, 0, W / 2], [0, FOCAL, H / 2], [0, 0, 1]], np.float32)
        self.width, self.height = W, H
        self.fixer = None
        print(f"[fixer] {W}x{H}, hf_min {HF_MIN}, wl_min {WL_MIN}, w near/far {NEAR}/{FAR}, chroma {CHROMA}",
              flush=True)

    @torch.no_grad()
    def observed(self) -> torch.Tensor:
        """Per Gaussian: the nearest training-camera distance it was seen from (100 = never)."""
        runner, cfg, parser = self.runner, self.cfg, self.runner.parser
        dev = runner.device
        means = runner.splats["means"]
        best = torch.full((len(means),), 100.0, device=dev)
        idx = np.asarray(runner.trainset.indices)
        for i in idx:
            cam = parser.camera_ids[i]
            w0, h0 = parser.imsize_dict[cam]
            s = 4
            K = torch.from_numpy(np.asarray(parser.Ks_dict[cam], np.float32)).to(dev).clone()
            K[:2] /= s
            w, h = w0 // s, h0 // s
            c2w = torch.from_numpy(np.asarray(parser.camtoworlds[i], np.float32)).to(dev)
            out, alpha, _ = runner.rasterize_splats(
                camtoworlds=c2w[None], Ks=K[None], width=w, height=h, sh_degree=0,
                near_plane=cfg.near_plane, far_plane=cfg.far_plane, render_mode="ED")
            depth = out[0, ..., 0] / alpha[0, ..., 0].clamp_min(1e-6)
            x = (means - c2w[:3, 3]) @ c2w[:3, :3]
            z = x[:, 2]
            u = (K[0, 0] * x[:, 0] / z.clamp_min(1e-6) + K[0, 2]).long()
            v = (K[1, 1] * x[:, 1] / z.clamp_min(1e-6) + K[1, 2]).long()
            ok = (z > 0.05) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
            sel = ok.nonzero()[:, 0]
            d = depth[v[sel], u[sel]]
            vis = sel[z[sel] < d * 1.05 + 0.03]
            best[vis] = torch.minimum(best[vis], z[vis])
        print(f"[fixer] observed: {float((best < 100).float().mean()):.3f} of the Gaussians seen; "
              f"median nearest {float(best[best < 100].median()):.2f} m", flush=True)
        return best

    def _fix_remote(self, renders: list[np.ndarray]) -> list[np.ndarray]:
        import modal
        from PIL import Image

        if self.fixer is None:
            self.fixer = modal.Cls.from_name("litereality-fixer", "Fixer",
                                             environment_name="main")()
        pngs = []
        for r in renders:
            b = io.BytesIO()
            Image.fromarray(r).save(b, "PNG")
            pngs.append(b.getvalue())
        out = []
        for k in range(0, len(pngs), 32):
            for tries in range(3):
                try:
                    out += self.fixer.fix.remote(pngs[k:k + 32])
                    break
                except Exception as exc:  # noqa: BLE001: a dropped call is retried
                    print(f"[fixer] remote call failed ({exc}); retry {tries + 1}", flush=True)
                    if tries == 2:
                        raise
        return [np.asarray(Image.open(io.BytesIO(b)).convert("RGB")) for b in out]

    @torch.no_grad()
    def maybe_fix(self, step: int) -> None:
        if step not in self.steps:
            return
        from PIL import Image
        from gsplat import rasterization

        r = self.steps.index(step)
        t0 = time.perf_counter()
        runner, cfg = self.runner, self.cfg
        dev = runner.device
        best = self.observed()
        feat = torch.log(best.clamp(0.05, 100.0))[:, None].expand(-1, 3).contiguous()
        sp = runner.splats
        K = torch.from_numpy(self.K)[None].to(dev)
        renders, alphas, wmaps = [], [], []
        for c2w in self.poses[r]:
            cw = torch.from_numpy(c2w)[None].to(dev)
            out, alpha, _ = runner.rasterize_splats(
                camtoworlds=cw, Ks=K, width=W, height=H, sh_degree=cfg.sh_degree,
                near_plane=cfg.near_plane, far_plane=cfg.far_plane, render_mode="RGB+ED")
            a = alpha[0, ..., 0]
            depth = out[0, ..., 3] / a.clamp_min(1e-6)
            f, fa, _ = rasterization(
                means=sp["means"], quats=sp["quats"], scales=torch.exp(sp["scales"]),
                opacities=torch.sigmoid(sp["opacities"]), colors=feat,
                viewmats=torch.linalg.inv(cw), Ks=K, width=W, height=H, sh_degree=None,
                near_plane=cfg.near_plane, far_plane=cfg.far_plane, packed=cfg.packed,
                rasterize_mode="antialiased" if cfg.antialiased else "classic")
            dtrain = torch.exp(f[0, ..., 0] / fa[0, ..., 0].clamp_min(1e-6))
            ratio = depth / dtrain
            w = ((FAR - ratio) / (FAR - NEAR)).clamp(0, 1)
            renders.append((out[0, ..., :3].clamp(0, 1) * 255).byte().cpu().numpy())
            alphas.append(a)
            wmaps.append(w)
        fixed = self._fix_remote(renders)
        rdir = self.out / f"round{r}_step{step}"
        rdir.mkdir(parents=True, exist_ok=True)
        if getattr(self, "lp", None) is None:
            self.lp = _lpips_net(dev)
        targets, masks, stats, keep = [], [], [], []
        for v, (rnd, fx, a, w) in enumerate(zip(renders, fixed, alphas, wmaps)):
            rr = torch.from_numpy(rnd).to(dev).float() / 255
            ff = torch.from_numpy(fx).to(dev).float() / 255
            lp = patch_lpips(self.lp, rr, ff)
            if float(torch.quantile(lp.flatten(), 0.9)) > LP_VIEW:
                stats.append([float(w.mean()), 0.0, float(a.mean()), float(lp.max()), 0.0])
                if v % 6 == 0:
                    Image.fromarray(np.concatenate([rnd, fx], 1)).save(
                        rdir / f"{v:03d}_dropped.jpg", quality=80)
                continue
            gate = ((LP_HI - lp) / (LP_HI - LP_LO)).clamp(0, 1)
            gate = F.interpolate(gate[None, None], size=(H, W), mode="bilinear",
                                 align_corners=False)[0, 0]
            w = w * gate
            br, bf = _blur(rr), _blur(ff)
            wl = torch.maximum(torch.maximum(w, WL_MIN * gate), 1 - a)
            cr, cf = br - br.mean(-1, keepdim=True), bf - bf.mean(-1, keepdim=True)
            stain = ((cf - cr).norm(dim=-1) > CHROMA) & (a > 0.9)
            wl = torch.where(stain, torch.zeros_like(wl), wl)
            wh = torch.maximum(w, HF_MIN * gate)
            t = br * (1 - wl[..., None]) + bf * wl[..., None] \
                + (rr - br) * (1 - wh[..., None]) + (ff - bf) * wh[..., None]
            t = (t.clamp(0, 1) * 255).byte().cpu().numpy()
            targets.append(t)
            masks.append((a > 0.2).cpu().numpy())
            stats.append([float(w.mean()), float(stain.float().mean()), float(a.mean()),
                          float(lp.max()), 1.0])
            keep.append(v)
            if v % 6 == 0:
                Image.fromarray(np.concatenate([rnd, fx, t], 1)).save(
                    rdir / f"{v:03d}_render_fixer_target.jpg", quality=88)
                Image.fromarray((w.cpu().numpy() * 255).astype(np.uint8)).save(
                    rdir / f"{v:03d}_w.png")
        self.novel = (self.poses[r][keep], np.stack(targets), np.stack(masks))
        s = np.asarray(stats)
        entry = {"round": r, "step": step, "views": len(targets),
                 "seconds": round(time.perf_counter() - t0, 1),
                 "w_mean": round(float(s[:, 0].mean()), 3),
                 "stain_mean": round(float(s[:, 1].mean()), 4),
                 "coverage_mean": round(float(s[:, 2].mean()), 3),
                 "kept": len(keep), "lpips_max_mean": round(float(s[:, 3].mean()), 3)}
        self.log.append(entry)
        (self.out / "rounds.json").write_text(json.dumps(self.log, indent=1))
        print(f"[fixer] {json.dumps(entry)}", flush=True)
        torch.cuda.empty_cache()
