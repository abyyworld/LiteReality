"""Step 1 of the cubicle cut: find objects by name in the photos and outline them, on this Mac.

Grounding DINO (Apache-2.0) gives boxes for text prompts; SAM 2.1 (Apache-2.0) turns each box
into an outline. The cubicle has no RoomPlan and no LiDAR, so the names are what tells us which
objects exist. Masks are saved per photo (at MASK_W wide) for `segment_cut.py` to vote with.

    uv run --no-project --with torch --with "transformers>=4.56" --with pillow --with numpy \
        python scripts/cubicle/segment_masks.py [--every 2]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

SCAN = Path.home() / "LiteReality-scans/cubicle_photos/trainset/ours"
OUT = Path.home() / "LiteReality-scans/cubicle_seg/masks"
PROMPTS = ["chair", "desk", "computer monitor", "computer tower", "keyboard", "backpack",
           "laptop", "door"]
DET_W = 960         # what the detector and SAM see
MASK_W = 480        # what is saved
BOX_T, TEXT_T = 0.30, 0.25


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    from transformers import (
        AutoModelForZeroShotObjectDetection,
        AutoProcessor,
        Sam2Model,
        Sam2Processor,
    )
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    dp = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-base")
    dm = AutoModelForZeroShotObjectDetection.from_pretrained(
        "IDEA-Research/grounding-dino-base").to(dev).eval()
    sp = Sam2Processor.from_pretrained("facebook/sam2.1-hiera-large")
    sm = Sam2Model.from_pretrained("facebook/sam2.1-hiera-large").to(dev).eval()
    held = set(json.loads((SCAN / "report.json").read_text())["photos"]["held_out_names"])
    names = sorted(p.name for p in (SCAN / "images").glob("*.jpg"))
    names = [n for n in names if n not in held][:: a.every]
    if a.limit:
        names = names[: a.limit]
    OUT.mkdir(parents=True, exist_ok=True)
    text = ". ".join(PROMPTS) + "."
    t0 = time.time()
    for i, name in enumerate(names):
        dst = OUT / (Path(name).stem + ".npz")
        if dst.exists():
            continue
        img = Image.open(SCAN / "images" / name).convert("RGB")
        img = img.resize((DET_W, round(img.height * DET_W / img.width)))
        with torch.no_grad():
            inp = dp(images=img, text=text, return_tensors="pt").to(dev)
            res = dp.post_process_grounded_object_detection(
                dm(**inp), inp.input_ids, threshold=BOX_T, text_threshold=TEXT_T,
                target_sizes=[(img.height, img.width)])[0]
        labels = res.get("text_labels", res.get("labels"))
        keep = [k for k, lab in enumerate(labels) if isinstance(lab, str) and lab in PROMPTS]
        mh = round(img.height * MASK_W / img.width)
        masks = np.zeros((0, mh, MASK_W), bool)
        if keep:
            boxes = res["boxes"][keep].cpu().numpy().tolist()
            with torch.no_grad():
                si = sp(images=img, input_boxes=[boxes], return_tensors="pt").to(dev)
                so = sm(**si, multimask_output=False)
            m = sp.post_process_masks(so.pred_masks.cpu(), si["original_sizes"])[0][:, 0]
            m = torch.nn.functional.interpolate(m[:, None].float(), size=(mh, MASK_W),
                                                mode="nearest")[:, 0] > 0.5
            masks = m.numpy()
        np.savez_compressed(dst, masks=masks,
                            labels=np.array([labels[k] for k in keep]),
                            scores=res["scores"][keep].cpu().numpy() if keep else np.zeros(0))
        print(f"{i + 1}/{len(names)} {name}: {[labels[k] for k in keep]} "
              f"({time.time() - t0:.0f}s)", flush=True)
    print("done", file=sys.stderr)


if __name__ == "__main__":
    main()
