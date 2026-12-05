"""Side-by-side sheet of walkthrough renders from several iterations (one column per stem).

    uv run --frozen python scripts/quality/compare_sheet.py OUT.jpg STEM [STEM ...] [--only v1 v2]
"""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

ap = argparse.ArgumentParser()
ap.add_argument("out", type=Path)
ap.add_argument("stems", type=Path, nargs="+")
ap.add_argument("--only", nargs="*")
ap.add_argument("--scale", type=float, default=0.5)
a = ap.parse_args()
names = a.only or sorted(p.stem for p in a.stems[0].glob("*.png"))
first = Image.open(a.stems[0] / f"{names[0]}.png")
w, h = int(first.width * a.scale), int(first.height * a.scale)
sheet = Image.new("RGB", (w * len(a.stems), h * len(names)), "white")
for r, n in enumerate(names):
    for c, s in enumerate(a.stems):
        im = Image.open(s / f"{n}.png").convert("RGB").resize((w, h))
        js = s.with_suffix(".json")
        sc = json.loads(js.read_text())["views"].get(n, {}) if js.exists() else {}
        ImageDraw.Draw(im).text((4, 4), f"{s.name} {n} musiq {sc.get('musiq', '-')}", fill=(255, 0, 0))
        sheet.paste(im, (c * w, r * h))
sheet.save(a.out, quality=88)
print(a.out)
