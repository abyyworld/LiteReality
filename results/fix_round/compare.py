"""One sheet per view: the user's screenshot | the live room (v2_door_fix) | q_pose_opt_sh3 (cut
the same way), from the fitted camera; and all four views stacked in views/compare_all.jpg.

    uv run --frozen python results/fix_round/compare.py
"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
import match as M  # noqa: E402

H = 520


def row(v):
    ims = [Image.open(M.SHOTS / f"{v}.webp").convert("RGB"),
           Image.open(M.VIEWS / f"{v}_live.jpg").convert("RGB"),
           Image.open(M.VIEWS / f"{v}_poseopt.jpg").convert("RGB")]
    ims = [im.resize((int(im.width * H / im.height), H)) for im in ims]
    out = Image.new("RGB", (sum(i.width for i in ims) + 20, H + 24), "white")
    x = 0
    d = ImageDraw.Draw(out)
    for im, label in zip(ims, ("screenshot (live call)", "live v2_door_fix, re-rendered",
                               "q_pose_opt_sh3, same cut")):
        out.paste(im, (x, 24))
        d.text((x + 6, 6), f"view {v}: {label}", fill="black")
        x += im.width + 10
    return out


def main():
    rows = [row(v) for v in ("2", "3", "4", "5")]
    for v, r in zip(("2", "3", "4", "5"), rows):
        r.save(M.VIEWS / f"compare_{v}.jpg", quality=88)
    W = max(r.width for r in rows)
    out = Image.new("RGB", (W, sum(r.height for r in rows)), "white")
    y = 0
    for r in rows:
        out.paste(r, (0, y))
        y += r.height
    out.save(M.VIEWS / "compare_all.jpg", quality=85)


if __name__ == "__main__":
    main()
