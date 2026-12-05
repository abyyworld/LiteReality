"""Contact sheet of the fix round's reproduced views: per screenshot, the user's screenshot, the live
room (v2_door_fix) and q_pose_opt_sh3 (cut the same way) drawn by Spark on Metal from the fitted
camera (`match2.py final`), side by side. Writes views/compare_<view>.jpg and views/compare_all.jpg.

    uv run --frozen python results/fix_round/sheet.py
"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402

SHOTS = Path("/private/tmp/claude-501/-Users-abyyworld-Desktop-llms-working-here-litereality/"
             "3dba2112-c4f5-423b-8511-99fb562955c0/images")
V = C.OUT / "views"
H = 520


def tile(img, label):
    img = img.convert("RGB")
    img = img.resize((int(img.width * H / img.height), H))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 8 * len(label) + 10, 18], fill=(0, 0, 0))
    d.text((5, 3), label, fill=(255, 255, 255))
    return img


rows = []
for v in ("2", "3", "4", "5"):
    ims = [tile(Image.open(SHOTS / f"{v}.webp"), f"{v}: screenshot (live call)")]
    for tag, label in (("live", "live v2_door_fix (Spark, fitted camera)"),
                       ("poseopt", "q_pose_opt_sh3 cut (Spark, same camera)")):
        p = V / f"{v}_{tag}.jpg"
        if p.is_file():
            ims.append(tile(Image.open(p), label))
    row = Image.new("RGB", (sum(i.width for i in ims) + 8 * (len(ims) - 1), H), (255, 255, 255))
    x = 0
    for i in ims:
        row.paste(i, (x, 0))
        x += i.width + 8
    row.save(V / f"compare_{v}.jpg", quality=88)
    rows.append(row)
W = max(r.width for r in rows)
out = Image.new("RGB", (W, (H + 8) * len(rows)), (255, 255, 255))
for k, r in enumerate(rows):
    out.paste(r, (0, k * (H + 8)))
out = out.resize((W // 2, out.height // 2))
out.save(V / "compare_all.jpg", quality=88)
print(V / "compare_all.jpg")
