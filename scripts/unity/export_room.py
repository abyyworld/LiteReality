"""Export a room-call room for the Unity editor bridge (unity/RoomCallEditor).

Writes into <unity project>/Assets/RoomCallData/<label>/:
  room.ply             the room's splats (static part), for aras-p UnityGaussianSplatting
  body-<name>.ply      each movable body's splats, in its body frame
  scene_splat.xml      the physics (MuJoCo MJCF), which the Unity menu imports and writes back
  room.json            label + source paths, so "Publish to link" knows what to run

    uv run --frozen python scripts/unity/export_room.py run/atrium_stray_q/v2_door_fix \
        --label atrium_stray --project /Volumes/T7/Unity/RoomCallEditor
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from litereality_agent.models.splat import ply, spz


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle", type=Path, help="a bundle folder (splat.json + *.spz + physics/)")
    ap.add_argument("--label", required=True)
    ap.add_argument("--project", type=Path, default=Path("/Volumes/T7/Unity/RoomCallEditor"))
    a = ap.parse_args()
    src = a.bundle.resolve()
    bundle = json.loads((src / "splat.json").read_text())
    out = a.project / "Assets/RoomCallData" / a.label
    out.mkdir(parents=True, exist_ok=True)
    (out / "room.ply").write_bytes(ply.write(spz.decode((src / bundle["room"]).read_bytes())))
    for name, file in bundle.get("bodies", {}).items():
        (out / f"body-{name}.ply").write_bytes(ply.write(spz.decode((src / file).read_bytes())))
    scene = src / "physics/scene_splat.xml"
    shutil.copyfile(scene, out / "scene_splat.xml")
    tex = src / "physics/textures"
    if tex.is_dir():
        shutil.copytree(tex, out / "textures", dirs_exist_ok=True)
    (out / "room.json").write_text(json.dumps(
        {"label": a.label, "bundle": str(src), "repo": str(Path(__file__).resolve().parents[2])},
        indent=1))
    print(f"exported {a.label}: room + {len(bundle.get('bodies', {}))} bodies -> {out}")


if __name__ == "__main__":
    main()
