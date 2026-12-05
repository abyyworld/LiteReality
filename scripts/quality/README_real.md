# Make a scanned room look real from anywhere you can walk

One command takes a scanned room and returns a bundle that holds up at eye height everywhere
a person can stand: next to walls, by the window, at the door, crouched under a desk.

```bash
P="env -u MODAL_TOKEN_ID -u MODAL_TOKEN_SECRET MODAL_IMAGE_BUILDER_VERSION=2025.06 uv run --frozen"
$P python scripts/quality/make_room_real.py all --room atrium_stray --run f7 \
    --bundle LIVE_BUNDLE_DIR --scene LIVE_SCENE.xml --dataset data/all1920.tar \
    --against results/quality/walkthrough_3_f4base [--publish]
```

Run the stages one at a time with `bench`, `train`, `finish` and `publish`. Each stage reads what
the one before it wrote under `--work/RUN`.

## What it does

1. **Benchmark** (`walkthrough.py`). It samples fixed poses over the free floor: 24 roam,
   10 near a wall, 6 looking down at furniture, 4 looking up and 4 crouched. It adds 8 views near
   the door and the spawn view. Spark renders each pose at 800x600, and Modal scores it with
   MUSIQ, CLIP-IQA, MANIQA and TOPIQ (`iqa_app.py`). The contact sheet goes to
   `results/quality/walkthrough_<iter>.jpg`, with the scores in a json beside it.
2. **Train** on an H100 (`scripts/retrain/train_difix_room.py`).
   - Base: a full 40k-step gsplat MCMC retrain.
   - Repair: eight progressive pseudo-view rounds. The rounds render views away from the
     capture path, including views right by the door. NVIDIA Fixer (pretrained, one diffusion
     step) repairs those views, and the repaired views train the splats as pseudo ground truth.
   - Repair targets (`scripts/difix/litereality_fixer.py`) are coverage aware:
     - Where the splats were seen up close, the target keeps the render.
     - Where the camera never looked, it takes Fixer's content.
     - A chroma guard keeps colour stains off white walls.
     - An LPIPS patch gate drops hallucinated patches.
3. **Finish** (`scripts/retrain/finish_room.py`).
   - Recuts the instances so chairs move. The chair move test must pass.
   - Cleans floaters and caps the room near 1.15M splats.
   - Replaces the door with a photo-textured planar leaf (`photo_door.py`): the median of the
     rectified training photos, exposure matched.
   - Repaints the walls and carpet.
   - Sets the spawn to the most open floor cell, facing the furniture. This is the `view` field
     in splat.json.
4. **Gate**. No textured view may score worse than the published bundle: the relative change,
   averaged over the four metrics, must stay above -3.5%. Plain walls are excluded, because
   no-reference metrics score clean walls as worse. The mean must also clearly improve.
   Check the eye sheet as well.
5. **Publish**. `upload_bundle`, plus `add_to_library` for the recut physics. Keep the previous
   bundle for rollback.

## Levels used

The repair step uses Fixer with its pretrained weights only. There is no LoRA and no generative
training. The only thing optimised per scene is the splats.

## Capture advice (what the scan still misses)

- Film the **door, the hinge side and the frame** from 0.5 to 1 m in a slow sweep, about 10 s,
  with the door closed the whole time.
- Film **blinds and the window sill** with slow close passes at 0.5 m, about 15 s per window.
  From far away the weave smooths out.
- Film **under each desk and each chair** at knee height, about 10 s per desk, with the chairs
  pushed in as they will appear in the room.
- Film **corners and plain walls** from 1 m with steady exposure (lock AE if the app allows).
  Exposure jumps leave blotches on white walls.
- Keep the camera moving slowly. Motion-blurred frames are dropped, so a fast pass leaves gaps.
