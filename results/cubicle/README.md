# Cubicle rooms: evaluation status (2026-11-27, ~05:15 UTC)

## Short answer

**There are no cubicle rooms to evaluate yet.** Neither arm has been trained: `run/cubicle/` is
empty and the Modal volume has no `/arms/cubicle/`. The reason is the same as before. The Modal
workspace (kenny09077, `ac-HObjS2P2RQM9ZvKxgpF6by`) is paused, and every app creation is refused
with `Workspace … is paused`. I checked again at 04:39 UTC with a 0.25-CPU probe, and it was
refused all 3 times. RealityScan's alignment also runs on Modal, so it has not run either.

Training would not fit in this stage anyway. It costs about $0.90 per arm, and this stage's cap is
$0.30.

As a result, none of the following exist yet:
- the held-out PSNR / LPIPS for either room;
- the comparison of which poses won;
- the tour side-by-sides of the two rooms;
- the cleanup outcome.

Everything that could be done for free on this Mac is done and checked. Once the rooms exist, the
evaluation is one command per step (see "To run" below).

**Spend:** $0.00. The ledger has 7 entries, all at $0. Mine is #6, the refused probe.
`modal billing report --for today` returns `[]`. Nothing was trained, committed, published or
deployed. I did not touch suite_3693 or language-to-robot-actions.

## What is ready

### 1. The evaluator: `scripts/cubicle/eval_rooms.py`
Subcommands:

| command | what it does |
|---|---|
| `score <arm>` | Renders every held-out photo's camera in Spark and scores it |
| `paired ours rs` | Compares the two rooms on the held-out photos they share |
| `phone-align` | Places the phone-app mesh in our room's frame |
| `tour ours rs --phone` | Renders the 6 tour cameras for both rooms and the phone mesh |
| `clean <arm>` | Tests the cleanup rules on a room |
| `standin <arm>` | Builds the stand-in used for the harness check below |

**How `score` renders and scores:**
- Renderer: the one in `results/stray_quality/score.py` (`fidelity.SplatRenderer`), with the room
  call's Spark options and `--gl metal`.
- Each view is drawn twice and the second draw is kept, with a 1000 ms settle.
- Views are rendered 1:1 at the photo's own 1080×1440. Each arm's held-out views use that arm's
  own estimate of the camera.
- Metrics: `score.py`'s own functions for PSNR, `psnr_cc` (PSNR after a per-view 3×4 colour fit),
  SSIM, LPIPS (AlexNet), coverage, sharpness (`hf_ratio`, `lap_ratio`), and `psnr_cc` at a
  quarter of the size.
- `paired` gives the mean paired difference, a bootstrap 95% CI and the number of photos each
  room wins.

**Render lock:** every render holds `metal_render.lock` (`mkdir` loop with 30 s waits; removed
afterwards, on failure too). The lock is not left behind.

**Checked end to end:**
- *Cameras, frame and renderer agree.* I drew the 32,173 seed points as 2 mm splats from 3
  training cameras and looked at where they land:

  | | photo 1 | photo 2 | photo 3 |
  |---|---|---|---|
  | render coverage at the keypoints where those photos saw the points | 0.76 | 0.92 | 0.93 |
  | render coverage 6 px away | 0.14 | 0.06 | 0.10 |
  | shift (±6 px searched) with the best overlap | (0, 0) | (0, 0) | (0, 0) |

  Details: `standin_ours_keypoint_check.json`.
- *Scoring a whole set takes 77 s* for all 23 held-out views.
- *Floor for a seed-only room:* PSNR 11.79, psnr_cc 14.19, SSIM 0.625, LPIPS 0.686. This is what
  a "room" made only of the seed points scores. It is a sanity check on the scorer, not a result:
  any trained room should beat it by a wide margin. Files: `standin_ours_scores.json` and
  `standin_ours_eval_sheet.jpg`.
- *The cleanup code runs.* `clean` ran on the stand-in. Its numbers mean nothing (seed points
  carry no floaters), so it only shows the code works: `standin_ours_cleanup.json`. I deleted its
  `clean.spz.bin`.

### 2. Tour: 6 off-walk cameras in our levelled metric frame (`tour_cameras.json`)
All cameras are 1440×1080 with f = 1009 px (about 71°). The `rs` room gets the same cameras,
mapped through the Sim3 between the camera centres of the photos both alignments registered.

| camera | view |
|---|---|
| `corner_door` | eye height in the door corner, looking across to the window corner |
| `corner_window` | window-side corner, looking back to the door |
| `corner_right_door` | the other door-wall corner, looking across the long desk |
| `door` | the door from mid-room |
| `desk` | desk close-up from 0.9 m |
| `window_wall` | straight at the blinds |

Image: `tour_seed_standin_vs_phone_mesh.jpg`. The left column is the seed cloud, there only to
show where each camera looks. The right column is the phone mesh.

### 3. The RealityScan phone-app mesh, aligned to our room
Files: `phone_mesh_alignment.json`, `phone_mesh_heldout_views.jpg`,
`phone_mesh_heldout_coverage.json`.

**The app's OBJ is not in metres.** It is centred and tilted 5.7° off Y-up. The working fit has a
scale of 1.526, found by:
1. levelling the mesh on its floor;
2. a scale × yaw search of the top-view wall occupancy against our seed points;
3. a multi-start trimmed ICP.

| check | value |
|---|---|
| floor after the fit | level within 0.46° |
| median seed-to-mesh distance | 6.6 cm |
| seeds within 5 cm of the mesh | 42% (of 20.5k seeds) |
| mesh height at this scale | 2.693 m (our ceiling is 2.70 m) |

The height match is an independent check on the scale. Drawn from our held-out cameras, the
mesh's windows, sill and PC tower land on the photos'.

**Coverage of the held-out views:**
- mean 64%, median 85% of the pixels;
- 14 of 23 views are over half covered;
- 4 of 23 views (door / left-wall side) are under 5% covered.

It only covers the window corner, and much of that coverage is grey untextured flaps. On
`tour_corner_door` it gives a fair overview of that corner. It cannot serve as a room.

### 4. Capture diagnostics (from the photos, no training needed)
**Exposure was not locked, and it varies a lot.**
- The same surface point varies in brightness across photos by **3.4 stops from p5 to p95**
  (−1.55 to +1.89), and by −2.4 to +3.4 at the extremes.
- The method fits a per-photo gain to all 125k SfM observations; details are in
  `photo_exposure_gains.json`.
- The camera darkened white-wall shots by about 2 stops and brightened shots of dark carpet by
  about 3 stops, which also turns the white desk cream. Examples: `photo_exposure_extremes.jpg`.
- White balance (B/G) spans −0.45 to +0.18 stops.
- Session 2 (the last 35 training photos) is 0.6 stop brighter and 0.1 stop warmer than session 1.

**The door is not in one state.** IMG_1795621070574 shows the leaf ajar, with the corridor
visible in the gap. The session-2 views show it closed.

**White walls and ceiling have few points.**
- The 9 unregistered photos are all of featureless wall.
- Only 1,137 of the 32,173 seeds are above 2.1 m.

## What will probably look bad (predicted from these inputs; check with the tour once trained)
- **Colour patches on the white walls and desk.** The 3.4-stop spread means each surface is fitted
  to photos 2–3 stops apart. The bilateral grid absorbs this during training, but the exported
  splat colours are a compromise. Watch the gap between `psnr` and `psnr_cc`.
- **Ceiling and plain-wall floaters or holes.** These surfaces have almost no seeds, and the
  9 wall-only photos did not register.
- **A ghosted door edge and corridor blobs through the doorway**, from the open and closed shots.
- **Noisy window strip.** The bright sky and blinds look different from different angles, and
  they cover two walls.
- **Black monitors and the PC** (dark, glossy surfaces).

## How the next capture should differ (the guide)
- **Lock exposure and white balance** for the whole capture (AE/AF lock plus fixed WB). This is
  the single biggest fix, given the 3.4-stop spread.
- **One door state** (closed), one blind state, constant lights, one session.
- **Donuts at 4 heights** (about 0.5, 1.0, 1.4 and 1.8 m): walk the perimeter facing in, then walk
  it again facing out across the room, with about 70% overlap between shots.
- **A ceiling ring** (tilted up 45–60°) and a **floor ring** (tilted down).
- **Never shoot a blank wall on its own.** Keep a corner, socket, skirting board or door frame in
  every frame so the photo registers.
- **No hands, no motion blur.** Hold still and give it light. Aim for 250–350 photos.

## To run once the rooms exist
`ENV="uv run --frozen --with playwright --with lpips==0.1.4 --with matplotlib"`

1. Fetch the trained arms:
   `scripts/quality/fetch_arm.py cubicle cubicle_ours --runs-dir run/cubicle --name ours`
   (likewise for `rs`).
2. Score each room:
   - `$ENV python scripts/cubicle/eval_rooms.py score ours`
   - `$ENV python scripts/cubicle/eval_rooms.py score rs`
3. Compare them: `$ENV python scripts/cubicle/eval_rooms.py paired ours rs`
4. Render the tour: `$ENV python scripts/cubicle/eval_rooms.py tour ours rs --phone`
5. Test the cleanups on the better room:
   `$ENV python scripts/cubicle/eval_rooms.py clean <better room>`
   - Rules: (a) the room box from our levelled seeds (0.5–99.5 percentiles) plus a 15 cm margin;
     (b) opacity < 0.05 or largest sigma > 1/10 of the room's largest side;
     (c) `models/splat/clean.py`'s carving vote with SfM depth in place of LiDAR.
   - Its LiDAR carving does not apply here, because the photos have no depth.
   - A rule is kept only if the paired held-out PSNR does not drop (≥ −0.02 dB), LPIPS does not
     rise (≤ +0.002), and it visibly changes the tour.
   - The rules that pass go to `run/cubicle/<arm>/clean.spz.bin`. Look at the before/after images
     in `~/LiteReality-scans/cubicle_eval/<arm>/` before trusting the result.

One caveat on rule (a): this room's percentile box reaches x = 3.14 because there are points
through the window. A tighter, wall-based box would be the next variant to try if (a) leaves junk
outside the windows.
