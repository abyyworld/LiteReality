# Cubicle room (ours): evaluation

Room: `run/cubicle/ours/raw.spz.bin`. It has 766,776 splats at SH 3 (17.7 MB). It was trained on
161 photos with pose_opt and a fused bilateral grid for 10k steps; 23 photos were held out
(every 8th). It is the only cubicle room: RealityScan desktop placed only 81 of 195 photos in its
largest component, so its arm was not trained.

The renders come from the room-call renderer: `fidelity.SplatRenderer`, Spark with the room
call's options (`maxStdDev` √5, `maxPixelRadius` 4096), `--gl metal`. Each view is drawn twice and
the second draw is kept. All renders were made under `metal_render.lock`.

Spend for this step: **$0.00**. It was local only, with no Modal launch, so there is no ledger
entry. The ledger's last cubicle entry is the attempt-3 training at $0.494. Nothing was committed,
published or deployed. suite_3693 and language-to-robot-actions were not touched.

## 1. Held-out scores (23 photos, rendered 1:1 at 1080×1440)

| metric | mean | median | worst | best | gsplat trainer (same 23) |
|---|---|---|---|---|---|
| PSNR | **19.30** | 19.26 | 11.88 | 23.76 | 20.44 |
| PSNR cc (3×4 colour fit per view) | **20.84** | 21.15 | 15.00 | 24.43 | 22.54 (its own cc) |
| PSNR cc, quarter size | 21.59 | 22.40 | | | |
| SSIM | **0.762** | 0.768 | 0.454 | 0.887 | 0.773 |
| LPIPS (AlexNet) | **0.363** | 0.343 | 0.698 | 0.194 | 0.366 |
| sharpness `hf_ratio` (1 = as sharp as the photo) | **0.47** | 0.47 | 0.06 | 1.12 | |
| sharpness `lap_ratio` | 0.30 | 0.31 | 0.04 | 0.84 | |
| coverage (mean alpha) | 0.985 | 0.991 | 0.917 | 0.998 | |

Files: `ours_scores.json` (per view) and `ours_eval_sheet.jpg` (all 23 views).

How to read these numbers:
- **The room-call renderer scores 1.14 dB PSNR and 0.011 SSIM below the trainer, while LPIPS is
  the same.** The trainer scores gsplat's float model. We score the SPZ file in Spark, which is
  what a visitor sees. The trainer's "cc" is gsplat's own colour fit, not our 3×4, so the cc
  columns do not compare directly. I have not split the 1.14 dB between its likely causes: SPZ
  quantization, Spark's √5-sigma cutoff, and Spark versus gsplat's antialiased rasterizer.
- **Colour fitting adds 1.54 dB on average and up to 4.9 dB on single photos.** For example,
  `…068130` goes from 18.19 to 23.09 and `…077701` from 18.24 to 23.20. This is the unlocked
  exposure (a 3.4-stop spread) showing up: the geometry is right, but the brightness is set by the
  photo.
- **Sharpness:** the renders keep about half of the photos' fine-detail power (`hf_ratio` 0.47)
  and 30% of their Laplacian variance. The room is visibly soft at full resolution.
- **One photo pulls the mean down.** `…699565` is a chair seen from above at about 0.5 m: PSNR
  11.9, SSIM 0.45, LPIPS 0.70, sharpness 0.06. Without it, the means are PSNR 19.64, cc 21.10,
  SSIM 0.776 and LPIPS 0.347.

Per view, sorted by PSNR cc:

| # | photo | PSNR | cc | SSIM | LPIPS | hf | cov |
|---|---|---|---|---|---|---|---|
| 1 | 121824 | 23.76 | 24.43 | 0.857 | 0.197 | 0.59 | 0.993 |
| 2 | 077701 | 18.24 | 23.20 | 0.813 | 0.248 | 0.47 | 0.995 |
| 3 | 008640 | 22.46 | 23.15 | 0.833 | 0.327 | 0.11 | 0.991 |
| 4 | 068130 | 18.19 | 23.09 | 0.887 | 0.432 | 0.15 | 0.989 |
| 5 | 055272 | 21.38 | 23.02 | 0.737 | 0.372 | 0.43 | 0.984 |
| 6 | 027914 | 21.82 | 22.95 | 0.747 | 0.296 | 0.63 | 0.989 |
| 7 | 992421 | 20.41 | 22.69 | 0.876 | 0.216 | 0.47 | 0.987 |
| 8 | 048076 | 20.39 | 22.61 | 0.738 | 0.343 | 0.62 | 0.991 |
| 9 | 182242 | 22.47 | 22.53 | 0.756 | 0.475 | 0.17 | 0.994 |
| 10 | 021461 | 21.45 | 22.16 | 0.760 | 0.380 | 0.56 | 0.994 |
| 11 | 169336 | 21.61 | 21.86 | 0.849 | 0.248 | 1.12 | 0.991 |
| 12 | 254051 | 18.93 | 21.15 | 0.578 | 0.557 | 0.12 | 0.972 |
| 13 | 125322 | 20.73 | 20.87 | 0.815 | 0.194 | 0.80 | 0.991 |
| 14 | 675269 | 19.26 | 20.41 | 0.835 | 0.331 | 0.58 | 0.974 |
| 15 | 243743 | 19.50 | 19.99 | 0.671 | 0.473 | 0.27 | 0.995 |
| 16 | 137836 | 19.11 | 19.41 | 0.757 | 0.382 | 0.44 | 0.998 |
| 17 | 015027 | 19.22 | 19.33 | 0.768 | 0.367 | 0.49 | 0.994 |
| 18 | 061713 | 18.08 | 19.07 | 0.814 | 0.261 | 0.68 | 0.986 |
| 19 | 087176 | 17.99 | 18.63 | 0.860 | 0.207 | 0.43 | 0.953 |
| 20 | 095180 | 16.43 | 18.53 | 0.582 | 0.573 | 0.22 | 0.992 |
| 21 | 682482 | 15.50 | 18.23 | 0.793 | 0.313 | 0.62 | 0.917 |
| 22 | 689136 | 15.13 | 16.99 | 0.750 | 0.452 | 0.74 | 0.993 |
| 23 | 699565 | 11.88 | 15.00 | 0.454 | 0.698 | 0.06 | 0.985 |

**Held-out sheet: `heldout_sheet.jpg`.** It shows photo | render pairs for ranks 1, 5, 10, 14, 19
and 23:
- **Desk and monitor (#1):** close to the photo.
- **Blinds (#5):** right shape, but soft.
- **Chairs and bag (#10):** a see-through ghost.
- **Door (#14):** the glass panel shows a dark smear where the photo shows the corridor, because
  the door was open in one session and closed in the other.
- **Wall and chair (#19):** the chair smeared.
- **Chair from above (#23):** a ghost chair over a needle-covered carpet.

## 2. Tour (6 off-walk cameras, 1440×1080, 71°): `tour.jpg`
The cameras are listed in `tour_cameras.json`, and each view is also saved as `tour_<camera>.jpg`.
A re-render matched the earlier tour to within 0.9/255 (mean absolute difference), so the renders
are deterministic.

| camera | coverage (mean alpha) | pixels with alpha < 0.95 | pixels with alpha < 0.5 | pixels where needles (max/mid > 20) show | pixels where max/mid > 8 show |
|---|---|---|---|---|---|
| corner_door | 0.994 | 1.4% | 0.0% | 14.2% | 44.9% |
| corner_window | 0.933 | 18.4% | 4.3% | 7.6% | 28.6% |
| corner_right_door | 0.967 | 10.5% | 1.3% | 5.4% | 22.2% |
| door | 0.925 | 19.6% | 5.6% | 10.3% | 31.7% |
| desk | 0.995 | 1.3% | 0.0% | 14.8% | 41.6% |
| window_wall | 0.992 | 1.1% | 0.0% | 12.2% | 34.6% |

The needle shares are measured by re-rendering with those splats painted red. The geometry and
opacity are unchanged, so the red shows exactly where those splats are visible (see
`artifacts/needles_tour_red.jpg`).

**What looks good:**
- The window corner (`corner_door`) and the desk: monitors, PC tower, keyboard, cables, sockets
  and the dado rail all read well.
- The door leaf, with its wood grain, handle and signs.
- The room's proportions and the level floor are right.

**What looks bad:**
- The carpet and chairs in the door half of the room (`corner_window`, `corner_right_door`,
  `door`).
- The clothes and bag pile on the desk.

## 3. RealityScan phone-app mesh side by side: `tour_ours_phoneappmesh.jpg`
The mesh is placed in our frame at scale 1.526 (`phone_mesh_alignment.json`). Checks on the fit:
- the floor is level to within 0.46°;
- the median seed-to-mesh distance is 6.6 cm;
- the mesh is 2.69 m tall, against our 2.70 m ceiling.

Share of each tour view the phone mesh covers (approximate: a background-colour test on the
image, so light-grey untextured flaps count as empty):

| corner_door | corner_window | corner_right_door | door | desk | window_wall |
|---|---|---|---|---|---|
| 0.86 | 0.01 | 0.36 | 0.00 | 0.91 | 0.63 |

From the 23 held-out cameras, the mesh covers a mean of 64% of each view (median 85%). 4 of the 23
views are under 5% covered (`phone_mesh_heldout_coverage.json`, `phone_mesh_heldout_views.jpg`).

The mesh only covers the window corner. Even there it shows grey untextured flaps, jagged wall
edges and melted objects on the desk. Our room is complete in every view and much cleaner where
both exist. The phone mesh is not a usable room.

## 4. Anisotropy, compared with the atrium (`splat_shape_stats.json`)
max/mid is a splat's largest sigma divided by its middle sigma. I re-checked the cubicle row
against the SPZ file for this report.

| room | splats | max/mid > 8 | > 12 | > 20 | > 50 | max/mid p50 / p90 / p99 | major sigma p50 | major > 10 cm |
|---|---|---|---|---|---|---|---|---|
| **cubicle (ours, pose_opt, SH3)** | 766,776 | **43.8%** | **32.8%** | **19.6%** | **4.3%** | 6.5 / 31.1 / 90.0 | 28.4 mm | 8.6% |
| atrium served (v2_door_fix) | 2,228,000 | 6.3% | 2.8% | 0.78% | 0.03% | 1.9 / 6.1 / 17.7 | 7.6 mm | 0.14% |
| atrium, cubicle recipe (q_pose_opt_sh3) | 2,228,000 | 7.7% | 3.7% | 1.13% | 0.06% | 2.0 / 6.9 / 20.1 | 7.6 mm | 0.12% |

The same measures restricted to splats with opacity ≥ 0.2:

| room | > 8 | > 12 | > 20 | > 50 |
|---|---|---|---|---|
| cubicle | 48.9% | 37.7% | 23.7% | 5.5% |
| atrium served | 10.1% | 4.8% | 1.4% | 0.06% |

Share of the streak length painted (opacity × major sigma) by splats over each threshold:

| room | > 8 | > 12 | > 20 | > 50 |
|---|---|---|---|---|
| cubicle | 46.2% | 35.2% | 22.3% | 6.1% |
| atrium served | 14.6% | 7.4% | 2.3% | 0.12% |

**The cubicle has 25× the atrium's share of needles (> 20) and 7× its share above 8.** The atrium
trained with the same recipe (pose_opt, SH 3) stays at 1.1%. So the recipe is not the cause.
The cause is the input: 161 photos with no depth, versus a dense Stray video with LiDAR.

The cubicle's 150,134 needles:
- median 23 cm long (6σ);
- median opacity 0.04; 12% have opacity ≥ 0.2;
- 72% lie near-horizontal (|axis z| < 0.3);
- 26% sit outside the room box (through the windows or behind the walls);
- 20% are on the floor (z < 0.10 m);
- the needle rate is highest at mid height (0.9–2.1 m: 25%) and on the floor (20%).

In the red-painted tour they follow the long horizontal edges: the dado rail, window sill, blind
rails, desk edges, the door frame and the carpet.

## 5. Visible artifact types in the tour (crops in `artifacts/`, overview in `artifacts/all_artifacts.jpg`)

| type | where (tour camera) | crop |
|---|---|---|
| **needles** | dark hair-like strands on the carpet by the door (corner_window) | `needles_1_corner_window.jpg` |
| | light scratches across the dark blinds (window_wall) | `needles_2_window_wall.jpg` |
| | dark spikes off the door closer and frame head (corner_window) | `needles_3_corner_window.jpg` |
| | green and purple fibres in the clothes pile (window_wall) | `needles_4_window_wall.jpg` |
| | every tour view, needles painted red (5–15% of pixels) | `needles_tour_red.jpg` |
| **blotches** | grey-brown smear on the white wall right of the door (corner_window) | `blotches_1_corner_window.jpg` |
| | dark grey spot on the white wall (door) | `blotches_2_door.jpg` |
| **floaters / ghosts** | ghost chair: the desk shows through a half-transparent chair (corner_door) | `floaters_1_corner_door.jpg` |
| | ghost chairs and bag smeared over the floor (corner_right_door) | `floaters_2_corner_right_door.jpg` |
| | blue blob next to the camera (door) | `floaters_3_door.jpg` |
| | dark mass with needles in front of the desk (corner_window) | `floaters_4_corner_window.jpg` |
| **holes** (see-through; alpha shown over magenta) | carpet in front of the door, which reads light grey but is dark navy (door) | `holes_1_door.jpg` |
| | wall right of the door (door) | `holes_2_door.jpg` |
| | carpet by the door, under the needles (corner_window) | `holes_3_corner_window.jpg` |
| | carpet by the door, mottled (corner_right_door) | `holes_4_corner_right_door.jpg` |
| | the held-out views with the least coverage (682482: 0.917, 087176, 254051, 675269) | `holes_heldout_coverage.jpg` |

Notes on the table:
- **The blue blob** is a real chair seat about 0.3 m from that tour camera, rendered as a blob. It
  says as much about where the camera stands as about the room.
- **The door-glass ghost** also counts. The glass panel shows dark smears instead of the corridor
  (tour `door`, held-out #14), from the open and closed door sessions.

**Ranking by how much each type spoils the room:**
1. **Floor holes and needles in the door half.** The worst tour coverage is `door` at 0.925 and
   `corner_window` at 0.933, with 4–6% of pixels under alpha 0.5.
2. **Ghost chairs and bags.**
3. **Needles on edges and blinds.**
4. **Wall blotches.** These are few, as predicted from the exposure spread.

## 6. Cleanup test: no rule passes (`ours_cleanup.json`)
Each rule was compared with the raw room on the held-out set: mean PSNR change with 95% CI, LPIPS
change, and how many photos it made better.

| rule | splats dropped | PSNR change [95% CI] | LPIPS change | photos better (of 23) | tour pixels changed | kept |
|---|---|---|---|---|---|---|
| (a) room box from seeds + 15 cm | 7.1% | −1.98 [−2.66, −1.32] | +0.022 | 1 | 3–34% | no |
| (b) opacity < 0.05 or sigma > 0.45 m | 51.2% | −0.30 [−0.50, −0.13] | +0.003 | 5 | ≤ 2.8% | no |
| (c) SfM-depth carving | 3.6% | −0.10 [−0.14, −0.06] | +0.002 | 3 | ≤ 2% | no |
| a + b + c | 55.2% | −2.63 [−3.39, −1.88] | +0.032 | | 6–36% | no |

**Rule (a) is a tour/held-out tradeoff.** It visibly cleans the tour: in
`~/LiteReality-scans/cubicle_eval/ours/clean_a_box_corner_window.jpg` the smear on the right wall
is gone. But it removes 8.7% of held-out coverage. So the splats outside the seed box are partly
what paints the white walls from the photo viewpoints: the walls have almost no SfM points.

No `run/cubicle/ours/clean.spz.bin` was written. The candidate files are in
`~/LiteReality-scans/cubicle_eval/ours/clean_*.spz.bin`.

## 7. Verdict
The cubicle room is usable as a room-call room for the window and desk half. Held-out quality is
PSNR 19.3 (20.8 colour-matched), SSIM 0.76 and LPIPS 0.36, and every tour view is covered.

**It is clearly worse than the atrium, and it is the capture, not the recipe, that makes it so:**
- 20% needles, against 1% for the atrium trained the same way.
- See-through, needle-covered carpet and ghost chairs by the door.
- Half the photos' fine detail is missing.
- Brightness depends on the photo (colour fitting gains 1.5 dB, up to 4.9 dB on one photo).

The fixes are the README's capture guide:
- lock exposure and white balance;
- keep the door in one state;
- shoot more, lower and floor-facing views of the door half and the chairs;
- aim for 250–350 photos.

Training-side options (not tried here, and they would need Modal): more steps, a scale or
anisotropy regulariser, and monocular depth (MoGe) to hold up the walls and floor.

## Files
New or changed this step:
- `results/cubicle/eval.md` (this file; it replaces the draft header)

Made by the earlier attempts of this workflow, reused unchanged here; all untracked, not
committed:
- under `results/cubicle/`: `ours_scores.json`, `ours_eval_sheet.jpg`, `ours_cleanup.json`,
  `extras.json`, `splat_shape_stats.json`, `tour.jpg`, `tour_<camera>.jpg` ×6,
  `tour_cameras.json`, `tour_ours_phoneappmesh.jpg`, `heldout_sheet.jpg`, `artifacts/*.jpg` (17),
  `phone_mesh_*`, `photo_exposure_*`, `standin_*`, `README.md`. The README dates from 05:07 UTC,
  before training, and its "no rooms yet" status is stale; this file supersedes it.
- `scripts/cubicle/eval_rooms.py` and `scripts/cubicle/eval_extras.py`

Renders are in `~/LiteReality-scans/cubicle_eval/ours/` (`heldout/`, `tour/`,
`extras/{tour_rgba,tour_red20,tour_red8,heldout_rgba}/`, `clean_*`).
