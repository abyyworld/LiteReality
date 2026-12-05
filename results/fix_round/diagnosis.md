# Atrium fix round: what makes the artifacts in the user's screenshots

This covers the live `atrium_stray` room (`run/atrium_stray_q/v2_door_fix`) as the user saw it in
screenshots 2 to 5. Everything ran on the Mac. **No Modal launch, $0 spent**, and the ledger was not
touched. All GPU renders took the Metal lock, and every heavy job ran under `heavy run`.

## 1. The screenshot cameras

Each screenshot was redrawn from a fitted room-call camera. The camera sits at eye height 1.6 m
with yaw and pitch and no roll; f, cx and cy are in the screenshot's own pixels. The renderer is the
room call's own Spark on Metal (`render_splat.html` with `fidelity.room_call_spark_options()`). The
scene is the served atrium: the room plus each body at its corrected physics pose, with the door
set to the fitted hinge angle. Poses are in `views/poses.json`.

| view | eye x, y (m) | yaw / pitch (deg) | f (px) | door (deg) | fit |
|---|---|---|---|---|---|
| 2 desk close-up | 0.19, 0.29 | 141.3 / -34.4 | 1340 | 0 | image search (match2.py) |
| 3 desk corner + chairs | 0.71, 0.24 | 168.1 / -21.6 | 1040 | 0 | image search, edge NCC 0.87 |
| 4 through the doorway | -0.36, 0.50 | -13.4 / -18.7 | 1028 | 41 | **new**: line fit on the doorway box's corner and floor lines and the jamb (`fit4.py`, residual 3-11 px), then a local image search (`view4.py`). The old search had drifted to a frontal view. |
| 5 door from the side | -0.49, -0.25 | 43.2 / -8.3 | 1250 | 78 | image search |

The renders are in `views/<n>_live.jpg` and `views/<n>_poseopt.jpg`. Side-by-side sheets (screenshot |
live | pose-opt) are in `views/compare_{2,3,4,5,all}.jpg`. Close-up crops are in
`views/crops_streaks_door.jpg`. `views/reality_check.jpg` puts each screenshot next to the nearest
training photo (upright).

What the re-renders reproduce, and what they cannot:

- Views 2, 3 and 5 reproduce the artifacts well: the hairy streaks on the cables, PC tower and
  monitor, the gold speckle, and the pink and green door blotches in the same places.
- View 4 reproduces the grey box, the pink blotch on the leaf and the ragged edges. The leaf is at
  41°; in the screenshot it is swung a little further toward the camera.
- **The chairs in screenshots 2 and 3 are not at their rest pose. The user moved them in the
  call**, so those chair pixels cannot be redrawn exactly. In view 3 the near blue-violet chair is
  most likely Chair0, the navy chair and the only blue one in the room. The "blue blob" on the
  monitor stand is covered in 2d.

## 2. Which splats make each artifact

Per-pixel attribution comes from `contrib.raster`, a numpy copy of Spark's blend (EWA projection,
maxStdDev √5, minAlpha 0.5/255). It runs at 400 px wide and is not pixel-exact. For each pixel it
keeps the 12 splats that put the most weight there. "Thin" pixels are streaks, wisps and cable
lines: the blend's luminance is more than 0.05 off its 5×5 median. A "floater" is a splat more than
5 cm in front of the pixel's surface (the weighted median depth of its top 12). "Seen" counts the
training photos whose depth map lets them see the splat. The live room has SH degree 1.

### (a) Needle streaks, smeared cables, wisps and haze (views 2 and 3)

Shares of each region's blended weight. Controls are clean patches of desk in the same view.

| region | aniso > 8 | aniso > 20 | needle in view* | floaters | seen < 30 photos | SH swing > 10/255 | opacity < 0.3 | parts |
|---|---|---|---|---|---|---|---|---|
| v2 cables | 4.9 % | 0.5 % | 4.2 % | **7.9 %** | 7 % | 8 % | 40 % | room 98 % |
| v2 cables, thin px | 11.7 % | 0.8 % | 5.3 % | **14.0 %** | 3 % | 20 % | 44 % | room 96 % |
| v2 tower wisps | 4.7 % | 0.4 % | 3.5 % | **14.2 %** | **64 %** | 4 % | 35 % | room 95 %, wall fill 5.5 % |
| v2 monitor–tower gap | 7.6 % | 1.7 % | 8.8 % | **10.0 %** | 26 % | 13 % | 33 % | room 79 %, **wall fill 20 %** |
| v2 desk haze | 1.8 % | 0.1 % | 2.3 % | 2.6 % | 0 % | 3 % | 25 % | room 100 % |
| v2 control desk | 6.0 % | 0.4 % | 5.6 % | 1.2 % | 0 % | 6 % | 31 % | room 98 % |
| v2 control desk, thin px | 9.6 % | 0.7 % | 7.9 % | 2.1 % | 0 % | 14 % | 49 % | |
| v3 tower streaks | 5.0 % | 0.5 % | 2.7 % | **6.7 %** | 18 % | 8 % | 39 % | room 97 % |
| v3 desk edge smear | 3.3 % | 0.5 % | 2.8 % | **7.3 %** | 13 % | 4 % | 30 % | room 83 %, **Chair1 17 %** |
| v3 control desk | 1.3 % | 0.1 % | 0.3 % | 3.0 % | 0 % | 1 % | 21 % | room 100 % |

\* "Needle in view" means the splat's 2D footprint in this view has a ratio above 8 and a long axis
over 12 px at 400 px wide.

The 400 heaviest splats on view 2's thin artifact pixels carry 51 % of that weight (view 3: 35 %).
Their medians in view 2 (view 3 is similar):

- anisotropy 2.9 (q90 9.5)
- long-axis σ 1.6 cm (q90 3.9)
- opacity 0.54
- seen by 76 photos (q10 30)
- SH swing 5.8/255 (q90 12.7)
- about 23 px long at screenshot resolution

**Finding: the streaks are not extreme needles.** Splats with a ratio above 8 carry 5-8 % of the
artifact weight, about the same as on the clean desk (6 %). Above 20, they carry under 2 %. A
ratio clamp would leave most of the streaks.

What does separate the artifact regions from the controls:

1. **Floaters.** Splats 5 cm or more in front of the surface carry 7-15 % of the weight, against 1-3 % on clean desk.
2. **Low coverage behind the tower.** In the tower wisps, 64 % of the weight comes from splats seen by fewer than 30 photos, against 0 % on the desk.
3. **Ordinary half-opaque, centimetre-scale splats chained along thin real objects.** The real desk has a handful of white and black cables (`views/photo_2.jpg`, `photo_3.jpg`). The render turns them into dozens of overlapping hair-lines.

The colour is DC-dominated: higher SH stays under about 13/255. The grey "haze" on the desk front
is mostly room splats at the surface (floaters 2.6 %), so it reads as blur, not as floaters.

The 20 % flat patch in the monitor–tower gap is `fill_walls` (split.py:645). It paints the wall
behind the desk that the monitor hid from every photo.

The pose-opt snapshot (`q_pose_opt_sh3`) draws the white cables in front of the tower as distinct
cables and gives a cleaner monitor neck. The hair around the tower is still there.

### (b) Door blotches: DC or higher SH? **DC, in a hidden layer.**

The live door has no higher SH. `flatten_plate` baked it as DC plus SH1 averaged over the room's
35° cone, then dropped the SH. All 86,388 front splats were traced back to the trained snapshot
(`door_sh.py`, `door_blotch.json`):

- **Off-hue splats.** 1,049 are pink/purple and 665 are green: 1.2 % and 0.8 % of the door.
- **The hue is in the trained DC.** It already has the hue for 81 % (pink) and 64 % (green) of them.
- **The SH bake adds almost nothing.** It contributes about 3 % of their departure from wood.
- **No photo shows these hues.** The photo pixels under these splats are 0 % pink and 0 % green.

**View 5's pink blotch, splat by splat** (`door_v5.json`):

- **The splats.** Four opaque door splats (opacity 0.93-1.00) carry the blotch. Their trained DC
  is (138, 68, 123). DC + SH1 as the photos saw it is (134, 58, 126), still pink. The photo pixels
  there are oak (162, 130, 75). Each is "seen" by about 109 photos, but only within the coarse
  depth tolerance.
- **Where they sit.** They lie 8.6-11.8 mm behind the face, only 0.2-3.4 mm in front of the
  backing sheet (which sits 12 mm behind the face). This is the hidden inner layer that the face
  covered from every camera, so no loss ever constrained its colour. View 5 sees the leaf's far
  side, where these splats sit almost in the backing's plane and win the blend.
- **The cause in code.** `flatten_plate` keeps everything down to 1.2 cm behind the face
  (`keep = depth >= -DOOR_BACKING`, split.py:869). That leaves the deepest kept layer nearly
  coplanar with the backing it adds.
- **Across the door.** 45 % of the door's opaque front splats sit between the face and the
  backing. Depths are measured from the backing plane, which places the face exactly.

There are two populations of off-hue splats:

- **Most are faint floaters in front of the face.** 73 % of the pink splats sit there (median
  17 mm in front, opacity median 0.055). These show from the room's side, which is likely the
  source of view 4's pink. View 4 was not rastered on the CPU, so this is not verified per pixel.
- **The opaque ones mostly sit behind the face.** There are 70 of them (median 2 mm behind,
  q10 11 mm behind). These show from the far side, as in view 5.

Opacity-weighted colour maps over the leaf (`views/door_maps.jpg`) show that only the photo-pixel
map is clean oak. The DC, baked and "as the photos saw it" maps carry the same gold speckle and
faint pink/green marks.

The speckle itself is consistent with surface floaters seen at grazing angles (median 60°
off-axis): 68 % of door front splats, and 47 % of the opaque ones, lie more than 2 mm in front of
the face. Pose-opt has the same blotches, with a larger green one.

### (c) The grey doorway box (view 4)

The box is synthetic by design:

- **Geometry.** `_doorway` (split.py:751) places the space behind the leaf.
- **Clearing.** `clear_doorways` (split.py:788) removes the 6,952 room splats there and 1 m beyond.
- **The fill.** `fill_doorways` (split.py:927) adds **10,776 flat splats**: five faces (floor, ceiling, back wall, two side walls) on a 4 cm grid (`DOOR_STEP`).
- **The splats.** Each is 3.2 × 3.2 × 0.4 cm, opacity 0.95, with no SH.
- **Colours.** Each face takes one flat colour: the wall's median colour dimmed by `DOOR_DIM` (sides (136,136,128), ceiling (117,117,110), back (108,108,100)), and the floor's median × 0.75 (74,76,74).
- **Size.** 2.23 m wide, 1.27 m deep, 2.46 m high.

Nothing real is known there. 104 photos had the space in frame, and none saw into it, because the
door was shut for the whole capture (`doorway.json`). The real door has a glass strip that showed
a corridor (`views/photo_4.jpg`), but only through the shut leaf.

The ragged leaf edge and the gold fringe on the jamb most likely come from these (seen in the
renders, not traced splat by splat):

- door splats that `DOOR_EDGE` allows 2 cm past the leaf's outline;
- room splats in the wall around the opening (README "still not fixed").

### (d) Chair smear: coverage or cut boundary? **Both, in different ways.**

**Coverage** (`chairs_live.json`, `views/chairs_live.jpg`). Each chair was photographed from only
part of the way around:

| chair | photos | 45° sectors with photos | never photographed |
|---|---|---|---|
| Chair0 (navy) | 70 (68 of them from one sector) | 2 | 6 of 8 sectors |
| Chair1 (black mesh) | 117 | 3 | 5 of 8 |
| Chair2 (mint) | 117 | 3 | 5 of 8 |

Drawn from an unphotographed side, every chair becomes a blob with wisps and speckle (the 8-azimuth
sheet). In screenshot 3 a chair the user dragged is seen from such a side.

**Cut boundary** (`chair_pieces_live.json`). The main connected piece holds 96.6 % (Chair0), 94.8 %
(Chair1) and 91.0 % (Chair2) of each body's opacity. The rest is not chair:

- **Chair1 carries part of the monitor stand.** Piece 7 has 2,601 splats, 3.2 % of the body's
  opacity, 0.6 m from the chair and 1.0 m above the floor. In view 2, 54 % of the stand's pixels
  are Chair1 splats.
  - `views/2_chair1_moved.jpg` and `3_chair1_moved.jpg` show the effect, with Chair1 pushed 0.6 m
    and turned 40°: a dark blob floats over the desk, and a white hole opens at the monitor's
    lower right. Screenshot 2 shows a similar white glint in that spot.
  - This is the likely source of the "blue blob" on the stand in screenshot 3. It is not verified,
    because the call's chair poses are unknown.
  - The bundle's move test passes anyway: 98.7 % of the chair is in the body. The test does not
    check what the body took from fixed furniture.
- **Chair2 carries a carpet patch.** Piece 2 has 6,564 splats, 7.1 % of the body's opacity: a
  0.72 × 0.64 m patch of carpet at floor level.
- **Holes under the moved chairs.** Wherever a chair is moved, the floor it stood on shows bright
  holes in both moved renders. That floor was never photographed, and `floor_fill` patched only 659
  splats.

## 3. Global anisotropy (max / mid scale), every served splat

From `aniso_hist.json`; figure in `views/aniso_hist.png`.

| bundle | median | p99 | > 8 | > 12 | > 20 | > 50 |
|---|---|---|---|---|---|---|
| live v2_door_fix (2,248,835) | 1.87 | 17.7 | 6.09 % | 2.74 % | 0.75 % | 0.03 % |
| live, trained room only | 1.87 | 16.7 | 5.96 % | 2.63 % | 0.70 % | 0.03 % |
| live Chair1 / door | 1.65 / 1.87 | 25.8 / 22.8 | 6.96 / 10.44 % | 3.85 / 5.24 % | 1.68 / 1.50 % | 0.17 / 0.03 % |
| q_pose_opt_sh3, same cut (2,250,046) | 1.99 | 20.1 | 7.50 % | 3.61 % | 1.09 % | 0.06 % |

Among splats that show (opacity > 0.1), the live share above 8 is 8.7 %. Weighted by covered area
it is 4.1 %. The fills and the backing are all ratio 1.

## What this means for the fix (data for the lead, nothing changed)

- **Streaks and wisps.**
  - A ratio cap would not remove them. The candidates are floater pruning (splats far in front of
    the surface many photos agree on) and more coverage behind the tower.
  - The image-space fixer is the right tool for the remaining hair and blur.
  - The pose-opt snapshot is already visibly cleaner on the cables and monitor neck.
- **Door blotches: a free local fix.**
  - In `flatten_plate`, keep only the face layer: a few mm instead of 12 mm, and nothing coplanar
    with the backing.
  - Recolour door splats from the photo pixels, which are clean oak, instead of from the trained DC.
  - Consider trimming the face-front floaters that make the gold speckle.
- **Doorway box.** It is a placeholder of five flat colours. Anything better has to be generated,
  because no photo knows that space.
- **Chairs.**
  - Tighten the instance cut so a chair body cannot take the monitor stand or a carpet patch, and
    let the move test catch it.
  - The unphotographed sides (5-6 of 8 sectors) and the floor under each chair need generative
    completion, or cannot be shown, once the user moves a chair.

## Files (all new and untracked; `results/fix_round/` was already untracked)

This round added:

- **Scripts:** `fit4.py`, `view4.py`, `compare.py`, `streaks.py`, `door_blotch.py`, `door_maps.py`,
  `door_v5.py`, `chair1_moved.py`, `nearest_photo.py`, `aniso_plot.py`.
- **Data:** `streaks.json`, `door_blotch.json`, `door_maps.json`, `door_v5.json`, `diagnosis.md`.
- **Under `views/`:** `poses.json`, `fit4.json`, `match3_4.jpg`, `{2,3,4,5}_{live,poseopt}.jpg`,
  `compare_*.jpg`, `crops_streaks_door.jpg`, `door_maps.jpg`, `{2,3}_chair1_moved.jpg`,
  `photo_{2,3,4,5}.jpg`, `nearest_photos.json`, `reality_check.jpg`, `aniso_hist.png`.

Changed: `views/match2_search.json`. View 4's best was replaced, and the old frontal fit is kept
as `best_frontal`.

Reused from the earlier attempt: `common.py`, `match.py`, `match2.py`, `contrib.py`, `diagnose.py`,
`seen.py`, `door_sh.py`, `doorway.py`, `chairs.py`, `chair_pieces.py`, `aniso_hist.py`, and their
JSON and caches.

Caches and raw PNGs are in `~/LiteReality-scans/fix_round/`.
