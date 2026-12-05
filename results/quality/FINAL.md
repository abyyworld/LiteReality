# Atrium quality study: the final room

Date: 2026-11-27. Scene: the Stray atrium (`stray_atrium_q600`, the live v2 room's recording).
Control **C** = the live v2 room's training (`run/atrium_stray_q/difix_C`, gsplat 1.5.3 MCMC,
10k steps, 2.228M splats, SH 1 export).

## Decision

**The final atrium room is `q_pose_opt_sh3`**
(`run/atrium_stray_q/q_pose_opt_sh3/raw.spz.bin`, 2.228M splats, SH 3, 46.3 MB SPZ). It is C's
recipe with gsplat's camera-pose refinement switched on during training (`--pose-opt
--pose-opt-lr 1e-5 --pose-opt-reg 1e-6`), exported at SH degree 3. The float splats are
`litereality-quality:/arms/screen/pose_opt/point_cloud.ply`, re-exported locally at SH 3.

The planned challenger, **`q_best_sharp`** (blur-aware frames + pose refinement + SH 3), **was
not trained**. Modal refused both launches (02:26 and 02:27 UTC) with `Workspace ... is paused`.
No container started and nothing was billed. A parallel stage of this round got the same refusal
and reports that the account's billing this month ($43.53) is over its $30 credit. So the choice
was only between the arms that already exist. The arm itself is ready to launch (see "Not done").

Why `q_pose_opt_sh3`:

- **Perceptual quality.** It has the best LPIPS of every arm on both eval sets: -0.022 vs C on
  the sharp set (28/29 views better) and -0.020 on the random set (27/30).
- **Sharpness.** It has the highest sharpness on both sets: Laplacian ratio +0.076 (28/29) and
  +0.148 (27/30); high-frequency ratio +0.085 (26/29) and +0.261 (27/30).
- **PSNR is a wash.** PSNR vs C is -0.08 ± 0.08 on the sharp set and -0.10 ± 0.14 on the random
  set. Both are inside 1 standard error. SSIM is lower by about 0.01 (5/29 and 3/30 views
  better).
  - This is the expected price of pose refinement. The refined cameras pull the trained world
    about 3 mm (0.1°) away from the ARKit frame the eval cameras use. This was measured as an
    ICP of C onto pose_opt: 3.26 mm room-centre move, the same in both halves of the room
    (`scores/icp_C_to_pose_opt.json`). A shift of a few pixels costs pixel-exact metrics (PSNR
    and SSIM), not perceptual ones.
- **It beats its own SH 1 version everywhere.** On the random set it improves on SH 1
  `q_pose_opt` in every metric: PSNR +0.14 (26/30), LPIPS -0.005 (25/30), Laplacian ratio
  +0.038 (28/30). On the sharp set: LPIPS -0.005 and PSNR +0.13.
- **The visual check agrees.** Four 1:1 crops were rendered with score.py's renderer (Spark on
  Metal, colour-fitted). Each crop is the window where `q_pose_opt_sh3` and C differ most, and
  the views were picked by rule: the median and the worst LPIPS view of `q_pose_opt_sh3` vs C
  on each set (`final_crops_sharp.jpg`, `final_crops_random.jpg`).
  - **sharp 2153 (median):** The white cable over the black box, the box's label and the cable
    bundle are clearly crisper. C smears the cable into the box.
  - **sharp 844 (worst, LPIPS +0.005):** The vent slats are as good as C's or slightly crisper.
    The dark panel edge sits a few pixels off, which is the shift described above.
  - **random 1997 (median):** It is equal to C on the vent and the beige panel. The dark panel
    has a few-pixel offset and a little more texture.
  - **random 1372 (worst, LPIPS +0.005):** This is a blurry photo of the chair. It renders the
    radiator's vertical slats that C loses. It also draws a dark chair leg where C draws a paler
    one. Mixed.

  No crop shows a defect in `q_pose_opt_sh3` that C does not have. The earlier blind-judge
  round (`~/LiteReality-scans/quality/work/blind/`) also preferred pose_opt.
- **`q_export_sh3` is the safe runner-up.** It is C with only the SH 3 export. It has the best
  PSNR (+0.17 / +0.19, 27/29 and 27/30) and a small LPIPS gain (-0.005). But its sharpness gain
  is about one eighth of `q_pose_opt_sh3`'s. Choose it only if a reader weights pixel-exact
  fidelity to the ARKit frame over how sharp the room looks.

## Every arm, both eval sets

Values are paired per-view differences vs C: mean ± standard error, with (views where the arm is
better / views). The sharp set is the 29 sharp held-out photos, all unseen by every arm. The
random set is 30 random frames. On the random set only 2 views have no v2 training frame within
0.2 s, so it is mostly near-training views. All views are rendered at 1920x1440 by
`results/stray_quality/score.py eval --full --settle --gl metal`.

| set | arm | PSNR | PSNR cc | SSIM | LPIPS (lower better) | sharpness lap_ratio | sharpness hf_ratio |
|---|---|---|---|---|---|---|---|
| sharp | live_v2 (the live room) | -0.003 ±0.021 (15/29) | +0.005 ±0.037 (13/29) | +0.0001 (15/29) | +0.001 ±0.001 (11/29) | +0.001 ±0.001 (17/29) | +0.001 ±0.004 (13/29) |
| sharp | q_export_sh3 | +0.168 ±0.036 (27/29) | +0.178 ±0.050 (24/29) | +0.0017 (24/29) | -0.005 ±0.001 (27/29) | +0.010 ±0.002 (27/29) | +0.012 ±0.003 (25/29) |
| sharp | q_long | -0.118 ±0.139 (13/29) | +0.116 ±0.064 (17/29) | -0.0009 (14/29) | +0.000 ±0.001 (14/29) | +0.027 ±0.008 (24/29) | +0.038 ±0.009 (25/29) |
| sharp | q_pose_opt | -0.208 ±0.083 (10/29) | -0.270 ±0.099 (9/29) | -0.0100 (4/29) | -0.017 ±0.002 (27/29) | +0.059 ±0.011 (28/29) | +0.063 ±0.015 (25/29) |
| sharp | **q_pose_opt_sh3** | -0.075 ±0.084 (14/29) | -0.147 ±0.104 (11/29) | -0.0094 (5/29) | **-0.022 ±0.003 (28/29)** | **+0.076 ±0.011 (28/29)** | **+0.085 ±0.016 (26/29)** |
| sharp | q_best_sharp | not trained (Modal workspace paused) | | | | | |
| random | q_export_sh3 | +0.190 ±0.035 (27/30) | +0.238 ±0.046 (27/30) | +0.0027 (22/30) | -0.005 ±0.001 (27/30) | +0.032 ±0.006 (28/30) | +0.044 ±0.013 (27/30) |
| random | q_long | -0.093 ±0.143 (12/30) | +0.121 ±0.085 (21/30) | -0.0018 (17/30) | +0.003 ±0.002 (11/30) | +0.041 ±0.024 (24/30) | +0.106 ±0.050 (24/30) |
| random | q_pose_opt | -0.243 ±0.121 (8/30) | -0.336 ±0.152 (8/30) | -0.0134 (3/30) | -0.015 ±0.004 (23/30) | +0.110 ±0.032 (26/30) | +0.199 ±0.060 (24/30) |
| random | **q_pose_opt_sh3** | -0.098 ±0.138 (9/30) | -0.151 ±0.174 (10/30) | -0.0127 (3/30) | **-0.020 ±0.005 (27/30)** | **+0.148 ±0.039 (27/30)** | **+0.261 ±0.072 (27/30)** |
| random | q_best_sharp | not trained | | | | | |

Absolute means:

| set | arm | PSNR | PSNR cc | SSIM | LPIPS | lap_ratio | hf_ratio | SPZ |
|---|---|---|---|---|---|---|---|---|
| sharp | C (difix_C) | 19.913 | 22.126 | 0.8030 | 0.3054 | 0.281 | 0.184 | 40.7 MB, SH 1 |
| sharp | q_export_sh3 | 20.081 | 22.304 | 0.8047 | 0.3008 | 0.292 | 0.196 | 46.3 MB, SH 3 |
| sharp | q_long | 19.795 | 22.243 | 0.8021 | 0.3056 | 0.308 | 0.221 | 41.4 MB, SH 1 |
| sharp | q_pose_opt | 19.705 | 21.856 | 0.7930 | 0.2882 | 0.340 | 0.247 | 40.7 MB, SH 1 |
| sharp | q_pose_opt_sh3 | 19.837 | 21.980 | 0.7936 | 0.2834 | 0.357 | 0.268 | 46.3 MB, SH 3 |
| random | C (difix_C) | 20.653 | 22.885 | 0.8582 | 0.2592 | 0.947 | 0.592 | |
| random | q_export_sh3 | 20.843 | 23.123 | 0.8609 | 0.2545 | 0.979 | 0.636 | |
| random | q_long | 20.560 | 23.006 | 0.8564 | 0.2619 | 0.987 | 0.697 | |
| random | q_pose_opt | 20.410 | 22.549 | 0.8448 | 0.2442 | 1.057 | 0.791 | |
| random | q_pose_opt_sh3 | 20.555 | 22.734 | 0.8455 | 0.2394 | 1.094 | 0.853 | |

Arms with no result:

- **sharp_frames** and **budget** were killed at 73% and 30% when the account hit its limit
  (screen round). They saved no snapshot.
- **colour_affine** was skipped: it trains 4x slower.
- **best_sharp** was never started (see above).

On the random set's 2 unseen views, `q_pose_opt_sh3` vs C is LPIPS -0.004 (1/2) and PSNR -0.01
(0/2). Two views are too few to read anything into.

## This round's work

1. **`q_pose_opt_sh3` scored on the random set.**
   - Output: `scores/q_pose_opt_sh3_random_full_scores.json` and `_eval_sheet.jpg`. It ran on
     Metal under the render lock and took 128 s to render.
   - Paired stats: `scores/q_pose_opt_sh3_vs_C_random_full_paired.json` and
     `scores/q_pose_opt_sh3_vs_pose_opt_random_full_paired.json`.
   - New paired files for q_long vs C on both sets: `scores/q_long_vs_C_{sharp,random}_full_paired.json`.
2. **Arm `best_sharp` added to `scripts/quality/arms.py`.**
   - Recipe: dataset `sharp`, pose_opt's exact flags, `export_sh_degree` 3, 10k steps,
     `max_train_s` 850. That limit keeps the worst case at about $1.21, under the $1.30 stage cap.
     The estimate is $0.955.
   - `train_arms.py --mode check` confirms its trainer command is the control's plus the
     pose-opt flags, at export SH 3.
   - **Leak check passed** on the local tar (`data/sharp/dataset.tar`). Its size matches the
     volume copy byte for byte (334,319,001 B).
     - 646 images. None of them is in either eval list (sharp 29 rows, random 30 rows).
     - None of them is within 0.2 s of an eval frame. The nearest is 0.2001 s for both lists.
   - Launch: `train_arms.py --run final --arms best_sharp --gpu 'H100!'`, pinned to H100 with no
     H200 upgrade. Refused: workspace paused.
3. **Visual check:** `final_crops_sharp.jpg` and `final_crops_random.jpg`. Columns are photo, C,
   q_export_sh3 and q_pose_opt_sh3. Full renders are in
   `~/LiteReality-scans/quality/crops_final/`.

## Spend

| item | estimate | actual |
|---|---|---|
| final/best_sharp on H100 (pinned) | $0.955 (worst case $1.21) | **$0.00**: not launched, workspace paused |
| scoring, crops, leak check | $0 (this Mac) | $0 |

`modal billing report --for today` read $0.000 before and after (02:20 and 02:30 UTC). The
round ledger is `~/LiteReality-scans/quality/work/round2_spend.json`. Its atrium_final entry
shows usd 0.0, status not launched. Spend on this study before this round is in
`quality_spend.json`: $2.84, of which $2.60 went to the screen round.

## Not done, and what would finish it

- **q_best_sharp** needs a Modal workspace that is not paused. Then run:

  ```
  MODAL_IMAGE_BUILDER_VERSION=2025.06 uv run --env-file .env modal run --detach --env main \
      scripts/quality/train_arms.py --run final --arms best_sharp --gpu 'H100!'
  ```

  Then `fetch_arm.py final best_sharp`, then score both sets.
- If the account is unpaused, the expected cost is about $0.95.
- Prior evidence for best_sharp: sharp_frames reached 7.4k steps at 21 it/s on an H100 before it
  was killed. Nothing from that run has been scored, so whether the sharp frames help is still
  unmeasured.
