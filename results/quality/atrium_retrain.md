# Big cubicle room (atrium_stray): full-resolution retrain, 2026-12-02

Sheet: `atrium_retrain_before_after.jpg` (14 fixed eye-height views, bodies placed at rest,
Spark on Metal with a 1 s settle; left = live v5_repaint, right = the retrain).

Winner `r3_cap`: the same Stray LiDAR walk, 984 frames with motion blur <= 4 px at full
1920 x 1440 (`sharp_frames.py import --no-holdout`; was 637 at 1440), ARKit poses refined by
gsplat pose-opt, 0.5M LiDAR seeds, MCMC grown to 2.6M, 40k steps of 2 photos, antialiased,
bilateral grid, PromptDA depth + normal losses. Then `scripts/retrain/finish_room.py`: instance
recut (move test passes), clean-up, splat budget 1.2M by opacity x size, the live door body
kept (this walk trained the door's lower half dark), fix_walls repaint; exported at SH 1 (SH 3
sparkled red/green on the blinds from new angles). 1.60M splats in all, 28.6 MB (live: 37 MB).

Sharper desk edges, keyboard, monitor, PC and cables, carpet and ceiling seams; walls and
door as before. The chair half under the desk is still a smear (it was barely filmed).

Arms tried (all on Modal, H100/H200): 1440 -> 1920 width (small gain); batch 4 (worse); a
smooth bilateral grid (colour blotches on walls); Difix3D progressive update at 30k steps
(cleaner doorway, beige stains on white walls: not used); stronger pose-opt 1e-4 (smudges);
scale regulariser (no change); cap 4M / 50k steps (no better than 2.6M, chair blob worse).
