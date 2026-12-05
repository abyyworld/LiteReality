# Generative telepresence: a Zoom caller sitting in the room

Feasibility prototype for Eyal Ofek's idea: a remote caller's ordinary webcam video drives
their avatar seated on a real chair in our Gaussian-splat room, and a video diffusion model
turns that avatar render into a photoreal person, composited back into the room.

Code: `scripts/gen_presence/`. Results: `results/gen_presence/`. All results below are
**level 1** (inference with existing pretrained weights plus conditioning and prompting;
no fine-tuning, nothing trained from scratch).

## Pipeline

```
Zoom video (per participant)
  -> track.py        MediaPipe pose/hands/face (+ RTMW whole-body as reference)
  -> pose.py         retarget to SMPL-X: shoulder-line torso, face-mesh head, arm hinge,
                     hand frames + finger swings, depth damping, quaternion smoothing;
                     AvatarPilot-style seated legs, pelvis snapped to the chair seat
  -> modal_app.py    gsplat render on GPU: room splat + LHM++ Gaussian body (LBS) on the
                     swivelled chair, contact shadow splats along the room light
                     layers: rgb, clean bg, mask, depth, normals, OpenPose skeleton
  -> guide_post.py   real webcam face warped onto the avatar head (iris similarity,
                     face-oval mask, LAB tone transfer) BEFORE diffusion
  -> modal_gen.py    (a) StreamDiffusionV2 v2v   (b) Wan2.2-Animate-14B replacement
  -> composite.py    generated pixels kept only inside the dilated, feathered body mask
                     over the clean room render; real face pasted again after diffusion
```

Test clip: Bernadette Meehan, 7 s Zoom-style talking head (Wikimedia Commons, CC BY-SA 4.0,
uploaded by MPossoupe (WMF)). LHM++ avatar from one join frame. Room: `atrium_stray`, Chair1.

![guide layers](../results/gen_presence/guide_layers.jpg)

## Results

| result | folder | verdict |
|---|---|---|
| SDv2, normalize_latents, noise 0.5, 2 steps, 480x832 | `sdv2_nl_n05/` | best real-time-class result: reads as a real woman seated in the office; sweater, hair and hands become plausible; real face pasted |
| SDv2, noise 0.35 | `sdv2_nl_n035/` | stays closer to the avatar, keeps more "fur" from the LHM++ body |
| SDv2, TAEHV decoder, 1 step, 480x832 | `sdv2_nl_n05_tae_s1/` | close to the 2-step result, slightly softer |
| SDv2, TAEHV, 1 step, 352x640 | `sdv2_nl_n05_tae_s1_352/` | fastest; frame 1 is good, later frames slide back to the furry avatar look |
| Wan2.2-Animate-14B replace + relighting LoRA, 20 steps, 1280x720 | `wan_animate/` | best quality, offline: clearly the real caller (face, grey-blonde hair, knit sweater, jeans) seated on the chair, lit by the room; faint dark halo where the avatar's hair mass was, arms slightly smeared |

Each folder has `side_by_side.mp4` (input | avatar guide | composite), `side_by_side_frames.jpg`,
`composite.mp4`, `composite_frame.jpg`.

### What works
- The 3D guide does the hard part: the person sits at the right place, scale, perspective and
  lighting in the room, on a real chair, with a contact shadow. The room never flickers
  because only masked pixels come from the generator.
- Pasting the real face before diffusion anchors identity and expression; pasting it again
  after diffusion fixes StreamDiffusionV2's identity drift. Lip motion is the real one.
- Wan2.2-Animate (pose from ViTPose on our render, face motion from the real webcam crops,
  room as background, body mask from our renderer, join photo as reference) produces a
  composite that reads as the actual person sitting in the room: the quality target.
- StreamDiffusionV2 at noise 0.5 repairs what LHM++ gets wrong from a head-and-shoulders
  frame (hair read as a fur coat, unseen arms): the output wears a plausible knit sweater.

### What does not (yet)
- SDv2 (real-time) identity below the face is invented: clothing colour and hair length drift between frames
  and from the real person (level-2 fix: short identity LoRA on the join clip).
- Hands: the webcam rarely sees them (below), so gestures are mostly synthesized; 1.3B
  diffusion makes soft, sometimes fused hands.
- Face paste seam is visible on large head turns; the face is the webcam's, lit by the home
  office, only tone-matched to the room.
- Legs and lap under the desk edge are guessed (AvatarPilot seated pose, not tracked).

## Speed

StreamDiffusionV2 end-to-end (VAE encode + DiT + decode), H100 on Modal
(`results/gen_presence/fps_h100.json`):

| config | fps | DiT fps | chunk latency (4 frames) |
|---|---|---|---|
| 480x832, 2 steps, Wan VAE | 14.5 | 32 | 0.27 s |
| 480x832, 1 step, Wan VAE (no normalize) | 19.3 | 58 | 0.21 s |
| 480x832, 2 steps, TAEHV | 23.1 | 42 | 0.17 s |
| 480x832, 1 step, TAEHV | 21.7 | 41 | 0.18 s |
| 352x640, 1 step, TAEHV | 25.5 | 42 | 0.15 s |

Guide render (room + body + shadow, 1280x720): 18-21 ms/frame on L40S. Tracking (MediaPipe)
runs in the caller's browser or at 30+ fps on CPU. Wan2.2-Animate-14B: offline only,
1323 s for 167 frames at 1280x720, 20 steps on one H100 (~7.9 s/frame, ~0.13 fps).

**RTX 5090 estimate.** The 5090 has roughly 40-60% of an H100's dense bf16 throughput and
32 GB. SDv2 1.3B fits. Expect about 9-13 fps at 480x832 / 1 step / TAEHV and 11-15 fps at
352x640, plus ~10 ms render, so ~10-12 fps end-to-end at about 0.3-0.4 s latency. Reaching
15+ fps needs the paper's TensorRT/compiled path or a second GPU (SDv2's pipeline-parallel mode).

**Proposed minimal real-time config.** One GPU: MediaPipe in the browser -> pose.py retarget
-> gsplat guide at 480x832 -> real face paste -> SDv2 1.3B, 1 step, TAEHV, normalize_latents,
noise 0.5, fixed descriptive prompt of the caller -> mask composite + face paste. H100:
~20 fps, ~0.2 s added latency. 5090: ~10-12 fps.

## Zoom input and output

- **In:** Zoom RTMS (Realtime Media Streams) gives an app the per-participant video stream
  (H.264, 5-30 fps, SD to FHD) without a bot joining as a visible tile; the Meeting SDK raw
  data API is the bot alternative. Locally, OBS/NDI capture of a gallery tile also works for
  demos.
- **Out:** publish the composite as a virtual camera (OBS Virtual Camera, v4l2loopback on
  Linux) selected as the camera of a "room" participant, or send raw frames with the Meeting
  SDK. The room view then appears as a normal Zoom tile.

## Is webcam tracking accurate enough for gestures? (for Eyal)

Measured on the test clip (`results/gen_presence/tracking/`), typical Zoom framing,
shoulder width ~500 px at 1080p:

- **Head, face, shoulders: yes.** Face found in 100% of frames; MediaPipe and RTMW shoulders
  agree to 6-8% of shoulder width; head pose and 52 blendshapes are stable.
- **Hands: mostly not visible.** MediaPipe found a hand in only 10-13% of frames, RTMW in
  31-37%; hands are at or below the bottom edge most of the time. When both see a hand, they
  disagree by more than a palm length (hands cut by the frame edge), so finger poses are
  unreliable. Elbows are below the frame almost always.
- **Arm depth is unreliable**: MediaPipe pushes hands far forward; we damp depth by 0.5.

So: big, upper-body gestures (raising a hand, pointing up, waving near the face, nodding,
leaning) transfer; precise hand shapes and anything below the chest do not. Practical
recipe: RTMW-class whole-body tracking with temporal filtering, semantic gesture retargeting
(AvatarPilot) for what the camera cannot see, and let the generator hide small errors. Asking
callers to sit a little further back (hands in frame) helps more than any model change.

## Next steps
1. Level 2: per-person identity LoRA (Wan 1.3B / SDv2) from the 5-10 s join clip, so clothing
   and hair stay the caller's; a LoRA mapping LHM++ renders to photos.
2. Better avatar input: a short "lean back and wave" join clip instead of one face frame, so
   LHM++ sees arms and torso.
3. Feed our own projected keypoints as Wan's pose map (ViTPose on a seated frontal avatar
   returns standing legs).
4. Generated shadows and chair occlusion from the depth layer; temporal face-seam blending.
5. Close the gap between Wan-Animate quality (0.13 fps) and SDv2 speed (20 fps): use
   Wan-Animate offline to render a short identity set at join time and train the level-2
   LoRA on it, or switch to a distilled real-time Animate model when weights appear.
6. Live loop on one GPU with Zoom RTMS in and a virtual camera out.

## Citations
- T. Feng et al. (with C. Xu, K. Keutzer). StreamDiffusionV2: A Streaming System for Dynamic and Interactive
  Video Generation. MLSys 2026. github.com/chenfengxu714/StreamDiffusionV2
- Wang, Ofek, Kim, Panda, Won, Gonzalez Franco. AvatarPilot: Decoupling one-to-one motions
  from their semantics with weighted interpolations. ISMAR 2024 Adjunct.
- LHM / LHM++: Large Animatable Human Reconstruction Model (aigc3d/LHM).
- Wan Team. Wan2.2-Animate: Unified Character Animation and Replacement (2025).
  github.com/Wan-Video/Wan2.2. Wan2.1 (Wan-AI/Wan2.1-T2V-1.3B).
- Checked as real-time identity options (Dec 2026): Wan-Animate-2 Lite (announced, weights not
  released), LiveAnimate (real-time on 2xH100, no code), PersonaLive (real-time, portrait
  only, no seated full body). None replaces the guide + SDv2 path yet.
- MediaPipe Tasks (pose, hand, face landmarkers); RTMW via rtmlib (OpenMMLab).
- Zoom Realtime Media Streams (RTMS) and Meeting SDK raw data documentation.
