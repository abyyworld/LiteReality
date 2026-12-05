# Generative telepresence results

See `doc/generative_telepresence.md` for the design, numbers and verdicts. All results are
level 1 (pretrained models, conditioning and prompting only).

- `guide_layers.jpg`, `guide_face.mp4`: the avatar guide (room + LHM++ body + real face) and
  its layers (depth, normals, mask, skeleton, clean room).
- `sdv2_*/`: StreamDiffusionV2 composites; `wan_animate/`: Wan2.2-Animate-14B composite.
  Each has `side_by_side.mp4` (input | guide | composite) and still frames.
- `fps_h100.json`: StreamDiffusionV2 timings on H100.
- `tracking/`: MediaPipe vs RTMW webcam tracking metrics and overlay.

Input video: Bernadette Meehan, Wikimedia Commons, uploaded by MPossoupe (WMF), CC BY-SA 4.0.
The derived frames and videos here are shared under CC BY-SA 4.0.
