# One-photo bodies (2026-12-02)

`one_photo_body.jpg`: one webcam-like frame (head and shoulders only; a public-domain Library of
Congress portrait, LCCN2005692477, cropped 4:3) became a full 3D Gaussian body with LHM++ on Modal
(120k splats, legs and shoes made up by the model), then a second browser saw it standing in the
local room call, feet on the floor, the live face over the head.

How it was run: `python -m litereality_agent.room_ops.roomcall --demo --avatars modal`, two headless
Brave windows (Playwright), A with a fake camera playing that frame, B with no camera. A joined,
the page picked a good frame from its pose tracker by itself and sent it as one photo; the body was
ready in ~15 s on a warm L4 (about 80 s from cold).

- Size: every body is scaled in the browser to 1.75 m (`fitHeight` in web/app.js), the camera's
  own eye height basis; the model's guess was 1.76 m here.
- Licence check: LHM (Apache-2.0 weights, half-body capable) is not permissive end to end: it
  loads Sapiens-1B (CC-BY-NC-4.0) and takes body shape from Multi-HMR (CC BY-NC-SA), and every
  such model uses SMPL-X (non-commercial). LHM++ (already deployed, CC-BY-NC weights, no Sapiens)
  stays the model: research use only, not a product licence.
- Modal spend for this work: about $0.40.
