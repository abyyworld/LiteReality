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

## Fix: a body sunk into the floor in a scanned room (2026-12-02)

Seen live in "big cubicle room": someone else's body showed as a knee-high figure, legs folded,
sunk into the floor, their webcam over its chest. Cause: the receiver's gait (`Gait.update` in
web/body.js) compared the pelvis height over the floor with the ankle target in world Y, so in a
room whose floor is not at Y = 0 (this one is at -1.27 m) the pelvis was pulled 1.3 m down and the
legs folded up to reach it. The demo room's floor is at 0, which is why it looked right there.
Now the ankle is measured from the floor too, and a new floor height resets the feet.

The plain webcam (Hologram off) on a body is now cropped to the head and life-size, its eyes on
the body's eyes, like the cut-out.

Checked on the live site's "big cubicle room" with this code routed in (Playwright, two headless
Brave pages; the sender's fake webcam is a public-domain seated portrait at a desk, Grover
Cleveland, LOC LCCN96525249): `before_sunk.jpg` (old code), `fixed_standing_wide.jpg`,
`fixed_standing_front.jpg` (pelvis 0.96 m and eyes 1.59 m over the floor, feet on it),
`fixed_hologram_head.jpg`, `fixed_plain_video_on_head.jpg`.
