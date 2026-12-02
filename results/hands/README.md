# Hands-free grabbing with the webcam (2026-12-02)

The room call now tracks both hands with MediaPipe HandLandmarker (float16, vendored as
web/hand_landmarker.task, in its own worker, ~30 Hz, about 19 ms a frame on WebAssembly; the page
kept 60 fps with camera, pose, face and hand trackers running). It replaces "reach toward the
screen" on the pose tracker's wrists.

- Each hand is a point in the room: left/right and up/down from where it is in the picture
  (mirrored), depth from how much nearer the camera than the body it is (its size in pixels
  against its real size; the body's distance from the pose tracker's shoulders). One Euro filters
  on all 21 landmarks and on the depth.
- Close the hand (fist or pinch, hysteresis 0.62 / 0.38) on an object in reach to grab it; it
  follows the hand, nearer and farther too. Open it to let go: a "push" with the hand's velocity
  throws it. An open hand moving into an object pushes it (new "push" message: the server gives
  the touched point the hand's speed through MuJoCo's mass matrix, so doors swing and drawers
  slide). Doors and drawers: grab and pull.
- Feedback: a thin, semi-transparent outline of each tracked hand plus a ring at the palm, blue
  when an object is in reach (the object glows), filled while holding.

Checked in the local demo room with synthetic HandLandmarker results fed through `?debug=1`
`__roomcall.feedHands` (no real hands available here); the real tracker was started on a fake
webcam to measure its cost. `demo_1_hover.jpg` (open hand on a chair, chair glows),
`demo_2_grab.jpg` (fist: grabbed), `demo_3_carry.jpg` (carried up, right and nearer),
`demo_5_thrown.jpg` (opened while moving: thrown ~2.4 m), `demo_4_push.jpg` (open palm pushed
into the other chair: knocked over), `demo_6_cabinet_door.jpg` (grabbed and pulled open).
On the live site's "big cubicle room" (photoreal, after deploy, same synthetic hands):
`cubicle_1_hover.jpg`, `cubicle_2_grab.jpg`, `cubicle_3_carry.jpg` (office chair lifted and carried
toward me), `cubicle_4_pushed.jpg` (the other chair shoved 25 cm by an open palm). The first live
push failed (numpy 2 in the container); fixed and redeployed.
Not checked: real hands in front of a real webcam (depth gains are guesses to tune).
