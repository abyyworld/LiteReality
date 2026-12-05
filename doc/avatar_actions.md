# Avatar actions in the shared room

People's avatars sit on a real chair (and swivel it), stand up, walk around the furniture to a
place, lean on the desk, point at and look at things, wave, pick up a small object, carry it,
hand it to another person, put it down and open the door, in the scanned room everyone shares.
The motion is motion capture, placed on the room's real objects.

## Based on AvatarPilot

This follows AvatarPilot: Cheng Yao Wang, Eyal Ofek, Hyunju Kim, Payod Panda, Andrea Stevenson
Won, Mar Gonzalez Franco. "AvatarPilot: Decoupling One-to-One Motions from their Semantics with
Weighted Interpolations". ISMAR 2024 Adjunct.
https://www.microsoft.com/en-us/research/wp-content/uploads/2024/10/ismar24a-sub4306-cam-i5.pdf.
No public repository could be found (2026-12-02), so this is a fresh implementation of the paper.

AvatarPilot's idea: the people in a call are in different physical rooms, so copying everyone's
motion one-to-one into the shared room makes avatars point at nothing and sit in mid-air. It
splits a motion into its one-to-one part and its meaning, retargets the meaning to the remote
room's own objects, and blends the two per joint group with a weighted interpolation.

The paper's formulas, as used here (`web/pilot.js`, `intents`):

- Compound mapping: `T = sum_i w_i T_i / sum_i w_i` (eq. 1), over the candidate objects and
  people i in the shared room plus the identity (one-to-one) mapping.
- Gaze: `w_i = max(1 / theta_i, eps)`, theta the angle between the head ray and object i.
- Pointing: `w_i = max(1 / (theta_i * |d_i|), eps)`, theta from the eye-finger ray, d the distance.
- Locomotion: `w_i = max(1 / |d_i|, eps)`; walking avoids obstacles (a path on the room grid).
- A ray that hits object i in the sender's site maps onto object i's frame in the shared room
  (`M_hit* M_hit^-1 target`), else the compound T applies.

Adaptation: the sender's site is their desk and screen. The eye-finger ray and the head ray go
through a modeled screen (0.6 m away, 0.34 m wide, 0.1 m below the eyes; `?screenW`, `?screenD`)
into the shared room as the sender sees it, so a point at the chair on the screen is a point at
the real chair. The identity term uses a fixed angle of 0.12 rad for pointing and 0.15 for gaze,
so a gesture near the body stays one-to-one. Pointing counts only with the arm reaching toward
the screen. Weights ease in and out (0.15 to 0.3 s), so transitions are smooth. `?noap=1` turns
the intent off.

Per joint group:

| Joint group | One-to-one (tracked) | Semantic target | Weight |
|---|---|---|---|
| legs, hips, root | the tracked place (walk there when far) | chair seat, object, door, person | 1 during an action, 0 otherwise |
| arms | the pose tracker | reach to a real object, the door handle, the other person's hand, the carried object, the pointed-at object | by action phase and the pointing weights |
| head | the pose tracker | the gazed-at object or person | gaze weights |
| spine | the pose tracker over the clip | the captured motion (bend to pick up, sit) | clip phase |

## Motion

Captured motion from the CMU Graphics Lab Motion Capture Database (mocap.cs.cmu.edu, free for
all uses): walk 69_01, sit and stand 113_15, pick up 69_72, idle from 69_01.
`scripts/roomcall/bake_motions.py <cmu_dir>` parses the ASF/AMC files, cuts the clips and writes
`web/motions.json` (about 100 KB: 22-joint rotations as int16 quaternions, hips, ankles, wrists,
foot contacts). `web/motion.js` retargets them to each body by global rotation with per-bone rest
alignment, positions scaled by leg length:

- Walking: the phase advances by distance walked; a stance foot is pinned to the floor where the
  clip's flat foot stands (no sliding) and rolls off its toes with the clip; two-bone leg IK
  reaches it, and the hips drop only when a leg cannot reach (walking bob 0.82 to 0.85 m).
- Sit, stand, pick up: the whole clip is placed on the target (hips warped from where they are to
  the seat or the object), feet planted flat; 0.3 s cross-fades between kinds.

## Navigation and interactions (server, authoritative)

- `navigation.py`: an occupancy grid (5 cm cells) of the MuJoCo geoms between 5 cm and 1.7 m
  over the floor, dilated by 0.22 m; A*, string pulling, rounded corners.
- Every action carries its path and a shared timeline (accelerate 1.2 m/s2 to 1.0 m/s, turn
  2.4 rad/s; `actions.root_at` and its twin in pilot.js), so every browser shows the same step.
- Pick up: at the clip's grasp frame the server grabs the body in MuJoCo for owner
  `<peer>/hand`; it then follows the carrying hand. Give: walk to 0.95 m from the person,
  offer, they reach back, the grab moves to their hand. Put down: on a surface or the floor.
  Open: hand on the handle, the hinge pulled through its sweep. Swivel: the chair turns with the
  `turn` sim command and the seated legs turn with it.

## Pieces

- `actions.py`: objects (by name: `Chair0`, `Table0`, `Wall0_Door_0`, `ball`, ...; small free
  bodies under 6 kg can be carried), prompt parsing (Claude API tool use when
  `ANTHROPIC_API_KEY` is set, model `claude-haiku-5-5` or `ROOMCALL_ACTION_MODEL`; a keyword
  parser otherwise) and resolving to MuJoCo targets with a path.
- `server.py`: messages `act` and `posture`; pose messages carry the sender's AvatarPilot intent
  (`ap`); every state frame carries `actions` and `ap`, so everyone sees the same thing.
- `web/pilot.js`: the `Pilot` per body (mocap base layer, weighted upper body, arm and leg IK).
- `web/app.js`: the prompt box and the posture detector (`?noposture=1` turns it off).

## Checked

`results/actions/v2_e2e.py`: two headless Brave pages with a fake webcam (a public-domain seated
portrait) and a camera-less third page that films, in the demo room. Frame strips:
`results/actions/v2_*.jpg`. Unit tests: `tests/test_roomcall_actions.py`.

## Limits

- The sender's own first-person view does not follow the action.
- No ANTHROPIC_API_KEY in the Modal secrets yet, so the live site uses the keyword parser.
- One captured clip per motion (no style variety); turning on the spot uses the walk clip.
- Objects are carried in the left hand only; a door is opened with the right hand.
- Posture from a desk webcam is a guess: hips out of view counts as seated.
