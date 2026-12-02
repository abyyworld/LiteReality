# Avatar actions in the shared room

People's avatars can sit on a chair, stand up, walk to a place, lean on the desk, point at a
thing and wave, in the scanned room everyone shares.

## Based on AvatarPilot

This follows AvatarPilot: Cheng Yao Wang, Eyal Ofek, Hyunju Kim, Payod Panda, Andrea Stevenson
Won, Mar Gonzalez Franco. "AvatarPilot: Decoupling One-to-One Motions from their Semantics with
Weighted Interpolations". ISMAR 2024 Adjunct.
https://www.microsoft.com/en-us/research/?p=1096809. The authors say AvatarPilot is open source,
but no public repository could be found (GitHub search, 2026-12-02), so this is a fresh
implementation of the paper's idea.

AvatarPilot's idea: the people in a call are in different physical rooms, so copying everyone's
motion one-to-one into the shared room makes avatars point at nothing and sit in mid-air. It
splits a motion into its **one-to-one** part and its **meaning**, re-targets the meaning to the
remote room's own objects, and blends the two with a **weighted interpolation**: weight 0 is pure
tracking, weight 1 is the semantic target.

How that maps here:

| At home (sender) | In the shared room (every receiver) | Weight |
|---|---|---|
| sits at their desk (pose tracker: hips out of view, or thighs level) | walks to the nearest free chair, turns, sits: hips on the seat, knees bent, feet on the floor (leg IK) | sit weight 0 to 1 over 1.1 s once there |
| stands up | stands up, walks back to their own tracked place | back to 0, then one-to-one again |
| arms, head, gestures near the body | one-to-one from the pose tracker, also while seated | 0 |
| "point at the door" | the arm aimed at the real door, the body turned toward it | eased in and out over 6 s |
| "lean on the desk" | walks to the desk edge, chest forward, both hands on the top | 0 to 1 over 0.6 s |
| "go to the door", "wave" | walk with the procedural gait / a wave of the right forearm | |

## Pieces

- `src/litereality_agent/room_ops/roomcall/actions.py` (server): finds the room's objects among
  the MuJoCo bodies by name (`Chair0`, `Table0`, `Wall0_Door_0`, ...), a chair's seat height and
  facing from its `_seat` and `_back` geoms, turns a prompt into `{kind, target, near}` (Claude
  API with tool use when `ANTHROPIC_API_KEY` is set, model `claude-haiku-5-5` or
  `ROOMCALL_ACTION_MODEL`; a keyword parser otherwise) and resolves it to MuJoCo-frame targets.
  A chair is taken by one person at a time. A placed action ends when the sender walks
  themselves away (0.9 m) and a seat follows its chair if someone moves the chair.
- `server.py`: messages `act` (`text`, or `kind`/`target`/`near`) and `posture` (`seated`); every
  state frame carries `actions` (peer id to action, with a gesture as `g`), so everyone sees the
  same thing.
- `web/pilot.js` (every receiver): the `Pilot` per body: where its feet go (its tracked place or
  the action's, walked to with the gait), the seated legs (two-bone IK of `Gait.legIK`), the
  chest lean, the wave and the arm aimed at a real object, each with its weight.
- `web/app.js`: the prompt box (bottom left, "Say" uses the Web Speech API where the browser has
  it) and the posture detector on the sender's pose tracker (held 1.5 s; `?noposture=1` turns it
  off).

## Limits

- Walking goes in a straight line; it can pass through furniture on the way.
- The sender's own first-person view does not follow the action (they see their own tracked body).
- No ANTHROPIC_API_KEY exists in the Modal secrets yet, so the live site uses the keyword parser.
- Picking up and handing over objects is not done.
- Posture from a desk webcam is a guess: hips out of view counts as seated.
