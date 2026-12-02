# Avatar actions in the big cubicle room (2026-12-02)

AvatarPilot-style actions (see doc/avatar_actions.md), checked on the live site after deploy, two
headless Brave pages (`act_e2e.py`): Ann with a fake webcam (a public-domain seated portrait at a
desk, Grover Cleveland, LOC LCCN96525249; her LHM++ body built on Modal), and a viewer with no
camera. Ann typed the prompts in the action box; the viewer took the pictures.

- `cubicle_1_seated.jpg`: nobody asked; Ann's pose tracker saw her seated (no hips in view), so
  her avatar walked to the nearest free chair (Chair1), turned and sat: pelvis 0.72 m, knees
  0.50 m, ankles 0.09 m over the floor (seat top 0.54 m), facing the desk.
- `cubicle_2_walking_to_door.jpg`: "go to the door": she stood up and walked there with the gait.
- `cubicle_3_at_door.jpg`: arrived, facing the door.
- `cubicle_4_wave.jpg`: "wave": the right forearm waves; she stays at the door.
- `cubicle_5_point_at_door.jpg`: "point at the door": the arm aimed at the real door.

Parser: keywords (no ANTHROPIC_API_KEY in Modal). Not checked: two people asking for the same
chair on the live site (unit-tested in tests/test_roomcall_actions.py), voice input in a real
browser, lean on the desk on the live site. Modal spend: about $0.3 (LHM++ bodies, room server).
