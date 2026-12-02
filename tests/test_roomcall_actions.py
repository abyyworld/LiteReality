import mujoco
import numpy as np

from litereality_agent.room_ops.roomcall import actions

XML = """<mujoco><worldbody>
  <geom type="plane" size="3 3 0.1"/>
  <body name="Chair0" pos="1 0 0.45"><freejoint/>
    <geom name="Chair0_seat" type="box" size="0.2 0.2 0.02"/>
    <geom name="Chair0_back" type="box" pos="0 0.2 0.25" size="0.2 0.02 0.25"/>
    <geom name="Chair0_leg" type="box" pos="0 0 -0.22" size="0.02 0.02 0.22"/>
  </body>
  <body name="Chair1" pos="-1 0 0.45"><freejoint/>
    <geom name="Chair1_seat" type="box" size="0.2 0.2 0.02"/>
    <geom name="Chair1_leg" type="box" pos="0 0 -0.22" size="0.02 0.02 0.22"/>
  </body>
  <body name="Table0" pos="0 2 0.37"><geom name="Table0_top" type="box" size="0.8 0.4 0.02"/></body>
  <body name="Wall0_Door_0" pos="0 -2 1"><geom type="box" size="0.45 0.02 1"/></body>
</worldbody></mujoco>"""


def _objs():
    m = mujoco.MjModel.from_xml_string(XML)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return actions.objects(m, d)


def test_keywords():
    p = actions.parse_keywords
    assert p("sit on the chair by the window") == {"kind": "sit", "target": "chair", "near": "window"}
    assert p("go to the door")["kind"] == "goto"
    assert p("point at the monitor") == {"kind": "point", "target": "monitor", "near": None}
    assert p("lean on the desk")["target"] == "table"
    assert p("wave")["kind"] == "wave"
    assert p("stand up")["kind"] == "stand"
    assert p("blorp") is None


def test_sit_takes_the_nearest_free_chair_facing_away_from_its_back():
    objs = _objs()
    me = np.array([0.8, -0.5, 1.6])
    a = actions.resolve({"kind": "sit"}, objs, me, set())
    assert a["o"] == "Chair0" and abs(a["seat"] - 0.47) < 1e-3 and a["f"] == [0.0, -1.0]
    b = actions.resolve({"kind": "sit"}, objs, me, {"Chair0"})
    assert b["o"] == "Chair1"
    assert isinstance(actions.resolve({"kind": "sit"}, objs, me, {"Chair0", "Chair1"}), str)


def test_goto_and_lean_stand_off_the_object():
    objs = _objs()
    me = np.array([0.0, 0.0, 1.6])
    g = actions.resolve({"kind": "goto", "target": "door"}, objs, me, set())
    assert g["o"] == "Wall0_Door_0" and abs(g["p"][1] - (-2 + 0.02 + 0.55)) < 1e-3
    lean = actions.resolve({"kind": "lean", "target": "table"}, objs, me, set())
    assert lean["o"] == "Table0" and abs(lean["at"][2] - 0.39) < 1e-3
    assert isinstance(actions.resolve({"kind": "point", "target": "monitor"}, objs, me, set()), str)
