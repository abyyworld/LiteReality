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


BALL = ('<body name="ball" pos="0.5 -1 0.1"><freejoint/><geom type="sphere" size="0.1" mass="0.4"/></body>'
        '<body name="Wall1" pos="0 3.5 1"><geom type="box" size="2 0.02 1"/></body>')


def _scene():
    m = mujoco.MjModel.from_xml_string(XML.replace("</worldbody>", BALL + "</worldbody>"))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d


def test_keywords_for_interactions():
    p = actions.parse_keywords
    assert p("pick up the ball")["kind"] == "pickup" and p("pick up the ball")["target"] == "ball"
    assert p("give it to Ana", ["Ana"]) == {"kind": "give", "target": "Ana", "near": None}
    assert p("put it on the table") == {"kind": "putdown", "target": "table", "near": None}
    assert p("open the door")["kind"] == "open"
    assert p("swivel left")["kind"] == "swivel"


def test_grid_paths_around_the_table():
    from litereality_agent.room_ops.roomcall import navigation
    m, d = _scene()
    g = navigation.Grid(m, d)
    assert not g.is_free([0.0, 2.0]) and g.is_free([0.0, 0.0])
    path, ok = navigation.plan(g, [0.0, 1.0], [0.0, 3.0])
    assert ok and len(path) > 2                      # not straight through the table
    assert all(g.is_free(p) for p in path)
    assert navigation.path_length(path) > 2.0


def test_pickup_give_and_door_resolve():
    from litereality_agent.room_ops.roomcall import navigation
    m, d = _scene()
    objs = actions.objects(m, d)
    assert objs["ball"]["small"]
    g = navigation.Grid(m, d)
    me = {"root": [0.0, 0.0, 0.0], "floor": 0.0}
    a = actions.resolve({"kind": "pickup", "target": "ball"}, objs, np.array([0, 0, 1.6]), set(), grid=g, me=me)
    assert a["o"] == "ball" and a["low"] and a["path"][0] == [0.0, 0.0]
    assert actions.resolve({"kind": "give"}, objs, np.array([0, 0, 1.6]), set(), grid=g, me=me) == "I am not holding anything"
    people = {"Ana": {"id": "p2", "root": [0.0, -1.2, 0.0]}}
    gv = actions.resolve({"kind": "give", "target": "ana"}, objs, np.array([0, 0, 1.6]), set(), grid=g, people=people,
                         held="ball", me=me)
    assert gv["to"] == "p2" and abs(gv["p"][1] + 0.25) < 0.05


def test_timeline_reaches_the_place_facing_the_right_way():
    a = {"path": [[0, 0], [2, 0], [2, 1]], "L": 3.0, "p": [2, 1, 0], "f": [-1.0, 0.0]}
    T = actions.arrive_time(a)
    assert abs(actions.s_at(actions.walk_time(3.0), 3.0) - 3.0) < 1e-9
    x, y, yaw = actions.root_at(a, T + 0.01)
    assert abs(x - 2) < 1e-6 and abs(y - 1) < 1e-6 and abs(abs(yaw) - np.pi) < 1e-6
    x, y, _ = actions.root_at(a, 0.5 * actions.walk_time(3.0))
    assert abs(x - 1.5) < 0.05 and abs(y) < 1e-6
