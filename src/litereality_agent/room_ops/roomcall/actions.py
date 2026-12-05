"""Avatar actions in the shared room: sit (and swivel), walk to a place, lean, point, wave, pick up
and carry a small object, hand it to someone, put it down, open the door.

The method is AvatarPilot's (Cheng Yao Wang, Eyal Ofek, Hyunju Kim, Payod Panda, Andrea Stevenson
Won, Mar Gonzalez Franco, "AvatarPilot: Decoupling One-to-One Motions from their Semantics with
Weighted Interpolations", ISMAR 2024 Adjunct): what a person does at home is split into its
one-to-one motion (arms, head, gestures near the body, sent as tracked joints) and its meaning
(I am sitting; I am pointing at that; I am grabbing that), and the meaning is re-targeted to the
shared room's own objects. Each receiver blends the two per joint group with weights (w = 0 pure
tracking, w = 1 the semantic target). See doc/avatar_actions.md.

This module is the server half. It turns a request (the sender's posture changed, or a typed or
spoken prompt) into one resolved action in the MuJoCo frame (Z up) with a walkable path
(`navigation.py`) and a timeline every browser plays the same way (`root_at` here and its twin in
web/pilot.js), and it says where the avatar's hand is at each moment of an interaction, so the
server's physics stays authoritative: a carried object is a grab of the room's sim that follows the
avatar's hand, a door is pulled open by a grab on its handle, a chair swivels on the sim.

Objects are found by name among the room's bodies (the scene builder names them "Chair0",
"Table0", "Wall0_Door_0"; the demo room "chair_1", "table", ...). A chair's seat and back are its
"<name>_seat" and "<name>_back" geoms when it has them, which give the seat height and which way
the chair faces. A "small object" (what can be picked up) is a free body under 0.45 m and 6 kg.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import time
from pathlib import Path

import mujoco
import numpy as np

log = logging.getLogger(__name__)

KINDS = ("sit", "stand", "goto", "lean", "point", "wave", "stop", "pickup", "give", "putdown",
         "open", "swivel")
PLACED = ("sit", "goto", "lean", "pickup", "give", "putdown", "open", "follow")
# Words for the kinds of thing a prompt can name -> a substring of the body names that are one.
CATEGORIES = {
    "chair": ("chair", "seat", "stool", "sofa", "couch", "bench"),
    "table": ("table", "desk", "counter", "workbench"),
    "door": ("door", "exit", "doorway"),
    "cabinet": ("cabinet", "drawer", "shelf", "wardrobe", "cupboard"),
    "monitor": ("monitor", "screen", "computer", "display", "tv"),
    "window": ("window",),
    "ball": ("ball",),
    "mug": ("mug", "cup", "bottle", "can"),
    "box": ("box", "carton", "package", "cardboard"),
    "book": ("book", "notebook", "laptop", "phone", "remote", "pen"),
}
SMALL_M, SMALL_KG = 0.45, 6.0      # what a hand can pick up
WAVE_S, POINT_S = 4.0, 6.0          # how long a wave / a pointing gesture lasts
MOVED_AWAY_M = 0.9                  # the sender walking themselves this far ends a placed action
CLAUDE_MODEL = os.environ.get("ROOMCALL_ACTION_MODEL", "claude-haiku-5-5")

# ---- the shared timeline (mirrored in web/pilot.js: change both) ---------------------------
WALK_V, WALK_A, TURN_RATE = 1.0, 1.2, 2.4      # m/s, m/s^2, rad/s
REACH_S, OFFER_S, HANDOFF_S, PULL_S = 0.55, 0.9, 1.25, 1.3
CARRY = (0.30, 0.20, 0.92)          # carry point: forward, to the left, over the floor (m, left hand)
OFFER_H = 1.05                      # a handover happens at this height, half way between the two

# The package's web folder; in the Modal image the browser client is mounted on its own (hosted.py).
_MOTIONS = [Path(__file__).resolve().parent / "web" / "motions.json", Path("/roomcall-web/motions.json")]


def _clip_facts() -> dict:
    """What the server needs of the baked mocap clips (web/motions.json): durations, where the
    hips end up when seated relative to the feet, where the hand is at a pick's grasp."""
    out = {"sit": 1.8, "stand": 1.23, "pick": 1.97, "grasp": 0.67, "sit_back": 0.43,
           "pick_reach": [0.09, 0.24, 0.41]}
    try:
        m = json.loads(next(p for p in _MOTIONS if p.exists()).read_text())
        c = m["clips"]
        fps = float(m.get("fps", 30))
        out["sit"] = c["sit"]["n"] / fps
        out["stand"] = c["stand"]["n"] / fps
        out["pick"] = c["pick"]["n"] / fps
        out["grasp"] = c["pick"]["grasp"] / fps
        out["sit_back"] = -float(c["sit"]["hip"][-1][2])
        out["pick_reach"] = c["pick"]["wr"][c["pick"]["grasp"]][c["pick"]["hand"]]
    except Exception:  # noqa: BLE001 - the defaults are close to the clips
        log.info("roomcall: motions.json not read; clip defaults", exc_info=True)
    return out


CLIP = _clip_facts()


# ---- the room's objects --------------------------------------------------------------------

def _category(name: str) -> str | None:
    n = name.lower()
    for cat, words in CATEGORIES.items():
        if any(w in n for w in words):
            return cat
    return None


def _subtree(model: mujoco.MjModel, b: int) -> set[int]:
    out = {b}
    for c in range(b + 1, model.nbody):
        if model.body_parentid[c] in out:
            out.add(c)
    return out


def _geom_box(model, data, g) -> tuple[np.ndarray, np.ndarray]:
    """World AABB (lo, hi) of one geom from its local AABB."""
    c, h = model.geom_aabb[g, :3], model.geom_aabb[g, 3:]
    R = data.geom_xmat[g].reshape(3, 3)
    wc = data.geom_xpos[g] + R @ c
    wh = np.abs(R) @ h
    return wc - wh, wc + wh


def objects(model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, dict]:
    """Every named body that is a thing (not the world, walls or floor): its world AABB, and for
    a chair the seat (centre on top, Z up) and which way it faces; for a door its hinge; whether
    it is small enough to pick up."""
    out = {}
    for b in range(1, model.nbody):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b)
        if not name or model.body_parentid[b] != 0:
            continue
        sub = _subtree(model, b)
        geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] in sub
                 and not (model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0)]
        if not geoms:
            geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] in sub]
        if not geoms:
            continue
        los, his, seat, back, boxes = [], [], None, None, []
        for g in geoms:
            lo, hi = _geom_box(model, data, g)
            R = data.geom_xmat[g].reshape(3, 3)
            boxes.append((data.geom_xpos[g] + R @ model.geom_aabb[g, :3], R, model.geom_aabb[g, 3:].copy()))
            los.append(lo)
            his.append(hi)
            gname = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "").lower()
            if gname.endswith("_seat") or gname == "seat":
                seat = (lo, hi)
            elif gname.endswith("_back") or gname == "back":
                back = (lo, hi)
        lo, hi = np.min(los, axis=0), np.max(his, axis=0)
        o = {"name": name, "id": b, "cat": _category(name), "lo": lo, "hi": hi, "c": (lo + hi) / 2,
             "boxes": boxes}
        jnt = int(model.body_jntadr[b]) if model.body_jntnum[b] else -1
        free = jnt >= 0 and model.jnt_type[jnt] == mujoco.mjtJoint.mjJNT_FREE
        o["free"] = bool(free)
        o["small"] = bool(free and float(np.max(hi - lo)) < SMALL_M
                          and float(model.body_subtreemass[b]) < SMALL_KG)
        if o["small"] and o["cat"] in (None, "chair", "table"):
            o["cat"] = o["cat"] if o["cat"] not in ("chair", "table") else None
        if jnt >= 0 and model.jnt_type[jnt] == mujoco.mjtJoint.mjJNT_HINGE:
            R = data.xmat[b].reshape(3, 3)
            o["hinge"] = {"p": data.xpos[b] + R @ model.jnt_pos[jnt], "axis": R @ model.jnt_axis[jnt],
                          "q": float(data.qpos[model.jnt_qposadr[jnt]]),
                          "range": model.jnt_range[jnt].tolist() if model.jnt_limited[jnt] else [0.0, 1.7]}
        if o["cat"] == "chair":
            if seat is None:   # no seat geom: a seat at 45 % of the height, the middle of the box
                sz = lo[2] + 0.45 * (hi[2] - lo[2])
                sc = np.array([o["c"][0], o["c"][1], sz])
            else:
                sc = np.array([(seat[0][0] + seat[1][0]) / 2, (seat[0][1] + seat[1][1]) / 2, seat[1][2]])
            if back is not None:
                f = sc[:2] - (back[0][:2] + back[1][:2]) / 2
            else:
                f = -sc[:2]                             # no back: face the room's middle
            f = f / (np.linalg.norm(f) or 1.0)
            o.update(seat=sc, front=f, floor=lo[2])
        out[name] = o
    return out


# ---- prompts -> structured actions ---------------------------------------------------------

def parse_keywords(text: str, people: list[str] | tuple = ()) -> dict | None:
    """The fallback parser: {"kind", "target" (a category or a person), "near" (a category)}."""
    t = text.lower().strip()
    if not t:
        return None
    words = re.findall(r"[a-z]+", t)

    def has(*ws):
        return any(w in words for w in ws)
    person = next((p for p in people if p and re.search(rf"\b{re.escape(p.lower())}\b", t)), None)
    if has("give", "hand", "pass", "toss") and (person or has("him", "her", "them")):
        return {"kind": "give", "target": person, "near": None}
    near = None
    # The last "by / near / on ..." clause names where (so "sit on the chair by the window" -> window).
    m = re.search(r"^(.*)\b(?:by|near|next to|beside|closest to|nearest to|at|on)\s+(?:the\s+)?([a-z ]+)$", t)
    head = t
    if m:
        cat = next((c for c, ws in CATEGORIES.items() if any(w in m.group(2) for w in ws)), None)
        if cat:
            near, head = cat, m.group(1)
    target = next((c for c, ws in CATEGORIES.items() if any(re.search(rf"\b{w}", head) for w in ws)), None)
    if target is None and near is not None:   # "point at the monitor": the clause was the target
        target, near = near, None
    if has("put", "place", "drop", "set", "leave") and not has("sit"):
        surface = near if near in ("table", "cabinet", "chair") else (target if target in ("table", "cabinet") else None)
        return {"kind": "putdown", "target": surface, "near": None}
    if has("pick", "grab", "take", "fetch", "bring", "lift", "get") and not has("seat", "sit", "up") or \
            (has("pick") and has("up") and target not in (None, "chair")) or \
            (has("get", "take", "grab") and target in ("ball", "mug", "box", "book")):
        return {"kind": "pickup", "target": target if target not in ("chair", "table", "door") else None,
                "near": near if near else (target if target in ("table", "chair") else None)}
    if has("open", "close", "shut") and (target in (None, "door", "cabinet")):
        return {"kind": "open", "target": target or "door", "near": None}
    if has("swivel", "spin", "rotate") or (has("turn") and has("chair", "around", "seat", "swivel")):
        side = "left" if has("left") else "right" if has("right") else None
        return {"kind": "swivel", "target": side or (target if target != "chair" else None), "near": None}
    if has("stop", "cancel", "reset", "back") and not has("sit", "wave", "point"):
        kind = "stop"
    elif has("stand", "get", "rise") and not has("sit", "seat"):
        kind = "stand"
    elif has("sit", "seat") or (target == "chair" and not has("point", "go", "walk")):
        kind, target = "sit", "chair"
    elif has("wave", "hello", "hi", "hey", "bye", "goodbye"):
        kind = "wave"
    elif has("point", "show", "look"):
        kind = "point"
    elif has("lean", "rest", "touch") or (target == "table" and not has("go", "walk")):
        kind = "lean"
        target = target or "table"
    elif has("go", "walk", "move", "come", "head", "approach") or target:
        kind = "goto"
        if person and not target:
            target = person
    else:
        return None
    return {"kind": kind, "target": target, "near": near}


def parse_claude(text: str, names: list[str], people: list[str] | tuple = ()) -> dict | None:
    """The Claude API version of the parser (only when ANTHROPIC_API_KEY is set): one forced tool
    call that names the action and the room's own objects / people."""
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return None
    try:
        import anthropic
        client = anthropic.Anthropic(timeout=8.0, max_retries=0)
        tool = {"name": "act", "description": "The one avatar action the person asked for.",
                "input_schema": {"type": "object", "properties": {
                    "kind": {"type": "string", "enum": list(KINDS),
                             "description": "sit/stand on a chair; goto a place; lean on a table; point/wave; "
                                            "pickup a small object; give the held object to a person; putdown "
                                            "the held object (target: a surface or null for the floor); open a "
                                            "door; swivel the chair one is sitting on (target: an object to face, "
                                            "or 'left'/'right'); stop: back to plain tracking."},
                    "target": {"type": ["string", "null"],
                               "description": "An exact object or person name from the lists, 'left'/'right' "
                                              "for swivel, or null."},
                    "near": {"type": ["string", "null"], "description": "An object the target is by, or null."}},
                    "required": ["kind"]}}
        msg = client.messages.create(
            model=CLAUDE_MODEL, max_tokens=200, tools=[tool], tool_choice={"type": "tool", "name": "act"},
            system="You turn a person's request into one action for their avatar in a shared 3D room. "
                   "Objects in the room: " + ", ".join(names) + ". People: " + (", ".join(people) or "none")
                   + ". Use these exact names for target/near.",
            messages=[{"role": "user", "content": text[:300]}])
        for block in msg.content:
            if block.type == "tool_use":
                a = dict(block.input)
                if a.get("kind") in KINDS:
                    return {"kind": a["kind"], "target": a.get("target"), "near": a.get("near"), "llm": True}
    except Exception:  # noqa: BLE001 - any failure falls back to the keyword parser
        log.info("roomcall: Claude action parse failed; keywords instead", exc_info=True)
    return None


# ---- resolving an action against the room --------------------------------------------------

def _pick(objs: dict, want: str | None, origin: np.ndarray, avoid: set[str] = frozenset(),
          small: bool = False) -> dict | None:
    """The object `want` names (an exact body name, or a category), nearest to `origin`."""
    pool = [o for o in objs.values() if o["name"] not in avoid and (o.get("small") or not small)]
    if not want:
        return min(pool, key=lambda o: float(np.linalg.norm(o["c"][:2] - origin[:2]))) if small and pool else None
    if want in objs and want not in avoid:
        return objs[want]
    w = want.lower()
    cat = next((c for c, ws in CATEGORIES.items() if c == w or w in ws or any(x in w for x in ws)), None)
    pool = [o for o in pool if (cat and o["cat"] == cat) or w in o["name"].lower()]
    if not pool:
        return None
    return min(pool, key=lambda o: float(np.linalg.norm(o["c"][:2] - origin[:2])))


def _closest(o: dict, origin: np.ndarray) -> np.ndarray:
    """The point of object `o` (its geoms' oriented boxes) horizontally nearest to `origin`."""
    best, bd = o["c"], 1e9
    for c, R, h in o["boxes"]:
        q = R.T @ (np.array([origin[0], origin[1], c[2]]) - c)
        q = np.clip(q, -h, h)
        w = c + R @ q
        dd = math.hypot(w[0] - origin[0], w[1] - origin[1])
        if dd < bd:
            best, bd = w, dd
    return best


def _approach(o: dict, origin: np.ndarray, gap: float) -> tuple[np.ndarray, np.ndarray]:
    """Where to stand `gap` m off object `o` on the side toward `origin` (floor point), and the
    horizontal direction to face (toward it)."""
    near = _closest(o, origin)
    d = origin[:2] - near[:2]
    if np.linalg.norm(d) < 1e-3:                  # standing in it: step back out toward the middle
        d = near[:2] - o["c"][:2]
    d = d / (np.linalg.norm(d) or 1.0)
    p = near[:2] + d * gap
    return np.array([p[0], p[1], o["lo"][2]]), -d


def _free_side(grid, o: dict, origin: np.ndarray, gap: float) -> tuple[np.ndarray, np.ndarray]:
    """`_approach`, but the side of the object the avatar can actually stand at (the grid), the
    one nearest `origin` among 12 directions when the straight one is blocked."""
    p, f = _approach(o, origin, gap)
    if grid is None or grid.is_free(p[:2]):
        return p, f
    best = None
    for k in range(12):
        a = 2 * math.pi * k / 12
        probe = o["c"][:2] + 3.0 * np.array([math.cos(a), math.sin(a)])
        q, g = _approach(o, np.array([probe[0], probe[1], 0.0]), gap)
        if grid.is_free(q[:2]):
            d = float(np.linalg.norm(q[:2] - origin[:2]))
            if best is None or d < best[0]:
                best = (d, q, g)
    return (best[1], best[2]) if best else (p, f)


def resolve(req: dict, objs: dict, origin: np.ndarray, taken: set[str], *, grid=None,
            people: dict | None = None, held: str | None = None, me: dict | None = None) -> dict | str:
    """A request ({"kind", "target", "near"}) and the sender's eye position (MuJoCo) -> the action
    every browser plays, or a short reason it cannot be done. `grid` (navigation.Grid) gives the
    path; `people` is {name: {"id", "root": [x, y, yaw]}} of the others; `held` the body this
    avatar carries; `me` its own {"root": [x, y, yaw], "floor"} (where the avatar is now)."""
    kind = req.get("kind")
    base = {"k": kind, "n": int(time.time() * 1000) % 2_000_000_000, "from": [round(float(v), 3) for v in origin]}
    if kind in ("stand", "stop"):
        return {**base, "k": "stop"}
    if kind == "wave":
        return {**base, "dur": WAVE_S}
    here = np.array(me["root"][:2]) if me else origin[:2]
    floor = me.get("floor") if me else None
    near = _pick(objs, req.get("near"), origin) if req.get("near") else None
    anchor = near["c"] if near else np.array([here[0], here[1], origin[2]])
    if kind == "swivel":
        return {**base, "k": "swivel", "target": req.get("target")}
    if kind == "give":
        if not held:
            return "I am not holding anything"
        if not people:
            return "nobody to give it to"
        who = req.get("target")
        name = next((n for n in people if who and n.lower() == str(who).lower()), None)
        if name is None:
            name = min(people, key=lambda n: math.dist(people[n]["root"][:2], here))
        pr = people[name]["root"]
        d = np.array(here) - np.array(pr[:2])
        d = d / (np.linalg.norm(d) or 1.0)
        p = np.array(pr[:2]) + d * 0.95
        if grid is not None and not grid.is_free(p):
            q = grid.nearest_free(p, 0.8)
            p = q if q is not None else p
        f = np.array(pr[:2]) - p
        f = f / (np.linalg.norm(f) or 1.0)
        fl = floor if floor is not None else 0.0
        return _with_path({**base, "o": held, "to": people[name]["id"], "toName": name,
                           "p": _r([p[0], p[1], fl]), "f": _r(f)}, grid, here)
    if kind == "putdown":
        if not held:
            return "I am not holding anything"
        surf = _pick(objs, req.get("target"), anchor, {held}) if req.get("target") else None
        if surf is not None:
            p, f = _free_side(grid, surf, np.array([here[0], here[1], 0.0]), 0.40)
            near_pt = _closest(surf, np.array([p[0], p[1], 0.0]))
            spot = np.array([p[0], p[1]]) + f * 0.58
            return _with_path({**base, "o": held, "on": surf["name"], "p": _r(p), "f": _r(f),
                               "at": _r([spot[0], spot[1], float(surf["hi"][2]) + 0.06]),
                               "edge": _r(near_pt)}, grid, here)
        return {**base, "o": held, "p": None, "floor": True}
    if kind == "sit":
        chairs = [o for o in objs.values() if o["cat"] == "chair" and o["name"] not in taken]
        if req.get("target") in objs and objs[req["target"]]["cat"] == "chair":
            chairs = [objs[req["target"]]] if req["target"] not in taken else []
        if not chairs:
            return "every chair is taken" if any(o["cat"] == "chair" for o in objs.values()) else "there is no chair here"
        ch = min(chairs, key=lambda o: float(np.linalg.norm(o["seat"][:2] - anchor[:2])))
        a = {**base, "o": ch["name"], **seat_fields(ch)}
        stand = np.array(a["p"][:2]) + np.array(a["f"]) * (CLIP["sit_back"] + 0.04)
        a["sp"] = _r([stand[0], stand[1], a["p"][2]])          # where the feet are while sitting down
        return _with_path(a, grid, here, goal=stand, ignore={ch["name"]})
    if kind == "pickup":
        o = _pick(objs, req.get("target"), anchor, {held} if held else set(), small=True)
        if o is None:
            what = req.get("target") or "small thing"
            return f"there is no {what} I can pick up here"
        if held:
            return "my hands are full"
        reach = CLIP["pick_reach"]             # where the left hand is at the grasp (clip frame)
        top = float(o["hi"][2]) - float(o["lo"][2])
        room_floor = (me or {}).get("floor")
        if room_floor is None:
            room_floor = grid.floor if grid is not None else float(o["lo"][2])
        on_floor = float(o["lo"][2]) - room_floor < 0.25
        gap = math.hypot(reach[0], reach[2]) if on_floor else 0.48
        p, f = _free_side(grid, {**o, "boxes": [(o["c"], np.eye(3), np.zeros(3))]},
                          np.array([here[0], here[1], 0.0]), gap)
        if on_floor:          # the clip's hand is ahead and a little left: stand so it lands on the object
            side = np.array([-f[1], f[0]])
            p[:2] = o["c"][:2] - f * reach[2] - side * reach[0]
        return _with_path({**base, "o": o["name"], "ob": int(o["id"]), "p": _r(p), "f": _r(f),
                           "at": _r(o["c"]), "low": bool(on_floor), "size": round(top, 3)},
                          grid, here, ignore={o["name"]})
    if kind == "open":
        o = _pick(objs, req.get("target") or "door", anchor)
        if o is None or "hinge" not in o:
            return "there is no door I can open here"
        return _door(o, base, grid, here)
    o = _pick(objs, req.get("target"), anchor)
    if o is None and people and req.get("target"):
        name = next((n for n in people if n.lower() == str(req["target"]).lower()), None)
        if name:
            pr = people[name]["root"]
            o = {"name": name, "c": np.array([pr[0], pr[1], 1.0]), "lo": np.array([pr[0] - 0.2, pr[1] - 0.2, 0.0]),
                 "hi": np.array([pr[0] + 0.2, pr[1] + 0.2, 1.7]),
                 "boxes": [(np.array([pr[0], pr[1], 1.0]), np.eye(3), np.array([0.2, 0.2, 0.8]))]}
    if o is None:
        what = req.get("target") or "that"
        return f"there is no {what} here"
    if kind == "point":
        return {**base, "o": o["name"], "at": _r(o["c"]), "dur": POINT_S}
    if kind == "lean":
        p, f = _free_side(grid, o, np.array([here[0], here[1], 0.0]), 0.30)
        edge = p[:2] + f * 0.42        # 12 cm onto the top from its edge
        return _with_path({**base, "o": o["name"], "p": _r(p), "f": _r(f), "at": _r([edge[0], edge[1], o["hi"][2]])},
                          grid, here)
    if kind == "goto":
        p, f = _free_side(grid, o, np.array([here[0], here[1], 0.0]), 0.55)
        return _with_path({**base, "o": o["name"], "p": _r(p), "f": _r(f)}, grid, here)
    return f"cannot {kind}"


def _door(o: dict, base: dict, grid, here) -> dict:
    """Open a hinged door with a hand on its handle: stand beside the handle out of the leaf's way,
    reach, grab the handle (the sim's grab), pull it along its arc, let go: it swings on."""
    hp, ax = np.array(o["hinge"]["p"]), np.array(o["hinge"]["axis"])
    leaf = max(o["boxes"], key=lambda b: float(np.prod(b[2][:2])))       # the leaf: biggest box
    c = leaf[0]
    u = c[:2] - hp[:2]
    width = 2 * float(np.linalg.norm(u))
    u = u / (np.linalg.norm(u) or 1.0)
    handle = np.array([hp[0] + u[0] * (width - 0.07), hp[1] + u[1] * (width - 0.07), 0.0])
    fl = float(o["lo"][2])
    handle[2] = fl + 1.0
    # Which side the leaf swings to when the hinge angle grows (toward its open range).
    sgn = 1.0 if o["hinge"]["range"][1] > 0 else -1.0
    n = np.cross(ax, np.array([u[0], u[1], 0.0]))[:2] * sgn
    n = n / (np.linalg.norm(n) or 1.0)
    # Pull from the swing side when we are on it, else push from the other side.
    pull = float(np.dot(np.array(here) - hp[:2], n)) > 0
    side = n if pull else -n
    stand = handle[:2] + side * 0.42 + u * (0.22 if pull else -0.05)
    if grid is not None and not grid.is_free(stand):
        q = grid.nearest_free(stand, 0.6)
        stand = q if q is not None else stand
    f = handle[:2] - stand
    f = f / (np.linalg.norm(f) or 1.0)
    a = {**base, "o": o["name"], "ob": int(o["id"]), "p": _r([stand[0], stand[1], fl]), "f": _r(f),
         "handle": _r(handle), "hinge": _r(hp), "axis": _r(ax), "pull": pull, "width": round(width, 3),
         "sweep": round(sgn * (1.0 if pull else 0.9), 3)}
    return _with_path(a, grid, here, ignore={o["name"]})


def _with_path(a: dict, grid, here, *, goal=None, ignore: set[str] = frozenset()) -> dict:
    """Attach the walkable path from where the avatar is now to the action's place."""
    from litereality_agent.room_ops.roomcall import navigation
    goal = np.asarray(goal if goal is not None else a["p"][:2], float)
    if grid is None:
        path = [_r(here), _r(goal)]
    else:
        g = grid.without(ignore) if ignore and hasattr(grid, "without") else grid
        path, _ = navigation.plan(g, here, goal)
    a["path"] = path
    a["L"] = round(navigation.path_length(path), 3)
    return a


def seat_fields(ch: dict) -> dict:
    return {"p": _r([ch["seat"][0], ch["seat"][1], ch["floor"]]), "f": _r(ch["front"]), "seat": round(float(ch["seat"][2]), 3)}


def _r(v) -> list[float]:
    return [round(float(x), 3) for x in v]


def describe(a: dict) -> str:
    k = a["k"]
    o = a.get("o", "")
    return {"sit": f"sitting on {o}", "goto": f"walking to {o}", "lean": f"leaning on {o}",
            "point": f"pointing at {o}", "wave": "waving", "stop": "back to tracking",
            "pickup": f"picking up {o}", "give": f"giving {o} to {a.get('toName', '')}",
            "putdown": f"putting {o} down", "open": f"opening {o}", "swivel": "swivelling the chair",
            "follow": "walking back"}.get(k, k)


def parse(text: str, names: list[str], people: list[str] | tuple = ()) -> dict | None:
    return parse_claude(text, names, people) or parse_keywords(text, people)


# ---- the timeline every browser plays (twin: web/pilot.js) ---------------------------------

def walk_time(L: float) -> float:
    d1 = WALK_V * WALK_V / (2 * WALK_A)
    if L <= 2 * d1:
        return 2 * math.sqrt(max(L, 0.0) / WALK_A)
    return L / WALK_V + WALK_V / WALK_A


def s_at(t: float, L: float) -> float:
    """Distance walked along a path of length L after t s (accelerate, cruise, slow down)."""
    T = walk_time(L)
    if t <= 0:
        return 0.0
    if t >= T:
        return L
    d1 = WALK_V * WALK_V / (2 * WALK_A)
    if L <= 2 * d1:
        tp = T / 2
        return 0.5 * WALK_A * t * t if t < tp else L - 0.5 * WALK_A * (T - t) ** 2
    t1 = WALK_V / WALK_A
    if t < t1:
        return 0.5 * WALK_A * t * t
    if t > T - t1:
        return L - 0.5 * WALK_A * (T - t) ** 2
    return d1 + WALK_V * (t - t1)


def _point(path, s: float) -> np.ndarray:
    for i in range(len(path) - 1):
        a, b = np.array(path[i], float), np.array(path[i + 1], float)
        seg = float(np.linalg.norm(b - a))
        if s <= seg or i == len(path) - 2:
            return a + (b - a) * (min(max(s, 0.0), seg) / (seg or 1.0))
        s -= seg
    return np.array(path[-1], float)


def _ang(a: float) -> float:
    return a - 2 * math.pi * math.floor((a + math.pi) / (2 * math.pi))


def end_yaw(a: dict) -> float:
    path, L = a.get("path") or [], float(a.get("L", 0.0))
    if len(path) < 2 or L < 0.05:
        return math.atan2(a["f"][1], a["f"][0]) if a.get("f") else 0.0
    d = _point(path, L) - _point(path, max(0.0, L - 0.3))
    return math.atan2(d[1], d[0])


def turn_time(a: dict) -> float:
    if not a.get("f"):
        return 0.0
    return abs(_ang(math.atan2(a["f"][1], a["f"][0]) - end_yaw(a))) / TURN_RATE


def arrive_time(a: dict) -> float:
    """Seconds from the action's start until it stands at its place facing the right way (after
    standing up from a chair first: `pre`)."""
    return float(a.get("pre", 0.0)) + walk_time(float(a.get("L", 0.0))) + turn_time(a)


def root_at(a: dict, t: float) -> tuple[float, float, float]:
    """Where the avatar's root is (MuJoCo floor x, y) and its yaw, t s into the action."""
    path, L = a.get("path") or [], float(a.get("L", 0.0))
    t = t - float(a.get("pre", 0.0))
    if len(path) < 2:
        p = a.get("p") or [0.0, 0.0]
        f = a.get("f") or [1.0, 0.0]
        return float(p[0]), float(p[1]), math.atan2(f[1], f[0])
    tw = walk_time(L)
    if t < tw:
        s = s_at(max(t, 0.0), L)
        p = _point(path, s)
        d = _point(path, min(L, s + 0.3)) - _point(path, max(0.0, s - 0.2))
        return float(p[0]), float(p[1]), math.atan2(d[1], d[0])
    p = _point(path, L)
    y0 = end_yaw(a)
    if not a.get("f"):
        return float(p[0]), float(p[1]), y0
    y1 = math.atan2(a["f"][1], a["f"][0])
    dy = _ang(y1 - y0)
    k = min(1.0, (t - tw) * TURN_RATE / (abs(dy) or 1.0))
    return float(p[0]), float(p[1]), y0 + dy * k


def carry_point(root: tuple[float, float, float], floor: float, scale: float = 1.0) -> np.ndarray:
    """Where a carried object is held (left hand, in front at the waist), MuJoCo frame."""
    x, y, yaw = root
    f = np.array([math.cos(yaw), math.sin(yaw)])
    left = np.array([-f[1], f[0]])
    p = np.array([x, y]) + f * CARRY[0] * scale + left * CARRY[1] * scale
    return np.array([p[0], p[1], floor + CARRY[2] * scale])


def door_handle(a: dict, q: float) -> np.ndarray:
    """The handle of action a's door when the hinge has turned by q (rad) from where it was."""
    hp, ax, h = np.array(a["hinge"]), np.array(a["axis"]), np.array(a["handle"])
    r = h - hp
    ax = ax / (np.linalg.norm(ax) or 1.0)
    c, s = math.cos(q), math.sin(q)
    return hp + r * c + np.cross(ax, r) * s + ax * np.dot(ax, r) * (1 - c)


if __name__ == "__main__":  # python -m ...actions "sit on the chair by the window"
    import sys
    print(json.dumps(parse_keywords(" ".join(sys.argv[1:]))))
