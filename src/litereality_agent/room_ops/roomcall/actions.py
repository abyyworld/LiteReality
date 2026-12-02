"""Avatar actions in the shared room: sit on a chair, walk to a place, lean on the desk, point, wave.

The idea is AvatarPilot's (Wang, Ofek, Kim, Panda, Won, Gonzalez Franco, "AvatarPilot: Decoupling
One-to-One Motions from their Semantics with Weighted Interpolations", ISMAR 2024 Adjunct): what a
person does at home is split into its one-to-one motion (arms, head, small gestures near the body,
sent as tracked joints) and its meaning (I am sitting; I am pointing at that), and the meaning is
re-targeted to the remote room's own objects. Each receiver then blends the two with a weight:
w = 0 is pure tracking, w = 1 is the semantic target (the avatar's hips on the nearest free chair,
its arm on the real object), and anything else is the weighted interpolation between them.

This module is the server half, and it is deliberately small: it turns a request (the sender's
posture changed to seated / standing, or a typed or spoken prompt) into one resolved action in the
MuJoCo frame (Z up), which the state frames carry to everyone ("actions": {peer id: action}).
Every browser animates the same action the same way (walk there with the gait, then the pose), so
everyone sees the same thing. Chairs are taken one person at a time.

Objects are found by name among the room's bodies (the scene builder names them "Chair0",
"Table0", "Wall0_Door_0"; the demo room "chair_1", "table", ...). A chair's seat and back are its
"<name>_seat" and "<name>_back" geoms when it has them (the builder makes both), which give the
seat height and which way the chair faces.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import time

import mujoco
import numpy as np

log = logging.getLogger(__name__)

KINDS = ("sit", "stand", "goto", "lean", "point", "wave", "stop")
# Words for the kinds of thing a prompt can name -> a substring of the body names that are one.
CATEGORIES = {
    "chair": ("chair", "seat", "stool", "sofa", "couch", "bench"),
    "table": ("table", "desk", "counter", "workbench"),
    "door": ("door", "exit", "doorway"),
    "cabinet": ("cabinet", "drawer", "shelf", "wardrobe", "cupboard"),
    "monitor": ("monitor", "screen", "computer", "display", "tv"),
    "window": ("window",),
    "ball": ("ball",),
    "mug": ("mug", "cup"),
    "box": ("box", "carton", "package"),
}
WAVE_S, POINT_S = 4.0, 6.0          # how long a wave / a pointing gesture lasts
MOVED_AWAY_M = 0.9                  # the sender walking themselves this far ends a placed action
CLAUDE_MODEL = os.environ.get("ROOMCALL_ACTION_MODEL", "claude-haiku-5-5")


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
    a chair the seat (centre on top, Z up) and which way it faces."""
    out = {}
    for b in range(1, model.nbody):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b)
        if not name or model.body_parentid[b] != 0:
            continue
        sub = _subtree(model, b)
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
        o = {"name": name, "cat": _category(name), "lo": lo, "hi": hi, "c": (lo + hi) / 2, "boxes": boxes}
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

def parse_keywords(text: str) -> dict | None:
    """The fallback parser: {"kind", "target" (a category), "near" (a category)} or None."""
    t = text.lower().strip()
    if not t:
        return None
    words = re.findall(r"[a-z]+", t)
    near = None
    m = re.search(r"\b(?:by|near|next to|beside|closest to|nearest to|at)\s+(?:the\s+)?([a-z ]+)$", t)
    head = t
    if m:
        cat = next((c for c, ws in CATEGORIES.items() if any(w in m.group(1) for w in ws)), None)
        if cat:
            near, head = cat, t[:m.start()]
    target = next((c for c, ws in CATEGORIES.items() if any(re.search(rf"\b{w}", head) for w in ws)), None)
    if target is None and near is not None:   # "point at the monitor": the clause was the target
        target, near = near, None

    def has(*ws):
        return any(w in words for w in ws)

    if has("stop", "cancel", "reset", "back") and not has("sit", "wave", "point"):
        kind = "stop"
    elif has("stand", "get", "rise") and not has("sit", "seat"):
        kind = "stand"
    elif has("sit", "seat", "take") or (target == "chair" and not has("point", "go", "walk")):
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
    else:
        return None
    return {"kind": kind, "target": target, "near": near}


def parse_claude(text: str, names: list[str]) -> dict | None:
    """The Claude API version of the parser (only when ANTHROPIC_API_KEY is set)."""
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return None
    try:
        import anthropic
        client = anthropic.Anthropic(timeout=6.0, max_retries=0)
        tool = {"name": "act", "description": "The avatar action the person asked for.",
                "input_schema": {"type": "object", "properties": {
                    "kind": {"type": "string", "enum": list(KINDS)},
                    "target": {"type": ["string", "null"], "description": "An object name from the room, or null."},
                    "near": {"type": ["string", "null"], "description": "An object name the target is by, or null."}},
                    "required": ["kind"]}}
        msg = client.messages.create(
            model=CLAUDE_MODEL, max_tokens=200, tools=[tool], tool_choice={"type": "tool", "name": "act"},
            system="You turn a person's request into one action for their avatar in a shared 3D room. "
                   "Objects in the room: " + ", ".join(names) + ". Use these exact names for target/near.",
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

def _pick(objs: dict, want: str | None, origin: np.ndarray, avoid: set[str] = frozenset()) -> dict | None:
    """The object `want` names (an exact body name, or a category), nearest to `origin`."""
    if not want:
        return None
    if want in objs and want not in avoid:
        return objs[want]
    w = want.lower()
    cat = next((c for c, ws in CATEGORIES.items() if c == w or w in ws or any(x in w for x in ws)), None)
    pool = [o for o in objs.values() if o["name"] not in avoid
            and ((cat and o["cat"] == cat) or w in o["name"].lower())]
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
    horizontal direction to face (toward it); also the object's nearest point."""
    near = _closest(o, origin)
    d = origin[:2] - near[:2]
    if np.linalg.norm(d) < 1e-3:                  # standing in it: step back out toward the middle
        d = near[:2] - o["c"][:2]
    d = d / (np.linalg.norm(d) or 1.0)
    p = near[:2] + d * gap
    return np.array([p[0], p[1], o["lo"][2]]), -d


def resolve(req: dict, objs: dict, origin: np.ndarray, taken: set[str]) -> dict | str:
    """A request ({"kind", "target", "near"}) and the sender's eye position (MuJoCo) -> the action
    every browser plays, or a short reason it cannot be done."""
    kind = req.get("kind")
    base = {"k": kind, "n": int(time.time() * 1000) % 2_000_000_000, "from": [round(float(v), 3) for v in origin]}
    if kind in ("stand", "stop"):
        return {**base, "k": "stop"}
    if kind == "wave":
        return {**base, "dur": WAVE_S}
    near = _pick(objs, req.get("near"), origin) if req.get("near") else None
    anchor = near["c"] if near else origin
    if kind == "sit":
        chairs = [o for o in objs.values() if o["cat"] == "chair" and o["name"] not in taken]
        if req.get("target") in objs and objs[req["target"]]["cat"] == "chair":
            chairs = [objs[req["target"]]] if req["target"] not in taken else []
        if not chairs:
            return "every chair is taken" if any(o["cat"] == "chair" for o in objs.values()) else "there is no chair here"
        ch = min(chairs, key=lambda o: float(np.linalg.norm(o["seat"][:2] - anchor[:2])))
        return {**base, "o": ch["name"], **seat_fields(ch)}
    o = _pick(objs, req.get("target"), anchor)
    if o is None:
        what = req.get("target") or "that"
        return f"there is no {what} here"
    if kind == "point":
        return {**base, "o": o["name"], "at": _r(o["c"]), "dur": POINT_S}
    if kind == "lean":
        p, f = _approach(o, origin, 0.30)
        edge = p[:2] + f * 0.42        # 12 cm onto the top from its edge
        return {**base, "o": o["name"], "p": _r(p), "f": _r(f), "at": _r([edge[0], edge[1], o["hi"][2]])}
    if kind == "goto":
        p, f = _approach(o, origin, 0.55)
        return {**base, "o": o["name"], "p": _r(p), "f": _r(f)}
    return f"cannot {kind}"


def seat_fields(ch: dict) -> dict:
    return {"p": _r([ch["seat"][0], ch["seat"][1], ch["floor"]]), "f": _r(ch["front"]), "seat": round(float(ch["seat"][2]), 3)}


def _r(v) -> list[float]:
    return [round(float(x), 3) for x in v]


def describe(a: dict) -> str:
    k = a["k"]
    o = a.get("o", "")
    return {"sit": f"sitting on {o}", "goto": f"walking to {o}", "lean": f"leaning on {o}",
            "point": f"pointing at {o}", "wave": "waving", "stop": "back to tracking"}.get(k, k)


def parse(text: str, names: list[str]) -> dict | None:
    return parse_claude(text, names) or parse_keywords(text)


if __name__ == "__main__":  # python -m ...actions "sit on the chair by the window"
    import sys
    print(json.dumps(parse_keywords(" ".join(sys.argv[1:]))))
