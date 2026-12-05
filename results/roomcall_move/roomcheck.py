"""Check the moved room call end to end: every room in the picker loads its photoreal room, and
atrium_stray's door is the door-fix bundle (shut and pulled open at its handle).

  uv run --frozen --with playwright python results/roomcall_move/roomcheck.py URL OUT

Headless Chromium on Metal (hold the GPU lock while it runs). The served app.js is patched only to
expose `send` and the shown version to the ?debug=1 hooks, as results/door_fix/doorcheck.py does.
"""
import json
import math
import secrets
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

URL, OUT = sys.argv[1].rstrip("/"), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
ARGS = ["--use-gl=angle", "--use-angle=metal", "--ignore-gpu-blocklist", "--enable-gpu-rasterization"]
ROOMS = ["tea_room", "office_room", "atrium_1059", "atrium_stray"]
DOOR_FIX = {"room": "room-12f4455d9bf6bba9.spz", "door": "body-Wall0_Door_0-12886cf98fef04bb.spz"}
STATE_JS = """() => [...window.__roomcall.sh().bodies.values()].map((b) => [b.name,
  b.node.position.toArray(), b.node.quaternion.toArray()])"""


def join(page):
    page.get_by_placeholder("e.g. Alex").fill("movecheck")
    box = page.get_by_label("Show my webcam on my avatar")
    if box.is_checked():
        box.uncheck()
    page.get_by_role("button", name="Join the room").click()
    page.wait_for_timeout(4000)


def qangle(a, b):
    d = abs(sum(x * y for x, y in zip(a, b)))
    return math.degrees(2 * math.acos(min(1.0, d)))


def main():
    src = urllib.request.urlopen(f"{URL}/app.js", timeout=120).read().decode("utf-8")
    body = src.replace("window.__roomcall = {",
                       "window.__roomcall = { send: (m) => send(m), ver: () => shown?.v, sh: () => shown, ")
    assert body != src, "debug hook not found in app.js"
    room_id = "movecheck-" + secrets.token_hex(3)
    report = {"url": URL, "call_room": room_id, "rooms": {}}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(args=ARGS, headless=True)
        page = browser.new_context(viewport={"width": 1280, "height": 800}).new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)[:300]))
        page.route("**/app.js", lambda r: r.fulfill(status=200, content_type="text/javascript", body=body))
        page.goto(f"{URL}/?room={room_id}&debug=1")

        def photo():
            return page.evaluate("() => window.__roomcall?.photo?.() ?? null")

        def ver():
            return page.evaluate("() => window.__roomcall?.ver?.() ?? null")

        def send(m):
            page.evaluate("(m) => window.__roomcall.send(m)", m)

        def wait_room(name, t_max=300):
            t0 = time.time()
            while time.time() - t0 < t_max:
                v, ph = ver(), photo()
                if (v and v.startswith(name + "-") and ph and ph.get("shown")
                        and ph.get("v") == v and ph.get("stage") == "trained"):
                    return time.time() - t0, v, ph
                time.sleep(1)
            return None, ver(), photo()

        t0 = time.time()
        secs, v, ph = wait_room("tea_room")
        report["first_load_s"] = round(time.time() - t0, 1)
        join(page)
        page.add_style_tag(content="#help{display:none!important}")
        for name in ROOMS:
            if name != "tea_room":
                time.sleep(5)                                # PICK_COOLDOWN is 4 s
                send({"t": "pick", "room": name})
                secs, v, ph = wait_room(name)
            time.sleep(4)
            ok = secs is not None
            splat = page.evaluate("async (v) => (await fetch('/splat.json?v=' + v)).json()", v) if ok else None
            rooms = page.evaluate(f"async () => (await fetch('/rooms.json?room={room_id}')).json()")
            shot = OUT / f"{name}.jpg"
            page.screenshot(path=str(shot), type="jpeg", quality=82)
            report["rooms"][name] = {
                "loaded": ok, "load_s": None if secs is None else round(secs, 1), "version": v,
                "photo_stage": ph and ph.get("stage"), "photo_step": ph and ph.get("step"),
                "bodies": ph and ph.get("bodies"), "here": rooms.get("room"),
                "splat_room": splat and splat.get("room"), "splat_bodies": splat and splat.get("bodies"),
                "screenshot": shot.name,
            }
            print(name, json.dumps(report["rooms"][name])[:400], flush=True)
        # atrium_stray's door: shut, then pulled open 60 cm at its handle (as doorcheck.py does).
        door = next((b for b in page.evaluate("() => window.__roomcall.bodies()") if "Door" in b["name"]), None)
        if door is not None:
            state = lambda: {n: (p, q) for n, p, q in page.evaluate(STATE_JS)}  # noqa: E731
            s0 = state()
            q = s0[door["name"]][1]
            ang = 2 * math.atan2(q[2], q[3])
            ux, uy = math.cos(ang), math.sin(ang)
            mid = [door["p"][0] + 0.45 * ux, door["p"][1] + 0.45 * uy]
            aim = [mid[0], mid[1], door["p"][2] + 1.0]
            page.evaluate("([a, b]) => window.__roomcall.look(a, b)", [[-0.2, 0.0, 0.1], aim])
            time.sleep(3)
            page.screenshot(path=str(OUT / "atrium_stray_door_shut.jpg"), type="jpeg", quality=82)
            handle = [door["p"][0] + 0.85 * ux, door["p"][1] + 0.85 * uy, door["p"][2] + 1.0]
            best = (0.0, None)
            for sgn in (1, -1):
                send({"t": "grab", "v": ver(), "body": door["id"], "point": handle})
                tgt = [handle[0] - uy * 0.7 * sgn, handle[1] + ux * 0.7 * sgn, handle[2]]
                for i in range(1, 31):
                    send({"t": "move", "target": [handle[j] + (tgt[j] - handle[j]) * min(1, i / 10) for j in range(3)]})
                    time.sleep(0.1)
                turned = qangle(q, state()[door["name"]][1])
                if turned > best[0]:
                    best = (turned, tgt)
                if turned > 25:
                    break
                send({"t": "release"})
                time.sleep(1.5)
            for _ in range(5):
                send({"t": "move", "target": best[1]})
                time.sleep(0.1)
            time.sleep(1.5)
            page.screenshot(path=str(OUT / "atrium_stray_door_open.jpg"), type="jpeg", quality=82)
            report["door"] = {"name": door["name"], "turned_deg": round(best[0], 1)}
            send({"t": "release"})
        report["page_errors"] = errors[:10]
        browser.close()
    stray = report["rooms"].get("atrium_stray", {})
    report["door_fix_bundle"] = (stray.get("splat_room", "") or "").endswith(DOOR_FIX["room"]) and any(
        str(u).endswith(DOOR_FIX["door"]) for u in (stray.get("splat_bodies") or {}).values())
    (OUT / "roomcheck.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("first_load_s", "door_fix_bundle", "page_errors")}
                     | {"door": report.get("door")}))


main()
