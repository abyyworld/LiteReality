"""Avatar actions end to end: A (fake webcam, seated portrait) and B (viewer) in one room.
argv: BASE OUT ROOM MJPEG [steps]  env TILE (room tile), WAIT (s for A's body)."""
import json, math, os, sys, time
from pathlib import Path
from playwright.sync_api import sync_playwright
BASE, OUT, ROOM, MJPEG = sys.argv[1], Path(sys.argv[2]), sys.argv[3], sys.argv[4]
STEPS = (sys.argv[5] if len(sys.argv) > 5 else "sit,door,wave,point").split(",")
OUT.mkdir(parents=True, exist_ok=True)
BRAVE = "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser"
GL = ["--use-gl=angle", "--use-angle=metal", "--ignore-gpu-blocklist", "--use-fake-ui-for-media-stream",
      "--autoplay-policy=no-user-gesture-required"]
log = open(OUT / "console.txt", "w")


def join(br, name, cam, extra=""):
    page = br.new_context(viewport={"width": 1280, "height": 800}, service_workers="block").new_page()
    page.on("console", lambda m: log.write(f"[{name}] {m.type}: {m.text}\n") or log.flush())
    page.goto(f"{BASE}/?room={ROOM}&debug=1{extra}"); page.fill("#nameInput", name)
    if os.environ.get("TILE") and name == "Ann":
        page.wait_for_selector(f'[data-room="{os.environ["TILE"]}"]', state="attached", timeout=180000)
        page.locator(f'[data-room="{os.environ["TILE"]}"]').first.click(force=True)
        time.sleep(1)
    if page.is_checked("#camInput") != cam: page.click("#camInput")
    page.click("#joinBtn")
    return page


def pil(p):
    return [x for x in p.evaluate("window.__roomcall.pilots()") if x["name"] == "Ann"][0]


def look_at_body(p, back=2.2, side=0.6, h=0.5, extra_at=None):
    """B's camera `back` m in front of Ann's body (three frame from pilots -> MuJoCo), eyes 1.5 m up."""
    x = pil(p)
    pv = x["pelvis"]; fy = x["floorY"]
    # body facing from the action or from the pelvis->ankles mid
    a = x.get("action") or {}
    if a.get("f"):
        f = [a["f"][0], -a["f"][1]]   # MuJoCo f -> three xz: (fx, -fy)
    else:
        mid = [(x["ankles"][0][0] + x["ankles"][1][0]) / 2 - pv[0], (x["ankles"][0][2] + x["ankles"][1][2]) / 2 - pv[2]]
        n = math.hypot(*mid) or 1; f = [mid[0] / n, mid[1] / n]
    s = [f[1], -f[0]]
    cx, cz = pv[0] + f[0] * back + s[0] * side, pv[2] + f[1] * back + s[1] * side
    frm = [cx, -cz, fy + 1.5]
    at = extra_at or [pv[0], -pv[2], fy + h]
    p.evaluate(f"window.__roomcall.look({json.dumps(frm)}, {json.dumps(at)})")


def view(p, frm_xy, h_eye=1.55, h_at=0.7, toward=None, back=0.0):
    """Camera at MuJoCo floor point frm_xy (eyes h_eye over the floor), looking at Ann's pelvis
    (or `toward`), stepped `back` m away from it."""
    x = pil(p); pv = x["pelvis"]; fy = x["floorY"]
    at = toward or [pv[0], -pv[2], fy + h_at]
    dx, dy = frm_xy[0] - at[0], frm_xy[1] - at[1]; n = math.hypot(dx, dy) or 1
    frm = [frm_xy[0] + dx / n * back, frm_xy[1] + dy / n * back, fy + h_eye]
    p.evaluate(f"window.__roomcall.look({json.dumps(frm)}, {json.dumps(at)})")


CAM_A = json.loads(os.environ.get("CAM_A", "[0.3, 0.6]"))     # in the room's middle
CAM_B = json.loads(os.environ.get("CAM_B", "[-0.35, 0.6]"))


def say(a, text):
    a.fill("#actInput", text); a.press("#actInput", "Enter")


res = {}
with sync_playwright() as pw:
    a_br = pw.chromium.launch(executable_path=BRAVE, headless=True,
                              args=GL + ["--use-fake-device-for-media-stream", f"--use-file-for-fake-video-capture={MJPEG}"])
    a = join(a_br, "Ann", True)
    b_br = pw.chromium.launch(executable_path=BRAVE, headless=True, args=GL)
    time.sleep(3)
    b = join(b_br, "Viewer", False, "&noposture=1")
    t0 = time.time()
    while time.time() - t0 < float(os.environ.get("WAIT", "120")):
        time.sleep(3)
        try:
            x = pil(b)
        except Exception:
            continue
        if x["state"] == "ready" and x["pelvis"]:
            break
    if os.environ.get("TILE"):
        for _ in range(90):
            if any("chair" in o["name"].lower() for o in b.evaluate("window.__roomcall.bodies()")): break
            time.sleep(2)
        time.sleep(15)
    time.sleep(2); a.keyboard.press("Escape"); b.keyboard.press("Escape")
    res["ready_after"] = round(time.time() - t0)
    res["bodies"] = [o["name"] for o in b.evaluate("window.__roomcall.bodies()")]
    if "sit" in STEPS:
        # Posture: the portrait is seated -> auto sit. If not by now, ask.
        time.sleep(6)
        if not (pil(b).get("action") or {}).get("k") == "sit":
            say(a, "sit on a chair"); res["sit_prompted"] = True
        for _ in range(20):
            time.sleep(1)
            if (pil(b).get("sitW") or 0) >= 1: break
        time.sleep(1.5)
        res["sit"] = pil(b)
        view(b, CAM_A, h_eye=1.25, h_at=0.45); time.sleep(1.5)
        b.screenshot(path=str(OUT / "sit.png"))
        view(b, CAM_B, h_eye=1.35, h_at=0.45); time.sleep(1.5)
        b.screenshot(path=str(OUT / "sit_side.png"))
    if "door" in STEPS:
        say(a, "go to the door"); time.sleep(1.4)
        res["door_mid"] = pil(b)
        view(b, CAM_B, h_at=0.8); time.sleep(0.3)
        b.screenshot(path=str(OUT / "door_walk.png"))
        time.sleep(6); res["door"] = pil(b)
        view(b, CAM_B, h_at=0.8); time.sleep(1)
        b.screenshot(path=str(OUT / "door_there.png"))
    if "wave" in STEPS:
        say(a, "wave"); time.sleep(1.6)
        view(b, CAM_B, h_at=1.0); time.sleep(0.5)
        res["wave"] = pil(b)
        b.screenshot(path=str(OUT / "wave.png"))
    if "point" in STEPS:
        time.sleep(3)
        say(a, os.environ.get("POINT", "point at the chair")); time.sleep(1.8)
        res["point"] = pil(b)
        view(b, CAM_B, h_at=1.0); time.sleep(0.5)
        b.screenshot(path=str(OUT / "point.png"))
    res["toasts_a"] = a.evaluate("[...document.querySelectorAll('#toasts .toast')].map(e => e.textContent)")
    (OUT / "res.json").write_text(json.dumps(res, indent=1, default=str))
    a_br.close(); b_br.close()
print(json.dumps({k: (v if k in ("ready_after", "bodies", "toasts_a", "sit_prompted") else {kk: v.get(kk) for kk in ("action", "sitW", "pelvis", "ankles", "knees", "floorY")} if isinstance(v, dict) else v) for k, v in res.items()}, default=str)[:3000])
