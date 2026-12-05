"""AvatarPilot v2 end to end: Ann and Bob (fake webcams, seated portrait) in one room, and a
camera-less third page (Cam) that films Ann from a corner. Each step is a frame strip (v2_<step>.jpg). argv: BASE OUT ROOM MJPEG [steps]."""
import json, math, os, sys, time
from pathlib import Path
from PIL import Image
from playwright.sync_api import sync_playwright
BASE, OUT, ROOM, MJPEG = sys.argv[1], Path(sys.argv[2]), sys.argv[3], sys.argv[4]
STEPS = (sys.argv[5] if len(sys.argv) > 5 else "walk,sit,stand,pick,give,door").split(",")
OUT.mkdir(parents=True, exist_ok=True)
BRAVE = "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser"
GL = ["--use-gl=angle", "--use-angle=metal", "--ignore-gpu-blocklist", "--use-fake-ui-for-media-stream",
      "--autoplay-policy=no-user-gesture-required", "--use-fake-device-for-media-stream",
      f"--use-file-for-fake-video-capture={MJPEG}"]
log = open(OUT / "console.txt", "w")


def join(br, name, extra="", cam=True):
    page = br.new_context(viewport={"width": 960, "height": 640}, service_workers="block").new_page()
    page.on("console", lambda m: log.write(f"[{name}] {m.type}: {m.text}\n") or log.flush())
    page.on("pageerror", lambda e: log.write(f"[{name}] PAGEERROR: {e}\n") or log.flush())
    page.goto(f"{BASE}/?room={ROOM}&debug=1{extra}"); page.fill("#nameInput", name)
    if page.is_checked("#camInput") != cam: page.click("#camInput")
    page.click("#joinBtn")
    return page


def pil(p, who="Ann"):
    return [x for x in p.evaluate("window.__roomcall.pilots()") if x["name"] == who][0]


def film(p, frm_xy, at_xy=None, h_eye=1.6, h_at=0.7, dist=2.8):
    """Look at Ann (or at_xy) from `dist` m away, toward frm_xy, kept inside the room."""
    x = pil(p); pv = x["pelvis"]; fy = x["floorY"]
    at = [at_xy[0], at_xy[1], fy + h_at] if at_xy else [pv[0], -pv[2], fy + h_at]
    dx, dy = frm_xy[0] - at[0], frm_xy[1] - at[1]; n = math.hypot(dx, dy) or 1
    frm_xy = [min(max(at[0] + dx / n * dist, -ROOM_XY[0]), ROOM_XY[0]), min(max(at[1] + dy / n * dist, -ROOM_XY[1]), ROOM_XY[1])]
    p.evaluate(f"window.__roomcall.look({json.dumps([frm_xy[0], frm_xy[1], fy + h_eye])}, {json.dumps(at)})")


def strip(p, name, n, dt, cam, follow=True, at=None, h_at=0.7):
    shots, info = [], []
    for k in range(n):
        film(p, cam, None if follow else at, h_eye=2.0, h_at=h_at)
        time.sleep(0.05)
        f = OUT / f"_{name}_{k}.png"; p.screenshot(path=str(f)); shots.append(f)
        x = pil(p); info.append({"mode": x.get("mode"), "pelvis": x["pelvis"], "ankles": x["ankles"], "hands": x.get("hands")})
        time.sleep(dt)
    ims = [Image.open(f).convert("RGB").resize((480, 320)) for f in shots]
    cols = min(4, len(ims)); rows = math.ceil(len(ims) / cols)
    sheet = Image.new("RGB", (480 * cols, 320 * rows))
    for i, im in enumerate(ims): sheet.paste(im, (480 * (i % cols), 320 * (i // cols)))
    sheet.save(OUT / f"v2_{name}.jpg", quality=85)
    for f in shots: f.unlink()
    return info


def say(a, text):
    a.fill("#actInput", text); a.press("#actInput", "Enter")


CAM = json.loads(os.environ.get("CAM", "[-2.3, -1.8]"))       # demo room: the south-west corner
ROOM_XY = json.loads(os.environ.get("ROOM_XY", "[2.35, 1.85]"))  # half size, for the camera
BOB = json.loads(os.environ.get("BOB", "[1.3, 0.9]"))
res = {}
with sync_playwright() as pw:
    br = pw.chromium.launch(executable_path=BRAVE, headless=True, args=GL)
    a = join(br, "Ann"); time.sleep(3)
    bob = join(br, "Bob", "&noposture=1"); time.sleep(2)
    b = join(br, "Cam", "&noposture=1", cam=False)
    t0 = time.time()
    while time.time() - t0 < float(os.environ.get("WAIT", "90")):
        time.sleep(2)
        try:
            x = pil(b)
            if x["state"] == "ready" and x["pelvis"] and pil(b, "Bob")["pelvis"]: break
        except Exception:
            continue
    for p in (a, bob, b): p.keyboard.press("Escape")
    bob.evaluate(f"window.__roomcall.look({json.dumps(BOB + [1.6])}, [-0.6, 0.2, 0.8])"); time.sleep(2)
    res["ready_after"] = round(time.time() - t0)
    res["bodies"] = [o["name"] for o in b.evaluate("window.__roomcall.bodies()")]
    res["mocap"] = pil(b)["mocap"]
    time.sleep(4)                                   # the seated portrait: Ann sits down by herself
    if "walk" in STEPS:
        say(a, os.environ.get("WALK", "go to the cabinet")); time.sleep(0.2)
        res["walk"] = strip(b, "walk", 12, 0.5, CAM)
    if "sit" in STEPS:
        say(a, "sit on the chair by the door"); time.sleep(0.3)
        res["sit"] = strip(b, "sit", 12, 0.5, CAM)
    if "stand" in STEPS:
        say(a, "stand up"); time.sleep(0.2)
        res["stand"] = strip(b, "stand", 8, 0.35, CAM)
    if "pick" in STEPS:
        say(a, "pick up the ball"); time.sleep(0.2)
        res["pick"] = strip(b, "pick", 12, 0.5, CAM)
        res["pick_action"] = pil(b)["action"]
    if "give" in STEPS:
        say(a, "give it to Bob"); time.sleep(0.2)
        res["give"] = strip(b, "give", 12, 0.5, CAM)
        res["give_action"] = pil(b)["action"]; res["bob_hand"] = pil(b, "Bob").get("handAt")
    if "door" in STEPS:
        bob.evaluate("window.__roomcall.look([-1.6, -1.2, 1.6], [0, 0, 0.8])"); time.sleep(1.5)
        say(a, "open the door"); time.sleep(0.2)
        res["door"] = strip(b, "door", 8, 0.6, CAM)
    res["toasts_a"] = a.evaluate("[...document.querySelectorAll('#toasts .toast')].map(e => e.textContent)")
    (OUT / "v2_res.json").write_text(json.dumps(res, indent=1, default=str))
    br.close()  # all three pages
print(json.dumps({k: v for k, v in res.items() if k in ("ready_after", "bodies", "mocap", "toasts_a", "pick_action", "give_action", "bob_hand")}, default=str)[:3000])
