"""The room call's server: one shared MuJoCo simulation per room, streamed to every browser in it.

Why a server-side simulation rather than physics in each browser: everyone has to see the SAME
chair fall over. Peer-to-peer physics drifts apart within seconds (floating point, different frame
rates, two people grabbing one object), and reconciling it is a research project. One MjData per
room on the server, stepped in real time and broadcast as body poses at 30 Hz, is boring and right.

Shape of it:

- The scene is compiled and its geometry built ONCE at startup (`geometry.build_scene_assets`);
  the glb and manifest are served from memory. Rooms share that one MjModel — MuJoCo models are
  read-only after compilation, so each room only needs its own MjData (inside `RoomSim`).
- Rooms are created lazily on first join (`/ws?room=<id>`) and dropped, physics task and all, when
  the last person leaves. A room nobody is in costs nothing. At most MAX_ROOMS run at once, and a
  new room settles on a small pool of its own, so a burst of new room ids (anyone with the link
  can invent them) can neither take the threads live rooms step on nor outlast the clients that
  asked for them.
- Each room runs one asyncio task: every ~1/120 s it hands the elapsed wall time to
  `RoomSim.step_realtime` on a worker thread (so a heavy scene never stalls the event loop that
  carries everyone's messages) and every 1/30 s broadcasts a state frame. A tick catches up at
  most a few intervals' worth of steps, so a scene too heavy for the machine runs in slow motion
  (the slowest room's real-time factor is on /healthz) instead of seizing up.
- Commands from browsers (grab / move / release / reset) are queued and applied on that same
  worker thread right before stepping, in arrival order. They never wait on a running step, and
  a grab can never be overtaken by the move that follows it.
- Whenever the room is put back without anyone asking (the simulation blew up), everyone is told
  with a reset "by" "server", so no client keeps dragging an object nobody holds any more.
- Each peer has its own sender task: control messages queue in order, state frames are a single
  "latest" slot. A slow phone therefore skips frames instead of holding up the room or growing an
  unbounded backlog of stale poses.

Versions and live swaps. A room's scene can get better while people are in it — RoomPlan boxes
seconds after the scan, the full pipeline's room later — and each stage is just a new scene.xml.
Every scene the server holds is a `SceneVersion` with a content-derived id, and that id travels
with everything that depends on it: body ids in "state" frames and "grab" messages are integers
that mean something only within one version, so both carry "v". A new version (from `--watch`
here, or from the Volume when hosted) is loaded entirely off the event loop — compiled on a worker
thread (MuJoCo releases the GIL), its geometry built in a child process unless prebuilt files came
with it, settled once on the settle pool — then OFFERED: every room is sent {"t": "scene"} so
browsers fetch it, and after `PREFETCH_SECONDS` each room's own physics task swaps between two
ticks, carrying what people did across by body name (`RoomSim.adopt`). The first state frame with
the new "v" is the switch; nobody reconnects. A version that fails to load is reported on /healthz
and the room carries on with the one it has.

Full-body people (`avatars`). A person may POST /avatar a turnaround of themselves or a few photos
(authorised by the upload key in their welcome, sent in headers so a stranger's upload is refused
unread); the hub's `AvatarService` builds a body in the
background — on the Modal GPU function, or the stand-in — and tells the room ({"t": "avatar"}),
and every browser fetches it from GET /avatars/<id>.bin. Bodies live in memory only. A tracked
sender's pose message carries "j" (its arms and head), which rides on its row of the state frames.

Scans sent into a call (`scans`). Someone who has just scanned a room POSTs it to /scan (a zip
of the scan's folder, or a bare room.usdz; who is asking in headers with the welcome's key, as for
/avatar). The quick room is built from it by the CLI in a child process and swapped into THAT room
only (`RoomHub.offer_room`): a room may run its own version, not the live one — joiners get the
room's, and a version offered to every room passes it by — until a newer scan, or until the room
has been empty for a while. The realistic objects follow the same way, version by version. The
room hears how it goes ({"t": "scan"}); GET /scan/<job> says the same.

Ready rooms (`library`). Besides the default room, a server may have a library of ready-made rooms
(on the Volume when hosted). Anyone in a call may move everyone in their call room into one of
them, or back to the default ({"t": "pick"}): it goes in the way a scan does, into that call room
only, with its own photoreal bundle, and is let go the same way once the room has stayed empty.
GET /rooms.json lists them and says what a call room shows now (the join card offers the choice
to whoever is first in).

Scheduled meetings (`meetings`, hosted only). POST /meetings schedules one (rate-limited per
address, capped; the answer carries a cancel token for POST /meetings/<id>/cancel); /m/<id> is its
link (a redirect to the page with the meeting's card), /m/<id>.ics its calendar file; a browser's
push subscription for its reminder goes to /meetings/<id>/subscribe, and the reminders cron
(deploy/modal/reminders/app.py) sends it. /sw.js shows the reminder.

Every HTTP response carries the OWASP headers the Zoom client checks before it will render a Zoom
App at all (Strict-Transport-Security, X-Content-Type-Options, Content-Security-Policy,
Referrer-Policy — developers.zoom.us/docs/zoom-apps/security/owasp/). The CSP admits the page's one
inline script, the import map, by the sha256 the server computes from the served file at startup,
so editing index.html can never silently break the policy.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import errno
import functools
import gc
import hashlib
import json
import logging
import math
import os
import re
import secrets
import signal
import socket
import sys
import tempfile
import threading
import time
import webbrowser
import xml.etree.ElementTree as ET
from collections import deque
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from fastapi import FastAPI, Request, WebSocket
from fastapi.responses import JSONResponse, Response
from starlette.websockets import WebSocketDisconnect

from litereality_agent.room_ops.roomcall import DEFAULT_PORT, actions, add_arguments, navigation
from litereality_agent.room_ops.roomcall import avatars as bodies
from litereality_agent.room_ops.roomcall import scans as scanning
from litereality_agent.room_ops.roomcall.avatars import (
    AvatarConfig,
    AvatarRequestError,
    AvatarService,
)
from litereality_agent.room_ops.roomcall.geometry import build_scene_assets
from litereality_agent.room_ops.roomcall.hosted import scene_digest, scene_files, version_name
from litereality_agent.room_ops.roomcall.library import NAME as LIBRARY_NAME
from litereality_agent.room_ops.roomcall.library import SCAN as LIBRARY_SCAN
from litereality_agent.room_ops.roomcall.library import LibraryRoom, RoomLibrary
from litereality_agent.room_ops.roomcall.meetings import MAX_BODY as MEETING_MAX_BODY
from litereality_agent.room_ops.roomcall.meetings import MEETING_ID, MeetingError, MeetingService
from litereality_agent.room_ops.roomcall.meetings import ics as meeting_ics
from litereality_agent.room_ops.roomcall.model_info import movable_body_ids
from litereality_agent.room_ops.roomcall.scans import ScanConfig, ScanRequestError, ScanService
from litereality_agent.room_ops.roomcall.sim import RoomSim, load_model
from litereality_agent.room_ops.roomcall.splats import NAME as SPLAT_NAME
from litereality_agent.room_ops.roomcall.splats import NO_BUNDLE as SPLAT_NO_BUNDLE
from litereality_agent.room_ops.roomcall.splats import NO_NAME as SPLAT_NO_NAME
from litereality_agent.room_ops.roomcall.splats import SplatSource
from litereality_agent.room_ops.roomcall.splats import room_name as splat_room_name

log = logging.getLogger(__name__)

WEB_DIR = Path(__file__).parent / "web"
PORT_TRIES = 20

ROOM_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
COLOR = re.compile(r"#[0-9a-fA-F]{6}")
DEFAULT_ROOM = "lobby"
MAX_PEERS = 16
MAX_NAME = 40
# Application limit: anything longer is dropped unread. The transport limit (`WS_MAX_SIZE`, set on
# uvicorn) is looser on purpose — a frame between the two is ignored rather than killing the
# connection, so one oversized signaling blob costs a renegotiation, not a rejoin.
MAX_MESSAGE_BYTES = 64 * 1024
WS_MAX_SIZE = 1024 * 1024
# Positions/angles beyond this are not a room; they are someone poking at the protocol.
COORD_LIMIT = 1.0e4
# Grabs and moves beyond this many waiting for one tick are dropped (releases and resets never are;
# see `Room.command`).
MAX_PENDING_COMMANDS = 2048
# Control messages a peer may have unsent before it is considered stuck and closed.
OUTBOX_LIMIT = 512
HELLO_TIMEOUT = 10.0
# Rooms one server runs at once. Each is a whole physics simulation, and with the link on a public
# tunnel a room id costs an attacker nothing to invent: past this a new room is refused rather than
# slowing every room people are already in.
MAX_ROOMS = 16
SERVER_FULL = "this server is running all the rooms it can; join an existing room or try later"
# A new room settles its scene on this small pool of its own, never on the threads that step live
# rooms, so a burst of new rooms queues behind itself instead of freezing the lobby.
SETTLE_WORKERS = 2
# Frames a client sends while its room settles, kept for after it joins. A well-behaved client sends
# nothing before its welcome but hello; this only bounds what a misbehaving one can make us hold.
EARLY_FRAMES = 32
PHYSICS_INTERVAL = 1.0 / 120.0
STATE_INTERVAL = 1.0 / 30.0
# How many physics intervals' worth of steps one tick may catch up. A tick that comes late (a busy
# event loop, a GC pause) is caught up in full; one that asks for more than this means the steps
# themselves cost more than real time, and catching up would only make the next tick longer — the
# spiral ends at `step_realtime`'s 400-step stall clamp, one state frame and one command batch per
# second or so. Capped, an overloaded room runs in slow motion but keeps its frame rate.
CATCH_UP_TICKS = 4
# Window over which a room's real-time factor (simulated seconds per wall second) is measured.
REALTIME_WINDOW = 1.0
# uvicorn's default keepalive (20 s ping, 20 s to answer) leaves someone whose network dropped
# standing frozen in the room, perhaps still holding something, for ~40 s. This notices in ~10 s.
WS_PING_INTERVAL = 5.0
WS_PING_TIMEOUT = 5.0
# Sent with every refusal. A client should show the message and NOT auto-reconnect on this code.
CLOSE_REFUSED = 1008
CLOSE_TOO_SLOW = 1013

# How long browsers get to fetch a new version before rooms switch to it (seconds). The switch is
# the first state frame carrying the new "v"; a client that has not finished loading by then keeps
# drawing the old room (its bodies frozen) until it has, so this only has to cover most people.
PREFETCH_SECONDS = 5.0
# A scan's versions are offered to its room at least the prefetch window plus this apart, so each
# one is swapped in (one offered sooner would replace the one still pending) — the room skips to
# the newest when they come faster (`scans.ScanService.offer_gap`).
OFFER_SLACK = 1.0
# How often `--watch` looks at the scene's files (seconds). A change is loaded once it has looked
# the same twice in a row, so a scene caught halfway through being written is not served.
WATCH_SECONDS = 0.5
# A geometry build in the child process that takes longer than this is abandoned (seconds).
BUILD_TIMEOUT = 15 * 60
# Niceness of the geometry child (`build_assets`). A big scene's build is ~30 s of busy cores; on a
# 2-CPU container the event loop and the rooms' physics must win every contest for a core against
# it, or people feel the load as stutter. Only the child: the compile thread shares this process's
# GIL, holds it in short stretches, and a deprioritised thread preempted while holding it stalls
# the loop instead (measured: worst 50-58 ms niced, 35-39 ms not, idle machine 35-40 ms).
BACKGROUND_NICE = 10
# Versions are content-addressed, so a version's glb never changes: browsers may keep it forever.
IMMUTABLE = "public, max-age=31536000, immutable"

# Most finished first: a folder holding both the full pipeline's scene and the quick room serves
# the full one, so `--watch` on a run folder moves from the quick room to the full one by itself.
SCENE_CANDIDATES = ("scene.xml", "mujoco_seed/scene.xml", "mujoco/scene.xml", "objects/scene.xml",
                    "quick/scene.xml")
# Folder names that say how a scene was exported, not which room it is — skipped for the label.
_EXPORT_DIRS = {"mujoco_seed", "mujoco", "objects", "quick"}
# ...and which stage of the room each one is (`scene_stage`).
_STAGE_DIRS = {"mujoco_seed": "full", "mujoco": "full", "objects": "objects", "quick": "quick"}

# The prebuilt-geometry files a published version folder carries (`prebuilt_files`).
PREBUILT_GLB = "scene.glb"
PREBUILT_MANIFEST = "scene.json"
PREBUILT_META = "roomcall.json"

THREE_CDN = "https://cdn.jsdelivr.net"
ZOOM_SDK = "https://appssdk.zoom.us"
ZOOM_FRAMES = "https://zoom.us https://*.zoom.us"

# Distinct, readable on a light or dark room, and never the same for two ids in a row by accident.
PALETTE = ("#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4", "#f032e6",
           "#9a6324", "#469990", "#800000", "#808000", "#000075")

JS = "text/javascript; charset=utf-8"
CSS = "text/css; charset=utf-8"
HTML = "text/html; charset=utf-8"
BINARY = "application/octet-stream"

# The hologram's person-segmentation model: MediaPipe's selfie segmenter (float16, 250 KB,
# Apache-2.0, from storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/
# float16/latest/). It is vendored in web/ and served from here under this fixed name, so a browser
# never fetches it from Google at runtime. The runtime that runs it comes from jsDelivr, pinned in
# app.js like three.js.
SEGMENTER_MODEL = "selfie_segmenter.tflite"
# Full-body people (`avatars`): the sender's upper body is tracked in its own browser by
# MediaPipe's PoseLandmarker (lite, float16, 5.8 MB, Apache-2.0, from storage.googleapis.com/
# mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/), vendored and served like the
# segmenter. Its joint rotations ride on each "pose" message as "j": SENT_JOINTS rotation vectors
# in centiradians (web/body.js `packJoints`), each an integer within JOINT_LIMIT.
POSE_MODEL = "pose_landmarker_lite.task"
# Realistic heads (LAM, web/lamhead.js): the sender's face is tracked in its own browser by
# MediaPipe's FaceLandmarker (float16, 3.6 MB, Apache-2.0, from storage.googleapis.com/
# mediapipe-models/face_landmarker/face_landmarker/float16/1/), vendored and served like the pose
# model; its 52 ARKit blendshapes go to the other browsers over the WebRTC data channel.
FACE_MODEL = "face_landmarker.task"
# Hands-free grabbing (web/hand_worker.js): the sender's hands are tracked in its own browser by
# MediaPipe's HandLandmarker (float16, 7.5 MB, Apache-2.0, from storage.googleapis.com/
# mediapipe-models/hand_landmarker/hand_landmarker/float16/1/), vendored and served like the face
# model. Nothing about the hands leaves the browser but the grab / move / push messages they make.
HAND_MODEL = "hand_landmarker.task"
# Those 52 weights also ride the state frames ("faces": {peer id: base64}) for receivers the data
# channel does not reach (WebRTC failed between them): one byte each, held FACE_HOLD seconds.
FACE_B64 = re.compile(r"[A-Za-z0-9+/]{70}==")
FACE_HOLD = 1.0
SENT_JOINTS = 13
JOINT_LIMIT = 400
# An avatar file never changes once built (a new body is a new id), so a browser keeps it.
AVATAR_CACHE = "private, max-age=86400, immutable"
# The room picker: seconds between two picks in one call room (a swap is a big change for everyone
# in it, so nobody can flick the room back and forth), what a call room on a scan of its own is
# called, and what the default room is called when its version has no room name. A thumbnail may
# change when a room is added again, so it is cached briefly; one too big for a tile is not served.
PICK_COOLDOWN = 4.0
# Rooms loaded at once for call rooms (picks and scans, `install_room_version`): each load holds a
# compiled model and a glb that can be hundreds of MB, or runs a geometry build, on a container of
# 2 CPUs and 6 GB. A pick that would start another is refused, never queued; a pick of a room that
# is already loading waits for that load instead of starting its own.
ROOM_LOADS = 2
PICK_SCAN = LIBRARY_SCAN
PICK_DEFAULT = "default"
THUMB_CACHE = "public, max-age=300"
MAX_THUMB_BYTES = 2 * 1024 * 1024
# Scheduled meetings (`meetings`): the page's module for them, the service worker that shows their
# reminders (served from the root so its scope is the whole app), and what a Home Screen web app
# needs (iOS delivers web push only to one). Fixed names, like every other file served.
MEETINGS_JS = "meetings.js"
SERVICE_WORKER = "sw.js"
MANIFEST = "manifest.webmanifest"
ICONS = {"icon.svg": "image/svg+xml", "icon-192.png": "image/png", "icon-512.png": "image/png",
         "apple-touch-icon.png": "image/png"}
ICON_CACHE = "public, max-age=86400"


# ---------------------------------------------------------------------------------------------
# The page and its security headers
# ---------------------------------------------------------------------------------------------

_SCRIPT = re.compile(r"<script\b([^>]*)>(.*?)</script\s*>", re.IGNORECASE | re.DOTALL)
_SRC_ATTR = re.compile(r"\bsrc\s*=", re.IGNORECASE)


def inline_script_hashes(page: str) -> list[str]:
    """Base64 sha256 of each inline <script> body, exactly as a browser hashes it for CSP.

    The browser hashes the element's text after HTML input preprocessing, which turns CRLF and CR
    into LF — so a file saved with Windows line endings must hash the same as one without.
    Scripts with a `src` are skipped: their body is ignored by browsers and `'self'`/the CDN
    already admits the file itself.
    """
    text = page.replace("\r\n", "\n").replace("\r", "\n")
    hashes = []
    for match in _SCRIPT.finditer(text):
        if _SRC_ATTR.search(match.group(1)):
            continue
        digest = hashlib.sha256(match.group(2).encode("utf-8")).digest()
        hashes.append(base64.b64encode(digest).decode("ascii"))
    return hashes


def content_security_policy(script_hashes: Iterable[str]) -> str:
    """The page's CSP: our own files, three.js from jsDelivr, the Zoom Apps SDK, and nothing else.

    - script-src: no 'unsafe-inline' and no 'unsafe-eval'. The import map is let in by its hash.
      'wasm-unsafe-eval' lets the hologram's segmenter compile its WebAssembly runtime (MediaPipe,
      from jsDelivr). It allows WebAssembly only: JavaScript eval and new Function stay blocked.
    - style-src keeps 'unsafe-inline': styles are not code, and the client may set style
      attributes from JS; forbidding that buys nothing here and breaks UI in surprising places.
    - connect-src: ws:/wss: for the room socket (also behind a tunnel on another host), blob:/data:
      because GLTFLoader fetches its embedded textures through blob URLs. The segmenter's .wasm
      comes from jsDelivr and its model from 'self'; both are already covered.
    - img/media: blob:/data: for textures and webcam video. frame-ancestors lets Zoom (desktop and
      the zoom.us web client) embed the page, and nobody else.
    """
    hashes = " ".join(f"'sha256-{h}'" for h in script_hashes)
    directives = {
        "default-src": "'self'",
        "script-src": " ".join(filter(None, ("'self'", "'wasm-unsafe-eval'", hashes, THREE_CDN,
                                              ZOOM_SDK))),
        "style-src": "'self' 'unsafe-inline'",
        "img-src": "'self' data: blob:",
        "media-src": "'self' data: blob: mediastream:",
        "font-src": "'self' data:",
        "connect-src": f"'self' ws: wss: blob: data: {THREE_CDN} {ZOOM_SDK}",
        # 'self': the pose worker, and the service worker showing meeting reminders (/sw.js).
        "worker-src": "'self' blob:",
        "manifest-src": "'self'",
        "object-src": "'none'",
        "base-uri": "'self'",
        "form-action": "'self'",
        "frame-ancestors": f"'self' {ZOOM_FRAMES}",
    }
    return "; ".join(f"{name} {value}" for name, value in directives.items())


def security_headers(script_hashes: Iterable[str]) -> dict[str, str]:
    """The headers Zoom's embedded browser requires on a Zoom App's pages (it refuses to render
    an HTML response missing any of them), sent on every response so no route is the exception.
    HSTS is ignored by browsers over plain http, so it is harmless on localhost."""
    return {
        "Strict-Transport-Security": "max-age=31536000; includeSubDomains",
        "X-Content-Type-Options": "nosniff",
        "Referrer-Policy": "strict-origin-when-cross-origin",
        "Content-Security-Policy": content_security_policy(script_hashes),
    }


class SecurityHeaders:
    """Pure ASGI middleware adding fixed headers to every HTTP response — including Starlette's
    own 404s, which a route decorator would miss. A handler's own value for a header wins."""

    def __init__(self, app, headers: dict[str, str]) -> None:
        self.app = app
        self.headers = [(k.lower().encode("latin-1"), v.encode("latin-1"))
                        for k, v in headers.items()]

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_headers(message) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                present = {key.lower() for key, _ in headers}
                headers.extend(h for h in self.headers if h[0] not in present)
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_headers)


@dataclass(frozen=True)
class WebAssets:
    """index.html read once (so the CSP hash and the served page can never disagree) and the
    folder app.js, app.css and the segmenter model are read from per request."""

    root: Path
    index: bytes
    script_hashes: tuple[str, ...]

    @classmethod
    def load(cls, root: Path) -> WebAssets:
        page = root / "index.html"
        if not page.is_file():
            raise RuntimeError(f"room call web client missing: {page}")
        index = page.read_bytes()
        hashes = tuple(inline_script_hashes(index.decode("utf-8")))
        if len(hashes) != 1:
            log.warning("%s has %d inline scripts; the CSP admits each by hash, but the page is "
                        "meant to have exactly one (the import map)", page, len(hashes))
        return cls(root, index, hashes)

    def asset(self, name: str) -> bytes | None:
        """One of the vendored files by fixed name. The name never comes from a request."""
        path = self.root / name
        return path.read_bytes() if path.is_file() else None


# ---------------------------------------------------------------------------------------------
# Message validation
# ---------------------------------------------------------------------------------------------

def dumps(message: Any) -> str:
    # allow_nan=False: a NaN that sneaks through must fail here, loudly, not reach a browser.
    return json.dumps(message, separators=(",", ":"), allow_nan=False, ensure_ascii=False)


def parse_message(text: str) -> dict | None:
    """A client frame as a dict with a string "t", or None for anything else (too long, not JSON,
    not an object). Never raises: a bad frame is dropped, the connection and the room carry on."""
    if len(text) > MAX_MESSAGE_BYTES or len(text.encode("utf-8", "surrogatepass")) > MAX_MESSAGE_BYTES:
        return None
    try:
        data = json.loads(text)
    except (ValueError, RecursionError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("t"), str):
        return None
    return data


def finite(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) and abs(value) <= COORD_LIMIT else None


def vec3(value: Any) -> list[float] | None:
    if not isinstance(value, list) or len(value) != 3:
        return None
    out = [finite(v) for v in value]
    return None if any(v is None for v in out) else out  # type: ignore[return-value]


def clean_name(value: Any) -> str | None:
    """A display name with control characters dropped and whitespace collapsed, or None."""
    if not isinstance(value, str):
        return None
    name = " ".join("".join(ch for ch in value if ch.isprintable()).split())[:MAX_NAME].strip()
    return name or None


def clean_color(value: Any) -> str | None:
    return value.lower() if isinstance(value, str) and COLOR.fullmatch(value) else None


def clean_intent(value: Any) -> list[float] | None:
    """A pose message's "ap" (AvatarPilot, see web/pilot.js): the point the sender's pointing and
    gaze map to in this room and their weights, [px, py, pz, pw, gx, gy, gz, gw] (MuJoCo, weights
    0..1), else None."""
    if not isinstance(value, list) or len(value) != 8:
        return None
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in value):
        return None
    if any(abs(v) > 1000 for v in value) or not (0 <= value[3] <= 1 and 0 <= value[7] <= 1):
        return None
    return [round(float(v), 3) for v in value]


def hand_owner(peer_id: str) -> str:
    """The sim grab owner of a peer's AVATAR hand (an action's carry / door pull), apart from the
    grabs of their own tracked hands (owner = their id)."""
    return f"{peer_id}/hand"


def clean_joints(value: Any) -> list[int] | None:
    """A pose message's "j": exactly 3 * SENT_JOINTS integers within JOINT_LIMIT, else None.
    Floats are accepted only when they are whole (JSON has one number type); bools never."""
    if not isinstance(value, list) or len(value) != 3 * SENT_JOINTS:
        return None
    out = []
    for v in value:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return None
        if isinstance(v, float) and not (math.isfinite(v) and v.is_integer()):
            return None
        if abs(v) > JOINT_LIMIT:
            return None
        out.append(int(v))
    return out


# ---------------------------------------------------------------------------------------------
# Scene versions
# ---------------------------------------------------------------------------------------------

def scene_stage(scene: Path) -> str:
    """Which stage of a room a scene file is, from the folder the pipeline wrote it to:
    run/<scan>/quick -> "quick", run/<scan>/mujoco_seed -> "full", anything else "scene"."""
    return _STAGE_DIRS.get(Path(scene).parent.name, "scene")


def geometry_fingerprint() -> str:
    """Which glb + manifest this checkout's builder makes: a digest of its source. Prebuilt
    geometry from a laptop running other code than the server is rebuilt rather than trusted."""
    from litereality_agent.room_ops.roomcall import geometry, model_info

    digest = hashlib.sha256()
    for module in (geometry, model_info):
        digest.update(Path(module.__file__).read_bytes())
    return digest.hexdigest()[:12]


def assets_meta(*, version: str, label: str, stage: str) -> dict:
    """roomcall.json: what a prebuilt version folder was built from and with."""
    return {"version": version, "label": label, "stage": stage, "mujoco": mujoco.__version__,
            "geometry": geometry_fingerprint(), "created": round(time.time(), 3)}


def prebuilt_files(scene_xml: Path, *, version: str, label: str, stage: str,
                   model: mujoco.MjModel | None = None) -> dict[str, bytes]:
    """The geometry a published version carries, built where the scene was published (the
    laptop) so the server that serves it does not have to: {file name: bytes} for
    `PREBUILT_GLB`, `PREBUILT_MANIFEST` and `PREBUILT_META`. Compiling the scene here is also the
    check that it loads at all, before anyone else finds out."""
    model = load_model(Path(scene_xml)) if model is None else model
    glb, manifest = build_scene_assets(model, label=label)
    meta = assets_meta(version=version, label=label, stage=stage)
    return {PREBUILT_GLB: glb,
            PREBUILT_MANIFEST: json.dumps(manifest).encode("utf-8"),
            PREBUILT_META: json.dumps(meta, indent=1).encode("utf-8")}


def _prebuilt_files(folder: Path | None) -> tuple[bytes, dict] | None:
    """A version folder's prebuilt glb + manifest, if they were built by this MuJoCo (body ids
    and mesh processing are its compiler's) and this geometry code; else None."""
    if folder is None:
        return None
    folder = Path(folder)
    try:
        meta = json.loads((folder / PREBUILT_META).read_text(encoding="utf-8"))
        if not isinstance(meta, dict) or meta.get("mujoco") != mujoco.__version__ \
                or meta.get("geometry") != geometry_fingerprint():
            return None
        manifest = json.loads((folder / PREBUILT_MANIFEST).read_text(encoding="utf-8"))
        glb = (folder / PREBUILT_GLB).read_bytes()
    except (OSError, ValueError):
        return None
    if not isinstance(manifest, dict) or glb[:4] != b"glTF":
        return None
    return glb, manifest


def _fits(manifest: dict, model: mujoco.MjModel) -> bool:
    """Whether a manifest's bodies are exactly this model's movable bodies."""
    try:
        return {int(body["id"]) for body in manifest["bodies"]} == movable_body_ids(model)
    except (KeyError, TypeError, ValueError):
        return False


def read_prebuilt(folder: Path | None, model: mujoco.MjModel) -> tuple[bytes, dict] | None:
    """`_prebuilt_files`, if they also fit `model`. Anything else is None — build it."""
    assets = _prebuilt_files(folder)
    return assets if assets is not None and _fits(assets[1], model) else None


@dataclass(frozen=True)
class SceneRef:
    """A scene to load as a version: where it is, its id, and how to present it. `prebuilt` is a
    folder that may hold its geometry already (`read_prebuilt`). `splat` names its photoreal
    room's bundle when that is not its id's room name (`SceneVersion.splat`)."""

    scene: Path
    id: str
    label: str
    stage: str = "scene"
    prebuilt: Path | None = None
    splat: str | None = None


@functools.lru_cache(maxsize=64)
def _spawn_at(scene_json: bytes, x: float, y: float) -> bytes:
    man = json.loads(scene_json)
    lo, hi = (man.get("bounds") or {}).get("min"), (man.get("bounds") or {}).get("max")
    spawn = man.get("spawn")
    if not (isinstance(lo, list) and isinstance(hi, list) and isinstance(spawn, list)
            and len(spawn) == 3 and lo[0] <= x <= hi[0] and lo[1] <= y <= hi[1]):
        return scene_json
    man["spawn"] = [round(x, 4), round(y, 4), spawn[2]]
    return json.dumps(man).encode("utf-8")


def spawn_at(scene_json: bytes, pos: list[float]) -> bytes:
    """The manifest with its spawn moved to the photoreal room's first view (the bundle's `view`,
    on the open floor where the splats look best), so the flat preview that shows while the
    splats load starts people where the photoreal room will, not by a door the geometry's own
    pick (nearest the floor's centre) may stand them against. Kept at the version's eye height;
    a view outside the version's bounds is ignored."""
    return _spawn_at(scene_json, float(pos[0]), float(pos[1]))


@dataclass(eq=False)
class SceneVersion:
    """One version of the room: its compiled model, the glb and manifest browsers draw, and its
    settled starting state, computed once and shared by every room on it.

    The manifest a browser fetches (`scene_json`) names the glb by its hash, so a version's glb is
    cached forever and two versions can never be mixed up in a cache.
    """

    id: str
    label: str
    stage: str
    model: mujoco.MjModel
    glb: bytes
    manifest: dict
    glb_hash: str = ""
    scene_json: bytes = b""
    # Its photoreal room's bundle name (`splats`), when not its id's room name: a scan sent into
    # a room has its own (`splats.scan_name`), whatever the scan is labelled.
    splat: str | None = None
    settling: asyncio.Future | None = None    # the one settle, on the settle pool (`RoomHub.offer`)
    _settled: Any = None                      # its result: RoomSim.settled_state()
    _spare: RoomSim | None = None             # the sim that settled, for the first room that asks
    _lock: threading.Lock = field(default_factory=threading.Lock)

    @classmethod
    def create(cls, model: mujoco.MjModel, glb: bytes, manifest: dict, *, label: str,
               stage: str = "scene", id: str | None = None,
               splat: str | None = None) -> SceneVersion:
        glb_hash = hashlib.sha256(glb).hexdigest()[:24]
        vid = id or version_name(label, glb_hash)
        manifest = {**manifest, "label": label}
        scene_json = json.dumps({**manifest, "v": vid, "stage": stage,
                                 "glb": f"scene.glb?h={glb_hash}"}).encode("utf-8")
        return cls(vid, label, stage, model, glb, manifest, glb_hash, scene_json, splat)

    @classmethod
    def build(cls, model: mujoco.MjModel, *, label: str, stage: str = "scene",
              id: str | None = None, prebuilt: Path | None = None) -> SceneVersion:
        """In this thread: for startup, before anyone is connected (`load_version` is the
        off-the-event-loop way for a running server)."""
        assets = read_prebuilt(prebuilt, model)
        glb, manifest = assets if assets is not None else build_scene_assets(model, label=label)
        return cls.create(model, glb, manifest, label=label, stage=stage, id=id)

    def message(self) -> dict:
        """The "fetch this version now" announcement."""
        return {"t": "scene", "v": self.id, "label": self.label, "stage": self.stage}

    def settle(self, settle_seconds: float) -> None:
        """Settle this version once (blocking: run it on the settle pool). Settling is
        deterministic, so every room on this version starts from the one state it produces; the
        sim that did it is kept for the first room that asks."""
        with self._lock:
            if self._settled is None:
                sim = RoomSim(self.model, settle_seconds=settle_seconds)
                self._settled = sim.settled_state()
                self._spare = sim

    def new_sim(self, settle_seconds: float) -> RoomSim:
        """A fresh room on this version at its settled state (blocking: settles first if nobody
        has yet)."""
        with self._lock:
            if self._settled is None:
                sim = RoomSim(self.model, settle_seconds=settle_seconds)
                self._settled = sim.settled_state()
                return sim
            spare, self._spare = self._spare, None
            settled = self._settled
        return spare if spare is not None else RoomSim(self.model, settled=settled)


def _child_build(scene: str, out: str, label: str) -> None:
    """Child-process half of `build_assets`: compile, build, write the two files, exit."""
    with contextlib.suppress(OSError, AttributeError):
        os.nice(BACKGROUND_NICE)
    model = load_model(Path(scene))
    glb, manifest = build_scene_assets(model, label=label)
    (Path(out) / PREBUILT_GLB).write_bytes(glb)
    (Path(out) / PREBUILT_MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")


_CHILD = ("import sys; from litereality_agent.room_ops.roomcall.server import _child_build; "
          "_child_build(*sys.argv[1:4])")


async def build_assets(scene: Path, label: str, *, timeout: float = BUILD_TIMEOUT
                       ) -> tuple[bytes, dict]:
    """A scene's glb + manifest, built in a child process.

    Not in a thread: `build_scene_assets` is numpy and trimesh holding the GIL, and on a real room
    (~200 geoms, ~300 MB of meshes) a thread stalled the event loop that carries everyone's
    messages by ~0.8 s. In a child (at `BACKGROUND_NICE`), alongside the compile thread, the whole
    ~30 s load kept the loop's worst tick ~50 ms late, p99 ~5 ms — no worse than an idle probe in
    another process on the same machine. A plain subprocess rather than a
    multiprocessing pool: spawn would re-import the parent's `__main__` (inside a Modal container
    that is Modal's own entrypoint), and pool results come back pickled through the loop's
    process. The child writes two files and exits, handing the several GB a big build peaks at
    back to the OS.
    """
    # The folder holding the `litereality_agent` package, so the child imports this very copy.
    package_root = str(Path(__file__).resolve().parents[3])
    env = {**os.environ,
           "PYTHONPATH": os.pathsep.join(filter(None, (package_root, os.environ.get("PYTHONPATH"))))}
    with tempfile.TemporaryDirectory(prefix="roomcall-build-") as out:
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-c", _CHILD, str(scene), out, label, env=env,
            stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE)
        try:
            _, err = await asyncio.wait_for(proc.communicate(), timeout)
        except BaseException:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            with contextlib.suppress(Exception):
                await asyncio.shield(proc.wait())
            raise
        if proc.returncode != 0:
            lines = [line for line in err.decode("utf-8", "replace").splitlines() if line.strip()]
            raise RuntimeError(f"building the room's geometry failed: "
                               f"{lines[-1] if lines else f'exit code {proc.returncode}'}")
        glb = await asyncio.to_thread((Path(out) / PREBUILT_GLB).read_bytes)
        text = await asyncio.to_thread((Path(out) / PREBUILT_MANIFEST).read_text, "utf-8")
    return glb, json.loads(text)


async def load_version(ref: SceneRef) -> SceneVersion:
    """Load a scene as a version without ever blocking the event loop: the compile runs on a
    worker thread (MuJoCo releases the GIL while it compiles) while the geometry comes from the
    prebuilt folder or a child process (`build_assets`), both at once. Whichever fails first
    fails the load and stops the other (a scene that does not compile kills its build)."""
    async def geometry() -> tuple[bytes, dict] | None:
        assets = await asyncio.to_thread(_prebuilt_files, ref.prebuilt)
        return assets if assets is not None else await build_assets(ref.scene, ref.label)

    compiling = asyncio.ensure_future(asyncio.to_thread(load_model, ref.scene))
    building = asyncio.ensure_future(geometry())
    try:
        done, _ = await asyncio.wait((compiling, building), return_when=asyncio.FIRST_EXCEPTION)
        for task in done:
            if task.exception() is not None:
                raise task.exception()
        model, assets = compiling.result(), building.result()
        if not _fits(assets[1], model):  # prebuilt for another model after all: build it
            assets = await build_assets(ref.scene, ref.label)
    finally:
        for task in (compiling, building):
            if not task.done():
                task.cancel()
        for task in (compiling, building):  # never leave an exception unretrieved
            if task.done() and not task.cancelled():
                task.exception()
    glb, manifest = assets
    if not _fits(manifest, model):
        raise RuntimeError("the geometry was built from another model than the one compiled "
                           "(the scene changed while loading?)")
    return await asyncio.to_thread(SceneVersion.create, model, glb, manifest, label=ref.label,
                                   stage=ref.stage, id=ref.id, splat=ref.splat)


class LocalWatch:
    """`--watch`: the SCENE path re-read whenever its files change, each change a new version.

    Polls mtimes and sizes of the scene file and everything it names (`scene_files`) every
    `poll_seconds`; a change is loaded once two looks in a row agree, so a file caught mid-write
    is not served. A folder is re-resolved every time, so a run folder moves on from
    quick/scene.xml to mujoco_seed/scene.xml as soon as the full pipeline has written it. The id
    is the content digest, so touching a file without changing it is not a new version.
    """

    def __init__(self, path: Path, *, label: str, stage: str | None = None,
                 poll_seconds: float = WATCH_SECONDS) -> None:
        self.path = Path(path)
        self.label = label
        self.stage = stage
        self.poll_seconds = poll_seconds
        self._candidate: tuple | None = None
        try:
            self._seen: tuple | None = self._signature()
        except (ValueError, OSError):
            self._seen = None

    def _signature(self) -> tuple:
        scene = resolve_scene(self.path)
        try:
            files = [local for local, _ in scene_files(scene)]
        except ET.ParseError as exc:
            raise ValueError(f"{scene} is not readable XML yet: {exc}") from None
        stats = []
        for local in files:
            try:
                st = local.stat()
                stats.append((str(local), st.st_mtime_ns, st.st_size))
            except OSError:
                stats.append((str(local), None, None))
        return (str(scene), tuple(sorted(stats)))

    async def check(self) -> SceneRef | None:
        return await asyncio.to_thread(self._check)

    def _check(self) -> SceneRef | None:
        signature = self._signature()   # ValueError: no scene there right now, or files missing
        if signature == self._seen:
            self._candidate = None
            return None
        if signature != self._candidate:
            self._candidate = signature  # changed: look once more before trusting it
            return None
        self._seen, self._candidate = signature, None
        scene = Path(signature[0])
        return SceneRef(scene=scene, id=version_name(self.label, scene_digest(scene)),
                        label=self.label, stage=self.stage or scene_stage(scene))


# ---------------------------------------------------------------------------------------------
# Rooms and peers
# ---------------------------------------------------------------------------------------------

@dataclass(eq=False)
class Peer:
    id: str
    ws: WebSocket
    name: str
    color: str
    camera: bool = False
    mic: bool = False
    pose: list[float] | None = None  # [x, y, z, yaw, pitch], eye position in world frame
    joints: list[int] | None = None  # the tracked upper body ("j"), while the sender tracks it
    face: str | None = None          # its latest 52 face weights ("face" message), base64
    face_at: float = 0.0
    action: dict | None = None       # its avatar's current action ("actions" in state frames)
    gesture: dict | None = None      # a wave / point on top of it, for a few seconds
    auto_seated: bool = False        # that action is a sit its posture started (standing ends it)
    held: dict | None = None         # what its avatar carries: {"o": name, "ob": body id, "t": since}
    intent: list | None = None       # AvatarPilot pointing / gaze targets from its own screen ("ap")
    root: tuple | None = None        # where its avatar stands (MuJoCo x, y, yaw), as the server sees it
    # This connection's upload key (in its welcome): POST /avatar must name it.
    key: str = field(default_factory=lambda: secrets.token_hex(16))
    avatar_id: str | None = None     # its body (`AvatarService` keeps these two)
    avatar_info: dict | None = None
    outbox: deque[str] = field(default_factory=deque)
    latest_state: str | None = None
    wake: asyncio.Event = field(default_factory=asyncio.Event)
    stuck: bool = False
    sender: asyncio.Task | None = None

    def info(self) -> dict:
        info = {"id": self.id, "name": self.name, "color": self.color,
                "media": {"camera": self.camera, "mic": self.mic}}
        if self.avatar_info is not None:
            info["avatar"] = dict(self.avatar_info)
        return info

    def row(self) -> list:
        """Its state frame entry: the pose, and the tracked joints after it when there are any."""
        return self.pose + self.joints if self.joints else self.pose

    def push(self, text: str) -> None:
        if len(self.outbox) >= OUTBOX_LIMIT:
            self.stuck = True
        else:
            self.outbox.append(text)
        self.wake.set()

    def push_state(self, text: str) -> None:
        self.latest_state = text
        self.wake.set()


@dataclass(eq=False)
class Room:
    id: str
    ready: asyncio.Future  # -> RoomSim, settling on the settle pool (-> None once it runs)
    version: SceneVersion | None = None  # the version `sim` is on: every frame's "v"
    pending: SceneVersion | None = None  # offered and announced, not swapped in yet
    offered_at: float = 0.0              # loop time of that offer
    peers: dict[str, Peer] = field(default_factory=dict)
    commands: deque[list] = field(default_factory=deque)
    joining: int = 0
    task: asyncio.Task | None = None
    realtime: float | None = None  # simulated seconds per wall second, last REALTIME_WINDOW
    _newest: dict[str, list] = field(default_factory=dict)  # each peer's newest queued command
    _sim: RoomSim | None = None    # the room's sim once its physics runs (`ready` lets go of it)
    nav: Any = None                # navigation.Grid of the room as it is (`_grid`)
    nav_sig: bytes = b""

    @property
    def sim(self) -> RoomSim:
        return self._sim if self._sim is not None else self.ready.result()

    @property
    def v(self) -> str | None:
        return self.version.id if self.version is not None else None

    def broadcast(self, message: dict, *, exclude: str | None = None) -> None:
        text = dumps(message)
        for peer in self.peers.values():
            if peer.id != exclude:
                peer.push(text)

    def command(self, op: str, *args) -> None:
        """Queue a command for the next tick. Everything queued is applied before the same step,
        which is what lets the queue stay short without losing anything that matters:

        - a reset supersedes everything queued before it (it restores the room and drops every
          grab), so it replaces the queue;
        - a release is never dropped — losing one leaves a ghost holding an object after its owner
          has gone — though a peer's second release in a row says nothing new and is skipped;
        - a move replaces the peer's queued move when nothing of theirs came after it, so a fast
          hand costs one entry per tick rather than one per message;
        - only grabs and moves are dropped once MAX_PENDING_COMMANDS are waiting.
        """
        if op == "reset":
            self.commands.clear()
            self._newest.clear()
            self.commands.append([op])
            return
        owner = args[0]
        newest = self._newest.get(owner)
        if newest is not None and newest[0] == op:
            if op == "release":
                return
            if op == "move":
                newest[2] = args[1]
                return
        if op != "release" and len(self.commands) >= MAX_PENDING_COMMANDS:
            return
        entry = [op, *args]
        self.commands.append(entry)
        self._newest[owner] = entry

    def take(self) -> deque[list]:
        """Hand everything queued to a tick and start an empty queue. Swapping it here rather than
        draining it on the worker thread keeps the queue, and the entries `command` coalesces in
        place, touched by the event loop alone."""
        batch, self.commands = self.commands, deque()
        self._newest.clear()
        return batch


def max_steps_per_tick(timestep: float) -> int:
    """The most physics steps one tick may take: `CATCH_UP_TICKS` intervals' worth (17 at
    MuJoCo's default 2 ms)."""
    if not timestep > 0:
        return 1
    return max(1, math.ceil(CATCH_UP_TICKS * PHYSICS_INTERVAL / timestep - 1e-9))


def _apply(sim: RoomSim, commands: deque[list]) -> None:
    while commands:
        op, *args = commands.popleft()
        try:
            getattr(sim, op)(*args)
        except Exception:  # noqa: BLE001 — one bad command must not stop the room
            log.exception("roomcall: %s%r failed", op, tuple(args))


def _tick(sim: RoomSim, commands: deque[list], dt: float, want_state: bool,
          max_steps: int) -> tuple[int, dict | None]:
    """Worker-thread half of one physics tick: apply queued commands in order, step, snapshot.
    Returns the steps taken and the snapshot (None unless `want_state`)."""
    _apply(sim, commands)
    steps = sim.step_realtime(dt, max_steps=max_steps)
    return steps, (sim.snapshot() if want_state else None)


def _swap_sims(old: RoomSim, commands: deque[list], version: SceneVersion,
               settle_seconds: float) -> tuple[RoomSim, dict]:
    """Worker-thread half of a swap: first what was asked of the old version (a grab sent just
    before the switch is carried across, not lost), then a fresh room on the new version, from
    its settled state, takes over the old room's (`RoomSim.adopt`)."""
    _apply(old, commands)
    new = version.new_sim(settle_seconds)
    return new, new.adopt(old)


@dataclass(eq=False)
class _Load:
    """A version loading for call rooms (`RoomHub._load_shared`): the load, and how many rooms
    wait on it."""

    task: asyncio.Task
    waiters: int = 0


class RoomHub:
    """Every live room of one server, keyed by room id. Rooms on one version share its model;
    `version` is the live one (what /scene.json serves and new rooms start on), `versions` every
    one still needed — live, or still being run or fetched by some room."""

    def __init__(self, version: SceneVersion | mujoco.MjModel, *, settle_seconds: float = 1.0,
                 prefetch_seconds: float | None = None, watch: Any = None,
                 avatars: AvatarConfig | None = None, scans: ScanConfig | None = None,
                 splats: SplatSource | None = None, library: RoomLibrary | None = None) -> None:
        if isinstance(version, mujoco.MjModel):  # a bare model: a version with nothing to draw
            version = SceneVersion("scene", "room", "scene", version, b"", {})
        self.version = version
        self.versions: dict[str, SceneVersion] = {version.id: version}
        # Rooms on a version of their own (a scan sent into them), not the live one: by room id,
        # kept while the room is empty too, until `scans` lets it go (`release_room_version`).
        self.room_versions: dict[str, SceneVersion] = {}
        self.settle_seconds = settle_seconds
        self.prefetch_seconds = PREFETCH_SECONDS if prefetch_seconds is None else prefetch_seconds
        # Anything with `poll_seconds` and `async check() -> SceneRef | None`: `LocalWatch` for
        # `--watch`, `hosted.VolumeWatch` on Modal.
        self.watch = watch
        self.rooms: dict[str, Room] = {}
        self._settler: ThreadPoolExecutor | None = None
        self.last_check: float | None = None   # unix time of the watcher's last look
        self.loading: str | None = None        # a version being loaded right now
        self._check_error: str | None = None
        self._load_error: str | None = None
        self._failed: str | None = None        # a version id that failed: not tried again
        self._watcher: asyncio.Task | None = None
        self._watcher_loop: asyncio.AbstractEventLoop | None = None
        # The photoreal room (`splats`): bundles watched on their own clock, never versions.
        self.splats = splats
        self._splat_task: asyncio.Task | None = None
        self._splat_stamps: dict[tuple[str, str | None], Any] = {}
        # Full bodies: one store and one set of limits for every room of this server.
        self.avatars = AvatarService(avatars or AvatarConfig(), find_peer=self._find_peer,
                                     broadcast=self._broadcast_room,
                                     tell=lambda peer, message: peer.push(dumps(message)))
        # Scans sent into a room: one service, one set of limits for every room of this server.
        self.scans = ScanService(scans or ScanConfig(), find_peer=self._find_peer,
                                 broadcast=self._broadcast_room,
                                 install=self.install_room_version,
                                 release=self.release_room_version,
                                 offer_gap=self.prefetch_seconds + OFFER_SLACK)
        # Ready rooms a call room may be moved into (`pick`). By call room: the library room it
        # was moved into, as (name, version id) — it shows that while its version is that one —
        # and the pick to name in a joiner's {"t": "scene"} while that version is pending; the
        # loop time of its last pick (`PICK_COOLDOWN`); and those with a pick loading.
        self.library = library
        self.picked: dict[str, tuple[str, str]] = {}
        self._pick_notes: dict[str, tuple[str, dict]] = {}
        self._picked_at: dict[str, float] = {}
        self._picking: set[str] = set()
        self._pick_tasks: set[asyncio.Task] = set()
        # Versions being loaded for call rooms right now, by id: every room that wants one while
        # it loads waits on the same load (`_load_shared`), and picks count them (`ROOM_LOADS`).
        self._loading: dict[str, _Load] = {}

    def _find_peer(self, room_id: str, peer_id: str) -> Peer | None:
        room = self.rooms.get(room_id)
        return room.peers.get(peer_id) if room is not None else None

    def _broadcast_room(self, room_id: str, message: dict) -> None:
        room = self.rooms.get(room_id)
        if room is not None:
            room.broadcast(message)

    @property
    def model(self) -> mujoco.MjModel:
        return self.version.model

    @property
    def version_error(self) -> str | None:
        return self._load_error or self._check_error

    # -- lifecycle ------------------------------------------------------------------------------

    @contextlib.asynccontextmanager
    async def lifespan(self, _app: FastAPI):
        self.ensure_watching()
        try:
            yield
        finally:
            if self._watcher is not None:
                self._watcher.cancel()
                self._watcher = None
            if self._splat_task is not None:
                self._splat_task.cancel()
                self._splat_task = None
            for task in list(self._pick_tasks):
                task.cancel()
            for load in list(self._loading.values()):
                load.task.cancel()
            for room in list(self.rooms.values()):
                room.ready.cancel()
                if room.task:
                    room.task.cancel()
                for peer in room.peers.values():
                    if peer.sender:
                        peer.sender.cancel()
            self.rooms.clear()
            self.avatars.close()
            self.scans.close()
            if self._settler is not None:
                self._settler.shutdown(wait=False, cancel_futures=True)
                self._settler = None

    def stats(self) -> dict:
        """Counts, and the slowest room's real-time factor (None until a room has run for
        `REALTIME_WINDOW`): below 1 means the machine cannot keep up and that room is in slow
        motion."""
        rates = [room.realtime for room in self.rooms.values() if room.realtime is not None]
        return {"rooms": len(self.rooms),
                "peers": sum(len(room.peers) for room in self.rooms.values()),
                "realtime": round(min(rates), 3) if rates else None}

    def status(self) -> dict:
        """The version half of /healthz."""
        return {"version": self.version.id, "stage": self.version.stage,
                "last_check": round(self.last_check, 3) if self.last_check else None,
                "loading": self.loading, "version_error": self.version_error}

    def _settle_pool(self) -> ThreadPoolExecutor:
        if self._settler is None:
            self._settler = ThreadPoolExecutor(SETTLE_WORKERS, thread_name_prefix="roomcall-settle")
        return self._settler

    def _room(self, room_id: str) -> Room | None:
        """The room, made and set settling if new; None if that would exceed MAX_ROOMS."""
        room = self.rooms.get(room_id)
        if room is None:
            if len(self.rooms) >= MAX_ROOMS:
                return None
            self.scans.room_back(room_id)
            version = self.room_versions.get(room_id)
            store = self.scans.config.store
            if version is None and store is not None:
                # Hosted: this room may have been on a scan when the container restarted.
                room = self.rooms[room_id] = Room(room_id, asyncio.get_running_loop()
                                                  .create_future(), version=self.version)
                room.ready = asyncio.ensure_future(self._start_restoring(room, store))
                return room
            version = version or self.version
            settling = asyncio.get_running_loop().run_in_executor(
                self._settle_pool(), functools.partial(version.new_sim, self.settle_seconds))
            room = self.rooms[room_id] = Room(room_id, settling, version=version)
        return room

    async def _start_restoring(self, room: Room, store: Any) -> RoomSim:
        """A new room, on the scanned version the store kept for its id if there is one (a
        container restart during a call), else on the live version like any other."""
        version = None
        try:
            ref = await asyncio.to_thread(store.load, room.id)
            if ref is not None:
                # Its bundle, if it had one, was on the old container's disk; and the label's
                # room (the deployed one's bundle, say) is not this scan's.
                ref = replace(ref, splat=SPLAT_NO_BUNDLE if ref.splat is None else ref.splat)
                version = self.versions.get(ref.id) or await load_version(ref)
                self.versions.setdefault(version.id, version)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 — the live room it is, then
            log.warning("roomcall: room %s: its kept scan could not be loaded: %s", room.id, exc)
            with contextlib.suppress(Exception):
                await asyncio.to_thread(store.forget, room.id)
            version = None
        if version is not None and self.rooms.get(room.id) is room:
            log.info("roomcall: room %s is back on its scan %s", room.id, version.id)
            self.room_versions.setdefault(room.id, version)
            version = self.room_versions[room.id]
            self.scans.scanned(room.id)
            room.version = version
            if room.pending is not None and room.pending is not version:
                room.pending = None       # a live version offered meanwhile is not this room's
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._settle_pool(), functools.partial(room.version.new_sim, self.settle_seconds))

    # -- versions -------------------------------------------------------------------------------

    def ensure_watching(self) -> None:
        """Start the version watcher on this event loop unless it already runs there.

        The app's lifespan calls it at startup. Modal's `asgi_app` does run the ASGI lifespan
        (modal/_runtime/asgi.py: `LifespanManager`, started before the first input, on the same
        event loop as every request), but every route calls this too, which costs a comparison:
        a host that skips the lifespan still gets its watcher, on the first request."""
        loop = asyncio.get_running_loop()
        if self.splats is not None and (self._splat_task is None or self._splat_task.done()):
            self._splat_task = loop.create_task(self._watching_splats())
        if self.watch is None:
            return
        task = self._watcher
        if task is not None and not task.done() and self._watcher_loop is loop:
            return
        self._watcher = loop.create_task(self._watching())
        self._watcher_loop = loop

    async def _watching(self) -> None:
        """Every `watch.poll_seconds`: ask the source for a newer version, load it, offer it.
        Never raises: a failed look or load is reported on /healthz and the next look carries on."""
        reported: str | None = None
        while True:
            await asyncio.sleep(max(0.05, float(self.watch.poll_seconds)))
            try:
                ref = await self.watch.check()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                message = str(exc) if isinstance(exc, ValueError) else f"{type(exc).__name__}: {exc}"
                self._check_error = message[:500]
                if message != reported:
                    log.warning("roomcall: looking for a new version: %s", message)
                    reported = message
                continue
            finally:
                self.last_check = time.time()
            self._check_error = reported = None
            if ref is None or ref.id == self.version.id or ref.id == self._failed:
                continue
            await self.load_and_offer(ref)

    def room_version(self, room_id: str) -> SceneVersion:
        return self.room_versions.get(room_id) or self.version

    @staticmethod
    def splat_name(version: SceneVersion) -> str | None:
        """The name `splats` finds `version`'s photoreal room by: its own (a scan's), else its
        id's room name (`tea_room` for every `tea_room-<digest>`)."""
        return version.splat if version.splat is not None else splat_room_name(version.id)

    async def _watching_splats(self) -> None:
        """Every `splats.poll_seconds`: has the bundle of any room's version changed? Then tell
        that room {"t": "splat"}; its browsers fetch the new files (`splats`). Never raises.

        A key is kept while its room has no bundle too, so the first one to arrive is a change
        like any other: a scan's instant room is written seconds after its version went in, when
        the browsers' own look at the swap found nothing, and they look again only when told.
        Only the first look at a room that just came up is silent (its browsers have just looked
        for themselves); a room's next version is told of even then, which costs a browser that
        already has it one small fetch, and leaves no gap between its look and the watcher's."""
        while True:
            await asyncio.sleep(max(0.05, float(self.splats.poll_seconds)))
            try:
                watched = {room_id for room_id, _ in self._splat_stamps}
                live: set = set()
                for room in list(self.rooms.values()):
                    version = room.version or self.room_version(room.id)
                    name = self.splat_name(version)
                    stamp = await asyncio.to_thread(self.splats.stamp, name)
                    key = (room.id, name)
                    known = key in self._splat_stamps or room.id in watched
                    if stamp is not None and known and self._splat_stamps.get(key) != stamp:
                        room.broadcast({"t": "splat", "v": version.id, "created": stamp})
                    self._splat_stamps[key] = stamp
                    live.add(key)
                for key in [k for k in self._splat_stamps if k not in live]:
                    del self._splat_stamps[key]
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 — the next look carries on
                log.warning("roomcall: looking at the splats: %s", exc)

    async def load_and_offer(self, ref: SceneRef) -> SceneVersion | None:
        """Load `ref` off the event loop (`load_version`) and offer it to every room. One that
        fails is reported (/healthz version_error) and not tried again: rooms carry on with what
        they have until a newer version comes.

        A big scene loads for tens of seconds, and the source may name another version by the time
        it is done (the full room published while the quick one loaded): it is asked once more
        before the offer, and if it has moved on, the newer one is loaded instead of offering one
        that is already stale — rooms swap once, not twice."""
        while True:
            self.loading = ref.id
            started = time.perf_counter()
            try:
                version = await load_version(ref)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                self._failed = ref.id
                self._load_error = f"{ref.id}: {exc}"[:500]
                log.warning("roomcall: version %s could not be loaded, still serving %s: %s",
                            ref.id, self.version.id, exc)
                return None
            finally:
                self.loading = None
            log.info("roomcall: loaded version %s (%s) in %.1f s", version.id, version.stage,
                     time.perf_counter() - started)
            newer = await self._moved_on(ref)
            if newer is None:
                break
            log.info("roomcall: version %s was superseded by %s while it loaded; not offering it",
                     ref.id, newer.id)
            if newer.id in (self.version.id, self._failed):
                return None
            ref = newer
        self.offer(version)
        return version

    async def _moved_on(self, ref: SceneRef) -> SceneRef | None:
        """What the watch source names now, if that is no longer `ref`; None if it still is, or
        cannot say (no source, a round it skips, a look that fails: offer what was loaded)."""
        if self.watch is None:
            return None
        try:
            now = await self.watch.check()
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 — the regular look reports it
            return None
        finally:
            self.last_check = time.time()
        return now if now is not None and now.id != ref.id else None

    def offer(self, version: SceneVersion) -> None:
        """Make `version` the live one — what /scene.json serves and new rooms start on — and
        offer it to every room: each is told {"t": "scene"} at once, so browsers start fetching
        it, while it settles (once, on the settle pool); each room's physics task swaps it in
        when both are done (`_swap_due`). Offering the version a room already runs withdraws
        anything pending there; a newer offer replaces an older one still pending, so a room may
        skip versions but never goes backwards."""
        version = self.versions.setdefault(version.id, version)
        following = [room for room in self.rooms.values() if room.id not in self.room_versions]
        if version is self.version and all(room.version is version and room.pending is None
                                           for room in following):
            return
        self.version = version
        self._failed = None
        self._load_error = None
        self._start_settling(version)
        now = asyncio.get_running_loop().time()
        message = version.message()
        for room in following:
            room.pending = None if room.version is version else version
            room.offered_at = now
            room.broadcast(message)
        self._prune()

    def _start_settling(self, version: SceneVersion) -> None:
        if version.settling is None:
            version.settling = asyncio.get_running_loop().run_in_executor(
                self._settle_pool(), functools.partial(version.settle, self.settle_seconds))
            version.settling.add_done_callback(functools.partial(self._settled, version))

    def offer_room(self, room_id: str, version: SceneVersion, extra: dict | None = None) -> None:
        """Give one room a version of its own (a scan sent into it): that room alone is told
        {"t": "scene"} and swaps after the prefetch window, exactly as for `offer`; every other
        room, and the live version, stay as they are. The room keeps it — joiners get it, a version
        offered to every room passes it by — until another one replaces it here or
        `release_room_version` lets it go. Works for a room that is empty right now too: whoever
        comes back gets it. `extra` goes into the room's {"t": "scene"} (a pick says who moved
        everyone, so browsers treat it as another room)."""
        version = self.versions.setdefault(version.id, version)
        self.room_versions[room_id] = version
        self._start_settling(version)
        room = self.rooms.get(room_id)
        if room is not None:
            withdrawn = room.pending
            room.pending = None if room.version is version else version
            room.offered_at = asyncio.get_running_loop().time()
            # Told also when it only withdraws another offer: browsers stop fetching that one.
            if room.pending is not None or withdrawn is not None:
                room.broadcast({**version.message(), **(extra or {})})
        self._prune()

    async def install_room_version(self, room_id: str, ref: SceneRef,
                                   extra: dict | None = None) -> str:
        """Load `ref` off the event loop (`load_version`; a version some room already has is
        reused) and offer it to `room_id` alone (`offer_room`, with `extra`). Returns its id;
        raises if it cannot be loaded. Its photoreal room is the one `ref` names (the scan's,
        the library room's), never its label's room's."""
        version = self.versions.get(ref.id)
        if version is None:
            version = await self._load_shared(ref)
        self.offer_room(room_id, version, extra)
        return version.id

    async def _load_shared(self, ref: SceneRef) -> SceneVersion:
        """`load_version(ref)`, once however many rooms want it at the same moment: a load of
        `ref.id` already running is waited on, not started again (two call rooms picking the same
        new room would otherwise hold two copies of it). The load is stopped only when every room
        waiting on it has gone."""
        load = self._loading.get(ref.id)
        if load is None:
            task = asyncio.ensure_future(load_version(
                replace(ref, splat=SPLAT_NO_BUNDLE if ref.splat is None else ref.splat)))
            load = self._loading[ref.id] = _Load(task)
            task.add_done_callback(functools.partial(self._loaded, ref.id))
        load.waiters += 1
        try:
            return await asyncio.shield(load.task)
        except asyncio.CancelledError:
            if load.waiters == 1 and not load.task.done():
                load.task.cancel()
            raise
        finally:
            load.waiters -= 1

    def _loaded(self, vid: str, task: asyncio.Task) -> None:
        load = self._loading.get(vid)
        if load is not None and load.task is task:
            del self._loading[vid]
        if not task.cancelled():
            task.exception()           # its waiters raise it; never "never retrieved" when gone

    def release_room_version(self, room_id: str, extra: dict | None = None) -> None:
        """`room_id`'s own version is over (it stayed empty, or someone picked the default room):
        it follows the live one again. `extra` as for `offer_room`."""
        self.picked.pop(room_id, None)
        if self.room_versions.pop(room_id, None) is None:
            return
        room = self.rooms.get(room_id)
        if room is not None:
            if room.version is not self.version:
                room.pending = self.version
                room.offered_at = asyncio.get_running_loop().time()
                room.broadcast({**self.version.message(), **(extra or {})})
            elif room.pending is not None:
                # Its own version was offered but never swapped in: withdrawn, and browsers are
                # told to stay on the live one they still run.
                room.pending = None
                room.broadcast({**self.version.message(), **(extra or {})})
        self._prune()

    def _settled(self, version: SceneVersion, future: asyncio.Future) -> None:
        """A version that cannot even settle is withdrawn (it never happens with a scene that
        compiled — `RoomSim` settles any scene — but it must not take rooms down if it does)."""
        if future.cancelled() or future.exception() is None:
            return
        log.error("roomcall: version %s could not settle", version.id, exc_info=future.exception())
        self._failed = version.id
        self._load_error = f"{version.id}: could not settle: {future.exception()}"[:500]
        for room in self.rooms.values():
            if room.pending is version:
                room.pending = None
        for room_id, own in list(self.room_versions.items()):
            if own is version:            # back to what that room runs, if anything else
                room = self.rooms.get(room_id)
                if room is not None and room.version is not None and room.version is not version:
                    self.room_versions[room_id] = room.version
                else:
                    del self.room_versions[room_id]
        if self.version is version:
            fallback = next((room.version for room in self.rooms.values()
                             if room.version is not None and room.version is not version
                             and room.id not in self.room_versions), None)
            if fallback is not None:
                self.version = fallback
        self._prune()

    def _prune(self) -> None:
        """Forget versions nothing needs any more (a model and its glb can be hundreds of MB)."""
        keep = {self.version.id}
        keep.update(v.id for v in self.room_versions.values())
        for room in self.rooms.values():
            keep.update(v.id for v in (room.version, room.pending) if v is not None)
        for vid in [vid for vid in self.versions if vid not in keep]:
            del self.versions[vid]

    def glb_version(self, glb_hash: str) -> SceneVersion | None:
        return next((v for v in self.versions.values() if v.glb_hash == glb_hash), None)

    def _swap_due(self, room: Room, now: float) -> bool:
        """Whether this room should swap to its pending version now: browsers have had
        `prefetch_seconds` and the version has settled."""
        pending = room.pending
        if pending is None or pending is room.version:
            room.pending = None
            return False
        if now - room.offered_at < self.prefetch_seconds:
            return False
        settling = pending.settling
        if settling is None:   # offered by hand (tests): settle it as part of the swap
            return True
        if not settling.done():
            return False
        if settling.cancelled() or settling.exception() is not None:
            room.pending = None
            return False
        return True

    async def _swap(self, room: Room) -> bool:
        """Swap a room to its pending version between two ticks (the caller is its physics
        task, so no tick runs meanwhile). The room's "v" changes the moment the old version's
        commands are taken, so a grab still aimed at old body ids is refused rather than applied
        to whatever has those ids now. On failure the room keeps its old sim and version."""
        version, old_version = room.pending, room.version
        room.pending = None
        commands = room.take()
        room.version = version
        started = time.perf_counter()
        try:
            new, report = await asyncio.to_thread(_swap_sims, room.sim, commands, version,
                                                  self.settle_seconds)
        except Exception as exc:  # noqa: BLE001
            log.exception("roomcall: room %s could not move to version %s; it stays on %s",
                          room.id, version.id, old_version.id if old_version else None)
            room.version = old_version
            if old_version is not None:
                # Another room's swap may have pruned it meanwhile (this one's "v" had already
                # moved on): served again, or this room's browsers could not fetch what it runs.
                self.versions.setdefault(old_version.id, old_version)
                if self.room_versions.get(room.id) is version:
                    self.room_versions[room.id] = old_version   # a rejoin gets what works
            self._load_error = f"{version.id}: swap failed: {exc}"[:500]
            self._prune()
            return False
        room._sim = new
        log.info("roomcall: room %s on version %s in %.0f ms — carried %d, reset %d, gone %d, "
                 "grabs kept %d, dropped %d%s", room.id, version.id,
                 1e3 * (time.perf_counter() - started), len(report["carried"]),
                 len(report["reset"]), len(report["gone"]), len(report["grabs_kept"]),
                 len(report["grabs_dropped"]), ", relaxed" if report.get("relaxed") else "")
        self._prune()
        return True

    def _drop_if_empty(self, room: Room) -> None:
        if room.peers or room.joining:
            return
        # Nobody is waiting for it any more: a settle still queued never runs (one already running
        # finishes on its worker and is discarded — MuJoCo cannot be interrupted mid-step).
        room.ready.cancel()
        if room.task:
            room.task.cancel()
            room.task = None
        if self.rooms.get(room.id) is room:
            del self.rooms[room.id]
            self._pick_notes.pop(room.id, None)   # nobody left to swap: a rejoin gets it at once
            self.scans.room_emptied(room.id)
        self._prune()

    def _new_id(self, room: Room) -> str:
        while True:
            peer_id = secrets.token_hex(4)
            if peer_id not in room.peers:
                return peer_id

    # -- the room picker ------------------------------------------------------------------------

    @property
    def default_pick(self) -> str:
        """The default room's name in the picker: the live version's room name."""
        return splat_room_name(self.version.id) or PICK_DEFAULT

    async def library_rooms(self) -> list[LibraryRoom]:
        """The ready rooms, read off the event loop (the library may look at the Volume)."""
        if self.library is None:
            return []
        return await asyncio.to_thread(self.library.rooms)

    def room_items(self, library: list[LibraryRoom]) -> list[dict]:
        """The picker's list: the default room first, then the library's. A library room with
        the default's name is the default (and lends it its thumbnail)."""
        default = self.default_pick
        same = next((r for r in library if r.name == default), None)
        items = [{"name": default, "label": self.version.label,
                  "thumb": same is not None and same.thumb is not None, "default": True}]
        items += [{"name": r.name, "label": r.label, "thumb": r.thumb is not None,
                   "default": False} for r in library if r.name != default]
        return items

    def room_pick(self, room_id: str) -> dict:
        """What `room_id` shows now (or would, to whoever joins it next): {"name", "label"} —
        the library room it was moved into, the default room, or `PICK_SCAN` for a scan."""
        own = self.room_versions.get(room_id)
        if own is None:
            return {"name": self.default_pick, "label": self.version.label}
        picked = self.picked.get(room_id)
        if picked is not None and picked[1] == own.id:
            return {"name": picked[0], "label": own.label}
        return {"name": PICK_SCAN, "label": own.label}

    def scene_message(self, room_id: str, version: SceneVersion) -> dict:
        """{"t": "scene"} for `version` in `room_id`, naming the pick that brought it if one did
        (for someone who joins while the room is about to swap)."""
        message = version.message()
        note = self._pick_notes.get(room_id)
        if note is not None and note[0] == version.id:
            message.update(note[1])
        return message

    def pick(self, room: Room, peer: Peer, name: Any) -> None:
        """{"t": "pick", "room": name} from `peer`: move everyone in `room` into that ready
        room, or back to the default. Something malformed, or what the room already shows, is
        ignored; a pick that has to wait (another one loading, `PICK_COOLDOWN`, a scan on its
        way here) is refused to the sender alone."""
        if not isinstance(name, str) or not LIBRARY_NAME.fullmatch(name):
            return
        if name == self.room_pick(room.id)["name"]:
            return
        refusal = self._pick_refusal(room.id)
        if refusal is not None:
            peer.push(dumps({"t": "pick", "error": refusal}))
            return
        if name == self.default_pick:
            self._picked_at[room.id] = asyncio.get_running_loop().time()
            label = self.version.label
            room.broadcast({"t": "pick", "room": name, "label": label, "by": peer.name,
                            "state": "loading"})
            self.scans.forget_room(room.id)
            note = {"pick": {"room": name, "by": peer.name}}
            self._pick_notes[room.id] = (self.version.id, note)
            self.release_room_version(room.id, note)
            log.info("roomcall: room %s moved back to the default room by %s", room.id, peer.id)
            return
        self._picking.add(room.id)   # before anything waits: a second pick is refused at once
        task = asyncio.ensure_future(self._pick(room.id, peer, name))
        self._pick_tasks.add(task)       # held, or the loop may drop it half-way
        task.add_done_callback(self._pick_done)

    def _pick_done(self, task: asyncio.Task) -> None:
        self._pick_tasks.discard(task)
        if not task.cancelled() and (exc := task.exception()) is not None:
            log.warning("roomcall: a room pick failed: %s: %s", type(exc).__name__, exc)

    def _pick_refusal(self, room_id: str) -> str | None:
        if room_id in self._picking:
            return "Another room is already on its way here; wait a moment."
        now = asyncio.get_running_loop().time()
        for other, at in list(self._picked_at.items()):   # kept small: only recent picks count
            if now - at >= PICK_COOLDOWN:
                del self._picked_at[other]
        last = self._picked_at.get(room_id)
        if last is not None:
            wait = max(1, math.ceil(PICK_COOLDOWN - (now - last)))
            return f"The room just changed; you can pick another in {wait} s."
        if self.scans.busy(room_id):
            return "A scanned room is still being built here; wait for it to finish."
        return None

    async def _pick(self, room_id: str, peer: Peer, name: str) -> None:
        """The rest of `pick` for a library room: find it, tell the room it is coming, load it
        (prebuilt on the Volume: seconds) and put it in, or say it could not be."""
        try:
            found = None
            if self.library is not None:
                found = await asyncio.to_thread(self.library.get, name)
            if found is None:
                peer.push(dumps({"t": "pick", "error": "That room is not in the library any more."}))
                return
            if found.version == self.room_version(room_id).id:
                return                    # another name for what the room shows already
            if self.scans.busy(room_id):  # sent while the library was read
                peer.push(dumps({"t": "pick", "error": "A scanned room is still being built "
                                                       "here; wait for it to finish."}))
                return
            # A room in memory, or loading for another call room, costs nothing more; a new load
            # only while fewer than ROOM_LOADS run (nothing waits from here to the load's start).
            if (found.version not in self.versions and found.version not in self._loading
                    and len(self._loading) >= ROOM_LOADS):
                peer.push(dumps({"t": "pick", "error": "The server is loading another room; "
                                                       "try again in a moment."}))
                return
            self._picked_at[room_id] = asyncio.get_running_loop().time()
            self._broadcast_room(room_id, {"t": "pick", "room": name, "label": found.label,
                                           "by": peer.name, "state": "loading"})
            note = {"pick": {"room": name, "by": peer.name}}
            self._pick_notes[room_id] = (found.version, note)
            ref = SceneRef(scene=found.scene, id=found.version, label=found.label,
                           stage=found.stage, prebuilt=found.prebuilt, splat=found.name)
            self.scans.hold(room_id)      # no scan may go in over it while it loads
            try:
                vid = await self.install_room_version(room_id, ref, note)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 — the room stays as it was
                log.warning("roomcall: room %s: the ready room %s could not be loaded: %s",
                            room_id, name, exc)
                if self._pick_notes.get(room_id, (None,))[0] == found.version:
                    del self._pick_notes[room_id]
                self._broadcast_room(room_id, {"t": "pick", "room": name,
                                               "error": f"Couldn't load {found.label}"})
                return
            finally:
                self.scans.unhold(room_id)
            log.info("roomcall: room %s moved to the ready room %s (%s) by %s", room_id, name,
                     vid, peer.id)
            self.picked[room_id] = (name, vid)
            # Whatever scan the room had is over; the picked room is let go like one, once the
            # room has stayed empty (it may have emptied while it loaded).
            self.scans.forget_room(room_id)
            self.scans.scanned(room_id)
            if room_id not in self.rooms:
                self.scans.room_emptied(room_id)
        finally:
            self._picking.discard(room_id)

    # -- one connection -------------------------------------------------------------------------

    async def session(self, ws: WebSocket) -> None:
        """One browser, from handshake to goodbye. Everything after `accept` is wrapped so the
        peer always leaves cleanly — including on cancellation, which is how a dropped
        connection often arrives."""
        room_id = ws.query_params.get("room") or DEFAULT_ROOM
        await ws.accept()
        if not ROOM_ID.fullmatch(room_id):
            await self._refuse(ws, "bad room id: use 1-64 letters, digits, '_' or '-'")
            return
        existing = self.rooms.get(room_id)
        if existing is not None and len(existing.peers) >= MAX_PEERS:
            await self._refuse(ws, f"this room is full ({MAX_PEERS} people)")
            return
        if existing is None and len(self.rooms) >= MAX_ROOMS:
            await self._refuse(ws, SERVER_FULL)
            return

        name = clean_name(ws.query_params.get("name"))
        color = None
        first: dict | None = None
        try:
            first = await asyncio.wait_for(self._next(ws), HELLO_TIMEOUT)
        except asyncio.TimeoutError:
            pass
        except WebSocketDisconnect:
            return
        if first is not None and first["t"] == "hello":
            name = clean_name(first.get("name")) or name
            color = clean_color(first.get("color"))
            first = None
        early = [first] if first is not None else []
        library = await self.library_rooms()     # for the welcome; read before the room exists

        room = self._room(room_id)
        if room is None:
            await self._refuse(ws, SERVER_FULL)
            return
        room.joining += 1
        try:
            reading = await self._until_ready(ws, room, early)
        except WebSocketDisconnect:
            # Gone while the room settled: never added, never ticked for, never broadcast to.
            room.joining -= 1
            self._drop_if_empty(room)
            return
        except Exception:  # noqa: BLE001 — a scene that cannot simulate refuses, never crashes
            log.exception("roomcall: room %s could not start", room_id)
            room.joining -= 1
            if self.rooms.get(room_id) is room and not room.peers:
                del self.rooms[room_id]
            await self._refuse(ws, "this room could not start its physics")
            return
        except BaseException:
            room.joining -= 1
            self._drop_if_empty(room)
            raise
        room.joining -= 1
        if len(room.peers) >= MAX_PEERS:
            if reading is not None:
                reading.cancel()
            self._drop_if_empty(room)
            await self._refuse(ws, f"this room is full ({MAX_PEERS} people)")
            return

        peer_id = self._new_id(room)
        peer = Peer(peer_id, ws, name or "guest", color or PALETTE[int(peer_id, 16) % len(PALETTE)])
        welcome = {"t": "welcome", "id": peer.id, "room": room.id, "name": peer.name,
                   "color": peer.color, "v": room.v,
                   "peers": [p.info() for p in room.peers.values()],
                   "key": peer.key, "avatars": self.avatars.welcome_info(),
                   "scans": self.scans.welcome_info(), "rooms": self.room_items(library),
                   "pick": self.room_pick(room.id)["name"]}
        latest = self.scans.latest(room.id)
        if latest is not None:
            welcome["scan"] = latest       # joined during (or just after) a scan's build
        room.peers[peer.id] = peer
        try:
            peer.sender = asyncio.create_task(self._send_loop(peer))
            peer.push(dumps(welcome))
            if room.pending is not None:
                # Joined during a prefetch window: the room still runs the old version, and is
                # about to switch — fetch the new one too.
                peer.push(dumps(self.scene_message(room.id, room.pending)))
            room.broadcast({"t": "join", "peer": peer.info()}, exclude=peer.id)
            if room.task is None or room.task.done():
                room.task = asyncio.create_task(self._physics(room))
            for message in early:
                self._handle(room, peer, message)
            while True:
                if reading is not None:
                    message, reading = await reading, None
                else:
                    message = await self._next(ws)
                if message is not None:
                    self._handle(room, peer, message)
        except WebSocketDisconnect:
            pass
        finally:
            self._leave(room, peer)

    async def _until_ready(self, ws: WebSocket, room: Room,
                           early: list[dict]) -> asyncio.Task | None:
        """Wait for the room's physics to settle while still reading the client, so one that hangs
        up meanwhile is noticed now (WebSocketDisconnect) — before it is added to the room, and in
        time for `_drop_if_empty` to call off a settle nobody is waiting for. Frames it sends in the
        meantime are kept in order (up to EARLY_FRAMES) for after it joins. Raises whatever the
        settle raised.

        Returns the read still in flight, if any, for the caller to await next: cancelling it
        instead could drop a frame that had already been handed to it."""
        reader: asyncio.Task | None = None
        try:
            while not room.ready.done():
                if reader is None:
                    reader = asyncio.ensure_future(self._next(ws))
                await asyncio.wait((room.ready, reader), return_when=asyncio.FIRST_COMPLETED)
                if reader.done():
                    message = reader.result()  # raises WebSocketDisconnect if the client left
                    reader = None
                    if message is not None and len(early) < EARLY_FRAMES:
                        early.append(message)
            room.ready.result()
        except BaseException:
            if reader is not None:
                reader.cancel()  # not joining after all, so nothing it reads matters
            raise
        return reader

    @staticmethod
    async def _next(ws: WebSocket) -> dict | None:
        """The next client frame, parsed; None for one to ignore. Raises on disconnect."""
        message = await ws.receive()
        if message["type"] == "websocket.disconnect":
            raise WebSocketDisconnect(message.get("code", 1000))
        text = message.get("text")
        return parse_message(text) if isinstance(text, str) else None  # binary: not our protocol

    @staticmethod
    async def _refuse(ws: WebSocket, reason: str) -> None:
        with contextlib.suppress(Exception):
            await ws.send_text(dumps({"t": "error", "msg": reason}))
            await ws.close(code=CLOSE_REFUSED, reason=reason[:120])

    def _leave(self, room: Room, peer: Peer) -> None:
        """Synchronous on purpose: it runs in `finally`, possibly while being cancelled."""
        if room.peers.get(peer.id) is not peer:
            return
        del room.peers[peer.id]
        if peer.sender:
            peer.sender.cancel()
        room.command("release", peer.id)
        room.command("release", hand_owner(peer.id))
        room.broadcast({"t": "leave", "id": peer.id})
        self.avatars.leave(peer)
        self._drop_if_empty(room)

    async def _send_loop(self, peer: Peer) -> None:
        try:
            while True:
                await peer.wake.wait()
                peer.wake.clear()
                if peer.stuck:
                    await peer.ws.close(code=CLOSE_TOO_SLOW, reason="not keeping up")
                    return
                while peer.outbox:
                    await peer.ws.send_text(peer.outbox.popleft())
                if peer.latest_state is not None:
                    text, peer.latest_state = peer.latest_state, None
                    await peer.ws.send_text(text)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 — the socket went away; the receive side cleans up
            log.debug("roomcall: send to %s failed", peer.id, exc_info=True)

    # -- messages -------------------------------------------------------------------------------

    def _handle(self, room: Room, peer: Peer, message: dict) -> None:
        """Apply one client message. Anything malformed is ignored; nothing here may raise into
        the connection loop, so the whole body is guarded as a last resort."""
        try:
            self._dispatch(room, peer, message)
        except Exception:  # noqa: BLE001
            log.debug("roomcall: ignored message from %s", peer.id, exc_info=True)

    def _dispatch(self, room: Room, peer: Peer, message: dict) -> None:
        kind = message["t"]
        self.avatars.seen(peer)
        if kind == "pose":
            p, yaw, pitch = vec3(message.get("p")), finite(message.get("yaw")), \
                finite(message.get("pitch", 0.0))
            if p is not None and yaw is not None and pitch is not None:
                peer.pose = [round(v, 4) for v in (*p, yaw, pitch)]
            # No "j" (the sender stopped tracking) or a bad one: receivers relax the arms.
            peer.joints = clean_joints(message.get("j")) if "j" in message else None
            peer.intent = clean_intent(message.get("ap"))
        elif kind == "face":
            b = message.get("b")
            if isinstance(b, str) and FACE_B64.fullmatch(b):
                peer.face, peer.face_at = b, time.monotonic()
        elif kind == "grab":
            body, point = message.get("body"), vec3(message.get("point"))
            v = message.get("v")
            if v is not None and v != room.v:
                return  # aimed at another version's body ids: they may name another object here
            if isinstance(body, int) and not isinstance(body, bool) and point is not None:
                room.command("grab", peer.id, body, point)
        elif kind == "move":
            target = vec3(message.get("target"))
            if target is not None:
                room.command("move", peer.id, target)
        elif kind == "push":
            # An open hand shoving a body: the hand's velocity at the touched point (MuJoCo frame).
            body, point, vel = message.get("body"), vec3(message.get("point")), vec3(message.get("vel"))
            v = message.get("v")
            if v is not None and v != room.v:
                return
            if isinstance(body, int) and not isinstance(body, bool) and point is not None \
                    and vel is not None:
                room.command("push", peer.id, body, point, vel)
        elif kind == "act":
            self._act(room, peer, message)
        elif kind == "posture":
            self._posture(room, peer, message.get("seated"))
        elif kind == "release":
            room.command("release", peer.id)
        elif kind == "reset":
            room.command("reset")
            room.broadcast({"t": "reset", "by": peer.id})
        elif kind == "media":
            camera, mic = message.get("camera"), message.get("mic")
            if isinstance(camera, bool):
                peer.camera = camera
            if isinstance(mic, bool):
                peer.mic = mic
            room.broadcast({"t": "media", "id": peer.id, "camera": peer.camera, "mic": peer.mic},
                           exclude=peer.id)
        elif kind == "avatar":
            if "claim" in message:
                self.avatars.claim(peer, room.id, message.get("claim"), message.get("key"))
        elif kind == "pick":
            self.pick(room, peer, message.get("room"))
        elif kind == "rtc":
            to = message.get("to")
            target = room.peers.get(to) if isinstance(to, str) else None
            if target is not None and target is not peer and "data" in message:
                target.push(dumps({"t": "rtc", "from": peer.id, "data": message["data"]}))
        # "hello" after joining, and unknown kinds, are ignored: names are fixed at join so every
        # client's peer list stays consistent without a rename message.

    # -- avatar actions (AvatarPilot retargeting, see actions.py and doc/avatar_actions.md) ------

    def _objects(self, room: Room) -> dict:
        sim = room._sim
        if sim is None:
            return {}
        with sim._lock:
            return actions.objects(sim.model, sim.data)

    def _grid(self, room: Room, sim) -> navigation.Grid:
        """The room's walkable grid, rebuilt when a movable body moved 5 cm (call under sim._lock)."""
        movable = list(getattr(sim, "movable", []))
        sig = np.round(sim.data.xpos[movable] / 0.05).astype(np.int32).tobytes() if movable else b"-"
        if room.nav is None or room.nav_sig != sig or room.nav._src[0] is not sim.model:
            room.nav, room.nav_sig = navigation.Grid(sim.model, sim.data), sig
        return room.nav

    def _taken(self, room: Room, peer: Peer) -> set[str]:
        return {p.action["o"] for p in room.peers.values()
                if p is not peer and p.action and p.action.get("k") == "sit" and "o" in p.action}

    @staticmethod
    def _root(peer: Peer, now: float) -> tuple[float, float, float] | None:
        """Where the peer's avatar stands now (MuJoCo floor x, y and yaw): on its action's path,
        else its own tracked place."""
        a = peer.action
        if a and a.get("path"):
            return actions.root_at(a, now - a["_t0"])
        if peer.pose:
            return (peer.pose[0], peer.pose[1], peer.pose[3])
        return None

    def _apply_action(self, room: Room, peer: Peer, req: dict | None, *, auto: bool = False) -> None:
        """Resolve a request on a worker thread (the grid and the objects need the sim's lock),
        then start it."""
        if req is None:
            peer.push(dumps({"t": "act", "ok": False, "why": "I did not understand that"}))
            return
        sim = room._sim
        if sim is None:
            return

        def work():
            now = time.monotonic()
            origin = np.array(peer.pose[:3] if peer.pose else [0.0, 0.0, 1.6])
            people = {p.name: {"id": p.id, "root": list(p.root or self._root(p, now) or (0, 0, 0))}
                      for p in room.peers.values() if p is not peer and (p.root or p.pose)}
            with sim._lock:
                grid = self._grid(room, sim)
                objs = actions.objects(sim.model, sim.data)
                root = self._root(peer, now)
                me = {"root": list(root) if root else [origin[0], origin[1], 0.0], "floor": grid.floor}
                return actions.resolve(req, objs, origin, self._taken(room, peer), grid=grid, people=people,
                                       held=peer.held["o"] if peer.held else None, me=me), grid.floor

        async def run() -> None:
            try:
                a, floor = await asyncio.to_thread(work)
            except Exception:  # noqa: BLE001
                log.exception("roomcall: action %r failed", req)
                a, floor = "something went wrong", 0.0
            if room.peers.get(peer.id) is peer:
                self._start_action(room, peer, a, floor, req, auto)
        asyncio.get_running_loop().create_task(run())

    def _start_action(self, room: Room, peer: Peer, a: dict | str, floor: float, req: dict, auto: bool) -> None:
        if isinstance(a, str):
            peer.push(dumps({"t": "act", "ok": False, "why": a}))
            return
        now = time.monotonic()
        k = a["k"]
        cur = peer.action
        seated = bool(cur and cur.get("k") == "sit" and now - cur["_t0"] > actions.arrive_time(cur))
        if k in ("wave", "point"):              # a gesture: the avatar stays where it is
            peer.gesture = {**a, "_until": now + a.get("dur", 4.0) + 0.5}
        elif k == "swivel":
            if not seated:
                peer.push(dumps({"t": "act", "ok": False, "why": "I am not sitting on a chair"}))
                return
            cur["_swivel"] = {"target": a.get("target"), "y0": math.atan2(cur["f"][1], cur["f"][0])}
        elif k == "stop":
            self._end_action(room, peer, now)
            peer.gesture = None
        else:
            if k == "putdown" and a.get("floor"):          # here, on the floor in front
                r = self._root(peer, now) or (0.0, 0.0, 0.0)
                a.update(p=[round(r[0], 3), round(r[1], 3), round(floor, 3)],
                         f=[round(math.cos(r[2]), 3), round(math.sin(r[2]), 3)],
                         path=[[round(r[0], 3), round(r[1], 3)]] * 2, L=0.0)
            if seated and not (k == "sit" and cur.get("o") == a.get("o")):
                a["pre"] = round(actions.CLIP["stand"], 3)   # stand up first
            a["_t0"], a["_floor"] = now, floor
            peer.action = a
            peer.gesture = None
            peer.auto_seated = auto and k == "sit"
        peer.push(dumps({"t": "act", "ok": True, "what": actions.describe(a), "llm": bool(req.get("llm"))}))

    def _end_action(self, room: Room, peer: Peer, now: float) -> None:
        """A placed action is over (the sender walked away, or said stop): if the way back to the
        sender's own place is blocked, walk it around the furniture (a "follow" action), else
        plain tracking again."""
        a, peer.action = peer.action, None
        if not a or not a.get("path") or not peer.pose or room._sim is None:
            return
        here = actions.root_at(a, now - a["_t0"])
        sim = room._sim
        with sim._lock:
            grid = self._grid(room, sim)
            goal = np.array(peer.pose[:2])
            if not grid.is_free(goal):
                g2 = grid.nearest_free(goal, 1.5)
                goal = g2 if g2 is not None else goal
            if grid.line_free(here[:2], goal) and grid.is_free(peer.pose[:2]):
                return
            path, ok = navigation.plan(grid, here[:2], goal)
        peer.action = {"k": "follow", "n": int(time.time() * 1000) % 2_000_000_000, "o": "",
                       "from": [round(float(v), 3) for v in peer.pose[:3]], "path": path,
                       "L": round(navigation.path_length(path), 3),
                       "p": [path[-1][0], path[-1][1], round(grid.floor, 3)], "f": None,
                       "pre": round(actions.CLIP["stand"], 3) if a.get("k") == "sit" else 0.0,
                       "_t0": now, "_floor": grid.floor}

    def _act(self, room: Room, peer: Peer, message: dict) -> None:
        text = message.get("text")
        if isinstance(text, str) and text.strip():
            names = list(self._objects(room))
            people = [p.name for p in room.peers.values() if p is not peer]

            async def run() -> None:
                req = await asyncio.to_thread(actions.parse, text[:300], names, people)
                if room.peers.get(peer.id) is peer:
                    self._apply_action(room, peer, req)
            asyncio.get_running_loop().create_task(run())
        elif message.get("kind") in actions.KINDS:
            req = {k: message.get(k) for k in ("kind", "target", "near")}
            self._apply_action(room, peer, req)

    def _posture(self, room: Room, peer: Peer, seated) -> None:
        """The sender's own pose tracker says they sat down / stood up: sit their avatar on the
        nearest free chair, or stand it up (only a sit the posture started)."""
        if seated is True and peer.action is None:
            self._apply_action(room, peer, {"kind": "sit", "target": "chair"}, auto=True)
        elif seated is False and peer.action and peer.action.get("k") == "sit":
            peer.auto_seated = False
            self._end_action(room, peer, time.monotonic())

    def _actions_frame(self, room: Room, sim) -> dict:
        """Each peer's action for the state frame, and the server's half of every interaction: a
        held object follows its avatar's hand, a pick grabs at the clip's grasp, a handover moves
        the object between two hands, a door is pulled by its handle, a chair swivels. Ends a
        placed action when the sender walked themselves away; keeps a seat on its chair."""
        now = time.monotonic()
        out: dict = {}
        objs = None
        moves: list = []
        for p in list(room.peers.values()):
            if p.gesture and now > p.gesture["_until"]:
                p.gesture = None
            a = p.action
            if a and p.pose and a.get("k") in actions.PLACED and a.get("k") != "follow" \
                    and math.dist(p.pose[:2], a["from"][:2]) > actions.MOVED_AWAY_M \
                    and not self._busy(p, now):
                self._end_action(room, p, now)
                a = p.action
            p.root = self._root(p, now)
            if a:
                t = now - a["_t0"]
                ta = actions.arrive_time(a)
                k = a.get("k")
                if k == "follow" and t > ta + 0.3:
                    p.action, a = None, None
                elif k == "sit":
                    swivel = a.get("_swivel")
                    if swivel or now - a.get("_seen", 0.0) > 0.5:
                        if objs is None:
                            with sim._lock:
                                objs = actions.objects(sim.model, sim.data)
                        ch = objs.get(a["o"])
                        if ch is None or "seat" not in ch:
                            p.action, a = None, None
                        else:
                            a.update(actions.seat_fields(ch), _seen=now)
                            if swivel:
                                self._swivel(room, a, ch, objs, swivel)
                elif k in ("pickup", "give", "open", "putdown"):
                    self._interact(room, sim, p, a, t, ta, moves)
            if p.held and not (a and a.get("k") in ("give", "putdown") and not a.get("done")) \
                    and not (a and a.get("k") == "pickup" and not a.get("done")):
                self._carry(room, p, now, moves)
            g = {k: v for k, v in p.gesture.items() if not k.startswith("_")} if p.gesture else None
            if a:
                entry = {k: v for k, v in a.items() if not k.startswith("_")}
                entry["t"] = round(now - a["_t0"], 2)
            elif g or p.held:
                entry = {"k": "none"}
            else:
                continue
            if g:
                entry["g"] = g
            if p.held:
                entry["hold"], entry["hb"] = p.held["o"], p.held["ob"]
            out[p.id] = entry
        for owner, target in moves:
            room.command("move", owner, [round(float(v), 4) for v in target])
        return out

    def _busy(self, p: Peer, now: float) -> bool:
        """An interaction under way is not ended by the sender moving (it finishes first)."""
        a = p.action
        if not a or a.get("k") not in ("pickup", "give", "open", "putdown") or a.get("done"):
            return False
        return now - a["_t0"] < actions.arrive_time(a) + 4.0

    def _floor_of(self, room: Room, a: dict | None) -> float:
        if a and "_floor" in a:
            return float(a["_floor"])
        return float(room.nav.floor) if room.nav is not None else 0.0

    def _carry(self, room: Room, p: Peer, now: float, moves: list) -> None:
        """A held object follows its avatar's left hand (from where a handover left it, eased)."""
        if p.root is None:
            return
        target = actions.carry_point(p.root, self._floor_of(room, p.action))
        h = p.held
        if h.get("from") is not None:
            u = min(1.0, (now - h["t"]) / 0.9)
            u = u * u * (3 - 2 * u)
            target = np.array(h["from"]) * (1 - u) + target * u
            if u >= 1:
                h["from"] = None
        moves.append((hand_owner(p.id), target))

    def _swivel(self, room: Room, a: dict, ch: dict, objs: dict, sw: dict) -> None:
        """Turn the chair a seated avatar is on toward what was asked (an object, or 45 degrees
        left / right), 1.2 rad/s, on the sim; the seat (and the avatar on it) follow."""
        f = np.array(ch["front"])
        yaw = math.atan2(f[1], f[0])
        tgt = sw.get("target")
        if tgt in ("left", "right"):
            want = sw["y0"] + (0.8 if tgt == "left" else -0.8)
        else:
            o = actions._pick(objs, tgt, ch["seat"]) if tgt else None
            if o is None:
                a.pop("_swivel", None)
                return
            d = o["c"][:2] - ch["seat"][:2]
            want = math.atan2(d[1], d[0])
        err = actions._ang(want - yaw)
        if abs(err) < 0.03:
            a.pop("_swivel", None)
            return
        step = max(-1.2 * STATE_INTERVAL, min(1.2 * STATE_INTERVAL, err))
        room.command("turn", int(ch["id"]), step, float(ch["seat"][0]), float(ch["seat"][1]))

    def _interact(self, room: Room, sim, p: Peer, a: dict, t: float, ta: float, moves: list) -> None:
        """The physics side of pick up / give / put down / open, on the action's timeline."""
        own = hand_owner(p.id)
        k = a["k"]
        root = p.root
        floor = self._floor_of(room, a)
        if k == "pickup":
            tg = ta + actions.CLIP["grasp"]
            if t >= tg and not a.get("_g"):
                with sim._lock:
                    c = sim.data.xpos[a["ob"]].copy()
                room.command("grab", own, int(a["ob"]), [float(v) for v in c])
                a["_g"], a["_gp"] = True, c
                p.held = {"o": a["o"], "ob": a["ob"], "t": time.monotonic(), "from": None}
            elif a.get("_g") and not a.get("done"):
                u = min(1.0, (t - tg) / max(0.2, actions.CLIP["pick"] - actions.CLIP["grasp"]))
                u = u * u * (3 - 2 * u)
                moves.append((own, np.array(a["_gp"]) * (1 - u) + actions.carry_point(root, floor) * u))
                if t > ta + actions.CLIP["pick"]:
                    a["done"] = True
        elif k == "give":
            to = room.peers.get(a.get("to"))
            if to is None or to.root is None or not p.held:
                a["done"] = True
                return
            mid = (np.array(root[:2]) + np.array(to.root[:2])) / 2
            mid = np.array([mid[0], mid[1], floor + actions.OFFER_H])
            carry = actions.carry_point(root, floor)
            if t < ta:
                moves.append((own, carry))
            elif t < ta + actions.HANDOFF_S:
                u = min(1.0, (t - ta) / actions.OFFER_S)
                u = u * u * (3 - 2 * u)
                moves.append((own, carry * (1 - u) + mid * u))
                to.gesture = {"k": "take", "n": a["n"], "from": p.id, "at": [round(float(v), 3) for v in mid],
                              "dur": 2.5, "_until": time.monotonic() + 0.6}
            elif not a.get("done"):
                room.command("release", own)
                room.command("grab", hand_owner(to.id), int(p.held["ob"]), [float(v) for v in mid])
                to.held = {"o": p.held["o"], "ob": p.held["ob"], "t": time.monotonic(), "from": mid.tolist()}
                p.held = None
                a["done"] = True
        elif k == "putdown":
            if not p.held:
                a["done"] = True
                return
            carry = actions.carry_point(root, floor)
            if a.get("floor"):
                tg = ta + actions.CLIP["grasp"]
                reach = actions.CLIP["pick_reach"]
                f = np.array([math.cos(root[2]), math.sin(root[2])])
                left = np.array([-f[1], f[0]])
                spot = np.array(root[:2]) + f * reach[2] + left * reach[0]
                spot = np.array([spot[0], spot[1], floor + 0.08])
                u0 = ta + 0.25
            else:
                tg = ta + 0.2 + actions.OFFER_S
                spot = np.array(a["at"])
                u0 = ta + 0.2
            if t < u0:
                moves.append((own, carry))
            elif t < tg:
                u = min(1.0, (t - u0) / max(0.2, tg - u0))
                u = u * u * (3 - 2 * u)
                moves.append((own, carry * (1 - u) + spot * u))
            elif not a.get("done"):
                room.command("release", own)
                p.held = None
                a["done"] = True
        elif k == "open":
            tg = ta + actions.REACH_S
            with sim._lock:
                j = int(sim.model.body_jntadr[a["ob"]])
                q = float(sim.data.qpos[sim.model.jnt_qposadr[j]])
            a.setdefault("_q0", q)
            handle = actions.door_handle(a, q - a["_q0"])
            a["h"] = [round(float(v), 3) for v in handle]
            if t >= tg and not a.get("_g") and not a.get("done"):
                room.command("grab", own, int(a["ob"]), [float(v) for v in handle])
                a["_g"], a["_qg"] = True, q
            elif a.get("_g") and not a.get("done"):
                u = min(1.0, (t - tg) / actions.PULL_S)
                u = u * u * (3 - 2 * u)
                target = actions.door_handle(a, a["_qg"] - a["_q0"] + a["sweep"] * u)
                shoulder = np.array([root[0], root[1], floor + 1.35])
                if u >= 0.98 or float(np.linalg.norm(handle - shoulder)) > 0.78:
                    room.command("release", own)
                    a["done"] = True
                else:
                    moves.append((own, target))

    # -- physics --------------------------------------------------------------------------------

    async def _physics(self, room: Room) -> None:
        """Real-time stepping and the 30 Hz state broadcast for one room, until it empties. A
        version swap happens here too, between two ticks (`_swap`)."""
        loop = asyncio.get_running_loop()
        if room.version is None:
            room.version = self.version
        sim = room.sim
        if room._sim is None:
            # From here on the sim lives in `_sim`, which a swap replaces. `ready` holding it as
            # its result would keep the room's FIRST sim — and its version's model, hundreds of
            # MB for a real room — alive for as long as the room is, however many swaps later.
            room._sim, room.ready = sim, loop.create_future()
            room.ready.set_result(None)
        max_steps = max_steps_per_tick(sim.timestep)
        last = loop.time()
        next_state = last
        simulated = elapsed = 0.0  # for the real-time factor
        while room.peers:
            await asyncio.sleep(PHYSICS_INTERVAL)
            now = loop.time()
            if room.pending is not None and self._swap_due(room, now):
                if await self._swap(room):
                    sim = room.sim
                    max_steps = max_steps_per_tick(sim.timestep)
                    simulated = elapsed = 0.0
                # The swap's own time is not owed to the new simulation; and the next tick sends
                # a frame at once, so everyone switches as early as possible.
                last = next_state = loop.time()
                continue
            want_state = now >= next_state
            resets = sim.unstable_resets
            try:
                steps, snapshot = await asyncio.to_thread(_tick, sim, room.take(), now - last,
                                                          want_state, max_steps)
            except Exception:  # noqa: BLE001
                log.exception("roomcall: room %s physics failed; resetting it", room.id)
                await self._reset_after_failure(room)
                steps, snapshot = 0, None
            else:
                if sim.unstable_resets != resets:
                    # The sim put itself back after a blow-up, and everyone's grab went with it:
                    # say so, or each client would keep dragging an object nobody holds.
                    log.warning("roomcall: room %s went unstable; reset it", room.id)
                    room.broadcast({"t": "reset", "by": "server"})
            simulated += steps * sim.timestep
            elapsed += now - last
            if elapsed >= REALTIME_WINDOW:
                room.realtime = simulated / elapsed
                simulated = elapsed = 0.0
            last = now
            if snapshot is None:
                continue
            next_state = max(next_state + STATE_INTERVAL, now)
            frame = {"t": "state", "v": room.v, "time": snapshot.get("time", 0.0),
                     "bodies": snapshot.get("bodies", []), "grabs": snapshot.get("grabs", []),
                     "avatars": {p.id: p.row() for p in room.peers.values() if p.pose}}
            faces = {p.id: p.face for p in room.peers.values()
                     if p.face and time.monotonic() - p.face_at < FACE_HOLD}
            if faces:
                frame["faces"] = faces
            acts = self._actions_frame(room, sim)
            if acts:
                frame["actions"] = acts
            intents = {p.id: p.intent for p in room.peers.values() if p.intent}
            if intents:
                frame["ap"] = intents
            try:
                text = dumps(frame)
            except ValueError:  # non-finite pose: the sim blew up — never broadcast NaN
                log.warning("roomcall: room %s produced a non-finite state; resetting it", room.id)
                await self._reset_after_failure(room)
                continue
            for peer in room.peers.values():
                peer.push_state(text)

    async def _reset_after_failure(self, room: Room) -> None:
        room.take()  # whatever was queued is moot once the room is put back
        with contextlib.suppress(Exception):
            await asyncio.to_thread(room.sim.reset)
        room.broadcast({"t": "reset", "by": "server"})


# ---------------------------------------------------------------------------------------------
# The app
# ---------------------------------------------------------------------------------------------

def _read_small(path: Path, limit: int) -> bytes | None:
    """`path`'s bytes, or None if it is gone or bigger than `limit`."""
    try:
        if path.stat().st_size > limit:
            return None
        return path.read_bytes()
    except OSError:
        return None


def create_app(scene_xml: Path | None = None, *, model: mujoco.MjModel | None = None,
               label: str = "room", web_dir: Path | None = None,
               settle_seconds: float = 1.0, stage: str = "scene", version: str | None = None,
               prebuilt: Path | None = None, watch: Any = None,
               prefetch_seconds: float | None = None,
               avatars: AvatarConfig | None = None,
               scans: ScanConfig | None = None,
               splats: SplatSource | None = None,
               library: RoomLibrary | None = None,
               meetings: MeetingService | None = None) -> FastAPI:
    """The room call app for one scene: its first version's geometry built here, once (or read
    from `prebuilt`, see `read_prebuilt`); rooms made on demand.

    `version` is the first version's id (default: from the scene's content, or the glb's for a
    bare `model`). `watch` is a source of newer versions (`LocalWatch`, `hosted.VolumeWatch`),
    polled for the app's lifetime; each is offered to every room and swapped in after
    `prefetch_seconds` (default `PREFETCH_SECONDS`). `web_dir` exists for tests (a stand-in client) and for working on the
    client from a checkout; `settle_seconds` is passed to every version's `RoomSim`.
    `avatars` says how full bodies are made (default: off — everyone a capsule or hologram).
    `scans` says whether, and how far, a scan sent into a room is built (default: off).
    `splats` is where the photoreal room's splat bundles are (`splats.SplatSource`; default none:
    everyone sees the meshes). `library` is the ready rooms a call room may be moved into
    (`library.RoomLibrary`; default none: the default room only). `meetings` keeps scheduled
    meetings and their reminders' subscriptions (`meetings.MeetingService`; default none: no
    scheduling, its routes are 404).
    """
    if model is None:
        if scene_xml is None:
            raise ValueError("create_app needs a scene_xml or a model")
        model = load_model(Path(scene_xml))
    web = WebAssets.load(Path(web_dir) if web_dir is not None else WEB_DIR)
    if version is None and scene_xml is not None:
        version = version_name(label, scene_digest(Path(scene_xml)))
    first = SceneVersion.build(model, label=label, stage=stage, id=version, prebuilt=prebuilt)
    hub = RoomHub(first, settle_seconds=settle_seconds, watch=watch,
                  prefetch_seconds=PREFETCH_SECONDS if prefetch_seconds is None else prefetch_seconds,
                  avatars=avatars, scans=scans, splats=splats, library=library)

    # No /docs, /redoc or /openapi.json: nothing to document for a browser, and less surface.
    app = FastAPI(title="LiteReality room call", docs_url=None, redoc_url=None,
                  openapi_url=None, lifespan=hub.lifespan)
    app.add_middleware(SecurityHeaders, headers=security_headers(web.script_hashes))
    app.state.roomcall = hub
    app.state.web = web
    app.state.meetings = meetings

    def file_response(name: str, media_type: str) -> Response:
        body = web.asset(name)
        if body is None:
            return JSONResponse({"detail": "Not Found"}, status_code=404)
        return Response(body, media_type=media_type, headers={"Cache-Control": "no-cache"})

    @app.get("/")
    async def index() -> Response:
        hub.ensure_watching()
        # no-store: the CSP hash belongs to this server's copy; a restart may change both.
        return Response(web.index, media_type=HTML, headers={"Cache-Control": "no-store"})

    @app.get("/app.js")
    async def app_js() -> Response:
        return file_response("app.js", JS)

    @app.get("/app.css")
    async def app_css() -> Response:
        return file_response("app.css", CSS)

    @app.get("/body.js")
    async def body_js() -> Response:
        return file_response("body.js", JS)

    @app.get("/pose_worker.js")
    async def pose_worker_js() -> Response:
        return file_response("pose_worker.js", JS)

    @app.get("/face_worker.js")
    async def face_worker_js() -> Response:
        return file_response("face_worker.js", JS)

    @app.get("/hand_worker.js")
    async def hand_worker_js() -> Response:
        return file_response("hand_worker.js", JS)

    @app.get("/pilot.js")
    async def pilot_js() -> Response:
        return file_response("pilot.js", JS)

    @app.get("/motion.js")
    async def motion_js() -> Response:
        return file_response("motion.js", JS)

    @app.get("/motions.json")
    async def motions_json() -> Response:
        return file_response("motions.json", "application/json")

    @app.get("/lamhead.js")
    async def lamhead_js() -> Response:
        return file_response("lamhead.js", JS)

    @app.get("/" + MEETINGS_JS)
    async def meetings_js() -> Response:
        return file_response(MEETINGS_JS, JS)

    @app.get("/" + SERVICE_WORKER)
    async def service_worker() -> Response:
        """The worker that shows a meeting's reminder and opens the room when it is clicked. From
        the root, so its scope is the whole app; revalidated, so a fix reaches every browser."""
        body = web.asset(SERVICE_WORKER)
        if body is None:
            return JSONResponse({"detail": "Not Found"}, status_code=404)
        return Response(body, media_type=JS, headers={"Cache-Control": "no-cache",
                                                      "Service-Worker-Allowed": "/"})

    @app.get("/" + MANIFEST)
    async def manifest() -> Response:
        return file_response(MANIFEST, "application/manifest+json")

    def icon_route(name: str, media_type: str) -> None:
        async def icon() -> Response:
            body = web.asset(name)
            if body is None:
                return JSONResponse({"detail": "Not Found"}, status_code=404)
            return Response(body, media_type=media_type, headers={"Cache-Control": ICON_CACHE})

        app.add_api_route("/" + name, icon, methods=["GET"], name=f"icon {name}")

    for icon_name, icon_type in ICONS.items():
        icon_route(icon_name, icon_type)

    def model_response(name: str, request: Request) -> Response:
        """A vendored model by its fixed name. Every page that uses one fetches it, so a repeat
        visit revalidates against its hash and is not sent again."""
        body = web.asset(name)
        if body is None:
            return JSONResponse({"detail": "Not Found"}, status_code=404)
        etag = f'"{hashlib.sha256(body).hexdigest()[:32]}"'
        headers = {"ETag": etag, "Cache-Control": "no-cache"}
        if request.headers.get("if-none-match") == etag:
            return Response(status_code=304, headers=headers)
        return Response(body, media_type=BINARY, headers=headers)

    @app.get("/" + SEGMENTER_MODEL)
    async def segmenter_model(request: Request) -> Response:
        """The hologram's segmentation model."""
        return model_response(SEGMENTER_MODEL, request)

    @app.get("/" + POSE_MODEL)
    async def pose_model(request: Request) -> Response:
        """The pose tracker's model (full-body people: the sender's arms and head)."""
        return model_response(POSE_MODEL, request)

    @app.get("/" + FACE_MODEL)
    async def face_model(request: Request) -> Response:
        """The face tracker's model (realistic heads: the sender's expressions)."""
        return model_response(FACE_MODEL, request)

    @app.get("/" + HAND_MODEL)
    async def hand_model(request: Request) -> Response:
        """The hand tracker's model (hands-free grabbing and pushing)."""
        return model_response(HAND_MODEL, request)

    def avatar_error(status: int, message: str, retry: int | None = None) -> Response:
        body: dict = {"error": message}
        headers = {"Cache-Control": "no-store"}
        if retry is not None:
            body["retry"] = retry
            headers["Retry-After"] = str(retry)
        return JSONResponse(body, status_code=status, headers=headers)

    @app.post("/avatar")
    async def avatar_upload(request: Request) -> Response:
        """A person's photos (a turnaround from the camera, or uploads) -> their body, built in
        the background; everyone in their room hears "building" now and "ready" when it is.
        Who is asking comes in headers (`bodies.ROOM_HEADER`, `PEER_HEADER`, `KEY_HEADER`), so
        a stranger, or someone over a limit, is refused before the body is read at all; the
        body is then read with a cap, into one buffer, so an oversized upload is refused before
        it is in memory."""
        service = hub.avatars
        if not service.enabled:
            return avatar_error(503, "full bodies are off on this server")
        limit = bodies.MAX_UPLOAD_BYTES
        length = request.headers.get("content-length")
        if length is not None:
            try:
                declared = int(length)
            except ValueError:
                return avatar_error(400, "bad Content-Length")
            if declared > limit:
                return avatar_error(413, "the upload is too big")

        async def read() -> bytearray:
            body = bytearray()
            async for chunk in request.stream():
                body += chunk
                if len(body) > limit:
                    raise AvatarRequestError(413, "the upload is too big")
            return body

        headers = request.headers
        try:
            result = await service.upload(
                read, room=headers.get(bodies.ROOM_HEADER), peer=headers.get(bodies.PEER_HEADER),
                key=headers.get(bodies.KEY_HEADER),
                client=request.client.host if request.client else None)
        except AvatarRequestError as exc:
            return avatar_error(exc.status, exc.message, exc.retry_after)
        return JSONResponse(result, status_code=202, headers={"Cache-Control": "no-store"})

    @app.get("/avatars/{name}")
    async def avatar_file(name: str) -> Response:
        """A ready body (LRAV, `avatar_format`). Its name is its id, so it never changes."""
        data = hub.avatars.avatar_bytes(name)
        if data is None:
            return JSONResponse({"detail": "Not Found"}, status_code=404,
                                headers={"Cache-Control": "no-store"})
        return Response(data, media_type=BINARY,
                        headers={"Cache-Control": AVATAR_CACHE, "ETag": f'"{name[:-4]}"'})

    def scan_error(status: int, message: str, retry: int | None = None) -> Response:
        body: dict = {"detail": message}
        headers = {"Cache-Control": "no-store"}
        if retry is not None:
            body["retry"] = retry
            headers["Retry-After"] = str(retry)
        return JSONResponse(body, status_code=status, headers=headers)

    @app.post("/scan")
    async def scan_upload(request: Request) -> Response:
        """A scan sent into the caller's room (a zip of the scan's folder, or a room.usdz, as
        the body) -> 202 {"job": id}; the room is built in the background and everyone in it
        hears how it goes ({"t": "scan"}). Who is asking comes in headers (`scans.ROOM_HEADER`,
        `PEER_HEADER`, `KEY_HEADER`), so a stranger or someone over a limit is refused before the
        body is read; the body then goes to disk with a hard cap (`ScanService.upload`)."""
        headers = request.headers
        try:
            result = await hub.scans.upload(
                request.stream, room=headers.get(scanning.ROOM_HEADER),
                peer=headers.get(scanning.PEER_HEADER), key=headers.get(scanning.KEY_HEADER),
                client=request.client.host if request.client else None,
                content_type=headers.get("content-type"),
                length=headers.get("content-length"))
        except ScanRequestError as exc:
            return scan_error(exc.status, exc.message, exc.retry_after)
        return JSONResponse(result, status_code=202, headers={"Cache-Control": "no-store"})

    @app.get("/scan/{job}")
    async def scan_status(job: str) -> Response:
        """How a scan's build is going: {"job", "status", "stage", "progress", "detail"}."""
        found = hub.scans.status(job)
        if found is None:
            return scan_error(404, "no such scan (it ended a while ago, or the server restarted)")
        return JSONResponse(found, headers={"Cache-Control": "no-store"})

    @app.get("/scene.json")
    async def scene_manifest(request: Request) -> Response:
        """The live version's manifest, or with ?v= that version's (404 once nothing needs it)."""
        hub.ensure_watching()
        vid = request.query_params.get("v")
        found = hub.version if vid is None else hub.versions.get(vid)
        if found is None:
            return JSONResponse({"detail": "no such version", "live": hub.version.id},
                                status_code=404, headers={"Cache-Control": "no-store"})
        body = found.scene_json
        if hub.splats is not None:
            view = await asyncio.to_thread(hub.splats.view, hub.splat_name(found))
            if view is not None:
                body = spawn_at(found.scene_json, view["pos"])
        return Response(body, media_type="application/json",
                        headers={"Cache-Control": "no-cache"})

    @app.get("/scene.glb")
    async def scene_glb(request: Request) -> Response:
        """?h=<hash> (what every manifest names): that glb, cacheable forever. Without it the live
        version's, revalidated rather than cached: another scene can come up on the same port."""
        hub.ensure_watching()
        wanted = request.query_params.get("h")
        if wanted is not None:
            found = hub.glb_version(wanted)
            if found is None:
                return JSONResponse({"detail": "no such scene"}, status_code=404,
                                    headers={"Cache-Control": "no-store"})
            return Response(found.glb, media_type="model/gltf-binary",
                            headers={"Cache-Control": IMMUTABLE, "ETag": f'"{found.glb_hash}"'})
        live = hub.version
        etag = f'"{live.glb_hash}"'
        headers = {"ETag": etag, "Cache-Control": "no-cache"}
        if request.headers.get("if-none-match") == etag:
            return Response(status_code=304, headers=headers)
        return Response(live.glb, media_type="model/gltf-binary", headers=headers)

    @app.get("/splat.json")
    async def splat_manifest(request: Request) -> Response:
        """The photoreal room for ?v=<version> (default the live one): {"room": url,
        "bodies": {name: url}, "stage", "step", "created"}, or 404 when it has none."""
        hub.ensure_watching()
        vid = request.query_params.get("v")
        version = hub.version if vid is None else hub.versions.get(vid)
        if version is None:
            version = next((v for v in hub.room_versions.values() if v.id == vid), None)
        name = hub.splat_name(version) if version is not None else None
        found = None
        if hub.splats is not None and version is not None:
            found = await asyncio.to_thread(hub.splats.public, name, name or SPLAT_NO_NAME)
        if found is None:
            return JSONResponse({"detail": "no splats for this room"}, status_code=404,
                                headers={"Cache-Control": "no-store"})
        return JSONResponse(found, headers={"Cache-Control": "no-cache"})

    @app.get("/splat/{name}/{file}")
    async def splat_file(name: str, file: str) -> Response:
        """One SPZ file of a bundle. Files are named by their content: cached forever."""
        data = None
        if hub.splats is not None and SPLAT_NAME.match(name):
            data = await asyncio.to_thread(hub.splats.file,
                                           None if name == SPLAT_NO_NAME else name, file)
        if data is None:
            return JSONResponse({"detail": "Not Found"}, status_code=404,
                                headers={"Cache-Control": "no-store"})
        return Response(data, media_type=BINARY, headers={"Cache-Control": IMMUTABLE})

    @app.get("/rooms.json")
    async def rooms_json(request: Request) -> Response:
        """The rooms a call room may be moved into (the default first) and, for ?room=<id>, what
        it shows now and how many people are in it: {"rooms": [{name, label, thumb, default}],
        "room": {name, label, peers}}. An empty or unknown room is on the default room."""
        hub.ensure_watching()
        room_id = request.query_params.get("room") or DEFAULT_ROOM
        if not ROOM_ID.fullmatch(room_id):
            return JSONResponse({"detail": "bad room id"}, status_code=400,
                                headers={"Cache-Control": "no-store"})
        items = hub.room_items(await hub.library_rooms())
        room = hub.rooms.get(room_id)
        shown = {**hub.room_pick(room_id), "peers": len(room.peers) if room is not None else 0}
        return JSONResponse({"rooms": items, "room": shown}, headers={"Cache-Control": "no-store"})

    @app.get("/rooms/{name}/thumb.jpg")
    async def room_thumb(name: str) -> Response:
        """A ready room's thumbnail, for the picker's tiles."""
        data = None
        if hub.library is not None and LIBRARY_NAME.fullmatch(name):
            found = await asyncio.to_thread(hub.library.get, name)
            if found is not None and found.thumb is not None:
                data = await asyncio.to_thread(_read_small, found.thumb, MAX_THUMB_BYTES)
        if data is None:
            return JSONResponse({"detail": "Not Found"}, status_code=404,
                                headers={"Cache-Control": "no-store"})
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": THUMB_CACHE})

    # -- scheduled meetings (`meetings`): none of these exist without a MeetingService ----------

    def meeting_error(status: int, message: str, retry: int | None = None) -> Response:
        body: dict = {"detail": message}
        headers = {"Cache-Control": "no-store"}
        if retry is not None:
            body["retry"] = retry
            headers["Retry-After"] = str(retry)
        return JSONResponse(body, status_code=status, headers=headers)

    def not_found() -> Response:
        return meeting_error(404, "Not Found")

    async def read_json(request: Request) -> Any:
        """A small JSON body, read with a cap (an oversized one is refused before it is in
        memory, a declared one before it is read at all)."""
        length = request.headers.get("content-length")
        if length is not None:
            try:
                declared = int(length)
            except ValueError:
                raise MeetingError(400, "bad Content-Length") from None
            if declared > MEETING_MAX_BODY:
                raise MeetingError(413, "the request is too big")
        body = bytearray()
        async for chunk in request.stream():
            body += chunk
            if len(body) > MEETING_MAX_BODY:
                raise MeetingError(413, "the request is too big")
        try:
            return json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError, RecursionError):
            raise MeetingError(400, "send JSON") from None

    def client_of(request: Request) -> str | None:
        return request.client.host if request.client else None

    def public_base(request: Request) -> str:
        """This app's address as the person sees it (for the calendar file's link). Hosted on
        Modal it is always https; elsewhere a proxy's X-Forwarded-Proto says, else the request."""
        host = request.headers.get("host") or request.url.netloc
        if not re.fullmatch(r"[A-Za-z0-9.-]{1,253}(:\d{1,5})?|\[[0-9A-Fa-f:.]{2,45}\](:\d{1,5})?",
                            host or ""):
            host = "localhost"
        proto = (request.headers.get("x-forwarded-proto") or request.url.scheme).split(",")[0]
        proto = proto.strip().lower()
        if host.split(":")[0].endswith(".modal.run") or proto not in ("http", "https"):
            proto = "https"
        return f"{proto}://{host}"

    @app.get("/meetings.json")
    async def meetings_info() -> Response:
        """Whether this server schedules meetings, and the key browsers subscribe to their
        reminders with (null until the reminders cron has published it)."""
        if meetings is None:
            return not_found()
        key = await asyncio.to_thread(meetings.push_key)
        return JSONResponse({"enabled": True, "push": key}, headers={"Cache-Control": "no-store"})

    @app.get("/push/key")
    async def push_key() -> Response:
        """The VAPID public key (`applicationServerKey`), or 404 while reminders are not set up."""
        key = await asyncio.to_thread(meetings.push_key) if meetings is not None else None
        if key is None:
            return meeting_error(404, "reminders are not set up on this server")
        return JSONResponse({"key": key}, headers={"Cache-Control": "no-store"})

    @app.post("/meetings")
    async def meeting_create(request: Request) -> Response:
        """{title, start (ISO 8601 with its offset), room, minutes?, pick?} -> 201 the meeting,
        with its link (m/<id>) and, for whoever made it only, its cancel `token`. Limited per
        client address, and capped (`meetings.MeetingStore`)."""
        if meetings is None:
            return not_found()
        try:
            body = await read_json(request)
            picks = {room.name: room.label for room in await hub.library_rooms()}
            meeting, token = await asyncio.to_thread(meetings.create, body,
                                                     client=client_of(request), picks=picks)
        except MeetingError as exc:
            return meeting_error(exc.status, exc.message, exc.retry_after)
        return JSONResponse({**meeting.public(), "token": token}, status_code=201,
                            headers={"Cache-Control": "no-store"})

    @app.get("/meetings/{name}")
    async def meeting_json(name: str) -> Response:
        """GET /meetings/<id>.json: the meeting, for its card."""
        mid = name[:-5] if name.endswith(".json") else ""
        found = None
        if meetings is not None and MEETING_ID.match(mid):
            found = await asyncio.to_thread(meetings.get, mid)
        if found is None:
            return meeting_error(404, "no such meeting (it may have ended a while ago)")
        return JSONResponse(found.public(), headers={"Cache-Control": "no-store"})

    async def subscription_change(mid: str, request: Request, change) -> Response:
        if meetings is None or not MEETING_ID.match(mid):
            return not_found()
        try:
            body = await read_json(request)
            await asyncio.to_thread(change, mid, body, client=client_of(request))
        except MeetingError as exc:
            return meeting_error(exc.status, exc.message, exc.retry_after)
        return Response(status_code=204, headers={"Cache-Control": "no-store"})

    @app.post("/meetings/{mid}/subscribe")
    async def meeting_subscribe(mid: str, request: Request) -> Response:
        """A browser's push subscription (`PushSubscription.toJSON()`) for this meeting's reminder."""
        return await subscription_change(mid, request, meetings and meetings.subscribe)

    @app.post("/meetings/{mid}/unsubscribe")
    async def meeting_unsubscribe(mid: str, request: Request) -> Response:
        """{"endpoint"}: no reminder for this browser after all."""
        return await subscription_change(mid, request, meetings and meetings.unsubscribe)

    @app.post("/meetings/{mid}/cancel")
    async def meeting_cancel(mid: str, request: Request) -> Response:
        """{"token"} (the one the create answer gave): the meeting is removed, with its reminders."""
        return await subscription_change(mid, request, meetings and meetings.cancel)

    @app.get("/m/{name}")
    async def meeting_page(name: str, request: Request) -> Response:
        """/m/<id>: the meeting's link -> the room call in its call room with the meeting's card
        (a redirect, so the page and its relative URLs are the one at the root). /m/<id>.ics:
        the meeting as a calendar file with a 15-minute alarm."""
        calendar = name.endswith(".ics")
        mid = name[:-4] if calendar else name
        found = None
        if meetings is not None and MEETING_ID.match(mid):
            found = await asyncio.to_thread(meetings.get, mid)
        if found is None:
            return meeting_error(404, "no such meeting (it may have ended a while ago)")
        if calendar:
            link = f"{public_base(request)}/m/{found.id}"
            return Response(meeting_ics(found, link), media_type="text/calendar; charset=utf-8",
                            headers={"Cache-Control": "no-store",
                                     "Content-Disposition": 'attachment; filename="room-call.ics"'})
        return Response(status_code=302, headers={"Location": "../" + found.join_query(),
                                                  "Cache-Control": "no-store"})

    @app.get("/healthz")
    async def healthz() -> Response:
        hub.ensure_watching()
        return JSONResponse({"ok": True, "label": hub.version.label, **hub.stats(),
                             **hub.status(), "avatars": hub.avatars.stats(),
                             "scans": hub.scans.stats(),
                             "library": len(await hub.library_rooms())},
                            headers={"Cache-Control": "no-store"})

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket) -> None:
        hub.ensure_watching()
        await hub.session(ws)

    return app


# ---------------------------------------------------------------------------------------------
# Running it
# ---------------------------------------------------------------------------------------------

def freeze_startup_objects() -> None:
    """Exempt everything alive now — modules, classes, the first version — from future garbage
    collections. A full collection walks every tracked object while holding the GIL: ~40 ms for the
    ~120k objects FastAPI, trimesh and MuJoCo leave behind, often enough (loading a version
    allocates a lot) to stall the event loop that carries everyone's frames. Frozen, a full
    collection only walks what was made since. Called once a process's app is built."""
    gc.collect()
    gc.freeze()


def resolve_scene(path: Path | str) -> Path:
    """A scene.xml, or a folder holding one of `SCENE_CANDIDATES` (the first found)."""
    candidate = Path(path).expanduser()
    if candidate.is_file():
        return candidate
    if candidate.is_dir():
        for name in SCENE_CANDIDATES:
            if (candidate / name).is_file():
                return candidate / name
        raise ValueError(f"no scene in {candidate}: looked for {', '.join(SCENE_CANDIDATES)} — "
                         "export one with `litereality stage simulate <run> --from-seed`")
    raise ValueError(f"no such scene: {candidate}")


def scene_label(scene: Path) -> str:
    """run/tea_room/mujoco_seed/scene.xml -> "tea_room": the room, not the exporter's folder."""
    for folder in [scene.parent, *scene.parent.parents]:
        if folder.name and folder.name not in _EXPORT_DIRS:
            return folder.name
    return "room"


def bind_socket(host: str, port: int) -> socket.socket:
    """The first free port at or above `port`, like the other viewers (`room_ops.serve.bind`):
    an older server still being up is no reason to refuse to start."""
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    for candidate in range(port, port + PORT_TRIES):
        sock = socket.socket(family, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, candidate))
        except OSError as exc:
            sock.close()
            if exc.errno != errno.EADDRINUSE:
                raise
            continue
        return sock
    raise SystemExit(f"no free port in {port}-{port + PORT_TRIES - 1} on {host}")


def _open_when_up(server, url: str) -> None:
    deadline = time.monotonic() + 30
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.05)
    with contextlib.suppress(Exception):  # headless or no handler; the url is printed either way
        webbrowser.open(url)


def serve(scene_xml: Path | None, *, host: str = "127.0.0.1", port: int = DEFAULT_PORT,
          label: str | None = None, demo: bool = False, open_browser: bool = True,
          watch: bool = False, stage: str | None = None, avatars: str = "standin",
          modal_env: str | None = None, uploads: str = "quick", fake_objects: bool = False,
          articulated: bool = False, splat: Path | None = None) -> int:
    """Serve one scene (or the demo room, with `demo` or no scene) until interrupted. With
    `watch`, every change to the scene's files is a new version, swapped into the rooms live.
    `avatars` is how full bodies are made: "standin" here, "modal" on the GPU function in the
    Modal environment `modal_env` (the stand-in when that fails), "off" not at all. `uploads` is
    what a scan sent into a room becomes: "off", "quick" (its quick room), "realistic" (then
    TRELLIS objects too — the stand-in boxes with `fake_objects`; Infinigen's openable furniture
    as well with `articulated`). `splat` is a splat bundle folder (`splats`): the photoreal room."""
    import uvicorn

    with tempfile.TemporaryDirectory(prefix="roomcall-demo-") as scratch:
        if demo or scene_xml is None:
            from litereality_agent.room_ops.roomcall.demo import write_demo_scene

            scene = write_demo_scene(Path(scratch))
            label = label or "demo room"
            watched = scene
            stage = stage or "demo"
        else:
            scene = resolve_scene(scene_xml)
            label = label or scene_label(scene)
            watched = Path(scene_xml).expanduser()
        # Both looked at before the first build, so a change made while it compiles is not
        # missed: the watcher sees the files move on from what was hashed, and the id it computes
        # then differs from this version's (an id hashed after the compile would already be the
        # changed files', and the change would pass for the version being served).
        watcher = LocalWatch(watched, label=label, stage=stage) if watch else None
        version = version_name(label, scene_digest(scene))
        print(f"room call  building {label} from {scene} …")
        model = load_model(scene)
        app = create_app(scene, model=model, label=label, stage=stage or scene_stage(scene),
                         version=version, watch=watcher,
                         avatars=AvatarConfig(mode=avatars, environment=modal_env or "main"),
                         scans=ScanConfig(mode=uploads, fake=fake_objects,
                                          articulated=articulated,
                                          splats_root=Path(scratch) / "splats"
                                          if uploads != "off" else None),
                         splats=SplatSource.chain(
                             # The served room's only: a room scanned during the call has its own.
                             SplatSource.fixed(Path(splat), name=splat_room_name(version))
                             if splat else None,
                             SplatSource.per_room(Path(scratch) / "splats", poll_seconds=2.0)
                             if uploads != "off" else None))
        if splat:
            print(f"room call  photoreal room from {splat} (new snapshots swap in live)")
        sock = bind_socket(host, port)
        shown = "localhost" if host in {"0.0.0.0", "::", ""} else host
        url = f"http://{shown}:{sock.getsockname()[1]}/"
        config = uvicorn.Config(app, log_level="warning", ws_max_size=WS_MAX_SIZE,
                                ws_ping_interval=WS_PING_INTERVAL,
                                ws_ping_timeout=WS_PING_TIMEOUT)
        server = uvicorn.Server(config)
        print(f"room call  {url}?room={DEFAULT_ROOM}")
        print(f"  scene  {scene}  ({len(movable_body_ids(model))} movable bodies)  ·  "
              f"up to {MAX_PEERS} people per room")
        print(f"  share  expose it over https (e.g. `cloudflared tunnel --url {url.rstrip('/')}`) "
              "and paste the link in the Zoom/Meet/Teams chat · ctrl-c to stop")
        print(f"  bodies {_BODIES[avatars]}")
        print(f"  scans  {_SCANS[uploads]}"
              + (" (stand-in objects: --fake-objects)" if fake_objects and uploads == "realistic"
                 else ""))
        if watcher is not None:
            print(f"  watch  {watched}: a change to the scene is swapped in live, nobody leaves "
                  f"(version {app.state.roomcall.version.id})")
        if open_browser:
            threading.Thread(target=_open_when_up, args=(server, url), daemon=True).start()
        freeze_startup_objects()
        # uvicorn shuts down on SIGTERM and then re-raises it to whatever handler was installed
        # before it ran. Left at the default, that kills the process on the spot — before this
        # `with` can delete the demo room's scratch folder, so every `kill` left one in /tmp.
        # Turning it into SystemExit lets the shutdown finish here like ctrl-c does.
        on_main = threading.current_thread() is threading.main_thread()
        previous = signal.signal(signal.SIGTERM, _exit_quietly) if on_main else None
        try:
            server.run(sockets=[sock])
        except (KeyboardInterrupt, SystemExit):
            pass
        finally:
            sock.close()
            if on_main:
                signal.signal(signal.SIGTERM, previous)
    print("stopped")
    return 0


_SCANS = {
    "off": "off: nobody can send a scan into a room",
    "quick": "Add room in the page sends a scan into that room: its quick room in seconds "
             "(--uploads realistic for TRELLIS objects too)",
    "realistic": "Add room in the page sends a scan into that room: its quick room in seconds, "
                 "then realistic objects from TRELLIS on Modal, swapped in as they land",
}


def _exit_quietly(_signum, _frame) -> None:
    raise SystemExit(0)


_BODIES = {
    "off": "off: everyone is a capsule, or their hologram",
    "standin": "full bodies from each person's photos, as simple stand-ins (--avatars modal for "
               "photoreal ones on your Modal GPU)",
    "modal": "photoreal full bodies with LHM++ on Modal (litereality-avatar); the stand-in "
             "whenever that fails",
}


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="python -m litereality_agent.room_ops.roomcall",
                                     description="a shared physics room for a video call")
    add_arguments(parser)
    args = parser.parse_args(argv)
    return run(args)


def default_uploads(args, *, modal: bool = False) -> str:
    """What a scan sent into a room becomes when `--uploads` is not given: realistic objects
    where they can be made — Modal credentials configured (`modal`, from `litereality roomcall`),
    or the stand-in generator (`--fake-objects`) — else the quick room."""
    return "realistic" if modal or getattr(args, "fake_objects", False) else "quick"


def run(args, *, modal_env: str | None = None) -> int:
    """Run from parsed `add_arguments` arguments — shared by `litereality roomcall` and
    `python -m litereality_agent.room_ops.roomcall` so the two can never drift apart."""
    try:
        return serve(Path(args.scene) if args.scene else None, host=args.host, port=args.port,
                     label=args.label, demo=args.demo, open_browser=args.open_browser,
                     watch=getattr(args, "watch", False), stage=getattr(args, "stage", None),
                     avatars=getattr(args, "avatars", "standin"),
                     modal_env=modal_env or getattr(args, "modal_env", None),
                     uploads=getattr(args, "uploads", None) or default_uploads(args),
                     fake_objects=bool(getattr(args, "fake_objects", False)),
                     articulated=getattr(args, "articulated", None) is True,
                     splat=Path(args.splat).expanduser() if getattr(args, "splat", None) else None)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
