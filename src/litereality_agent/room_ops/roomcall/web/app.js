/* Room call client: one shared MuJoCo room in the browser, for the people on a video call.

   The server owns the physics. This page only draws what it is told (the "state" stream), says
   where you are ("pose") and what you are holding ("grab" / "move" / "release"), and relays
   WebRTC signalling so webcams can ride on the avatars peer to peer. Everything on the wire is in
   MuJoCo WORLD coordinates (Z-up, metres); the conversion to three.js (Y-up) happens in exactly
   two places — the `world` group's rotation for the room itself, and mjToThree / threeToMj for
   the camera, avatars and pointer rays.

   With the camera on, each person is sent as a hologram: cut out of their background on their own
   device and stood life-size in the room (see "hologram", sender, and `holoMaterial`, receiver).

   Full bodies: a person can give the room a turnaround of themselves (or photos) once; the server
   builds a 3D Gaussian-splat body from it, and every browser draws it with Spark, posed live —
   arms and head from the sender's own pose tracker ("j" on the pose message), legs walking
   procedurally, their live face on top (see "bodies" and "making my body"; the maths is in
   body.js).

   CSP: the page's only inline script is the import map; there are no inline handlers or style
   attributes, so every listener is attached here and styling goes through classes or CSSOM. */

import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { acceleratedRaycast, computeBoundsTree, disposeBoundsTree } from 'three-mesh-bvh';
import {
  parseAvatar, headMask, poseSkeleton, UpperBodySolver, packJoints, unpackJoints, Gait, SENT,
  relaxedUpperBody, assembleLocal, qSlerp, qRot, qMul, smoothstep, QI,
} from './body.js';
import { Pilot, cleanAction, intents as pilotIntents, m2t } from './pilot.js';
import { loadMotions } from './motion.js';
// Motion capture for every body (motion.js; web/motions.json from scripts/roomcall/bake_motions.py).
let motions = null;
loadMotions('motions.json').then((m) => { motions = m; }).catch((err) => console.info('motion capture not loaded; procedural gait', err?.message || err));
import { createMeetings } from './meetings.js';
import { ARKIT, parseLamh, makeLamMesh, deformLam, arkitFromMediapipe, encodeFace, decodeFace } from './lamhead.js';

// Picking walks a BVH instead of every triangle: a scanned room's merged static shell is up to a
// million triangles and its bounds contain the camera, so a plain raycast tests all of them on
// every click (~90 ms). Meshes without a bounds tree (avatars) fall back to the stock raycast.
THREE.BufferGeometry.prototype.computeBoundsTree = computeBoundsTree;
THREE.BufferGeometry.prototype.disposeBoundsTree = disposeBoundsTree;
THREE.Mesh.prototype.raycast = acceleratedRaycast;

/* ------------------------------------------------------------------ tuning */
const ROOM_RE = /^[A-Za-z0-9_-]{1,64}$/;
const PERSON_HEIGHT = 1.75;                         // everyone's standing height, metres
const EYE = PERSON_HEIGHT - 0.11;                  // eye height over floor_z, metres
const WALK = 1.4, HURRY = 2.8, TURN = 1.9;         // m/s, m/s, rad/s
const LOOK_MOUSE = 0.0042, LOOK_TOUCH = 0.0055;    // rad per pixel
const PITCH_LIMIT = 1.35;
const POSE_HZ = 15, MOVE_HZ = 30;
const HOLD_MIN = 0.3, HOLD_MAX = 6;
const BODY_SMOOTH = 20, AVATAR_SMOOTH = 12;        // 1/s for the exponential smoothing
const HOLD_MS = 350, TAP_SLOP = 10;                // touch press-and-hold to grab
const FACE_H = 0.4, LABEL_Y = 0.36;                // webcam plane height at <= 1.5 m, name tag over the eye
// The hologram. MediaPipe's runtime comes from jsDelivr at an exact version (like three.js), its
// model from our own server. 0.10.35, not 1.x: from 1.0 the runtime also posts usage metrics to
// Google (odml.pa.googleapis.com; see its README's privacy notice), which this page neither wants
// nor asks people's consent for, and which the CSP would block anyway. Every frame sent is
// colour | mask, HOLO_W x HOLO_H per half: 8:3, which no webcam is (they are 9:16 to 16:9), so
// anything HOLO_PACKED wide or wider is a cut-out.
const MP_BASE = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35';
const SEG_MODEL = 'selfie_segmenter.tflite';
const HOLO_W = 320, HOLO_H = 240, HOLO_PACKED = 2.3;
const HOLO_KBPS = 800;                             // per peer; half the frame is flat grey
const HOLO_STALE_MS = 140;                         // a mask older than ~2 camera frames no longer fits
const HOLO_IDLE_MS = 400;                          // how often to look for someone while nobody is in frame
const HEAD_M = 0.23, EYES_IN_HEAD = 0.45, HIP_FROM_CROWN = 0.47 * PERSON_HEIGHT;          // crown to chin, and the eyes' depth into that
const HAND_SIDE = 0.2, HAND_DROP = 0.45;           // where a grab line starts: their right hand
// A laptop webcam's usual framing (fractions of the image), until the sender measures its own:
// head top 15 % down, head 35 % of the height, centred. Life-size, that puts the image top
// ~0.2 m above the eyes.
const HOLO_FRAMING = { top: 0.15, head: 0.35, cx: 0.5 };
// Full bodies. Spark (MIT, @sparkjsdev/spark in the import map) draws them; it is imported only
// when the first body is about to load, so a browser it cannot run in loses nothing else. Each
// body file is pre-shuffled, so its first n splats are a uniform subsample: the level of detail.
const BODY_SPLATS = { desktop: 120000, lowMemory: 40000, software: 2500 };
const BODY_FADE_S = 0.4, BODY_RETRY_MS = 5000, UPPER_SMOOTH = 12;
const LABEL_OVER_HEAD = 0.25;                      // name tag over a body's Head joint
const FACE_PUSH = 0.04;                            // the live face on a body: toward you
const FACE_TAU = 0.15;                             // s: the live face eases in and out
const WALK_RADIUS = 1.0;                           // m from a capture spot, in the photoreal room
const ZONE_EASE = 5;                               // 1/s: someone far outside the zone glides in
const FACE_SHOW_DEG = 70, FACE_HIDE_DEG = 95;     // head turned further from you: the splat head
const POSE_MODEL = '/pose_landmarker_lite.task';
const POSE_TRACK_HZ = 15, POSE_STALE_MS = 500, POSE_LOST_MS = 1000, POSE_INIT_MS = 30000;
// A sender's tracker can fall behind (a busy laptop runs it next to the hologram's segmenter), and
// then its rows come without "j" between two results: their arms stay as they were for this long
// rather than dropping to relaxed and back up about once a second.
const JOINTS_HOLD_MS = POSE_LOST_MS;
const CAPTURE = { frames: 8, everyMs: 450, count: 3, quality: 0.88, photoMax: 1600, maxFiles: 8 };
const AVATAR_URL = /^\/avatars\/a[0-9a-f]{16}\.bin$/;
// Realistic heads (lamhead.js): a LAM Gaussian head built from the same photo as the body, driven
// by the sender's MediaPipe FaceLandmarker (52 blendshapes over the data channel). The old live
// video face stays as the fallback, and as a choice ("Video face").
const HEAD_URL = /^\/avatars\/a[0-9a-f]{16}\.lamh$/;
const FACE_MODEL = '/face_landmarker.task';
const HAND_MODEL = '/hand_landmarker.task';
const FACE_TRACK_HZ = 30, FACE_SEND_HZ = 30, FACE_W = 480, FACE_STALE_MS = 1000, FACE_EASE_S = 0.04;
const STATE_DEAD_MS = 5000, MAX_ICE_RESTARTS = 3;
const STUN = [{ urls: 'stun:stun.l.google.com:19302' }];
const ZOOM_SDK = 'https://appssdk.zoom.us/sdk.min.js';
const COLORS = ['#2f6fde', '#e0573e', '#1f9d5c', '#c2410c', '#8b5cf6', '#db2777', '#0891b2', '#ca8a04'];
const VIDEO = { width: { ideal: 320 }, height: { ideal: 240 }, frameRate: { ideal: 15, max: 24 }, facingMode: 'user' };
const AUDIO = { echoCancellation: true, noiseSuppression: true, autoGainControl: true };
const IS_TOUCH = matchMedia('(pointer: coarse)').matches || 'ontouchstart' in window;

/* ------------------------------------------------------------------ small helpers */
const $ = (id) => document.getElementById(id);
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const r3 = (v) => Math.round(v * 1000) / 1000;
const finite = (a) => Array.isArray(a) && a.every(Number.isFinite);
const smooth = (rate, dt) => 1 - Math.exp(-dt * rate);
const wrapAngle = (a) => Math.atan2(Math.sin(a), Math.cos(a));

/** MuJoCo (x, y, z) -> three (x, z, -y): what the world group's -PI/2 X rotation does. */
function mjToThree(x, y, z, out = new THREE.Vector3()) { return out.set(x, z, -y); }
/** three (X, Y, Z) -> MuJoCo [X, -Z, Y], rounded for the wire. */
function threeToMj(v) { return [r3(v.x), r3(-v.z), r3(v.y)]; }

const store = {
  get(k, d) { try { const v = localStorage.getItem('roomcall.' + k); return v === null ? d : JSON.parse(v); } catch { return d; } },
  set(k, v) { try { localStorage.setItem('roomcall.' + k, JSON.stringify(v)); } catch { /* private mode */ } },
};

function withTimeout(p, ms) {
  return Promise.race([p, new Promise((_, rej) => setTimeout(() => rej(new Error('timeout')), ms))]);
}

function loadScript(src, ms = 8000) {
  return withTimeout(new Promise((res, rej) => {
    const s = document.createElement('script');
    s.src = src; s.async = true;
    s.addEventListener('load', res); s.addEventListener('error', () => rej(new Error('load ' + src)));
    document.head.appendChild(s);
  }), ms);
}

/** First 16 hex digits of SHA-256, so a meeting UUID (which may hold '+' and '/') becomes a
 *  room id the server accepts — and everyone in the meeting computes the same one. */
async function shortHash(text) {
  const bytes = new TextEncoder().encode(text);
  if (crypto?.subtle) {
    const d = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
    return Array.from(d.slice(0, 8), (b) => b.toString(16).padStart(2, '0')).join('');
  }
  let h1 = 0x811c9dc5, h2 = 0x01000193;           // not a secure context: two FNV-1a lanes
  for (const b of bytes) { h1 = Math.imul(h1 ^ b, 16777619); h2 = Math.imul(h2 ^ b, 2246822519); }
  return ((h1 >>> 0).toString(16).padStart(8, '0') + (h2 >>> 0).toString(16).padStart(8, '0'));
}

function toast(msg, kind = '') {
  const el = document.createElement('div');
  el.className = 'toast ' + kind;
  el.textContent = msg;
  $('toasts').appendChild(el);
  while ($('toasts').children.length > 3) $('toasts').firstChild.remove();
  setTimeout(() => { el.classList.add('out'); setTimeout(() => el.remove(), 400); }, kind === 'error' ? 6000 : 3200);
}

/* ------------------------------------------------------------------ page state */
const params = new URLSearchParams(location.search);
// Not yet checked in a real browser on a good capture: the static room drawn behind the splats,
// and keeping people near the capture path. Opt-in (?backdrop=1, ?zone=1) until they are.
const BACKDROP = params.get('backdrop') === '1';
const WALK_ZONE = params.get('zone') === '1';
const qRoom = params.get('room');
let roomId = qRoom && ROOM_RE.test(qRoom) ? qRoom : 'lobby';
let zoom = null;                                   // {context, room, name} inside the Zoom client

const me = {
  id: null,
  name: String(store.get('name', '')).slice(0, 40),
  color: COLORS.includes(store.get('color', '')) ? store.get('color', '') : COLORS[Math.floor(Math.random() * COLORS.length)],
  media: { camera: false, mic: false },
  key: null,                                       // this connection's upload key (the welcome's)
};
const peers = new Map();                           // id -> peer record (see addPeer)
const canMedia = !!(window.isSecureContext && navigator.mediaDevices?.getUserMedia);

/* ------------------------------------------------------------------ renderer and scene */
const canvas = $('view');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: devicePixelRatio < 2, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.setSize(innerWidth, innerHeight, false);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.NeutralToneMapping;

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(70, innerWidth / innerHeight, 0.05, 200);
camera.rotation.order = 'YXZ';
scene.add(camera);

const pmrem = new THREE.PMREMGenerator(renderer);
scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
scene.add(new THREE.HemisphereLight(0xffffff, 0x8d8a84, 0.9));
const sun = new THREE.DirectionalLight(0xffffff, 1.1);
sun.position.set(3, 8, 2);
scene.add(sun);

/** The whole room, in MuJoCo coordinates. Rotating this group -PI/2 about X maps MuJoCo Z-up onto
 *  three's Y-up, so body poses from the server are applied to its children untouched. */
const world = new THREE.Group();
world.rotation.x = -Math.PI / 2;
scene.add(world);

function applyTheme() {
  const bg = getComputedStyle(document.documentElement).getPropertyValue('--scene-bg').trim() || '#dfe5e8';
  scene.background = new THREE.Color(bg);
}
applyTheme();
matchMedia('(prefers-color-scheme: dark)').addEventListener?.('change', applyTheme);

addEventListener('resize', () => {
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight, false);
});

/* ------------------------------------------------------------------ the room, one version at a time */
// The server publishes a room in VERSIONS — a quick box room seconds after a scan, better ones as
// they are ready — and swaps each room's physics to a new one without anyone leaving. Body ids
// only mean something within one version, so every "state" frame says which version it is for
// ("v"), and the page follows in two steps:
//   loadVersion(job)       fetch scene.json?v= and its glb, parse and prepare it (BVH, per-body
//                          materials, textures uploaded, shaders compiled) off to the side,
//                          touching nothing on screen;
//   installVersion(next)   the swap itself, synchronous, between two frames.
// A prepared version is installed at the first state frame the server sends for it, so the room
// changes for everyone at the moment its physics does; a frame for a version not on screen yet
// is kept (the latest one) and applied, snapping, when that version goes in. Only one load runs
// at a time, for where the server said the room is going ("scene") or else where it is (the
// frames): a newer target abandons an older load, so a burst of versions costs one download.
let sceneRoot = null, sceneReady = false, loadFrac = 0;
let bodies = new Map();                            // id -> {id, name, node, tp, tq, has, mats}, on screen
let shown = null;                                  // the version on screen: {v, manifest, root, bodies, byName}
const bounds = { minX: -5, maxX: 5, minZ: -5, maxZ: 5 };   // three-space walk limits
let eyeY = EYE;

const ver = {
  room: undefined,      // the version the room's physics is on: welcome.v, then each frame's v
  next: undefined,      // where a "scene" message said it is going, until it gets there
  nextAt: 0,
  job: null,            // the one load in flight: {v, ctrl, stage, progress, fetched, prep}
  frame: null,          // the latest state frame for a version not on screen
  gone: new Set(),      // versions the server answered 404 for (until it names them again)
  fails: 0, failedV: undefined, retryAt: 0,
  quiet: undefined,     // a version to install without the "updated" toast: the room just joined
  pickV: undefined,     // a version someone picked for the room (see "rooms"): another room, whatever its walls
  pickLabel: '',        // ...and its name, for the "Now in" toast
};
// A version the server announced but the room has not reached by then failed there (the server
// keeps the old one): stop waiting for it and follow the frames.
const NEXT_TIMEOUT_MS = 20000;
const MAX_LOAD_FAILS = 3;
// Phones: hold the new room's bytes only, and free the old room's GPU memory before parsing it.
const LOW_MEMORY = matchMedia('(pointer: coarse)').matches || (navigator.deviceMemory || 8) <= 4;
const STAGE_TAGS = { quick: 'quick preview', objects: 'preview' };
const versionOf = (m) => (typeof m?.v === 'string' && m.v ? m.v : undefined);

function setLoad(frac, text) {
  loadFrac = clamp(frac, 0, 1);
  const pct = Math.round(loadFrac * 100);
  $('loadBar').style.width = pct + '%';
  $('loadProgress').setAttribute('aria-valuenow', String(pct));
  if (text) $('loadText').textContent = text;
}

/** A task boundary, so a long preparation lets frames through. A hidden tab renders nothing and
 *  has its timers throttled to ~1 Hz, so there it just keeps going. */
const breathe = () => (document.hidden ? Promise.resolve() : new Promise((r) => setTimeout(r, 0)));

function httpError(what, status) {
  const err = new Error(`${what}: HTTP ${status}`);
  err.gone = status === 404;
  return err;
}

/** The whole body, with progress; aborted by `signal`. */
async function fetchBytes(url, signal, onProgress) {
  const res = await fetch(url, { signal });        // ?h= glbs are immutable: a repeat comes from cache
  if (!res.ok) throw httpError('scene.glb', res.status);
  const total = Number(res.headers.get('Content-Length')) || 0;
  if (!res.body?.getReader) return res.arrayBuffer();
  const reader = res.body.getReader(), parts = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); got += value.length;
    onProgress(got, total);
  }
  const out = new Uint8Array(got);
  let at = 0;
  for (const p of parts) { out.set(p, at); at += p.length; }
  return out.buffer;
}

/** Everything a load must check after each await: is it still the load we want? */
const current = (job) => ver.job === job;

function jobProgress(job, frac, text) {
  job.progress = clamp(frac, 0, 1);
  if (!shown) setLoad(frac, text);                // the first room: the join card shows it
}

/** Step 1 of a load: the manifest and the glb bytes. `job.v` null means "whatever is live" —
 *  the page's first load, before any welcome says which version the room is on. */
async function fetchVersion(job) {
  jobProgress(job, 0.02, 'Fetching the room…');
  const url = job.v == null ? 'scene.json' : 'scene.json?v=' + encodeURIComponent(job.v);
  const res = await fetch(url, { cache: 'no-cache', signal: job.ctrl.signal });
  if (!res.ok) throw httpError('scene.json', res.status);
  const man = await res.json();
  if (!man || typeof man !== 'object') throw new Error('scene.json: not a manifest');
  if (job.v === null && versionOf(man)) {
    job.v = versionOf(man);                       // now it is a load of that version, and is
    reconsider();                                 // abandoned here if the room wants another
    if (!current(job)) return null;
  }
  const buf = await fetchBytes(man.glb || 'scene.glb', job.ctrl.signal, (got, total) => {
    const mb = `Loading the room… ${(got / 1e6).toFixed(1)} MB`;
    jobProgress(job, total ? 0.05 + 0.85 * got / total : Math.min(0.85, job.progress + 0.01), mb);
  });
  return { v: versionOf(man) ?? job.v ?? undefined, manifest: man, buf };
}

/** Step 2: parse and prepare, all off screen. Returns null (having freed what it built) if the
 *  load was abandoned meanwhile. */
async function loadVersion(job, f) {
  jobProgress(job, 0.9, 'Preparing the room…');
  const gltf = await new GLTFLoader().parseAsync(f.buf, '');
  const root = gltf.scene;
  if (!current(job)) { disposeTree(root); return null; }
  const meshes = [];
  root.traverse((o) => { if (o.isMesh) meshes.push(o); });
  for (const o of meshes) {
    for (const m of [].concat(o.material)) {
      // MuJoCo has no PBR metal workflow worth trusting; a stray metalness of 1 renders black.
      if (m && 'metalness' in m && !m.metalnessMap) m.metalness = Math.min(m.metalness, 0.2);
    }
  }
  const recs = new Map(), byName = new Map();
  for (const b of f.manifest.bodies || []) {
    const node = root.getObjectByName(b.node || `body_${b.id}`);
    if (!node || !Number.isInteger(b.id)) continue;
    const rec = { id: b.id, name: String(b.name ?? ''), node, tp: node.position.clone(), tq: node.quaternion.clone(), has: false, mats: [] };
    node.traverse((o) => {
      if (!o.isMesh) return;
      // Per-body material copies so a hover highlight never bleeds onto another object.
      o.material = Array.isArray(o.material) ? o.material.map((m) => m.clone()) : o.material.clone();
      for (const m of [].concat(o.material)) if (m.emissive) { m.userData.emissive0 = m.emissive.clone(); rec.mats.push(m); }
      o.userData.bodyId = b.id;
    });
    recs.set(b.id, rec);
    if (rec.name) byName.set(rec.name, b.id);
  }
  // Bounds trees, a few meshes per task: a scanned room's static shell alone can be a million
  // triangles. Built in each mesh's own frame, so they stay valid while bodies move; a geometry
  // the BVH cannot take keeps the plain (slow but correct) raycast.
  let t0 = performance.now();
  for (const o of meshes) {
    try { if (!o.geometry.boundsTree) o.geometry.computeBoundsTree(); } catch (err) { console.warn('bvh', o.name, err); }
    if (performance.now() - t0 > 12) {
      await breathe();
      if (!current(job)) { disposeTree(root); return null; }
      t0 = performance.now();
    }
  }
  // Textures uploaded and shaders compiled now, so the swap's first frame has nothing to do.
  for (const t of texturesOf(root)) {
    try { renderer.initTexture(t); } catch (err) { console.warn('texture upload', err); }
    await breathe();
    if (!current(job)) { disposeTree(root); return null; }
  }
  try {
    // Without the parallel-compile extension compileAsync gains nothing (and its probe warns).
    if (renderer.extensions.has('KHR_parallel_shader_compile')) await renderer.compileAsync(root, camera, scene);
    else renderer.compile(root, camera, scene);
  } catch (err) { console.warn('compile', err); }
  if (!current(job)) { disposeTree(root); return null; }
  return { v: f.v, manifest: f.manifest, root, bodies: recs, byName };
}

function texturesOf(root) {
  const out = new Set();
  root.traverse((o) => {
    for (const m of [].concat(o.material || [])) for (const v of Object.values(m)) if (v?.isTexture) out.add(v);
  });
  return out;
}

/** Free a room's GPU and CPU copies: geometry (and its bounds tree), materials, textures. */
function disposeTree(root) {
  const textures = texturesOf(root), materials = new Set();
  root.traverse((o) => {
    if (o.geometry) { o.geometry.disposeBoundsTree?.(); o.geometry.dispose(); }
    for (const m of [].concat(o.material || [])) materials.add(m);
  });
  for (const m of materials) m.dispose();
  for (const t of textures) { t.dispose(); t.source?.data?.close?.(); }   // ImageBitmaps hold memory until closed
}

/** Where the loads should be heading, and start / abandon one to match. Cheap and idempotent:
 *  called on every welcome, scene message and state frame, and when a load ends. */
function reconsider() {
  const now = performance.now();
  if (ver.next !== undefined && (ver.next === ver.room || ver.gone.has(ver.next) || now - ver.nextAt > NEXT_TIMEOUT_MS)) ver.next = undefined;
  let target = ver.next !== undefined ? ver.next : ver.room;
  if (target !== undefined && ver.gone.has(target)) target = undefined;
  if (!shown?.root && target === undefined) target = null;   // nothing on screen: take what is live
  if (shown?.root && target === shown.v) target = undefined;
  if (target === undefined) {                    // what we show is where the room is (or is going)
    if (ver.job && ver.job.stage !== 'swapping') abandonJob();
    return;
  }
  // On its way. A first load (v null: "whatever is live") is most likely the very version the
  // welcome then names, so it counts as on its way to any target until its manifest says which
  // version it is (`fetchVersion`) — a welcome mid-download must not restart the download; and
  // with nothing on screen and nothing known yet (target null), any load will do.
  if (ver.job && (ver.job.v === target || ver.job.v === null || target === null)) return;
  abandonJob();
  if (target === ver.failedV && now < ver.retryAt) return;   // backing off; a timer comes back
  startJob(target);
}

function abandonJob() {
  const job = ver.job;
  if (!job) return;
  ver.job = null;
  job.ctrl.abort();
  if (job.prep) disposeTree(job.prep.root);
}

function startJob(v) {
  const job = { v, ctrl: new AbortController(), stage: 'fetch', progress: 0, fetched: null, prep: null };
  ver.job = job;
  runJob(job);
}

async function runJob(job) {
  try {
    job.fetched = await fetchVersion(job);
    if (!current(job)) return;
    if (!(LOW_MEMORY && shown?.root)) {
      job.prep = await loadVersion(job, job.fetched);
      if (!job.prep || !current(job)) return;
      job.fetched = null;
    }
    job.stage = 'ready';
    ver.fails = 0; ver.failedV = undefined;
    maybeInstall();
  } catch (err) {
    if (!current(job)) return;                     // abandoned: the abort is expected
    ver.job = null;
    if (job.prep) disposeTree(job.prep.root);
    loadFailed(job, err);
  }
}

function loadFailed(job, err) {
  if (err?.gone && job.v != null) {
    // The server does not have that version (pruned, or it restarted with another scene): wait
    // for it to name the next one rather than retrying this one.
    console.warn('room version not on the server:', job.v);
    ver.gone.add(job.v);
    reconsider();
    return;
  }
  console.warn('room load failed', err);
  ver.fails++; ver.failedV = job.v;
  const wait = Math.min(30000, 1000 * 2 ** (ver.fails - 1));
  ver.retryAt = performance.now() + wait;
  if (!shown?.root) {
    setLoad(0, 'Could not load the room: ' + (err?.message || err));
    if (ver.fails === 1) toast('Could not load the room. Is the server still running?', 'error');
  }
  // In the room and still failing: a fresh page is the last resort, never a loop — a page that
  // cannot load at all stops at its join screen, not in a room.
  if (ver.fails >= MAX_LOAD_FAILS && welcomed) { location.reload(); return; }
  setTimeout(reconsider, wait + 20);
}

/** A prepared (or, on a phone, fetched) version goes in when nothing is on screen yet, or at the
 *  first frame the room sends for it. */
function maybeInstall() {
  const job = ver.job;
  if (!job || job.stage !== 'ready') return;
  const v = (job.prep || job.fetched).v;
  if (shown?.root && v !== ver.room) return;
  if (job.prep) { ver.job = null; installVersion(job.prep); reconsider(); return; }
  swapLowMemory(job);
}

/** Phones: free the old room first, then parse the new one. The room is empty for the parse
 *  (people and grab lines stay); the old version's names stay for remapping the grab. */
async function swapLowMemory(job) {
  job.stage = 'swapping';
  setHover(null);
  if (shown?.root) { world.remove(shown.root); disposeTree(shown.root); shown.root = null; }
  sceneRoot = null; sceneReady = false;
  try {
    const prep = await loadVersion(job, job.fetched);
    if (!prep || !current(job)) return;
    ver.job = null;
    installVersion(prep);
    reconsider();
  } catch (err) {
    if (!current(job)) return;
    ver.job = null;
    loadFailed(job, err);
  }
}

/** The swap: synchronous, so no frame ever sees half of it. The person stays where they stand
 *  (only clamped into the new walls); what they hold stays held if the new version has a movable
 *  body of that name; the newest frame for this version is applied at once, snapping. */
function installVersion(next) {
  const old = shown, first = !old;
  // Not for the room someone has just joined into (the page had the link's live version up while
  // they chose a name, and the room they joined runs another); a scan on its way says more.
  const quiet = ver.quiet === next.v;
  ver.quiet = undefined;
  // Another room altogether (a scan someone added, the room someone just joined into): everyone
  // starts it at its spawn point, holding nothing. Later stages of one room keep people put.
  // A room someone picked is another room too, even when its walls happen to match this one's.
  const scanJob = scanJobOf(next.v), picked = next.v === ver.pickV;
  if (picked) ver.pickV = undefined;
  const fresh = first || quiet || picked || !!scanJob || otherWalls(old?.manifest, next.manifest);
  // A scan's first room, with more of it still to come: a preview again (the stage tag).
  if (scanJob && !SCAN_ENDED.has(scanJob.status)) scans.complete = false;
  setHover(null);
  if (grab && fresh) endGrab(true);
  if (grab) {
    const name = old?.bodies.get(grab.body)?.name;
    const id = name ? next.byName.get(name) : undefined;
    if (id === undefined) endGrab(true);          // gone, or no longer movable: let go
    else grab.body = id;                          // the server carries the grab by name too
  }
  detachBodySplats();                              // before the old nodes are disposed with them
  if (old?.root) { world.remove(old.root); disposeTree(old.root); }
  world.add(next.root);
  shown = next; bodies = next.bodies; sceneRoot = next.root;
  // Another room's splats would stand over this one's (its meshes hidden under them) until its
  // own bundle had loaded, and for good if that failed: drop them, and its meshes are drawn.
  if (fresh) clearSplat(); else attachBodySplats();
  refreshSplat();
  sceneReady = true;
  applyManifest(next.manifest, fresh);
  if (grab) setHighlight(grab.body, true);
  const f = ver.frame;
  ver.frame = null;
  if (f && versionOf(f) === next.v) applyBodies(f);
  setLoad(1, `${bodies.size} object${bodies.size === 1 ? '' : 's'} you can move`);
  $('loadProgress').classList.add('done');
  if (!first && !quiet) {
    const msg = picked ? `Now in ${String(next.manifest?.label || ver.pickLabel || 'the new room').slice(0, 60)}` : scanSwapToast(next);
    if (msg) toast(msg);
  }
  onScanVersion();
}

/** Two versions whose walls are this far apart are two rooms, not two stages of one. */
function otherWalls(a, b) {
  const p = a?.bounds, q = b?.bounds;
  if (!finite(p?.min) || !finite(p?.max) || !finite(q?.min) || !finite(q?.max)) return false;
  return [0, 1].some((i) => Math.abs(p.min[i] - q.min[i]) > 1 || Math.abs(p.max[i] - q.max[i]) > 1);
}

/** Label, stage, walk limits and eye height from a version's manifest. The spawn point only for
 *  a room new to this page: later versions of the same room keep everyone where they are. */
function applyManifest(man, spawn) {
  const label = String(man.label || 'Room');
  $('sceneLabel').textContent = joinLabel() || label;   // the join card names the room chosen there
  $('hudLabel').textContent = label;
  document.title = label + ' · Room call';
  const tag = stageTag(man.stage);
  $('hudStage').textContent = tag;
  $('hudStage').hidden = !tag;
  const bmin = man.bounds?.min, bmax = man.bounds?.max;
  if (finite(bmin) && finite(bmax)) {
    const m = 0.25;
    const cx = (bmin[0] + bmax[0]) / 2, cy = (bmin[1] + bmax[1]) / 2;
    const hx = Math.max(0, (bmax[0] - bmin[0]) / 2 - m), hy = Math.max(0, (bmax[1] - bmin[1]) / 2 - m);
    bounds.minX = cx - hx; bounds.maxX = cx + hx;
    bounds.minZ = -(cy + hy); bounds.maxZ = -(cy - hy);   // three z = -mj y
  }
  floorY = Number.isFinite(man.floor_z) ? man.floor_z : 0;
  eyeY = floorY + EYE;
  if (spawn) placeSpawn(man); else clampWalker();
}

/** The spawn point from the manifest (MuJoCo frame) into three space. */
function placeSpawn(man) {
  const bmin = man.bounds?.min, bmax = man.bounds?.max;
  const sp = finite(man.spawn) ? man.spawn : [0, 0, eyeY];
  // A small random offset so people who join together do not stand inside one another.
  const a = Math.random() * Math.PI * 2, r = Math.random() * 0.45;
  mjToThree(sp[0] + Math.cos(a) * r, sp[1] + Math.sin(a) * r, eyeY, walker.pos);
  clampWalker();
  // Face the middle of the room if the spawn is off-centre; otherwise look along +X.
  if (finite(bmin) && finite(bmax)) {
    const dx = (bmin[0] + bmax[0]) / 2 - sp[0], dy = (bmin[1] + bmax[1]) / 2 - sp[1];
    if (Math.hypot(dx, dy) > 0.5) walker.yaw = Math.atan2(dy, dx);
  }
  walker.spawnFrom = walker.pos.clone();          // until they walk, the photoreal view may move them
}

/** A newcomer stands where the scan's best photo was taken, looking where the phone looked
 *  (the bundle's `view`): the photoreal room is sharpest there, and the spawn point above can be
 *  a door 30 cm away. Only right after a spawn, once, and only if they have not walked yet. */
function applySplatView(man) {
  const v = man?.view;
  if (!v || !finite(v.pos) || v.pos.length !== 3 || !Number.isFinite(v.yaw) || !Number.isFinite(v.pitch)) return;
  const from = walker.spawnFrom;
  if (!from || walker.pos.distanceTo(from) > 0.3) return;
  walker.spawnFrom = null;
  // A little apart, so people who join together do not stand inside one another.
  const a = Math.random() * Math.PI * 2, r = Math.random() * 0.3;
  mjToThree(v.pos[0] + Math.cos(a) * r, v.pos[1] + Math.sin(a) * r, eyeY, walker.pos);
  clampWalker();
  walker.yaw = v.yaw;
  walker.pitch = clamp(v.pitch, -0.35, 0.25);
}

function setHighlight(id, on) {
  const b = bodies.get(id);
  if (!b) return;
  for (const m of b.mats) {
    if (on) m.emissive.setRGB(0.16, 0.24, 0.38); else m.emissive.copy(m.userData.emissive0);
  }
  // In the photoreal room the meshes are hidden under the body's own splat: tint that instead,
  // or nothing on screen says what was picked.
  glowSplat(photo.bodies.get(b.name), on);
}

/** A body's splat tinted (Spark multiplies every splat's colour by `recolor`) or back to white. */
function glowSplat(mesh, on) {
  if (!mesh?.recolor) return;
  if (on) mesh.recolor.setRGB(...SPLAT_GLOW); else mesh.recolor.setRGB(1, 1, 1);
}

/* ------------------------------------------------------------------ walking (first person) */
// yaw is about MuJoCo +Z with 0 looking along +X (the wire convention); pitch > 0 looks up.
// `free`: placed by the ?debug=1 camera, so the photoreal walk zone does not apply.
const walker = { pos: new THREE.Vector3(0, EYE, 0), vel: new THREE.Vector3(), yaw: 0, pitch: 0, free: false };
const keys = new Set();
const joy = { x: 0, y: 0 };                        // on-screen stick, -1..1 (y up = forward)
const twoFinger = { x: 0, y: 0 };

/** Inside the room's walls, and in the photoreal room near where the scan's photos were taken.
 *  `dt` is the frame's step when walking (0 for a placement, which snaps). */
function clampWalker(dt = 0) {
  walkZone(dt);
  walker.pos.x = clamp(walker.pos.x, bounds.minX, bounds.maxX);
  walker.pos.z = clamp(walker.pos.z, bounds.minZ, bounds.maxZ);
  walker.pos.y = eyeY;
}

/** The photoreal room only looks right near where the scan's photos were taken: further away
 *  every surface is seen closer or more side-on than any photo saw it, and smears. So while it is
 *  shown and the bundle says where the photos were taken (`photo.capture`), the walker stays
 *  within WALK_RADIUS of one of those spots: the union of those discs, and the nearest point of it
 *  is on the disc of the nearest spot. */
function walkZone(dt) {
  const spots = WALK_ZONE && photoShown() && !walker.free ? photo.capture : null;
  if (!spots) return;
  const px = walker.pos.x, py = -walker.pos.z;     // three (x, z) is MuJoCo (x, -y)
  let best = Infinity, cx = 0, cy = 0;
  for (const [x, y] of spots) {
    const d2 = (x - px) ** 2 + (y - py) ** 2;
    if (d2 < best) { best = d2; cx = x; cy = y; }
  }
  const d = Math.sqrt(best), over = d - WALK_RADIUS;
  if (over <= 0) return;
  const nx = (px - cx) / d, ny = (py - cy) / d;   // outward, MuJoCo frame
  // Someone far outside (the photoreal room has just come on) glides in, easing out, and never
  // slower than a run (HURRY): so one frame's step over the edge is always taken straight back,
  // and the glide's tail ends at that speed instead of being closed in one jump. A placement
  // (dt 0) snaps.
  const move = dt > 0 ? Math.min(over, Math.max(over * smooth(ZONE_EASE, dt), HURRY * dt)) : over;
  walker.pos.x -= nx * move;
  walker.pos.z += ny * move;
  // Walking outward is cancelled too, so they slide along the edge instead of pushing past it
  // and being pulled back every frame (the jitter).
  const out = walker.vel.x * nx - walker.vel.z * ny;
  if (out > 0) { walker.vel.x -= nx * out; walker.vel.z += ny * out; }
}

function stepWalker(dt) {
  const k = (c) => keys.has(c);
  let fwd = (k('KeyW') || k('ArrowUp') ? 1 : 0) - (k('KeyS') || k('ArrowDown') ? 1 : 0);
  let side = (k('KeyD') || k('ArrowRight') ? 1 : 0) - (k('KeyA') || k('ArrowLeft') ? 1 : 0);
  const turn = (k('KeyQ') ? 1 : 0) - (k('KeyE') ? 1 : 0);
  fwd += joy.y + twoFinger.y; side += joy.x + twoFinger.x;
  const len = Math.hypot(fwd, side);
  if (len > 1) { fwd /= len; side /= len; }
  walker.yaw = wrapAngle(walker.yaw + turn * TURN * dt);
  const speed = k('ShiftLeft') || k('ShiftRight') ? HURRY : WALK;
  // MuJoCo forward (cos, sin, 0) -> three (cos, 0, -sin); right (sin, -cos, 0) -> three (sin, 0, cos).
  const c = Math.cos(walker.yaw), s = Math.sin(walker.yaw);
  const want = new THREE.Vector3(c * fwd + s * side, 0, -s * fwd + c * side).multiplyScalar(speed);
  walker.vel.lerp(want, smooth(10, dt));
  walker.pos.addScaledVector(walker.vel, dt);
  clampWalker(dt);
  camera.position.copy(walker.pos);
  camera.rotation.set(walker.pitch, walker.yaw - Math.PI / 2, 0);
  placeThirdPerson();
}

/* Third person (V): the camera rides 2 m behind and a little above my eyes, looking where I look,
 * and a plain stand-in of me (capsule and head, my colour) stands at my eyes. The mouse still
 * looks with no button held (pointer lock), so it plays like a third-person shooter. */
const third = { on: false, me: null };
const THIRD_BACK = 2.0, THIRD_UP = 0.35;
const SELF_STANDIN_OPACITY = 0.18;
const SELF_CLEAR = 0.24;                           // m around my own eyes kept clear of my own splats

/* My own splat body, in first person: once my body is built I see it (not the stand-in) when I
 * look down — torso, legs walking with me, arms following my pose tracker — without its head,
 * so nothing of it is ever between my eyes and the room. Third person (V) shows the head too. */
const selfBody = { state: 'none', url: null, gen: 0, meshes: null, skel: null, fade: 0 };

async function loadSelfBody(url) {
  if (selfBody.url === url && selfBody.state !== 'failed') return;
  const gen = ++selfBody.gen;
  selfBody.url = url; selfBody.state = 'loading';
  try {
    const mod = await loadSpark();
    const res = await fetch(url, { cache: 'force-cache' });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const av = fitHeight(parseAvatar(await res.arrayBuffer()));
    if (gen !== selfBody.gen) return;
    disposeSelfBody();
    const n = Math.min(av.count, perAvatarSplats()), scaleK = Math.min(2.5, Math.sqrt(av.count / n));
    // The head, the neck and anything within SELF_CLEAR of my eyes (a collar, a hood) are one
    // mesh, shown in third person only: in first person nothing sits right in front of the camera.
    const head = headMask(av.skin, n), bodyIdx = [], headIdx = [], P = av.positions;
    const r15 = [av.rest[45], av.rest[46], av.rest[47]];
    const e0 = av.names.length >= 25 ? [0, 1, 2].map((c) => (av.rest[69 + c] + av.rest[72 + c]) / 2) : [r15[0], r15[1] + 0.08, r15[2] + 0.09];
    for (let i = 0; i < n; i++) {
      let w = 0;
      for (let k = 0; k < 4; k++) { const v = av.skin[4 * i + k]; if ((v >> 8) === 12) w += v & 255; }
      const near = Math.hypot(P[3 * i] - e0[0], P[3 * i + 1] - e0[1], P[3 * i + 2] - e0[2]) < SELF_CLEAR;
      (head[i] || near || w >= 96 ? headIdx : bodyIdx).push(i);
    }
    const meshes = { body: makeMesh(mod, av, bodyIdx, scaleK), head: headIdx.length ? makeMesh(mod, av, headIdx, scaleK) : null };
    for (const m of [meshes.body, meshes.head]) if (m) { m.mesh.opacity = 0; scene.add(m.mesh); }
    const J = av.names.length, rows = [];
    for (let j = 0; j < J; j++) rows.push([av.rest[3 * j], av.rest[3 * j + 1], av.rest[3 * j + 2]]);
    const upper = {};
    for (const j of SENT) upper[j] = QI();
    // Where my eyes are over the Head joint, so the body hangs from my camera at the right place.
    const eyeOff = J >= 25 ? [0, 1, 2].map((c) => (rows[23][c] + rows[24][c]) / 2 - rows[15][c]) : [0, 0.08, 0.09];
    selfBody.skel = { J, parents: av.parents, rest: av.rest, eyeOff, upper, out: null,
                      gait: new Gait({ J0: rows, ankleHeight: rows[7][1] - av.floorY }) };
    selfBody.meshes = meshes; selfBody.fade = 0; selfBody.state = 'ready';
  } catch (err) {
    if (gen === selfBody.gen) selfBody.state = 'failed';
    console.info('my own body could not be shown:', err?.message || err);
  }
}

function disposeSelfBody() {
  for (const m of [selfBody.meshes?.body, selfBody.meshes?.head]) {
    if (!m) continue;
    scene.remove(m.mesh);
    try { m.mesh.dispose(); m.sk.skinTexture.dispose(); m.sk.boneTexture.dispose(); m.packed.dispose?.(); } catch { /* half made */ }
  }
  selfBody.meshes = null; selfBody.skel = null;
}

function stepSelfBody(dt, t) {
  if (selfBody.state !== 'ready' || !joined) return;
  const sk = selfBody.skel;
  const yaw = walker.yaw + Math.PI / 2;
  const g = sk.gait.update(dt, [walker.pos.x, floorY, walker.pos.z], yaw, t);
  const j = bodyJoints();
  const target = (j && unpackJoints(j)) || relaxedUpperBody(0);
  const k = smooth(UPPER_SMOOTH, dt);
  for (const s of SENT) sk.upper[s] = qSlerp(sk.upper[s], target[s] || QI(), k);
  const local = assembleLocal(g.local, sk.upper, sk.J);
  sk.out = poseSkeleton(sk.parents, sk.rest, local, g.pelvis, sk.out);
  const out = sk.out, { q, v } = bodyTmp;
  // My eyes are the camera: the body is slid (horizontally) so its eyes are exactly there.
  const e = qRot([out.q[60], out.q[61], out.q[62], out.q[63]], sk.eyeOff);
  const dx = walker.pos.x - (out.p[45] + e[0]), dz = walker.pos.z - (out.p[47] + e[2]);
  for (const m of [selfBody.meshes.body, selfBody.meshes.head]) {
    if (!m) continue;
    for (let i = 0; i < sk.J; i++) {
      v.fromArray(out.st, 3 * i); v.x += dx; v.z += dz;
      m.sk.setBoneQuatPos(i, q.fromArray(out.sq, 4 * i), v);
    }
    m.sk.updateBones();
  }
  selfBody.fade = Math.min(1, selfBody.fade + dt / BODY_FADE_S);
  selfBody.meshes.body.mesh.opacity = selfBody.fade;
  if (selfBody.meshes.head) selfBody.meshes.head.mesh.opacity = third.on ? selfBody.fade : 0;
}
/** My own body, drawn for me too: look down and you see your torso and legs. Third person (V)
 *  adds the head. My hands are not drawn: with the camera on, a light outline of each tracked
 *  hand is (`drawHands`). */
function makeSelf() {
  // Until my real body is built (and wherever it cannot be drawn), a faint, slim stand-in: looking
  // down it hints where my body is without a solid blob filling the bottom of the view.
  const mat = new THREE.MeshStandardMaterial({ color: new THREE.Color(me.color || '#888888'), roughness: 0.55,
                                               transparent: true, opacity: SELF_STANDIN_OPACITY, depthWrite: false });
  const root = new THREE.Group();
  const torso = new THREE.Mesh(new THREE.CapsuleGeometry(0.12, 0.4, 6, 16), mat);
  torso.position.set(0, -0.64, 0.1);               // behind the eyes, so it never fills the view
  const head = new THREE.Mesh(new THREE.SphereGeometry(0.13, 24, 16), mat);
  root.add(torso, head);
  for (const x of [-0.08, 0.08]) {
    const leg = new THREE.Mesh(new THREE.CapsuleGeometry(0.05, EYE - 0.95 - 0.14, 4, 12), mat);
    leg.position.set(x, -(0.95 + EYE) / 2, 0.1);
    root.add(leg);
  }
  scene.add(root);
  return { root, head, mat };
}
function placeThirdPerson() {
  if (!joined) return;
  third.me ||= makeSelf();
  third.me.root.position.copy(walker.pos);
  third.me.root.rotation.y = walker.yaw - Math.PI / 2;
  const real = selfBody.state === 'ready';         // my splat body stands in for the capsules
  third.me.mat.visible = !real;
  third.me.head.visible = third.on;
  if (!third.on) return;
  const back = new THREE.Vector3(0, 0, 1).applyEuler(camera.rotation).multiplyScalar(THIRD_BACK);
  camera.position.add(back);
  camera.position.y += THIRD_UP;
}

addEventListener('keydown', (e) => {
  if (e.target instanceof HTMLInputElement || e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.code === 'Escape') { if (capture) capture.cancelled = true; else closePanels(); return; }
  if (!joined) return;
  // Once per press: a held key repeats, and every repeat would flip the room again.
  if (e.code === 'KeyP' && photo.room) { if (!e.repeat) togglePhoto(); return; }
  if (e.code === 'KeyV') { if (!e.repeat) third.on = !third.on; return; }
  keys.add(e.code);
  if (e.code.startsWith('Arrow')) e.preventDefault();
});
addEventListener('keyup', (e) => keys.delete(e.code));
// Alt-Tab or a tab switch swallows the pointerup, so let go here rather than leave it floating.
addEventListener('blur', () => { keys.clear(); endGrab(); });
document.addEventListener('visibilitychange', () => { if (document.hidden) { keys.clear(); endGrab(); } });

/* ------------------------------------------------------------------ pointer: look and grab */
const raycaster = new THREE.Raycaster();
raycaster.far = 40;
raycaster.firstHitOnly = true;                     // three-mesh-bvh: nearest hit per mesh only
const ndc = new THREE.Vector2();
const pointers = new Map();                        // pointerId -> {x, y, sx, sy, type}
let gesture = 'none';                              // none | look | pending | grab | walk2
let holdTimer = 0;
let grab = null;                                   // {body, dist, pointerId, x, y}
let hoverBody = null, hoverAt = null, hoverPickedAt = 0;
let lastMoveSent = 0, lastMoveTarget = null;

function setNdc(x, y) {
  const r = canvas.getBoundingClientRect();
  ndc.set(((x - r.left) / r.width) * 2 - 1, -((y - r.top) / r.height) * 2 + 1);
  raycaster.setFromCamera(ndc, camera);
}

/** Whether the frames coming in are for the version on screen. While they are not (the room has
 *  moved on and its new version is still loading here), body ids on screen mean nothing to the
 *  server, so nothing new can be grabbed. */
const inStep = () => ver.room === shown?.v;

/** The movable body under the screen point, or null. Static geometry in front blocks it, so you
 *  cannot grab (or see the grab cursor on) something through a wall. Cheap enough for hover too
 *  thanks to the BVH. A body the photoreal room's cut says holds too little of a real object
 *  (`offered`) is not offered: grabbing it would carry away a patch of floor, not the chair. */
function pick(x, y) {
  if (!sceneReady || !inStep()) return null;
  setNdc(x, y);
  const h = raycaster.intersectObject(sceneRoot, true).find((i) => i.object.isMesh && (i.object.visible || i.object.userData.photoHidden));
  if (!h || h.object.userData.bodyId === undefined) return null;
  if (!offered(h.object.userData.bodyId)) return null;
  return { body: h.object.userData.bodyId, point: h.point.clone(), distance: h.distance };
}

/** Whether a body may be grabbed: always, unless the photoreal room is on and its bundle marks
 *  that body's splat as not holding a real object (splat.json "grabbable": {name: false}). */
function offered(id) {
  const name = shown?.bodies.get(id)?.name;
  return !(photoShown() && photo.bodies.has(name) && photo.grabbable.get(name) === false);
}

function setHover(id) {
  if (id === hoverBody) return;
  if (hoverBody !== null && hoverBody !== grab?.body && !handHover.has(hoverBody)) setHighlight(hoverBody, false);
  hoverBody = id;
  if (id !== null) setHighlight(id, true);
  canvas.classList.toggle('can-grab', id !== null && !grab);
}

function startGrab(hit, pointerId, x, y) {
  grab = { body: hit.body, dist: clamp(hit.distance, HOLD_MIN, HOLD_MAX), pointerId, x, y, since: performance.now() };
  setHighlight(hit.body, true);
  send({ t: 'grab', v: shown?.v, body: hit.body, point: threeToMj(hit.point) });   // the server ignores another version's ids
  lastMoveTarget = null;
  canvas.classList.add('grabbing');
  canvas.classList.remove('can-grab');
  if (navigator.vibrate && IS_TOUCH) navigator.vibrate(12);
}

/** Let go. The release is sent unless the socket is already gone (the server drops a leaving
 *  peer's grabs itself); it follows one last move to where the pointer is now, so a throw keeps
 *  the motion of its final frames instead of the last throttled target. */
function endGrab(sendRelease = true) {
  if (!grab) return;
  if (sendRelease) { send({ t: 'move', target: grabTarget() }); send({ t: 'release' }); }
  if (grab.body !== hoverBody && !handHover.has(grab.body)) setHighlight(grab.body, false);
  grab = null;
  canvas.classList.remove('grabbing');
}

/** Where the held point should be: on the pointer ray, at the held distance (MuJoCo frame). */
function grabTarget() {
  setNdc(grab.x, grab.y);
  return threeToMj(camera.position.clone().addScaledVector(raycaster.ray.direction, grab.dist));
}

/** Each frame while holding: the target rides the pointer ray at the held distance, so walking
 *  while holding carries the object along. */
function updateGrabTarget(now) {
  if (!grab) return;
  const target = grabTarget();
  if (now - lastMoveSent < 1000 / MOVE_HZ) return;
  if (lastMoveTarget && Math.hypot(target[0] - lastMoveTarget[0], target[1] - lastMoveTarget[1], target[2] - lastMoveTarget[2]) < 0.001
      && now - lastMoveSent < 250) return;
  send({ t: 'move', target });
  lastMoveSent = now; lastMoveTarget = target;
}

function look(dx, dy, type) {
  if (type === 'mouse') { walker.yaw -= dx * LOOK_MOUSE; walker.pitch -= dy * LOOK_MOUSE; }
  else { walker.yaw += dx * LOOK_TOUCH; walker.pitch += dy * LOOK_TOUCH; }   // touch drags the world
  walker.yaw = wrapAngle(walker.yaw);
  walker.pitch = clamp(walker.pitch, -PITCH_LIMIT, PITCH_LIMIT);
}

function centroid() {
  let x = 0, y = 0;
  for (const p of pointers.values()) { x += p.x; y += p.y; }
  return { x: x / pointers.size, y: y / pointers.size };
}

canvas.addEventListener('pointerdown', (e) => {
  if (!joined) return;
  closePanels();
  canvas.focus({ preventScroll: true });
  try { canvas.setPointerCapture(e.pointerId); } catch { /* already released */ }
  pointers.set(e.pointerId, { x: e.clientX, y: e.clientY, sx: e.clientX, sy: e.clientY, type: e.pointerType });

  if (e.pointerType === 'mouse') {
    if (e.button !== 0) { gesture = 'look'; return; }
    // First-person look: the mouse turns the view with no button held (Esc frees the mouse).
    // While locked, the crosshair (screen centre) is what a click grabs.
    if (document.pointerLockElement === canvas) {
      const r = canvas.getBoundingClientRect(), cx = r.left + r.width / 2, cy = r.top + r.height / 2;
      const hit = pick(cx, cy);
      if (hit) { gesture = 'grab'; startGrab(hit, e.pointerId, cx, cy); } else gesture = 'locked';
      return;
    }
    const hit = pick(e.clientX, e.clientY);
    if (hit) { gesture = 'grab'; startGrab(hit, e.pointerId, e.clientX, e.clientY); }
    else { gesture = 'look'; canvas.classList.add('looking'); canvas.requestPointerLock?.()?.catch?.(() => {}); }
    return;
  }
  // touch / pen
  if (pointers.size === 1) {
    gesture = 'pending';
    clearTimeout(holdTimer);
    const { clientX: x, clientY: y, pointerId: id } = e;
    holdTimer = setTimeout(() => {
      if (gesture !== 'pending') return;
      const hit = pick(x, y);
      if (hit) { gesture = 'grab'; startGrab(hit, id, x, y); } else gesture = 'look';
    }, HOLD_MS);
  } else if (pointers.size === 2 && gesture !== 'grab') {
    clearTimeout(holdTimer);
    gesture = 'walk2';
    const c = centroid();
    twoFinger.cx = c.x; twoFinger.cy = c.y;
  }
});

canvas.addEventListener('pointermove', (e) => {
  const p = pointers.get(e.pointerId);
  if (!p) {
    if (e.pointerType === 'mouse' && joined && !grab) { hoverAt = { x: e.clientX, y: e.clientY }; }
    return;
  }
  const dx = e.clientX - p.x, dy = e.clientY - p.y;
  p.x = e.clientX; p.y = e.clientY;
  if (gesture === 'pending' && Math.hypot(p.x - p.sx, p.y - p.sy) > TAP_SLOP) { clearTimeout(holdTimer); gesture = 'look'; }
  if (document.pointerLockElement === canvas) return;           // the lock handler below looks
  if (gesture === 'look') look(dx, dy, p.type);
  else if (gesture === 'grab') {
    if (grab && e.pointerId === grab.pointerId) { grab.x = e.clientX; grab.y = e.clientY; }
    else if (grab) grab.dist = clamp(grab.dist * Math.exp(-dy * 0.01), HOLD_MIN, HOLD_MAX);  // second finger: up pushes away
  } else if (gesture === 'walk2' && pointers.size >= 2) {
    const c = centroid();
    twoFinger.x = clamp((c.x - twoFinger.cx) / 70, -1, 1);
    twoFinger.y = clamp(-(c.y - twoFinger.cy) / 70, -1, 1);
  }
});

function pointerEnd(e) {
  if (!pointers.delete(e.pointerId)) return;
  if (grab && e.pointerId === grab.pointerId) endGrab();
  if (gesture === 'walk2') { twoFinger.x = 0; twoFinger.y = 0; }
  if (pointers.size === 0) { clearTimeout(holdTimer); gesture = 'none'; canvas.classList.remove('looking'); }
  else if (gesture === 'walk2' || gesture === 'grab') gesture = 'none';   // wait for all fingers up
}
canvas.addEventListener('pointerup', pointerEnd);
document.addEventListener('mousemove', (e) => {
  if (document.pointerLockElement === canvas && joined) look(e.movementX, e.movementY, 'mouse');
});
document.addEventListener('pointerlockchange', () => {
  canvas.classList.toggle('locked', document.pointerLockElement === canvas);
});
canvas.addEventListener('pointercancel', pointerEnd);
canvas.addEventListener('lostpointercapture', pointerEnd);
canvas.addEventListener('pointerleave', () => { if (!grab) setHover(null); });
canvas.addEventListener('contextmenu', (e) => e.preventDefault());

canvas.addEventListener('wheel', (e) => {
  if (!grab) return;
  e.preventDefault();
  const dy = e.deltaMode === 1 ? e.deltaY * 16 : e.deltaY;
  grab.dist = clamp(grab.dist * Math.exp(-dy * 0.0015), HOLD_MIN, HOLD_MAX);   // wheel up pushes away
}, { passive: false });

/* ------------------------------------------------------------------ on-screen joystick (touch) */
(() => {
  const pad = $('joystick'), knob = $('joyKnob');
  let id = null;
  const setFrom = (e) => {
    const r = pad.getBoundingClientRect(), R = r.width / 2;
    let x = (e.clientX - r.left - R) / R, y = (e.clientY - r.top - R) / R;
    const l = Math.hypot(x, y);
    if (l > 1) { x /= l; y /= l; }
    joy.x = x; joy.y = -y;
    knob.style.transform = `translate(${x * R * 0.6}px, ${y * R * 0.6}px)`;
  };
  const stop = () => { id = null; joy.x = 0; joy.y = 0; knob.style.transform = ''; };
  pad.addEventListener('pointerdown', (e) => { id = e.pointerId; pad.setPointerCapture(id); setFrom(e); e.stopPropagation(); });
  pad.addEventListener('pointermove', (e) => { if (e.pointerId === id) setFrom(e); });
  pad.addEventListener('pointerup', stop);
  pad.addEventListener('pointercancel', stop);
})();

/* ------------------------------------------------------------------ grabs drawn as lines */
// Each grab is a line from the grabber's right hand (another person's; not your own) to where
// they are pulling, then on to the point they hold, with a dot there. The hand end follows their
// avatar every frame (`stepGrabLines`); the rest comes with each state frame.
const grabLines = new Map();                       // peer id -> {line, dot}
const dotGeo = new THREE.SphereGeometry(0.025, 12, 8);
const handAt = new THREE.Vector3();

function drawGrabs(rows) {
  const seen = new Set();
  for (const g of rows || []) {
    const [pid, , ax, ay, az, tx, ty, tz] = g;
    if (!finite([ax, ay, az, tx, ty, tz])) continue;
    if (typeof pid === 'string' && pid.endsWith('/hand')) {   // an avatar's own hand holds it (pilot.js IK)
      const peer = peers.get(pid.slice(0, -5));
      if (peer) { peer.handAt = mjToThree(ax, ay, az, new THREE.Vector3()).toArray(); peer.handSeen = performance.now(); }
      continue;
    }
    seen.add(pid);
    let rec = grabLines.get(pid);
    const color = pid === me.id ? me.color : (peers.get(pid)?.color || '#888888');
    if (!rec) {
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.Float32BufferAttribute(new Float32Array(9), 3));
      const line = new THREE.Line(geo, new THREE.LineBasicMaterial({ color, depthTest: false, transparent: true, opacity: 0.9 }));
      const dot = new THREE.Mesh(dotGeo, new THREE.MeshBasicMaterial({ color, depthTest: false }));
      line.renderOrder = dot.renderOrder = 10;
      line.frustumCulled = false;
      world.add(line, dot);                       // inside `world`: MuJoCo coordinates as-is
      rec = { line, dot };
      grabLines.set(pid, rec);
    }
    const pos = rec.line.geometry.attributes.position;
    pos.setXYZ(1, tx, ty, tz); pos.setXYZ(2, ax, ay, az);
    rec.dot.position.set(ax, ay, az);
    placeHand(pid, pos);
  }
  for (const [pid, rec] of grabLines) {
    if (seen.has(pid)) continue;
    world.remove(rec.line, rec.dot);
    rec.line.geometry.dispose(); rec.line.material.dispose(); rec.dot.material.dispose();
    grabLines.delete(pid);
  }
}

/** The line's first point: that person's right hand, or (yours, or no avatar yet) the target. */
function placeHand(pid, pos) {
  const h = pid !== me.id && handOf(pid, handAt);
  if (h) pos.setXYZ(0, h.x, -h.z, h.y);            // three -> MuJoCo, as the `world` group expects
  else pos.setXYZ(0, pos.getX(1), pos.getY(1), pos.getZ(1));
  pos.needsUpdate = true;
}

function stepGrabLines() {
  for (const [pid, rec] of grabLines) placeHand(pid, rec.line.geometry.attributes.position);
}

/** Roughly where someone's right hand is, in three space: a body's own right wrist; else, a
 *  cut-out always faces you, so their right is your left of it; a capsule's right follows its
 *  own yaw. */
function handOf(pid, out) {
  const peer = peers.get(pid), av = peer?.avatar;
  if (!av?.has || !av.root.visible) return null;
  const wrist = bodyJoint(peer, 21);
  if (wrist) return out.set(wrist[0], wrist[1], wrist[2]);
  const p = av.root.position;
  let rx, rz;
  if (av.cut.visible) {
    const dx = camera.position.x - p.x, dz = camera.position.z - p.z, l = Math.hypot(dx, dz) || 1;
    rx = -dz / l; rz = dx / l;
  } else { rx = Math.sin(av.yaw); rz = Math.cos(av.yaw); }   // MuJoCo right (sin, -cos, 0) in three
  return out.set(p.x + rx * HAND_SIDE, p.y - HAND_DROP, p.z + rz * HAND_SIDE);
}

/* ------------------------------------------------------------------ avatars */
function labelSprite(name, color) {
  const c = document.createElement('canvas');
  const ctx = c.getContext('2d');
  const font = '600 34px system-ui, -apple-system, "Segoe UI", sans-serif';
  ctx.font = font;
  const w = Math.min(512, Math.ceil(ctx.measureText(name).width) + 72), h = 56;
  c.width = w; c.height = h;
  ctx.font = font;
  ctx.fillStyle = 'rgba(22,25,29,0.78)';
  ctx.beginPath();
  if (ctx.roundRect) ctx.roundRect(0, 0, w, h, h / 2); else ctx.rect(0, 0, w, h);
  ctx.fill();
  ctx.fillStyle = color; ctx.beginPath(); ctx.arc(28, h / 2, 10, 0, Math.PI * 2); ctx.fill();
  ctx.fillStyle = '#ffffff'; ctx.textBaseline = 'middle';
  ctx.fillText(name, 48, h / 2 + 1, w - 60);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, transparent: true, toneMapped: false }));
  s.scale.set(0.11 * w / h, 0.11, 1);
  return s;
}

function makeAvatar(peer) {
  const color = new THREE.Color(peer.color);
  const skin = new THREE.MeshStandardMaterial({ color, roughness: 0.55, metalness: 0 });
  const root = new THREE.Group();
  const torso = new THREE.Mesh(new THREE.CapsuleGeometry(0.19, 0.9, 6, 18), skin);
  torso.position.y = -0.9;                        // from ~1.55 m below the eye up to the neck
  const head = new THREE.Group();
  head.add(new THREE.Mesh(new THREE.SphereGeometry(0.165, 28, 18), skin));
  const visor = new THREE.Mesh(new THREE.BoxGeometry(0.2, 0.05, 0.04),
    new THREE.MeshStandardMaterial({ color: 0x1d232a, roughness: 0.3 }));
  visor.position.set(0, 0.02, -0.155);            // shows which way they face (the head turns, the video does not)
  head.add(visor);
  // The webcam plane hangs on its own pivot that turns about the vertical to face the viewer, so
  // a face is readable from any side; it sits just outside the head and torso radii.
  const face = new THREE.Group();
  const screen = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), new THREE.MeshBasicMaterial({ color: 0xffffff, toneMapped: false }));
  screen.position.set(0, 0, 0.2);                 // +Z: the side lookAt turns toward the viewer
  screen.visible = false;
  face.add(screen);
  // Their hologram: a life-size cut-out on a pivot of its own that, like the face, turns about the
  // vertical toward whoever looks. Shown instead of the capsule while they send one.
  const cut = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), holoMaterial());
  cut.visible = false;
  const stand = new THREE.Group();
  // Legs for a half-body cut-out (a low webcam sees only the top half): two plain capsules from
  // the cut-out's bottom edge to the floor, sized in `placeCut`.
  const legs = new THREE.Group();
  for (const x of [-0.1, 0.1]) {
    const leg = new THREE.Mesh(new THREE.CapsuleGeometry(0.075, 1, 4, 12), skin);
    leg.position.x = x;
    legs.add(leg);
  }
  legs.visible = false;
  stand.add(cut, legs);
  const label = labelSprite(peer.name, peer.color);
  label.position.y = LABEL_Y;
  // Draw order stays three's own (renderOrder 0: transparent things back to front, the room's
  // glass among them) until they have a body; then `setFaceMode` draws the face and name tag
  // after the splats.
  root.add(torso, head, face, stand, label);
  root.visible = false;                           // until their first pose arrives
  scene.add(root);
  return { root, torso, head, face, screen, cut, stand, legs, label, skin, sw: FACE_H * 4 / 3, sh: FACE_H,
           aspect: 4 / 3, fr: { ...HOLO_FRAMING },
           tp: new THREE.Vector3(), yaw: 0, pitch: 0, tyaw: 0, tpitch: 0, has: false,
           joints: null, jointsAt: 0 };            // their tracked upper body ("j"), if sent
}

// The receiving end of the hologram. One video carries both halves of each frame: colour on the
// left, the person mask as grey on the right (see "hologram"). The mask went through a video
// codec, so it is read as luma (what codecs keep best) and passed through a ramp that drops the
// blocky noise near 0 and 1 while keeping a soft edge. Both lookups stay a texel and a half clear
// of the seam, so filtering never mixes the halves. The bottom of the frame cuts the body, so it
// fades out, and a hair of fade at the other edges hides a hard frame line. The texture is
// sampled raw (video textures are uploaded without sRGB decoding), so colour comes out exactly as
// the face plane shows it. Output is premultiplied; near-transparent fragments are discarded so
// the depth written is the person's outline and later transparent things sort against it.
// On a full body only the head is shown: `crop` picks it out of the frame (u0, v0, u1, v1 in one
// half's image coordinates, top-down) and `opacity` fades it as they turn away. The defaults,
// (0, 0, 1, 1) and 1, are exactly the whole cut-out.
const HOLO_VERT = /* glsl */ `
varying vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}`;
const HOLO_FRAG = /* glsl */ `
uniform sampler2D map;
uniform float inset;
uniform float fade;
uniform vec4 crop;
uniform float opacity;
uniform vec4 oval;
varying vec2 vUv;
void main() {
  float x = clamp(mix(crop.x, crop.z, vUv.x), inset, 1.0 - inset) * 0.5;
  float y = 1.0 - mix(crop.y, crop.w, 1.0 - vUv.y);
  vec3 color = texture2D(map, vec2(x, y)).rgb;
  float m = dot(texture2D(map, vec2(x + 0.5, y)).rgb, vec3(0.299, 0.587, 0.114));
  float a = smoothstep(0.3, 0.7, m);
  a *= smoothstep(0.0, fade, vUv.y) * smoothstep(0.0, 0.02, 1.0 - vUv.y)
     * smoothstep(0.0, 0.03, vUv.x) * smoothstep(0.0, 0.03, 1.0 - vUv.x);
  if (oval.z > 0.0) a *= 1.0 - smoothstep(0.75, 1.0, length((vUv - oval.xy) / oval.zw));
  a *= opacity;
  if (a < 0.05) discard;
  gl_FragColor = vec4(color * a, a);
}`;

const HOLO_FADE = 0.22, HOLO_NECK_FADE = 0.3;     // bottom fade: the whole cut-out; a head on a body
// The live face on a body is only the face: a soft oval around it (centre x, y and radii, in the
// face plane's UV) on top of the person mask, so no shoulders, collar or ceiling come with it.
// The cut-out's crop spans 1.32 head heights from 0.12 above the crown, the plain webcam's 1.22.
const FACE_OVAL_CUT = new THREE.Vector4(0.5, 0.5, 0.42, 0.45), FACE_OVAL_SCREEN = [0.5, 0.46, 0.42, 0.46];
let faceOvalTex = null;
function faceOval() {
  if (faceOvalTex) return faceOvalTex;
  const c = document.createElement('canvas'); c.width = c.height = 128;
  const g = c.getContext('2d'), [cx, cy, rx, ry] = FACE_OVAL_SCREEN;
  const img = g.createImageData(128, 128);
  for (let y = 0; y < 128; y++) for (let x = 0; x < 128; x++) {
    const u = (x + 0.5) / 128, v = 1 - (y + 0.5) / 128;
    const d = Math.hypot((u - cx) / rx, (v - cy) / ry), a = 1 - smoothstep(0.75, 1, d);
    const i = 4 * (y * 128 + x);
    img.data[i] = img.data[i + 1] = img.data[i + 2] = Math.round(a * 255); img.data[i + 3] = 255;
  }
  g.putImageData(img, 0, 0);
  faceOvalTex = new THREE.CanvasTexture(c);
  return faceOvalTex;
}

function holoMaterial() {
  return new THREE.ShaderMaterial({
    uniforms: { map: { value: null }, inset: { value: 3 / (2 * HOLO_W) }, fade: { value: HOLO_FADE },
                crop: { value: new THREE.Vector4(0, 0, 1, 1) }, opacity: { value: 1 },
                oval: { value: new THREE.Vector4(0, 0, 0, 0) } },
    vertexShader: HOLO_VERT, fragmentShader: HOLO_FRAG,
    transparent: true, premultipliedAlpha: true, depthWrite: true,
  });
}

function disposeAvatar(av) {
  scene.remove(av.root);
  av.root.traverse((o) => {
    o.geometry?.dispose?.();
    for (const m of [].concat(o.material || [])) { m.map?.dispose?.(); m.dispose?.(); }
  });
}

/** What their video is (a webcam for the face plane, a packed cut-out for the hologram, or
 *  nothing yet) decides how they are drawn. Runs on every change of their video's size, which is
 *  also when a sender switches between the two. */
function updateAvatarScreen(peer) {
  const av = peer.avatar, v = peer.video;
  const show = !!(peer.media.camera && v && v.readyState >= 2 && v.videoWidth > 0);
  const packed = show && v.videoWidth / v.videoHeight >= HOLO_PACKED;
  if (show && !peer.tex) {
    peer.tex = new THREE.VideoTexture(v);
    peer.tex.colorSpace = THREE.SRGBColorSpace;
    av.screen.material.map = peer.tex;
    av.screen.material.needsUpdate = true;
    av.cut.material.uniforms.map.value = peer.tex;
  }
  if (packed) {
    av.aspect = v.videoWidth / 2 / v.videoHeight;
    av.cut.material.uniforms.inset.value = 3 / v.videoWidth;   // 1.5 texels, in one half's uv
  } else if (show) {
    const aspect = clamp(v.videoWidth / v.videoHeight, 0.5, 2);
    av.sw = Math.min(FACE_H * 4 / 3, FACE_H * aspect);   // FACE_H tall, no wider than 4:3
    av.sh = av.sw / aspect;
  }
  const was = av.cut.visible;
  av.screen.visible = show && !packed;
  av.cut.visible = packed;
  av.torso.visible = av.head.visible = !packed && !bodyShown(peer);
  if (was !== packed) renderPeople();
}

/** Where their head is in their cut-out, eased (it comes over the data channel in jumps). */
function easeFraming(peer, dt) {
  const av = peer.avatar, f = peer.framing || HOLO_FRAMING, fr = av.fr, a = smooth(3, dt);
  fr.top += (f.top - fr.top) * a; fr.head += (f.head - fr.head) * a; fr.cx += (f.cx - fr.cx) * a;
  return fr;
}

/** Life-size: the head HEAD_M tall (from where the sender says the head is in its frame), the
 *  eyes at the avatar's eye height, the head over the avatar's position, facing you. */
function placeCut(peer, dt) {
  const av = peer.avatar, fr = easeFraming(peer, dt);
  const f = peer.framing || HOLO_FRAMING;
  // Crown to hips is about 47% of standing height; trust it over the head when the hips are seen.
  const byHip = f.hip > fr.top + 0.2 ? HIP_FROM_CROWN / (f.hip - fr.top) : 0;
  const h = clamp(byHip || HEAD_M / fr.head, 0.45, 1.7), w = h * av.aspect;
  const eyes = fr.top + EYES_IN_HEAD * fr.head;   // the eyes' row, as a fraction from the image top
  av.cut.scale.set(w, h, 1);
  av.cut.position.set(clamp((0.5 - fr.cx) * w, -0.25 * w, 0.25 * w), h * (eyes - 0.5), 0);
  av.label.position.y = av.cut.position.y + h / 2 + 0.08;
  // Half body: legs from just inside the cut-out's bottom edge down to the floor.
  const bottom = av.cut.position.y - h / 2 + 0.05, gap = bottom + EYE;
  av.legs.visible = gap > 0.25;
  if (av.legs.visible) {
    av.legs.position.set(av.cut.position.x, bottom - gap / 2, -0.01);
    av.legs.scale.set(1, gap / 1.15, 1);
  }
  av.stand.lookAt(camera.position.x, av.root.position.y, camera.position.z);
}

/** `realDt` is the frame's real duration (up to 0.5 s). People are eased toward where the server
 *  says they are over real time, and a body's gait must see the distance its avatar moved over
 *  the time it really took: on a slow device a clamped frame time would make everyone lag behind
 *  their pose, sprint, and take seconds to settle their feet. */
function stepAvatars(dt, realDt = dt) {
  const a = smooth(AVATAR_SMOOTH, realDt), t = performance.now() / 1000;
  try { stepSelfBody(realDt, t); } catch (err) { console.info('my body', err); selfBody.state = 'failed'; }
  for (const peer of peers.values()) {
    const av = peer.avatar;
    if (!av.has) continue;
    av.root.position.lerp(av.tp, a);
    av.yaw += wrapAngle(av.tyaw - av.yaw) * a;
    av.pitch += (av.tpitch - av.pitch) * a;
    av.root.rotation.y = av.yaw - Math.PI / 2;
    av.head.rotation.x = clamp(av.pitch, -PITCH_LIMIT, PITCH_LIMIT) * 0.7;
    av.legs.visible = false;                       // a cut-out's stand-in legs; never under a body
    if (bodyShown(peer)) {
      try { stepBody(peer, realDt, t); continue; } catch (err) { sparkFailed(err); }
    }
    if (av.cut.visible) { placeCut(peer, dt); continue; }
    if (!av.screen.visible) { av.label.position.y = LABEL_Y; continue; }
    // Grow with distance (constant on-screen size from 1.5 m to ~4 m) so a face stays a face
    // across the room, and keep the name tag above it.
    const s = clamp(camera.position.distanceTo(av.root.position) / 1.5, 1, 2.5);
    av.screen.scale.set(av.sw * s, av.sh * s, 1);
    av.label.position.y = Math.max(LABEL_Y, av.sh * s / 2 + 0.1);
    av.face.lookAt(camera.position.x, av.root.position.y, camera.position.z);
  }
}

/* ------------------------------------------------------------------ bodies: other people, whole */
// Someone who made a body (see "making my body") is drawn as a 3D Gaussian-splat person, posed
// every frame (`stepBody`): their arms and head from their own pose tracker when they send it
// (the "j" in their state row), relaxed otherwise; their legs from the procedural gait, walking
// as their avatar moves; their live face (hologram or webcam) over the splat head while they
// face you, the splat head when they turn away. Each body is two SplatMeshes — the head apart, so
// it can fade on its own — skinned with Spark's SplatSkinning on the file's skeleton. The meshes
// sit in the scene with an identity transform: the skin transforms map the body's canonical
// frame straight to the world, so rest poses stay identity (Spark's own rest-pose convention
// rotates about the wrong point). Spark rule: never hide a splat mesh with `visible` or by
// removing it — Spark shows those only after its next (asynchronous) depth sort; `opacity` shows
// at once. Anything Spark cannot do here leaves everyone a capsule and hologram, as before.
const spark = { mod: null, sr: null, loading: null, failed: false, why: '' };
// How the one SparkRenderer draws every splat (the photoreal room and the bodies), on top of
// Spark 2.3.1's defaults. Keep it one JSON line: the browser scorer reads it from here
// (pipeline/evaluate/fidelity.py `room_call_spark_options`), so scores are what the call draws.
// maxStdDev sqrt(5) (Spark's default is sqrt(8)). maxPixelRadius 4096 (Spark's default 512):
// Spark shrinks any splat wider than this on screen, which cost the Eyeful room's short-trained
// splats 1.9-2.0 dB (B_5000 22.74 -> 24.65 dB at 4096, the same as no cap; 2048 gives 24.56).
// Frame rate is unchanged on atrium v2 at 1920x1080 (M4, Metal); the cap stays finite so a splat
// right in front of the camera cannot fill the screen (results/spark_cap/README.md).
const SPARK_OPTIONS = {"maxStdDev": 2.23606797749979, "maxPixelRadius": 4096};
const bodyTmp = { q: new THREE.Quaternion(), v: new THREE.Vector3(), w: new THREE.Vector3() };
let floorY = 0;                                    // three Y of the room's floor (manifest floor_z)

function newBody() {
  // `url` is the body on screen (or loading, when there is none); `pending` a new one loading
  // to replace it.
  return { state: 'none', url: null, pending: null, kind: '', note: '', gen: 0, building: false,
           meshes: null, skel: null, fade: 0, faceVis: 0, count: 0, faceMode: false };
}

/** Spark, once per page, and the one SparkRenderer every body draws through. */
function loadSpark() {
  if (spark.failed) return Promise.reject(new Error('full bodies unavailable: ' + spark.why));
  spark.loading ??= (async () => {
    const mod = await withTimeout(import('@sparkjsdev/spark'), 30000);
    const sr = new mod.SparkRenderer({ renderer, ...SPARK_OPTIONS });
    sr.renderOrder = 1;                            // splats first, then live faces and labels
    scene.add(sr);
    spark.mod = mod; spark.sr = sr;
    return mod;
  })().catch((err) => { sparkFailed(err); throw err; });
  return spark.loading;
}

/** Spark cannot run here (blocked CDN, no WebGL2, a shader it cannot compile…): every body goes,
 *  everyone is a capsule and hologram again, and the person is told once. */
function sparkFailed(err) {
  if (spark.failed) return;
  spark.failed = true;
  spark.why = String(err?.message || err);
  console.info('full bodies unavailable here:', err);
  for (const peer of peers.values()) {
    if (peer.body.meshes || peer.body.state === 'loading') { disposeBody(peer); peer.body.state = 'failed'; }
  }
  clearSplat();
  if (spark.sr) { scene.remove(spark.sr); try { spark.sr.dispose?.(); } catch { /* half made */ } spark.sr = null; }
  toast("Full bodies aren't available in this browser");
  renderPeople();
}

/* ------------------------------------------------------------------ the photoreal room (splats) */
// The scanned room as Gaussian splats (server splats.py, pipeline/splatroom): the static room in
// the world group (MuJoCo frame) and each movable object's splat under its body's node, in that
// body's frame, so the real chair moves when the physics moves it. The meshes stay underneath:
// they pick and block exactly as before. A movable body with a splat of its own is not drawn
// (`photoHidden`: its splat moves with it); the static room is drawn as a BACKDROP behind every
// splat, so where the scan has no splats (a blown-out window, a spot no photo saw) the plain
// textured room shows instead of the empty scene background. Bundles change on their own clock
// (the instant room, then sharper trained snapshots): the server says {"t": "splat"} and the new
// files load beside the old, then replace them.
//
// How the backdrop stays behind: the room's meshes and the scan's splats never line up exactly
// (wall splats sit a centimetre either side of the wall plane; a static table is a catalogue
// model, not the real one), so depth between the two cannot be trusted. The backdrop is drawn
// first (renderOrder BACKDROP_ORDER, ahead of everything opaque), then `depthCut` clears the depth
// buffer, then everything else: people, bodies without splats, and last the splats (Spark's
// renderer draws after the opaque meshes). So a splat is never hidden by, nor fights with, the
// backdrop, while people still hide the splats behind them. One render, no second pass: three
// sorts by renderOrder, and the clear happens in `depthCut`'s onBeforeRender. three draws every
// transparent material in a pass of its own after all opaque ones, whatever its renderOrder, so
// backdrop glass would land after the clear and blend over backdrop walls and furniture in front
// of it. So while in the backdrop, glass is made "opaque" to three (still alpha-blended, by
// CustomBlending): it sorts into the opaque pass at BACKDROP_GLASS, after the rest of the
// backdrop, and depth-tests against it before the clear.
// A transform trick (walls pushed out a few cm, polygonOffset) was not enough: furniture models
// stick out well past the real furniture, and polygonOffset is tiny at room distances.
const SPLAT_URL = /^splat\/[A-Za-z0-9_-]{1,64}\/[A-Za-z0-9_.-]{1,140}\.spz$/;
const BACKDROP_ORDER = -3, BACKDROP_GLASS = -2;    // before the depth clear (-1) and all else (0)
const photo = { want: true, gen: 0, v: null, created: null, stage: '', step: null, room: null, bodies: new Map(), retries: new Map(), capture: null, grabbable: new Map() };
const SPLAT_GLOW = [1.3, 1.45, 1.9];               // a picked body's splat: brighter, bluer (Spark `recolor`)
try { const s = sessionStorage.getItem('rc.photo'); if (s === '0') photo.want = false; } catch { /* storage blocked */ }
const depthCut = new THREE.Mesh(
  new THREE.BufferGeometry().setAttribute('position', new THREE.Float32BufferAttribute(new Float32Array(9), 3)),
  new THREE.MeshBasicMaterial({ colorWrite: false, depthWrite: false, depthTest: false }));
depthCut.renderOrder = BACKDROP_GLASS + 1;
depthCut.frustumCulled = false;                    // a zero-size triangle: always "in view"
depthCut.visible = false;
// gl.clear obeys the depth mask, and the last material drawn may have left it off.
depthCut.onBeforeRender = (r) => { r.state.buffers.depth.setMask(true); r.clearDepth(); };
scene.add(depthCut);

const photoShown = () => photo.want && !!photo.room;

function disposeSplat(mesh) {
  if (!mesh) return;
  mesh.parent?.remove(mesh);
  try { mesh.dispose?.(); } catch { /* already gone */ }
}

function clearSplat() {
  photo.gen++;
  disposeSplat(photo.room); photo.room = null;
  for (const m of photo.bodies.values()) disposeSplat(m);
  photo.bodies.clear();
  photo.grabbable = new Map();
  Object.assign(photo, { v: null, created: null, stage: '', step: null, capture: null });
  applyPhoto();
}

/** Body splats off their nodes (a version swap is about to dispose those nodes). */
function detachBodySplats() {
  for (const m of photo.bodies.values()) m.parent?.remove(m);
}

/** Body splats onto the nodes on screen, matched by body name (ids change between versions). */
function attachBodySplats() {
  if (!shown) return;
  for (const [name, m] of photo.bodies) {
    const rec = shown.bodies.get(shown.byName.get(name));
    if (rec) rec.node.add(m); else m.parent?.remove(m);
    // A new bundle's splat for the body held or hovered right now keeps its tint.
    glowSplat(m, !!rec && (rec.id === grab?.body || rec.id === hoverBody));
  }
  applyPhoto();
}

/** What one of the room's meshes is while the photoreal room is shown (`on`): 'hidden' under a
 *  movable body's own splat (it moves with the body), 'backdrop' for the static room (drawn
 *  behind every splat), else 'mesh' (a body with no splat of its own, or no photoreal room). */
function meshRole(o, on) {
  if (!on) return 'mesh';
  const id = o.userData.bodyId;
  if (id === undefined) return BACKDROP ? 'backdrop' : 'hidden';
  return photo.bodies.has(shown?.bodies.get(id)?.name) ? 'hidden' : 'mesh';
}

/** A mesh into the backdrop (drawn before the depth clear) or back. Glass (a transparent
 *  material) is made opaque to three's sorting but keeps blending as before (see BACKDROP_GLASS),
 *  so it is drawn before the clear too; its originals are kept in `userData.glass0` (a material
 *  can be shared by several meshes) and put back when it leaves. Whatever it writes to depth
 *  there is cleared before the splats, so they show through the window. */
function setBackdrop(o, on) {
  let glass = false;
  for (const m of [].concat(o.material)) {
    if (!m) continue;
    const was = m.userData.glass0;
    if (on && !was && m.transparent) {
      const keep = ['transparent', 'blending', 'blendEquation', 'blendSrc', 'blendDst',
        'blendSrcAlpha', 'blendDstAlpha'];
      m.userData.glass0 = Object.fromEntries(keep.map((k) => [k, m[k]]));
      // three's NormalBlending, written out: a non-NormalBlending material is never forced opaque.
      Object.assign(m, {
        transparent: false, blending: THREE.CustomBlending, blendEquation: THREE.AddEquation,
        blendSrc: m.premultipliedAlpha ? THREE.OneFactor : THREE.SrcAlphaFactor,
        blendDst: THREE.OneMinusSrcAlphaFactor, blendSrcAlpha: THREE.OneFactor,
        blendDstAlpha: THREE.OneMinusSrcAlphaFactor, needsUpdate: true,
      });
    } else if (!on && was) {
      Object.assign(m, was, { needsUpdate: true });
      delete m.userData.glass0;
    }
    glass ||= !!m.userData.glass0;
  }
  o.renderOrder = on ? (glass ? BACKDROP_GLASS : BACKDROP_ORDER) : 0;
}

/** Meshes drawn, hidden or drawn as the backdrop (`meshRole`). Splats are faded with `opacity`,
 *  never `visible` (Spark shows a re-shown mesh only after its next sort). */
function applyPhoto() {
  const on = photoShown();
  if (photo.room) photo.room.opacity = on ? 1 : 0;
  for (const m of photo.bodies.values()) m.opacity = on ? 1 : 0;
  let backdrop = false;
  sceneRoot?.traverse((o) => {
    if (!o.isMesh) return;
    const role = meshRole(o, on);
    o.visible = role !== 'hidden';
    o.userData.photoHidden = role === 'hidden';
    setBackdrop(o, role === 'backdrop');
    backdrop ||= role === 'backdrop';
  });
  depthCut.visible = backdrop;                     // no backdrop, no clear: depth as it always was
  showStageTag();
  const btn = $('photoBtn');
  if (btn) {
    btn.hidden = !photo.room;
    btn.setAttribute('aria-pressed', String(on));
    btn.title = photo.room ? `Photoreal room${photo.stage ? ` (${photo.stage}${photo.step ? ` ${photo.step}` : ''})` : ''}` : 'Photoreal room';
  }
}

/** Fetch the bundle for the version on screen; load what changed; swap it in whole. */
async function refreshSplat() {
  if (!shown?.v || spark.failed) return;
  const gen = ++photo.gen, v = shown.v;
  // No bundle for this version, so none of another version's stays over its meshes (it may be
  // another room's); what this version already shows stays, unless a 404 says it has none.
  const failed = (none = false) => {
    if (gen === photo.gen && photo.room && (none || photo.v !== v)) clearSplat();
  };
  let man;
  try {
    const res = await fetch('splat.json?v=' + encodeURIComponent(v), { cache: 'no-cache' });
    if (gen !== photo.gen) return;
    if (!res.ok) { failed(res.status === 404); return; }
    man = await res.json();
  } catch (err) { console.warn('splat manifest', err); failed(); return; }
  if (gen !== photo.gen) return;
  if (!man || typeof man.room !== 'string' || !SPLAT_URL.test(man.room)) { failed(); return; }
  if (photo.v === v && photo.created === man.created) return;
  const entries = Object.entries(man.bodies || {}).filter(([n, u]) => typeof n === 'string' && typeof u === 'string' && SPLAT_URL.test(u));
  let SPARK;
  try { SPARK = await loadSpark(); } catch { failed(); return; }
  const made = [];
  const load = async (url) => {
    // Not raycastable: picking is the meshes' job, and Spark would test every splat of every body
    // on each hover pick (opacity 0 or not) only for pick() to drop the hits.
    const mesh = new SPARK.SplatMesh({ url, raycastable: false });
    made.push(mesh);
    mesh.opacity = 0;
    await mesh.initialized;
    return mesh;
  };
  try {
    const room = await load(man.room);
    const loaded = await Promise.all(entries.map(async ([name, url]) => [name, await load(url)]));
    if (gen !== photo.gen || shown?.v !== v) { made.forEach(disposeSplat); return; }
    const first = !photo.room;
    disposeSplat(photo.room);
    for (const m of photo.bodies.values()) disposeSplat(m);
    photo.room = room; world.add(room);
    photo.bodies = new Map(loaded);
    photo.grabbable = new Map(Object.entries(man.grabbable && typeof man.grabbable === 'object' ? man.grabbable : {})
      .filter(([n, ok]) => typeof n === 'string' && typeof ok === 'boolean'));
    Object.assign(photo, { v, created: man.created ?? null, stage: String(man.stage || ''), step: man.step ?? null,
                           capture: captureSpots(man.capture) });
    attachBodySplats();
    applySplatView(man);
    if (first && photo.want) toast('Photoreal room on (P switches)');
  } catch (err) {
    made.forEach(disposeSplat);
    console.warn('the photoreal room could not be loaded:', err?.message || err);
    failed();
    retrySplat(photo.gen, v);                      // after failed(), which may have cleared
  }
}

/** Where the scan's photos were taken (the bundle's `capture`: room frame, Z up, metres) as
 *  [x, y] on the floor plan, or null when the bundle has none worth using. */
function captureSpots(list) {
  if (!Array.isArray(list)) return null;
  const spots = list.slice(0, 400).filter((p) => finite(p) && p.length === 3).map((p) => [p[0], p[1]]);
  return spots.length ? spots : null;
}

/** A download that failed on a flaky connection is tried again (5 s, 15 s, 45 s) rather than
 *  leaving the room without its photoreal layer for good; a newer refresh or room cancels it. */
function retrySplat(gen, v) {
  const n = photo.retries.get(v) || 0;
  if (n >= 3) return;
  photo.retries.set(v, n + 1);
  setTimeout(() => { if (gen === photo.gen && shown?.v === v && !photo.room) refreshSplat(); },
    5000 * 3 ** n);
}

// ?debug=1: a read-only view of what this page shows, and a camera that can be put exactly
// somewhere (MuJoCo coordinates) — for end-to-end checks and for the paper's figures. Nothing
// here is sent to the server.
if (params.get('debug') === '1') {
  window.__roomcall = {
    photo: () => ({
      shown: photoShown(), stage: photo.stage, step: photo.step, v: photo.v,
      bodies: [...photo.bodies.keys()],
      attached: [...photo.bodies].filter(([, m]) => m.parent && m.parent !== world).map(([n]) => n),
      backdrop: depthCut.visible, capture: photo.capture?.length ?? 0, walkZone: !walker.free,
    }),
    pilots: () => [...peers.values()].map((p) => {
      const sk = p.body?.skel, pl = sk?.pilot, o = sk?.out;
      return { id: p.id, name: p.name, state: p.body?.state, action: p.action, sitW: pl?.sitW, leanW: pl?.leanW, gestW: pl?.gestW,
               mode: pl?.mode, mocap: !!pl?.mover, hands: pl ? { l: pl.hand.l.w, r: pl.hand.r.w } : null, aimW: pl?.aimW, gazeW: pl?.gazeW,
               intent: p.intent, handAt: p.handAt || null,
               pos: pl?.pos, pelvis: o ? [o.p[0], o.p[1], o.p[2]] : null,
               ankles: o ? [[o.p[21], o.p[22], o.p[23]], [o.p[24], o.p[25], o.p[26]]] : null,
               knees: o ? [[o.p[12], o.p[13], o.p[14]], [o.p[15], o.p[16], o.p[17]]] : null, floorY };
    }),
    bodies: () => [...(shown?.bodies.values() || [])].map((b) => ({
      id: b.id, name: b.name, p: b.node.position.toArray() })),   // nodes live in the MuJoCo frame
    look(from, at) {
      const a = mjToThree(...from), b = mjToThree(...at), d = b.clone().sub(a);
      walker.free = true;                          // exactly there: the walk zone stops applying
      walker.pos.copy(a); walker.vel.set(0, 0, 0);
      walker.yaw = Math.atan2(-d.z, d.x);
      walker.pitch = Math.asin(clamp(d.y / Math.max(d.length(), 1e-6), -1, 1));
      return true;
    },
    setPhoto(on) { if (photo.want !== !!on) togglePhoto(); return photoShown(); },
    setWalkZone(on) { walker.free = !on; return !walker.free; },   // look() turns it off
    // Other people (three world): where each stands and their body's joints; faceThem puts this
    // camera at eye height `dist` m in front of the first of them, looking at them.
    people: () => [...peers.values()].map((p) => {
      const out = p.body?.skel?.out, r = p.avatar.root.position, at = (j) => out && [0, 1, 2].map((c) => out.p[3 * j + c]);
      return { name: p.name, root: r.toArray(), floorY, body: p.body?.state, faceVis: p.body?.faceVis,
               cut: p.avatar.cut.visible, screen: p.avatar.screen.visible,
               video: p.video ? [p.video.videoWidth, p.video.videoHeight, p.video.readyState] : null,
               pelvis: at(0), head: at(15), ankles: out && [at(7), at(8)],
               lam: p.body?.lam ? { n: p.body.lam.head.n, fade: p.body.lam.fade, k: p.body.lam.k,
                                     pos: p.body.lam.mesh.position.toArray(),
                                     w: Array.from(p.body.lam.w).map((x) => Math.round(x * 100) / 100) } : null,
               faceAge: p.faceAt ? Math.round(performance.now() - p.faceAt) : null };
    }),
    pitch(p) { walker.pitch = clamp(+p || 0, -PITCH_LIMIT, PITCH_LIMIT); return walker.pitch; },
    // Hands without a camera: one tracker result, as hand_worker.js gives it ([{image: 63 numbers,
    // world: 63, right}], W x H pixels), and my distance from the camera as the pose tracker would.
    feedHands(list, W = 640, H = 480, bodyZ = HAND_BODY_Z) {
      handTrack.bodyZ = bodyZ; handTrack.bodyAt = performance.now();
      onHands(list.map((h) => ({ image: Float32Array.from(h.image), world: Float32Array.from(h.world), right: !!h.right })),
              W, H, performance.now());
      return [...handTrack.hands.values()].map((h) => ({ key: h.key, grip: +h.grip.toFixed(2), closed: h.closed,
        depth: +h.depth.toFixed(2), z: +h.z.toFixed(3), sx: Math.round(h.sx), sy: Math.round(h.sy),
        hit: h.hit && { body: h.hit.body, d: +h.hit.distance.toFixed(2) }, near: h.near, held: isHandGrab(h) }));
    },
    hands: () => ({ state: handTrack.state, frames: handTrack.frames, ms: +handTrack.ms.toFixed(1), why: handTrack.why,
                    bodyZ: +handTrack.bodyZ.toFixed(2), n: handTrack.hands.size, grab: grab && { body: grab.body, by: grab.pointerId } }),
    self: () => ({ state: selfBody.state, fade: selfBody.fade, standin: third.me ? third.me.mat.visible : null }),
    // An expression on every realistic head ({jawOpen: 1, ...}), or null for the live ones.
    setFace(o) {
      debugFaceW = o ? Float32Array.from(ARKIT, (n) => +o[n] || 0) : null;
      return !!debugFaceW;
    },
    parts(o) { debugParts = o || null; return debugParts; },
    face: () => ({ state: faceTrack.state, frames: faceTrack.frames, why: faceTrack.why,
                   w: Object.fromEntries(ARKIT.map((n, k) => [n, Math.round(faceTrack.w[k] * 100) / 100]).filter(([, v]) => v > 0.05)) }),
    faceThem(dist = 2.2, turn = 0) {              // turn: radians around them from their front
      const p = [...peers.values()][0];
      if (!p) return false;
      const r = p.avatar.root.position, yaw = p.avatar.yaw + Math.PI / 2 + turn;
      walker.free = true; walker.vel.set(0, 0, 0);
      walker.pos.set(r.x + Math.sin(yaw) * dist, floorY + EYE, r.z + Math.cos(yaw) * dist);
      walker.yaw = Math.atan2(-(r.z - walker.pos.z), r.x - walker.pos.x);
      walker.pitch = 0;
      return walker.pos.toArray();
    },
  };
}

function togglePhoto() {
  photo.want = !photo.want;
  try { sessionStorage.setItem('rc.photo', photo.want ? '1' : '0'); } catch { /* storage blocked */ }
  applyPhoto();
}

const bodyShown = (peer) => peer?.body?.state === 'ready' && !!peer.body.skel;

/** A body joint's world position (three space), or null. */
function bodyJoint(peer, j) {
  const out = bodyShown(peer) ? peer.body.skel.out : null;
  return out && peer.avatar.has ? [out.p[3 * j], out.p[3 * j + 1], out.p[3 * j + 2]] : null;
}

function perAvatarSplats() {
  return softwareGL() ? BODY_SPLATS.software : LOW_MEMORY ? BODY_SPLATS.lowMemory : BODY_SPLATS.desktop;
}

/** What the server says about a peer's body (welcome, join, or an "avatar" message). */
function onPeerAvatar(peer, info) {
  const b = peer.body;
  switch (info?.status) {
    case 'building':
      b.building = true;
      if (b.state === 'none' || b.state === 'failed') b.state = 'building';
      break;
    case 'ready':
      b.building = false;
      if (typeof info.url !== 'string' || !AVATAR_URL.test(info.url)) break;
      b.note = typeof info.note === 'string' ? info.note.slice(0, 200) : '';
      if (bodyShown(peer)) {
        if (info.url === b.url) { if (b.pending) { b.gen++; b.pending = null; } }   // keep this one
        else if (info.url !== b.pending) loadBody(peer, info.url, info.kind);
      } else if (b.state !== 'loading' || info.url !== b.url) loadBody(peer, info.url, info.kind);
      if (typeof info.head === 'string' && HEAD_URL.test(info.head) && info.head !== b.headUrl) loadHead(peer, info.head);
      break;
    case 'failed':
      b.building = false;
      if (b.state === 'building') b.state = 'failed';
      break;
    case 'none':
      disposeBody(peer);
      Object.assign(b, { state: 'none', url: null, pending: null, kind: '', building: false });
      break;
    default: return;
  }
  renderPeople();
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/** One load at a time per peer: a newer url (or the peer leaving) abandons an older one. A
 *  failure is retried once after BODY_RETRY_MS. Someone without a body stays a capsule while
 *  theirs loads, and after it fails. Someone who has one keeps it on, posed and moving, while
 *  their new one loads (`b.pending`); `installBody` swaps it in, and if it cannot be loaded they
 *  keep the one they have — never a frozen body left behind. */
async function loadBody(peer, url, kind) {
  const b = peer.body, gen = ++b.gen;
  if (bodyShown(peer)) b.pending = url;
  else Object.assign(b, { state: 'loading', url, kind: String(kind || ''), pending: null });
  renderPeople();
  for (let attempt = 0; ; attempt++) {
    try {
      const mod = await loadSpark();
      if (gen !== b.gen) return;
      const res = await fetch(url, { cache: 'force-cache' });   // an avatar file never changes
      if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
      const buf = await res.arrayBuffer();
      if (gen !== b.gen || peers.get(peer.id) !== peer) return;
      installBody(peer, mod, fitHeight(parseAvatar(buf)));
      Object.assign(b, { url, kind: String(kind || ''), pending: null });
      return;
    } catch (err) {
      if (gen !== b.gen) return;
      if (spark.failed) { b.pending = null; b.state = 'failed'; renderPeople(); return; }
      if (attempt === 0) { await sleep(BODY_RETRY_MS); if (gen !== b.gen) return; continue; }
      console.warn(`the body of ${peer.name} could not be loaded:`, err?.message || err);
      b.pending = null;
      if (!bodyShown(peer)) b.state = 'failed';    // someone with a body keeps the one they have
      renderPeople();
      return;
    }
  }
}

let debugFaceW = null;                             // ?debug=1: an expression forced on every head
const BODY_UNDER_LAM = 0.13;                       // m: LAM's head is whole down to this under the eyes
let debugParts = null;                             // ?debug=1: {body, head, lam} false hides that part
/** A peer's realistic head (LAMH). Kept across body swaps; gone with `disposeBody`. */
async function loadHead(peer, url) {
  const b = peer.body;
  b.headUrl = url;
  try {
    const mod = await loadSpark();
    const res = await fetch(url, { cache: 'force-cache' });
    if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
    const head = parseLamh(await res.arrayBuffer());
    if (b.headUrl !== url || peers.get(peer.id) !== peer) return;
    disposeLam(b);
    const lm = makeLamMesh(mod, head);
    lm.mesh.opacity = 0;
    lm.mesh.userData.rcBody = peer.id;
    lm.fade = 0; lm.k = 0;
    scene.add(lm.mesh);
    b.lam = lm;
  } catch (err) {
    if (b.headUrl === url) b.headUrl = null;
    console.warn(`the head of ${peer.name} could not be loaded:`, err?.message || err);
  }
}

function disposeLam(b) {
  const lm = b.lam;
  if (!lm) return;
  scene.remove(lm.mesh);
  try { lm.mesh.dispose(); lm.packed.dispose?.(); } catch (err) { console.info('disposing a head', err); }
  b.lam = null;
}

/** The realistic head on the body: LAM's eyes on the body's eyes, turned with the body's Head
 *  joint, sized so eyes-to-crown matches the body's own head; its expression eased toward the
 *  sender's latest 52 weights (neutral when they stop coming). */
function placeLamHead(peer, dt, q15, eyes, on) {
  const b = peer.body, lm = b.lam, sk = b.skel;
  lm.fade += ((on ? 1 : 0) - lm.fade) * (1 - Math.exp(-dt / FACE_TAU));
  lm.mesh.opacity = b.fade * lm.fade;
  if (!lm.k) {
    const mine = lm.head.top - lm.head.eyes[1], theirs = sk.crownOverEyes;
    lm.k = theirs > 0.03 && mine > 0.03 ? clamp(theirs / mine, 0.8, 1.3) : 1;
  }
  const fresh = peer.faceW && performance.now() - (peer.faceAt || 0) < FACE_STALE_MS;
  const a = 1 - Math.exp(-dt / FACE_EASE_S);
  const src = debugFaceW || (fresh ? peer.faceW : null);
  for (let k = 0; k < lm.w.length; k++) lm.w[k] += ((src ? src[k] : 0) - lm.w[k]) * a;
  if (lm.fade > 0.01 && spark.mod) deformLam(spark.mod, lm, lm.w);
  const q = lm.mesh.quaternion.set(q15[0], q15[1], q15[2], q15[3]), k = lm.k;
  const e = bodyTmp.v.set(lm.head.eyes[0] * k, lm.head.eyes[1] * k, lm.head.eyes[2] * k).applyQuaternion(q);
  lm.mesh.position.copy(eyes).sub(e);
  lm.mesh.scale.setScalar(k);
}

/** Every body stands PERSON_HEIGHT tall, the height the camera's eyes are at too: one photo (a
 *  webcam that sees head and shoulders) says nothing about how tall someone really is, and a model
 *  that guesses 1.62 m or 1.95 m would make people look past each other. The body is scaled about
 *  its canonical origin (splat centres, splat sizes, rest joints and floor together), so the gait
 *  still puts its soles on the floor (`Gait` reads the scaled rest and floor). */
function fitHeight(av) {
  const h = av.height > 0.5 ? av.height : NaN, k = PERSON_HEIGHT / h;
  if (!Number.isFinite(k) || Math.abs(k - 1) < 1e-3) return av;
  for (const a of [av.positions, av.scales, av.rest]) for (let i = 0; i < a.length; i++) a[i] *= k;
  av.floorY *= k; av.height = PERSON_HEIGHT; av.fitScale = k;
  return av;
}

/** One SplatMesh of the splats `idx` (a subset of a prefix of the file), skinned. */
const SPLAT_ENCODING = { lnScaleMin: -10, lnScaleMax: -1 };   // 4.5e-5 .. 0.37 m
const IQ = new THREE.Quaternion(), ZERO = new THREE.Vector3();
function makeMesh(SPARK, av, idx, scaleK) {
  const n = idx.length, { maxSplats } = SPARK.utils.getTextureSize(n);   // padded: it rounds to 2048s
  const packedArray = new Uint32Array(maxSplats * 4);
  const P = av.positions, S = av.scales, R = av.rotations, C = av.colors, enc = SPLAT_ENCODING;
  idx.forEach((i, k) => SPARK.setPackedSplat(packedArray, k, P[3 * i], P[3 * i + 1], P[3 * i + 2],
    S[3 * i] * scaleK, S[3 * i + 1] * scaleK, S[3 * i + 2] * scaleK, R[4 * i], R[4 * i + 1], R[4 * i + 2], R[4 * i + 3],
    C[4 * i + 3] / 255, C[4 * i] / 255, C[4 * i + 1] / 255, C[4 * i + 2] / 255, enc));
  const packed = new SPARK.PackedSplats({ packedArray, numSplats: n, splatEncoding: enc });
  const mesh = new SPARK.SplatMesh({ packedSplats: packed, splatEncoding: enc,
    lod: false, enableLod: false, raycastable: false, editable: false });
  const sk = new SPARK.SplatSkinning({ mesh, numSplats: n, numBones: av.names.length });
  idx.forEach((i, k) => { for (let c = 0; c < 4; c++) sk.skinData[4 * k + c] = av.skin[4 * i + c]; });
  sk.skinTexture.needsUpdate = true;
  for (let j = 0; j < av.names.length; j++) sk.setBoneQuatPos(j, IQ, ZERO);   // zeros would be NaN
  sk.updateBones();
  mesh.skinning = sk; mesh.updateGenerator();
  return { mesh, sk, packed, n };
}

/** A parsed body file -> this peer's two meshes and skeleton (replacing any body it had). */
function installBody(peer, SPARK, av) {
  const b = peer.body;
  disposeBodyMeshes(b);
  const n = Math.min(av.count, perAvatarSplats());
  const scaleK = Math.min(2.5, Math.sqrt(av.count / n));   // a thinned body stays covered
  // The head part (it fades out under a realistic or video face) is the splats skinned to the
  // head, plus anything of the body's as high as LAM's own head reaches (`BODY_UNDER_LAM` under
  // the eyes): LHM skins the lower back of the head and the hair at the nape to the neck, and
  // those showed as a dark smudge behind the realistic head.
  const head = headMask(av.skin, n), bodyIdx = [], headIdx = [];
  const R = av.rest, eyeY = av.names.length >= 25 ? (R[3 * 23 + 1] + R[3 * 24 + 1]) / 2 : R[3 * 15 + 1] + 0.08;
  for (let i = 0; i < n; i++) (head[i] || av.positions[3 * i + 1] > eyeY - BODY_UNDER_LAM ? headIdx : bodyIdx).push(i);
  let meshes;
  try {
    meshes = { body: bodyIdx.length ? makeMesh(SPARK, av, bodyIdx, scaleK) : null,
               head: headIdx.length ? makeMesh(SPARK, av, headIdx, scaleK) : null };
  } catch (err) { sparkFailed(err); throw err; }
  for (const m of [meshes.body, meshes.head]) {
    if (!m) continue;
    m.mesh.opacity = 0;                            // fades in once posed (`stepBody`)
    m.mesh.userData.rcBody = peer.id;
    scene.add(m.mesh);
  }
  const J = av.names.length, rows = [];
  for (let j = 0; j < J; j++) rows.push([av.rest[3 * j], av.rest[3 * j + 1], av.rest[3 * j + 2]]);
  // Where the eyes are from the Head joint: the file's own eye joints when it has them.
  const eyeOff = J >= 25
    ? [0, 1, 2].map((c) => (rows[23][c] + rows[24][c]) / 2 - rows[15][c])
    : [0, 0.08, 0.09];
  const upper = {};
  for (const j of SENT) upper[j] = QI();
  let crown = -Infinity;
  for (const i of headIdx) crown = Math.max(crown, av.positions[3 * i + 1]);
  const crownOverEyes = crown - (rows[15][1] + eyeOff[1]);
  b.skel = { J, parents: av.parents, rest: av.rest, floorY: av.floorY, eyeOff, upper, out: null, crownOverEyes, rows, pilot: null,
             ankleH: rows[7][1] - av.floorY, g: null };
  b.meshes = meshes;
  if (b.lam) b.lam.k = 0;                         // re-fit the head to this body
  b.count = n; b.fade = 0; b.faceVis = 0;
  b.state = 'ready';
  setFaceMode(peer, true);
  updateAvatarScreen(peer);
  renderPeople();
}

function disposeBodyMeshes(b) {
  for (const m of [b.meshes?.body, b.meshes?.head]) {
    if (!m) continue;
    scene.remove(m.mesh);
    try {
      m.mesh.dispose(); m.sk.skinTexture.dispose(); m.sk.boneTexture.dispose(); m.packed.dispose?.();
    } catch (err) { console.info('disposing a body', err); }
  }
  b.meshes = null; b.skel = null;
}

/** A peer's body gone (left, replaced elsewhere, Spark failed): back to capsule and hologram. */
function disposeBody(peer) {
  const b = peer.body;
  b.gen++;                                         // abandons a load in flight
  b.pending = null;
  disposeBodyMeshes(b);
  disposeLam(b); b.headUrl = null;
  if (b.state === 'ready' || b.state === 'loading') b.state = 'none';
  setFaceMode(peer, false);
  updateAvatarScreen(peer);
}

/** The live face as a head on a body, or as the whole cut-out / webcam plane it is otherwise.
 *  On a body the face and the name tag are drawn after the splats (Spark's renderer is
 *  renderOrder 1), so the face shows over the splat head; off a body they go back to 0, so a
 *  hologram behind the room's glass is drawn behind it, tinted, as before bodies existed. Known
 *  limits of drawing in that order: a body's live face shows over another body standing in
 *  front of it, and a body behind glass shows over the glass (the splats come after the room's
 *  transparent surfaces too). */
function setFaceMode(peer, on) {
  const av = peer.avatar, b = peer.body;
  if (b.faceMode === on) return;
  b.faceMode = on;
  av.screen.renderOrder = av.cut.renderOrder = on ? 2 : 0;
  av.label.renderOrder = on ? 3 : 0;
  const u = av.cut.material.uniforms;
  u.fade.value = on ? HOLO_NECK_FADE : HOLO_FADE;
  if (on) u.oval.value.copy(FACE_OVAL_CUT); else u.oval.value.set(0, 0, 0, 0);
  av.screen.material.alphaMap = on ? faceOval() : null;
  if (!on) {
    u.crop.value.set(0, 0, 1, 1); u.opacity.value = 1;
    av.stand.position.set(0, 0, 0); av.face.position.set(0, 0, 0);
    av.cut.position.z = 0; av.screen.position.set(0, 0, 0.2);
    av.label.position.y = LABEL_Y;
    if (peer.tex) { peer.tex.offset.set(0, 0); peer.tex.repeat.set(1, 1); }   // the whole webcam again
  }
  av.screen.material.transparent = on;             // it fades with the head turning away
  av.screen.material.opacity = 1;
  av.screen.material.needsUpdate = true;
}

/** A room body's centre in three space, by name (an action's object), or null. */
function bodyWorld(name) {
  const id = shown?.byName?.get(name), b = id !== undefined ? bodies.get(id) : null;
  return b ? b.node.getWorldPosition(new THREE.Vector3()).toArray() : null;
}

/** One frame of a body (§2.4 of the contract): gait, upper body, forward kinematics, the bones of
 *  both meshes; then the live face and the name tag on it. */
function stepBody(peer, dt, t) {
  const av = peer.avatar, b = peer.body, sk = b.skel;
  // AvatarPilot (pilot.js): the action's place and pose, blended with the one-to-one tracking.
  if (!sk.pilot || (motions && !sk.pilot.mover)) sk.pilot = new Pilot(sk, motions);
  const target = (av.joints && unpackJoints(av.joints)) || relaxedUpperBody(av.pitch);
  const k = smooth(UPPER_SMOOTH, dt);
  for (const j of SENT) sk.upper[j] = qSlerp(sk.upper[j], target[j] || QI(), k);
  const act = peer.action, giver = act?.g?.k === 'take' ? peers.get(act.g.from) : null;
  const res = sk.pilot.frame(dt, {
    tracked: [av.root.position.x, floorY, av.root.position.z], trackedYaw: av.yaw + Math.PI / 2, act,
    age: (performance.now() - lastStateAt) / 1000, floorY, upper: sk.upper, trackedOn: !!av.joints,
    intent: peer.intent, hold: act?.hold ? peer.handAt : null, giving: giver?.handAt || null,
    objAt: (name) => bodyWorld(name), time: t,
  });
  const g = res;
  sk.g = g;
  const { q, v } = bodyTmp, out = sk.out;
  peer.bodyHead = [out.p[45], out.p[46], out.p[47]];
  for (const m of [b.meshes.body, b.meshes.head]) {
    if (!m) continue;
    for (let j = 0; j < sk.J; j++) {
      m.sk.setBoneQuatPos(j, q.fromArray(out.sq, 4 * j), v.fromArray(out.st, 3 * j));
    }
    m.sk.updateBones();
  }
  b.fade = Math.min(1, b.fade + dt / BODY_FADE_S);
  // The eyes, and where the head faces.
  const q15 = [out.q[60], out.q[61], out.q[62], out.q[63]];   // x y z w
  const e = qRot(q15, sk.eyeOff), fwd = qRot(q15, [0, 0, 1]);
  const eyes = bodyTmp.w.set(out.p[45] + e[0], out.p[46] + e[1], out.p[47] + e[2]);
  const lamOn = !!b.lam && !faceOpts.video;
  if (b.lam) placeLamHead(peer, dt, q15, eyes, lamOn);
  placeBodyFace(peer, dt, eyes, fwd, lamOn);
  if (b.meshes.body) b.meshes.body.mesh.opacity = b.fade;
  if (b.meshes.head) b.meshes.head.mesh.opacity = b.fade * (1 - b.faceVis) * (1 - (b.lam ? b.lam.fade : 0));
  if (debugParts) {                                // ?debug=1 `parts`: one part on its own
    if (b.meshes.body) b.meshes.body.mesh.visible = debugParts.body !== false;
    if (b.meshes.head) b.meshes.head.mesh.visible = debugParts.head !== false;
    if (b.lam) b.lam.mesh.visible = debugParts.lam !== false;
  }
  av.root.updateMatrixWorld();
  av.label.position.copy(av.root.worldToLocal(v.set(out.p[45], out.p[46] + LABEL_OVER_HEAD, out.p[47])));
}

/** Their live face on the body: the hologram cropped to the head, or the webcam plane, with its
 *  eye row on the body's eyes, a little toward you, turned to face you — shown while their head
 *  faces you, faded out (and the splat head in) as they turn away. */
function placeBodyFace(peer, dt, eyes, fwd, lamOn = false) {
  const av = peer.avatar, b = peer.body;
  const live = (av.cut.visible || av.screen.visible) && !lamOn;
  if (lamOn) { av.cut.material.uniforms.opacity.value = 0; av.screen.material.opacity = 0; }
  const dx = camera.position.x - eyes.x, dz = camera.position.z - eyes.z;
  const fl = Math.hypot(fwd[0], fwd[2]), cl = Math.hypot(dx, dz);
  const ang = fl > 1e-6 && cl > 1e-6 ? Math.acos(clamp((fwd[0] * dx + fwd[2] * dz) / (fl * cl), -1, 1)) : 0;
  const want = live && !faceBlocked(peer, eyes) ? 1 - smoothstep(FACE_SHOW_DEG * Math.PI / 180, FACE_HIDE_DEG * Math.PI / 180, ang) : 0;
  b.faceVis += (want - b.faceVis) * (1 - Math.exp(-dt / FACE_TAU));
  if (!live) return;
  av.root.updateMatrixWorld();
  const at = av.root.worldToLocal(bodyTmp.v.copy(eyes));
  if (av.cut.visible) {
    const fr = easeFraming(peer, dt), u = av.cut.material.uniforms;
    const v0 = clamp(fr.top - 0.12 * fr.head, 0, 1), v1 = clamp(fr.top + 1.2 * fr.head, 0, 1);
    const hw = 0.475 * fr.head / av.aspect;          // in one half's width: head * H/W
    const u0 = clamp(fr.cx - hw, 0, 1), u1 = clamp(fr.cx + hw, 0, 1);
    u.crop.value.set(u0, v0, u1, v1);
    u.opacity.value = b.faceVis;
    const h = Math.max(0.05, (v1 - v0) / fr.head * HEAD_M);
    const w = h * (u1 - u0) / Math.max(1e-3, v1 - v0) * av.aspect;
    const eyeRow = (fr.top + EYES_IN_HEAD * fr.head - v0) / Math.max(1e-3, v1 - v0);   // from the crop's top
    av.cut.scale.set(w, h, 1);
    av.cut.position.set(0, h * (eyeRow - 0.5), FACE_PUSH);
    av.stand.position.copy(at);
    av.stand.lookAt(camera.position.x, eyes.y, camera.position.z);
  } else {
    // The plain webcam: cropped to the head where a laptop webcam has it (or where the sender says),
    // life-size, its eye row on the body's eyes; never the whole frame hung over the chest.
    const fr = easeFraming(peer, dt), aspect = clamp(av.sw / av.sh, 0.5, 2);
    const v0 = clamp(fr.top - 0.12 * fr.head, 0, 1), v1 = clamp(fr.top + 1.1 * fr.head, 0, 1);
    const hw = 0.45 * fr.head / aspect;
    const u0 = clamp(fr.cx - hw, 0, 1), u1 = clamp(fr.cx + hw, 0, 1);
    const h = Math.max(0.05, (v1 - v0) / fr.head * HEAD_M);
    const w = h * (u1 - u0) / Math.max(1e-3, v1 - v0) * aspect;
    const eyeRow = (fr.top + EYES_IN_HEAD * fr.head - v0) / Math.max(1e-3, v1 - v0);
    if (peer.tex) { peer.tex.offset.set(u0, 1 - v1); peer.tex.repeat.set(u1 - u0, v1 - v0); }
    av.screen.scale.set(w, h, 1);
    av.screen.position.set(0, h * (eyeRow - 0.5), FACE_PUSH);
    av.screen.material.opacity = b.faceVis;
    av.face.position.copy(at);
    av.face.lookAt(camera.position.x, eyes.y, camera.position.z);
  }
}

/** Whether a wall (any of the room's meshes) stands between my camera and their eyes. The live
 *  face is drawn after the splats, so without this it would show through walls; blocked, it
 *  fades out and their splat head (sorted with the room) is what shows. Checked 5 times a second. */
const faceRay = new THREE.Raycaster(), faceDir = new THREE.Vector3();
faceRay.firstHitOnly = true;
function faceBlocked(peer, eyes) {
  const b = peer.body, t = performance.now();
  if (t - (b.blockAt || 0) < 200) return !!b.blocked;
  b.blockAt = t; b.blocked = false;
  if (!sceneRoot) return false;
  const d = faceDir.subVectors(eyes, camera.position), len = d.length();
  if (len < 0.5) return false;
  faceRay.set(camera.position, d.divideScalar(len));
  faceRay.far = len - 0.3;
  const hit = faceRay.intersectObject(sceneRoot, true).find((i) => i.object.isMesh && (i.object.visible || i.object.userData.photoHidden));
  b.blocked = !!hit;
  return b.blocked;
}


/* ------------------------------------------------------------------ avatar actions (pilot.js) */
// Typed or spoken prompts ("sit on the chair by the window", "go to the door", "wave") go to the
// server, which turns them into one action on this room's objects (Claude when it has a key,
// keywords otherwise); everyone's state frames then carry it and every browser plays it.
let myActionKey = '';
function showMyAction(a) {
  if (a && a.g) a = a.g;                           // a wave / point shows over the place action
  if (a && a.k === 'none') a = null;
  const key = a ? `${a.k}:${a.o || ''}` : '';
  if (key === myActionKey) return;
  myActionKey = key;
  const el = $('actNow');
  if (el) el.textContent = a ? ({ sit: `Sitting on ${a.o}`, goto: `Going to ${a.o}`, lean: `Leaning on ${a.o}`,
                                    point: `Pointing at ${a.o}`, wave: 'Waving' }[a.k] || a.k) : '';
}
$('actForm')?.addEventListener('submit', (e) => {
  e.preventDefault();
  const text = $('actInput').value.trim();
  if (!text) return;
  send({ t: 'act', text });
  $('actInput').value = '';
  $('actInput').blur();
});
{
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  const mic = $('actMic');
  if (SR && mic) {
    mic.hidden = false;
    mic.addEventListener('click', () => {
      const r = new SR();
      r.lang = navigator.language || 'en-US'; r.interimResults = false; r.maxAlternatives = 1;
      r.onresult = (ev) => { const text = ev.results[0]?.[0]?.transcript || ''; if (text) { $('actInput').value = text; send({ t: 'act', text }); } };
      r.onerror = () => toast('Could not hear that', 'error');
      try { r.start(); toast('Listening…'); } catch { /* already listening */ }
    });
  }
}

// Posture from my own pose tracker (AvatarPilot: sitting at my desk at home -> my avatar sits on
// the nearest free chair in the shared room; standing up -> it stands). Seated: the knees as high
// as the hips (a thigh within ~50 degrees of level), or no hips in view at all (a desk webcam
// framing head and shoulders). Held for POSTURE_HOLD_MS before it counts.
const POSTURE_HOLD_MS = 1500;
const posture = { seated: null, cand: null, since: 0 };
function notePosture(world, now) {
  const vis = (i) => (world[i]?.visibility ?? 0) > 0.6;
  let seated;
  if (!vis(23) && !vis(24)) seated = vis(11) || vis(12) ? true : null;
  else {
    const legs = [[23, 25], [24, 26]].filter(([h, k]) => vis(h) && vis(k));
    if (!legs.length) seated = true;
    else {
      const down = legs.map(([h, k]) => {
        const dx = world[k].x - world[h].x, dy = world[k].y - world[h].y, dz = world[k].z - world[h].z;
        return dy / Math.max(1e-3, Math.hypot(dx, dy, dz));   // 1 = thigh straight down (y is down)
      });
      seated = Math.max(...down) < 0.65;
    }
  }
  if (seated === null) return;
  if (seated !== posture.cand) { posture.cand = seated; posture.since = now; }
  if (seated !== posture.seated && now - posture.since > POSTURE_HOLD_MS && me.id) {
    posture.seated = seated;
    send({ t: 'posture', seated });
  }
}

/* ------------------------------------------------------------------ state stream */
let lastStateAt = 0;

/** People and grab lines are in world coordinates and always drawn; body poses only from frames
 *  for the version on screen (anything else is kept for when that version goes in). */
function onState(m) {
  lastStateAt = performance.now();
  const fv = versionOf(m);
  if (fv !== ver.room) { ver.room = fv; if (fv === ver.next) ver.next = undefined; }
  if (shown?.root && fv === shown.v) { ver.frame = null; applyBodies(m); }
  else { ver.frame = m; reconsider(); maybeInstall(); }
  if (ver.next !== undefined) reconsider();       // times out a version the room never reaches
  drawGrabs(m.grabs);
  // Faces relayed by the server: only for people whose data channel has gone quiet.
  if (m.faces && typeof m.faces === 'object') {
    const now = performance.now();
    for (const [pid, b] of Object.entries(m.faces)) {
      const peer = peers.get(pid);
      if (!peer || now - (peer.faceDcAt || 0) < 300) continue;
      const w = decodeFace(b, faceTmp);
      if (w) { (peer.faceW ||= new Float32Array(w.length)).set(w); peer.faceAt = now; }
    }
  }
  const acts = m.actions && typeof m.actions === 'object' ? m.actions : {};
  for (const peer of peers.values()) peer.action = cleanAction(acts[peer.id]);
  // AvatarPilot intents (pilot.js `intents`): where each sender's pointing and gaze map to here.
  const ap = m.ap && typeof m.ap === 'object' ? m.ap : {};
  for (const peer of peers.values()) {
    const v = ap[peer.id];
    peer.intent = Array.isArray(v) && v.length === 8 && v.every(Number.isFinite)
      ? { p: m2t(v.slice(0, 3)), pw: clamp(v[3], 0, 1), g: m2t(v.slice(4, 7)), gw: clamp(v[7], 0, 1), side: peer.intentSide || null } : null;
  }
  showMyAction(acts[me.id] || null);
  for (const [pid, v] of Object.entries(m.avatars || {})) {
    if (pid === me.id || !finite(v) || v.length < 5) continue;
    const peer = peers.get(pid);
    if (!peer) continue;
    const av = peer.avatar;
    mjToThree(v[0], v[1], v[2], av.tp);
    av.tyaw = v[3]; av.tpitch = v[4];
    const j = v.length >= 5 + 3 * SENT.length ? v.slice(5, 5 + 3 * SENT.length) : null;
    if (j) { av.joints = j; av.jointsAt = lastStateAt; }
    else if (av.joints && lastStateAt - av.jointsAt > JOINTS_HOLD_MS) av.joints = null;
    if (!av.has) { av.root.position.copy(av.tp); av.yaw = av.tyaw; av.pitch = av.tpitch; av.has = true; av.root.visible = true; }
  }
}

function applyBodies(m) {
  for (const row of m.bodies || []) {
    if (!finite(row) || row.length < 8) continue;
    const b = bodies.get(row[0]);
    if (!b) continue;
    b.tp.set(row[1], row[2], row[3]);
    b.tq.set(row[5], row[6], row[7], row[4]).normalize();   // MuJoCo w,x,y,z -> three x,y,z,w
    if (!b.has) { b.node.position.copy(b.tp); b.node.quaternion.copy(b.tq); b.has = true; }
  }
  if (grab && Array.isArray(m.grabs) && !m.grabs.some((g) => g[0] === me.id) && performance.now() - grab.since > 2000) {
    // The server dropped it (reset, bad body, a swap to a version where it is not movable…) or
    // never got it (a grab for the version it had just left). Still send the release: if the
    // grab is only late, it must not be applied after we stopped steering it and float forever.
    endGrab(true);
  }
}

function stepBodies(dt) {
  const a = smooth(BODY_SMOOTH, dt);
  for (const b of bodies.values()) {
    if (!b.has) continue;
    b.node.position.lerp(b.tp, a);
    b.node.quaternion.slerp(b.tq, a);
  }
}

/* ------------------------------------------------------------------ peers and the people list */
function addPeer(p) {
  if (!p || typeof p.id !== 'string' || p.id === me.id) return null;
  let peer = peers.get(p.id);
  if (peer) return peer;
  const color = /^#[0-9a-fA-F]{6}$/.test(p.color) ? p.color : '#888888';
  peer = {
    id: p.id, name: String(p.name || 'Guest').slice(0, 40), color,
    media: { camera: !!p.media?.camera, mic: !!p.media?.mic },
    rtc: null, video: null, audio: null, tex: null,
    framing: null,                                 // where their head is in their cut-out (data channel)
    body: newBody(),                               // their full body, if they made one ("bodies")
  };
  peer.avatar = makeAvatar(peer);
  peers.set(p.id, peer);
  if (p.avatar) onPeerAvatar(peer, p.avatar);
  renderPeople();
  return peer;
}

function removePeer(id) {
  const peer = peers.get(id);
  if (!peer) return;
  closeRtc(peer);
  disposeBody(peer);
  disposeAvatar(peer.avatar);
  peer.tex?.dispose();
  peer.video?.remove(); peer.audio?.remove();
  peers.delete(id);
  renderPeople();
}

function clearPeers() { for (const id of [...peers.keys()]) removePeer(id); drawGrabs([]); }

/** The people list's word for a peer's body. */
function bodyTag(peer) {
  const b = peer.body;
  if (b.state === 'ready') return 'body';
  if (b.state === 'loading' || b.state === 'building' || b.building) return 'building body…';
  if (b.state === 'failed' && !spark.failed) return 'body failed';
  return '';
}

function renderPeople() {
  const list = $('peopleList');
  list.replaceChildren();
  const row = (name, color, media, you, rtcFailed = false, cutOut = false, body = '', scan = '') => {
    const li = document.createElement('li');
    const dot = document.createElement('span'); dot.className = 'dot'; dot.style.background = color;
    const who = document.createElement('span'); who.className = 'who'; who.textContent = name + (you ? ' (you)' : '');
    const tags = document.createElement('span'); tags.className = 'tags';
    if (rtcFailed) {
      // Their cam/mic flags mean nothing here when no direct link could be made.
      const t = document.createElement('span'); t.className = 'tag bad'; t.textContent = "video couldn't connect";
      t.title = 'No direct link to this person (a strict firewall or NAT). You still share the room; only their camera and mic do not reach you.';
      tags.appendChild(t);
    } else for (const [k, label] of [['camera', 'cam'], ['mic', 'mic']]) {
      const t = document.createElement('span'); t.className = 'tag' + (media[k] ? ' on' : '');
      t.textContent = k === 'camera' && media[k] && cutOut ? 'hologram' : label + (media[k] ? ' on' : ' off');
      tags.appendChild(t);
    }
    if (body) {
      const t = document.createElement('span');
      t.className = 'tag' + (body === 'body' ? ' on' : body === 'body failed' ? ' bad' : '');
      t.textContent = body;
      tags.appendChild(t);
    }
    if (scan) {
      const t = document.createElement('span');
      t.className = 'tag on'; t.textContent = scan;
      tags.appendChild(t);
    }
    li.append(dot, who, tags);
    list.appendChild(li);
  };
  const myTag = { building: 'building body…', ready: 'body', failed: 'body failed' }[mine.status] || '';
  // Who is adding a room right now (the card says how far it is).
  const sj = scans.job && SCAN_ACTIVE.has(scans.job.status) ? scans.job : null;
  const sending = !!scans.up && scans.up.phase !== 'checking';
  const adding = (id) => ((id === me.id ? sending || sj?.mine : sj && !sj.mine && sj.by === id) ? 'adding a room' : '');
  row(me.name || 'You', me.color, me.media, true, false, holo.state === 'live', myTag, adding(me.id));
  for (const p of peers.values()) row(p.name, p.color, p.media, false, !!p.rtc?.failed, p.avatar.cut.visible, bodyTag(p), adding(p.id));
  $('peopleCount').textContent = String(peers.size + 1);
}

/* ------------------------------------------------------------------ local media */
const local = { stream: new MediaStream(), video: null, audio: null,
                want: { video: false, audio: false },  // the latest on/off asked for, per slot
                asking: { video: null, audio: null } }; // the getUserMedia call in flight, per slot

function mediaError(kind, err) {
  const what = kind === 'video' ? 'camera' : 'microphone';
  const name = err?.name || '';
  if (name === 'NotAllowedError' || name === 'SecurityError') return `The browser blocked the ${what}. You can still join without it.`;
  if (name === 'NotFoundError' || name === 'OverconstrainedError') return `No ${what} found.`;
  if (name === 'NotReadableError') return `The ${what} is busy — another app (maybe the call) is using it.`;
  return `Could not start the ${what}${err?.message ? ': ' + err.message : '.'}`;
}

/** Turn one local track on or off and push the change to every peer connection: a new track goes
 *  out with replaceTrack on an existing sender (no renegotiation) or addTrack on a fresh one.
 *  At most one getUserMedia per slot is in flight: clicks while the permission prompt is up only
 *  update `want`, and the call already waiting applies the latest wish when it returns — a track
 *  nobody wants any more is stopped at once, so the camera light goes out and the call app can
 *  still have the camera. */
async function setLocal(kind, on) {
  const slot = kind === 'video' ? 'video' : 'audio';
  if (on && !canMedia) { toast('Camera and microphone need https or localhost.', 'error'); return false; }
  local.want[slot] = on;
  if (local.asking[slot]) { syncMediaButtons(); await local.asking[slot].catch(() => {}); return !!local[slot]; }
  if (on && !local[slot]) {
    let track = null;
    try {
      local.asking[slot] = navigator.mediaDevices.getUserMedia(kind === 'video' ? { video: VIDEO } : { audio: AUDIO });
      syncMediaButtons();
      const s = await local.asking[slot];
      track = s.getTracks()[0] || null;
    } catch (err) {
      toast(mediaError(kind, err), 'error');
      local.want[slot] = false;
    } finally { local.asking[slot] = null; }
    if (track && (!local.want[slot] || local[slot])) { track.stop(); track = null; }   // changed our mind meanwhile
    if (track) {
      local[slot] = track;
      local.stream.addTrack(track);
      track.addEventListener('ended', () => { if (local[slot] === track) setLocal(kind, false); });
      // The webcam itself goes out first; the hologram replaces it once it sees someone.
      for (const peer of peers.values()) attachTrack(peer, track);
    }
  } else if (!on && local[slot]) {
    const track = local[slot];
    local[slot] = null;
    local.stream.removeTrack(track);
    track.stop();
    for (const peer of peers.values()) peer.rtc?.senders[slot]?.replaceTrack(null).catch(() => {});
  }
  if (kind === 'video') me.media.camera = !!local.video; else me.media.mic = !!local.audio;
  if (kind === 'video') { syncHologram(); syncPoseTrack(); syncBodyUi(); }
  showSelfView();
  syncMediaButtons();
  send({ t: 'media', camera: me.media.camera, mic: me.media.mic });
  renderPeople();
  return !!local[slot];
}

/** What a media button shows: the wish while the browser is still asking, else the real state. */
const shownOn = (slot) => (local.asking[slot] ? local.want[slot] : !!local[slot]);

/** Your own corner view: your cut-out while the others get one, else your webcam. */
function showSelfView() {
  const v = $('selfView'), cut = $('selfHolo');
  const live = !!local.video && holo.state === 'live';
  cut.hidden = !live;
  if (local.video && !live) { if (v.srcObject !== local.stream) v.srcObject = local.stream; v.hidden = false; v.play().catch(() => {}); }
  else { v.hidden = true; }
}

function syncMediaButtons() {
  $('camBtn').setAttribute('aria-pressed', String(shownOn('video')));
  $('micBtn').setAttribute('aria-pressed', String(shownOn('audio')));
  $('camBtn').disabled = !canMedia;
  $('micBtn').disabled = !canMedia || !!zoom;
  $('micBtn').title = zoom ? 'Zoom carries your voice' : 'Send your microphone';
  syncHoloButton();
}

/* ------------------------------------------------------------------ hologram: you, cut out of your webcam */
// With the camera on, each webcam frame is segmented here, on this device, by MediaPipe's selfie
// segmenter, and the person mask travels INSIDE the video: every frame sent is the colour image
// on the left and the soft mask as grey on the right, drawn into one canvas whose captured track
// replaces the webcam on every peer connection (replaceTrack, no renegotiation). WebRTC codecs
// carry no alpha channel, but grey pixels survive them fine, so each receiver can cut the person
// out (`holoMaterial`) and stand them life-size in the room. The packed frame's 8:3 shape is how a
// receiver tells it from a webcam, with nothing added to the protocol; the data channel only adds
// where the head is in the frame (`sendFraming`), so the cut-out can be sized life-size.
//
// Whenever the cut-out cannot be trusted, the plain webcam goes out instead, and everyone shows
// it on the avatar's face as before: while the runtime loads, if it cannot load (CDN, CSP, no
// WebAssembly or WebGL), on a device too slow for it, while nobody is in frame, while the tab is
// in the background (it gets no video frame callbacks there), and when the Hologram button is off.
const holo = {
  want: store.get('hologram', true) !== false,
  state: 'off',          // off | loading | ready (running; nobody in frame yet) | live (sending it) | failed
  why: '',               // why it failed, for the button's title
  mp: null,              // {vision, files}: the loaded runtime
  seg: null, segLoad: null, loadFailed: false, delegate: '', triedCpu: false,
  gen: 0,                // bumped by every start and stop, so a stale frame callback ends itself
  video: null, color: null, mask: null, alpha: null, packed: null, self: null, track: null,
  maskImg: null, alphaImg: null, sm: null, tmp: null, rowW: null, rowX: null,
  segAt: 0, ms: 0, segs: 0, lastTs: 0, lastTime: -1, slowSince: 0, maskAt: 0,
  slowMs: 150,           // a mask costing more than this for 8 s on end: too slow, give up
  seen: 0, goneAt: 0,    // masks in a row with someone in them; since when nobody has been
  framing: { ...HOLO_FRAMING }, sent: null, sentAt: 0,
};

const holoCapable = () => !!(HTMLCanvasElement.prototype.captureStream && window.WebAssembly && window.RTCRtpSender);

/** Start or stop to match the camera and the button. */
function syncHologram() {
  const want = holo.want && !!local.video && holoCapable();
  if (want && holo.state === 'off') startHologram();
  else if (!want && holo.state !== 'off' && holo.state !== 'failed') stopHologram('off');
  syncHoloButton();
}

function syncHoloButton() {
  const b = $('holoBtn');
  b.setAttribute('aria-pressed', String(holo.want && holo.state !== 'failed'));
  b.dataset.state = local.video ? holo.state : 'off';
  b.disabled = !canMedia || !holoCapable();
  b.title = !holo.want ? 'Hologram off: others see your plain webcam'
    : !local.video ? 'Hologram: once your camera is on, others see you cut out of your background'
    : { off: 'Hologram', loading: 'Hologram: getting the cut-out ready…',
        ready: 'Hologram: ready — waiting to see you in the camera',
        live: 'Hologram on: others see you cut out of your background',
        failed: `Hologram unavailable (${holo.why}): others see your plain webcam. Click to try again.` }[holo.state];
}

function holoCanvas(w, h, opts) {
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  return { c, ctx: c.getContext('2d', opts) };
}

function holoSetup() {
  if (holo.video) return;
  // GPU-side canvases throughout, even on a software GL: there a CPU-side colour canvas makes
  // the runtime's input cheaper (~20 ms) but every camera frame drawn into it dearer (~20 ms,
  // against 0.5), and frames are drawn more often than they are segmented.
  holo.color = holoCanvas(HOLO_W, HOLO_H, { alpha: false });
  holo.mask = holoCanvas(HOLO_W, HOLO_H, { alpha: false });
  holo.alpha = holoCanvas(HOLO_W, HOLO_H);
  holo.packed = holoCanvas(2 * HOLO_W, HOLO_H, { alpha: false });
  holo.maskImg = holo.mask.ctx.createImageData(HOLO_W, HOLO_H);
  holo.alphaImg = holo.alpha.ctx.createImageData(HOLO_W, HOLO_H);
  const n = HOLO_W * HOLO_H;
  holo.sm = new Float32Array(n); holo.tmp = new Float32Array(n);
  holo.rowW = new Uint16Array(HOLO_H); holo.rowX = new Float32Array(HOLO_H);
  const self = $('selfHolo');
  self.width = HOLO_W; self.height = HOLO_H;
  holo.self = self.getContext('2d');
  // The camera plays into a video of our own: frame callbacks need one that is in the page.
  holo.video = document.createElement('video');
  holo.video.muted = true; holo.video.playsInline = true; holo.video.autoplay = true;
  $('mediaSink').append(holo.video);
}

/** The runtime and the model, once per page. The GPU delegate first, the CPU one if that fails;
 *  the other way round on a software GL (no usable GPU), where WebAssembly SIMD is far faster. */
function loadSegmenter() {
  holo.segLoad ??= (async () => {
    const vision = await withTimeout(import(`${MP_BASE}/vision_bundle.mjs`), 30000);
    const files = await vision.FilesetResolver.forVisionTasks(`${MP_BASE}/wasm`);
    holo.mp = { vision, files };
    const order = softwareGL() ? ['CPU', 'GPU'] : ['GPU', 'CPU'];
    try { return { seg: await makeSegmenter(order[0]), delegate: order[0] }; }
    catch (err) { console.info(`hologram: no ${order[0]} segmenter here, trying ${order[1]}`, err); }
    return { seg: await makeSegmenter(order[1]), delegate: order[1] };
  })();
  return holo.segLoad;
}

/** Whether WebGL here is drawn in software (SwiftShader, llvmpipe: a VM, or a blocklisted GPU). */
let softGL;
function softwareGL() {
  softGL ??= softwareRenderer();
  return softGL;
}
function softwareRenderer() {
  try {
    const gl = renderer.getContext();
    let name = String(gl.getParameter(gl.RENDERER));
    if (/webkit/i.test(name)) {                    // masked (Chrome, Safari): ask for the real one
      const ext = gl.getExtension('WEBGL_debug_renderer_info');
      if (ext) name = String(gl.getParameter(ext.UNMASKED_RENDERER_WEBGL));
    }
    return /swiftshader|llvmpipe|softpipe|software|basic render/i.test(name);
  } catch { return false; }
}

// The runtime logs in glog's format ("W1021 16:23:58.43 ... gl_context.cc:1119] ..."), as it
// starts and on its first frames: delegate notes and GL hints, not ours to act on (real failures
// throw). While it runs, those lines go to debug; anything else passes through untouched.
const GLOG = /^[IWEF]\d{4} \d\d:\d\d:\d\d/;
function quietly(fn) {
  const saved = {};
  for (const k of ['log', 'info', 'warn', 'error']) {
    saved[k] = console[k];
    console[k] = (...a) => (typeof a[0] === 'string' && GLOG.test(a[0]) ? console.debug('[mediapipe]', ...a) : saved[k].apply(console, a));
  }
  // Its Emscripten output goes through the hook its loader reads (and clears) as well.
  const print = (t) => console.debug('[mediapipe]', t);
  window.Module = { print, printErr: print };
  const restore = () => { Object.assign(console, saved); delete window.Module; };
  let out;
  try { out = fn(); } catch (err) { restore(); throw err; }
  if (typeof out?.then === 'function') return out.finally(restore);
  restore();
  return out;
}

async function makeSegmenter(delegate) {
  const making = quietly(() => holo.mp.vision.ImageSegmenter.createFromOptions(holo.mp.files, {
    baseOptions: { modelAssetPath: SEG_MODEL, delegate },
    runningMode: 'VIDEO', outputCategoryMask: false, outputConfidenceMasks: true,
  }));
  try { return await withTimeout(making, 30000); }
  catch (err) { making.then((s) => s.close(), () => {}); throw err; }   // one that turns up late is freed
}

async function startHologram() {
  holoSetup();
  const gen = ++holo.gen;
  Object.assign(holo, { state: 'loading', seen: 0, goneAt: 0, segAt: 0, lastTime: -1, slowSince: 0, maskAt: 0 });
  holo.video.srcObject = new MediaStream([local.video]);
  holo.video.play().catch(() => {});
  holoSchedule(gen);
  syncHoloButton();
  try {
    const got = await loadSegmenter();
    if (gen !== holo.gen) return;
    if (!holo.seg) { holo.seg = got.seg; holo.delegate = got.delegate; }   // kept across restarts
    holo.state = 'ready';
    syncHoloButton();
  } catch (err) {
    if (gen !== holo.gen) return;
    holo.loadFailed = true;
    holoFail('the cut-out did not load', err);
  }
}

function stopHologram(state) {
  holo.gen++;
  holo.state = state;
  if (holo.video) holo.video.srcObject = null;
  if (holo.track) { holo.track.stop(); holo.track = null; }
  sendOut();
  showSelfView();
  syncHoloButton();
  renderPeople();
}

function holoFail(why, err) {
  // A load or runtime error is worth a warning; a device that is merely too slow is not.
  (err ? console.warn : console.info)('hologram off:', why, err || '');
  holo.why = why;
  stopHologram('failed');
  toast(`Hologram off: ${why}. Others see your plain webcam.`, 'error');
}

/** One callback per camera frame where the browser has them; else a poll that skips repeats. */
function holoSchedule(gen) {
  const v = holo.video;
  if (v.requestVideoFrameCallback) v.requestVideoFrameCallback(() => holoFrame(gen));
  else setTimeout(() => holoFrame(gen), 1000 / 30);
}

function holoFrame(gen) {
  if (gen !== holo.gen) return;
  holoSchedule(gen);
  const v = holo.video;
  if (v.readyState < 2 || !v.videoWidth || v.currentTime === holo.lastTime) return;
  holo.lastTime = v.currentTime;
  drawFit(holo.color.ctx, v);
  if (!holo.seg) return;
  // At most about a third of the main thread: a mask starts no sooner than three times what one
  // costs after the last one started. A fast device masks every camera frame; a slow one every
  // Nth, keeping the last mask. With nobody in frame, a look every HOLO_IDLE_MS is enough.
  const now = performance.now();
  const idle = holo.state === 'ready' && holo.seen === 0 ? HOLO_IDLE_MS : 0;
  const fresh = now - holo.segAt >= Math.max(3 * holo.ms, idle);
  if (fresh) { holo.segAt = now; segment(gen); }
  // A mask a frame or two old still fits the person; an older one leaves a ghost edge around
  // anyone moving. So once masks come further apart than that, only the frames that got their own
  // mask go out: a lower frame rate, but the colour and its mask always match.
  if (gen === holo.gen && holo.state === 'live' && (fresh || 3 * holo.ms < HOLO_STALE_MS)) compose();
}

/** The camera image into one 4:3 half: a wider image loses its sides, a narrower one (a phone
 *  held upright) keeps all of it between black bars that the mask leaves out. */
function drawFit(ctx, v) {
  const vw = v.videoWidth, vh = v.videoHeight, k = HOLO_W / HOLO_H;
  if (vw / vh >= k) {
    const sw = vh * k;
    ctx.drawImage(v, (vw - sw) / 2, 0, sw, vh, 0, 0, HOLO_W, HOLO_H);
  } else {
    const dw = HOLO_H * vw / vh;
    ctx.fillStyle = '#000';
    ctx.fillRect(0, 0, HOLO_W, HOLO_H);
    ctx.drawImage(v, 0, 0, vw, vh, (HOLO_W - dw) / 2, 0, dw, HOLO_H);
  }
}

function segment(gen) {
  const t0 = performance.now();
  holo.lastTs = Math.max(t0, holo.lastTs + 1);    // VIDEO mode wants strictly increasing timestamps
  try {
    quietly(() => holo.seg.segmentForVideo(holo.color.c, holo.lastTs, (res) => {
      const m = res.confidenceMasks?.[0];          // the selfie segmenter's one channel: person
      if (m) takeMask(m.getAsFloat32Array(), m.width, m.height);
    }));
  } catch (err) { holoFail('the cut-out stopped working', err); return; }
  if (gen !== holo.gen) return;
  const dt = performance.now() - t0;
  holo.segs++;
  // The first one is mostly warm-up (shader compiles, first allocations): not what a mask costs.
  holo.ms = holo.segs === 1 ? 0 : holo.segs <= 3 ? dt : holo.ms * 0.9 + dt * 0.1;
  pace();
}

/** On a slow device: try the CPU delegate once if the GPU one is slow (a software GL loses to
 *  WebAssembly SIMD), and give up when a mask has cost over `slowMs` for 8 s on end (the pacing
 *  in `holoFrame` keeps the page usable meanwhile). */
function pace() {
  if (holo.segs < 5) return;
  if (holo.delegate === 'GPU' && holo.ms > 25 && !holo.triedCpu) { holo.triedCpu = true; tryCpu(); return; }
  const now = performance.now();
  if (holo.ms <= holo.slowMs) holo.slowSince = 0;
  else if (!holo.slowSince) holo.slowSince = now;
  else if (now - holo.slowSince > 8000 && (holo.triedCpu || holo.delegate === 'CPU')) holoFail('this device is too slow for it');
}

async function tryCpu() {
  let cpu = null;
  try {
    cpu = await makeSegmenter('CPU');
    if (!holo.seg || holo.state === 'off' || holo.state === 'failed') { cpu.close(); return; }
    const run = () => {
      holo.lastTs = Math.max(performance.now(), holo.lastTs + 1);
      quietly(() => cpu.segmentForVideo(holo.color.c, holo.lastTs, () => {}));
    };
    run();                                         // warm-up, not timed
    const t0 = performance.now();
    for (let i = 0; i < 3; i++) run();
    const ms = (performance.now() - t0) / 3;
    if (ms < holo.ms * 0.8) {
      console.info(`hologram: the CPU segmenter is faster here (${ms.toFixed(1)} ms vs ${holo.ms.toFixed(1)} ms)`);
      holo.seg.close();
      Object.assign(holo, { seg: cpu, delegate: 'CPU', ms, segs: 5 });
    } else cpu.close();
  } catch (err) { console.info('hologram: no CPU segmenter to compare', err); cpu?.close(); }
}

/** A new mask: smoothed over time (a little), feathered (a 3x3 box), stretched so that what the
 *  model is sure about is exactly black or white (flat areas cost the codec nothing), then
 *  written as grey for the packed frame and as alpha for the self view. Also counts, per row, how
 *  much of the row is person: for whether anyone is there, and where their head is.
 *  The smoothing has a time constant (MASK_TAU), not a fixed weight per mask: at a mask per
 *  camera frame it calms the flicker at the edges, while masks that come seldom (a slow device)
 *  are used as they are, so a moving person leaves no ghost of where they were. */
const MASK_TAU = 70;                               // ms
function takeMask(src, w, h) {
  const W = HOLO_W, H = HOLO_H, sm = holo.sm, tmp = holo.tmp, now = performance.now();
  const k = holo.maskAt ? 1 - Math.exp(-(now - holo.maskAt) / MASK_TAU) : 1;
  holo.maskAt = now;
  if (w === W && h === H) for (let i = 0; i < W * H; i++) sm[i] += (src[i] - sm[i]) * k;
  else {
    for (let y = 0; y < H; y++) {
      const sy = Math.min(h - 1, Math.floor(y * h / H)) * w;
      for (let x = 0; x < W; x++) { const i = y * W + x; sm[i] += (src[sy + Math.min(w - 1, Math.floor(x * w / W))] - sm[i]) * k; }
    }
  }
  for (let y = 0; y < H; y++) {
    const r = y * W;
    tmp[r] = (2 * sm[r] + sm[r + 1]) / 3;
    for (let x = 1; x < W - 1; x++) tmp[r + x] = (sm[r + x - 1] + sm[r + x] + sm[r + x + 1]) / 3;
    tmp[r + W - 1] = (sm[r + W - 2] + 2 * sm[r + W - 1]) / 3;
  }
  const md = holo.maskImg.data, ad = holo.alphaImg.data, rowW = holo.rowW, rowX = holo.rowX;
  let count = 0;
  for (let y = 0; y < H; y++) {
    const up = (y > 0 ? y - 1 : y) * W, mid = y * W, dn = (y < H - 1 ? y + 1 : y) * W;
    let n = 0, sx = 0;
    for (let x = 0; x < W; x++) {
      const v = (tmp[up + x] + tmp[mid + x] + tmp[dn + x]) / 3;
      const g = v <= 0.2 ? 0 : v >= 0.8 ? 255 : Math.round((v - 0.2) * 425);
      const j = (mid + x) * 4;
      md[j] = md[j + 1] = md[j + 2] = g; md[j + 3] = 255;
      ad[j + 3] = g;
      if (g > 127) { n++; sx += x; }
    }
    rowW[y] = n; rowX[y] = n ? sx / n : 0;
    count += n;
  }
  holo.mask.ctx.putImageData(holo.maskImg, 0, 0);
  holo.alpha.ctx.putImageData(holo.alphaImg, 0, 0);
  // Someone in frame: go live after three masks in a row with a person in them; back to the
  // webcam after 1.5 s with nobody (walked off, camera knocked aside).
  const cover = count / (W * H);
  if (cover >= 0.03) { holo.seen++; holo.goneAt = 0; } else if (cover < 0.01) { holo.seen = 0; holo.goneAt ||= now; }
  if (holo.state === 'ready' && holo.seen >= 3 && !document.hidden) goLive();
  else if (holo.state === 'live' && holo.goneAt && now - holo.goneAt > 1500) goRaw();
  if (holo.state === 'live' && holo.segs % 3 === 0) measureFraming();
}

/** Where the head is in the frame, from the mask's row widths: down from the top the silhouette
 *  widens over the head, narrows at the chin and neck, then jumps at the shoulders; the narrowest
 *  row before that jump ends the head. Without a clear neck (hair to the shoulders, a hood) the
 *  head is taken as 1.3 times as tall as it is wide. Smoothed, and sent when it moves. */
function measureFraming() {
  const W = HOLO_W, H = HOLO_H, rw = holo.rowW, rx = holo.rowX, minW = W * 0.03;
  let top = -1;
  for (let y = 0; y < H - 2; y++) if (rw[y] >= minW && rw[y + 1] >= minW && rw[y + 2] >= minW) { top = y; break; }
  if (top < 0) return;
  let widest = 0, shoulders = -1;
  for (let y = top; y < H; y++) {
    if (y - top > 6 && rw[y] > 1.6 * widest) { shoulders = y; break; }
    widest = Math.max(widest, rw[y]);
  }
  let head = 0, headW = 0;
  if (shoulders > 0) {
    let neck = shoulders - 1;
    for (let y = Math.round(top + 0.4 * (shoulders - top)); y < shoulders; y++) if (rw[y] < rw[neck]) neck = y;
    head = neck - top;
    for (let y = top; y < neck; y++) headW = Math.max(headW, rw[y]);
  }
  if (!(head > 0.9 * headW && head < 2 * headW)) {
    // No clear neck: 1.3 times as tall as the silhouette is wide over its top part.
    const span = shoulders > 0 ? 0.5 * (shoulders - top) : 0.25 * H;
    headW = 0;
    for (let y = top; y < Math.min(H, top + span); y++) headW = Math.max(headW, rw[y]);
    head = 1.3 * headW;
  }
  let n = 0, cx = 0;
  for (let y = top; y < Math.min(H, top + 0.8 * head); y++) if (rw[y]) { cx += rx[y]; n++; }
  const f = holo.framing, a = 0.3;
  f.top += (top / H - f.top) * a;
  f.head += (clamp(head / H, 0.12, 0.8) - f.head) * a;
  f.cx += ((n ? cx / n : W / 2) / W - f.cx) * a;
  const s = holo.sent, now = performance.now();
  if (now - holo.sentAt > 500 && (!s || Math.abs(s.top - f.top) + Math.abs(s.head - f.head) + Math.abs(s.cx - f.cx) > 0.02)) sendFraming();
}

function goLive() {
  if (!holo.track) {
    holo.track = holo.packed.c.captureStream(30).getVideoTracks()[0] || null;
    if (!holo.track) { holoFail('this browser cannot send it'); return; }
  }
  holo.state = 'live';
  compose();                                       // the track's first frame is a whole one
  sendOut();
  sendFraming();
  showSelfView();
  syncHoloButton();
  renderPeople();
}

function goRaw() {
  holo.state = 'ready';
  sendOut();
  showSelfView();
  syncHoloButton();
  renderPeople();
}

function compose() {
  const p = holo.packed.ctx;
  p.drawImage(holo.color.c, 0, 0);
  p.drawImage(holo.mask.c, HOLO_W, 0);
  if (!$('selfHolo').hidden) {
    const s = holo.self;
    s.globalCompositeOperation = 'copy';
    s.drawImage(holo.alpha.c, 0, 0);
    s.globalCompositeOperation = 'source-in';
    s.drawImage(holo.color.c, 0, 0);
    s.globalCompositeOperation = 'source-over';
  }
}

/** The video every peer gets: the packed cut-out while it is live, else the webcam itself. */
const outVideo = () => (holo.state === 'live' && holo.track ? holo.track : local.video);

function sendOut() {
  const t = outVideo();
  for (const peer of peers.values()) {
    const s = peer.rtc?.senders.video;
    if (s) s.replaceTrack(t).then(() => tuneSender(s)).catch(() => {});
    else if (t) attachTrack(peer, t);
  }
}

/** The cut-out has twice the webcam's pixels (half of them flat grey): cap what it may cost per
 *  peer, so a mesh of a few people fits a home uplink. The webcam keeps WebRTC's default. */
function tuneSender(sender) {
  try {
    const p = sender.getParameters();
    if (!p.encodings?.length) return;              // not negotiated yet: tuned again once connected
    if (sender.track && sender.track === holo.track) p.encodings[0].maxBitrate = HOLO_KBPS * 1000;
    else delete p.encodings[0].maxBitrate;
    sender.setParameters(p).catch(() => {});
  } catch { /* closing */ }
}

/** Where the hips are in the picture (fraction from the top), or -1 when the camera does not see
 *  them. A low webcam that only sees the top half makes the torso look long next to the head;
 *  the hips let the receiver size the cut-out by crown-to-hip instead, so the half body floats at
 *  the right height instead of walking on the floor. */
function noteHips(world, image) {
  const f = holo.framing, ok = world[23].visibility > 0.5 && world[24].visibility > 0.5;
  const y = (image[23].y + image[24].y) / 2;
  const hip = ok && y > 0.05 && y < 1.02 ? Math.min(y, 1) : -1;
  if (hip < 0 || !(f.hip >= 0)) f.hip = hip; else f.hip += (hip - f.hip) * 0.3;
  if (Math.abs((holo.sent?.hip ?? -1) - f.hip) > 0.03 && performance.now() - holo.sentAt > 500) sendFraming();
}

/** How far my body is from my camera (metres), from the pose tracker's shoulders: their width in
 *  the picture against their real width. A hand's reach into the room is how much nearer the
 *  camera than my body it is (`handFrame`). */
function noteBodyDepth(world, image) {
  const v = poseTrack.video, a = world[11], b = world[12];
  if (!v?.videoWidth || (a.visibility ?? 1) < 0.5 || (b.visibility ?? 1) < 0.5) return;
  const W = v.videoWidth, H = v.videoHeight;
  const px = Math.hypot((image[11].x - image[12].x) * W, (image[11].y - image[12].y) * H);
  const m = Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
  if (!(px > 4 && m > 0.15)) return;
  const z = clamp(handFocal(W) * m / px, 0.25, 2.5);
  handTrack.bodyZ = handTrack.bodyAt ? handTrack.bodyZ + (z - handTrack.bodyZ) * 0.15 : z;
  handTrack.bodyAt = performance.now();
}

/** Where the head is in the cut-out, to everyone (or one peer whose channel just opened). */
function sendFraming(only) {
  const f = holo.framing;
  const msg = JSON.stringify({ t: 'holo', top: r3(f.top), head: r3(f.head), cx: r3(f.cx), hip: r3(f.hip ?? -1) });
  for (const peer of only ? [only] : peers.values()) {
    const dc = peer.rtc?.dc;
    if (dc?.readyState === 'open') { try { dc.send(msg); } catch { /* closing */ } }
  }
  if (!only) { holo.sent = { ...f }; holo.sentAt = performance.now(); }
}

const faceTmp = new Float32Array(52);
function onPeerData(peer, data) {
  if (typeof data !== 'string' || data.length > 512) return;
  let m;
  try { m = JSON.parse(data); } catch { return; }
  const ok = (v, a, b) => Number.isFinite(v) && v >= a && v <= b;
  if (m?.t === 'f') {
    const w = decodeFace(m.b, faceTmp);
    if (w) { (peer.faceW ||= new Float32Array(w.length)).set(w); peer.faceAt = peer.faceDcAt = performance.now(); }
    return;
  }
  if (m?.t === 'holo' && ok(m.top, 0, 0.9) && ok(m.head, 0.05, 1) && ok(m.cx, 0, 1)) {
    peer.framing = { top: m.top, head: m.head, cx: m.cx, hip: ok(m.hip, 0, 1) ? m.hip : -1 };
  }
}

// A background tab gets no video frame callbacks, so the cut-out would freeze on its last frame:
// the plain webcam (which keeps running) goes out until the tab is back and sees someone again.
document.addEventListener('visibilitychange', () => { if (document.hidden && holo.state === 'live') goRaw(); });

/* ------------------------------------------------------------------ pose tracking: my arms and head */
// While I have a body (or one is being built) and my camera is on, MediaPipe's PoseLandmarker
// runs on my camera in a worker (pose_worker.js), POSE_TRACK_HZ at most and one frame in flight;
// the solver (body.js) turns its world landmarks into my upper body's joint rotations, which ride
// on my pose messages as "j". Nobody in view for POSE_LOST_MS, or a worker that fails: no "j", and
// the others see relaxed arms. There is no main-thread fallback — the page's thread already
// carries three.js and the hologram's segmenter.
const poseTrack = { state: 'off', worker: null, busy: false, j: null, jAt: 0, frames: 0, seen: 0, why: '',
                    solver: null, video: null, timer: 0, initTimer: 0, lostAt: 0, lastAt: 0, sent: 0 };

function syncPoseTrack() {
  // Also for a plain cut-out: its hips size the half body (`noteHips`).
  const want = !!local.video && poseTrack.state !== 'failed';
  if (want && poseTrack.state === 'off') startPoseTrack();
  if (want) maybeAutoBody();
  else if (!want && (poseTrack.state === 'loading' || poseTrack.state === 'running')) stopPoseTrack('off');
  syncFaceTrack();
  syncHandTrack();
}

/* ------------------------------------------------------------------ face tracking: my expressions */
// While my camera is on, MediaPipe's FaceLandmarker runs on it in a worker (face_worker.js), one
// frame in flight, FACE_TRACK_HZ at most; its 52 blendshapes go to every peer over the data
// channel ("f", one byte each), where they move my realistic head (lamhead.js).
const faceTrack = { state: 'off', worker: null, busy: false, timer: 0, video: null, names: null,
                    w: new Float32Array(52), sentAt: 0, frames: 0, why: '' };

function syncFaceTrack() {
  const want = !!local.video && faceTrack.state !== 'failed';
  if (want && faceTrack.state === 'off') startFaceTrack();
  else if (!want && (faceTrack.state === 'loading' || faceTrack.state === 'running')) stopFaceTrack('off');
}

function startFaceTrack() {
  let w;
  try { w = new Worker('face_worker.js', { type: 'module' }); } catch (err) { faceFail('no worker', err); return; }
  Object.assign(faceTrack, { state: 'loading', worker: w, busy: false });
  w.addEventListener('message', (e) => onFaceMessage(w, e.data));
  w.addEventListener('error', (e) => { if (faceTrack.worker === w) faceFail('the face tracker stopped', e.message || e); });
  w.postMessage({ t: 'init', base: MP_BASE, model: FACE_MODEL });
  if (!faceTrack.video) {
    faceTrack.video = document.createElement('video');
    faceTrack.video.muted = true; faceTrack.video.playsInline = true; faceTrack.video.autoplay = true;
    $('mediaSink').append(faceTrack.video);
  }
  faceTrack.video.srcObject = new MediaStream([local.video]);
  faceTrack.video.play().catch(() => {});
}

function stopFaceTrack(state) {
  clearInterval(faceTrack.timer);
  faceTrack.worker?.terminate();
  Object.assign(faceTrack, { state, worker: null, busy: false, timer: 0 });
  if (faceTrack.video) faceTrack.video.srcObject = null;
}

function faceFail(why, err) {
  console.warn('face tracking off:', why, err || '');
  faceTrack.why = why;
  stopFaceTrack('failed');
}

function onFaceMessage(w, m) {
  if (faceTrack.worker !== w || !m) return;
  if (m.t === 'ready') {
    faceTrack.state = 'running';
    faceTrack.timer = setInterval(faceTick, 1000 / FACE_TRACK_HZ);
  } else if (m.t === 'error') faceFail('the face tracker failed', m.msg);
  else if (m.t === 'face') {
    faceTrack.busy = false;
    if (Array.isArray(m.names)) faceTrack.names = m.names;
    if (!(m.w instanceof Float32Array) || !faceTrack.names) return;
    faceTrack.frames++;
    arkitFromMediapipe(faceTrack.names, m.w, faceTrack.w);
    const now = performance.now();
    if (now - faceTrack.sentAt < 1000 / FACE_SEND_HZ - 4) return;
    faceTrack.sentAt = now;
    const b = encodeFace(faceTrack.w), msg = JSON.stringify({ t: 'f', b });
    let missed = false;
    for (const peer of peers.values()) {
      const dc = peer.rtc?.dc;
      if (dc?.readyState === 'open' && dc.bufferedAmount < 65536) { try { dc.send(msg); } catch { /* closing */ } }
      else missed = true;
    }
    if (missed) send({ t: 'face', b });             // the server relays it to whoever the channel misses
  }
}

function faceTick() {
  const v = faceTrack.video, w = faceTrack.worker;
  if (faceTrack.busy || faceTrack.state !== 'running' || !w || !v || v.readyState < 2 || !v.videoWidth || document.hidden) return;
  if (!peers.size) return;                         // nobody to send to
  faceTrack.busy = true;
  const width = Math.min(FACE_W, v.videoWidth), height = Math.max(1, Math.round(width * v.videoHeight / v.videoWidth));
  createImageBitmap(v, { resizeWidth: width, resizeHeight: height }).then((bmp) => {
    if (faceTrack.worker !== w) { bmp.close(); return; }
    w.postMessage({ t: 'frame', bmp, ts: performance.now() }, [bmp]);
  }).catch(() => { faceTrack.busy = false; });
}

/* ------------------------------------------------------------------ hands: grab, throw and push */
// While I am in a room with my camera on, MediaPipe's HandLandmarker runs on it in a worker
// (hand_worker.js), both hands, one frame in flight, HAND_TRACK_HZ at most. Each hand becomes a
// point in the room in front of me: left/right and up/down from where it is in the picture (my
// view, mirrored like a mirror), depth from how much nearer the camera than my body it is (its
// size in the picture against its real size, `noteBodyDepth`). Close it (a fist or a pinch) on
// an object to grab it; it then follows the hand, nearer and farther too; open it to let go, and
// it flies on with the hand's speed. An open hand moving into an object pushes it (the "push"
// message: the server brings the touched point up to the hand's speed). Doors and drawers: grab
// and pull. All landmarks are smoothed with One Euro filters, the grip with hysteresis.
const HAND_TRACK_HZ = 30, HAND_W = 384, HAND_LOST_MS = 350, HAND_INIT_MS = 30000;
const HAND_HFOV = 62 * Math.PI / 180;              // a typical webcam's horizontal field of view
const HAND_GAIN_X = 1.5, HAND_GAIN_Y = 1.7, HAND_CY = 0.6;   // picture -> screen, about my chest
const HAND_NEAR = 0.45, HAND_REACH_GAIN = 4.5, HAND_FAR = 3.0;  // the hand's depth in the room (m)
const HAND_BODY_Z = 0.62;                          // my distance from the camera with no pose yet (m)
const HAND_TOUCH = 0.5;                            // an object this far beyond the hand is in reach (m)
const GRIP_ON = 0.62, GRIP_OFF = 0.38;             // grip 0 (open) .. 1 (fist/pinch), with hysteresis
const PUSH_MIN_SPEED = 0.3, PUSH_EVERY_MS = 80, PUSH_CONTACT = 0.1, THROW_MIN_SPEED = 0.5;
const BONES = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11],
               [11, 12], [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [0, 17], [17, 18], [18, 19], [19, 20]];

/** The One Euro filter (Casiez et al. 2012): heavy smoothing at rest, little lag when moving. */
class OneEuro {
  constructor(minCut, beta, dCut = 1) { this.minCut = minCut; this.beta = beta; this.dCut = dCut; this.x = null; this.dx = 0; this.t = 0; }
  f(x, t) {
    if (this.x === null) { this.x = x; this.t = t; return x; }
    const dt = Math.max(1e-3, t - this.t);
    const a = (c) => 1 / (1 + 1 / (2 * Math.PI * c * dt));
    this.dx += (((x - this.x) / dt) - this.dx) * a(this.dCut);
    this.x += (x - this.x) * a(this.minCut + this.beta * Math.abs(this.dx));
    this.t = t;
    return this.x;
  }
}

const handTrack = { state: 'off', worker: null, busy: false, timer: 0, initTimer: 0, video: null, why: '',
                    frames: 0, ms: 0, bodyZ: HAND_BODY_Z, bodyAt: 0, hands: new Map(), layer: null, ctx: null };
const handFocal = (W) => W / (2 * Math.tan(HAND_HFOV / 2));

function syncHandTrack() {
  const want = !!local.video && joined && handTrack.state !== 'failed';
  if (want && handTrack.state === 'off') startHandTrack();
  else if (!want && (handTrack.state === 'loading' || handTrack.state === 'running')) stopHandTrack('off');
}

function startHandTrack() {
  let w;
  try { w = new Worker('hand_worker.js', { type: 'module' }); } catch (err) { handFail('no worker', err); return; }
  Object.assign(handTrack, { state: 'loading', worker: w, busy: false });
  w.addEventListener('message', (e) => onHandMessage(w, e.data));
  w.addEventListener('error', (e) => { if (handTrack.worker === w) handFail('the hand tracker stopped', e.message || e); });
  handTrack.initTimer = setTimeout(() => {
    if (handTrack.worker === w && handTrack.state === 'loading') handFail('the hand tracker did not start in time');
  }, HAND_INIT_MS);
  w.postMessage({ t: 'init', base: MP_BASE, model: HAND_MODEL });
  if (!handTrack.video) {
    handTrack.video = document.createElement('video');
    handTrack.video.muted = true; handTrack.video.playsInline = true; handTrack.video.autoplay = true;
    $('mediaSink').append(handTrack.video);
  }
  handTrack.video.srcObject = new MediaStream([local.video]);
  handTrack.video.play().catch(() => {});
}

function stopHandTrack(state) {
  clearInterval(handTrack.timer); clearTimeout(handTrack.initTimer);
  handTrack.worker?.terminate();
  Object.assign(handTrack, { state, worker: null, busy: false, timer: 0, initTimer: 0 });
  if (handTrack.video) handTrack.video.srcObject = null;
  for (const h of handTrack.hands.values()) dropHand(h);
  handTrack.hands.clear();
}

function handFail(why, err) {
  console.warn('hand tracking off:', why, err || '');
  handTrack.why = why;
  stopHandTrack('failed');
}

function onHandMessage(w, m) {
  if (handTrack.worker !== w || !m) return;
  if (m.t === 'ready') {
    clearTimeout(handTrack.initTimer);
    handTrack.state = 'running';
    handTrack.timer = setInterval(handTick, 1000 / HAND_TRACK_HZ);
  } else if (m.t === 'error') handFail('the hand tracker failed', m.msg);
  else if (m.t === 'hands') {
    handTrack.busy = false;
    handTrack.frames++;
    handTrack.ms += ((m.ms || 0) - handTrack.ms) * 0.1;
    const v = handTrack.video, list = [];
    for (let h = 0; h < (m.n | 0); h++) {
      list.push({ image: m.image.subarray(63 * h, 63 * h + 63), world: m.world.subarray(63 * h, 63 * h + 63),
                  right: !!m.right[h] });
    }
    onHands(list, v?.videoWidth || 640, v?.videoHeight || 480, performance.now());
  }
}

function handTick() {
  const v = handTrack.video, w = handTrack.worker;
  if (handTrack.busy || handTrack.state !== 'running' || !w || !v || v.readyState < 2 || !v.videoWidth || document.hidden) return;
  handTrack.busy = true;
  const width = Math.min(HAND_W, v.videoWidth), height = Math.max(1, Math.round(width * v.videoHeight / v.videoWidth));
  createImageBitmap(v, { resizeWidth: width, resizeHeight: height }).then((bmp) => {
    if (handTrack.worker !== w) { bmp.close(); return; }
    w.postMessage({ t: 'frame', bmp, ts: performance.now() }, [bmp]);
  }).catch(() => { handTrack.busy = false; });
}

/** One tracker result: each hand (by which hand it is; two of one kind are told apart by where
 *  they are) is smoothed, placed in the room and acted on. `image`/`world`: 21 x 3 each. */
function onHands(list, W, H, now) {
  const t = now / 1000, seen = new Set();
  // Two hands labelled alike (it happens for a frame or two): the one on the picture's left is my right.
  if (list.length === 2 && list[0].right === list[1].right) {
    const r = list[0].image[0] < list[1].image[0] ? 0 : 1;
    list[r].right = true; list[1 - r].right = false;
  }
  for (const it of list) {
    const key = it.right ? 'R' : 'L';
    if (seen.has(key)) continue;
    seen.add(key);
    let h = handTrack.hands.get(key);
    if (!h) {
      h = { key, f: Array.from({ length: 42 }, () => new OneEuro(1.0, 6)), fz: new OneEuro(0.8, 2.5),
            fg: new OneEuro(3.0, 1.5), pts: new Float32Array(42), grip: 0, closed: false, z: 0,
            sx: 0, sy: 0, depth: HAND_NEAR, view: new THREE.Vector3(), pos: new THREE.Vector3(),
            hist: [], hit: null, near: false, held: false, pushAt: 0, pushFlash: 0, seenAt: now };
      handTrack.hands.set(key, h);
    }
    h.seenAt = now;
    handFrame(h, it.image, it.world, W, H, t, now);
  }
  for (const [key, h] of handTrack.hands) {
    if (!seen.has(key) && now - h.seenAt > HAND_LOST_MS) { dropHand(h); handTrack.hands.delete(key); }
  }
}

function handFrame(h, image, world, W, H, t, now) {
  // Smoothed picture landmarks, in pixels (x mirrored: my right hand moves right on screen).
  for (let i = 0; i < 21; i++) {
    h.pts[2 * i] = h.f[2 * i].f((1 - image[3 * i]) * W, t);
    h.pts[2 * i + 1] = h.f[2 * i + 1].f(image[3 * i + 1] * H, t);
  }
  const P = (i) => [h.pts[2 * i], h.pts[2 * i + 1]];
  const Wd = (i) => [world[3 * i], world[3 * i + 1], world[3 * i + 2]];
  const d3 = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
  const d2 = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
  // Distance from the camera: pixels per metre along the least foreshortened palm edge.
  let ppm = 0;
  for (const [a, b] of [[0, 5], [0, 17], [5, 17], [0, 9]]) {
    const m = d3(Wd(a), Wd(b));
    if (m > 0.02) ppm = Math.max(ppm, Math.hypot((image[3 * a] - image[3 * b]) * W, (image[3 * a + 1] - image[3 * b + 1]) * H) / m);
  }
  if (ppm > 0) h.z = h.fz.f(clamp(handFocal(W) / ppm, 0.1, 2.5), t);
  const bodyZ = now - handTrack.bodyAt < 3000 ? handTrack.bodyZ : HAND_BODY_Z;
  const reach = clamp(bodyZ - h.z, 0, 0.8);
  h.depth = clamp(HAND_NEAR + Math.max(0, reach - 0.08) * HAND_REACH_GAIN, HAND_NEAR, HAND_FAR);
  // Grip: fingertips curled toward the wrist, or thumb and index pinched.
  const palm = d3(Wd(0), Wd(9)) || 0.09;
  const curl = [8, 12, 16, 20].reduce((s, i) => s + d3(Wd(i), Wd(0)), 0) / (4 * palm);
  const pinch = d3(Wd(4), Wd(8)) / palm;
  const g = Math.max(clamp((1.7 - curl) / 0.6, 0, 1), clamp((0.55 - pinch) / 0.3, 0, 1));
  h.grip = clamp(h.fg.f(g, t), 0, 1);
  // Palm centre on screen.
  let cx = 0, cy = 0;
  for (const i of [0, 5, 9, 13, 17]) { cx += h.pts[2 * i] / 5; cy += h.pts[2 * i + 1] / 5; }
  const r = canvas.getBoundingClientRect();
  const u = clamp(0.5 + (cx / W - 0.5) * HAND_GAIN_X, 0.02, 0.98), v = clamp(0.5 + (cy / H - HAND_CY) * HAND_GAIN_Y, 0.02, 0.98);
  h.sx = r.left + u * r.width; h.sy = r.top + v * r.height;
  h.cx = cx; h.cy = cy; h.palmPx = d2(P(0), P(9));
  // The hand in the room: on the ray through its screen point, `depth` along it. Its velocity is
  // taken in my view's frame (turning my head does not sweep it into things), then turned to world.
  setNdc(h.sx, h.sy);
  const dir = raycaster.ray.direction.clone();
  h.pos.copy(camera.position).addScaledVector(dir, h.depth);
  h.view.copy(dir).multiplyScalar(h.depth).applyQuaternion(camera.quaternion.clone().invert());
  h.hist.push({ t: now, p: h.view.clone() });
  while (h.hist.length > 2 && now - h.hist[0].t > 160) h.hist.shift();
  handAct(h, dir, now);
}

/** The hand's velocity in the room (three frame, m/s), over its last ~150 ms. */
function handVel(h) {
  const a = h.hist[0], b = h.hist[h.hist.length - 1];
  if (!a || b === a || b.t - a.t < 20) return new THREE.Vector3();
  return b.p.clone().sub(a.p).divideScalar((b.t - a.t) / 1000).applyQuaternion(camera.quaternion);
}

const isHandGrab = (h) => grab?.pointerId === 'hand' + h.key;
const dirToMj = (v) => [r3(v.x), r3(-v.z), r3(v.y)];

function handAct(h, dir, now) {
  const wasClosed = h.closed;
  if (!h.closed && h.grip > GRIP_ON) h.closed = true;
  else if (h.closed && h.grip < GRIP_OFF) h.closed = false;
  if (!joined) return;
  if (isHandGrab(h)) {
    if (!h.closed) { handRelease(h, true); return; }
    grab.x = h.sx; grab.y = h.sy;
    grab.dist = clamp(h.dist0 + (h.depth - h.depth0), HOLD_MIN, HOLD_MAX);
    return;
  }
  // What is under the hand, and whether the hand has reached it.
  const hit = pick(h.sx, h.sy);
  h.hit = hit;
  h.near = !!hit && hit.distance <= h.depth + HAND_TOUCH;
  if (h.closed && !wasClosed && h.near && !grab) {
    startGrab(hit, 'hand' + h.key, h.sx, h.sy);
    grab.dist = clamp(hit.distance, HOLD_MIN, HOLD_MAX);
    h.dist0 = grab.dist; h.depth0 = h.depth; h.held = true;
    return;
  }
  // An open hand at the surface and moving into it pushes it.
  if (!h.closed && hit && hit.distance <= h.depth + PUSH_CONTACT && now - h.pushAt > PUSH_EVERY_MS) {
    const vel = handVel(h);
    if (vel.dot(dir) > PUSH_MIN_SPEED) {
      send({ t: 'push', v: shown?.v, body: hit.body, point: threeToMj(hit.point), vel: dirToMj(vel) });
      h.pushAt = now; h.pushFlash = now;
    }
  }
  syncHandHover();
}

/** Let go of what this hand holds; `thrown`: with the hand's speed. */
function handRelease(h, thrown) {
  if (!isHandGrab(h)) return;
  const body = grab.body, target = grabTarget(), vel = handVel(h);
  endGrab(true);
  h.held = false;
  if (thrown && vel.length() > THROW_MIN_SPEED) send({ t: 'push', v: shown?.v, body, point: target, vel: dirToMj(vel) });
}

function dropHand(h) {
  if (isHandGrab(h)) handRelease(h, false);
  h.hit = null; h.near = false;
  syncHandHover();
}

/** Objects in reach of a hand glow like the mouse's hover does. */
let handHover = new Set();
function syncHandHover() {
  const want = new Set();
  for (const h of handTrack.hands.values()) if (h.near && h.hit && !isHandGrab(h)) want.add(h.hit.body);
  for (const id of handHover) if (!want.has(id) && id !== hoverBody && id !== grab?.body) setHighlight(id, false);
  for (const id of want) if (!handHover.has(id)) setHighlight(id, true);
  handHover = want;
}

/** Each frame: a light outline of each tracked hand where it is on screen, sized by its depth,
 *  and a ring at its palm: white, blue when an object is in reach, filled while holding. */
function drawHands(now) {
  let c = handTrack.layer;
  const any = handTrack.hands.size > 0;
  if (!c) {
    if (!any) return;
    c = handTrack.layer = document.createElement('canvas');
    c.className = 'hand-layer';
    c.setAttribute('aria-hidden', 'true');
    canvas.after(c);
    handTrack.ctx = c.getContext('2d');
  }
  const dpr = Math.min(devicePixelRatio || 1, 2), r = canvas.getBoundingClientRect();
  const Wc = Math.round(r.width * dpr), Hc = Math.round(r.height * dpr);
  if (c.width !== Wc || c.height !== Hc) { c.width = Wc; c.height = Hc; }
  const g = handTrack.ctx;
  g.setTransform(1, 0, 0, 1, 0, 0);
  g.clearRect(0, 0, Wc, Hc);
  if (!any || !joined) return;
  g.setTransform(dpr, 0, 0, dpr, -r.left * dpr, -r.top * dpr);
  const focal = (r.height / 2) / Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2);
  for (const h of handTrack.hands.values()) {
    if (now - h.seenAt > HAND_LOST_MS) continue;
    const held = isHandGrab(h), near = h.near && !held;
    // A real palm (wrist to middle knuckle ~9 cm) at the hand's depth, a little smaller, and never
    // too small to read.
    const k = Math.max(0.8 * 0.09 * focal / h.depth, 34) / Math.max(h.palmPx, 1);
    const X = (i) => h.sx + (h.pts[2 * i] - h.cx) * k, Y = (i) => h.sy + (h.pts[2 * i + 1] - h.cy) * k;
    const col = held || near ? '120,170,255' : '255,255,255';
    g.lineCap = 'round'; g.lineJoin = 'round';
    g.strokeStyle = `rgba(0,0,0,${held ? 0.25 : 0.18})`; g.lineWidth = 4;
    g.beginPath();
    for (const [a, b] of BONES) { g.moveTo(X(a), Y(a)); g.lineTo(X(b), Y(b)); }
    g.stroke();
    g.strokeStyle = `rgba(${col},${held ? 0.75 : near ? 0.6 : 0.4})`; g.lineWidth = 2;
    g.stroke();
    const ring = Math.max(10, 0.03 * focal / h.depth);
    const flash = now - h.pushFlash < 180 ? 1 - (now - h.pushFlash) / 180 : 0;
    g.beginPath(); g.arc(h.sx, h.sy, ring * (1 + 0.5 * flash) * (h.closed ? 0.75 : 1), 0, Math.PI * 2);
    if (held) { g.fillStyle = `rgba(${col},0.45)`; g.fill(); }
    g.strokeStyle = `rgba(${col},${held || near ? 0.95 : 0.55})`; g.lineWidth = held ? 3 : 2;
    g.stroke();
  }
}

// "Video face": show people's live webcam on their head instead of their realistic 3D head.
const faceOpts = { video: !!store.get('videoFace', false) };
function syncFaceBtn() {
  const btn = $('faceBtn');
  if (!btn) return;
  btn.setAttribute('aria-pressed', String(faceOpts.video));
  btn.title = faceOpts.video ? 'Video face: their webcam on their head (click for the 3D face)'
                             : '3D face: their realistic head, moving with their expressions (click for their webcam)';
}

function startPoseTrack() {
  let w;
  try { w = new Worker('pose_worker.js', { type: 'module' }); } catch (err) { poseFail('this browser cannot run it', err); return; }
  Object.assign(poseTrack, { state: 'loading', worker: w, busy: false, j: null, jAt: 0, lostAt: 0, lastAt: 0,
                             solver: new UpperBodySolver() });
  w.addEventListener('message', (e) => onPoseMessage(w, e.data));
  w.addEventListener('error', (e) => { if (poseTrack.worker === w) poseFail('the tracker stopped', e.message || e); });
  poseTrack.initTimer = setTimeout(() => {
    if (poseTrack.worker === w && poseTrack.state === 'loading') poseFail('the tracker did not start in time');
  }, POSE_INIT_MS);
  w.postMessage({ t: 'init', base: MP_BASE, model: POSE_MODEL });
  if (!poseTrack.video) {
    poseTrack.video = document.createElement('video');
    poseTrack.video.muted = true; poseTrack.video.playsInline = true; poseTrack.video.autoplay = true;
    $('mediaSink').append(poseTrack.video);
  }
  poseTrack.video.srcObject = new MediaStream([local.video]);
  poseTrack.video.play().catch(() => {});
}

function stopPoseTrack(state) {
  clearInterval(poseTrack.timer); clearTimeout(poseTrack.initTimer);
  poseTrack.worker?.terminate();
  Object.assign(poseTrack, { state, worker: null, busy: false, j: null, timer: 0, initTimer: 0 });
  if (poseTrack.video) poseTrack.video.srcObject = null;
}

function poseFail(why, err) {
  console.warn('pose tracking off:', why, err || '');
  poseTrack.why = why;
  stopPoseTrack('failed');
}

function onPoseMessage(w, m) {
  if (poseTrack.worker !== w || !m) return;
  if (m.t === 'ready') {
    clearTimeout(poseTrack.initTimer);
    poseTrack.state = 'running';
    poseTrack.timer = setInterval(poseTick, 1000 / POSE_TRACK_HZ);
  } else if (m.t === 'error') {
    poseFail('the tracker failed', m.msg);
  } else if (m.t === 'pose') {
    poseTrack.busy = false;
    poseTrack.frames++;
    const now = performance.now();
    if (m.world instanceof Float32Array && m.image instanceof Float32Array) {
      const world = [], image = [];
      for (let i = 0; i < 33; i++) {
        world.push({ x: m.world[4 * i], y: m.world[4 * i + 1], z: m.world[4 * i + 2], visibility: m.world[4 * i + 3] });
        image.push({ x: m.image[2 * i], y: m.image[2 * i + 1] });
      }
      noteHips(world, image);
      if (!params.has('noposture')) notePosture(world, now);
      noteBodyDepth(world, image);
      autoBodyFrame(world, image, now);
      const dt = poseTrack.lastAt ? clamp((now - poseTrack.lastAt) / 1000, 1e-3, 0.5) : 1 / POSE_TRACK_HZ;
      poseTrack.lastAt = now;
      try {
        const res = poseTrack.solver.solve(world, image, now / 1000, dt);
        const j = packJoints(res.local);
        if (now - (poseTrack.apAt || 0) > 100) { poseTrack.apAt = now; try { poseTrack.ap = computeIntents(res); } catch (err) { poseTrack.ap = null; console.info('intents', err); } }
        if (j.every((v) => Number.isFinite(v) && Math.abs(v) <= 400)) {
          poseTrack.j = j; poseTrack.jAt = now; poseTrack.seen++;
          if (me.id && now - lastPose > 1000 / POSE_HZ) sendPose(now);
        }
      } catch (err) { console.info('pose solve', err); }
      poseTrack.lostAt = 0;
    } else {
      poseTrack.lostAt ||= now;
      if (now - poseTrack.lostAt > POSE_LOST_MS) poseTrack.j = null;
    }
  }
}

/** One camera frame to the worker, unless one is still there. Its aspect is kept: a squashed
 *  frame would squash the landmarks, and the arm angles with them. */
function poseTick() {
  const v = poseTrack.video, w = poseTrack.worker;
  if (poseTrack.busy || poseTrack.state !== 'running' || !w || !v || v.readyState < 2 || !v.videoWidth || document.hidden) return;
  poseTrack.busy = true;
  const height = Math.max(1, Math.round(320 * v.videoHeight / v.videoWidth));
  createImageBitmap(v, { resizeWidth: 320, resizeHeight: height }).then((bmp) => {
    if (poseTrack.worker !== w) { bmp.close(); return; }
    w.postMessage({ t: 'frame', bmp, ts: performance.now() }, [bmp]);
  }).catch(() => { poseTrack.busy = false; });
}

/** My upper body for the next pose message, or null (not tracked, or the last result is stale). */
// AvatarPilot through my screen (pilot.js `intents`): my eye-finger ray and my head's gaze go
// through the screen into the room I see; the paper's weights over the objects and people shown
// there give one pointing and one gaze target, which every receiver's avatar of me aims at.
// The screen: ?screenW= its width in m (0.34, a laptop), ?screenD= my eyes' distance (0.6).
const AP_VIEW = { D: +(params.get('screenD') || 0.6), W: +(params.get('screenW') || 0.34), drop: 0.1 };
const apRay = new THREE.Raycaster(), apNdc = new THREE.Vector2(), apTmp = new THREE.Vector3();
apRay.firstHitOnly = true;
function computeIntents(res) {
  if (!shown || !res?.P || params.has('noap')) return null;
  const view = {
    ...AP_VIEW, H: AP_VIEW.W / camera.aspect,
    project: (p) => { const v = mjToThree(p[0], p[1], p[2], apTmp).project(camera); return [v.x, v.y, v.z > -1 && v.z < 1]; },
    ray: (x, y) => {
      apRay.setFromCamera(apNdc.set(x, y), camera); apRay.far = 30;
      const h = sceneRoot ? apRay.intersectObject(sceneRoot, true).find((i) => i.object.isMesh) : null;
      return { hit: threeToMj(h ? h.point : apRay.ray.at(3, apTmp)) };
    },
  };
  const cands = [];
  for (const id of shown.byName.values()) { const b = bodies.get(id); if (b) cands.push({ p: threeToMj(b.node.getWorldPosition(apTmp)) }); }
  for (const p of peers.values()) if (p.bodyHead) cands.push({ p: threeToMj(apTmp.set(...p.bodyHead)) });
  const L = res.local;
  const G = [3, 6, 9, 12, 15].reduce((q, j) => qMul(q, L[j] || QI()), QI());
  return pilotIntents(res.P, res.C, view, cands, qRot(G, [0, 0, 1]));
}

function bodyJoints() {
  return poseTrack.j && performance.now() - poseTrack.jAt < POSE_STALE_MS ? poseTrack.j : null;
}

/* ------------------------------------------------------------------ making my body */
// At join (or from the Body button), a person can give the room a full body: a turnaround in
// front of their own camera (8 frames as they turn once, CAPTURE) or a few photos. They go to the
// server as JPEGs (re-encoded here, which also drops EXIF and GPS); the server builds the body and
// tells the room. The upload key from the welcome proves who is asking; the avatar's own key, kept
// in this tab's sessionStorage, lets a reload claim the same body back instead of building again.
// I never see my own body: this is first person.
const mine = { enabled: false, mode: '', key: null, cooldown: 120, status: 'none', url: null, kind: '', note: '',
               busy: false, claim: '' };
// Where the pictures go, said in the body panel before anyone sends any (by the server's mode).
const BODY_WHERE = {
  standin: "The pictures go to this room's server to build the body; it is kept in memory only and forgotten soon after you leave.",
  modal: "The pictures go to this room's server and from there to a GPU service on Modal that builds the body. Neither keeps the pictures once it is built; the body is kept in the server's memory only and forgotten soon after you leave.",
};
const UPLOAD_RETRIES = 4;                         // a busy server's short Retry-After, at most this often
let capture = null;                               // {cancelled} while the turnaround runs

const session = {
  get(k) { try { return JSON.parse(sessionStorage.getItem(k) || 'null'); } catch { return null; } },
  set(k, v) { try { sessionStorage.setItem(k, JSON.stringify(v)); } catch { /* private mode */ } },
  del(k) { try { sessionStorage.removeItem(k); } catch { /* private mode */ } },
};
const bodySkipped = () => { try { return !!localStorage.getItem('rc.bodySkip'); } catch { return false; } };

function setBodyStatus(text) { $('bodyStatus').textContent = text || ''; }

/** The Body button and the panel's buttons, for what is possible right now. */
function syncBodyUi() {
  const btn = $('bodyBtn');
  btn.hidden = !mine.enabled;
  const building = mine.status === 'building' || mine.busy;
  btn.disabled = building;
  btn.dataset.state = mine.status;
  btn.title = building ? 'Your body is being built…' : mine.status === 'ready' ? 'Your full body (make a new one)' : 'Show the others all of you';
  const camOff = !local.video;
  $('bodyCamBtn').disabled = camOff || building;
  $('bodyPhotoBtn').disabled = building;
  $('bodyCamHint').hidden = !camOff;
}

function openBodyPanel() { syncBodyUi(); togglePanel('bodyPanel', true); }

/** Closed by one of its own buttons: the first-visit help comes next. */
function closeBodyPanel() {
  togglePanel('bodyPanel', false);
  if (!store.get('helpSeen', false)) { togglePanel('help', true); store.set('helpSeen', true); }
}

/** My own "avatar" messages (and what a claim brings back). */
function onMyAvatar(info) {
  const was = mine.status, claim = mine.claim;
  if (['building', 'ready', 'failed', 'none'].includes(info?.status)) mine.claim = '';
  switch (info?.status) {
    case 'building': mine.status = 'building'; break;
    case 'ready': {
      if (typeof info.url !== 'string' || !AVATAR_URL.test(info.url)) break;
      const fresh = info.url !== mine.url;
      mine.status = 'ready'; mine.url = info.url; mine.kind = String(info.kind || '');
      mine.note = typeof info.note === 'string' ? info.note : '';
      // The body I have is not the one my key is for (another tab of mine took over the one I
      // was building): that key claims nothing of mine any more.
      const held = session.get('rc.avatar');
      if (held && typeof held.aid === 'string' && info.url !== `/avatars/${held.aid}.bin`) session.del('rc.avatar');
      loadSelfBody(info.url);
      if (was === 'building' && fresh) {
        const extra = mine.kind === 'standin' ? ` (${mine.note || 'a simple stand-in body'})` : '';
        toast('Your full body is ready — the others now see all of you' + extra);
        setBodyStatus('Your body is ready.');
      } else if (was === 'building') setBodyStatus('');
      break;
    }
    case 'failed':
      mine.status = mine.url ? 'ready' : 'failed';
      toast(`Your body could not be built${info.note ? ': ' + info.note : ''}`, 'error');
      setBodyStatus('Building your body failed. You can try again.');
      break;
    case 'none':                                   // another tab of mine took it over, or my claim found nothing
      Object.assign(mine, { status: 'none', url: null, kind: '' });
      session.del('rc.avatar');
      selfBody.gen++; disposeSelfBody(); Object.assign(selfBody, { state: 'none', url: null });
      if (was === 'building') setBodyStatus('');
      // The body this tab had is gone (the server restarted, or it was kept too long unclaimed):
      // offer a new one as on a first visit, or say so when it went during the call.
      if (claim === 'join' && !bodySkipped() && $('bodyPanel').hidden && !capture) {
        if (local.video) { syncBodyUi(); maybeAutoBody(); } else openBodyPanel();
      }
      else if (claim === 'reconnect') toast('Your full body was not kept by the server — press Body to make a new one');
      break;
    default: return;
  }
  syncBodyUi();
  syncPoseTrack();
  renderPeople();
}

/** The turnaround: count down, then CAPTURE.frames frames CAPTURE.everyMs apart while the person
 *  turns once. Frames are drawn unmirrored (the preview is mirrored by CSS only). The camera is
 *  asked for 720p meanwhile and put back to VIDEO afterwards, whatever happens. */
async function captureTurnaround() {
  const track = local.video;
  if (!track) throw new Error('the camera is off');
  const overlay = $('bodyCapture'), video = $('bodyCapVideo'), cap = { cancelled: false };
  capture = cap;
  const stop = () => { if (cap.cancelled) throw new Error('cancelled'); };
  overlay.hidden = false;
  video.srcObject = new MediaStream([track]);
  video.play().catch(() => {});
  $('bodyProgress').textContent = '';
  $('bodyGuide').textContent = 'Step back until the camera sees you from head to knees — feet if you can. '
    + 'When the count ends, turn slowly once all the way round.';
  try {
    try { await track.applyConstraints({ width: { ideal: 1280 }, height: { ideal: 720 } }); } catch { /* keeps what it has */ }
    for (let k = CAPTURE.count; k >= 1; k--) { $('bodyCount').textContent = String(k); await sleep(1000); stop(); }
    $('bodyCount').textContent = '';
    const shots = [], t0 = performance.now();
    for (let k = 1; k <= CAPTURE.frames; k++) {
      const due = t0 + (k - 1) * CAPTURE.everyMs - performance.now();
      if (due > 0) await sleep(due);
      stop();
      $('bodyProgress').textContent = `Turn… ${k}/${CAPTURE.frames}`;
      shots.push(await frameJpeg(video, video.videoWidth, video.videoHeight));
    }
    return shots;
  } finally {
    try { await track.applyConstraints(VIDEO); } catch { /* the track may be gone */ }
    overlay.hidden = true;
    video.srcObject = null;
    $('bodyCount').textContent = '';
    if (capture === cap) capture = null;
  }
}

/** Any drawable into a JPEG, as base64 (scaled to `w` x `h`). */
async function frameJpeg(src, w, h) {
  if (!(w > 0 && h > 0)) throw new Error('no picture yet');
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  c.getContext('2d').drawImage(src, 0, 0, w, h);
  const blob = await new Promise((res) => c.toBlob(res, 'image/jpeg', CAPTURE.quality));
  if (!blob) throw new Error('could not encode the picture');
  const url = await new Promise((res, rej) => { const r = new FileReader(); r.onload = () => res(r.result); r.onerror = rej; r.readAsDataURL(blob); });
  return String(url).slice(String(url).indexOf(',') + 1);
}

/** Photos: the first CAPTURE.maxFiles, upright (EXIF orientation applied), at most
 *  CAPTURE.photoMax on the long side, re-encoded as JPEG (which also drops EXIF and GPS). */
async function photosJpeg(files) {
  const out = [];
  for (const f of [...files].slice(0, CAPTURE.maxFiles)) {
    const bmp = await createImageBitmap(f);
    try {
      const k = Math.min(1, CAPTURE.photoMax / Math.max(bmp.width, bmp.height));
      out.push(await frameJpeg(bmp, Math.round(bmp.width * k), Math.round(bmp.height * k)));
    } finally { bmp.close(); }
  }
  return out;
}

async function uploadBody(mode, images) {
  setBodyStatus('Sending your pictures…');
  const payload = JSON.stringify({ room: roomId, peer: me.id, key: mine.key, mode, images_b64: images });
  // Who I am goes in headers as well: the server checks them before it reads the pictures.
  const headers = { 'Content-Type': 'application/json', 'X-Roomcall-Room': roomId,
                    'X-Roomcall-Peer': me.id || '', 'X-Roomcall-Key': mine.key || '' };
  let res, body = {};
  for (let attempt = 0; ; attempt++) {
    try {
      res = await fetch('avatar', { method: 'POST', headers, body: payload });
      body = await res.json().catch(() => ({}));
    } catch {
      setBodyStatus('Could not reach the server — try again.');
      return false;
    }
    // Busy checking other people's pictures: it says when to come back, in a few seconds.
    const wait = Number(body.retry ?? res.headers.get('Retry-After'));
    if (res.status !== 503 || !(wait > 0 && wait <= 10) || attempt >= UPLOAD_RETRIES) break;
    setBodyStatus('The server is busy — sending again in a moment…');
    await sleep(wait * 1000);
  }
  if (res.status === 202 && typeof body.avatar === 'string' && typeof body.key === 'string') {
    session.set('rc.avatar', { aid: body.avatar, akey: body.key });
    onMyAvatar({ status: 'building' });
    const text = 'Building your body… usually ~20 s, up to 2 min when the GPU has to start.';
    setBodyStatus(text);
    toast(text);
    return true;
  }
  if (res.status === 429) {
    const s = Number(body.retry ?? res.headers.get('Retry-After')) || mine.cooldown;
    setBodyStatus(`You can make a new body in ${Math.ceil(s)} s`);
  } else setBodyStatus(String(body.error || `The server could not take it (HTTP ${res.status})`));
  return false;
}

/** `files` null: the turnaround from my camera; else the photos picked. */
async function makeBody(files) {
  if (mine.busy || !me.id) return;
  mine.busy = true; syncBodyUi();
  try {
    let images;
    if (!files) {
      togglePanel('bodyPanel', false);
      try { images = await captureTurnaround(); } catch (err) {
        if (String(err?.message) !== 'cancelled') setBodyStatus('The capture stopped: ' + (err?.message || err));
        else setBodyStatus('');
        openBodyPanel();
        return;
      }
    } else {
      setBodyStatus('Preparing your photos…');
      images = await photosJpeg(files);
      if (!images.length) return;
    }
    if (await uploadBody(files ? 'photo' : 'turnaround', images)) closeBodyPanel();
    else openBodyPanel();
  } catch (err) {
    setBodyStatus('Could not use those pictures: ' + (err?.message || err));
    openBodyPanel();
  } finally { mine.busy = false; syncBodyUi(); }
}

$('bodyBtn').addEventListener('click', () => ($('bodyPanel').hidden ? openBodyPanel() : togglePanel('bodyPanel', false)));
$('bodyCamBtn').addEventListener('click', () => makeBody(null));
$('bodyPhotoBtn').addEventListener('click', () => $('bodyFiles').click());
$('bodyFiles').addEventListener('change', (e) => {
  const files = [...(e.target.files || [])];       // a copy: clearing the input empties the live list
  e.target.value = '';                             // so picking the same photos again is a change
  if (files.length) makeBody(files);
});
$('bodySkipBtn').addEventListener('click', () => {
  try { localStorage.setItem('rc.bodySkip', '1'); } catch { /* private mode */ }
  closeBodyPanel();
});
$('bodyCancelBtn').addEventListener('click', () => { if (capture) capture.cancelled = true; });

/* ------------------------------------------------------------------ making my body: by itself, from one frame */
// With my camera on and no body yet, the room makes one without being asked: it watches my pose
// tracker for a good frame (face and both shoulders clearly in view, facing the camera, held still
// for a moment), takes that frame at the camera's best resolution and sends it as one photo. The
// GPU model (LHM++) makes the whole person from it, legs included when the camera sees only the
// top half. The turnaround and photos in the Body panel stay, for a better body; Skip there turns
// this off. If no good frame comes in AUTO_BODY.waitMs, the panel opens as before.
const AUTO_BODY = { waitMs: 30000, steadyMs: 800, minShoulders: 0.16, vis: 0.65, grabWaitMs: 1500 };
const autoBody = { state: 'idle', since: 0, okSince: 0 };   // idle | watching | grabbing | done

/** Start watching for a good frame, if I could get a body that way and have none coming. */
function maybeAutoBody() {
  if (autoBody.state !== 'idle' || !joined || !mine.enabled || !local.video || capture || mine.busy) return;
  if (mine.status !== 'none' || mine.claim || session.get('rc.avatar') || bodySkipped()) return;
  Object.assign(autoBody, { state: 'watching', since: performance.now(), okSince: 0 });
  toast('Making your 3D body from your camera: look at the camera for a moment');
  setBodyStatus('Waiting for a clear view of you to make your body…');
}

/** Each pose result while watching: is this a frame worth building from? */
function autoBodyFrame(world, image, now) {
  if (autoBody.state !== 'watching') return;
  if (!local.video || bodySkipped() || mine.status !== 'none' || mine.busy || capture) { autoBody.state = 'done'; return; }
  if (now - autoBody.since > AUTO_BODY.waitMs) {
    autoBody.state = 'done';
    setBodyStatus('');
    if ($('bodyPanel').hidden) openBodyPanel();
    return;
  }
  const v = (i) => (world[i]?.visibility ?? 0) > AUTO_BODY.vis;
  const nose = image[0], ls = image[11], rs = image[12];
  const span = Math.abs(ls.x - rs.x);
  const facing = nose.x > Math.min(ls.x, rs.x) && nose.x < Math.max(ls.x, rs.x);
  const level = Math.abs(ls.y - rs.y) < 0.35 * span;
  const inFrame = nose.y > 0.12 && nose.y < 0.75 && Math.min(ls.x, rs.x) > 0.02 && Math.max(ls.x, rs.x) < 0.98;
  const good = [0, 2, 5, 11, 12].every(v) && span > AUTO_BODY.minShoulders && facing && level && inFrame;
  if (!good) { autoBody.okSince = 0; return; }
  autoBody.okSince ||= now;
  if (now - autoBody.okSince >= AUTO_BODY.steadyMs) grabAutoBody();
}

/** The frame, at up to 720p (the call's own 320x240 would leave the face a few pixels), then the
 *  camera back to VIDEO whatever happens; then the usual upload as one photo. */
async function grabAutoBody() {
  autoBody.state = 'grabbing';
  const track = local.video, video = poseTrack.video;
  let image = null;
  try {
    if (!track || !video) throw new Error('the camera is off');
    const before = video.videoWidth;
    try { await track.applyConstraints({ width: { ideal: 1280 }, height: { ideal: 720 } }); } catch { /* keeps what it has */ }
    const t0 = performance.now();
    while (video.videoWidth === before && performance.now() - t0 < AUTO_BODY.grabWaitMs) await sleep(100);
    await sleep(250);                              // a frame or two at the new size, exposure settled
    image = await frameJpeg(video, video.videoWidth, video.videoHeight);
  } catch (err) {
    console.info('automatic body: no frame', err?.message || err);
  } finally {
    try { await track?.applyConstraints(VIDEO); } catch { /* the track may be gone */ }
  }
  if (!image || mine.status !== 'none' || mine.busy || bodySkipped()) { autoBody.state = image ? 'done' : 'idle'; return; }
  mine.busy = true; syncBodyUi();
  try {
    const ok = await uploadBody('photo', [image]);
    autoBody.state = 'done';
    if (!ok && $('bodyPanel').hidden) openBodyPanel();
  } finally { mine.busy = false; syncBodyUi(); }
}

/* ------------------------------------------------------------------ adding a room: a scan, sent into the call */
// Someone who has just scanned a room with the LiteReality Scanner app sends it straight into the
// call, usually from that phone with the room link opened there: Add room, pick the scan (iOS
// Files compresses the scan's folder into a .zip; a bare room.usdz works too, in flat colours),
// and it goes to this room's server as one POST /scan. The server builds the QUICK room from it in
// seconds and swaps THIS room to it (other rooms on the link keep theirs), then, where it can, has
// realistic objects made, each batch one more version. The rooms themselves come in through the
// version machinery above like any other version. What this section adds is the upload, and the
// progress the server tells the whole room ("scan" messages, one job per room at a time) on a card
// under the room chip. Who is asking goes in headers with the welcome's key, as for bodies, so a
// refusal (a limit, a stranger) comes before the scan is read. No dialogs or file-system pickers
// beyond <input type=file>: this has to work in iPhone Safari and inside Zoom.
const SCAN = {
  maxBytes: 200 * 1024 * 1024,                     // the server's default cap, until its welcome says its own
  maxFiles: 3000,                                  // members in a scan zip, as the server counts them
  cooldown: 60,                                    // s between one person's uploads (the server's default)
  pollMs: 5000, quietMs: 8000,                     // my job: ask GET /scan/<job> once its messages go quiet
  doneHideMs: 9000, failHideMs: 16000, stoppedHideMs: 3000, staleMs: 20 * 60 * 1000,
  timeoutMs: 30 * 60 * 1000,                       // one upload, however slow the phone's network
  // A busy server's short Retry-After is waited out and the scan sent again, at most this often,
  // and only for a scan this small: a browser hears "busy" only once it has sent all of it.
  retries: 2, retryBytes: 8 * 1024 * 1024,
  busyAskMs: 5000,                                 // a build this quiet may have ended unheard: ask before refusing
  rivalMs: 2500,                                   // see checkRival
  swapWaitMs: 15000,                               // "done" waits at most this long for its version to go in
  keepJobs: 12,                                    // jobs remembered (the room's latest is always kept)
};
const SCAN_TYPES = { zip: 'application/zip', usdz: 'model/vnd.usdz+zip' };
const SCAN_ORDER = { uploading: 0, building: 1, quick: 2, objects: 3, done: 4, failed: 4 };
const SCAN_ACTIVE = new Set(['uploading', 'building', 'quick', 'objects']);
const SCAN_BUSY = new Set(['uploading', 'building']);   // the server takes no other upload for the room meanwhile
const SCAN_ENDED = new Set(['done', 'failed']);
const SCAN_JOB = /^[A-Za-z0-9_.:-]{1,80}$/;
const scans = {
  enabled: true,      // this server takes scans: assumed until its welcome or a refusal says otherwise
  realistic: null,    // whether it goes on to realistic objects (null: it has not said)
  maxBytes: SCAN.maxBytes, cooldown: SCAN.cooldown,
  // My upload, from the pick until the server answers: {xhr, name, size, progress, phase, job,
  // opened, ended, cancelled, said, rival, dropped, wake}. phase: checking (the file is looked at
  // here) -> sending -> sent (all of it is out: the server is checking it), or waiting (a busy
  // server: sent again in a moment). job: the server's id for it, once it is heard.
  up: null,
  last: null,         // the latest upload, also after it ended here: its job can still be heard of
  note: null,         // how my upload ended, when no job of the room's says it: {key, title, detail, up}
  ids: new Set(),     // my peer ids on this page (a reconnect is a new one): "by" me
  mine: new Set(),    // the jobs this page started
  jobs: new Map(),    // every job heard of here, by id: {id, status, detail, progress, by, mine, at, reached}
  job: null,          // the room's job: the newest heard of. The card follows it (after my upload)
  complete: false,    // this room's scan is all in: its versions are the room, not a preview (until the next scan's room)
  closed: '',         // the card was put away at this view's key; the next one brings it back
  nextAt: 0,          // my cooldown ends (performance.now() ms)
  held: null,         // the "done" toast, until the version it is about is on screen: {j, text, timer}
  hideTimer: 0, noteTimer: 0, pollTimer: 0, hinted: false,
};

// Where the scan goes, said in the panel before anyone sends one (by what the server does with it).
const SCAN_WHERE = {
  quick: "The scan goes to this room's server, which builds the room from it. Everyone in this room sees the new "
    + 'room; other rooms on this link keep theirs.',
  realistic: "The scan goes to this room's server, which builds the room from it; for the realistic objects, a "
    + 'cut-out photo of each object goes on to a GPU service (TRELLIS, on Modal). Everyone in this room sees the '
    + 'new room; other rooms on this link keep theirs.',
};
// The server's details are whole sentences ("Quick room ready — realistic objects are next",
// "Failed: …"); the card's title already says the first half, so the detail keeps the rest.
const SCAN_SAID = /^(uploading the scan…(\s*\d+(\.\d+)?\s*(%|MB))?|building the quick room…|quick room ready|the room is ready|making realistic objects(…|:)|realistic objects stopped:|done:|done\s*—|failed:|stopped:)\s*/i;
function scanDetail(text) {
  let t = String(text ?? '').trim().slice(0, 300);
  for (let i = 0; i < 2; i++) {
    t = t.replace(SCAN_SAID, '').trim();
    if (/^\(.*\)$/.test(t)) t = t.slice(1, -1).trim();
    t = t.replace(/^[—–:,;-]\s*/, '');
  }
  return t ? t[0].toUpperCase() + t.slice(1) : '';
}
/** A detail made a sentence, for when another one follows it. */
const sentence = (t) => (t && !/[.!?…]$/.test(t) ? t + '.' : t);
const sizeMB = (n) => (n < 1048576 ? `${Math.max(1, Math.round(n / 1024))} KB` : `${(n / 1048576).toFixed(n < 10 * 1048576 ? 1 : 0)} MB`);
const blobBytes = (b) => (b.arrayBuffer ? b.arrayBuffer() : new Response(b).arrayBuffer());
const isMe = (id) => !!id && (id === me.id || scans.ids.has(id));
const scanName = (id) => (isMe(id) ? 'You' : peers.get(id)?.name || 'Someone');

/** What the welcome says about scans, if this server says anything: {enabled, mode, max_bytes,
 *  cooldown}, and the room's latest "scan" message for someone joining in the middle of one. */
function onScanWelcome(m) {
  if (me.id) scans.ids.add(me.id);
  const info = m.scans && typeof m.scans === 'object' ? m.scans : null;
  if (info) {
    const mode = typeof info.mode === 'string' ? info.mode : '';
    scans.enabled = info.enabled !== false && mode !== 'off';
    scans.realistic = mode ? mode === 'realistic' : typeof info.realistic === 'boolean' ? info.realistic : null;
    if (Number(info.max_bytes) > 0) scans.maxBytes = Number(info.max_bytes);
    if (Number(info.cooldown) > 0) scans.cooldown = Number(info.cooldown);
  }
  // Someone joining mid-build sees it like everyone else; one joining after it ended only gets
  // its outcome (the stage tag), not an old toast or card. A reconnect of mine hears it all.
  if (m.scan && typeof m.scan === 'object') onScan(m.scan, { quiet: !welcomed });
  // My job, after a reconnect: what the server said while this socket was away.
  if (scans.job?.mine && SCAN_ACTIVE.has(scans.job.status) && !scans.up) pollScan(true);
  syncScanUi();
}

/** The Rooms button, the help row and the panel, for what is possible right now. */
function syncScanUi() {
  const wait = Math.ceil((scans.nextAt - performance.now()) / 1000), up = scans.up;
  const pick = $('scanPickBtn');
  pick.disabled = !!up || wait > 0 || !me.id;
  pick.textContent = up ? (up.phase === 'checking' ? 'Checking…' : 'Sending…') : wait > 0 ? `Choose the scan (in ${wait} s)` : 'Choose the scan';
  $('scanRealNote').hidden = scans.realistic === false;
  $('scanStepDrop').hidden = IS_TOUCH;             // a computer can take the zip by drag and drop
  $('scanWhere').textContent = scans.realistic ? SCAN_WHERE.realistic : SCAN_WHERE.quick;
  // What adding a room would do to the one being added here (before anyone picks a file).
  const j = scans.job;
  let note = '';
  if (j && !up && SCAN_BUSY.has(j.status)) {
    note = j.mine ? 'Your last scan is still being built: you can add another once it is in.'
      : `${scanName(j.by)} is adding a room here right now: you can add yours once it is in.`;
  } else if (j && !up && SCAN_ACTIVE.has(j.status)) {
    note = 'Realistic objects are still being made for this room: adding another room stops them.';
  }
  $('scanRoomNote').textContent = note;
  $('scanRoomNote').hidden = !note;
  if (!$('roomsPanel').hidden) renderRooms(); else syncRoomsBtn();
}

function setScanStatus(text, error = false) {
  const el = $('scanStatus');
  el.textContent = text || '';
  el.classList.toggle('error', !!error);
}

/** A refusal before anything was sent: said in the panel, or as a toast when the panel is closed. */
function scanRefused(text) {
  setScanStatus(text, true);
  if ($('scanPanel').hidden) toast(text, 'error');
}

function openScanPanel() {
  $('roomsBtn').classList.remove('hint');
  syncScanUi();
  togglePanel('scanPanel', true);
}

/** .zip or .usdz, by name (iOS hands over real names), else by type. */
function scanKind(file) {
  const name = String(file?.name || '').toLowerCase();
  if (name.endsWith('.zip')) return 'zip';
  if (name.endsWith('.usdz')) return 'usdz';
  if (/^application\/(x-)?zip(-compressed)?$/.test(file?.type || '')) return 'zip';
  if (file?.type === SCAN_TYPES.usdz) return 'usdz';
  return null;
}

/** The names in a zip, from its central directory at the end of the file (so a 150 MB scan costs
 *  two small reads, not a load). null when it cannot tell — zip64, a prefixed archive, anything
 *  odd: the server reads it properly either way. */
async function zipNames(file) {
  try {
    const tailLen = Math.min(file.size, 22 + 65535);
    const tail = new DataView(await blobBytes(file.slice(file.size - tailLen)));
    let eocd = -1;
    for (let i = tailLen - 22; i >= 0; i--) if (tail.getUint32(i, true) === 0x06054b50) { eocd = i; break; }
    if (eocd < 0) return null;
    const count = tail.getUint16(eocd + 10, true), size = tail.getUint32(eocd + 12, true), at = tail.getUint32(eocd + 16, true);
    if (count === 0xffff || size === 0xffffffff || at === 0xffffffff || size > 8e6 || at + size > file.size) return null;
    const cd = new DataView(await blobBytes(file.slice(at, at + size)));
    const utf8 = new TextDecoder(), names = [];
    let links = false;
    for (let p = 0; p + 46 <= cd.byteLength && names.length < count;) {
      if (cd.getUint32(p, true) !== 0x02014b50) return null;
      const n = cd.getUint16(p + 28, true), extra = cd.getUint16(p + 30, true), note = cd.getUint16(p + 32, true);
      // made on unix (high byte of "version made by" = 3) with a symlink's file mode
      if (cd.getUint8(p + 5) === 3 && ((cd.getUint32(p + 38, true) >>> 16) & 0o170000) === 0o120000) links = true;
      names.push(utf8.decode(new Uint8Array(cd.buffer, cd.byteOffset + p + 46, n)));
      p += 46 + n + extra + note;
    }
    return { count: Math.max(count, names.length), names, links };
  } catch { return null; }
}

/** The .usdz files a zip holds, as the server finds the room in it: not folders, and not a Mac's
 *  or Windows' own copies (__MACOSX/…, ._room.usdz). */
function zipUsdz(names) {
  return names.filter((raw) => {
    if (raw.endsWith('/') || raw.endsWith('\\')) return false;
    const parts = raw.replace(/\\/g, '/').split('/').filter((p) => p && p !== '.');
    const leaf = parts[parts.length - 1] || '';
    return leaf.toLowerCase().endsWith('.usdz') && !leaf.startsWith('._') && !parts.some((p) => p.toLowerCase() === '__macosx');
  }).map((raw) => raw.replace(/\\/g, '/').split('/').pop().toLowerCase());
}

/** A first look before sending: a phone on a slow network should not spend a minute uploading
 *  something the server will only refuse. '' when it looks like a scan (or cannot be told). */
async function checkScan(file, kind) {
  if (!file.size) return 'That file is empty.';
  if (file.size > scans.maxBytes) return `That scan is ${sizeMB(file.size)}; this room takes up to ${sizeMB(scans.maxBytes)}.`;
  const head = new Uint8Array(await blobBytes(file.slice(0, 4)));
  if (head[0] !== 0x50 || head[1] !== 0x4b) {        // "PK": a usdz is a zip too
    return kind === 'zip' ? 'That file is not a zip archive.' : 'That file is not a RoomPlan room.usdz.';
  }
  if (kind !== 'zip') return '';
  const zip = await zipNames(file);
  if (!zip) return '';
  if (zip.count > SCAN.maxFiles) return `That zip holds ${zip.count} files; a scan has at most ${SCAN.maxFiles}.`;
  if (zip.links) return 'That zip holds links (symlinks), which a scan never has.';
  // The server takes room.usdz (in any folder of the zip), else the one .usdz there is, whatever
  // its name: the scanner's own export can be MyRoom.usdz.
  const usdz = zipUsdz(zip.names);
  if (!usdz.length) return "There is no room.usdz in that zip. Compress the scan's own folder: the one holding room.usdz and the frame_… photos.";
  if (usdz.length > 1 && !usdz.includes('room.usdz')) return "That zip holds several .usdz files and none is room.usdz. Compress the scan's own folder.";
  return '';
}

/** Whether this room is taking a scan already. The server builds one at a time per room, and it
 *  turns a second down before reading it, but a browser hears that only once it has sent all of
 *  it: minutes, from a phone. '' when the room is free (or this page cannot tell: the server
 *  decides then). A build quiet for a while may have ended unheard: the server is asked first. */
async function roomBusy() {
  let j = scans.job;
  if (!j || !SCAN_BUSY.has(j.status)) return '';
  if (performance.now() - j.at > SCAN.busyAskMs) {
    if ((await askScan(j)) === 'gone') setScanJob(j.id, 'failed', { quiet: true, detail: 'The server no longer has it.' });
    j = scans.job;
    if (!j || !SCAN_BUSY.has(j.status)) return '';
  }
  return j.mine ? 'Your last scan is still being built. Wait for it, then add another.'
    : `${scanName(j.by)} is adding a room here right now. Wait for it, then try again.`;
}

/** One POST /scan with the file as the body, streamed from disk. XMLHttpRequest rather than fetch:
 *  only it reports upload progress (in Safari too). Resolves {status, body, retry}; status 0 is a
 *  network failure, -1 an abort (a cancel, or see checkRival). */
function sendScan(file, kind, up) {
  return new Promise((resolve) => {
    const xhr = new XMLHttpRequest();
    up.xhr = xhr;
    xhr.open('POST', 'scan');
    xhr.timeout = SCAN.timeoutMs;
    xhr.setRequestHeader('Content-Type', SCAN_TYPES[kind]);
    xhr.setRequestHeader('X-Roomcall-Room', roomId);
    xhr.setRequestHeader('X-Roomcall-Peer', me.id || '');
    xhr.setRequestHeader('X-Roomcall-Key', me.key || '');
    // All of it sent: the server is checking it now (seconds, for a big scan). Cancel is no
    // longer offered: the server may already have it, and its messages say what it does with it.
    const sent = () => { if (up.phase === 'sending') { up.phase = 'sent'; renderScanCard(); } };
    xhr.upload.addEventListener('progress', (e) => {
      if (!e.lengthComputable || !e.total) return;
      up.progress = clamp(e.loaded / e.total, 0, 1);
      if (e.loaded >= e.total) sent(); else renderScanCard();
      checkRival();
    });
    xhr.upload.addEventListener('load', sent);
    const end = (status) => {
      let body = {};
      try { body = JSON.parse(xhr.responseText || '{}') || {}; } catch { /* not JSON: a proxy's error page */ }
      resolve({ status, body, retry: Number(xhr.getResponseHeader('Retry-After')) || 0 });
    };
    xhr.addEventListener('load', () => end(xhr.status));
    xhr.addEventListener('error', () => end(0));
    xhr.addEventListener('timeout', () => end(0));
    xhr.addEventListener('abort', () => end(-1));
    up.phase = 'sending';
    up.progress = 0;
    up.opened = performance.now();
    renderScanCard();
    xhr.send(file);
  });
}

/** Someone else's upload into this room was taken while mine has not been heard of (the server
 *  names an upload it takes at once, in a message to the room): the server will turn mine down,
 *  but only once all of it has been sent. Stop sending now. A moment's grace first, for my own
 *  "uploading" message to arrive. */
function checkRival() {
  const up = scans.up;
  if (!up?.rival || up.job || up.phase !== 'sending' || performance.now() - up.opened < SCAN.rivalMs) return;
  up.xhr?.abort();
}

/** Add room: check the file, send it, and say how that went. The rest is the server's messages. */
async function addRoom(file) {
  if (scans.up) { toast(scans.up.phase === 'checking' ? 'Still looking at the scan you picked' : 'Your scan is still being sent'); return; }
  if (!me.id) { scanRefused('Not connected to the room right now — try again in a moment.'); return; }
  const kind = scanKind(file);
  if (!kind) { scanRefused("That is not a scan: pick the scan folder's .zip, or its room.usdz."); return; }
  const wait = Math.ceil((scans.nextAt - performance.now()) / 1000);
  if (wait > 0) { scanRefused(`You can add another room in ${wait} s.`); return; }
  const up = { xhr: null, name: String(file.name || 'scan').slice(0, 80), size: file.size, progress: 0, phase: 'checking', job: null,
               opened: 0, ended: 0, cancelled: false, said: false, rival: '', dropped: false, wake: null };
  scans.up = scans.last = up;
  clearNote();
  addEventListener('beforeunload', guardUnload);
  syncScanUi();
  setScanStatus('Checking the scan…');
  let res = null;
  try {
    const why = (await checkScan(file, kind)) || (await roomBusy());
    if (why) { scanRefused(why); return; }
    setScanStatus('');
    togglePanel('scanPanel', false);               // the card shows the progress, for everyone
    renderPeople();
    for (let attempt = 0; ; attempt++) {
      res = await sendScan(file, kind, up);
      if (up.cancelled || up.dropped) break;
      // Busy (other uploads on this server): it says when to come back, soon.
      if (res.status !== 503 || !(res.retry > 0 && res.retry <= 10) || attempt >= SCAN.retries || file.size > SCAN.retryBytes) break;
      up.phase = 'waiting';
      renderScanCard();
      await new Promise((resolve) => {
        const t = setTimeout(resolve, res.retry * 1000);
        up.wake = () => { clearTimeout(t); resolve(); };   // Cancel, while it waits
      });
      up.wake = null;
      if (up.cancelled) break;
    }
  } finally {
    up.ended = performance.now();
    if (scans.up === up) { scans.up = null; removeEventListener('beforeunload', guardUnload); }
    syncScanUi();
    renderScanCard();
    renderPeople();
  }
  if (!res) return;
  const { status, body } = res;
  if (status === 202 && typeof body.job === 'string' && SCAN_JOB.test(body.job)) {   // taken, even if Cancel came too late
    scans.mine.add(body.job);
    up.job = body.job;
    scans.nextAt = performance.now() + scans.cooldown * 1000;
    syncScanUi();
    // The server's own messages take it from here; until the first one, it is building.
    const j = scans.jobs.get(body.job);
    if (!j || j.status === 'uploading') setScanJob(body.job, 'building', { by: me.id });
    schedulePoll();
    return;
  }
  up.said = true;
  if (up.cancelled) {                               // no error: the card says so, briefly
    showNote(up, 'Upload stopped', 'You stopped sending it.', SCAN.stoppedHideMs);
    return;
  }
  const j = up.job ? scans.jobs.get(up.job) : null;
  if (up.dropped || j?.status === 'failed') {       // the server has told the room why already
    setScanStatus(j?.detail || 'The server turned the scan down.', true);
    return;
  }
  const detail = scanDetail(typeof body.detail === 'string' ? body.detail : typeof body.error === 'string' ? body.error : '');
  let text;
  if (up.rival) text = `${scanName(up.rival)} started adding a room here just before you. Wait for it, then try again.`;
  else if (status === 0 || status === -1) {
    text = up.progress < 1
      ? 'The upload stopped part-way (the connection dropped, or the server turned it down). Keep this page open while it sends, and try again.'
      : 'The connection dropped just as the scan arrived. If the room does not change in a moment, try again.';
  } else if (status === 404 || status === 405) {
    scans.enabled = false;                         // an older server: no scans here
    text = 'This room server does not take scans.';
  } else if (status === 413) text = detail || `That scan is too big for this server (at most ${sizeMB(scans.maxBytes)}).`;
  else if (status === 429) {
    const s = res.retry || Number(body.retry) || 0;
    if (s > 0) scans.nextAt = Math.max(scans.nextAt, performance.now() + s * 1000);
    const said = /\d+\s*(s|secs?|seconds?|min|minutes?|h|hours?)\b/i.test(detail);   // it already said when
    text = sentence(detail || 'Too many rooms added just now') + (s > 0 && !said ? ` Try again in ${Math.ceil(s)} s.` : '');
  } else if (status === 401 || status === 403) text = detail || 'The server did not recognise this page — reload it and try again.';
  else if (status === 503) text = detail || 'The server cannot build rooms right now — try again in a minute.';
  else text = detail || `The server could not use that scan (HTTP ${status}).`;
  // The card showed this upload: it says what happened, with a toast; the panel has it too, for
  // the next try. A server job of it stays the server's to end (its messages are the truth).
  showNote(up, 'Your scan could not be added', text, SCAN.failHideMs);
  toast(`Your scan could not be added: ${text}`, 'error');
  setScanStatus(text, true);
  syncScanUi();
}

/** How my upload ended, on the card ahead of the room's job, for a little while. */
function showNote(up, title, detail, ms) {
  clearTimeout(scans.noteTimer);
  scans.note = { key: `note ${performance.now()}`, title, detail, up };
  scans.noteTimer = setTimeout(clearNote, ms);
  renderScanCard();
}
function clearNote() {
  clearTimeout(scans.noteTimer);
  if (!scans.note) return;
  scans.note = null;
  renderScanCard();
}

/** My upload's server job, named in its first messages (before the 202): a job this page has not
 *  heard of, "uploading", by me, after this upload went out. An upload that ended here before it
 *  heard (cancelled, turned down, cut off) can still hear it, for a minute: its echo is no news. */
function adoptJob(id, status) {
  const up = scans.last;
  if (!up || up.job || !up.opened || scans.jobs.has(id) || scans.mine.has(id)) return;
  if (status !== 'uploading' && !(up.ended && status === 'failed')) return;
  if (up.ended && performance.now() - up.ended > 60000) return;
  up.job = id;
}
const uploadOf = (id) => (scans.last?.job === id ? scans.last : null);

/** A "scan" message from the server (or what GET /scan/<job> says about one). */
function onScan(m, { quiet = false } = {}) {
  const id = typeof m?.job === 'string' && SCAN_JOB.test(m.job) ? m.job : null;
  const status = typeof m?.status === 'string' && m.status in SCAN_ORDER ? m.status : null;
  if (!id || !status) return;
  const by = typeof m.by === 'string' ? m.by.slice(0, 32) : '';
  if (isMe(by)) { adoptJob(id, status); scans.mine.add(id); }
  const opts = { progress: m.progress, detail: scanDetail(m.detail), by };
  if (quiet && SCAN_ENDED.has(status)) {
    if (status === 'done') scans.complete = true;
    opts.quiet = true;
  }
  setScanJob(id, status, opts);
  const up = scans.up;
  if (up && !up.job && up.opened && !up.rival && by && !isMe(by) && SCAN_BUSY.has(status) && !scans.mine.has(id)) {
    up.rival = by;
    checkRival();
  }
}

/** A job moves on (never back: a late poll or message is ignored; an ended job stays ended). The
 *  card follows the room's newest job: the end of an older one (stopped for a newer upload) is
 *  old news while the new one runs. */
function setScanJob(id, status, { progress, detail, by, quiet = false } = {}) {
  const now = performance.now();
  let j = scans.jobs.get(id);
  if (j && (SCAN_ORDER[status] < SCAN_ORDER[j.status] || SCAN_ENDED.has(j.status))) return;
  if (!j) {
    j = { id, status: '', detail: '', progress: 0, by: by || '', at: now, reached: new Set(), mine: false };
    scans.jobs.set(id, j);
    for (const old of scans.jobs.values()) {
      if (scans.jobs.size <= SCAN.keepJobs) break;
      if (old !== scans.job && old !== j) scans.jobs.delete(old.id);
    }
  }
  const was = j.status, cur = scans.job;
  j.by = by || j.by;
  j.mine = scans.mine.has(id) || isMe(j.by);
  j.status = status;
  j.detail = typeof detail === 'string' ? detail.slice(0, 300) : was === status ? j.detail : '';
  j.progress = Number.isFinite(Number(progress)) ? clamp(Number(progress), 0, 1) : was === status ? j.progress : 0;
  j.at = now;
  j.reached.add(status);
  // My upload of this job ended here (cancelled, turned down, cut off), and the page said so: the
  // server's echo of it is no news. Anything more it does with the scan is: the note gives way.
  const up = uploadOf(id);
  if (up?.ended && up.said) {
    if (status === 'uploading' || (status === 'failed' && !j.reached.has('building'))) quiet = true;
    else if (scans.note?.up === up) clearNote();
  }
  // The server ended the upload I am still sending (too big, a bad zip): stop sending it.
  if (status === 'failed' && scans.up?.job === id && scans.up.phase !== 'checking' && !scans.up.ended) {
    scans.up.dropped = true;
    scans.up.xhr?.abort();
  }
  if (cur && cur !== j && SCAN_ACTIVE.has(cur.status) && !SCAN_ACTIVE.has(status)) return;
  scans.job = j;
  if (quiet) scans.closed = `${j.id} ${j.status}`;
  else if (status !== was) scanMilestone(j, was);
  renderScanCard();
  if (status !== was || cur !== j) syncScanUi();
  schedulePoll();
}

/** Toasts at the moments that matter to everyone; the card carries the rest. */
function scanMilestone(j, was) {
  clearTimeout(scans.hideTimer);
  if (j.status === 'uploading' || j.status === 'building') {
    if (!was && !j.mine) toast(`${scanName(j.by)} is adding a room they scanned`);
  } else if (j.status === 'done') {
    scans.complete = true;                         // no more versions: the room's version is the room now
    showStageTag();
    if (scans.held) flushHeld();
    const text = j.reached.has('objects') && !/\bno object/i.test(j.detail) ? 'All the realistic objects are in' : j.detail;
    // The server says so as it offers the last version; it goes in a few seconds later.
    if (versionPending()) scans.held = { j, text, timer: setTimeout(flushHeld, SCAN.swapWaitMs) };
    else { if (text) toast(text); hideDone(j); }
  } else if (j.status === 'failed') {
    // Someone sent another room: not an error, and not news to the one sending it.
    const replaced = /newer scan/i.test(j.detail);
    if (!(replaced && scans.up)) toast(`${scanTitle(j)}${j.detail ? ': ' + j.detail : ''}`, replaced ? '' : 'error');
    scans.hideTimer = setTimeout(() => { if (scans.job === j) { scans.closed = `${j.id} ${j.status}`; renderScanCard(); } }, SCAN.failHideMs);
  }
  renderPeople();
}
function hideDone(j) {
  clearTimeout(scans.hideTimer);
  scans.hideTimer = setTimeout(() => { if (scans.job === j) { scans.closed = `${j.id} ${j.status}`; renderScanCard(); } }, SCAN.doneHideMs);
}
function flushHeld() {
  const h = scans.held;
  if (!h) return;
  scans.held = null;
  clearTimeout(h.timer);
  if (h.text) toast(h.text);
  hideDone(h.j);
}
/** A version the room is going to (or already on) is not on screen yet. */
const versionPending = () => !!shown?.root && [ver.next, ver.room].some((v) => v != null && v !== shown.v);

/** A version went in: the "done" said once it is the room, and the card's wording. */
function onScanVersion() {
  if (scans.held && !versionPending()) flushHeld();
  renderScanCard();
}

/** A quick version offered while this room's scan is being built is that scan's room: its walls
 *  are not the old room's, so everyone starts it at its spawn point. */
function onScanOffer(m) {
  const j = scans.job;
  if (j && SCAN_BUSY.has(j.status) && m.stage === 'quick' && !j.firstV) j.firstV = versionOf(m);
}
const scanJobOf = (v) => [...scans.jobs.values()].find((j) => j.firstV === v) || null;

function scanTitle(j) {
  const pct = `${Math.round(j.progress * 100)}%`;
  const got = j.reached.has('quick') || j.reached.has('objects');
  switch (j.status) {
    case 'uploading': return j.mine ? `Sending your scan… ${pct}` : `${scanName(j.by)} is sending a room scan… ${pct}`;
    case 'building': return j.mine ? 'Building the room from your scan…' : `Building the room ${scanName(j.by)} scanned…`;
    // The server says so as it offers the room; everyone moves in a few seconds later.
    case 'quick': return versionPending() ? 'The quick room is ready — moving in…' : 'The quick room is here';
    case 'objects': return 'Making realistic objects…';
    case 'done':
      if (j.reached.has('objects')) return 'The new room is complete';
      return versionPending() ? 'The new room is ready — moving in…' : 'The new room is ready';
    case 'failed':
      if (got) return 'Realistic objects stopped';
      return j.mine ? 'Your scan could not be added' : 'The scan could not be added';
    default: return '';
  }
}

/** What the card shows: my upload while it is on its way (as this browser counts it), then how it
 *  ended if no job of the room's says that, else the room's job. null: nothing. */
function scanView() {
  const up = scans.up;
  if (up && up.phase !== 'checking') {
    const j = up.job ? scans.jobs.get(up.job) : null;
    if (!j || j.status === 'uploading') {
      const v = { key: `up ${up.phase}`, status: 'uploading', title: 'Sending your scan…', detail: `${up.name} · ${sizeMB(up.size)}`,
                  frac: null, sweep: false, cancel: true };
      if (up.phase === 'sending') { v.title = `Sending your scan… ${Math.round(up.progress * 100)}%`; v.frac = up.progress; }
      else if (up.phase === 'waiting') v.detail = 'The server is busy — sending again in a moment…';
      else if (up.phase === 'sent') Object.assign(v, { status: 'building', title: 'Sent — the server is checking your scan…', sweep: true, cancel: false });
      return v;
    }
  }
  const n = scans.note;
  if (n) return { key: n.key, status: 'failed', title: n.title, detail: n.detail, frac: null, sweep: false, cancel: false };
  const j = scans.job;
  if (!j) return null;
  const v = { key: `${j.id} ${j.status}`, status: j.status, title: scanTitle(j), detail: j.detail, frac: null, sweep: false, cancel: false };
  switch (j.status) {
    case 'uploading': v.frac = j.progress; break;
    case 'building': v.detail ||= 'A quick version first, in a few seconds'; if (j.progress > 0) v.frac = j.progress; else v.sweep = true; break;
    case 'quick':
      if (scans.realistic !== false) { v.detail ||= 'Realistic objects are on their way (a few minutes)…'; v.sweep = true; }
      break;
    case 'objects': if (j.progress > 0) v.frac = j.progress; else v.sweep = true; break;
    case 'done': v.frac = 1; break;
    case 'failed':
      if ((j.reached.has('quick') || j.reached.has('objects')) && !/stays/i.test(v.detail)) v.detail = (v.detail ? v.detail + ' — ' : '') + 'the room you have stays';
      break;
    default: break;
  }
  return v;
}

function renderScanCard() {
  const card = $('scanCard'), v = joined ? scanView() : null;
  if (!v || scans.closed === v.key) { card.hidden = true; return; }
  card.hidden = false;
  card.dataset.status = v.status;
  card.classList.toggle('failed', v.status === 'failed');
  card.classList.toggle('done', v.status === 'done');
  $('scanTitle').textContent = v.title;
  $('scanDetail').textContent = v.detail || '';
  const bar = $('scanProgress');
  bar.hidden = v.frac === null && !v.sweep;
  bar.classList.toggle('sweep', v.sweep);
  $('scanBar').style.width = v.sweep ? '' : `${Math.round((v.frac ?? 0) * 100)}%`;
  $('scanCancel').hidden = !v.cancel;
}

/** The room chip's stage tag. A scan's version is a preview while more of it is still being made;
 *  once the room's scan says it is done, that version is the room, and the tag goes. */
function stageTag(stage) {
  if (photoShown()) return '';    // the photoreal room is the room; "preview" is about the meshes
  if (scans.complete && (stage === 'objects' || stage === 'quick')) return '';
  return STAGE_TAGS[stage] || '';
}
function showStageTag() {
  const tag = stageTag(shown?.manifest?.stage), el = $('hudStage');
  if (!el) return;
  el.textContent = tag;
  el.hidden = !tag;
}

/** What to say when a version goes in while a scan is on its way: the new room by name (and what
 *  is still to come), then the first realistic objects; later batches only move the card along,
 *  and the last one is the "done" toast's. '' says nothing. */
function scanSwapToast(next) {
  const j = scans.job, stage = next.manifest?.stage;
  if (!j || (!SCAN_ACTIVE.has(j.status) && performance.now() - j.at > 30000)) return 'The room was updated';
  const label = String(next.manifest?.label || 'the new room').slice(0, 60);
  const more = SCAN_ACTIVE.has(j.status) && scans.realistic !== false;   // realistic objects still to come
  if (stage === 'quick') return more ? `Here is ${label} — a quick version; realistic objects follow` : `Here is ${label}`;
  if (stage === 'objects') {
    if (j.toastedObjects || j.status === 'done') return '';
    j.toastedObjects = true;
    return 'Realistic objects are arriving';
  }
  return 'The room was updated';
}

/** GET /scan/<job>: what the server says about a job now. 'ok', 'gone' (404) or '' (no answer). */
async function askScan(j) {
  try {
    const res = await fetch('scan/' + encodeURIComponent(j.id), { cache: 'no-store' });
    if (res.status === 404) return 'gone';
    if (!res.ok) return '';
    const s = await res.json();
    if (s && typeof s === 'object') onScan({ job: j.id, by: j.by, status: s.status, progress: s.progress, detail: s.detail });
    return 'ok';
  } catch { return ''; }                             // offline for now: the socket's reconnect asks again
}

/** My job, when its messages go quiet (a socket that was away, a message lost): ask the server. */
function schedulePoll() {
  clearTimeout(scans.pollTimer);
  const j = scans.job;
  if (!j || !j.mine || !SCAN_ACTIVE.has(j.status) || scans.up) return;
  scans.pollTimer = setTimeout(() => pollScan(false), SCAN.pollMs);
}

async function pollScan(now) {
  const j = scans.job;
  if (!j || !j.mine || !SCAN_ACTIVE.has(j.status) || scans.up) return;
  if (now || performance.now() - j.at >= SCAN.quietMs) {
    if ((await askScan(j)) === 'gone' && scans.job === j) {
      setScanJob(j.id, 'failed', { detail: 'The server no longer has this upload (it may have restarted). Add the room again.' });
      return;
    }
  }
  if (scans.job === j) schedulePoll();
}

/** Once a second: the cooldown on the panel's button, an upload a rival's beat, and a card nobody
 *  has heard about for a long time (someone else's job, a message lost) put away. */
setInterval(() => {
  if (!joined) return;
  if (!$('scanPanel').hidden && scans.nextAt > performance.now() - 1000) syncScanUi();
  checkRival();
  const j = scans.job;
  if (j && SCAN_ACTIVE.has(j.status) && !j.mine && performance.now() - j.at > SCAN.staleMs && !$('scanCard').hidden) {
    scans.closed = `${j.id} ${j.status}`;
    renderScanCard();
  }
}, 1000);

$('scanPickBtn').addEventListener('click', () => $('scanFile').click());
$('scanFile').addEventListener('change', (e) => {
  const file = e.target.files?.[0];
  e.target.value = '';                             // so picking the same file again is a change
  if (file) addRoom(file);
});
// Cancel: while it is being sent, or while it waits to be sent again; not once all of it is out.
$('scanCancel').addEventListener('click', () => {
  const up = scans.up;
  if (!up || (up.phase !== 'sending' && up.phase !== 'waiting')) return;
  up.cancelled = true;
  up.xhr?.abort();                                 // a finished one (waiting) fires nothing: the wake ends the wait
  up.wake?.();
});
$('scanClose').addEventListener('click', () => {
  const v = scanView();
  if (v) scans.closed = v.key;
  renderScanCard();
});
// Leaving the page mid-upload loses it: ask first (where the browser still asks). Only while one
// is being sent: a page with an unload guard is kept out of the back-forward cache.
function guardUnload(e) { e.preventDefault(); e.returnValue = ''; }

/* ------------------------------------------------------------------ rooms: another room for everyone */
// The server keeps a small library of ready-made rooms beside the call's own (default) room.
// Anyone in a call room can move everybody in it into one of them, or back: the page asks with
// {"t":"pick"}, everyone hears {"t":"pick", state:"loading"} at once, then the server loads it and
// the room swaps exactly as for a scan ("scene" carrying "pick", then the frames), photoreal room
// and all. An empty call room can also be opened straight into one from the join card.
const ROOM_NAME_RE = /^[A-Za-z0-9_-]{1,48}$/;      // the server's library names (and "scan")
const ROOM_ARM_MS = 4000;
const rooms = {
  list: [],           // the rooms on offer, the default first: {name, label, thumb, default}
  pick: '',           // what this call room shows now: a room's name, or 'scan' (a scan sent into it)
  busy: '',           // a room on its way here (someone picked it), until it is offered or fails
  armed: '', armTimer: 0,   // the first of two presses on a room in the panel
  sent: null,         // my last pick: {name, at}, so its "loading" can say "you"
  seen: 0,            // counts what the socket said about the room, so an older rooms.json loses
  key: '',            // the panel's list as drawn: rebuilt only when the rooms change (focus stays)
  join: null,         // the join card: {current, choice, label, tiles} (tiles null: no choice there)
  want: '',           // the join card's choice, picked once the welcome is in
};

/** The server's room list, kept to what the page can show: valid names, short labels, no repeats. */
function parseRooms(list) {
  const out = [], seen = new Set();
  for (const r of Array.isArray(list) ? list : []) {
    const name = typeof r?.name === 'string' ? r.name : '';
    if (!ROOM_NAME_RE.test(name) || seen.has(name)) continue;
    seen.add(name);
    out.push({ name, label: String(r.label || name).slice(0, 60), thumb: r.thumb === true, default: r.default === true });
  }
  return out;
}
const pickName = (p) => (typeof p === 'string' && ROOM_NAME_RE.test(p) ? p : '');
function roomByName(name) { return rooms.list.find((r) => r.name === name) || null; }
function defaultRoom() { return rooms.list.find((r) => r.default) || null; }
/** The room everyone here is in: the one picked, else the call's own (an older server says neither). */
const hereName = () => rooms.pick || defaultRoom()?.name || '';

/** A room's picture (the server's thumb, same origin), or a plain tile with the room icon. */
function roomThumb(r) {
  const box = document.createElement('span');
  box.className = 'room-thumb';
  box.setAttribute('aria-hidden', 'true');
  const plain = () => {
    const ico = document.createElement('span');
    ico.className = 'tool-ico ico-room';
    box.replaceChildren(ico);
  };
  if (r.thumb) {
    const img = document.createElement('img');
    img.alt = ''; img.loading = 'lazy'; img.decoding = 'async';
    img.addEventListener('error', plain);
    img.src = `rooms/${encodeURIComponent(r.name)}/thumb.jpg`;
    box.appendChild(img);
  } else plain();
  return box;
}

/** GET rooms.json for this call room: the rooms on offer and what the room shows now, or null (an
 *  older server, offline). Never in the way of joining. */
async function fetchRooms() {
  try {
    const res = await withTimeout(fetch('rooms.json?room=' + encodeURIComponent(roomId), { cache: 'no-store' }), 6000);
    if (!res.ok) return null;
    const j = await res.json();
    if (!j || typeof j !== 'object' || !Array.isArray(j.rooms)) return null;
    const here = j.room && typeof j.room === 'object' ? j.room : {};
    return { list: parseRooms(j.rooms), current: pickName(here.name), label: String(here.label || '').slice(0, 60),
             peers: Math.max(0, Math.floor(Number(here.peers) || 0)) };
  } catch { return null; }
}

/** The Rooms button and the help row: there when there is another room to go to, or a scan to add. */
function syncRoomsBtn() {
  const btn = $('roomsBtn');
  btn.hidden = rooms.list.length < 2 && !scans.enabled && !meetings.enabled;
  btn.dataset.state = rooms.busy || scans.up ? 'building' : '';
  $('helpRooms').hidden = $('helpRoomsTerm').hidden = rooms.list.length < 2 && !scans.enabled;
  $('helpRoomsPick').hidden = rooms.list.length < 2;
  $('helpRoomsScan').hidden = !scans.enabled;
}

/** One row of the Rooms panel (its state is set by renderRooms). */
function roomItem(r) {
  const li = document.createElement('li');
  const b = document.createElement('button');
  b.type = 'button'; b.className = 'btn room-item';
  b.dataset.room = r.name;
  const text = document.createElement('span');
  text.className = 'room-text';
  const label = document.createElement('b');
  label.textContent = r.label;
  text.append(label, document.createElement('small'));
  b.append(roomThumb(r), text);
  b.addEventListener('click', () => chooseRoom(r.name));
  li.appendChild(b);
  return li;
}

/** The Rooms panel: every room on offer, the one everyone is in marked, a room on its way said. */
function renderRooms() {
  const box = $('roomsList'), here = hereName();
  const items = [...rooms.list];
  // A room scanned into this one is in no list: it is shown first, as where everyone is now.
  if (here && !roomByName(here)) items.unshift({ name: here, label: String(shown?.manifest?.label || 'This room').slice(0, 60), thumb: false });
  const key = JSON.stringify(items.map((r) => [r.name, r.label, r.thumb]));
  if (key !== rooms.key) { rooms.key = key; box.replaceChildren(...items.map(roomItem)); }
  for (const li of box.children) {
    const b = li.firstChild, name = b.dataset.room;
    const isHere = name === here, armed = name === rooms.armed && !isHere, coming = name === rooms.busy;
    if (isHere) b.setAttribute('aria-current', 'true'); else b.removeAttribute('aria-current');
    b.classList.toggle('armed', armed);
    b.classList.toggle('coming', coming);
    b.disabled = !!rooms.busy && !isHere;
    b.querySelector('small').textContent = coming ? 'On its way…' : isHere ? 'Here now'
      : armed ? (peers.size ? 'Move everyone here?' : 'Move here?') : '';
  }
  // A scan on its way into this room: the server takes no pick until it is in (it says so too).
  const j = scans.job;
  let note = '';
  if (j && SCAN_ACTIVE.has(j.status) && (j.mine || performance.now() - j.at < SCAN.staleMs)) {
    note = SCAN_BUSY.has(j.status) ? (j.mine ? 'Your scan is still being added here: you can pick a room once it is in.'
      : `${scanName(j.by)} is adding a room here: you can pick another once it is in.`)
      : 'Realistic objects are still being made for this room: you can pick another room once they are in.';
  }
  $('roomsNote').textContent = note;
  $('roomsNote').hidden = !note;
  $('roomsStatus').textContent = rooms.busy ? `Moving everyone to ${roomByName(rooms.busy)?.label || 'the room'}…` : '';
  $('roomsScanBtn').hidden = !scans.enabled;
  syncRoomsBtn();
}

function disarmRoom() {
  clearTimeout(rooms.armTimer);
  rooms.armed = '';
}

/** A press on a room in the panel: the first arms it, the second (within a few seconds) moves
 *  everyone there. Two presses rather than confirm(), as Reset: embedded browsers may drop dialogs. */
function chooseRoom(name) {
  if (name === hereName() || rooms.busy) return;
  if (!me.id) { toast('Not connected right now — try again in a moment', 'error'); return; }
  if (rooms.armed !== name) {
    disarmRoom();
    rooms.armed = name;
    rooms.armTimer = setTimeout(() => { rooms.armed = ''; renderRooms(); }, ROOM_ARM_MS);
  } else {
    disarmRoom();
    sendPick(name);
  }
  renderRooms();
}

function sendPick(name) {
  rooms.sent = { name, at: performance.now() };
  send({ t: 'pick', room: name });
}

/** {"t":"pick"}: a room on its way here (to everyone), or why not (a refusal is mine alone; a
 *  load that failed is everyone's, and the room stays as it was). */
function onPick(m) {
  const name = pickName(m.room);
  rooms.seen++;
  if (typeof m.error === 'string' && m.error) {
    toast(m.error.slice(0, 200), 'error');
    if (name && name === rooms.busy) rooms.busy = '';
    if (!name || rooms.sent?.name === name) rooms.sent = null;
    renderRooms();
    return;
  }
  if (m.state !== 'loading' || !name) return;
  rooms.busy = name;
  disarmRoom();
  const label = String(m.label || roomByName(name)?.label || 'another room').slice(0, 60);
  const by = typeof m.by === 'string' ? m.by.slice(0, 40) : '';
  const mine = rooms.sent?.name === name && performance.now() - rooms.sent.at < 15000 && (!by || by === me.name);
  if (mine) toast(peers.size ? `You are moving everyone to ${label}…` : `Opening ${label}…`);
  else toast(`${by || 'Someone'} is moving everyone to ${label}…`);
  renderRooms();
}

/** A "scene" for a room someone picked ("pick" on it), or for the way back to the call's own room
 *  while that pick is on its way: the version is another room, whatever its walls, so it goes in
 *  as one (spawn point, no old splats). A scan's first room makes this room "scan". */
function notePick(m, v) {
  const said = pickName(m.pick?.room);
  const name = said || (rooms.busy && rooms.busy === defaultRoom()?.name ? rooms.busy : '');
  if (name) {
    if (v !== shown?.v) ver.pickV = v;
    ver.pickLabel = String(m.label || roomByName(name)?.label || '').slice(0, 60);
    rooms.pick = name; rooms.busy = '';
  } else if (scanJobOf(v)) rooms.pick = 'scan';
  else return;
  rooms.seen++;
  renderRooms();
}

/** A welcome after a reconnect, into a call room someone moved to another room while this page
 *  was away: its version goes in as another room, whatever its walls (as for a "scene" with a
 *  pick: spawn point, no old splats). Before the version is considered, so even one already
 *  prepared is installed as fresh. */
function noteRejoin(m, v) {
  const name = pickName(m.pick);
  if (!welcomed || !name || name === rooms.pick || v === undefined || v === shown?.v) return;
  ver.pickV = v;
  const listed = parseRooms(m.rooms).find((r) => r.name === name);
  ver.pickLabel = String(listed?.label || '').slice(0, 60);
}

/** What the welcome says about rooms: the list and where this call room is now; then the join
 *  card's choice, for a room nobody else is in yet. */
function onRoomsWelcome(m) {
  rooms.list = parseRooms(m.rooms);
  rooms.pick = pickName(m.pick);
  rooms.busy = '';                                 // a pick still loading says so again with its "scene"
  disarmRoom();
  rooms.seen++;
  const want = rooms.want;
  rooms.want = '';
  if (want && want !== rooms.pick && roomByName(want) && !(m.peers || []).length) sendPick(want);
  renderRooms();
}

/** First visit with a Rooms button: a ring on it and one line about it. */
function roomsHint() {
  const btn = $('roomsBtn');
  if (btn.hidden || scans.hinted || store.get('roomsHintSeen', false)) return;
  scans.hinted = true;
  store.set('roomsHintSeen', true);
  btn.classList.add('hint');
  setTimeout(() => btn.classList.remove('hint'), 10000);
  const say = rooms.list.length < 2 && !scans.enabled ? 'Rooms schedules a meeting here for later'
    : rooms.list.length < 2 ? 'Scanned a room? Rooms brings it into this call'
    : scans.enabled ? 'Rooms moves everyone to another room, or brings in one you scanned'
      : 'Rooms moves everyone here to another room';
  setTimeout(() => toast(say), 1800);
}

/** The panel; with no other room to go to, straight to adding a scanned one (as before Rooms). */
function openRoomsPanel() {
  $('roomsBtn').classList.remove('hint');
  if (rooms.list.length < 2 && scans.enabled && !meetings.enabled) { openScanPanel(); return; }
  renderRooms();
  togglePanel('roomsPanel', true);
  refreshRooms();
}

/** The list again as the panel opens (the server's library can grow while a call goes on). */
async function refreshRooms() {
  const seen = rooms.seen;
  const got = await fetchRooms();
  if (!got || !me.id) return;
  rooms.list = got.list;
  if (seen === rooms.seen && got.current) rooms.pick = got.current;   // nothing newer from the socket
  renderRooms();
}

$('roomsBtn').addEventListener('click', () => ($('roomsPanel').hidden && $('scanPanel').hidden ? openRoomsPanel() : togglePanel('roomsPanel', false)));
$('roomsScanBtn').addEventListener('click', openScanPanel);

// Scheduled meetings (meetings.js): Rooms › Schedule a meeting…, the join card's "for later" link,
// and the card a meeting's link (/m/<id>) opens with. All hidden on a server that does not schedule.
const meetings = createMeetings({
  $, toast, togglePanel, roomId: () => roomId, onEnabled: syncRoomsBtn,
  // A meeting set in a library room: the join card preselects it for whoever is first in.
  onPick: (name) => { if (!joined && rooms.join?.tiles?.some((r) => r.name === name)) chooseJoinRoom(name); },
});

/** The join card's heading: the room this person will land in, as chosen there (or as it is now). */
function joinLabel() {
  const j = rooms.join;
  if (!j || joined) return '';
  return j.tiles?.find((r) => r.name === j.choice)?.label || j.label || '';
}

/** The join card's Room row: for an empty call room with somewhere else to be, the rooms as
 *  tiles, the one it shows now chosen; for a room with people in it, who is there. */
async function loadJoinRooms() {
  const got = await fetchRooms();
  if (!got || joined) return;
  const tiles = [...got.list];
  let current = got.current || got.list.find((r) => r.default)?.name || '';
  const label = got.label || tiles.find((r) => r.name === current)?.label || '';
  if (got.peers > 0) {
    rooms.join = { current, choice: current, label, tiles: null };
    $('roomPeople').textContent = `${got.peers} ${got.peers === 1 ? 'person is' : 'people are'} in ${label || 'this room'}`;
    $('roomPeople').hidden = false;
  } else {
    if (current && !tiles.some((r) => r.name === current)) tiles.unshift({ name: current, label: label || 'This room', thumb: false });
    if (tiles.length < 2) return;
    current ||= tiles[0].name;
    rooms.join = { current, choice: current, label, tiles };
    $('roomTiles').replaceChildren(...tiles.map((r) => {
      const b = document.createElement('button');
      b.type = 'button'; b.className = 'btn room-tile';
      b.setAttribute('role', 'radio');
      b.dataset.room = r.name;
      const name = document.createElement('span');
      name.textContent = r.label;
      b.append(roomThumb(r), name);
      b.addEventListener('click', () => chooseJoinRoom(r.name));
      return b;
    }));
    $('roomRow').hidden = false;
    const asked = meetings.pick();
    chooseJoinRoom(asked && tiles.some((r) => r.name === asked) ? asked : current);
  }
  const say = joinLabel();
  if (say) $('sceneLabel').textContent = say;
}

function chooseJoinRoom(name) {
  rooms.join.choice = name;
  for (const b of $('roomTiles').children) b.setAttribute('aria-checked', String(b.dataset.room === name));
  $('sceneLabel').textContent = joinLabel() || $('sceneLabel').textContent;
}

// Panels open under the toolbar, however many rows it wraps to (a narrow window, an iPad in
// portrait), so a panel never covers the button that opened it.
{
  const bar = document.querySelector('.toolbar');
  const place = () => {
    const r = bar.getBoundingClientRect();
    if (r.height) document.documentElement.style.setProperty('--panel-top', `${Math.round(r.bottom + 8)}px`);
  };
  if (window.ResizeObserver) new ResizeObserver(place).observe(bar);
  addEventListener('resize', place);
}

// A computer: drop the zip anywhere on the page. A file dropped anywhere else (the join screen, a
// server without scans) is refused rather than opened in place of the room.
{
  let depth = 0;
  const files = (e) => [...(e.dataTransfer?.types || [])].includes('Files');
  const can = () => joined && scans.enabled && !!me.id;
  addEventListener('dragenter', (e) => {
    if (!files(e)) return;
    e.preventDefault();
    depth++;
    if (can()) $('scanDrop').hidden = false;
  });
  addEventListener('dragover', (e) => {
    if (!files(e)) return;
    e.preventDefault();
    e.dataTransfer.dropEffect = can() ? 'copy' : 'none';
  });
  addEventListener('dragleave', (e) => {
    if (!files(e)) return;
    depth = Math.max(0, depth - 1);
    if (!depth) $('scanDrop').hidden = true;
  });
  addEventListener('drop', (e) => {
    if (!files(e)) return;
    e.preventDefault();
    depth = 0;
    $('scanDrop').hidden = true;
    const file = e.dataTransfer.files?.[0];
    if (file && can()) addRoom(file);
  });
}

/* ------------------------------------------------------------------ WebRTC mesh (perfect negotiation) */
// polite = the lower id. The polite side yields on an offer collision, the impolite side ignores
// the incoming offer; together that settles glare without either side tracking who started.
function ensureRtc(peer, initiator = false) {
  if (peer.rtc) return peer.rtc;
  const pc = new RTCPeerConnection({ iceServers: STUN });
  const rtc = { pc, polite: me.id < peer.id, makingOffer: false, ignoreOffer: false, answerPending: false,
                senders: {}, remote: new MediaStream(), restarts: 0, failed: false, dc: null };
  peer.rtc = rtc;

  pc.addEventListener('negotiationneeded', async () => {
    try {
      rtc.makingOffer = true;
      await pc.setLocalDescription();
      sendRtc(peer.id, { description: pc.localDescription });
    } catch (err) { console.warn('rtc offer', err); } finally { rtc.makingOffer = false; }
  });
  pc.addEventListener('icecandidate', ({ candidate }) => { if (candidate) sendRtc(peer.id, { candidate }); });
  // A few ICE restarts ride out a network change; behind a symmetric NAT (STUN only, no TURN)
  // they never succeed, so stop after MAX_ICE_RESTARTS and say so in the people list.
  pc.addEventListener('iceconnectionstatechange', () => {
    const st = pc.iceConnectionState;
    if (st === 'connected' || st === 'completed') {
      rtc.restarts = 0;
      if (rtc.failed) { rtc.failed = false; renderPeople(); }
    } else if (st === 'failed') {
      if (rtc.restarts < MAX_ICE_RESTARTS) { rtc.restarts++; pc.restartIce?.(); }
      else if (!rtc.failed) { rtc.failed = true; renderPeople(); }
    }
  });
  pc.addEventListener('track', ({ track, streams }) => {
    const stream = streams[0] || rtc.remote;
    if (!streams[0]) rtc.remote.addTrack(track);
    attachRemote(peer, stream, track);
  });
  // A sender's bitrate cap needs its encodings, which exist once negotiated.
  pc.addEventListener('connectionstatechange', () => {
    if (pc.connectionState === 'connected' && rtc.senders.video) tuneSender(rtc.senders.video);
  });
  pc.addEventListener('datachannel', ({ channel }) => wireChannel(peer, rtc, channel));

  const video = outVideo();
  if (video) attachTrack(peer, video);
  if (local.audio) attachTrack(peer, local.audio);
  // A newcomer with no camera and no mic still opens the connection, so the other side's tracks
  // have something to ride on. The channel carries only where a hologram's head is (sendFraming).
  if (initiator) wireChannel(peer, rtc, pc.createDataChannel('room'));
  return rtc;
}

function wireChannel(peer, rtc, ch) {
  rtc.dc = ch;
  ch.addEventListener('open', () => sendFraming(peer));
  ch.addEventListener('message', (e) => onPeerData(peer, e.data));
  if (ch.readyState === 'open') sendFraming(peer);
}

function attachTrack(peer, track) {
  const rtc = peer.rtc;
  if (!rtc) return;
  const slot = track.kind === 'video' ? 'video' : 'audio';
  if (rtc.senders[slot]) rtc.senders[slot].replaceTrack(track).catch(() => {});
  else rtc.senders[slot] = rtc.pc.addTrack(track, local.stream);
}

async function onRtc(from, data) {
  if (!data || typeof data !== 'object') return;
  const peer = peers.get(from) || addPeer({ id: from, name: 'Guest' });
  if (!peer) return;
  const rtc = ensureRtc(peer);
  const pc = rtc.pc;
  try {
    if (data.description) {
      const desc = data.description;
      const ready = !rtc.makingOffer && (pc.signalingState === 'stable' || rtc.answerPending);
      const collision = desc.type === 'offer' && !ready;
      rtc.ignoreOffer = !rtc.polite && collision;
      if (rtc.ignoreOffer) return;
      rtc.answerPending = desc.type === 'answer';
      await pc.setRemoteDescription(desc);
      rtc.answerPending = false;
      if (desc.type === 'offer') {
        await pc.setLocalDescription();
        sendRtc(peer.id, { description: pc.localDescription });
      }
    } else if (data.candidate) {
      try { await pc.addIceCandidate(data.candidate); } catch (err) { if (!rtc.ignoreOffer) console.warn('rtc ice', err); }
    }
  } catch (err) { console.warn('rtc', err); }
}

function attachRemote(peer, stream, track) {
  if (!peer.video) {
    peer.video = document.createElement('video');
    peer.video.muted = true; peer.video.playsInline = true; peer.video.autoplay = true;
    peer.video.addEventListener('loadeddata', () => updateAvatarScreen(peer));
    peer.video.addEventListener('resize', () => updateAvatarScreen(peer));
    peer.audio = document.createElement('audio');
    peer.audio.autoplay = true;
    $('mediaSink').append(peer.video, peer.audio);
  }
  if (track.kind === 'video' || peer.video.srcObject !== stream) { peer.video.srcObject = stream; peer.video.play().catch(() => {}); }
  if (track.kind === 'audio' || peer.audio.srcObject !== stream) { peer.audio.srcObject = stream; }
  track.addEventListener('unmute', () => updateAvatarScreen(peer));
  syncPeerMedia(peer);
}

/** Audio plays only while that peer says it sends a mic; the video plane only while it says camera. */
function syncPeerMedia(peer) {
  if (peer.audio) {
    peer.audio.muted = !peer.media.mic;
    if (peer.media.mic) peer.audio.play().catch(() => toast(`Tap anywhere to hear ${peer.name}.`));
  }
  updateAvatarScreen(peer);
}

function closeRtc(peer) {
  if (!peer.rtc) return;
  try { peer.rtc.pc.close(); } catch { /* already closed */ }
  peer.rtc = null;
  if (peer.video) peer.video.srcObject = null;
  if (peer.audio) peer.audio.srcObject = null;
}

function sendRtc(to, data) { send({ t: 'rtc', to, data }); }

/* ------------------------------------------------------------------ WebSocket and reconnect */
let ws = null, wantOnline = false, attempts = 0, retryTimer = 0, joined = false, welcomed = false, booted = false;
let statusShown = '';

function setStatus(kind, text) {
  if (text === statusShown) return;
  statusShown = text;
  $('statusDot').className = 'status-dot ' + (kind === 'ok' ? 'ok' : kind === 'bad' ? 'bad' : '');
  $('statusText').textContent = text;
}

/** While connected the chip says what is still missing: the room download, or a state stream
 *  that has gone quiet (the server is up but its physics loop is not answering). */
function liveStatus(now) {
  if (!me.id) return;
  const pct = Math.round((ver.job && shown ? ver.job.progress : loadFrac) * 100);
  if (!sceneReady) setStatus('wait', `connected · loading room ${pct}%`);
  else if (lastStateAt && now - lastStateAt > 3000) setStatus('wait', 'waiting for the room…');
  else if (!inStep()) setStatus('wait', 'switching to the new room…');
  else if (ver.job) setStatus('ok', ver.job.stage === 'fetch' ? `connected · new room ${pct}%` : 'connected · new room ready');
  else setStatus('ok', 'connected');
}

function send(msg) {
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(msg));
}

function connect() {
  clearTimeout(retryTimer);
  if (ws) { try { ws.close(); } catch { /* closing */ } }
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  const url = `${proto}//${location.host}/ws?room=${encodeURIComponent(roomId)}&name=${encodeURIComponent(me.name)}`;
  setStatus('wait', attempts ? 'reconnecting…' : 'connecting…');
  const sock = new WebSocket(url);
  ws = sock;
  sock.addEventListener('open', () => {
    send({ t: 'hello', name: me.name, color: me.color });
    send({ t: 'media', camera: me.media.camera, mic: me.media.mic });
  });
  sock.addEventListener('message', (ev) => {
    if (typeof ev.data !== 'string') return;
    let m;
    try { m = JSON.parse(ev.data); } catch { return; }
    if (m && typeof m.t === 'string') handle(m);
  });
  sock.addEventListener('close', () => socketLost(sock));
}

/** The socket is gone (closed, or silent for too long): forget the room's people and dial again
 *  with backoff. Later events from that socket are ignored because `ws` no longer points at it. */
function socketLost(sock) {
  if (ws !== sock) return;
  ws = null;
  me.id = null;
  endGrab(false);
  clearPeers();
  if (!wantOnline) { setStatus('bad', 'offline'); return; }
  const delay = Math.min(10000, 500 * 2 ** attempts) * (0.75 + Math.random() * 0.5);
  attempts++;
  setStatus('bad', `offline — retrying in ${Math.ceil(delay / 1000)} s`);
  if (!welcomed) showJoinError('Cannot reach the room server yet — retrying…', false);
  retryTimer = setTimeout(connect, delay);
}

addEventListener('online', () => { if (wantOnline && !ws) { attempts = 0; connect(); } });

function handle(m) {
  switch (m.t) {
    case 'welcome': {
      me.id = String(m.id);
      // The server cleans names and colours; use its version so everyone draws the same thing.
      if (typeof m.name === 'string' && m.name) me.name = m.name.slice(0, 40);
      if (typeof m.color === 'string' && /^#[0-9a-fA-F]{6}$/.test(m.color)) me.color = m.color;
      $('hudRoom').textContent = roomId;
      attempts = 0;
      lastStateAt = performance.now();             // the dead-socket watchdog counts from here
      // The version the room is on right now. After a reconnect that may be another one (the
      // server restarted with a new scene, or swapped while we were away): it is loaded and
      // swapped in like any other, no page reload.
      const v = versionOf(m);
      noteRejoin(m, v);
      if (v !== undefined) {
        // A room can run a version of its own (a scan someone added to it): joining it is not news.
        if (!welcomed && shown?.v !== v) ver.quiet = v;
        ver.gone.delete(v); ver.room = v; ver.frame = null; reconsider();
      }
      clearPeers();
      for (const p of m.peers || []) {
        const peer = addPeer(p);
        if (peer) ensureRtc(peer, true);         // the newcomer dials everyone already here
      }
      // Full bodies: what this server makes, my upload key, and my body back after a reload or a
      // reconnect (the server released it when my old connection went; the key claims it).
      mine.enabled = !!m.avatars?.enabled;
      mine.mode = String(m.avatars?.mode || '');
      mine.cooldown = Number(m.avatars?.cooldown) || 120;
      mine.key = typeof m.key === 'string' ? m.key : null;
      me.key = mine.key;                           // the same key proves who sends a scan
      Object.assign(mine, { status: 'none', url: null, kind: '', claim: '' });
      $('bodyWhere').textContent = BODY_WHERE[mine.mode] || BODY_WHERE.standin;
      const held = mine.enabled ? session.get('rc.avatar') : null;
      if (held && typeof held.aid === 'string' && typeof held.akey === 'string') {
        send({ t: 'avatar', claim: held.aid, key: held.akey });
        mine.claim = welcomed ? 'reconnect' : 'join';   // answered by ready, building or none
      }
      syncBodyUi();
      syncPoseTrack();
      onScanWelcome(m);
      onRoomsWelcome(m);
      liveStatus(performance.now());
      if (!welcomed) { welcomed = true; enterRoom(); }
      renderPeople();
      break;
    }
    case 'avatar': {
      if (typeof m.id !== 'string') break;
      if (m.id === me.id) onMyAvatar(m);
      else { const peer = peers.get(m.id); if (peer) onPeerAvatar(peer, m); }
      break;
    }
    case 'join': {
      const peer = addPeer(m.peer);
      if (peer) toast(`${peer.name} joined`);
      break;
    }
    case 'leave': {
      const peer = peers.get(m.id);
      if (peer) { toast(`${peer.name} left`); removePeer(m.id); }
      break;
    }
    case 'state': onState(m); break;
    case 'act': toast(m.ok ? `Your avatar: ${m.what}` : `Cannot do that: ${m.why}`, m.ok ? '' : 'error'); break;
    case 'scan': onScan(m); break;
    case 'splat': if (!m.v || m.v === shown?.v) refreshSplat(); break;
    case 'scene': onScene(m); break;
    case 'pick': onPick(m); break;
    case 'media': {
      const peer = peers.get(m.id);
      if (!peer) break;
      peer.media = { camera: !!m.camera, mic: !!m.mic };
      syncPeerMedia(peer);
      renderPeople();
      break;
    }
    case 'rtc': if (typeof m.from === 'string') onRtc(m.from, m.data); break;
    case 'reset': {
      if (m.by === 'server') toast('The physics hiccuped, so the room was reset');
      else toast(`${m.by === me.id ? 'You' : (peers.get(m.by)?.name || 'Someone')} reset the room`);
      endGrab(true);                                // a grab sent after the server's reset is still live there
      for (const b of bodies.values()) b.has = false;   // snap to the reset pose, no slow glide
      break;
    }
    case 'error': {
      const msg = String(m.msg || 'error');
      if (!me.id) {                                 // refused before welcome (room full, bad room…)
        wantOnline = false;
        try { ws?.close(); } catch { /* closing */ }
        showJoinError(msg, true);
      } else toast(msg, 'error');
      break;
    }
    default: break;
  }
}

/** A new version of the room: fetch it now; the room switches to it a few seconds later, at the
 *  first state frame that carries it (or already has, if the server did not wait). The version the
 *  room is already on means the opposite: whatever was pending is withdrawn. */
function onScene(m) {
  const v = versionOf(m);
  if (!v) return;
  ver.gone.delete(v);
  ver.next = v === ver.room ? undefined : v;
  ver.nextAt = performance.now();
  onScanOffer(m);
  notePick(m, v);
  reconsider();
}

/* ------------------------------------------------------------------ join screen */
function showJoinError(msg, fatal) {
  const el = $('joinError');
  el.textContent = msg; el.hidden = !msg;
  if (fatal) {
    $('join').hidden = false; $('hud').hidden = true;
    joined = false; welcomed = false;
    syncHandTrack();
    $('joinBtn').disabled = false; $('joinBtn').textContent = 'Try again';
  }
}

function buildSwatches() {
  const box = $('swatches');
  for (const c of COLORS) {
    const b = document.createElement('button');
    b.type = 'button'; b.className = 'swatch'; b.style.background = c;
    b.setAttribute('role', 'radio'); b.setAttribute('aria-label', 'Colour ' + c);
    b.setAttribute('aria-checked', String(c === me.color));
    b.addEventListener('click', () => {
      me.color = c;
      for (const s of box.children) s.setAttribute('aria-checked', String(s === b));
    });
    box.appendChild(b);
  }
}

function prepareJoinScreen() {
  $('roomName').textContent = roomId;
  $('hudRoom').textContent = roomId;
  $('nameInput').value = me.name;
  $('camInput').checked = store.get('camera', true);
  $('micInput').checked = false;                  // never remembered on: the call usually carries voice
  if (!canMedia) {
    $('secureNote').hidden = false;
    for (const id of ['camInput', 'micInput']) { $(id).checked = false; $(id).disabled = true; $(id).closest('label').classList.add('disabled'); }
  }
  if (zoom) {
    $('zoomBadge').hidden = false;
    $('micInput').checked = false; $('micInput').disabled = true;
    $('micRow').classList.add('disabled');
    $('micHint').textContent = 'Inside Zoom the meeting carries your voice, so this stays off.';
  }
  if (!me.name) $('nameInput').focus();
}

$('joinForm').addEventListener('submit', async (e) => {
  e.preventDefault();
  if (joined || !booted) return;                  // Enter before the room id is known
  me.name = $('nameInput').value.trim().replace(/\s+/g, ' ').slice(0, 40) || 'Guest';
  store.set('name', me.name); store.set('color', me.color); store.set('camera', $('camInput').checked);
  const j = rooms.join;
  rooms.want = j?.tiles && j.choice !== j.current ? j.choice : '';
  joined = true;
  syncHandTrack();
  // The controls, once per browser, so a first-timer knows how to move.
  try { if (!localStorage.getItem('lr-help-seen')) { localStorage.setItem('lr-help-seen', '1'); togglePanel('help'); } } catch { /* storage blocked */ }
  $('joinError').hidden = true;
  $('joinBtn').disabled = true; $('joinBtn').textContent = 'Joining…';
  // The click is the user gesture browsers want before camera prompts and audio playback.
  if ($('camInput').checked && !local.video) await setLocal('video', true);
  if ($('micInput').checked && !zoom && !local.audio) await setLocal('audio', true);
  wantOnline = true; attempts = 0;
  connect();
});

function enterRoom() {
  $('join').hidden = true;
  $('hud').hidden = false;
  $('joystick').hidden = !IS_TOUCH;
  $('joinBtn').disabled = false; $('joinBtn').textContent = 'Join the room';
  renderPeople();
  syncMediaButtons();
  canvas.focus({ preventScroll: true });
  // A full body first (help follows when that panel is closed), unless there is nothing to ask.
  if (mine.enabled && mine.status === 'none' && !session.get('rc.avatar') && !bodySkipped()) {
    if (local.video) maybeAutoBody(); else openBodyPanel();
  }
  else if (!store.get('helpSeen', false)) { togglePanel('help', true); store.set('helpSeen', true); }
  roomsHint();
  renderScanCard();
}

/* ------------------------------------------------------------------ HUD buttons */
function togglePanel(id, force) {
  const el = $(id);
  const open = force ?? el.hidden;
  for (const other of PANELS) if (other !== id) $(other).hidden = true;
  el.hidden = !open;
  $('peopleBtn').setAttribute('aria-expanded', String(!$('people').hidden));
  $('helpBtn').setAttribute('aria-expanded', String(!$('help').hidden));
  $('bodyBtn').setAttribute('aria-expanded', String(!$('bodyPanel').hidden));
  // The scan panel is the Rooms panel's "Add a room you scanned…": one button for both.
  $('roomsBtn').setAttribute('aria-expanded', String(!$('roomsPanel').hidden || !$('scanPanel').hidden));
}
function closePanels() {
  for (const id of PANELS) $(id).hidden = true;
  $('peopleBtn').setAttribute('aria-expanded', 'false');
  $('helpBtn').setAttribute('aria-expanded', 'false');
  $('bodyBtn').setAttribute('aria-expanded', 'false');
  $('roomsBtn').setAttribute('aria-expanded', 'false');
}
const PANELS = ['people', 'help', 'invitePop', 'bodyPanel', 'roomsPanel', 'scanPanel', 'meetPanel'];

$('peopleBtn').addEventListener('click', () => togglePanel('people'));
$('helpBtn').addEventListener('click', () => togglePanel('help'));
$('camBtn').addEventListener('click', () => setLocal('video', !shownOn('video')));
$('holoBtn').addEventListener('click', () => {
  if (holo.state === 'failed' && holo.want) {      // unavailable: a click tries again
    if (holo.loadFailed) { holo.segLoad = null; holo.loadFailed = false; }
    Object.assign(holo, { state: 'off', why: '', segs: 0, slowSince: 0 });
  } else {
    holo.want = !holo.want;
    store.set('hologram', holo.want);
    if (holo.state === 'failed') holo.state = 'off';
  }
  syncHologram();
  if (holo.want && !local.video) toast('Turn your camera on to appear as a hologram');
});
$('micBtn').addEventListener('click', () => { if (!zoom) setLocal('audio', !shownOn('audio')); });
$('faceBtn')?.addEventListener('click', () => {
  faceOpts.video = !faceOpts.video;
  store.set('videoFace', faceOpts.video);
  syncFaceBtn();
});
syncFaceBtn();
$('photoBtn').addEventListener('click', togglePhoto);
$('inviteClose').addEventListener('click', () => togglePanel('invitePop', false));

$('inviteBtn').addEventListener('click', async () => {
  const link = location.origin + '/?room=' + encodeURIComponent(roomId);
  try {
    await navigator.clipboard.writeText(link);
    toast('Invite link copied — paste it in the Zoom, Meet or Teams chat');
  } catch {
    // No clipboard (insecure page, or an embedded browser such as Zoom's): show it to copy by hand.
    $('inviteInput').value = link;
    togglePanel('invitePop', true);
    $('inviteInput').focus(); $('inviteInput').select();
  }
});

let resetArmed = 0;
$('resetBtn').addEventListener('click', () => {
  const btn = $('resetBtn'), txt = btn.querySelector('.tool-txt');
  if (!resetArmed) {
    // Two clicks rather than confirm(): embedded browsers (Zoom) may suppress dialogs.
    btn.classList.add('armed'); txt.textContent = 'Reset for all?';
    resetArmed = setTimeout(() => { btn.classList.remove('armed'); txt.textContent = 'Reset'; resetArmed = 0; }, 3000);
    toast('Click Reset again to put every object back — for everyone in the room');
    return;
  }
  clearTimeout(resetArmed); resetArmed = 0;
  btn.classList.remove('armed'); txt.textContent = 'Reset';
  send({ t: 'reset' });
});

// A tap unlocks audio playback on browsers that blocked it when a peer's mic arrived.
addEventListener('pointerdown', () => { for (const p of peers.values()) if (p.media.mic && p.audio?.paused) p.audio.play().catch(() => {}); }, true);

/* ------------------------------------------------------------------ Zoom App mode */
/** Inside the Zoom client: everyone in the meeting gets the same room (hash of the meeting UUID)
 *  and their Zoom screen name. Detected by Zoom's embedded-browser user agent, or forced with
 *  ?zoom=1 (set that on the app's home URL to be sure). Any failure falls back to ?room / lobby. */
async function detectZoom() {
  const ua = /ZoomApps|ZoomWebKit|ZoomRooms/i.test(navigator.userAgent);
  if (!ua && params.get('zoom') !== '1') return null;
  try {
    if (!window.zoomSdk) await loadScript(ZOOM_SDK);
    const sdk = window.zoomSdk;                    // the CDN build defines this global
    if (!sdk?.config) return null;
    const cfg = await withTimeout(sdk.config({
      version: '0.16',
      capabilities: ['getRunningContext', 'getMeetingUUID', 'getUserContext'],
    }), 8000);
    const out = { context: cfg?.runningContext || null, room: null, name: null };
    try {
      const { meetingUUID } = await withTimeout(sdk.getMeetingUUID(), 5000);
      if (meetingUUID) out.room = await shortHash(String(meetingUUID));
    } catch (err) { console.warn('zoom getMeetingUUID', err); }
    try {
      const u = await withTimeout(sdk.getUserContext(), 5000);
      if (u?.screenName) out.name = String(u.screenName).slice(0, 40);
    } catch (err) { console.warn('zoom getUserContext', err); }
    return out;
  } catch (err) {
    console.warn('zoom sdk unavailable', err);
    return null;
  }
}

/* ------------------------------------------------------------------ frame loop */
const clock = new THREE.Clock();
let lastPose = 0, lastPoseMsg = '';
let lastFrameAt = 0;

/** Where I am (eye, yaw, pitch) and, while tracked, my upper body ("j"). Sent from the frame loop
 *  at POSE_HZ, and also as soon as the pose tracker has something new: a long frame (a slow
 *  device starting its segmenter) must not make every tracked pose stale before it goes out. */
function sendPose(now) {
  const pose = { t: 'pose', p: threeToMj(walker.pos), yaw: r3(walker.yaw), pitch: r3(walker.pitch) };
  const j = bodyJoints();                          // my tracked arms and head, when there are any
  if (j) pose.j = j;
  if (j && poseTrack.ap && now - poseTrack.apAt < 500) pose.ap = poseTrack.ap.ap;   // AvatarPilot targets
  const msg = JSON.stringify(pose);
  if (msg !== lastPoseMsg || now - lastPose > 1000) { if (ws?.readyState === WebSocket.OPEN) ws.send(msg); lastPoseMsg = msg; }
  lastPose = now;
}

function frame() {
  const raw = clock.getDelta();
  const dt = Math.min(raw, 0.2);                   // a slow frame still walks, a stall does not teleport
  const now = performance.now();
  // After this page itself stood still for a while (a long task such as the segmenter starting
  // on a slow machine, or a tab the browser paused), the state frames sent meanwhile are still
  // waiting to be read: the silence was ours, so it does not count toward a dead socket.
  if (lastFrameAt && now - lastFrameAt > 1000) lastStateAt += now - lastFrameAt;
  lastFrameAt = now;
  stepWalker(dt);
  stepBodies(dt);
  stepAvatars(dt, Math.min(raw, 0.5));
  stepGrabLines();
  updateGrabTarget(now);
  drawHands(now);

  if (hoverAt && !grab && gesture === 'none' && now - hoverPickedAt > 70) {
    setHover(pick(hoverAt.x, hoverAt.y)?.body ?? null);   // occluded: no grab cursor through walls
    hoverAt = null; hoverPickedAt = now;
  }
  if (me.id && now - lastPose > 1000 / POSE_HZ) sendPose(now);
  // A socket can die without a 'close' (laptop sleep, a NAT or tunnel dropping it): the server
  // sends state at 30 Hz, so a long silence after the welcome means it is gone. Treat it as closed
  // now; the real 'close' may take minutes and is ignored when it comes.
  if (ws?.readyState === WebSocket.OPEN && me.id && now - lastStateAt > STATE_DEAD_MS) {
    const sock = ws;
    socketLost(sock);
    try { sock.close(); } catch { /* closing */ }
  }
  liveStatus(now);
  renderer.render(scene, camera);
}

/* ------------------------------------------------------------------ boot */
(async function boot() {
  buildSwatches();
  meetings.boot(params);                           // a meeting's card, if the link has one (never waited for)
  canvas.tabIndex = 0;
  // Join waits for the room id: inside Zoom it comes from the meeting, which takes a moment. The
  // room download does not wait for Zoom.
  $('joinBtn').disabled = true; $('joinBtn').textContent = 'Starting…';
  reconsider();                                    // nothing on screen: load whatever is live
  syncMediaButtons();
  stepWalker(0);
  renderer.setAnimationLoop(frame);
  zoom = await detectZoom();
  if (!welcomed) {                                 // never move someone who is already in a room
    if (zoom?.room) roomId = zoom.room;
    if (zoom?.name) me.name = zoom.name;          // inside Zoom the meeting's screen name wins
  }
  prepareJoinScreen();
  loadJoinRooms();                                 // the Room row, if there is a choice (never waited for)
  syncMediaButtons();
  booted = true;
  $('joinBtn').disabled = false; $('joinBtn').textContent = 'Join the room';
})();
