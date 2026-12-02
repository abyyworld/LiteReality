/* The room call's hand tracker, off the main thread: MediaPipe's HandLandmarker on the sender's
   own camera frames, for hands-free grabbing, throwing and pushing (app.js `handTrack`).

   Like pose_worker.js: a module worker, the runtime from jsDelivr at the version app.js pins, the
   model from this server. Nothing leaves the device but the grab / move / push messages app.js
   makes from what this returns.

   in:  {t: 'init', base: MP_BASE, model: '/hand_landmarker.task'}
        {t: 'frame', bmp: ImageBitmap, ts}             (the bitmap is transferred, and closed here)
   out: {t: 'ready'} | {t: 'error', msg}
        {t: 'hands', n, image: Float32Array(n*21*3), world: Float32Array(n*21*3),
         right: Uint8Array(n) (1: the person's right hand), score: Float32Array(n), ms}
        image: normalized x y (and MediaPipe's relative z); world: metres about the hand's centre. */

let hands = null, starting = false, ts = 0;

const GLOG = /^[IWEF]\d{4} \d\d:\d\d:\d\d/;
for (const k of ['log', 'info', 'warn', 'error']) {
  const orig = console[k].bind(console);
  console[k] = (...a) => (typeof a[0] === 'string' && GLOG.test(a[0]) ? console.debug('[mediapipe]', ...a) : orig(...a));
}
self.Module = { print: (t) => console.debug('[mediapipe]', t), printErr: (t) => console.debug('[mediapipe]', t) };

async function init(base, model) {
  if (hands || starting) return;
  starting = true;
  try {
    const vision = await import(`${base}/vision_bundle.mjs`);
    const files = await vision.FilesetResolver.forVisionTasks(`${base}/wasm`, true);
    hands = await vision.HandLandmarker.createFromOptions(files, {
      baseOptions: { modelAssetPath: model, delegate: 'CPU' },   // WebAssembly SIMD: no GL contention
      runningMode: 'VIDEO', numHands: 2,
      minHandDetectionConfidence: 0.5, minHandPresenceConfidence: 0.5, minTrackingConfidence: 0.5,
    });
    self.postMessage({ t: 'ready' });
  } catch (err) {
    self.postMessage({ t: 'error', msg: String(err?.message || err) });
  } finally { starting = false; }
}

function frame(bmp, at) {
  if (!hands) { bmp?.close?.(); return; }
  const t0 = performance.now();
  let n = 0, image = null, world = null, right = null, score = null;
  try {
    ts = Math.max(ts + 1, Math.round(at) || 0);         // VIDEO mode wants increasing timestamps
    const r = hands.detectForVideo(bmp, ts);
    const ls = r.landmarks || [], ws = r.worldLandmarks || [], hs = r.handedness || r.handednesses || [];
    n = Math.min(2, ls.length, ws.length);
    image = new Float32Array(n * 63); world = new Float32Array(n * 63);
    right = new Uint8Array(n); score = new Float32Array(n);
    for (let h = 0; h < n; h++) {
      for (let i = 0; i < 21; i++) {
        const l = ls[h][i], w = ws[h][i], o = h * 63 + 3 * i;
        image[o] = l.x; image[o + 1] = l.y; image[o + 2] = l.z;
        world[o] = w.x; world[o + 1] = w.y; world[o + 2] = w.z;
      }
      const c = hs[h]?.[0];
      // MediaPipe labels handedness as if the picture were mirrored (a selfie): its "Left" is
      // the person's right hand in an unmirrored webcam frame.
      right[h] = c?.categoryName === 'Left' ? 1 : 0;
      score[h] = c?.score ?? 1;
    }
  } catch (err) {
    self.postMessage({ t: 'error', msg: String(err?.message || err) });
    return;
  } finally { bmp.close(); }
  self.postMessage({ t: 'hands', n, image, world, right, score, ms: performance.now() - t0 },
                   [image.buffer, world.buffer, right.buffer, score.buffer]);
}

self.addEventListener('message', (e) => {
  const d = e.data;
  if (d?.t === 'init' && typeof d.base === 'string' && typeof d.model === 'string') init(d.base, d.model);
  else if (d?.t === 'frame' && d.bmp) frame(d.bmp, d.ts);
});
