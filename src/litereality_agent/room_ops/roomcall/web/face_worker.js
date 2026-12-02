/* The room call's face tracker, off the main thread: MediaPipe's FaceLandmarker on the sender's
   own camera frames, for their realistic head's expressions (app.js `faceTrack`, lamhead.js).

   Like pose_worker.js: a module worker, the runtime from jsDelivr at the version app.js pins, the
   model from this server. Nothing leaves the device but the 52 numbers app.js sends from this.

   in:  {t: 'init', base: MP_BASE, model: '/face_landmarker.task'}
        {t: 'frame', bmp: ImageBitmap, ts}             (the bitmap is transferred, and closed here)
   out: {t: 'ready'} | {t: 'error', msg}
        {t: 'face', names: [52 strings] (first result only), w: Float32Array(52) | null,
         m: Float32Array(16) | null (the facial transformation matrix, column-major), ms} */

let face = null, starting = false, ts = 0, named = false;

const GLOG = /^[IWEF]\d{4} \d\d:\d\d:\d\d/;
for (const k of ['log', 'info', 'warn', 'error']) {
  const orig = console[k].bind(console);
  console[k] = (...a) => (typeof a[0] === 'string' && GLOG.test(a[0]) ? console.debug('[mediapipe]', ...a) : orig(...a));
}
self.Module = { print: (t) => console.debug('[mediapipe]', t), printErr: (t) => console.debug('[mediapipe]', t) };

async function init(base, model) {
  if (face || starting) return;
  starting = true;
  try {
    const vision = await import(`${base}/vision_bundle.mjs`);
    const files = await vision.FilesetResolver.forVisionTasks(`${base}/wasm`, true);
    face = await vision.FaceLandmarker.createFromOptions(files, {
      baseOptions: { modelAssetPath: model, delegate: 'CPU' },
      runningMode: 'VIDEO', numFaces: 1,
      outputFaceBlendshapes: true, outputFacialTransformationMatrixes: true,
    });
    self.postMessage({ t: 'ready' });
  } catch (err) {
    self.postMessage({ t: 'error', msg: String(err?.message || err) });
  } finally { starting = false; }
}

function frame(bmp, at) {
  if (!face) { bmp?.close?.(); return; }
  const t0 = performance.now();
  let w = null, m = null, names = null;
  try {
    ts = Math.max(ts + 1, Math.round(at) || 0);
    const r = face.detectForVideo(bmp, ts);
    const cats = r.faceBlendshapes?.[0]?.categories;
    if (cats && cats.length) {
      w = new Float32Array(cats.length);
      for (let i = 0; i < cats.length; i++) w[i] = cats[i].score;
      if (!named) { names = cats.map((c) => c.categoryName); named = true; }
      const mat = r.facialTransformationMatrixes?.[0]?.data;
      if (mat && mat.length === 16) m = Float32Array.from(mat);
    }
  } catch (err) {
    self.postMessage({ t: 'error', msg: String(err?.message || err) });
    return;
  } finally { bmp.close(); }
  const tr = [];
  if (w) tr.push(w.buffer);
  if (m) tr.push(m.buffer);
  self.postMessage({ t: 'face', names, w, m, ms: performance.now() - t0 }, tr);
}

self.addEventListener('message', (e) => {
  const d = e.data;
  if (d?.t === 'init' && typeof d.base === 'string' && typeof d.model === 'string') init(d.base, d.model);
  else if (d?.t === 'frame' && d.bmp) frame(d.bmp, d.ts);
});
