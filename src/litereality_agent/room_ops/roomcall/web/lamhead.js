/* Realistic heads for the room call (LAM, deploy/modal/lam/app.py): the LAMH v1 reader, the
   per-frame expression deformation, and the 52-number face message.

   A LAM head is ~20k Gaussians on a once-subdivided FLAME head, in FLAME's frame (metres, +Y up,
   +Z out of the face, +X the person's left: the same axes as the body's SMPL-X frame). Its file
   carries the 52 ARKit blendshapes upsampled to the Gaussians (sparse, int8). A receiver moves
   each Gaussian centre to  base + sum_k w_k * d_k  with the w_k the sender's MediaPipe
   FaceLandmarker sends (`encodeFace` / `decodeFace`), writes the centres that moved into the
   PackedSplats and lets Spark re-upload them; the mesh transform puts the head on the body's head
   joint. No imports: app.js passes Spark in, and node can import this for checks. */

export const ARKIT = ('browDownLeft browDownRight browInnerUp browOuterUpLeft browOuterUpRight cheekPuff ' +
  'cheekSquintLeft cheekSquintRight eyeBlinkLeft eyeBlinkRight eyeLookDownLeft eyeLookDownRight ' +
  'eyeLookInLeft eyeLookInRight eyeLookOutLeft eyeLookOutRight eyeLookUpLeft eyeLookUpRight ' +
  'eyeSquintLeft eyeSquintRight eyeWideLeft eyeWideRight jawForward jawLeft jawOpen jawRight ' +
  'mouthClose mouthDimpleLeft mouthDimpleRight mouthFrownLeft mouthFrownRight mouthFunnel ' +
  'mouthLeft mouthLowerDownLeft mouthLowerDownRight mouthPressLeft mouthPressRight mouthPucker ' +
  'mouthRight mouthRollLower mouthRollUpper mouthShrugLower mouthShrugUpper mouthSmileLeft ' +
  'mouthSmileRight mouthStretchLeft mouthStretchRight mouthUpperUpLeft mouthUpperUpRight ' +
  'noseSneerLeft noseSneerRight tongueOut').split(' ');
export const LAMH_MAX_BYTES = 8 * 1024 * 1024, LAMH_MAX_SPLATS = 60000;
const NB = ARKIT.length;   // 52

/** ArrayBuffer -> {n, pos, scale, rot (w x y z), rgba, bs: [{idx Uint32Array, d Int8Array, s}],
 *  eyes [x,y,z] (between the eyeballs), top, bottom, meta}. Throws on anything off. */
export function parseLamh(buf) {
  if (!(buf instanceof ArrayBuffer) || buf.byteLength < 16 || buf.byteLength > LAMH_MAX_BYTES) throw new Error('head: bad size');
  const dv = new DataView(buf);
  if (dv.getUint32(0, true) !== 0x484d414c) throw new Error('head: bad magic');   // "LAMH"
  if (dv.getUint32(4, true) !== 1) throw new Error('head: unsupported version');
  const hlen = dv.getUint32(8, true);
  if (hlen % 4 || hlen <= 0 || hlen > 65536 || 12 + hlen > buf.byteLength) throw new Error('head: bad header');
  const h = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 12, hlen)));
  const n = h.n, body = 12 + hlen, sec = h.sections || {};
  if (h.v !== 1 || !Number.isInteger(n) || n < 1 || n > LAMH_MAX_SPLATS) throw new Error('head: bad count');
  const view = (name, Type, len) => {
    const s = sec[name];
    if (!Array.isArray(s) || !Number.isInteger(s[0]) || s[1] !== len * Type.BYTES_PER_ELEMENT || s[0] % Type.BYTES_PER_ELEMENT ||
        body + s[0] + s[1] > buf.byteLength) throw new Error(`head: bad ${name}`);
    return new Type(buf, body + s[0], len);
  };
  const out = { n, pos: view('pos', Float32Array, 3 * n), scale: view('scale', Float32Array, 3 * n),
                rot: view('rot', Float32Array, 4 * n), rgba: view('rgba', Uint8Array, 4 * n), bs: [], meta: h };
  if (!Array.isArray(h.bs) || h.bs.length !== NB) throw new Error('head: bad blendshapes');
  h.bs.forEach((b, k) => {
    if (b?.name !== ARKIT[k] || !Number.isInteger(b.m) || b.m < 0 || b.m > n || !(b.s > 0 && b.s <= 1)) throw new Error('head: bad blendshape');
    const idx = view(`i${k}`, Uint32Array, b.m), d = view(`d${k}`, Int8Array, 3 * b.m);
    for (let i = 0; i < b.m; i++) if (idx[i] >= n) throw new Error('head: bad index');
    out.bs.push({ idx, d, s: b.s });
  });
  const eL = h.eyeL, eR = h.eyeR;
  if (![eL, eR].every((e) => Array.isArray(e) && e.length === 3 && e.every(Number.isFinite))) throw new Error('head: bad eyes');
  out.eyes = [0, 1, 2].map((c) => (eL[c] + eR[c]) / 2);
  out.top = +h.top; out.bottom = +h.bottom;
  return out;
}

const ENC = { lnScaleMin: -10, lnScaleMax: -1 };
const NECK_FADE = [0.13, 0.17];                    // m under the eyes: fully shown .. gone
const FAINT = 26;                                  // opacity (of 255) under which a splat is dropped
// The back and sides of the neck under the skull (behind NAPE_Z m behind the eyes, or more than
// NAPE_X m to a side) fade out sooner, between NAPE_FADE m under the eyes: LAM guesses them from a
// front photo as a dark mass (hair, the photo's backdrop) that showed as a smudge behind the
// body's neck and collar. The front of the neck keeps NECK_FADE.
const NAPE_FADE = [0.05, 0.09], NAPE_Z = 0.05, NAPE_X = 0.05;
// Below the ears nothing of a head is wider than EAR_X m from the middle: hair LAM spread out
// there (behind an ear, over the collar) fades out between EAR_FADE m under the eyes.
const EAR_X = 0.075, EAR_FADE = [0.03, 0.07];
// A splat with fewer than LONE_N others within LONE_R m is a stray: once the faint splats around
// them are gone, LAM's leftover opaque ones behind the head float as dark dots.
const LONE_R = 0.015, LONE_N = 4;

const ramp = (v, lo, hi) => (v >= hi ? 1 : v <= lo ? 0 : (v - lo) / (hi - lo));

/** Per splat, how much of it is shown (0..1): faint, stray, neck and nape splats go. */
export function lamKeep(head) {
  const n = head.n, P = head.pos, C = head.rgba, ex = head.eyes[0], ey = head.eyes[1], ez = head.eyes[2];
  const keep = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    if (C[4 * i + 3] < FAINT) continue;
    const dy = P[3 * i + 1] - ey, dz = P[3 * i + 2] - ez;
    let k = ramp(dy, -NECK_FADE[1], -NECK_FADE[0]);
    const ax = Math.abs(P[3 * i] - ex);
    if (dz < -NAPE_Z || ax > NAPE_X) k *= ramp(dy, -NAPE_FADE[1], -NAPE_FADE[0]);
    if (ax > EAR_X) k *= ramp(dy, -EAR_FADE[1], -EAR_FADE[0]);
    keep[i] = k;
  }
  const cell = new Map(), key = (x, y, z) => `${x},${y},${z}`, g = (v) => Math.floor(v / LONE_R);
  for (let i = 0; i < n; i++) {
    if (!keep[i]) continue;
    const k = key(g(P[3 * i]), g(P[3 * i + 1]), g(P[3 * i + 2]));
    let l = cell.get(k);
    if (!l) cell.set(k, (l = []));
    l.push(i);
  }
  const lone = [];
  for (let i = 0; i < n; i++) {
    if (!keep[i]) continue;
    const x = P[3 * i], y = P[3 * i + 1], z = P[3 * i + 2], cx = g(x), cy = g(y), cz = g(z);
    let c = 0;
    for (let a = -1; a <= 1 && c < LONE_N; a++) for (let b = -1; b <= 1 && c < LONE_N; b++) for (let d = -1; d <= 1 && c < LONE_N; d++) {
      const l = cell.get(key(cx + a, cy + b, cz + d));
      if (l) for (const j of l) if (j !== i && Math.hypot(x - P[3 * j], y - P[3 * j + 1], z - P[3 * j + 2]) < LONE_R && ++c >= LONE_N) break;
    }
    if (c < LONE_N) lone.push(i);
  }
  for (const i of lone) keep[i] = 0;
  return keep;
}

/** The head as one Spark SplatMesh (its own frame; the caller sets the transform), plus what
 *  `deformLam` needs. */
export function makeLamMesh(SPARK, head) {
  const n = head.n, { maxSplats } = SPARK.utils.getTextureSize(n);
  const packedArray = new Uint32Array(maxSplats * 4);
  const P = head.pos, S = head.scale, R = head.rot, C = head.rgba;
  // The neck below the chin fades out: the body has its own, and a photo's collar or scarf baked
  // into LAM's neck would otherwise ring the body's. Faint splats go too: LAM leaves
  // near-transparent ones around the silhouette (it was trained on a white background), which
  // over a room show as grey dots around the head.
  const keep = lamKeep(head);
  for (let i = 0; i < n; i++) {
    SPARK.setPackedSplat(packedArray, i, P[3 * i], P[3 * i + 1], P[3 * i + 2], S[3 * i], S[3 * i + 1], S[3 * i + 2],
      R[4 * i + 1], R[4 * i + 2], R[4 * i + 3], R[4 * i], keep[i] * C[4 * i + 3] / 255, C[4 * i] / 255, C[4 * i + 1] / 255, C[4 * i + 2] / 255, ENC);
  }
  const packed = new SPARK.PackedSplats({ packedArray, numSplats: n, splatEncoding: ENC });
  const mesh = new SPARK.SplatMesh({ packedSplats: packed, splatEncoding: ENC, lod: false, enableLod: false,
                                     raycastable: false, editable: false });
  const seen = new Uint8Array(n);
  for (const b of head.bs) for (const i of b.idx) seen[i] = 1;
  const touched = [];
  for (let i = 0; i < n; i++) if (seen[i]) touched.push(i);
  return { mesh, packed, packedArray, head, cur: new Float32Array(P), touched: Uint32Array.from(touched),
           w: new Float32Array(NB), shown: new Float32Array(NB).fill(-1) };
}

/** Pose the expression `w` (Float32Array(52), 0..1). Cheap when nothing changed. */
export function deformLam(SPARK, lm, w) {
  let changed = false;
  for (let k = 0; k < NB; k++) if (Math.abs(w[k] - lm.shown[k]) > 0.004) { changed = true; break; }
  if (!changed) return false;
  lm.shown.set(w);
  const cur = lm.cur, base = lm.head.pos;
  for (const i of lm.touched) { cur[3 * i] = base[3 * i]; cur[3 * i + 1] = base[3 * i + 1]; cur[3 * i + 2] = base[3 * i + 2]; }
  for (let k = 0; k < NB; k++) {
    const wk = w[k];
    if (!(wk > 0.01)) continue;
    const { idx, d, s } = lm.head.bs[k], f = wk * s;
    for (let m = 0; m < idx.length; m++) {
      const i = 3 * idx[m];
      cur[i] += f * d[3 * m]; cur[i + 1] += f * d[3 * m + 1]; cur[i + 2] += f * d[3 * m + 2];
    }
  }
  const set = SPARK.utils.setPackedSplatCenter, pa = lm.packedArray;
  for (const i of lm.touched) set(pa, i, cur[3 * i], cur[3 * i + 1], cur[3 * i + 2]);
  lm.packed.needsUpdate = true;
  lm.mesh.updateVersion?.();
  return true;
}

/** MediaPipe's categories (names, scores) -> the 52 ARKit weights in this file's order. */
export function arkitFromMediapipe(names, scores, out = new Float32Array(NB)) {
  out.fill(0);
  for (let i = 0; i < names.length; i++) {
    const k = ARKIT.indexOf(names[i]);
    if (k >= 0) out[k] = Math.min(1, Math.max(0, scores[i]));
  }
  return out;
}

/** 52 weights -> the data-channel message (one byte each, base64): about 90 characters. */
export function encodeFace(w) {
  let s = '';
  for (let k = 0; k < NB; k++) s += String.fromCharCode(Math.round(Math.min(1, Math.max(0, w[k])) * 255));
  return btoa(s);
}

export function decodeFace(b64, out = new Float32Array(NB)) {
  if (typeof b64 !== 'string' || b64.length > 96) return null;
  let s;
  try { s = atob(b64); } catch { return null; }
  if (s.length !== NB) return null;
  for (let k = 0; k < NB; k++) out[k] = s.charCodeAt(k) / 255;
  return out;
}
