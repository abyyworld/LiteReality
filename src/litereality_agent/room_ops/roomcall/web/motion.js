/* Natural full-body motion for the room call's avatars: real motion capture, retargeted to each
   LHM++ body's own skeleton, with the feet planted on the floor.

   The clips (web/motions.json, baked by scripts/roomcall/bake_motions.py) are motion captured from
   real people: the CMU Graphics Lab Motion Capture Database (mocap.cs.cmu.edu, "free for all
   uses"; subjects 69 and 113): a walk cycle, standing, sitting down on a chair, getting up, and
   bending down to pick something up. Each frame holds the 22 SMPL-X body joints' world rotations
   relative to the T-pose (in the clip's heading frame) and the hip centre, ankles and wrists in
   metres.

   Retargeting is by global rotation (both skeletons: +Y up, facing +Z, rest rotations identity),
   corrected per bone for the small difference in rest directions between the capture skeleton and
   this avatar's; positions scale with the avatar's legs.

   `Mover` replaces the procedural gait's stiff legs: the walk clip is played by DISTANCE walked
   (so cadence follows speed and a planted foot moves back exactly as fast as the body moves on),
   each foot is pinned to the floor where it lands for as long as the clip has it in contact and
   reached by two-bone IK (no sliding on curves or turns), the hips sway and the arms swing as the
   person's did. Stopping finishes the step; standing still uses the procedural gait's small idle
   steps. `play` puts a whole clip (sit down, stand up, pick up) at a place in the room, with the
   hips warped onto the real seat and the feet kept where they stand. */

import { Gait, add, sub, scale, norm, len, lerp3, dot, clamp, smoothstep, qAxisAngle, qMul, qRot, qInv, qFromTo, qSlerp, QI } from './body.js';

const Y = [0, 1, 0], Z = [0, 0, 1];
const CHILD = { 1: 4, 2: 5, 3: 6, 4: 7, 5: 8, 6: 9, 7: 10, 8: 11, 9: 12, 12: 15, 13: 16, 14: 17, 16: 18, 17: 19, 18: 20, 19: 21 };
export const PARENTS22 = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19];

function b64i16(s) {
  const bin = atob(s), u8 = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  return new Int16Array(u8.buffer);
}

export class MotionLib {
  constructor(j) {
    if (!j || j.version !== 1 || !j.clips?.walk) throw new Error('motions: bad file');
    this.fps = j.fps; this.rest = j.rest; this.leg = j.leg; this.clips = {};
    for (const [k, c] of Object.entries(j.clips)) {
      const raw = b64i16(c.q), q = new Float32Array(raw.length);
      for (let i = 0; i < raw.length; i++) q[i] = raw[i] / 32767;
      this.clips[k] = { ...c, q, dur: c.n / j.fps, name: k };
    }
  }
}

export async function loadMotions(url = 'motions.json') {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`motions: ${r.status}`);
  return new MotionLib(await r.json());
}

const wrapF = (f, n) => ((f % n) + n) % n;

/** One avatar's view of the clips: rotations aligned to its rest skeleton, positions scaled. */
export class Retarget {
  constructor(lib, J0) {
    this.lib = lib; this.J0 = J0;
    const leg = len(sub(J0[4], J0[1])) + len(sub(J0[7], J0[4]));
    this.align = {}; this.sH = {};
    for (const subj of Object.keys(lib.rest)) {
      const A = [];
      for (let j = 0; j < 22; j++) {
        const c = CHILD[j], dc = lib.rest[subj][String(j)];
        A.push(c !== undefined && dc ? qFromTo(norm(sub(J0[c], J0[j])), norm(dc)) : QI());
      }
      this.align[subj] = A;
      this.sH[subj] = leg / lib.leg[subj];
    }
  }

  frame(c, f) {
    const n = c.n;
    if (c.loop) { const ff = wrapF(f, n), i0 = Math.floor(ff); return [i0, (i0 + 1) % n, ff - i0]; }
    const ff = clamp(f, 0, n - 1), i0 = Math.floor(ff);
    return [i0, Math.min(n - 1, i0 + 1), ff - i0];
  }

  /** Global rotations (heading frame) of clip c at fractional frame f: 22 quaternions. */
  globals(c, f, out = new Array(22)) {
    const [i0, i1, u] = this.frame(c, f), A = this.align[c.subject], q = c.q;
    for (let j = 0; j < 22; j++) {
      const a = 4 * (i0 * 22 + j), b = 4 * (i1 * 22 + j);
      const qa = [q[a], q[a + 1], q[a + 2], q[a + 3]], qb = [q[b], q[b + 1], q[b + 2], q[b + 3]];
      out[j] = qMul(qSlerp(qa, qb, u), A[j]);
    }
    return out;
  }

  /** A stored point (key 'hip', or 'ank' / 'wr' / 'knee' / 'toe' with side i) at frame f, in metres,
   *  heading frame, scaled to this avatar (y: height over the floor, scaled likewise). */
  point(c, key, f, i = null) {
    const [i0, i1, u] = this.frame(c, f), s = this.sH[c.subject];
    const A = i === null ? c[key][i0] : c[key][i0][i], B = i === null ? c[key][i1] : c[key][i1][i];
    return [(A[0] + (B[0] - A[0]) * u) * s, (A[1] + (B[1] - A[1]) * u) * s, (A[2] + (B[2] - A[2]) * u) * s];
  }

  contact(c, f, i) {
    const [i0] = this.frame(c, Math.round(f));
    return !!(c.c[i0] & (1 << i));
  }
}

/** Local rotations for poseSkeleton from global ones (the pelvis' turned by `yaw` into the world). */
export function localsFrom(G, yaw, out = new Array(22)) {
  out[0] = qMul(qAxisAngle(Y, yaw), G[0]);
  for (let j = 1; j < 22; j++) out[j] = qMul(qInv(G[PARENTS22[j]]), G[j]);
  return out;
}

export class Mover extends Gait {
  constructor({ J0, ankleHeight = 0.08, lib }) {
    super({ J0, ankleHeight });
    this.lib = lib;
    this.rt = new Retarget(lib, J0);
    this.W = lib.clips.walk; this.I = lib.clips.idle;
    this.sH = this.rt.sH[this.W.subject];
    // Heights scale like lengths, from the ankles' standing height (the clip's over its floor,
    // this body's over the room's), so knee bend and stride keep their proportions to the legs.
    const I0 = this.I;
    this.ankRest = (I0.ank[0][0][1] + I0.ank[0][1][1]) / 2;
    this.y = (py) => this.ankleH + py - this.ankRest * this.sH;      // a scaled clip height -> over the floor
    this.standY = this.y(I0.hip[0][1] * this.sH);
    this.hipAhead = clamp(I0.hip[0][2] - (I0.ank[0][0][2] + I0.ank[0][1][2]) / 2, 0, 0.15);   // hips over the feet's front
    // Walk stance per frame and foot: heel down (pinned) or rolling off the toes (follows the clip),
    // and where the flat foot stands, relative to the hips' steady travel, so the pin sits at the
    // middle of the clip's (slightly noisy) stance rather than where the heel first touched.
    const W = this.W, n = W.n, ds = W.stride * this.sH / n;
    this.flat = [0, 1].map((i) => Array.from({ length: n }, (_, f) => this.rt.contact(W, f, i) && this.rt.point(W, 'ank', f, i)[1] - this.ankRest * this.sH < 0.012));
    this.pinAt = [0, 1].map((i) => Array.from({ length: n }, (_, f) => {
      let k = 0, sx = 0, sz = 0, m = 0;
      while (k < n && this.rt.contact(W, f + k, i)) {
        if (this.flat[i][(f + k) % n]) { const a = this.rt.point(W, 'ank', (f + k) % n, i); sx += a[0]; sz += a[2] + k * ds; m++; }
        k++;
      }
      return m ? [sx / m, sz / m] : null;
    }));
    this.ph = 11 / this.W.n; this.walkW = 0; this.settle = false; this.yaw = null;
    this.Gw = new Array(22); this.Gi = new Array(22); this.G = new Array(22);
  }

  home(root, yaw, i) {
    const side = i === 0 ? 1 : -1;
    return add(root, qRot(qAxisAngle(Y, yaw), [side * this.hipHalf * 0.95, 0, -this.hipAhead * this.sH]));
  }

  bothDown(ph) {
    const f = wrapF(ph, 1) * this.W.n;
    return this.rt.contact(this.W, f, 0) && this.rt.contact(this.W, f, 1);
  }

  /** Locomotion (walk / stand) for one frame: root = floor point under the hips, yaw = facing. */
  update(dt, root, yaw, t) {
    if (!this.root || len(sub(root, this.root)) > 1.5 || Math.abs(root[1] - this.root[1]) > 0.05) { this.reset(root, yaw); this.yaw = yaw; }
    const W = this.W, rt = this.rt, floor = root[1];
    const step = sub(root, this.root); step[1] = 0;
    const dYaw = wrapPi(yaw - (this.yaw ?? yaw)); this.yaw = yaw;
    this.vel = lerp3(this.vel, scale(step, 1 / Math.max(dt, 1e-3)), 1 - Math.exp(-dt / 0.15));
    this.speed = Math.hypot(this.vel[0], this.vel[2]);
    this.root = root;
    const fwd = qRot(qAxisAngle(Y, yaw), Z), yawQ = qAxisAngle(Y, yaw);
    const stride = W.stride * this.sH;
    const moving = len(step) / Math.max(dt, 1e-3) > 0.07 || Math.abs(dYaw) / Math.max(dt, 1e-3) > 0.5;
    if (moving) {
      if (this.walkW < 0.05 && !this.settle) this.ph = 11 / W.n + (this.feetAhead() ? 0.5 : 0);   // start from mid-stance of the foot behind
      const along = dot(step, fwd);
      this.ph += (along < -0.01 ? -1 : 1) * Math.hypot(len(step), 0.22 * Math.abs(dYaw)) / stride;
      this.walkW = Math.min(1, this.walkW + dt / 0.2);
      this.settle = true;
    } else if (this.settle) {                       // stopped: finish the step, then stand
      if (!this.bothDown(this.ph)) this.ph += dt / W.dur;
      else this.settle = false;
    } else this.walkW = Math.max(0, this.walkW - dt / 0.3);
    const walking = this.walkW > 0.02 && (moving || this.settle);
    const f = wrapF(this.ph, 1) * W.n;
    // Rotations: the walk at its phase, blended with standing.
    rt.globals(W, f, this.Gw); { const m = this.I.n - 1, k = (t * this.I.fps * 0.4) % (2 * m); rt.globals(this.I, m - Math.abs(k - m), this.Gi); }
    const ww = smoothstep(0, 1, this.walkW);
    for (let j = 0; j < 22; j++) this.G[j] = qSlerp(this.Gi[j], this.Gw[j], ww);
    // Feet.
    for (const i of [0, 1]) {
      const ft = this.feet[i];
      if (walking) {
        const a = rt.point(W, 'ank', f, i);
        const w = add(root, qRot(yawQ, [a[0], 0, a[2]]));
        const lift = Math.max(0, a[1] - this.ankRest * this.sH);
        const fi = Math.round(f) % W.n;
        if (rt.contact(W, f, i) && (this.flat[i][fi] || ft.planted)) {
          if (ft.swing || !ft.planted) {
            const c = this.pinAt[i][fi], p = c ? add(root, qRot(yawQ, [c[0], 0, c[1]])) : w;
            ft.pin = [p[0], floor, p[2]]; ft.slide = ft.pos ? sub(ft.pos, ft.pin) : null; ft.slide && (ft.slide[1] = 0);
            ft.planted = true; ft.swing = null; ft.off = null;
          }
          if (ft.slide && ft.pin) { ft.slide = scale(ft.slide, Math.exp(-dt / 0.06)); ft.pos = add(ft.pin, ft.slide); }
          ft.lift = 0; ft.heel = lift;
          if (!this.flat[i][fi] && lift > 0.012) ft.planted = false;     // heel off: roll over the toes
        } else {
          if (ft.planted || !ft.off) { ft.off = sub(ft.pos, [w[0], floor, w[2]]); ft.planted = false; }
          ft.off = scale(ft.off, Math.exp(-dt / 0.09));
          ft.pos = add([w[0], floor, w[2]], ft.off); ft.lift = lift; ft.heel = 0; ft.swing = { walk: true };
        }
        ft.u = -1;
      } else {
        if (ft.swing?.walk) ft.swing = null;
        ft.planted = true; ft.pin = ft.slide = null;
      }
    }
    if (!walking) this.idleFeet(dt, root, yaw);
    this.idleFor = walking ? 0 : (this.idleFor || 0) + dt;
    // Hips: the clip's (sway and bob), over the root; reachable by every planted foot.
    const hw = rt.point(W, 'hip', f), hi = rt.point(this.I, 'hip', 0);
    const hx = hw[0] * ww + hi[0] * (1 - ww), hz = hw[2] * ww + (1 - ww) * 0;
    const hy = this.y(hw[1] * ww + hi[1] * (1 - ww));
    const sway = (1 - ww) * (0.010 * Math.sin(2 * Math.PI * t / 4.7) + 0.005 * Math.sin(2 * Math.PI * t / 2.3 + 1));
    const side = qRot(yawQ, [1, 0, 0]);
    let hip = add(add(root, qRot(yawQ, [hx, 0, hz])), scale(side, sway));
    const Gp = qMul(yawQ, this.G[0]);
    const pelvisOff = qRot(Gp, sub(this.J0[0], mid2(this.J0[1], this.J0[2])));
    let y = floor + hy;
    for (const i of [0, 1]) {
      const A = this.ankleTarget(i, yaw, fwd), H = add([hip[0], y, hip[2]], qRot(Gp, sub(this.J0[i === 0 ? 1 : 2], mid2(this.J0[1], this.J0[2]))));
      const dx = Math.hypot(A[0] - H[0], A[2] - H[2]);
      const need = A[1] + Math.sqrt(Math.max(0, (0.995 * this.leg) ** 2 - dx * dx)) - (H[1] - y);
      y = Math.min(y, need);
    }
    const want = floor + hy - y;
    this.drop = want > this.drop ? want : this.drop + (want - this.drop) * (1 - Math.exp(-dt / 0.12));
    hip = [hip[0], floor + hy - this.drop, hip[2]];
    const pelvis = add(hip, pelvisOff);
    const local = localsFrom(this.G, yaw, {});
    for (const i of [0, 1]) {
      const Gfoot = qMul(yawQ, this.G[i === 0 ? 7 : 8]);
      this.legIK(local, pelvis, local[0], yaw, fwd, i, this.ankleTarget(i, yaw, fwd), Gfoot);
      local[i === 0 ? 10 : 11] = qMul(qInv(this.G[i === 0 ? 7 : 8]), this.G[i === 0 ? 10 : 11]);
    }
    return { pelvis, local, g: ww, speed: this.speed, phase: this.ph, hip };
  }

  /** True when the left foot is ahead of the right (so the walk starts on the right one). */
  feetAhead() {
    const f = this.yaw === null ? Z : qRot(qAxisAngle(Y, this.yaw), Z);
    const a = this.feet[0].pos, b = this.feet[1].pos;
    return a && b ? dot(sub(a, b), f) > 0.05 : false;
  }

  /** Standing still: a foot far from under its hip steps back there, one at a time (the
   *  procedural gait's idle steps, a little slower and higher). */
  idleFeet(dt, root, yaw) {
    for (const i of [0, 1]) {
      const f = this.feet[i], home = this.home(root, yaw, i);
      const off = len(sub(f.pos, home)), other = this.feet[1 - i];
      if (!f.swing && !other.swing && (off > 0.18 || (off > 0.07 && this.idleFor > 0.5))) {
        f.swing = { from: f.pos, idle: true, t: 0, dur: clamp(0.3 + 0.35 * off, 0.32, 0.55) };
      }
      if (f.swing?.idle) {
        f.swing.t += dt / f.swing.dur;
        const u = Math.min(1, f.swing.t);
        f.pos = lerp3(f.swing.from, home, smoothstep(0, 1, u));
        f.lift = 0.07 * Math.sin(Math.PI * u); f.heel = 0;
        if (u >= 1) { f.swing = null; f.lift = 0; }
      } else { f.lift = 0; f.heel = (f.heel || 0) * Math.exp(-dt / 0.1); }
    }
  }

  ankleTarget(i) {
    const f = this.feet[i];
    return add(f.pos, [0, this.ankleH + (f.lift || 0) + (f.heel || 0), 0]);
  }

  /** A whole clip placed in the room. name: 'sit' | 'stand' | 'pick'; u: seconds into it;
   *  feet: the two feet's floor points when it started; yaw: facing; floor: floor height;
   *  hipFrom / hipTo: (optional) where the hip centre must start / end (the clip's own path is
   *  warped onto them, so a seat of any height is sat on); mirror the pick to the right hand.
   *  Returns { pelvis, local, wrist: [l, r] world positions of the clip's wrists, g }. */
  play(name, u, feet, yaw, floor, { hipFrom = null, hipTo = null } = {}) {
    const c = this.lib.clips[name], rt = this.rt;
    const f = clamp(u * this.lib.fps, 0, c.n - 1), yawQ = qAxisAngle(Y, yaw);
    const fwd = qRot(yawQ, Z);
    rt.globals(c, f, this.G);
    // The clip's origin: its feet midpoint at its start (sit, pick) or end (stand).
    const ref = name === 'stand' ? c.n - 1 : 0;
    const a0 = [rt.point(c, 'ank', ref, 0), rt.point(c, 'ank', ref, 1)];
    const origin = mid2(feet[0], feet[1]);
    const o = sub(origin, qRot(yawQ, [(a0[0][0] + a0[1][0]) / 2, 0, (a0[0][2] + a0[1][2]) / 2]));
    const toW = (p) => add([o[0], floor, o[2]], qRot(yawQ, [p[0], 0, p[2]]));
    const hp = rt.point(c, 'hip', f);
    let hip = toW(hp); hip[1] = floor + this.y(hp[1]);
    const D = c.n - 1;
    if (hipTo) {
      const he = rt.point(c, 'hip', D), end = toW(he); end[1] = floor + this.y(he[1]);
      hip = add(hip, scale(sub(hipTo, end), smoothstep(0.1, 0.9, f / D)));
    }
    if (hipFrom) {
      const hs = rt.point(c, 'hip', 0), st = toW(hs); st[1] = floor + this.y(hs[1]);
      hip = add(hip, scale(sub(hipFrom, st), 1 - smoothstep(0.1, 0.9, f / D)));
    }
    const Gp = qMul(yawQ, this.G[0]);
    const pelvis = add(hip, qRot(Gp, sub(this.J0[0], mid2(this.J0[1], this.J0[2]))));
    const local = localsFrom(this.G, yaw, {});
    const ankW = [];
    for (const i of [0, 1]) {
      // The feet stay where they stand (the captured person shuffled hers while turning to the
      // chair; ours has already turned): planted, flat, the legs reach them by IK.
      const p = feet[i], A = [p[0], floor + this.ankleH, p[2]];
      ankW.push([p[0], floor, p[2]]);
      const Gfoot = qMul(yawQ, qAxisAngle([0, 1, 0], (i === 0 ? 1 : -1) * 0.12));
      this.legIK(local, pelvis, local[0], yaw, fwd, i, A, Gfoot, name === 'pick' ? 0 : 0.3);
      local[i === 0 ? 10 : 11] = QI();
    }
    const wr = [0, 1].map((i) => { const w = rt.point(c, 'wr', f, i), p = toW(w); p[1] = floor + this.y(w[1]); return p; });
    return { pelvis, local, wrist: wr, feet: ankW, hip, g: 0, f, n: c.n };
  }

  /** Hand the feet over after a clip, so walking goes on from where it left them. */
  takeFeet(feet, root, yaw) {
    this.root = root; this.yaw = yaw; this.vel = [0, 0, 0]; this.speed = 0; this.walkW = 0; this.settle = false;
    for (const i of [0, 1]) Object.assign(this.feet[i], { pos: feet[i].slice(), swing: null, lift: 0, heel: 0, planted: true, off: null, pin: null, slide: null });
  }
}

const mid2 = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2];
const wrapPi = (a) => a - 2 * Math.PI * Math.floor((a + Math.PI) / (2 * Math.PI));

/** Blend two poses ({pelvis, local}) by w (0 a, 1 b). */
export function blendPose(a, b, w) {
  if (w <= 0) return a;
  if (w >= 1) return b;
  const local = {};
  for (const k of new Set([...Object.keys(a.local), ...Object.keys(b.local)])) {
    const qa = a.local[k], qb = b.local[k];
    if (k === 'spineCounter') continue;
    local[k] = qa && qb ? qSlerp(qa, qb, w) : (qb || qa);
  }
  return { ...b, pelvis: lerp3(a.pelvis, b.pelvis, w), local };
}

export { QI };
