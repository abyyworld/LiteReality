// AvatarPilot in the room call: decoupling one-to-one motion from its semantics with weighted
// interpolations (Cheng Yao Wang, Eyal Ofek, Hyunju Kim, Payod Panda, Andrea Stevenson Won, Mar
// Gonzalez Franco, "AvatarPilot: Decoupling One-to-One Motions from their Semantics with Weighted
// Interpolations", ISMAR 2024 Adjunct). See doc/avatar_actions.md.
//
// The method, as the paper gives it and as it is used here:
// - Every object of interest i defines its own mapping T_i from the sender's site to the shared
//   room, and the avatar's motion is the weighted interpolation T = sum_i(w_i T_i) / sum_i(w_i)
//   (their eq. 1). Weights fall off with distance from the state where T_i is exact: for gaze
//   w_i = max(1/theta_i, eps) (theta_i: angle between the gaze and object i); for pointing
//   w_i = max(1/(theta_i * |d_i|), eps) (|d_i|: hand to object); for locomotion
//   w_i = max(1/|d_i|, eps) (|d_i|: avatar to area i).
// - The IK targets in the remote site are the raycast-hit object's own mapping when the ray hits
//   one (M_hitO* M_hitO^-1 target), else T applied to the target (sec. 2.1.1).
// - Gestures and postures close to the body, not object-directed, keep their one-to-one meaning.
// - Locomotion moves the avatar to the corresponding place in the remote site, walking around
//   obstacles (sec. 2.1.2); grabbing retargets the hand to the remote object, with locomotion
//   when the object is elsewhere (sec. 2.1.3); results of several solvers are blended.
//
// Here a sender sits at a desk with a webcam and sees the shared room on a screen. Their site I is
// that screen: an object of the room is ALSO in front of them, where it shows on the screen. So
// the sender's browser maps their eye-finger ray and their head's gaze through the screen into the
// room (`intents`), with the paper's weights over every object (and every other person's head)
// shown, and sends the result: one pointing and one gaze target in the room and their weights.
// Every receiver aims the avatar's arm and head at those targets from wherever the avatar is in
// the room (it may be seated elsewhere), blending with the tracked one-to-one pose by the weight.
//
// Per joint group, each receiver's `Pilot.frame` blends:
//   legs, hips  semantic: the place in the room (walked to on the server's path), sitting on the
//               real chair, picking up: real motion capture (motion.js), feet planted
//   spine       the clip's (gait sway, bending) times the tracked torso turn
//   arms        one-to-one when the sender gestures (arm raised / away from the body); the clip's
//               swing when their arms rest; IK onto the real object when grasping, carrying,
//               handing over, opening a door; aimed when pointing (weights as above)
//   head        one-to-one, aimed at the gaze target by its weight
// The server owns the action and its timeline (actions.py), so everyone sees the same thing, and
// its physics owns every object (a carried object is a grab that follows the hand).

import { add, sub, scale, norm, len, lerp3, dot, clamp, smoothstep, qAxisAngle, qMul, qRot, qInv, qFromTo,
  qSlerp, qPow, qAngle, QI, Gait, poseSkeleton, relaxedUpperBody, SENT } from './body.js';
import { Mover, blendPose } from './motion.js';

const X = [1, 0, 0], Y = [0, 1, 0], Z = [0, 0, 1];
const wrap = (a) => a - 2 * Math.PI * Math.floor((a + Math.PI) / (2 * Math.PI));

// ---- the shared timeline (twin of actions.py: change both) ----------------------------------
export const TL = { WALK_V: 1.0, WALK_A: 1.2, TURN_RATE: 2.4, REACH_S: 0.55, OFFER_S: 0.9, HANDOFF_S: 1.25, PULL_S: 1.3 };
export function walkTime(L) {
  const d1 = TL.WALK_V ** 2 / (2 * TL.WALK_A);
  return L <= 2 * d1 ? 2 * Math.sqrt(Math.max(L, 0) / TL.WALK_A) : L / TL.WALK_V + TL.WALK_V / TL.WALK_A;
}
export function sAt(t, L) {
  const T = walkTime(L);
  if (t <= 0) return 0;
  if (t >= T) return L;
  const d1 = TL.WALK_V ** 2 / (2 * TL.WALK_A);
  if (L <= 2 * d1) { const tp = T / 2; return t < tp ? 0.5 * TL.WALK_A * t * t : L - 0.5 * TL.WALK_A * (T - t) ** 2; }
  const t1 = TL.WALK_V / TL.WALK_A;
  if (t < t1) return 0.5 * TL.WALK_A * t * t;
  if (t > T - t1) return L - 0.5 * TL.WALK_A * (T - t) ** 2;
  return d1 + TL.WALK_V * (t - t1);
}
function pointAt(path, s) {
  for (let i = 0; i < path.length - 1; i++) {
    const a = path[i], b = path[i + 1], seg = Math.hypot(b[0] - a[0], b[1] - a[1]);
    if (s <= seg || i === path.length - 2) { const k = clamp(s, 0, seg) / (seg || 1); return [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k]; }
    s -= seg;
  }
  return path[path.length - 1].slice();
}
function endYaw(a) {
  const path = a.path || [], L = +a.L || 0;
  if (path.length < 2 || L < 0.05) return a.f ? Math.atan2(a.f[1], a.f[0]) : 0;
  const p = pointAt(path, L), q = pointAt(path, Math.max(0, L - 0.3));
  return Math.atan2(p[1] - q[1], p[0] - q[0]);
}
export function arriveTime(a) {
  const turn = a.f ? Math.abs(wrap(Math.atan2(a.f[1], a.f[0]) - endYaw(a))) / TL.TURN_RATE : 0;
  return (+a.pre || 0) + walkTime(+a.L || 0) + turn;
}
/** MuJoCo floor x, y and yaw (atan2 of the facing) t s into action a. */
export function rootAt(a, t) {
  const path = a.path || [], L = +a.L || 0;
  t -= +a.pre || 0;
  if (path.length < 2) { const p = a.p || [0, 0], f = a.f || [1, 0]; return [p[0], p[1], Math.atan2(f[1], f[0])]; }
  const tw = walkTime(L);
  if (t < tw) {
    const s = sAt(Math.max(t, 0), L), p = pointAt(path, s);
    const q1 = pointAt(path, Math.min(L, s + 0.3)), q0 = pointAt(path, Math.max(0, s - 0.2));
    if (Math.hypot(q1[0] - q0[0], q1[1] - q0[1]) < 1e-4) return [p[0], p[1], endYaw(a)];
    return [p[0], p[1], Math.atan2(q1[1] - q0[1], q1[0] - q0[0])];
  }
  const p = pointAt(path, L), y0 = endYaw(a);
  if (!a.f) return [p[0], p[1], y0];
  const dy = wrap(Math.atan2(a.f[1], a.f[0]) - y0), k = Math.min(1, (t - tw) * TL.TURN_RATE / (Math.abs(dy) || 1));
  return [p[0], p[1], y0 + dy * k];
}

// MuJoCo (Z up) <-> three (Y up): (x, y, z) -> (x, z, -y); a MuJoCo yaw -> the body's three yaw.
export const m2t = (p, y = null) => [p[0], y ?? p[2], -p[1]];
export const yawM2T = (y) => y + Math.PI / 2;

/** The server's action if it is well formed (the fields this file reads), else null. */
export function cleanAction(a) {
  if (!a || typeof a !== 'object' || typeof a.k !== 'string') return null;
  const ok3 = (p) => Array.isArray(p) && p.length >= 3 && p.slice(0, 3).every(Number.isFinite);
  const ok2 = (p) => Array.isArray(p) && p.length >= 2 && p.slice(0, 2).every(Number.isFinite);
  if (a.path && !(Array.isArray(a.path) && a.path.length >= 2 && a.path.length < 400 && a.path.every(ok2))) return null;
  if (a.f && !ok2(a.f)) return null;
  if (a.k === 'sit' && !(ok3(a.p) && ok2(a.f) && Number.isFinite(a.seat))) return null;
  for (const k of ['at', 'h']) if (a[k] && !ok3(a[k])) return null;
  const out = { ...a, t: Number.isFinite(a.t) ? a.t : 0 };
  if (out.g && !(typeof out.g === 'object' && (!out.g.at || ok3(out.g.at)))) out.g = null;
  return out;
}

// ---- sender side: the paper's weighted interpolation through the screen --------------------
/** The pointing and gaze targets in the room for this sender, AvatarPilot style.
 *  P: the pose solver's leveled landmarks (body frame B: metres, +x the person's left, +y up,
 *     +z toward the screen), C: their confidences;
 *  view: { D: eye-screen distance, W, H: screen size (m), drop: screen centre under the eyes,
 *     ray(ndcX, ndcY) -> {hit} (MuJoCo point the view ray meets), project(p) -> [ndcX, ndcY,
 *     inFront] }, cands: [{p: MuJoCo point}] (objects and other people's heads), headFwd: the
 *     tracked head's forward (B).
 *  -> { ap: [px, py, pz, pw, gx, gy, gz, gw], side } or null. */
export function intents(P, C, view, cands, headFwd) {
  const eye = mid(P[2], P[5]);
  const toScreen = (dir) => (dir[2] > 0.15 ? add(eye, scale(dir, view.D / dir[2])) : null);
  const ndcOf = (s) => [-(s[0] - eye[0]) / (view.W / 2), (s[1] - (eye[1] - view.drop)) / (view.H / 2)];
  const local = (ndc) => [eye[0] - ndc[0] * view.W / 2, eye[1] - view.drop + ndc[1] * view.H / 2, eye[2] + view.D];
  const shown = [];
  for (const c of cands) { const n = view.project(c.p); if (n && n[2] && Math.abs(n[0]) < 1.1 && Math.abs(n[1]) < 1.1) shown.push({ ...c, s: local(n) }); }
  const EPS = 1e-3;
  const blend = (base, wBase, ws) => {
    let W = wBase, x = scale(base, wBase);
    for (const [p, w] of ws) { x = add(x, scale(p, w)); W += w; }
    return scale(x, 1 / W);
  };
  const out = [0, 0, 0, 0, 0, 0, 0, 0];
  // Pointing: the arm further out, its eye-finger ray through the screen.
  const arm = (side) => {
    const [s, e, w, i] = side > 0 ? [11, 13, 15, 19] : [12, 14, 16, 20];
    const L = len(sub(P[e], P[s])) + len(sub(P[w], P[e]));
    const ext = len(sub(P[w], P[s])) / (L || 1), fwd = norm(sub(P[w], P[s]))[2];
    return { side: side > 0 ? 'l' : 'r', i, ext, fwd, conf: Math.min(C[s], C[e], C[w]) };
  };
  const arms = [arm(1), arm(-1)].sort((a, b) => b.ext * b.fwd - a.ext * a.fwd);
  const A = arms[0];
  // Near-body gestures keep their one-to-one meaning: only an arm stretched toward the screen points.
  const pw = smoothstep(0.72, 0.9, A.ext) * smoothstep(0.15, 0.45, A.fwd) * smoothstep(0.4, 0.8, A.conf);
  if (pw > 0.02) {
    const finger = P[A.i], d = norm(sub(finger, eye)), s = toScreen(d);
    const r = s && view.ray(...ndcOf(s));
    if (r) {
      // T_0 (the raycast hit's own mapping) and each shown object's T_i, weighted 1/(theta |d|).
      const ws = shown.map((c) => {
        const th = Math.acos(clamp(dot(d, norm(sub(c.s, eye))), -1, 1));
        return [c.p, Math.max(1 / (Math.max(th, 0.01) * Math.max(len(sub(finger, c.s)), 0.05)), EPS)];
      });
      const p = blend(r.hit, Math.max(1 / (0.12 * Math.max(len(sub(finger, s)), 0.05)), EPS), ws);
      out[0] = p[0]; out[1] = p[1]; out[2] = p[2]; out[3] = pw;
    }
  }
  // Gaze: the head's forward through the screen, weighted 1/theta.
  if (headFwd) {
    const g = norm(headFwd), s = toScreen(g);
    const onScreen = s ? Math.max(...ndcOf(s).map(Math.abs)) : 9;
    const gw = (1 - smoothstep(1.0, 1.5, onScreen)) * smoothstep(0.4, 0.8, Math.min(C[0], C[7], C[8]));
    const r = s && gw > 0.02 && view.ray(...ndcOf(s));
    if (r) {
      const ws = shown.map((c) => [c.p, Math.max(1 / Math.max(Math.acos(clamp(dot(g, norm(sub(c.s, eye))), -1, 1)), 0.02), EPS)]);
      const p = blend(r.hit, 1 / 0.15, ws);
      out[4] = p[0]; out[5] = p[1]; out[6] = p[2]; out[7] = gw;
    }
  }
  if (!(out[3] > 0 || out[7] > 0)) return null;
  return { ap: out.map((v, k) => (k === 3 || k === 7 ? Math.round(v * 100) / 100 : Math.round(v * 1000) / 1000)), side: A.side };
}
const mid = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2];

// ---- receiver side ------------------------------------------------------------------------
const ARM = { l: { c: 13, s: 16, e: 18, w: 20, side: 1 }, r: { c: 14, s: 17, e: 19, w: 21, side: -1 } };
const RELAXED = relaxedUpperBody(0);

export class Pilot {
  /** sk: { J, parents, rest, rows (rest joints), ankleH, out }; motions: a MotionLib or null
   *  (then the procedural gait, as before motion capture). */
  constructor(sk, motions) {
    this.sk = sk;
    this.lib = motions;
    this.mover = motions ? new Mover({ J0: sk.rows, ankleHeight: sk.ankleH, lib: motions }) : null;
    this.gait = this.mover || new Gait({ J0: sk.rows, ankleHeight: sk.ankleH });
    this.pos = null; this.yaw = 0; this.free = true; this.n = null; this.clock = 0;
    this.sat = null; this.standing = null; this.clip = null; this.prev = null; this.fade = 1; this.mode = 'loco';
    this.hand = { l: { w: 0, p: null }, r: { w: 0, p: null } };
    this.gestW = 0; this.gest = null; this.aimW = 0; this.gazeW = 0; this.leanW = 0; this.sitW = 0;
  }

  /** One frame. inp: { tracked (three floor point), trackedYaw, act (cleanAction), age (s since
   *  that state frame), floorY, upper (tracked SENT locals), trackedOn, intent ({p, pw, g, gw,
   *  side}, three), hold (three point of what this avatar holds, or null), objAt(name) -> three
   *  point, time }. Returns { out (forward kinematics), local, pelvis, yaw, root, mode }. */
  frame(dt, inp) {
    const sk = this.sk, act = inp.act, fy = inp.floorY, now = inp.time;
    // The action's clock: the server's t, run on locally between frames.
    if (act) {
      if (act.n !== this.n) { this.n = act.n; this.clock = act.t; }
      else {
        this.clock += dt;
        const e = act.t + (inp.age || 0) - this.clock;
        this.clock = Math.abs(e) > 0.35 ? act.t + (inp.age || 0) : this.clock + e * Math.min(1, 3 * dt);
      }
    }
    const T = this.clock, ta = act ? arriveTime(act) : 0;
    // ---- where the body stands, which way it faces
    let root, yaw;
    if (act && act.path) {
      const r = rootAt(act, T);
      root = m2t([r[0], r[1], 0], fy); yaw = yawM2T(r[2]); this.free = false;
    } else if (this.free || !this.pos) {
      root = inp.tracked.slice(); yaw = inp.trackedYaw; this.free = true;
    } else {                                         // back to the tracked place, then one-to-one
      const d = sub(inp.tracked, this.pos); d[1] = 0;
      const dist = len(d), step = Math.min(dist, 1.0 * smoothstep(0, 0.5, dist + 0.15) * dt);
      root = dist > 0.01 ? add(this.pos, scale(d, step / dist)) : inp.tracked.slice(); root[1] = fy;
      yaw = dist > 0.3 ? Math.atan2(d[0], d[2]) : inp.trackedYaw;
      if (dist < 0.05 && Math.abs(wrap(inp.trackedYaw - this.yaw)) < 0.1) this.free = true;
    }
    if (this.pos === null) this.yaw = yaw;
    this.yaw += wrap(yaw - this.yaw) * (1 - Math.exp(-dt / 0.12));
    this.pos = root;
    let bodyYaw = this.yaw;
    // Gestures on top of any place: wave, point, take (a handover offered to this avatar).
    const g = act?.g && typeof act.g === 'object' ? act.g : null;
    if (g && (!this.gest || this.gest.n !== g.n || this.gest.k !== g.k)) this.gest = { ...g, t0: now };
    if (g && this.gest && g.at) this.gest.at = g.at;
    if (this.gest) {
      const age = now - this.gest.t0, dur = this.gest.dur || 4;
      this.gestW = Math.min(smoothstep(0, 0.35, age), 1 - smoothstep(dur - 0.35, dur, age));
      if (age > dur || (!g && this.gest.k === 'take')) { this.gest = null; this.gestW = 0; }
    }
    // ---- the base layer: locomotion, or a whole captured motion placed in the room
    let base, mode = 'loco';
    const M = this.mover;
    if (M) {
      const feetNow = () => {                       // an avatar that starts in a clip has no steps yet
        if (!M.root || M.feet.some((f) => !f.pos)) { M.reset(root, this.yaw); M.yaw = this.yaw; }
        return M.feet.map((f) => f.pos.slice());
      };
      if (this.sat && !(act && act.k === 'sit' && act.o === this.sat.o)) {
        this.standing = { u: 0, feet: this.sat.feet, hip: this.sat.hip, yaw: this.sat.yaw }; this.sat = null;
      }
      if (this.standing) {
        const s = this.standing; s.u += dt;
        const fm = [(s.feet[0][0] + s.feet[1][0]) / 2, fy + M.standY, (s.feet[0][2] + s.feet[1][2]) / 2];
        const hipTo = add(fm, scale(qRot(qAxisAngle(Y, s.yaw), Z), M.hipAhead * M.sH));
        base = M.play('stand', s.u, s.feet, s.yaw, fy, { hipFrom: s.hip, hipTo }); mode = 'stand'; bodyYaw = s.yaw;
        if (s.u >= this.lib.clips.stand.dur) { this.endClip(base, s.yaw, fy); this.standing = null; this.clip = null; }
      } else if (act && act.k === 'sit' && T >= ta) {
        const f3 = norm([act.f[0], 0, -act.f[1]]), syaw = Math.atan2(f3[0], f3[2]), seat = m2t(act.p, fy);
        if (!this.clip || this.clip.n !== act.n) this.clip = { n: act.n, feet: feetNow(), yaw: syaw, seat, hip: this.hip };
        const c = this.clip;
        const dYaw = wrap(syaw - c.yaw);              // swivel: the chair turned, the feet go round with it
        if (Math.abs(dYaw) > 1e-4 || len(sub(seat, c.seat)) > 1e-4) {
          const q = qAxisAngle(Y, dYaw);
          c.feet = c.feet.map((p) => add(seat, qRot(q, sub(p, c.seat)))); c.yaw = syaw; c.seat = seat;
        }
        const hipTo = add(seat, add(scale(f3, -0.05), [0, act.seat - fy + 0.10, 0]));
        const u = T - ta;
        base = M.play('sit', u, c.feet, c.yaw, fy, { hipTo, hipFrom: c.hip }); mode = 'sit';
        this.sitW = clamp(u / this.lib.clips.sit.dur, 0, 1);
        if (u >= this.lib.clips.sit.dur) this.sat = { o: act.o, feet: c.feet, hip: hipTo, yaw: c.yaw };
        bodyYaw = c.yaw;
      } else if (act && (act.k === 'pickup' || (act.k === 'putdown' && act.floor)) && T >= ta && T < ta + this.lib.clips.pick.dur) {
        if (!this.clip || this.clip.n !== act.n) this.clip = { n: act.n, feet: feetNow(), yaw: this.yaw, hip: this.hip };
        base = M.play('pick', T - ta, this.clip.feet, this.clip.yaw, fy, { hipFrom: this.clip.hip, hipTo: this.clip.hip }); mode = 'pick'; bodyYaw = this.clip.yaw;
      } else {
        if (this.clip && this.lastClip) this.endClip(this.lastClip, this.clip.yaw, fy);
        this.clip = null; this.sitW = 0;
        if (this.gest?.k === 'point' && this.gest.at) {          // a prompted point turns the body toward it
          const at = m2t(this.gest.at);
          bodyYaw += wrap(Math.atan2(at[0] - root[0], at[2] - root[2]) - bodyYaw) * 0.75 * this.gestW;
        }
        base = M.update(dt, root, bodyYaw, now);
        this.hip = base.hip;
      }
      this.lastClip = mode !== 'loco' ? base : null;
    } else {
      base = this.gait.update(dt, root, bodyYaw, now);
      if (base.local.spineCounter) delete base.local.spineCounter;
    }
    // Cross-fade 0.3 s whenever the base layer changes kind.
    if (this.mode !== mode && this.prev) this.fade = 0;
    this.mode = mode;
    this.fade = Math.min(1, this.fade + dt / 0.3);
    if (this.fade < 1 && this.prev) base = blendPose(this.prev, base, smoothstep(0, 1, this.fade));
    this.prev = base;
    // ---- the upper body: tracked one-to-one and the captured motion, by weights
    const local = new Array(sk.J).fill(null);
    for (let j = 0; j < 22 && j < sk.J; j++) local[j] = base.local[j] || null;
    const up = inp.upper, on = !!inp.trackedOn;
    const clipArms = M ? (mode === 'loco' ? base.g : 1) : 0;
    for (const s of ['l', 'r']) {
      const a = ARM[s];
      // rest-ness: 1 when the tracked arm hangs relaxed (the captured swing shows), 0 when it gestures
      const rest = on ? 1 - smoothstep(0.45, 0.9, qAngle(qMul(qInv(RELAXED[a.s]), up[a.s] || QI()))) : 1;
      const w = clipArms * rest;
      for (const j of [a.c, a.s, a.e, a.w]) local[j] = qSlerp(up[j] || QI(), local[j] || QI(), w);
    }
    for (const j of [3, 6, 9, 12, 15]) local[j] = qMul(local[j] || QI(), up[j] || QI());
    if (act?.k === 'lean' && T >= ta) this.leanW = Math.min(1, this.leanW + dt / 0.6); else this.leanW = Math.max(0, this.leanW - dt / 0.6);
    if (this.leanW > 0) local[3] = qMul(local[3], qAxisAngle(X, 0.35 * smoothstep(0, 1, this.leanW)));
    if (this.gest?.k === 'wave' && this.gestW > 0) {
      local[17] = qSlerp(local[17], qAxisAngle(Z, -0.05), this.gestW);
      local[19] = qSlerp(local[19], qAxisAngle(Z, -1.75 + 0.4 * Math.sin(2 * Math.PI * 1.6 * now)), this.gestW);
      local[21] = qSlerp(local[21], QI(), this.gestW);
    }
    let out = poseSkeleton(sk.parents, sk.rest, local, base.pelvis, sk.out);
    // ---- object-directed targets: IK onto the real things in the room
    const want = { l: null, r: null };
    if (inp.hold) want.l = { p: inp.hold, w: 1 };
    if (act && act.k === 'pickup' && !inp.hold && act.at && mode === 'pick' && this.lib) {
      const tg = ta + this.lib.clips.pick.grasp / this.lib.fps;
      want.l = { p: inp.objAt?.(act.o) || m2t(act.at), w: smoothstep(tg - 0.55, tg - 0.05, T) };
    }
    if (act && act.k === 'open' && act.h && !act.done) want.r = { p: m2t(act.h), w: smoothstep(ta - 0.15, ta + TL.REACH_S, T) };
    if (this.gest?.k === 'take' && this.gest.at && !inp.hold) want.l = { p: inp.giving || m2t(this.gest.at), w: this.gestW };
    if (act?.k === 'lean' && act.at && this.leanW > 0) {
      const top = m2t(act.at), side = qRot(qAxisAngle(Y, bodyYaw), X), e = smoothstep(0, 1, this.leanW);
      want.l = { p: add(add(top, [0, 0.04, 0]), scale(side, 0.22)), w: e };
      want.r = { p: add(add(top, [0, 0.04, 0]), scale(side, -0.22)), w: e };
    }
    let ik = false;
    for (const s of ['l', 'r']) {
      const h = this.hand[s], w = want[s];
      h.w += ((w ? w.w : 0) - h.w) * (1 - Math.exp(-dt / 0.12));
      if (w) h.p = h.p ? lerp3(h.p, w.p, 1 - Math.exp(-dt / 0.05)) : w.p.slice();
      if (h.w > 0.01 && h.p) { armIK(local, out, sk.rows, ARM[s], h.p, h.w, bodyYaw); ik = true; }
    }
    if (ik) out = poseSkeleton(sk.parents, sk.rest, local, base.pelvis, sk.out);
    // Pointing: a prompted "point at the door", or the sender's own arm through the screen (intent).
    const pt = this.gest?.k === 'point' && this.gest.at ? { p: m2t(this.gest.at), w: this.gestW } : null;
    const ipw = inp.intent?.pw || 0;
    this.aimW += (Math.max(pt ? pt.w : 0, ipw) - this.aimW) * (1 - Math.exp(-dt / 0.15));
    const usePt = pt && pt.w >= ipw;
    const aimP = usePt ? pt.p : inp.intent?.p;
    let ik2 = false;
    if (this.aimW > 0.01 && aimP) {
      const chest = [out.p[27], out.p[28], out.p[29]], side = qRot(qAxisAngle(Y, bodyYaw), X);
      const raised = (j) => qAngle(qMul(qInv(RELAXED[j]), up[j] || QI()));
      const s = !usePt ? (inp.intent.side || (raised(16) > raised(17) ? 'l' : 'r')) : (dot(sub(aimP, chest), side) > 0.15 ? 'l' : 'r');
      if (this.hand[s].w < 0.5) { aimArm(local, out, sk.rows, ARM[s], aimP, this.aimW * (1 - this.hand[s].w)); ik2 = true; }
    }
    // Gaze: the head toward what the sender looks at on their screen (1/theta weights, sender side).
    this.gazeW += ((inp.intent?.gw || 0) - this.gazeW) * (1 - Math.exp(-dt / 0.2));
    if (inp.intent?.g) this.gazeP = inp.intent.g;
    if (this.gazeW > 0.01 && this.gazeP) { headAim(local, out, this.gazeP, this.gazeW); ik2 = true; }
    if (ik2) out = poseSkeleton(sk.parents, sk.rest, local, base.pelvis, sk.out);
    sk.out = out;
    return { out, local, pelvis: base.pelvis, yaw: bodyYaw, root, mode };
  }

  endClip(pose, yaw, fy) {
    // Walking goes on from the clip's feet, its root under where the clip left the hips.
    const feet = pose.feet || this.mover.feet.map((f) => f.pos);
    const hip = pose.hip || [(feet[0][0] + feet[1][0]) / 2, fy, (feet[0][2] + feet[1][2]) / 2];
    this.mover.takeFeet(feet, [hip[0], fy, hip[2]], yaw);
  }
}

const gq = (out, j) => [out.q[4 * j], out.q[4 * j + 1], out.q[4 * j + 2], out.q[4 * j + 3]];
const gp = (out, j) => [out.p[3 * j], out.p[3 * j + 1], out.p[3 * j + 2]];

/** Two-bone IK of one arm: the wrist onto T (world), the elbow down, out and back, with weight w
 *  over what `local` has (the weighted interpolation of the one-to-one arm and the reaching one). */
export function armIK(local, out, rows, a, T, w, yaw) {
  const S = gp(out, a.s), Gc = gq(out, a.c);
  const l1 = len(sub(rows[a.e], rows[a.s])), l2 = len(sub(rows[a.w], rows[a.e]));
  const D = sub(T, S), d = clamp(len(D), 0.08, 0.995 * (l1 + l2)), Dn = norm(D);
  const cosA = clamp((l1 * l1 + d * d - l2 * l2) / (2 * l1 * d), -1, 1);
  const side = qRot(qAxisAngle(Y, yaw), [a.side, 0, 0]), back = qRot(qAxisAngle(Y, yaw), [0, 0, -1]);
  const pole = norm(add(add([0, -1, 0], scale(side, 0.45)), scale(back, 0.35)));
  let pp = sub(pole, scale(Dn, dot(pole, Dn)));
  pp = len(pp) > 1e-4 ? norm(pp) : norm(sub(side, scale(Dn, dot(side, Dn))));
  const upper = add(scale(Dn, cosA), scale(pp, Math.sqrt(1 - cosA * cosA)));
  const E = add(S, scale(upper, l1)), W = add(S, scale(Dn, d));
  const Gs = qFromTo(norm(sub(rows[a.e], rows[a.s])), upper);
  const fr = qRot(Gs, norm(sub(rows[a.w], rows[a.e])));
  const Ge = qMul(qFromTo(fr, norm(sub(W, E))), Gs);
  local[a.s] = qSlerp(local[a.s] || QI(), qMul(qInv(Gc), Gs), w);
  local[a.e] = qSlerp(local[a.e] || QI(), qMul(qInv(Gs), Ge), w);
  local[a.w] = qSlerp(local[a.w] || QI(), QI(), w);
}

/** The arm pointing at P: the upper arm swung onto the line to it, the elbow and wrist straight. */
export function aimArm(local, out, rows, a, P, w) {
  const G = qFromTo(norm(sub(rows[a.e], rows[a.s])), norm(sub(P, gp(out, a.s))));
  local[a.s] = qSlerp(local[a.s] || QI(), qMul(qInv(gq(out, a.c)), G), w);
  local[a.e] = qSlerp(local[a.e] || QI(), QI(), w);
  local[a.w] = qSlerp(local[a.w] || QI(), QI(), w);
}

/** The head (and a little of the neck) turned toward P, at most ~70 degrees, weight w. */
export function headAim(local, out, P, w) {
  const H = gp(out, 15), G15 = gq(out, 15), G12 = gq(out, 12);
  let R = qFromTo(norm(qRot(G15, Z)), norm(sub(P, H)));
  const ang = qAngle(R);
  if (ang > 1.2) R = qPow(R, 1.2 / ang);
  const Rn = qPow(R, 0.35 * w), Rh = qPow(R, 0.65 * w);
  local[12] = qMul(local[12] || QI(), qMul(qMul(qInv(G12), Rn), G12));
  const G15b = qMul(Rn, G15);
  local[15] = qMul(local[15] || QI(), qMul(qMul(qInv(G15b), Rh), G15b));
}

export { SENT };
