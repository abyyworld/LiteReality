// Avatar actions on the receiver: AvatarPilot-style weighted interpolation between one-to-one
// tracking and semantic targets in this room (Wang, Ofek, Kim, Panda, Won, Gonzalez Franco,
// "AvatarPilot: Decoupling One-to-One Motions from their Semantics with Weighted Interpolations",
// ISMAR 2024 Adjunct). See doc/avatar_actions.md.
//
// The server resolves an action ("sit on Chair1", "go to the door", "point at the door") into
// MuJoCo-frame targets and puts it in every state frame; each browser runs this same code on it,
// so everyone sees the same thing. Per body, a `Pilot` decides where the avatar's feet go (its
// own place = the tracked one, or the action's place, walked to with the gait), and weights
// w in [0, 1] that blend the tracked pose with the semantic pose: sitting (hips on the seat,
// knees bent, feet on the floor, by leg IK), leaning on a desk, pointing at an object (the arm
// aimed at the real thing), waving. Arms stay one-to-one unless an action needs them.

import { add, sub, scale, norm, len, lerp3, smoothstep, qAxisAngle, qMul, qRot, qInv, qFromTo, qSlerp, QI } from './body.js';

const X = [1, 0, 0], Y = [0, 1, 0], Z = [0, 0, 1];
const WALK = 1.1;              // m/s toward an action's place
const SIT_S = 1.1, LEAN_S = 0.6, GESTURE_IN = 0.35;
const yawOf = (d) => Math.atan2(d[0], d[2]);                  // three body yaw facing dir d (body faces +Z)
const wrap = (a) => a - 2 * Math.PI * Math.floor((a + Math.PI) / (2 * Math.PI));

/** A server action (MuJoCo frame, Z up) -> three frame (Y up). */
export function actionToThree(a) {
  if (!a || typeof a !== 'object' || typeof a.k !== 'string') return null;
  const g = a.g && typeof a.g === 'object' ? actionToThree(a.g) : null;
  const v = (p) => (Array.isArray(p) && p.length >= 3 && p.every(Number.isFinite) ? [p[0], p[2], -p[1]] : null);
  const out = { k: a.k, n: a.n, o: String(a.o || ''), dur: Number.isFinite(a.dur) ? a.dur : 0 };
  out.p = v(a.p); out.at = v(a.at);
  out.f = Array.isArray(a.f) && a.f.length >= 2 ? norm([a.f[0], 0, -a.f[1]]) : null;
  out.seat = Number.isFinite(a.seat) ? a.seat : null;
  out.g = g && (g.k === 'wave' || g.k === 'point') ? g : null;
  if ((a.k === 'sit' && (!out.p || !out.f || out.seat === null)) || ((a.k === 'goto' || a.k === 'lean') && (!out.p || !out.f))
      || (a.k === 'point' && !out.at)) return null;
  return out;
}

export class Pilot {
  constructor() { this.pos = null; this.yaw = 0; this.sitW = 0; this.leanW = 0; this.gestW = 0; this.act = null; this.gest = null; this.free = true; }

  /** dt s; tracked = the avatar's own floor point (three) and body yaw; act = actionToThree(...) or null.
   *  Returns where the gait should stand the body and which way it faces. */
  update(dt, tracked, trackedYaw, act, now) {
    const ga = act?.g || (act?.k === 'wave' || act?.k === 'point' ? act : null);   // gestures: no change of place
    if (ga && (!this.gest || this.gest.n !== ga.n)) this.gest = { ...ga, t0: now };
    if (this.gest) {
      const age = now - this.gest.t0, dur = this.gest.dur || 4;
      this.gestW = Math.min(smoothstep(0, GESTURE_IN, age), 1 - smoothstep(dur - GESTURE_IN, dur, age));
      if (age > dur) { this.gest = null; this.gestW = 0; }
    }
    const placed = act && (act.k === 'sit' || act.k === 'goto' || act.k === 'lean') ? act : null;
    if (!this.pos) { this.pos = tracked.slice(); this.yaw = trackedYaw; }
    // Changing place while seated / leaning: get up first, where we are.
    const same = placed && this.act && placed.k === this.act.k && placed.o === this.act.o;
    if (!same && (this.sitW > 0 || this.leanW > 0)) {
      this.sitW = Math.max(0, this.sitW - dt / SIT_S); this.leanW = Math.max(0, this.leanW - dt / LEAN_S);
      return this.out(tracked);
    }
    this.act = placed;
    let goal, goalYaw;
    if (placed) {
      goalYaw = yawOf(placed.f);
      goal = placed.k === 'sit' ? add([placed.p[0], tracked[1], placed.p[2]], scale(placed.f, 0.32))   // feet just in front of the seat
                                : [placed.p[0], tracked[1], placed.p[2]];
      this.free = false;
    } else { goal = tracked; goalYaw = trackedYaw; }
    const d = sub(goal, this.pos); d[1] = 0;
    const dist = len(d);
    if (!placed && this.free) { this.pos = tracked.slice(); this.yaw = trackedYaw; return this.out(tracked); }
    if (dist > 0.01) {
      const step = Math.min(dist, WALK * smoothstep(0, 0.5, dist + 0.15) * dt);
      this.pos = add(this.pos, scale(d, step / dist));
    }
    this.pos[1] = tracked[1];
    const wantYaw = dist > 0.35 ? yawOf(d) : goalYaw;
    this.yaw += wrap(wantYaw - this.yaw) * (1 - Math.exp(-dt / 0.18));
    const arrived = dist < 0.04 && Math.abs(wrap(goalYaw - this.yaw)) < 0.15;
    if (placed?.k === 'sit' && arrived) this.sitW = Math.min(1, this.sitW + dt / SIT_S);
    if (placed?.k === 'lean' && arrived) this.leanW = Math.min(1, this.leanW + dt / LEAN_S);
    if (!placed && dist < 0.05 && Math.abs(wrap(trackedYaw - this.yaw)) < 0.1) this.free = true;   // back: one-to-one again
    return this.out(tracked);
  }

  out() {
    let yaw = this.yaw;
    const g = this.gest;
    if (g?.k === 'point' && g.at && this.sitW === 0 && this.leanW === 0) {   // turn toward what is pointed at
      const want = yawOf([g.at[0] - this.pos[0], 0, g.at[2] - this.pos[2]]);
      yaw += wrap(want - yaw) * 0.75 * this.gestW;
    }
    return { root: this.pos.slice(), yaw };
  }

  /** The legs and pelvis while sitting down / seated (weight `sitW`), over the gait's frame `g`. */
  seat(gait, g, yaw) {
    const a = this.act;
    const e = smoothstep(0, 1, this.sitW);
    if (e <= 0 || !a || a.k !== 'sit') return g;
    const fwd = qRot(qAxisAngle(Y, yaw), Z), side = qRot(qAxisAngle(Y, yaw), X);
    const J0 = gait.J0, floor = this.pos[1];
    const pelvisOverHip = J0[0][1] - J0[1][1];
    // Hips 9 cm over the seat's top, a little behind its middle (people sit back in a chair).
    const seated = [a.p[0] - fwd[0] * 0.06, a.seat + 0.09 + pelvisOverHip, a.p[2] - fwd[2] * 0.06];
    // Sitting down: the hips go back and down along an arc, the chest leans forward on the way.
    const pelvis = lerp3(g.pelvis, seated, e);
    const Gp = qAxisAngle(Y, yaw);
    const local = { ...g.local, 0: Gp };
    for (const i of [0, 1]) {
      const sgn = i === 0 ? 1 : -1;
      const sitA = [seated[0] + fwd[0] * 0.40 + side[0] * sgn * gait.hipHalf * 1.25, floor + gait.ankleH,
                    seated[2] + fwd[2] * 0.40 + side[2] * sgn * gait.hipHalf * 1.25];
      const A = lerp3(gait.ankleTarget(i, yaw, fwd), sitA, e);
      const Gfoot = qAxisAngle(Y, yaw - sgn * -0.12);
      gait.legIK(local, pelvis, Gp, yaw, fwd, i, A, Gfoot, 0.6 * e);
    }
    local.spineCounter = QI();
    return { ...g, pelvis, local, lean: 0.5 * Math.sin(Math.PI * e) };   // the chest forward while sitting down, upright once seated
  }

  /** Upper-body overrides that need no forward pass: the chest leaning (sitting down, leaning on
   *  a desk) and the wave. `local` is the assembled joints array; `lean` the seat's chest lean. */
  pose(local, t, lean = 0) {
    const pitch = lean + 0.35 * smoothstep(0, 1, this.leanW);
    if (pitch) local[3] = qMul(local[3] || QI(), qAxisAngle(X, pitch));
    const g = this.gest, w = this.gestW;
    if (g?.k === 'wave' && w > 0) {
      local[17] = qSlerp(local[17] || QI(), qAxisAngle(Z, -0.05), w);
      local[19] = qSlerp(local[19] || QI(), qAxisAngle(Z, -1.75 + 0.4 * Math.sin(2 * Math.PI * 1.6 * t)), w);
      local[21] = qSlerp(local[21] || QI(), QI(), w);
    }
  }

  /** True when an arm must be aimed at a real thing (needs a first forward pass). */
  aiming() {
    return (this.leanW > 0 && this.act?.k === 'lean' && !!this.act.at) || (this.gest?.k === 'point' && this.gestW > 0 && !!this.gest.at);
  }

  /** Aim the arms at the real object: a weighted interpolation between the tracked arm and the arm
   *  pointing at (or resting its hand on) the target. `out` is the first forward pass (poseSkeleton:
   *  out.q global x,y,z,w, out.p positions), `rows` the rest joints. */
  aim(local, out, rows, yaw) {
    const gq = (j) => [out.q[4 * j], out.q[4 * j + 1], out.q[4 * j + 2], out.q[4 * j + 3]];
    const gp = (j) => [out.p[3 * j], out.p[3 * j + 1], out.p[3 * j + 2]];
    const one = (s, el, wr, c, T, w) => {
      const G = qFromTo(norm(sub(rows[el], rows[s])), norm(sub(T, gp(s))));
      local[s] = qSlerp(local[s] || QI(), qMul(qInv(gq(c)), G), w);
      local[el] = qSlerp(local[el] || QI(), QI(), w);
      local[wr] = qSlerp(local[wr] || QI(), QI(), w);
    };
    const side = qRot(qAxisAngle(Y, yaw), X);              // the body's left
    if (this.leanW > 0 && this.act?.k === 'lean') {
      const e = smoothstep(0, 1, this.leanW);
      const top = [this.act.at[0], this.act.at[1] + 0.04, this.act.at[2]];
      one(16, 18, 20, 13, add(top, scale(side, 0.22)), e);
      one(17, 19, 21, 14, add(top, scale(side, -0.22)), e);
      return;
    }
    const g = this.gest, chest = gp(9);
    const left = (g.at[0] - chest[0]) * side[0] + (g.at[2] - chest[2]) * side[2] > 0.15;
    if (left) one(16, 18, 20, 13, g.at, this.gestW); else one(17, 19, 21, 14, g.at, this.gestW);
  }
}
