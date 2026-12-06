"""TRACKING TEACHER (Training Plan, Phase 2): PPO on the GPU solver (fs_gpu), following recorded clips.

FUNCTION OVER FORM: the clip is the task (how fast to go, which way, how fast to turn) and a style hint; the body
may leave the clip's path and pose to do the task. Every environment starts at a random frame of a clip from a
training set (clip_sets.py: moving clips from cruising speed, snaps cut), in that frame's pose (moved into the
clinical joint ranges) and velocity, on the reference model. Each decision (30 Hz = 2 physics steps) the policy
sets RESIDUALS on the clip's next joint targets plus 6 muscle-stiffness groups.

CHARACTER FRAME: commands, observations and the task are in the game soldier's own forward (the entity's yaw, recorded
as ghost.yaw), never a body part's: in game that is the character's heading and velocity at take-over.

REWARD: TASK 0.55 = body (centre of mass) velocity vs the character's velocity, in the world (direction counts)
(0.15 tight + 0.15 scaled to the clip's speed, so a run far too slow still has a gradient) + facing: his chest's
yaw vs the clip's (0.10) + pelvis height and uprightness (0.15); STYLE 0.45 = joint angles (0.20), body shape and
hands / feet relative to the pelvis (0.20), joint speeds (0.05). Nothing compares world positions: drifting off the
clip's path costs nothing.
INPUTS also: his facing vs the character's and the clip's, foot ground forces (body weights), his last action. The episode ends only on a FALL: pelvis 0.3 m or head 0.35 m below the clip's, or any
part but the feet on the ground.

  python fs_teacher.py --set stand_unarmed            train (run folder track_stand_unarmed/)
  python fs_teacher.py --set stand_unarmed --resume   continue from track_<set>/latest.pt
  python fs_teacher.py --eval track_stand_unarmed/latest.pt     per-clip success, 4 take-over points x 2 frictions

SUCCESS (the protocol's number): no fall from the take-over to the clip's end, average velocity within 15 % of
the clip's (at least 0.15 m/s of slack) and average turn rate within 20 % (at least 0.1 rad/s), deterministic
actions; each clip (but NOT_TESTED: turn) taken over at its first frame and 3 fixed random points, at friction 0.6 and 1.0.
SAMPLING: clips are drawn by w x (1 + fall rate + eval miss), so the failing ones get practised and none is forgotten. Printed every --eval_every iterations and in progress.csv.
Control files in the run folder: PAUSE (hold after this iteration; train.ps1 pause / the lab tools), STOP.
"""
import os
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
import argparse
import csv
import json
import time
import numpy as np
import torch
import torch.nn as nn

import clip_sets
import fs_gpu
import fs_joints as fj
import fs_ref as fs
import fs_track as ft

HERE = os.path.dirname(os.path.abspath(__file__))
H = 1 / 60
SUB = 2                  # physics steps per decision (30 Hz decisions, as in game)
LOOK = 10                # frames ahead for the second reference
FALL_PELVIS = 0.30       # m below the clip's pelvis: fallen
FALL_HEAD = 0.35         # m below the clip's head: fallen
CONTACT_N = 5.0          # N of ground force on any part but the feet: fallen
CMD_SMOOTH = 31          # frames: the clip's cruising velocity / turn rate is averaged over this (0.5 s)
NOT_TESTED = ('turn',)
# the eval's per-clip SCORES (0..1, means over the time he stays up): the reward's categories
SCORES = ('speed', 'facing', 'balance', 'joints', 'shape', 'joint_vel')
# + POSITION DRIFT: his pelvis vs the clip's, each from where the take-over put it (horizontal, metres) - the
# integral of the velocity error, so a little slow or a little sideways every step adds up
DRIFT_K = 2.0       # s_position = exp(-DRIFT_K drift^2): 0.25 m -> 0.88, 0.5 m -> 0.61, 1 m -> 0.14
EVAL_COLS = (['it', 'clip', 'success', 'held_s', 'clip_s', 'speed', 'clip_speed', 'fell', 'fell_touch', 'turn_err']
             + [f's_{k}' for k in SCORES] + ['drift_end', 'drift_mean', 's_position'])   # trained on, not in the success test (the game's turn-on-the-spot: no take-over task)
SPEED_TOL, SPEED_MIN = 0.15, 0.15    # success: average velocity within 15 % of the clip's, at least 0.15 m/s
YAW_TOL, YAW_MIN = 0.20, 0.10        # success: average turn rate within 20 %, at least 0.1 rad/s
RES_BALL = ft.RES_BALL
RES_HINGE = ft.RES_HINGE
TONE = ft.TONE
DEV = torch.device('cuda:0')
# STANDING STARTS (--starts walk_fwd --start_p 0.25): these clips keep their start from standing (frame 0). Spawns
# stay HOT (a random frame from cruising speed on) except a START_P share, which spawns at frame 0 (standing) and
# must start walking. Other clips as before.
STARTS = ()
START_P = 0.25
# EXTRA TURNS (--turn_p, --turn_max): a share of episodes gets a turn rate added to the character (rad/s, uniform
# +-TURN_MAX, re-drawn on average every TURN_HOLD s): his commanded heading turns while the clip's pose plays, so
# turning while walking / standing is learnt from the physics, without turn recordings. Style targets are joint
# angles and the body relative to the pelvis, so they hold in the turned frame.
TURN_P = 0.0
TURN_MAX = 1.0
TURN_HOLD = 3.0
# CURRICULUM (--curriculum, Obsidian: Training Plan): TRACK the clips (the reward above) until success plateaus ->
# FUNCTION: the clip only cues how to move. Reward = staying up (the most) + his centre of mass near where the commands
# put the character (the commanded velocity, turned by the turn, integrated from the take-over) + facing within a wide
# band + no jitter (action changes). Nothing pose-related. Success = never fell and ends within DRIFT_TOL of that path.
# Passes its gate (plateau + 100 % upright on a big eval + success) -> TURNS: a TURN_P share of episodes follows a
# steady radius (turn rate = the clip's speed / radius), from TURN_R_MAX; tightened as each radius is mastered, wider
# radii (and straight walking) always mixed in.
REWARD = 'track'
TURN_R = 0.0            # > 0: steady-radius turns, curvature uniform in [1 / TURN_R_MAX, 1 / TURN_R]
TURN_R_MAX = 20.0
DRIFT_TOL = 0.5         # m: function success = up to the end and this close to the commanded path
FACE_FREE = 0.6         # rad (~35 deg): facing anywhere within this of the clip's, no cost
DRIFT_KF = 2.0          # distance kernels: tight (0.5 m -> 0.61) ...
DRIFT_KW = 0.3          # ... and wide (1 m -> 0.74, 2 m -> 0.30): exp(-2 d^2) alone is flat past ~1 m, no pull back
JIT_K = 5.0
W_ALIVE, W_DIST, W_FACE, W_JIT = 0.4, 0.35, 0.1, 0.15
# PAST THE CLIP'S END (function / turn stages: the pose is only a cue): an episode runs EP_LEN s from the take-over.
# A cyclic clip LOOPS (its cue jumps back to the frame whose pose best matches the end, the heading carried on); any
# other (stops, going down / up, the speed ramp) HOLDS its last frame: he stands on a zero command.
EP_LEN = 12.0
# CORRECTED VELOCITY COMMAND (function / turn stages): the net's velocity input is the commanded velocity + a
# correction toward where the commands put the character: K_CORR x (that position - his centre of mass), faded to 0
# within ~CORR_D0, low-passed (CORR_TAU) and the total capped at the set's top clip speed. No new input: the game
# makes the same sum from the soldier's character position, so the net steers back to it instead of drifting.
K_CORR = 2.0            # 1/s: 1 m off -> 2 m/s back (no-retrain A/B on the 12 s eval: K 0 52 %, 1 79 %, 2 88 %)
CORR_D0 = 0.1           # m: soft dead zone (corr x d^2 / (d^2 + d0^2))
CORR_TAU = 0.3          # s: low-pass
V_CAP_SCALE = 1.2       # the total is capped at this x the fastest clip's mean speed (20 % over: room to catch up)
CORR_ON = None          # None: the correction is on in the function / turn stages; True / False: forced (students, tests)


def corr_on():
    return REWARD == 'func' if CORR_ON is None else CORR_ON


# RUN SETTINGS: everything that changes what the net sees or how it is scored. Saved in the checkpoint's 'cur'; a change
# (on --resume, or live through tune.json in the run folder, read at every eval) resets the stage's best and plateau
# history, so the new numbers are never compared with the old.
TUNABLE = ('K_CORR', 'V_CAP_SCALE', 'CORR_D0', 'CORR_TAU', 'DRIFT_TOL', 'FACE_FREE', 'DRIFT_KF', 'DRIFT_KW', 'JIT_K',
           'W_ALIVE', 'W_DIST', 'W_FACE', 'W_JIT')


def settings():
    return {k: float(globals()[k]) for k in TUNABLE}


def apply_settings(d):
    for k, v in d.items():
        if k in TUNABLE:
            globals()[k] = float(v)
NO_LOOP = ('stop', 'crouch_down', 'stand_up', 'walk_crouch', 'crouchwalk', 'accel', 'turn')
NO_TURN = ('stop',)          # never turned: a stop ends standing (and idle has no speed to turn with)
TURN_MIN_V = 0.2             # m/s: a clip slower than this is not turned


def clip_loops(name):
    return not any(k in name.split('__')[0] for k in NO_LOOP)


def clip_turns(name, speed):
    return speed >= TURN_MIN_V and not any(k in name.split('__')[0] for k in NO_TURN)


def yaw_rows_t(yaw):
    fx, fz = torch.sin(yaw), torch.cos(yaw)
    z, o = torch.zeros_like(fx), torch.ones_like(fx)
    return torch.stack([torch.stack([fz, z, -fx], -1), torch.stack([z, o, z], -1), torch.stack([fx, z, fz], -1)], -2)


# -- quaternions (w, x, y, z), batched over leading dims -------------------------------------------
def qmul(a, b):
    w1, x1, y1, z1 = a.unbind(-1)
    w2, x2, y2, z2 = b.unbind(-1)
    return torch.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


def qlog(q):
    q = torch.where(q[..., :1] < 0, -q, q)
    s = q[..., 1:].norm(dim=-1, keepdim=True)
    k = torch.where(s < 1e-8, torch.full_like(s, 2.0), 2 * torch.atan2(s, q[..., :1]) / s.clamp_min(1e-12))
    return q[..., 1:] * k


def qexp(rv):
    th = rv.norm(dim=-1, keepdim=True)
    k = torch.where(th < 1e-8, torch.full_like(th, 0.5), torch.sin(th / 2) / th.clamp_min(1e-12))
    return torch.cat([torch.cos(th / 2), rv * k], -1)


def qangle(a, b):
    return 2 * torch.acos((a * b).sum(-1).abs().clamp(max=1.0))


def mv(M, v):
    return (M @ v.unsqueeze(-1)).squeeze(-1)


def facing(R_link, f_loc):
    """heading frame rows (right, up, forward) from a link rotation (.., 3, 3) and his forward in that link"""
    f = mv(R_link, f_loc.expand(R_link.shape[:-1]))
    fx, fz = f[..., 0], f[..., 2]
    n = torch.sqrt(fx * fx + fz * fz).clamp_min(1e-6)
    fx, fz = fx / n, fz / n
    z = torch.zeros_like(fx)
    o = torch.ones_like(fx)
    return torch.stack([torch.stack([fz, z, -fx], -1), torch.stack([z, o, z], -1), torch.stack([fx, z, fz], -1)], -2)


def wrap(a):
    return torch.remainder(a + np.pi, 2 * np.pi) - np.pi


def yaw_rows(yaw):
    """heading frame rows (right, up, forward) for world yaws (n,) (atan2(x, z) convention), numpy"""
    Hr = np.zeros((len(yaw), 3, 3))
    fx, fz = np.sin(yaw), np.cos(yaw)
    Hr[:, 0, 0], Hr[:, 0, 2] = fz, -fx
    Hr[:, 1, 1] = 1.0
    Hr[:, 2, 0], Hr[:, 2, 2] = fx, fz
    return Hr


def frozen_ends(c, tol=1e-5):
    """(first moving frame, end of the moving frames) of clip c: leading / trailing runs of identical frames dropped"""
    X = np.concatenate([np.asarray(c.jq[i]).reshape(c.n, -1) for i in range(1, len(c.jq))]
                       + [np.asarray(c.root_p), np.asarray(c.root_q)], 1)
    moving = np.abs(np.diff(X, axis=0)).max(1) >= tol
    if not moving.any():
        return 0, c.n
    a = int(np.argmax(moving))
    b = c.n - int(np.argmax(moving[::-1]))
    return a, b


# -- the reference: every clip of the set, frames concatenated -------------------------------------
class Reference:
    def __init__(self, names, links):
        self.names = names
        nm = [l.name for l in links]
        self.balls = [i for i, l in enumerate(links) if l.jtype == 'ball']
        self.hinges = [i for i, l in enumerate(links) if l.jtype == 'rev']
        self.chest = nm.index(ft.FACE_LINK)
        self.ee = [nm.index(n) for n in ('footL', 'footR', 'handL', 'handR')]
        com = np.array([l.com for l in links])
        cols = {k: [] for k in ('Qb', 'Wb', 'Ah', 'Vh', 'rq', 'rp', 'rv', 'rw', 'C', 'P', 'R0', 'Rc',
                                'Cv', 'G', 'gyaw', 'cyaw', 'Gvg', 'yawr', 'upg', 'rvg', 'Lg', 'Lr', 'st')}
        mass = np.array([l.mass for l in links], float)
        f_loc = np.asarray(ft.face_loc(links), float)
        sm = lambda x: np.stack([np.convolve(np.pad(x[:, k], CMD_SMOOTH // 2, mode='edge'), np.ones(CMD_SMOOTH) / CMD_SMOOTH, 'valid')
                                 for k in range(x.shape[1])], 1)
        self.off, self.len, self.start = [], [], []
        self.clamped = {}
        joints = fj.compute(links)
        n0 = 0
        for name in names:
            c = ft.Clip(name, clamp=joints)                 # poses moved into the clinical ranges
            self.clamped[name] = c.clamped
            s0 = clip_sets.start_frame(name, c.root_p, c.root_q)     # moving clips: from cruising speed; after snaps
            self.hot = getattr(self, 'hot', [])
            if name.split('__')[0] in STARTS:
                self.hot.append(s0)          # spawns from cruising speed start here; frame 0 = standing
                s0 = 0
            else:
                self.hot.append(0)
            # FROZEN frames (the recorder holding a pose, bit-identical) cut from the start and the end
            fz, e0 = frozen_ends(c)
            s0 = max(s0, fz)
            n = e0 - s0
            self.start.append(s0)
            self.off.append(n0)
            self.len.append(n)
            n0 += n
            cols['Qb'].append(np.stack([c.jq[i][s0:e0] for i in self.balls], 1))
            cols['Wb'].append(np.stack([c.jv[i][s0:e0] for i in self.balls], 1))
            cols['Ah'].append(np.stack([c.jq[i][s0:e0] for i in self.hinges], 1))
            cols['Vh'].append(np.stack([c.jv[i][s0:e0] for i in self.hinges], 1))
            cols['rq'].append(c.root_q[s0:e0])
            cols['rp'].append(c.root_p[s0:e0])
            cols['rv'].append(c.root_v[s0:e0])
            cols['rw'].append(c.root_w[s0:e0])
            cols['st'].append(np.asarray(c.stance[s0:e0], float))     # the game's stance: 1 crouched, 0 standing
            C = np.zeros((n, len(links), 3))
            Pk = np.zeros((n, len(links), 3))
            R0 = np.zeros((n, 3, 3))
            Rc = np.zeros((n, 3, 3))
            for k in range(n):
                R, P = c.fk(s0 + k)
                R = np.array(R)
                P = np.array(P)
                C[k] = P + np.einsum('kij,kj->ki', R, com)
                Pk[k] = P
                R0[k] = R[0]
                Rc[k] = R[self.chest]
            cols['C'].append(C)
            cols['P'].append(Pk)
            cols['R0'].append(R0)
            cols['Rc'].append(Rc)
            # TASK signals in the CHARACTER frame G (the game soldier's own forward, not a body part): his velocity
            # and turn rate (the commands, averaged over CMD_SMOOTH), the clip's pelvis up / velocity, its body
            # relative to the pelvis. Style (Lr) stays in the clip's own facing frame: being turned is judged once,
            # by the facing term, not again by every body part.
            if c.ghost_yaw is None:
                raise ValueError(f'{name}: recorded before the character columns (ghost.px / pz / yaw): re-record it '
                                 f'(python jitterlab.py mocap --only stand)')
            cm = (C * mass[None, :, None]).sum(1) / mass.sum()
            cv = np.gradient(cm, axis=0) * 60.0 if n > 1 else np.zeros_like(cm)
            cv = sm(cv)
            fw = np.einsum('kij,j->ki', Rc, f_loc)
            cyaw = np.unwrap(np.arctan2(fw[:, 0], fw[:, 2]))           # his chest's facing (world yaw)
            gyaw = np.unwrap(c.ghost_yaw[s0:e0])                         # the character's forward (world yaw)
            G = yaw_rows(gyaw)
            gv = np.zeros((n, 3))
            if n > 1:
                gv[:, [0, 2]] = np.gradient(c.ghost_p[s0:e0], axis=0) * 60.0
            gv = sm(gv)
            yr = sm((np.gradient(gyaw) * 60.0)[:, None])[:, 0] if n > 1 else np.zeros(n)
            Hr = yaw_rows(cyaw)
            cols['Cv'].append(cv)
            cols['G'].append(G)
            cols['gyaw'].append(gyaw)
            cols['cyaw'].append(cyaw)
            cols['Gvg'].append(np.einsum('kij,kj->ki', G, gv))
            cols['yawr'].append(yr)
            cols['upg'].append(np.einsum('kij,kj->ki', G, R0[:, :, 1]))
            cols['rvg'].append(np.einsum('kij,kj->ki', G, c.root_v[s0:e0]))
            cols['Lg'].append(np.einsum('kij,knj->kni', G, C - Pk[:, :1]))
            cols['Lr'].append(np.einsum('kij,knj->kni', Hr, C - Pk[:, :1]))
        for k, v in cols.items():
            setattr(self, k, torch.tensor(np.concatenate(v), dtype=torch.float32, device=DEV))
        self.off = torch.tensor(self.off, device=DEV)
        self.hot = torch.tensor(self.hot, device=DEV)
        self.mass = torch.tensor(mass, dtype=torch.float32, device=DEV)
        nm = [l.name for l in links]
        self.head = nm.index('head')
        self.feet = [nm.index('footL'), nm.index('footR')]
        self.len = torch.tensor(self.len, device=DEV)
        self.frames = n0


# -- N soldiers tracking on the GPU ------------------------------------------------------------------
class TrackEnv:
    def __init__(self, ref, links, skin, N, weights, mu=(1.0, 1.0), seed=0):
        self.ref = ref
        self.N = N
        self.gs = fs_gpu.GpuSim(links, N, skin=skin)
        self.g = torch.Generator(device=DEV)
        self.g.manual_seed(seed)
        self.balls = torch.tensor(ref.balls, device=DEV)
        self.hinges = torch.tensor(ref.hinges, device=DEV)
        self.nb, self.nh = len(ref.balls), len(ref.hinges)
        self.ndof = 3 * self.nb + self.nh
        self.n_act = self.ndof + len(ft.GROUPS)
        nm = [l.name for l in links]
        grp = np.zeros(len(links), np.int64)
        for gi, (g, mem) in enumerate(ft.GROUPS.items()):
            for m in mem:
                grp[nm.index(m)] = gi
        self.group = torch.tensor(grp, device=DEV)
        self.kmax = torch.tensor([ft.key(l.name, ft.KMAX) if l.jtype != 'free' else 0 for l in links], dtype=torch.float32, device=DEV)
        self.gs.tmax[:] = torch.tensor([ft.key(l.name, ft.TMAX) if l.jtype != 'free' else 0 for l in links], dtype=torch.float32, device=DEV)
        self.com = torch.tensor(np.array([l.com for l in links]), dtype=torch.float32, device=DEV)
        self.f_loc = torch.tensor(ft.face_loc(links), dtype=torch.float32, device=DEV)
        self.weights = torch.tensor(weights, dtype=torch.float32, device=DEV)
        self.mu = mu
        self.cid = torch.zeros(N, dtype=torch.long, device=DEV)
        self.f = torch.zeros(N, dtype=torch.long, device=DEV)
        self.t = torch.zeros(N, dtype=torch.long, device=DEV)
        self.start_f = None          # eval: each env's fixed start frame (None: random frame, training)
        nonfoot = torch.ones(len(links), dtype=torch.bool, device=DEV)
        nonfoot[ref.feet] = False
        self.nonfoot = nonfoot
        self.cm_prev = torch.zeros(N, 3, device=DEV)     # centre of mass / heading at the last decision
        self.yaw_prev = torch.zeros(N, device=DEV)
        self.vcom = torch.zeros(N, 3, device=DEV)        # body velocity (world) and turn rate over the last decision
        self.wyaw = torch.zeros(N, device=DEV)
        self.prev_a = torch.zeros(N, self.n_act, device=DEV)   # the last decision's action (an input)
        self.xyaw = torch.zeros(N, device=DEV)           # extra turn: heading added to the character's (rad)
        self.xw = torch.zeros(N, device=DEV)             # ... and its rate (rad/s)
        self.turn_p = TURN_P
        self.pdes = torch.zeros(N, 3, device=DEV)        # where the commands put him (centre of mass, world)
        self.drift = torch.zeros(N, device=DEV)          # his centre of mass vs that, horizontal (m)
        self.da2 = torch.zeros(N, device=DEV)            # mean squared action change this decision (jitter)
        self.vcorr = torch.zeros(N, 3, device=DEV)       # the velocity command's correction (world, low-passed)
        vc = []                                          # each clip's mean horizontal speed (steady-radius turn rates)
        for i in range(len(ref.names)):
            o0, L, h0 = int(ref.off[i]), int(ref.len[i]), int(ref.hot[i])
            vc.append(float(ref.Gvg[o0 + h0:o0 + L][:, [0, 2]].norm(dim=-1).mean()))
        self.vclip = torch.tensor(vc, device=DEV)
        self.turnable = torch.tensor([clip_turns(n, v) for n, v in zip(ref.names, vc)], device=DEV)
        # loops: the last usable frame (LOOK ahead still inside the clip) jumps back to the frame (at least 1 s before)
        # whose pose is closest to it
        le, lt, lp = [], [], []
        for i, n in enumerate(ref.names):
            o0, L, h0 = int(ref.off[i]), int(ref.len[i]), int(ref.hot[i])
            end_f = L - LOOK - 2 * SUB - 1
            cand = np.arange(h0, max(h0 + 1, end_f - int(1.0 / H)))
            ok = clip_loops(n) and len(cand) > 1
            if ok:
                ge, gc = o0 + end_f, torch.tensor(o0 + cand, device=DEV)
                d = (qangle(ref.Qb[gc], ref.Qb[ge].expand(len(cand), -1, -1)) ** 2).sum(1) + ((ref.Ah[gc] - ref.Ah[ge]) ** 2).sum(1)
                to = int(cand[int(torch.argmin(d))])
            else:
                to = end_f
            le.append(end_f)
            lt.append(to)
            lp.append(ok)
        self.loop_end = torch.tensor(le, device=DEV)
        self.loop_to = torch.tensor(lt, device=DEV)
        self.loops = torch.tensor(lp, device=DEV)
        self.v_top0 = float(self.vclip.max())
        self.feet = torch.tensor(ref.feet, device=DEV)
        self.wt = float(ref.mass.sum()) * 9.81
        self.reset(torch.arange(N, device=DEV))
        self.n_obs = self.obs().shape[1]

    # -- state ---------------------------------------------------------------------------------------
    def reset(self, idx, cid=None):
        if len(idx) == 0:
            return
        ref, gs = self.ref, self.gs
        n = len(idx)
        if cid is None:
            cid = torch.multinomial(self.weights, n, replacement=True, generator=self.g)
        L = ref.len[cid]
        if self.start_f is not None:
            f = self.start_f[idx]
        else:
            h0 = ref.hot[cid]
            span = (L - h0 - (LOOK + 2 * SUB)).clamp_min(1)
            f = h0 + (torch.rand(n, device=DEV, generator=self.g) * span).long()
            stand = (h0 > 0) & (torch.rand(n, device=DEV, generator=self.g) < START_P)
            f = torch.where(stand, torch.zeros_like(f), f)
        self.cid[idx] = cid
        self.f[idx] = f
        self.t[idx] = 0
        g = ref.off[cid] + f
        q = gs.q[idx]
        q[:, 0] = ref.rq[g]
        q[:, self.balls] = ref.Qb[g]
        q[:, self.hinges] = 0
        q[:, self.hinges, 0] = ref.Ah[g]
        gs.q[idx] = q
        gs.pos[idx] = ref.rp[g]
        qd = torch.zeros(n, gs.n, 6, device=DEV)
        qd[:, 0, :3] = ref.rw[g]
        qd[:, 0, 3:] = mv(ref.R0[g].transpose(1, 2), ref.rv[g])
        qd[:, self.balls, :3] = ref.Wb[g]
        qd[:, self.hinges, 0] = ref.Vh[g]
        gs.qd[idx] = qd
        gs.has[idx] = 0
        gs.anc[idx] = 0
        gs.ext[idx] = 0
        lo, hi = self.mu
        gs.mu[idx] = lo + (hi - lo) * torch.rand(n, device=DEV, generator=self.g)
        # body velocity / turn rate start as the clip's (the spawn's own motion)
        R, P = gs.fk()
        C = P[idx] + mv(R[idx], self.com.expand(P[idx].shape))
        self.cm_prev[idx] = self.cmass(C)
        self.yaw_prev[idx] = self.yaw(R[idx, ref.chest])
        self.vcom[idx] = ref.Cv[g]
        self.wyaw[idx] = ref.yawr[g]
        self.prev_a[idx] = 0
        gs.fn[idx] = 0                                   # no foot forces left over from the last episode
        self.xyaw[idx] = 0
        self.pdes[idx] = self.cm_prev[idx]
        self.drift[idx] = 0
        self.da2[idx] = 0
        self.vcorr[idx] = 0
        on = torch.rand(n, device=DEV, generator=self.g) < self.turn_p
        if TURN_R > 0:              # steady radius: curvature between the widest and the current, either way
            k = 1 / TURN_R_MAX + torch.rand(n, device=DEV, generator=self.g) * (1 / TURN_R - 1 / TURN_R_MAX)
            sgn = torch.where(torch.rand(n, device=DEV, generator=self.g) < 0.5, -1.0, 1.0)
            xw = self.vclip[cid] * k * sgn
        else:
            xw = (2 * torch.rand(n, device=DEV, generator=self.g) - 1) * TURN_MAX
        self.xw[idx] = torch.where(on & self.turnable[cid], xw, torch.zeros(n, device=DEV))
        self.wyaw[idx] += self.xw[idx]

    def Gx(self, g):
        """the character frame rows, turned by the extra turn"""
        return yaw_rows_t(self.ref.gyaw[g] + self.xyaw)

    def advance_turn(self):
        self.xyaw = self.xyaw + self.xw * SUB * H
        if self.turn_p > 0 and TURN_R <= 0:      # random turns are re-drawn; a steady radius holds all episode
            re = (torch.rand(self.N, device=DEV, generator=self.g) < SUB * H / TURN_HOLD) & (self.xw != 0)
            new = (2 * torch.rand(self.N, device=DEV, generator=self.g) - 1) * TURN_MAX
            self.xw = torch.where(re, new, self.xw)

    def vcmd(self, v, G):
        """the velocity command the net sees (character frame): the clip's, + the correction toward the commanded
        position in the function / turn stages, horizontal speed capped at the top clip speed"""
        if not corr_on():
            return v
        v = v + mv(G, self.vcorr)
        hs = v[:, [0, 2]].norm(dim=-1, keepdim=True)
        sc = torch.clamp(self.v_top0 * V_CAP_SCALE / hs.clamp_min(1e-6), max=1.0)
        return torch.cat([v[:, :1] * sc, v[:, 1:2], v[:, 2:3] * sc], 1)

    def cmass(self, C):
        m = self.ref.mass
        return (C * m[None, :, None]).sum(1) / m.sum()

    def yaw(self, R_chest):
        f = mv(R_chest, self.f_loc.expand(R_chest.shape[:-1]))
        return torch.atan2(f[..., 0], f[..., 2])

    def frames(self):
        R, P = self.gs.fk()
        C = P + mv(R, self.com.expand(P.shape))
        return R, P, C

    def gidx(self, ahead=0):
        last = self.ref.len[self.cid] - 1
        return self.ref.off[self.cid] + torch.minimum(self.f + ahead, last)

    def obs(self):
        ref, gs = self.ref, self.gs
        R, P, C = self.frames()
        self.R, self.P, self.C = R, P, C
        g = self.gidx(0)
        G = self.Gx(g)                   # the CHARACTER frame (the game soldier's forward), not a body part
        R0 = R[:, 0]
        k1, k2 = self.gidx(SUB), self.gidx(LOOK)
        hv = lambda v: mv(G, v)
        ang = torch.cat([qlog(gs.q[:, self.balls]).flatten(1), gs.q[:, self.hinges, 0]], 1)
        vel = torch.cat([gs.qd[:, self.balls, :3].flatten(1), gs.qd[:, self.hinges, 0]], 1)
        def tgt(k):
            return torch.cat([qlog(ref.Qb[k]).flatten(1), ref.Ah[k]], 1)
        # everything in the character frame: the TASK as commands (velocity, turn rate: now and LOOK ahead), his
        # facing vs the character's and the clip's, the clip's pelvis and body shape vs his; foot contact (body
        # weights) and his last action. No world positions.
        local = mv(G.unsqueeze(1), C - P[:, :1])
        dpsi = wrap(self.yaw(R[:, ref.chest]) - ref.gyaw[g] - self.xyaw)   # his facing relative to the character
        cpsi = wrap(ref.cyaw[k1] - ref.gyaw[k1])                       # the clip's
        fn = (gs.fn[:, self.feet] / self.wt).clamp(0.0, 2.0)
        o = [P[:, 0, 1:2], hv(R0[:, :, 1]), hv(R0[:, :, 2]), hv(mv(R0, gs.qd[:, 0, 3:])), hv(mv(R0, gs.qd[:, 0, :3])),
             ang, vel * 0.1, tgt(k1), tgt(k2),
             ref.rp[k1, 1:2], ref.upg[k1], ref.rvg[k1],
             self.vcmd(ref.Gvg[k1], G), self.vcmd(ref.Gvg[k2], G), (ref.yawr[k1] + self.xw).unsqueeze(1), (ref.yawr[k2] + self.xw).unsqueeze(1),
             hv(self.vcom), self.wyaw.unsqueeze(1),
             (ref.Lg[k1] - local).flatten(1),
             torch.stack([dpsi.sin(), dpsi.cos(), cpsi.sin(), cpsi.cos()], 1), fn, self.prev_a]
        return torch.nan_to_num(torch.cat(o, 1), 0.0, 0.0, 0.0)

    # -- one decision ----------------------------------------------------------------------------------
    def step(self, a):
        ref, gs = self.ref, self.gs
        a = a.clamp(-1, 1)
        k1 = self.gidx(SUB)
        stiff = (TONE + (1 - TONE) * a[:, self.ndof:]).clamp(0.05, 1.0)
        kp = self.kmax * stiff[:, self.group]
        kp[:, 0] = 0
        gs.kp[:] = kp.unsqueeze(-1)
        gs.kd[:] = (0.08 * kp + 2 * (kp > 0)).unsqueeze(-1)
        rv = a[:, :3 * self.nb].view(-1, self.nb, 3) * RES_BALL
        gs.qt[:, self.balls] = qmul(ref.Qb[k1], qexp(rv))
        gs.angt[:, self.hinges] = ref.Ah[k1] + a[:, 3 * self.nb:self.ndof] * RES_HINGE
        for _ in range(SUB):
            gs.step()
        return self.after(a)

    def cmd_world_v(self):
        """the commanded velocity (world) this decision: the clip's, in the (turned) character frame"""
        g0 = self.gidx(0)
        return mv(self.Gx(g0).transpose(1, 2), self.ref.Gvg[g0])

    def after(self, a):
        """after the physics of one decision (a: the action in the teacher's residual units): the commanded path,
        turns, loops, body velocity, the correction, reward and episode ends"""
        ref, gs = self.ref, self.gs
        self.da2 = ((a - self.prev_a) ** 2).mean(1)
        self.prev_a = a
        self.pdes = self.pdes + self.cmd_world_v() * (SUB * H)
        self.advance_turn()
        self.f += SUB
        self.t += 1
        if REWARD == 'func':        # past the end: a cyclic clip loops (heading carried on), the rest hold
            wrap_ = self.loops[self.cid] & (self.f > self.loop_end[self.cid])
            if bool(wrap_.any()):
                g_old = self.gidx(0)
                self.f = torch.where(wrap_, self.loop_to[self.cid] + (self.f - self.loop_end[self.cid]), self.f)
                g_new = self.gidx(0)
                self.xyaw = self.xyaw + torch.where(wrap_, wrap(ref.gyaw[g_old] - ref.gyaw[g_new]), torch.zeros_like(self.xyaw))
        R, P = gs.fk()
        C = P + mv(R, self.com.expand(P.shape))
        cm = self.cmass(C)
        yw = self.yaw(R[:, ref.chest])
        dy = torch.remainder(yw - self.yaw_prev + np.pi, 2 * np.pi) - np.pi
        self.vcom = (cm - self.cm_prev) / (SUB * H)
        self.wyaw = dy / (SUB * H)
        self.cm_prev, self.yaw_prev = cm, yw
        self.drift = torch.nan_to_num((cm - self.pdes)[:, [0, 2]].norm(dim=-1), 10.0)
        if corr_on():               # the correction toward the commanded position (low-passed)
            e = torch.nan_to_num(self.pdes - cm, 0.0)
            e[:, 1] = 0
            d2 = (e ** 2).sum(-1, keepdim=True)
            raw = K_CORR * e * d2 / (d2 + CORR_D0 ** 2)
            al = (SUB * H) / (CORR_TAU + SUB * H)
            self.vcorr = self.vcorr + al * (raw - self.vcorr)
        r, info = self.reward()
        dead = info['fell']
        if REWARD == 'func':
            end = (~dead) & (self.t * SUB * H >= EP_LEN - 1e-6)
        else:
            end = (~dead) & (self.f + SUB > ref.len[self.cid] - 1)
        r = torch.where(dead, torch.zeros_like(r), r)
        return r, dead, end, info

    def reward(self):
        ref, gs = self.ref, self.gs
        R, P, C = self.frames()
        g = self.gidx(0)
        ok = torch.isfinite(P).all(-1).all(-1) & torch.isfinite(gs.qd).all(-1).all(-1)
        Hd = facing(R[:, ref.chest], self.f_loc)
        # TASK (character frame G: his velocity vs the character's, so the direction counts), facing, pelvis
        # height + uprightness
        G = self.Gx(g)
        vh = mv(G, self.vcom)
        vr = ref.Gvg[g]
        dv2 = (vh[:, 0] - vr[:, 0]) ** 2 + (vh[:, 2] - vr[:, 2]) ** 2
        dyaw = self.wyaw - (ref.yawr[g] + self.xw)
        dpsi = wrap(self.yaw(R[:, ref.chest]) - ref.cyaw[g] - self.xyaw)   # facing: the way the clip's soldier faces (world)
        dh = P[:, 0, 1] - ref.rp[g, 1]
        up = ((R[:, 0, :, 1] - ref.R0[g][:, :, 1]) ** 2).sum(-1)
        # speed: a tight kernel (precision) + one scaled to the clip's speed, so a run far too slow still gains by speeding up
        rel = dv2 / (0.25 + (vr[:, 0] ** 2 + vr[:, 2] ** 2))
        r_task = (0.15 * torch.exp(-2.0 * dv2) + 0.15 * torch.exp(-2.0 * rel) + 0.10 * torch.exp(-2.0 * dpsi ** 2)
                  + 0.15 * torch.exp(-20.0 * dh ** 2 - 5.0 * up))
        # STYLE: joints, body shape relative to the pelvis (hands / feet weighted), joint speeds
        pose = (qangle(gs.q[:, self.balls], ref.Qb[g]) ** 2).sum(1) + ((gs.q[:, self.hinges, 0] - ref.Ah[g]) ** 2).sum(1)
        vel = ((gs.qd[:, self.balls, :3] - ref.Wb[g]) ** 2).sum((1, 2)) + ((gs.qd[:, self.hinges, 0] - ref.Vh[g]) ** 2).sum(1)
        local = mv(Hd.unsqueeze(1), C - P[:, :1])
        d2 = ((local - ref.Lr[g]) ** 2).sum(-1)
        ee = d2[:, ref.ee[0]] + d2[:, ref.ee[1]] + 0.3 * (d2[:, ref.ee[2]] + d2[:, ref.ee[3]])
        r_style = (0.20 * torch.exp(-2.0 * pose) + 0.10 * torch.exp(-40.0 * d2.mean(1)) + 0.10 * torch.exp(-20.0 * ee)
                   + 0.05 * torch.exp(-0.05 * vel))
        # The balance between the two: style is a bonus, but the task is the main goal. 
        r_balance = 0.7
        r_prop_style = 1.0 - r_balance 
        # Not using this weighting for now because d2, ee are part of style not task for some reason
        r = torch.nan_to_num(r_task + r_style, 0.0)
        if REWARD == 'func':        # FUNCTION: stay up, be where the commands say, face roughly right, no jitter
            d2_ = self.drift ** 2      # tight kernel (precision) + wide one (still pulls back from metres off)
            r = torch.nan_to_num(W_ALIVE + W_DIST * (0.5 * torch.exp(-DRIFT_KF * d2_) + 0.5 * torch.exp(-DRIFT_KW * d2_))
                                 + W_FACE * torch.exp(-4.0 * torch.relu(dpsi.abs() - FACE_FREE) ** 2)
                                 + W_JIT * torch.exp(-JIT_K * self.da2), 0.0)
        # per category, each 0..1 (1 = exactly the clip): for the eval's per-clip scores (SCORES order)
        sc = torch.stack([0.5 * torch.exp(-2.0 * dv2) + 0.5 * torch.exp(-2.0 * rel), torch.exp(-2.0 * dpsi ** 2),
                          torch.exp(-20.0 * dh ** 2 - 5.0 * up), torch.exp(-2.0 * pose),
                          0.5 * torch.exp(-40.0 * d2.mean(1)) + 0.5 * torch.exp(-20.0 * ee), torch.exp(-0.05 * vel)], 1)
        # FALL: pelvis or head well below the clip's, or any part but the feet on the ground
        low = (dh < -FALL_PELVIS) | (C[:, ref.head, 1] - ref.C[g][:, ref.head, 1] < -FALL_HEAD)
        touch = (gs.fn[:, self.nonfoot] > CONTACT_N).any(1)
        fell = low | touch | ~ok
        return r, {'fell': fell, 'vh': vh, 'vr': vr, 'dyaw': dyaw, 'dpsi': dpsi, 'pose': pose, 'touch': touch, 'low': low,
                   'sc': torch.nan_to_num(sc, 0.0)}


# -- policy ------------------------------------------------------------------------------------------
def mlp(i, o, hid=(512, 512, 256)):
    layers, d = [], i
    for h in hid:
        layers += [nn.Linear(d, h), nn.ELU()]
        d = h
    layers.append(nn.Linear(d, o))
    return nn.Sequential(*layers)


class RunningNorm(nn.Module):
    def __init__(self, n, clip=5.0):
        super().__init__()
        self.register_buffer('mean', torch.zeros(n))
        self.register_buffer('var', torch.ones(n))
        self.register_buffer('count', torch.tensor(1e-4))
        self.clip = clip

    def update(self, x):
        b_mean, b_var, b_n = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        d = b_mean - self.mean
        tot = self.count + b_n
        self.mean += d * b_n / tot
        self.var = (self.var * self.count + b_var * b_n + d * d * self.count * b_n / tot) / tot
        self.count = tot

    def forward(self, x):
        return ((x - self.mean) / torch.sqrt(self.var + 1e-8)).clamp(-self.clip, self.clip)


class Agent(nn.Module):
    def __init__(self, n_obs, n_act, log_std=-1.2):
        super().__init__()
        self.norm = RunningNorm(n_obs)
        self.pi = mlp(n_obs, n_act)
        self.v = mlp(n_obs, 1)
        self.log_std = nn.Parameter(torch.full((n_act,), log_std))
        self.ret = RunningNorm(1, clip=1e9)     # value targets: normalised returns
        with torch.no_grad():
            self.pi[-1].weight.mul_(0.01)
            self.pi[-1].bias.zero_()

    def dist(self, x):
        return torch.distributions.Normal(self.pi(x), self.log_std.exp().expand(x.shape[0], -1))


# -- training ----------------------------------------------------------------------------------------
class Evaluator:
    """each clip taken over at frame 0 and at `starts` more points (random, but the same every eval so evals
    compare; in the first 60 % of the clip), run to the clip's end with deterministic actions, at each friction in
    mus. A run succeeds if it never falls and keeps the clip's average velocity and turn rate (SPEED_ / YAW_ tolerances);
    a clip's success = the share of its (take-over point, friction) runs that succeed.
    One simulator, made once (a new one per eval leaked GPU memory)."""

    def __init__(self, ref, links, skin, mus=(0.6, 1.0), starts=3, seed=7, turn_dir=0, min_speed=0.2):
        self.ref, self.mus = ref, mus
        self.turn_dir = turn_dir     # 0: the clips as recorded; +1 / -1: TURN categories, every run turning right / left
        self.keep = [i for i, n in enumerate(ref.names) if n.split('__')[0] not in NOT_TESTED]
        if turn_dir:                 # only clips that move: a turn needs a speed (radius x turn rate)
            def speed(i):
                o0, L, h0 = int(ref.off[i]), int(ref.len[i]), int(ref.hot[i])
                return float(ref.Gvg[o0 + h0:o0 + L][:, [0, 2]].norm(dim=-1).mean())
            self.keep = [i for i in self.keep if clip_turns(ref.names[i], speed(i))]
        self.names = [ref.names[i] + (TURN_TAG[turn_dir] if turn_dir else '') for i in self.keep]
        nc = self.nc = len(self.keep)
        S = self.S = 1 + starts
        L = ref.len.cpu().numpy()[self.keep]
        rng = np.random.default_rng(seed)
        fr = np.zeros((S, nc), dtype=np.int64)
        for k in range(1, S):
            fr[k] = (rng.uniform(0.0, 0.6, nc) * L).astype(np.int64)
        self.start_s = fr * H                                   # (S, nc) seconds into the (trimmed) clip
        M = len(mus)
        self.ev = TrackEnv(ref, links, skin, M * S * nc, np.ones(len(ref.names)), seed=123)
        self.ev.turn_p = 0.0         # the eval: the clips' own commands
        self.ev.start_f = torch.tensor(np.tile(fr.reshape(-1), M), device=DEV)          # env = (m, s, c)
        self.cid = torch.tensor(self.keep, device=DEV).repeat(M * S)
        self.mu = torch.tensor(np.repeat(mus, S * nc), dtype=torch.float32, device=DEV)
        self.avail = np.tile(((L[None, :] - fr) * H).reshape(-1), M)                     # seconds to the clip end
        self.par = [l.parent for l in links]
        self.radius = 0.0            # turn categories: the steady radius they run at (set by the stage)

    def run(self, agent, record=False):
        ev, ref, nc, S, M = self.ev, self.ref, self.nc, self.S, len(self.mus)
        ev.reset(torch.arange(ev.N, device=DEV), cid=self.cid)
        ev.gs.mu[:] = self.mu
        if self.turn_dir and self.radius > 0:     # a turn category: every run on the steady radius
            xw = ev.vclip[self.cid] / self.radius * float(self.turn_dir)
            ev.wyaw += xw - ev.xw
            ev.xw[:] = xw
        dfe = torch.zeros(ev.N, device=DEV)         # function: distance from the commanded path, at the end / fall
        pdes_p, face_p, cface_p, xyaw_p = [], [], [], []
        alive = torch.ones(ev.N, dtype=torch.bool, device=DEV)
        done = torch.zeros(ev.N, dtype=torch.bool, device=DEV)
        held = torch.zeros(ev.N, device=DEV)
        sv = torch.zeros(ev.N, 2, device=DEV)       # sums over the run: his velocity, the clip's (heading frames)
        rvs = torch.zeros(ev.N, 2, device=DEV)
        sw = torch.zeros(ev.N, device=DEV)          # ... his turn rate, the clip's
        rws = torch.zeros(ev.N, device=DEV)
        ssc = torch.zeros(ev.N, len(SCORES), device=DEV)   # category scores summed while up
        touch = torch.zeros(ev.N, dtype=torch.bool, device=DEV)    # fell by touching the ground (else: sank too low)
        drift = torch.zeros(ev.N, device=DEV)       # the latest drift (m): at the end, his drift at the clip end / fall
        sdrift = torch.zeros(ev.N, device=DEV)      # ... summed while up
        spos = torch.zeros(ev.N, device=DEV)        # exp(-DRIFT_K drift^2) summed while up
        sim_p, ref_p, live = [], [], []
        sl = slice((M - 1) * S * nc, (M - 1) * S * nc + nc)     # GIFs: mu 1, taken over at frame 0
        with torch.no_grad():
            o = ev.obs()
            p0s = ev.P[:, 0, [0, 2]].clone()
            p0r = ref.P[ev.gidx(0)][:, 0, [0, 2]].clone()
            steps = int(ref.len.max()) // SUB + 2
            if REWARD == 'func':
                steps = max(steps, int(round(EP_LEN / (SUB * H))) + 2)
            for _ in range(steps):
                if record:
                    sim_p.append(ev.P[sl].cpu().numpy().astype(np.float16))
                    ref_p.append(ref.P[ev.gidx(0)[sl]].cpu().numpy().astype(np.float16))
                    live.append((~done[sl]).cpu().numpy())
                    pdes_p.append(ev.pdes[sl].cpu().numpy().astype(np.float32))
                    gg = ev.gidx(0)[sl]
                    face_p.append(ev.yaw(ev.R[sl, ref.chest]).cpu().numpy())
                    cface_p.append((ref.cyaw[gg] + ev.xyaw[sl]).cpu().numpy())
                    xyaw_p.append(ev.xyaw[sl].cpu().numpy())
                a = agent.pi(agent.norm(o))
                g0 = ev.gidx(0)
                r, dead, end, info = ev.step(a)
                on = (~done).float()
                sv += info['vh'][:, [0, 2]] * on[:, None]
                rvs += info['vr'][:, [0, 2]] * on[:, None]
                sw += ev.wyaw * on
                rws += ref.yawr[g0] * on
                ssc += info['sc'] * on[:, None]
                d = ((ev.P[:, 0, [0, 2]] - p0s) - (ref.P[ev.gidx(0)][:, 0, [0, 2]] - p0r)).norm(dim=-1)
                d = torch.nan_to_num(d, 10.0)
                drift = torch.where(on > 0, d, drift)
                dfe = torch.where(on > 0, ev.drift, dfe)
                sdrift += d * on
                spos += torch.exp(-DRIFT_K * d ** 2) * on
                touch |= dead & ~done & info['touch']
                alive &= ~(dead & ~done)
                held += (~done).float()
                done |= dead | end
                if bool(done.all()):
                    break
                o = ev.obs()
        n = held.clamp_min(1)[:, None]
        mv_s, mv_r = sv / n, rvs / n
        speed_ok = (mv_s - mv_r).norm(dim=-1) <= torch.clamp(SPEED_TOL * mv_r.norm(dim=-1), min=SPEED_MIN)
        yaw_ok = (sw - rws).abs() / n[:, 0] <= torch.clamp(YAW_TOL * (rws / n[:, 0]).abs(), min=YAW_MIN)
        good = alive & done & speed_ok & yaw_ok
        if REWARD == 'func':         # function: up to the end, and near the commanded path there
            good = alive & done & (dfe <= DRIFT_TOL)
        self.last = dict(alive=alive.cpu().numpy(), speed_ok=speed_ok.cpu().numpy(), yaw_ok=yaw_ok.cpu().numpy(),
                         v_sim=mv_s.norm(dim=-1).cpu().numpy(), v_ref=mv_r.norm(dim=-1).cpu().numpy())
        ok = good.float().view(M * S, nc).mean(0).cpu().numpy()
        secs = (held * SUB * H).view(M * S, nc).mean(0).cpu().numpy()
        avail = self.avail.reshape(M * S, nc).mean(0) if REWARD != 'func' else np.full(nc, EP_LEN)
        vs_c = self.last['v_sim'].reshape(M * S, nc).mean(0)
        vr_c = self.last['v_ref'].reshape(M * S, nc).mean(0)
        scores = (ssc / n).view(M * S, nc, len(SCORES)).mean(0).cpu().numpy()
        fellc = (~alive).float().view(M * S, nc).mean(0).cpu().numpy()
        touchc = touch.float().view(M * S, nc).mean(0).cpu().numpy()
        terr = ((sw - rws).abs() / n[:, 0]).view(M * S, nc).mean(0).cpu().numpy()     # rad/s
        d_end = (dfe if REWARD == 'func' else drift).view(M * S, nc).mean(0).cpu().numpy()   # func: vs the commanded path
        d_mean = (sdrift / n[:, 0]).view(M * S, nc).mean(0).cpu().numpy()
        s_pos = (spos / n[:, 0]).view(M * S, nc).mean(0).cpu().numpy()
        # (success, held s, available s, his speed, the clip's, [scores], fell share, fell by touch share, turn err deg/s)
        res = {n: (float(ok[i]), float(secs[i]), float(avail[i]), float(vs_c[i]), float(vr_c[i]),
                   [float(x) for x in scores[i]], float(fellc[i]), float(touchc[i]), float(np.degrees(terr[i])),
                   float(d_end[i]), float(d_mean[i]), float(s_pos[i]))
               for i, n in enumerate(self.names)}
        traj = None
        if record:
            traj = dict(sim=np.stack(sim_p), ref=np.stack(ref_p), live=np.stack(live), par=np.array(self.par),
                        pdes=np.stack(pdes_p), face=np.stack(face_p), cface=np.stack(cface_p), xyaw=np.stack(xyaw_p), radius=self.radius,
                        turn=ev.xw[sl].cpu().numpy(), reward=REWARD,
                        names=np.array(self.names), dt=SUB * H,
                        length=(np.full(nc, EP_LEN) if REWARD == 'func' else ref.len.cpu().numpy()[self.keep] * H))
        return res, traj


def gpu_temp():
    """GPU core temperature (C) from nvidia-smi, or None"""
    import subprocess
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=temperature.gpu', '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, timeout=5).stdout
        return float(out.strip().splitlines()[0])
    except Exception:
        return None


def start_report(run, gifs):
    """the vault report (graphs, per-clip table, GIFs) in its own low-priority process: training never waits"""
    import subprocess
    args = ['python', os.path.join(HERE, 'teacher_report.py'), run] + (['--gifs'] if gifs else [])
    flags = 0x00004000 if os.name == 'nt' else 0      # BELOW_NORMAL_PRIORITY_CLASS
    log = open(os.path.join(run, 'report.log'), 'a')
    return subprocess.Popen(args, cwd=HERE, stdout=log, stderr=subprocess.STDOUT, creationflags=flags)


TURN_TAG = {1: '__turnR', -1: '__turnL'}        # eval category names; + turn rate = heading clockwise from above = RIGHT


def merge_traj(a, b):
    """two evals' GIF recordings side by side (clip axis), padded to the longer run"""
    if a is None or b is None:
        return a or b
    T = max(len(a['sim']), len(b['sim']))
    def pad(x, live=False):
        if len(x) == T:
            return x
        fill = np.zeros_like(x[-1:]) if live else x[-1:]
        return np.concatenate([x, np.repeat(fill, T - len(x), 0)])
    out = dict(a)
    for k in ('sim', 'ref', 'pdes', 'face', 'cface', 'xyaw'):
        out[k] = np.concatenate([pad(a[k]), pad(b[k])], 1)
    out['live'] = np.concatenate([pad(a['live'], True), pad(b['live'], True)], 1)
    for k in ('names', 'length', 'turn'):
        out[k] = np.concatenate([a[k], b[k]])
    out['radius'] = max(float(a['radius']), float(b['radius']))
    return out


def run_evals(agent, evs, record=False):
    """the straight eval + the turn categories (when a radius is set): merged results and recordings"""
    res, traj = {}, None
    for e in evs:
        if e is None or (e.turn_dir and e.radius <= 0):
            continue
        r, t = e.run(agent, record=record)
        res.update(r)
        traj = merge_traj(traj, t) if record else None
    return res, traj


def set_stage(cur, env, evs, turn_share):
    """curriculum stage -> the reward, the training turns, the evals' turns"""
    global REWARD, TURN_R, TURN_P
    REWARD = 'track' if cur['stage'] == 'track' else 'func'
    TURN_R = cur['radius'] if cur['stage'] == 'turn' else 0.0
    TURN_P = turn_share if cur['stage'] == 'turn' else 0.0
    env.turn_p = TURN_P
    for e in evs:
        if e is not None and e.turn_dir:
            e.radius = TURN_R


def plateau_slope(hist, it, win):
    """slope of eval success per 100 iterations over the last `win` iterations (None: too few evals)"""
    h = [x for x in hist if x[0] > it - win]
    if len(h) < 3:
        return None
    return float(np.polyfit(np.array([x[0] for x in h]) / 100.0, [x[1] for x in h], 1)[0])


def train(a):
    names = clip_sets.clips(a.set)
    import run_names as RN
    run = os.path.join(HERE, RN.resolve(a.run) if a.run else (RN.latest('Teacher', a.set) if a.resume else None) or RN.next_name('Teacher', a.set))
    print(f'run folder {os.path.basename(run)}', flush=True)
    os.makedirs(run, exist_ok=True)
    links, skin = fs.load_model(fj.REF)
    print(f'set {a.set}: {len(names)} clips; loading the reference ...', flush=True)
    ref = Reference(names, links)
    w = np.array([ft.CLIPS.get(n, 1.0) for n in names], float)
    mu = tuple(float(x) for x in a.mu.split(','))
    env = TrackEnv(ref, links, skin, a.envs, w / w.sum(), mu=mu, seed=a.seed)
    evaluator = Evaluator(ref, links, skin)
    gate_eval = Evaluator(ref, links, skin, starts=15, seed=11) if a.curriculum else None    # 32 runs per clip
    turn_evals = [Evaluator(ref, links, skin, turn_dir=d) for d in (1, -1)] if a.curriculum else []
    gate_turns = [Evaluator(ref, links, skin, starts=15, seed=11, turn_dir=d) for d in (1, -1)] if a.curriculum else []
    all_evals = [evaluator, gate_eval] + turn_evals + gate_turns
    cur = dict(stage='track', radius=0.0, stage_it=0, best=-1.0, hist=[], gate_it=-10 ** 9, turn_cats=True, ep_len=a.ep_len)
    stage_log = os.path.join(run, 'stages.json')
    report = gifjob = None
    temp = gpu_temp()
    agent = Agent(env.n_obs, env.n_act).to(DEV)
    opt = torch.optim.Adam(agent.parameters(), lr=a.lr)
    it0, lr = 0, a.lr
    fail = np.full(len(names), 0.5)     # per clip: share of episodes that fell (EMA) -> adaptive sampling
    miss = np.full(len(names), 0.5)     # per clip: 1 - its last eval success (task missed, fallen or not)
    if a.resume and os.path.exists(os.path.join(run, 'latest.pt')):
        ck = torch.load(os.path.join(run, 'latest.pt'), map_location=DEV, weights_only=False)
        agent.load_state_dict(ck['agent'])
        opt.load_state_dict(ck['opt'])
        it0, lr = ck['it'], ck['lr']
        if len(ck.get('fail', [])) == len(names):          # same clips: keep the sampling state (else a new set)
            fail = np.array(ck['fail'])
            miss = np.array(ck.get('miss', miss))
        print(f'resumed at iteration {it0}', flush=True)
        cur = ck.get('cur', cur)
        if cur['stage'] == 'turn' and not cur.get('turn_cats'):
            # turns used to be scored inside the straight clips: the stage's best / slope are from another score
            cur.update(best=-1.0, hist=[], turn_cats=True, stage_it=it0)
            print('turn categories are new: the stage best and slope start over', flush=True)
        cur['turn_cats'] = True
        if cur['stage'] != 'track' and cur.get('ep_len') != a.ep_len:
            cur.update(best=-1.0, hist=[], stage_it=it0)
            print(f'episodes now {a.ep_len:.0f} s past the clip end: the stage best and slope start over', flush=True)
        cur['ep_len'] = a.ep_len
    elif a.init:
        ck = torch.load(a.init, map_location=DEV, weights_only=False)
        agent.load_state_dict(ck['agent'])
        if 'opt' in ck:              # its optimiser and step size too: a fresh Adam jolts a trained policy
            opt.load_state_dict(ck['opt'])
            lr = ck.get('lr', lr)
            for pg in opt.param_groups:
                pg['lr'] = lr
        print(f'starts from {a.init} (its iteration {ck.get("it")}, lr {lr:.1e})', flush=True)
    # RUN SETTINGS (tune.json in the run folder): read now and at every eval; a change resets the stage best
    tune_p = os.path.join(run, 'tune.json')

    def read_tune():
        try:
            return {k: float(v) for k, v in json.load(open(tune_p, encoding='utf8')).items() if k in TUNABLE}
        except Exception:
            return {}

    def write_tune():
        json.dump(settings(), open(tune_p, 'w', encoding='utf8'), indent=1)

    def log_event(it_, why):
        lg = json.load(open(stage_log)) if os.path.exists(stage_log) else []
        lg.append(dict(it=it_, stage=cur['stage'], radius=cur['radius'], best=cur['best'], why=why, next=None))
        json.dump(lg, open(stage_log, 'w'), indent=1)

    def settings_changed(it_, old, where):
        new = settings()
        diff = {k: (old.get(k), new[k]) for k in new if old.get(k) != new[k]}
        if not diff:
            return False
        why = f'settings changed ({where}): ' + ', '.join(f'{k} {o} -> {n_}' for k, (o, n_) in diff.items()) \
              + ' - the stage best and slope start over'
        print('  == ' + why, flush=True)
        cur.update(best=-1.0, hist=[])
        if a.curriculum:
            log_event(it_, why)
        return True

    apply_settings(read_tune())
    if 'settings' in cur:
        settings_changed(it0, cur['settings'], 'since the last save')
    cur['settings'] = settings()
    write_tune()
    print('settings: ' + ', '.join(f'{k} {v:g}' for k, v in settings().items()) + f'  (live: {tune_p})', flush=True)
    best_sd = {k: v.clone() for k, v in agent.state_dict().items()}
    if a.curriculum:
        cur['stage_it'] = max(cur['stage_it'], 0)
        set_stage(cur, env, all_evals, a.turn_share)
        print(f'curriculum: stage {cur["stage"]}' + (f', radius {cur["radius"]:.1f} m' if cur['stage'] == 'turn' else ''), flush=True)
        if os.path.exists(os.path.join(run, 'best.pt')):
            best_sd = torch.load(os.path.join(run, 'best.pt'), map_location=DEV, weights_only=False)['agent']
    meta = dict(set=a.set, clips=names, start_frames=ref.start, n_obs=env.n_obs, n_act=env.n_act, sub=SUB, look=LOOK, fall=(FALL_PELVIS, FALL_HEAD, CONTACT_N), reward='task_v3+func_v1' if a.curriculum else 'task_v3', frame='character', starts=list(STARTS), start_p=START_P,
                res_ball=RES_BALL, res_hinge=RES_HINGE, tone=TONE, face_link=ft.FACE_LINK, face_loc=env.f_loc.tolist(),
                balls=ref.balls, hinges=ref.hinges, groups=list(ft.GROUPS), ref_model=os.path.basename(fj.REF), mu=mu)
    json.dump(meta, open(os.path.join(run, 'meta.json'), 'w'), indent=1)
    log_path = os.path.join(run, 'progress.csv')
    new_log = not os.path.exists(log_path) or not a.resume
    if not new_log:     # resumed after a crash: drop the rows written after the checkpoint, or they repeat
        for pth in (log_path, os.path.join(run, 'eval.csv')):
            if os.path.exists(pth):
                rows = list(csv.reader(open(pth, newline='')))
                keep = rows[:1] + [r for r in rows[1:] if r and r[0].isdigit() and int(r[0]) <= it0]
                if len(keep) < len(rows):
                    with open(pth, 'w', newline='') as fo:
                        csv.writer(fo).writerows(keep)
    logf = open(log_path, 'w' if new_log else 'a', newline='')
    log = csv.writer(logf)
    if new_log:
        log.writerow(['it', 'decisions', 'dps', 'reward', 'ep_s', 'fell', 'lr', 'kl', 'std', 'success', 'held_s', 'gpu_c'])
    ev_path = os.path.join(run, 'eval.csv')
    if new_log or not os.path.exists(ev_path):
        with open(ev_path, 'w', newline='') as fe:
            csv.writer(fe).writerow(EVAL_COLS)
    else:
        with open(ev_path, newline='') as fe:
            rows = list(csv.reader(fe))
        if rows and rows[0] != EVAL_COLS:
            with open(ev_path, 'w', newline='') as fe:
                cw = csv.writer(fe)
                cw.writerow(EVAL_COLS)
                cw.writerows(r + [''] * (len(EVAL_COLS) - len(r)) for r in rows[1:])
    T, N = a.horizon, a.envs
    buf_o = torch.zeros(T, N, env.n_obs, device=DEV)
    buf_a = torch.zeros(T, N, env.n_act, device=DEV)
    buf_lp = torch.zeros(T, N, device=DEV)
    buf_v = torch.zeros(T, N, device=DEV)
    buf_r = torch.zeros(T, N, device=DEV)
    buf_d = torch.zeros(T, N, device=DEV)
    ep_len = torch.zeros(N, device=DEV)
    total = it0 * T * N
    obs = env.obs()
    if it0 == 0 and not a.init:
        agent.norm.update(obs)
    success, held_s = float('nan'), float('nan')
    fwin = []
    for it in range(it0 + 1, a.iters + 1):
        t0 = time.time()
        # practise what fails (falls, or misses the speed / turn), but never less than a third of the hardest clip
        sw_ = w * (1.0 + fail + miss)
        env.weights = torch.tensor(sw_ / sw_.sum(), dtype=torch.float32, device=DEV)
        ends, falls = [], []
        fwin.append([0, 0])
        del fwin[:-20]
        n_ep = np.zeros(len(names))
        n_fall = np.zeros(len(names))
        agent.eval()
        with torch.no_grad():
            for t in range(T):
                x = agent.norm(obs)
                d = agent.dist(x)
                act = d.sample()
                v = agent.v(x).squeeze(-1) * torch.sqrt(agent.ret.var + 1e-8) + agent.ret.mean
                r, dead, end, info = env.step(act)
                ep_len += 1
                nxt = env.obs()
                if bool(end.any()):      # clip over, not fallen: bootstrap the value of where he got to
                    vn = agent.v(agent.norm(nxt[end])).squeeze(-1) * torch.sqrt(agent.ret.var + 1e-8) + agent.ret.mean
                    r = r.clone()
                    r[end] += a.gamma * vn
                fin = dead | end
                buf_o[t], buf_a[t], buf_lp[t], buf_v[t], buf_r[t], buf_d[t] = obs, act, d.log_prob(act).sum(-1), v, r, fin.float()
                if bool(fin.any()):
                    idx = fin.nonzero().squeeze(-1)
                    c = env.cid[idx].cpu().numpy()
                    dd = dead[idx].cpu().numpy()
                    np.add.at(n_ep, c, 1)
                    np.add.at(n_fall, c, dd)
                    ends.append(ep_len[idx].mean().item() * SUB * H)
                    falls.append(dd.mean())
                    fwin[-1][0] += int(dd.sum())
                    fwin[-1][1] += len(dd)
                    ep_len[idx] = 0
                    env.reset(idx)
                    nxt[idx] = env.obs()[idx]
                obs = nxt
            last_v = agent.v(agent.norm(obs)).squeeze(-1) * torch.sqrt(agent.ret.var + 1e-8) + agent.ret.mean
        # per-clip fall rate -> sampling weights
        seen = n_ep > 0
        fail[seen] = 0.8 * fail[seen] + 0.2 * (n_fall[seen] / n_ep[seen])
        # GAE
        adv = torch.zeros(T, N, device=DEV)
        g = torch.zeros(N, device=DEV)
        for t in reversed(range(T)):
            nv = last_v if t == T - 1 else buf_v[t + 1]
            nonterm = 1.0 - buf_d[t]
            delta = buf_r[t] + a.gamma * nv * nonterm - buf_v[t]
            g = delta + a.gamma * a.lam * nonterm * g
            adv[t] = g
        ret = adv + buf_v
        agent.ret.update(ret.reshape(-1, 1))
        # PPO
        agent.train()
        bo, ba, blp = buf_o.reshape(-1, env.n_obs), buf_a.reshape(-1, env.n_act), buf_lp.reshape(-1)
        badv = adv.reshape(-1)
        badv = (badv - badv.mean()) / (badv.std() + 1e-8)
        bret = ((ret.reshape(-1) - agent.ret.mean) / torch.sqrt(agent.ret.var + 1e-8)).detach()
        B = bo.shape[0]
        mb = B // a.minibatches
        kls = []
        for ep in range(a.epochs):
            perm = torch.randperm(B, device=DEV)
            for s in range(0, B, mb):
                j = perm[s:s + mb]
                xj = agent.norm(bo[j])
                d = agent.dist(xj)
                lp = d.log_prob(ba[j]).sum(-1)
                ratio = torch.exp(lp - blp[j])
                pl = -torch.min(ratio * badv[j], ratio.clamp(1 - a.clip, 1 + a.clip) * badv[j]).mean()
                vl = ((agent.v(xj).squeeze(-1) - bret[j]) ** 2).mean()
                bound = (torch.relu(d.mean.abs() - 1.1) ** 2).mean()      # keep the means inside the action range
                loss = pl + a.vf * vl + bound
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
                opt.step()
                with torch.no_grad():
                    kls.append(((ratio - 1) - (lp - blp[j])).mean().item())
            kl = float(np.mean(kls[-a.minibatches:]))
            if kl > 2 * a.kl:
                lr = max(lr / 1.5, 1e-5)
            elif kl < a.kl / 2:
                lr = min(lr * 1.5, 1e-3)
            for pg in opt.param_groups:
                pg['lr'] = lr
        # observation statistics: updated AFTER the update, so collection and update used the same ones
        with torch.no_grad():
            agent.norm.update(bo)
        total += T * N
        dt = time.time() - t0
        if it % a.eval_every == 0 or it == 1:
            agent.eval()
            tv = read_tune()                 # live settings: applied from this eval on
            if tv and any(settings()[k] != v for k, v in tv.items()):
                old = settings()
                apply_settings(tv)
                settings_changed(it, old, 'tune.json')
                cur['settings'] = settings()
                write_tune()
            gifs = it % a.gif_every == 0 or it == 1
            res, traj = run_evals(agent, [evaluator] + turn_evals, record=gifs)
            success = float(np.mean([v[0] for v in res.values()]))
            for n, v in res.items():
                if n in names:
                    miss[names.index(n)] = 1.0 - v[0]
            for n in names:
                if n.split('__')[0] in NOT_TESTED:
                    miss[names.index(n)] = 0.0
            held_s = float(np.mean([v[1] for v in res.values()]))
            lens = [v[2] for v in res.values()]     # mean seconds from take-over to clip end
            with open(ev_path, 'a', newline='') as fe:
                cw = csv.writer(fe)
                for (n, v), L in zip(res.items(), lens):
                    cw.writerow([it, n, round(v[0], 3), round(v[1], 3), round(L, 3), round(v[3], 3), round(v[4], 3),
                                 round(v[6], 3), round(v[7], 3), round(v[8], 1)] + [round(x, 3) for x in v[5]]
                                + [round(v[9], 3), round(v[10], 3), round(v[11], 3)])
            if traj is not None:
                tmp = os.path.join(run, 'eval_latest.tmp.npz')
                np.savez_compressed(tmp, it=it, **traj)
                for _ in range(20):         # the report may be reading the old file: retry the swap
                    try:
                        os.replace(tmp, os.path.join(run, 'eval_latest.npz'))
                        break
                    except PermissionError:
                        time.sleep(0.5)
            print(f'  eval at {it}: success {success:.0%}, held {held_s:.1f} s on average')
            for (n, v), L in zip(res.items(), lens):
                bar = '#' * int(round(20 * min(v[1] / L, 1.0)))
                print(f'    {n.replace("__unarmed", ""):18s} {bar:20s} {v[1]:4.1f} / {L:3.1f} s  speed {v[3]:4.1f} / {v[4]:3.1f} m/s  {v[0]:4.0%}{"  OK" if v[0] >= 0.99 else ""}', flush=True)
            if a.curriculum:
                cur['hist'].append([it, success])
                if success > cur['best']:
                    cur['best'] = success
                    best_sd = {k: v.clone() for k, v in agent.state_dict().items()}
                    torch.save(dict(agent=best_sd, it=it, success=success, cur=cur, meta=meta), os.path.join(run, 'best.pt'))
                    torch.save(dict(agent=best_sd, it=it, success=success, cur=cur, meta=meta),
                               os.path.join(run, f'best_{cur["stage"]}' + (f'_r{cur["radius"]:.1f}' if cur['stage'] == 'turn' else '') + '.pt'))
                slope = plateau_slope(cur['hist'], it, a.plateau_win)
                print(f'  curriculum: stage {cur["stage"]}' + (f' r {cur["radius"]:.1f} m' if cur['stage'] == 'turn' else '')
                      + f', best {cur["best"]:.0%}, slope ' + (f'{slope:+.3f}' if slope is not None else '-') + ' /100 it', flush=True)
                if (it - cur['stage_it'] >= a.min_stage and slope is not None and slope < a.plateau_slope
                        and it - cur['gate_it'] >= a.plateau_win):
                    cur['gate_it'] = it
                    agent.load_state_dict(best_sd)            # plateaued: go on from the stage's best
                    nxt, why = None, ''
                    if cur['stage'] == 'track':
                        nxt, why = ('func', 0.0), f'tracking plateaued (best {cur["best"]:.0%})'
                    else:
                        gres, _ = run_evals(agent, [gate_eval] + gate_turns)
                        up = min(1.0 - v[6] for v in gres.values())
                        gsc = float(np.mean([v[0] for v in gres.values()]))
                        why = f'gate: upright {up:.0%} (worst clip), success {gsc:.0%} on {2 * gate_eval.S} runs a clip'
                        if up >= a.gate_up and gsc >= a.gate_succ:
                            if cur['stage'] == 'func':
                                nxt = ('turn', a.r_start)
                            elif cur['radius'] > a.r_min + 1e-6:
                                nxt = ('turn', max(a.r_min, cur['radius'] * a.tighten))
                            else:
                                why += ' - the tightest radius is mastered'
                        else:
                            why += ' - not passed, training on'
                    print(f'  == plateau: {why}', flush=True)
                    log_ = json.load(open(stage_log)) if os.path.exists(stage_log) else []
                    log_.append(dict(it=it, stage=cur['stage'], radius=cur['radius'], best=cur['best'], why=why,
                                     next=None if nxt is None else dict(stage=nxt[0], radius=nxt[1])))
                    json.dump(log_, open(stage_log, 'w'), indent=1)
                    if nxt is not None:
                        cur.update(stage=nxt[0], radius=nxt[1], stage_it=it, best=-1.0, hist=[], gate_it=it)
                        set_stage(cur, env, all_evals, a.turn_share)
                        env.reset(torch.arange(N, device=DEV))
                        obs = env.obs()
                        ep_len[:] = 0
                        print(f'  == STAGE {cur["stage"]}' + (f', radius {cur["radius"]:.1f} m' if cur['stage'] == 'turn' else ''), flush=True)
            if report is None or report.poll() is not None:        # graphs + page: quick, every eval
                report = start_report(run, False)
            if gifs and (gifjob is None or gifjob.poll() is not None):    # GIFs: about a minute, on their own
                gifjob = start_report(run, True)
        rew = buf_r.mean().item()
        ep_s = float(np.mean(ends)) if ends else float('nan')
        nf, ne = sum(x[0] for x in fwin), sum(x[1] for x in fwin)
        fell = nf / ne if ne else float('nan')          # over the last 20 iterations
        std = agent.log_std.exp().mean().item()
        print(f'it {it:5d}  {total / 1e6:7.1f} M  {T * N / dt:8,.0f}/s  reward {rew:.3f}  episode {ep_s:4.1f} s  fell {fell:4.0%}  '
              f'lr {lr:.1e}  kl {kl:.4f}  std {std:.3f}  success {success:.0%} (held {held_s:.1f} s)', flush=True)
        log.writerow([it, total, round(T * N / dt), round(rew, 4), round(ep_s, 3), round(fell, 4), lr, round(kl, 5), round(std, 4),
                      round(success, 4), round(held_s, 3), temp if temp is not None else ''])
        logf.flush()
        if it % a.save_every == 0 or it == a.iters:
            ck = dict(agent=agent.state_dict(), opt=opt.state_dict(), it=it, lr=lr, fail=fail.tolist(), miss=miss.tolist(), meta=meta, cur=cur)
            torch.save(ck, os.path.join(run, 'latest.tmp'))
            os.replace(os.path.join(run, 'latest.tmp'), os.path.join(run, 'latest.pt'))
            if it % (a.save_every * 10) == 0:
                torch.save(ck, os.path.join(run, f'iter{it:05d}.pt'))
        if os.path.exists(os.path.join(run, 'STOP')):
            torch.save(dict(agent=agent.state_dict(), opt=opt.state_dict(), it=it, lr=lr, fail=fail.tolist(), miss=miss.tolist(), meta=meta, cur=cur),
                       os.path.join(run, 'latest.pt'))
            print('STOP file: saved and stopped', flush=True)
            break
        while os.path.exists(os.path.join(run, 'PAUSE')):
            time.sleep(5)
        # GPU LOAD: rest so the GPU works at most `duty` of the time, and cool down above max_temp
        if a.duty < 1.0:
            time.sleep(dt * (1.0 / a.duty - 1.0))
        if it % 5 == 0:
            temp = gpu_temp()
            if temp is not None and temp >= a.max_temp:
                print(f'  GPU {temp:.0f} C >= {a.max_temp:.0f} C: cooling ...', flush=True)
                while temp is not None and temp > a.max_temp - 10:
                    time.sleep(10)
                    temp = gpu_temp()
                print(f'  GPU {temp} C: going on', flush=True)
    if it0 < a.iters:
        RN.finish(run, it, (report, gifjob))     # the folder (+ vault page, media) gets its last iteration


def evaluate(path):
    ck = torch.load(path, map_location=DEV, weights_only=False)
    meta = ck['meta']
    links, skin = fs.load_model(fj.REF)
    ref = Reference(meta['clips'], links)
    agent = Agent(meta['n_obs'], meta['n_act']).to(DEV)
    agent.load_state_dict(ck['agent'])
    agent.eval()
    res, _ = Evaluator(ref, links, skin).run(agent)
    print(f'{"":28s} {"":13s} {"":11s} {"":20s} ' + ' '.join(f'{k[:7]:>7s}' for k in SCORES))
    for n, v in res.items():
        ok, s, _, vs, vr, sc = v[:6]
        print(f'{n:28s} success {ok:4.0%}   held {s:4.1f} s   speed {vs:4.1f} / {vr:4.1f} m/s  '
              + ' '.join(f'{x:7.2f}' for x in sc) + f'   fell {v[6]:.0%} (touch {v[7]:.0%})  turn err {v[8]:.0f} deg/s'
              + f'   drift {v[9]:.2f} m at the end ({v[10]:.2f} mean, score {v[11]:.2f})')
    print(f'ALL: success {np.mean([v[0] for v in res.values()]):.0%}')


def main():
    os.chdir(HERE)
    p = argparse.ArgumentParser()
    p.add_argument('--set', default='stand_unarmed')
    p.add_argument('--run', default=None, help='run folder or Teacher_<n> (default: a new Teacher_<n>_<Set>; with --resume the latest for the set)')
    p.add_argument('--envs', type=int, default=2048)
    p.add_argument('--horizon', type=int, default=24)
    p.add_argument('--iters', type=int, default=20000)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--gamma', type=float, default=0.99)
    p.add_argument('--lam', type=float, default=0.95)
    p.add_argument('--clip', type=float, default=0.2)
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--minibatches', type=int, default=4)
    p.add_argument('--vf', type=float, default=1.0)
    p.add_argument('--kl', type=float, default=0.01)
    p.add_argument('--mu', default='0.6,1.0', help='ground friction range per episode (lo,hi); the eval runs 0.6 and 1.0')
    p.add_argument('--eval_every', type=int, default=25)
    p.add_argument('--save_every', type=int, default=25)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--duty', type=float, default=0.7, help='GPU busy at most this share of the time (laptop: heat)')
    p.add_argument('--max_temp', type=float, default=80.0, help='GPU C: pause until 10 C cooler')
    p.add_argument('--gif_every', type=int, default=100, help='report GIFs every N iterations (on an eval)')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--starts', default='', help='clips (motion names, comma list) that keep their standing start, e.g. walk_fwd')
    p.add_argument('--start_p', type=float, default=0.25, help="share of those clips' spawns at the standing start")
    p.add_argument('--turn_p', type=float, default=0.0, help='share of episodes with an extra turn rate')
    p.add_argument('--turn_max', type=float, default=1.0, help='extra turn rate range (rad/s)')
    p.add_argument('--eval', default='')
    p.add_argument('--init', default='', help='start the agent from this checkpoint (a new run)')
    p.add_argument('--curriculum', action='store_true', help='track -> function -> steady-radius turns, tightened (see CURRICULUM)')
    p.add_argument('--plateau_win', type=int, default=150, help='iterations the success slope is fitted over')
    p.add_argument('--plateau_slope', type=float, default=0.02, help='plateau: success rises less than this per 100 iterations')
    p.add_argument('--min_stage', type=int, default=200, help='iterations in a stage before it can end')
    p.add_argument('--gate_succ', type=float, default=0.9, help='gate: mean success on the big eval (and 100 %% upright)')
    p.add_argument('--gate_up', type=float, default=1.0, help='gate: the worst clip upright share on the big eval')
    p.add_argument('--r_start', type=float, default=20.0, help='first turn radius (m)')
    p.add_argument('--r_min', type=float, default=1.5, help='tightest turn radius (m)')
    p.add_argument('--tighten', type=float, default=0.75, help='radius x this each time one is mastered')
    p.add_argument('--ep_len', type=float, default=12.0, help='function / turn stages: seconds per episode (clips loop or hold past their end)')
    p.add_argument('--turn_share', type=float, default=0.6, help='share of training episodes that turn (the rest straight)')
    a = p.parse_args()
    global STARTS, START_P, TURN_P, TURN_MAX, EP_LEN
    STARTS = tuple(x for x in a.starts.split(',') if x)
    START_P, TURN_P, TURN_MAX = a.start_p, a.turn_p, a.turn_max
    EP_LEN = a.ep_len
    if a.eval:
        evaluate(a.eval)
    else:
        train(a)


if __name__ == '__main__':
    main()
