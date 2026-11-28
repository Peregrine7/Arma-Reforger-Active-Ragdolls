"""AMP (Adversarial Motion Priors) on our Featherstone ragdoll - the net CHOOSES its own movement.

Policy input: his own state (root height / tilt / velocity / spin, joint angles + speeds, end effectors, foot loads)
plus a GOAL (a target velocity in his heading frame: speed 0 = stand). NO reference pose.
Policy output: joint targets (offsets from the take-over pose) for all 41 DOF + 6 muscle-stiffness groups (30 % tone).
Reward: TASK (move at the goal velocity) + STYLE (a discriminator trained to tell our motion from the recorded clips;
the policy is paid for motion it cannot tell apart). The clips also give natural start states.

  python fs_amp.py            train (one progress line per iteration; checkpoints in amp/)
  python fs_amp.py --eval amp/latest.pt
"""
import os
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')      # torch + numpy each bring an OpenMP runtime on Windows
# ONE maths thread per process: 15 workers x a multi-threaded BLAS each fought over 16 cores
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import argparse
import time
import numpy as np
from multiprocessing import Pool

import fs_ref as fs
import fs_track as ft

H = 1 / 60
CLIPS = ft.CLIPS
BALL_R = 1.0          # rad, joint-target range on 3-axis joints (offset from the take-over pose)
HINGE_R = 1.4
TONE = 0.3
MAX_EP = 600          # 10 s
FALL_H = 0.55         # pelvis below this (m) or tilted past FALL_TILT: episode over
FALL_TILT = np.radians(55)
W_TASK = 0.5
# EFFORT: a small cost for muscle activation - stiffness above the resting tone and the torque it makes (stiffness x
# how far each joint is from its target) - so he stiffens only when it buys balance, and does not overshoot
EFFORT_W = 0.1        # inside the task reward (x W_TASK): up to ~0.05 of the ~1.0 a step can earn
QCONJ = np.array([1.0, -1.0, -1.0, -1.0])
W_STYLE = 0.5
STAND = False         # standing only: the goal is always 'stand still'; style from the standing clips
STAND_STYLE = ('idle', 'walk_stop')
WALK = False          # walking: goals from the clip each trial starts in (its real velocity), style from every upright clip
TRANS = False         # ...and the goal switches between standing / walking directions every 2-5 s
WALK_STYLE = ('idle', 'walk_fwd', 'walk_back', 'side_left', 'side_right', 'walk_stop', 'turn', 'jump', 'sprint_fwd') + tuple(f'run_{d}' for d in ('fwd', 'back', 'left', 'right'))
V_MAX = 7.0           # m/s at goal input 1: up to the game's sprint (walking 1.5 m/s = 0.21, standing 0, 0)
V_MAX_OLD = 5.0       # checkpoints saved before (no 'v_max' in them): their goal normalisation is rescaled on resume
# HITS (--hits): random impulses through every trial (bullets, shoves) - the goal: stay standing.
HITS = False
HIT_MAX = 15.0        # N s, the strongest hit
HIT_GAP = (0.6, 3.0)  # s between hits
HIT_AT_START = 0.5    # share of trials that START with a hit (in game: the injury that caused the take-over)
HIT_LINKS = (('chest', 3.0), ('spineHigh', 2.0), ('spineLow', 1.5), ('pelvis', 1.5), ('head', 0.7),
             ('upperArmL', 0.5), ('upperArmR', 0.5), ('thighL', 0.7), ('thighR', 0.7), ('shinL', 0.4), ('shinR', 0.4))
UPPER_CHEST = ('chest', 'spineHigh')   # hits here: he GRABS his side (the hand on that side to the wound)
REACT_T = 1.2         # s of the grab after an upper-chest hit
PAIN_T = 0.35         # s of pain (stiffening, a jolt) after any hit
W_REACT = 0.35        # share of the task reward the reaction earns while it lasts
REACT_STYLE = 0.3     # the style reward is scaled by this while he reacts (grabbing is not in the clips)
NH = 5                # hit inputs: decay, upper-chest flag, the wound (pelvis-relative, heading frame) x 3
# SHOVE GOAL: pushed into motion, the goal becomes that motion and eases back to what he was doing
SHOVE_T = 1.5         # s to ease back
SHOVE_TRIG = 0.6      # m/s: moving this much off the goal (and faster than it) for SHOVE_HOLD s counts as a shove
SHOVE_HOLD = 0.2
# FALLING specialist (--set fall): knocked over on purpose, paid for landing SOFTLY
FALL = False
FALL_J = (50.0, 150.0)     # N s, the shove that starts every trial
FALL_EP = 240              # 4 s trials
FALL_W = {'head': 6.0, 'neck': 4.0, 'chest': 2.0, 'spineHigh': 2.0, 'spineLow': 1.5, 'pelvis': 2.0}
# GOAL INPUT NORMALISATION is FIXED (centre 0, spread GOAL_SD): a running mean / spread learned on walking data
# clipped every faster goal at +-5 spreads (the generalist: ~2.9 m/s forward) - the net could never be asked to run
GOAL_SD = 0.3
N_EXTRA = 11 + NH     # inputs after the AMP state (foot loads, goal, slope, weapon x4, stance, hits)
MOVES = ('fwd', 'back', 'left', 'right')
WALKING = ('walk_fwd', 'walk_back', 'side_left', 'side_right', 'sprint_fwd') + tuple(f'run_{d}' for d in MOVES) \
    + tuple(f'crouch_{d}' for d in MOVES)   # moving all the way through (the game sprints forward only)
WALK_W = {'idle': 0.25, 'walk_fwd': 2.0, 'walk_back': 3.0, 'side_left': 1.5, 'side_right': 1.5, 'walk_stop': 1.5, 'turn': 0.5,
          'jump': 0.75, **{f'run_{d}': 1.0 for d in MOVES}, 'run_back': 2.0, 'sprint_fwd': 1.0}   # backwards: the hardest, more starts
OUTD = 'amp'          # the run's folder (a specialist: amp_walk, amp_crouch)
# SPECIALISTS (--set): the motions each one trains on (every weapon variant of them too)
SETS = {'walk': ('idle', 'walk_fwd', 'walk_back', 'side_left', 'side_right', 'walk_stop', 'walk_stop_back', 'walk_stop_left',
                 'walk_stop_right', 'turn'),
        'crouch': ('idle', 'crouch_idle', 'crouch_fwd', 'crouch_back', 'crouch_left', 'crouch_right', 'crouch_stop_fwd',
                   'crouch_stop_back', 'crouch_stop_left', 'crouch_stop_right', 'crouch_down', 'stand_up', 'walk_crouch',
                   'crouchwalk_stand')}
SETS['fall'] = tuple(dict.fromkeys(SETS['walk'] + SETS['crouch']))   # falls from anything he does
CLIP_SET = None       # None: every clip (the generalist); else a key of SETS
FALL_H_CROUCH = 0.30  # pelvis below this ends a trial in a CROUCH clip (a crouch is 0.45 m)
SLOPE = 0.0           # SLOPES: the ground's gradient per trial, up to this (0.14 = 8 deg), random direction; 30 % flat
CUR_S = 1.0           # SPEED CURRICULUM: walking starts at this fraction of the clip's speed (pose kept), goal to match
NA = 104              # AMP features (the first entries of the observation)
# WEAPONS: what he holds - from the clip (name suffix __pistol / __rifle; none or __unarmed = nothing in his hands).
# Inputs (the end of the observation): one-hot (unarmed, pistol, rifle) + weight / 8 kg; the weight rides on his hands
WEAPON_KG = ((0.0, 0.0), (0.7, 1.5), (2.5, 9.0))      # per type: weight range per trial (kg)
WEAPON_HAND = ((0.0, 0.0), (0.3, 0.7), (0.45, 0.55))   # per type: share on the left / right hand
WEAPON_NORM = 8.0


def base_name(n):
    """the motion of a clip, whatever is held ('walk_fwd__pistol' -> 'walk_fwd')"""
    return n.split('__')[0]


def weapon_of(n):
    """what the clip's soldier held - as its recording saw it (mocap/<clip>_weapon.txt), else by the name
    (__pistol = his sidearm, __rifle; otherwise nothing: the US AMG soldier of the older clips held nothing)"""
    f = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'mocap', n + '_weapon.txt')
    if os.path.exists(f):
        return int(open(f).read().split()[1])
    return 1 if n.endswith('__pistol') else (2 if n.endswith('__rifle') else 0)


def onehot3(k):
    o = np.zeros(3)
    o[k] = 1.0
    return o


def amp_from_obs(o):
    """the discriminator's features out of an observation: the 104 state features + the weapon one-hot"""
    return np.concatenate([o[:NA], o[NA + 6:NA + 9]])
CTRL_SUB = 2          # physics steps per decision: the net acts at 30 Hz, physics runs at 60 Hz


def amp_feats(env):
    """the AMP state: what the discriminator compares with the clips (heading frame, no goal)"""
    s = env.sim
    R, P = env.R, env.P
    Hd = ft.heading_rows(R[0])
    w = R[0] @ s.qd[0, :3]
    v = R[0] @ s.qd[0, 3:]
    ang = np.concatenate([ft.qlog_v(s.q[env.balls]).ravel(), s.q[env.hinges, 0]])
    vel = np.concatenate([s.qd[env.balls, :3].ravel(), s.qd[env.hinges, 0]])
    c = env.c
    ee = P[c.ee] + np.einsum('kij,kj->ki', R[c.ee], c.ee_com) - P[0]
    return np.concatenate([[env.height()], Hd @ R[0][:, 1], Hd @ v, Hd @ w, ang, vel * 0.1, (ee @ Hd.T).ravel()])


def amp_feats_clip(c, balls, hinges, f):
    """the same features from a clip frame (for the expert data)"""
    R0 = c.R0[f]
    Hd = ft.heading_rows(R0)
    w = R0 @ c.root_w[f]
    v = c.root_v[f]
    ang = np.concatenate([c.RVb[f].ravel(), c.Ah[f]])
    vel = np.concatenate([c.Wb[f].ravel(), c.Vh[f]])
    ee = c.ee_p[f] - c.root_p[f]
    return np.concatenate([[c.root_p[f][1]], Hd @ R0[:, 1], Hd @ v, Hd @ w, ang, vel * 0.1, (ee @ Hd.T).ravel(),
                           onehot3(weapon_of(c.name))])


class AmpEnv(ft.Env):
    """the tracking env's body / solver / clips, but goal-driven: no reference in the observation or the targets"""
    weapon = 2      # until the first reset: the rifle (the clips' own), no extra weight
    wkg = 0.0
    stance_goal = 0.0
    fall_h = FALL_H

    def reset(self):
        if WALK and not getattr(self, '_ww', False):
            w = np.array([WALK_W.get(base_name(c.name), 1.0) for c in self.clips])
            self.weights = w / w.sum()
            self._ww = True
        ci = self.rng.choice(len(self.clips), p=self.weights)
        self.c = self.clips[ci]
        self.sim = self.sims[ci]
        # start states: clip frames with him UP (the prone / crouched frames are below the fall line)
        self.crouch_clip = bool(np.any(self.c.stance > 0.5))
        self.fall_h = FALL_H_CROUCH if self.crouch_clip else FALL_H
        ok = np.nonzero(self.c.root_p[:max(self.c.n - 2, 1), 1] > (0.38 if self.crouch_clip else 0.7))[0]
        self.f = int(self.rng.choice(ok)) if len(ok) else 0
        self.t = 0
        # the ground: flat, or a slope (gradient up to SLOPE, any direction)
        gx = gz = 0.0
        if SLOPE > 0 and self.rng.random() > 0.3:
            ga = self.rng.uniform(-np.pi, np.pi)
            gm = self.rng.uniform(0.0, SLOPE)
            gx, gz = gm * np.cos(ga), gm * np.sin(ga)
        self.sim.set_slope(gx, gz)
        # the WEAPON he holds (the clip's) and its weight this trial, on his hands
        self.weapon = weapon_of(self.c.name)
        lo, hi = WEAPON_KG[self.weapon]
        self.wkg = float(self.rng.uniform(lo, hi)) if hi > 0 else 0.0
        s_ = self.sim
        s_.reset_loads()
        if self.wkg > 0:
            names_ = [l.name for l in s_.links]
            for hand, share in zip(('handL', 'handR'), WEAPON_HAND[self.weapon]):
                hi_ = names_.index(hand)
                s_.add_point_mass(hi_, s_.com[hi_].copy(), self.wkg * share)
        self.set_state(self.f)
        self.place_on_ground()
        c = self.c
        if not hasattr(c, 'vgoal'):
            # the clip's own velocity around each frame (world x / z, +-0.5 s), 0 when he is (nearly) still
            vg = np.zeros((c.n, 2))
            for k in range(c.n):
                a_, b_ = max(0, k - 30), min(c.n, k + 31)
                m_ = c.root_v[a_:b_].mean(0)
                vg[k] = (m_[0], m_[2]) if np.hypot(m_[0], m_[2]) > 0.25 else (0.0, 0.0)
            c.vgoal = vg
        self.stance_goal = float(c.stance[self.f] > 0.5)
        self.goal_scale = 1.0
        if WALK:
            self.goal_w = c.vgoal[self.f].copy()
            cs = CUR_S.get(c.name, 1.0) if isinstance(CUR_S, dict) else CUR_S
            if base_name(c.name) in WALKING and cs < 1.0:
                # the walking pose at a fraction of its speed: every velocity (root, joints) and the goal scaled
                self.sim.qd *= cs
                self.goal_w *= cs
                self.goal_scale = cs
        else:
            self.goal_w = np.zeros(2)
        self.goal_t = self.rng.uniform(2.0, 5.0) if TRANS else 1e9
        self.slow_t = 0.0
        self.push_t = self.rng.uniform(0.5, 8.0) if self.push > 0 else 1e9
        self.push_dir = self.rng.uniform(0, 2 * np.pi)
        # HITS / SHOVES
        if not hasattr(self, '_hl'):
            nm = [l.name for l in self.sim.links]
            self._hl = [nm.index(n) for n, w in HIT_LINKS]
            hw = np.array([w for n, w in HIT_LINKS])
            self._hw = hw / hw.sum()
            self._upper = {nm.index(n) for n in UPPER_CHEST}
            self._hands = (nm.index('handL'), nm.index('handR'))
            self._fallw = np.array([FALL_W.get(n, 1.0) for n in nm])
        self.hit_next = self.rng.uniform(*HIT_GAP) if (HITS or FALL) else 1e9
        if HITS and self.rng.random() < HIT_AT_START:
            self.hit_next = 0.05     # the injury that CAUSED the take-over: the trial starts with it
        if FALL:
            self.hit_next = self.rng.uniform(0.1, 0.4)
        self.hit_age = 1e9
        self.hit_upper = False
        self.hit_link = 0
        self.hit_loc = np.zeros(3)      # the wound on its link (link coords)
        self.hit_side = 1
        self.sh_d = np.zeros(2)         # shove: the goal offset, eased out over SHOVE_T
        self.sh_t = 1e9
        self.sh_pend = -1.0             # s until the shove after a hit is measured
        self.sh_hold = 0.0
        self.fall_shoved = False
        return self.obs()

    def geff(self):
        """the goal he is given NOW: the clip's, plus a shove's motion easing back out"""
        if self.sh_t < SHOVE_T:
            return self.goal_w + self.sh_d * (1.0 - self.sh_t / SHOVE_T)
        return self.goal_w

    def hit(self):
        """a random hit (one physics step of force = impulse / h), mostly horizontal"""
        s = self.sim
        k = int(self.rng.choice(len(self._hl), p=self._hw))
        li = self._hl[k]
        J = self.rng.uniform(2.0, HIT_MAX)
        if FALL and not self.fall_shoved:
            li = self._hl[int(self.rng.choice([0, 2, 3]))]
            J = self.rng.uniform(*FALL_J)
            self.fall_shoved = True
        az = self.rng.uniform(0, 2 * np.pi)
        el = self.rng.uniform(-0.3, 0.3)
        d = np.array([np.cos(az) * np.cos(el), np.sin(el), np.sin(az) * np.cos(el)])
        s.ext[li] += d * (J / H)
        self.hit_link = li
        self.hit_upper = li in self._upper
        # the wound: on the side of the chest facing the shot (link coords: x right, z forward)
        dl = self.R[li].T @ d
        side = 1 if self.rng.random() < 0.5 else -1
        self.hit_side = side
        self.hit_loc = np.array([0.12 * side, self.rng.uniform(-0.05, 0.08), -0.1 * np.sign(dl[2] if dl[2] != 0 else 1)])
        self.hit_age = 0.0
        self.sh_pend = 0.15

    def hit_obs(self):
        if self.hit_age > 3.0:
            return np.zeros(NH)
        dec = float(np.exp(-self.hit_age / 0.5))
        out = np.zeros(NH)
        out[0] = dec
        if self.hit_upper:
            out[1] = 1.0
            Hd = ft.heading_rows(self.R[0])
            wp = self.P[self.hit_link] + self.R[self.hit_link] @ self.hit_loc
            out[2:5] = Hd @ (wp - self.P[0])
        return out

    def height(self):
        """pelvis height above the ground right under it (the engine: above the terrain under the pelvis)"""
        return float(self.P[0][1] - self.sim.ground_at(self.P[0][0], self.P[0][2]))

    def slope_heading(self):
        """the ground's gradient (rise per m) along his right / forward"""
        Hd = ft.heading_rows(self.R[0])
        g = Hd @ np.array([self.sim.prm[13], 0.0, self.sim.prm[14]])
        return np.array([g[0], g[2]])

    def place_on_ground(self):
        """a clip pose (recorded on flat ground) onto a slope: raised by the ground under the root, then clear of it"""
        s = self.sim
        if s.prm[13] == 0 and s.prm[14] == 0:
            return
        s.pos[1] += s.ground_at(s.pos[0], s.pos[2]) - s.ground_at(0.0, 0.0)
        R, P = s.fk()
        worst = 0.0
        for i in range(s.n):
            for k in range(s.s_start[i], s.s_start[i] + s.s_count[i]):
                pw = P[i] + R[i] @ s.sph_p[k]
                worst = max(worst, s.ground_at(pw[0], pw[2]) + s.skin_ - (pw[1] - s.sph_r[k]))
        s.pos[1] += worst + 0.002
        self.R, self.P = s.fk()

    def new_goal(self):
        """a TRANSITION: stand, or walk somewhere at walking speed (world frame; he sees it in his own)"""
        if STAND or self.rng.random() < 0.3:
            self.goal_w = np.zeros(2)
        else:
            a = self.rng.uniform(-np.pi, np.pi)
            self.goal_w = np.array([np.cos(a), np.sin(a)]) * self.rng.uniform(1.0, 1.5)

    def goal_heading(self):
        """the goal as the net sees it: (right, forward) in his heading frame, / V_MAX"""
        Hd = ft.heading_rows(self.R[0])
        g = self.geff()
        gh = Hd @ np.array([g[0], 0.0, g[1]])
        return np.array([gh[0], gh[2]]) / V_MAX

    def set_goal_heading(self, right, fwd):
        """viewer / tests: a goal given in his current heading frame, in m/s"""
        Hd = ft.heading_rows(self.R[0])
        gw = Hd.T @ np.array([right, 0.0, fwd])
        self.goal_w = np.array([gw[0], gw[2]])

    def obs(self):
        s = self.sim
        wgt = self.c.mass.sum() * 9.81
        fn = np.array([s.fn[self.c.ee[0]], s.fn[self.c.ee[1]]]) / wgt
        return np.concatenate([amp_feats(self), fn, self.goal_heading(), self.slope_heading(),
                               onehot3(self.weapon), [self.wkg / WEAPON_NORM], [self.stance_goal], self.hit_obs()]).astype(np.float32)

    def step(self, a):
        c, s = self.c, self.sim
        a = np.clip(a, -1, 1)
        stiff = np.clip(TONE + (1 - TONE) * a[self.ndof:], 0.05, 1.0)
        kp = self.kmax * stiff[self.group]
        s.kp[:] = kp[:, None]
        s.kd[:] = (0.08 * kp + 2)[:, None]
        s.kp[0] = 0
        s.kd[0] = 0
        s.qt[self.balls] = ft.qexp_v(a[:3 * self.nb].reshape(self.nb, 3) * BALL_R)
        s.angt[self.hinges] = a[3 * self.nb:self.ndof] * HINGE_R
        # one decision held for CTRL_SUB physics steps (the net acts at 30 Hz)
        for _sub in range(CTRL_SUB):
            tt = self.t * H
            s.ext[:] = 0
            if self.push > 0 and self.push_t <= tt < self.push_t + 0.1:
                s.ext[self.chest] = np.array([np.cos(self.push_dir), 0, np.sin(self.push_dir)]) * self.push
            if tt >= self.hit_next:
                self.hit()
                self.hit_next = tt + (self.rng.uniform(*HIT_GAP) if (HITS or not FALL) else 1e9)
                if FALL and not HITS:
                    self.hit_next = 1e9
            s.step()
            self.t += 1
            self.R, self.P = s.fk()
            if not np.all(np.isfinite(self.P[0])):
                return self.obs() * 0, 0.0, True, False, {}
            if self.height() < self.fall_h:
                break
        if tt >= self.goal_t:
            self.new_goal()
            self.goal_t = tt + self.rng.uniform(2.0, 5.0)
        elif WALK and not TRANS:
            # the clip's own timeline: its velocity / stance at this moment (a stop, a crouch down, a stand up)
            fk = min(self.f + self.t, c.n - 1)
            self.goal_w = c.vgoal[fk] * self.goal_scale
            self.stance_goal = float(c.stance[fk] > 0.5)
        dtc = CTRL_SUB * H
        self.hit_age += dtc
        self.sh_t += dtc
        vw = self.R[0] @ s.qd[0, 3:]
        vh = vw
        # SHOVE: pushed into motion -> the goal becomes that motion, easing back to the clip's (the game does the same)
        v2 = np.array([vw[0], vw[2]])
        if self.sh_pend >= 0:
            self.sh_pend -= dtc
            if self.sh_pend < 0:
                self.sh_d = v2 - self.goal_w
                self.sh_t = 0.0
        else:
            ge = self.geff()
            if np.linalg.norm(v2 - ge) > SHOVE_TRIG and np.linalg.norm(v2) > np.linalg.norm(ge) + 0.3:
                self.sh_hold += dtc
                if self.sh_hold > SHOVE_HOLD:
                    self.sh_d = v2 - self.goal_w
                    self.sh_t = 0.0
                    self.sh_hold = 0.0
            else:
                self.sh_hold = 0.0
        gw = self.geff()
        # TASK: the goal velocity (world, horizontal)
        err = (vw[0] - gw[0]) ** 2 + (vw[2] - gw[1]) ** 2
        r_task = float(np.exp(-2.5 * err))
        # paid only while UP: falling toward the goal is speed too, but not the task
        up = max(float(self.R[0][1, 1]), 0.0)
        hgt = self.height()
        top = 0.42 if self.stance_goal > 0.5 else 0.85
        hfrac = min(max((hgt - self.fall_h) / (top - self.fall_h), 0.0), 1.0)
        r_task *= up ** 4 * hfrac
        # EFFORT: stiffness above the tone + the torque each joint's muscle makes (relative, capped)
        st_l = stiff[self.group]
        qerr = ft.qlog_v(ft.qmul_v(s.q[self.balls] * QCONJ, s.qt[self.balls]))
        herr = s.angt[self.hinges] - s.q[self.hinges, 0]
        tau2 = np.concatenate([(st_l[self.balls] * np.linalg.norm(qerr, axis=1)) ** 2, (st_l[self.hinges] * np.abs(herr)) ** 2])
        effort = 0.5 * float(np.mean(np.maximum(stiff - TONE, 0.0)) / (1 - TONE)) + 0.5 * float(np.mean(np.minimum(tau2, 1.0)))
        pain = self.hit_age < PAIN_T
        if not pain:
            r_task -= EFFORT_W * effort
        # HIT REACTIONS: after an upper-chest hit he grabs his side (that side's hand to the wound); after any hit,
        # pain - a brief stiffening of trunk and arms (the jolt is the hit itself)
        sg = 1.0
        if self.hit_age < REACT_T and self.hit_upper:
            hand = self._hands[0] if self.hit_side < 0 else self._hands[1]
            wp = self.P[self.hit_link] + self.R[self.hit_link] @ self.hit_loc
            hp = self.P[hand] + self.R[hand] @ self.c.links[hand].com
            r_grab = float(np.exp(-np.sum((hp - wp) ** 2) / 0.12 ** 2)) * up ** 4
            r_task = (1 - W_REACT) * r_task + W_REACT * r_grab
            sg = REACT_STYLE
        elif pain:
            r_pain = float(np.mean(stiff[[2, 4, 5]])) * up ** 4
            r_task = (1 - W_REACT) * r_task + W_REACT * r_pain
            sg = REACT_STYLE
        tilt = np.arccos(np.clip(self.R[0][1, 1], -1, 1))
        dead = hgt < self.fall_h or tilt > FALL_TILT
        if FALL:
            # FALLING: no fall ends it - paid for a soft landing: every link's ground force over its own weight,
            # head / neck / trunk weighted heavily; a little effort cost; no style
            mi = self.c.mass
            over = np.maximum(s.fn / (mi * 9.81 * 4.0) - 1.0, 0.0)
            impact = float(np.sum(self._fallw * over ** 2))
            r_task = float(np.exp(-impact)) - EFFORT_W * effort
            dead = False
            sg = 0.0
            self.slow_t = 0.0
            trunc = self.t >= FALL_EP
            return self.obs(), r_task, False, trunc, {'speed_err': 0.0, 'speed': 0.0, 'goal': 0.0, 'effort': effort, 'sg': 0.0,
                                                      'impact': impact}
        # STALLING: asked to walk but (nearly) standing for over a second ends the trial, like a fall
        g = float(np.hypot(gw[0], gw[1]))
        spd = float(np.hypot(vw[0], vw[2]))
        if WALK and g > 0.3 and spd < 0.3 * g:
            self.slow_t += CTRL_SUB * H
        else:
            self.slow_t = 0.0
        if WALK and self.slow_t > 1.0:
            dead = True
        trunc = (not dead) and self.t >= MAX_EP
        return self.obs(), r_task, dead, trunc, {'speed_err': float(np.sqrt(err)), 'speed': float(np.hypot(vh[0], vh[2])),
                                                 'goal': float(np.linalg.norm(gw)), 'effort': effort, 'sg': sg}


# -- workers -------------------------------------------------------------------------------------
W = {}


def w_init(names, seed, stand=False, walk=False, trans=False, slope=0.0, hits=False, fall=False):
    global STAND, WALK, TRANS, SLOPE, HITS, FALL
    STAND = stand
    WALK = walk
    TRANS = trans
    SLOPE = slope
    HITS = hits
    FALL = fall
    W['env'] = AmpEnv(names, seed + os.getpid())
    W['obs'] = W['env'].reset()
    W['amp'] = amp_from_obs(W['obs']).astype(np.float64)
    W['ep_n'] = 0


def w_rollout(args):
    layers, log_std, mu, sd, n_steps, push, cur_s = args
    global CUR_S
    CUR_S = cur_s
    env = W['env']
    env.push = push
    std = np.exp(log_std)
    O, A, LP, RT, D, T, Lst, AM0, AM1, GT = [], [], [], [], [], [], [], [], [], []
    eps = []
    se = []
    obs = W['obs']
    am = W['amp']
    for _ in range(n_steps):
        z = np.clip((obs - mu) / sd, -5, 5).astype(np.float32)
        m = ft.mlp_np(z, layers).astype(np.float64)
        a = m + std * env.rng.standard_normal(m.shape)
        lp = float(-0.5 * np.sum(((a - m) / std) ** 2) - np.sum(log_std) - 0.5 * len(m) * np.log(2 * np.pi))
        nobs, r, dead, trunc, info = env.step(a)
        am1 = amp_from_obs(nobs).astype(np.float64)           # the AMP features (state + weapon) out of the observation
        O.append(obs)
        A.append(a)
        LP.append(lp)
        RT.append(r)
        D.append(dead)
        T.append(trunc)
        AM0.append(am)
        AM1.append(am1)
        if info:
            se.append((info['speed_err'], info['goal'], info['speed']))
        gt_ = min(1.0, info['speed'] / info['goal']) if info and info['goal'] > 0.3 else 1.0
        GT.append(gt_ * (info.get('sg', 1.0) if info else 1.0))
        W['ep_n'] += 1
        if dead or trunc:
            Lst.append(nobs)
            eps.append((env.t, bool(dead), base_name(env.c.name) in WALKING, env.c.name))        # physics steps (60 Hz)
            W['ep_n'] = 0
            obs = env.reset()
            am = amp_from_obs(obs).astype(np.float64)
        else:
            Lst.append(None)
            obs = nobs
            am = am1
    W['obs'] = obs
    W['amp'] = am
    return (np.array(O), np.array(A), np.array(LP), np.array(RT), np.array(D), np.array(T), Lst, obs, eps,
            np.array(AM0), np.array(AM1), se, np.array(GT))


def expert_data(names):
    """every clip's consecutive frame pairs as AMP features"""
    env = AmpEnv(names, 0)
    X0, X1 = [], []
    for c in env.clips:
        F = np.array([amp_feats_clip(c, env.balls, env.hinges, f) for f in range(c.n)])
        w = int(round(CLIPS[c.name] * 2))
        for _ in range(w):
            # pairs CTRL_SUB frames apart: the same interval as one of the net's decisions
            X0.append(F[:-CTRL_SUB])
            X1.append(F[CTRL_SUB:])
    return np.concatenate(X0), np.concatenate(X1), env.n_obs, env.n_act


def train(a):
    import torch
    import torch.nn as nn
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    global OUTD, CLIP_SET
    OUTD = a.out
    CLIP_SET = a.set
    names = list(CLIPS.keys())
    if CLIP_SET:
        names = [n for n in names if base_name(n) in SETS[CLIP_SET]]
    if a.hold:
        # one weapon only: the clips whose recording SAW that in his hands (mocap/<clip>_weapon.txt "type 0/1/2");
        # clips recorded before that check are left out
        want = {'unarmed': 0, 'pistol': 1, 'rifle': 2}[a.hold]

        def held(n):
            f = os.path.join('mocap', n + '_weapon.txt')
            if not os.path.exists(f):
                return None
            return int(open(f).read().split()[1])
        names = [n for n in names if held(n) == want]
    if WALK:
        names = [n for n in names if base_name(n) != 'stance_cycle']      # upright starts only
    global SLOPE
    SLOPE = a.slope
    E0, E1, n_obs, n_act = expert_data([n for n in CLIPS if base_name(n) in STAND_STYLE] if STAND else
                                       ((names if CLIP_SET else [n for n in CLIPS if base_name(n) in WALK_STYLE]) if WALK else names))
    n_amp = E0.shape[1]
    os.makedirs(OUTD, exist_ok=True)

    def mlp(i, o, hid, act=nn.Tanh):
        return nn.Sequential(nn.Linear(i, hid), act(), nn.Linear(hid, hid), act(), nn.Linear(hid, o))

    actor = mlp(n_obs, n_act, a.hid).to(dev)
    with torch.no_grad():
        actor[-1].weight.mul_(0.01)
        actor[-1].bias.zero_()
    critic = mlp(n_obs, 1, a.hid).to(dev)
    disc = mlp(2 * n_amp, 1, a.dhid, nn.ReLU).to(dev)
    log_std = torch.full((n_act,), a.log_std, device=dev, requires_grad=True)
    opt_a = torch.optim.Adam(list(actor.parameters()) + [log_std], lr=a.lr_a)
    opt_c = torch.optim.Adam(critic.parameters(), lr=a.lr_c)
    opt_d = torch.optim.Adam(disc.parameters(), lr=a.lr_d)
    mu, var, cnt = np.zeros(n_obs), np.ones(n_obs), 1e-4
    amu = E0.mean(0)
    asd = E0.std(0) + 0.05
    it0, push = 0, 0.0
    cur_s = a.cur_s0 if WALK else 1.0
    if a.resume and os.path.exists(a.resume):
        ck = torch.load(a.resume, map_location=dev, weights_only=False)
        old_obs = ck['actor']['0.weight'].shape[1]
        if old_obs < n_obs:
            for net_ in ('actor', 'critic'):
                w0 = ck[net_]['0.weight']
                ck[net_]['0.weight'] = torch.cat([w0, torch.zeros(w0.shape[0], n_obs - old_obs, device=w0.device)], 1)
            ck['mu'] = np.concatenate([ck['mu'], np.zeros(n_obs - old_obs)])
            ck['var'] = np.concatenate([ck['var'], np.full(n_obs - old_obs, 0.01)])
            print(f'warm start: observation {old_obs} -> {n_obs} (new inputs start with zero weight)', flush=True)
        dw = ck['disc']['0.weight']
        old_amp = dw.shape[1] // 2
        if old_amp < n_amp:
            k_ = n_amp - old_amp
            z_ = torch.zeros(dw.shape[0], k_, device=dw.device)
            ck['disc']['0.weight'] = torch.cat([dw[:, :old_amp], z_, dw[:, old_amp:], z_], 1)
            ck['amu'] = np.concatenate([ck['amu'], E0.mean(0)[old_amp:]])
            ck['asd'] = np.concatenate([ck['asd'], E0.std(0)[old_amp:] + 0.05])
            print(f'warm start: discriminator features {old_amp} -> {n_amp} (the weapon, zero weight)', flush=True)
        vm_old = ck.get('v_max', V_MAX_OLD)
        if vm_old != V_MAX:
            # the goal inputs were / vm_old: rescale their running statistics so the net sees exactly what it did
            r_ = vm_old / V_MAX
            for gi in (NA + 2, NA + 3):
                ck['mu'][gi] *= r_
                ck['var'][gi] *= r_ * r_
            print(f'goal scale: v_max {vm_old} -> {V_MAX} m/s (normalisation rescaled)', flush=True)
        if not ck.get('goal_fixed', False):
            # z_old = (o - mu) / sd  ->  z_new = o / GOAL_SD :  W z_old = (W GOAL_SD / sd) z_new - W mu / sd
            for net_ in ('actor', 'critic'):
                w0 = ck[net_]['0.weight']
                b0 = ck[net_]['0.bias']
                for gi in (NA + 2, NA + 3):
                    sd_ = float(np.sqrt(ck['var'][gi])) + 1e-3
                    mu_ = float(ck['mu'][gi])
                    b0 -= w0[:, gi] * (mu_ / sd_)
                    w0[:, gi] *= GOAL_SD / sd_
            for gi in (NA + 2, NA + 3):
                ck['mu'][gi] = 0.0
                ck['var'][gi] = (GOAL_SD - 1e-3) ** 2
            print(f'goal inputs: fixed normalisation (sd {GOAL_SD}), first layers converted', flush=True)
        actor.load_state_dict(ck['actor'])
        critic.load_state_dict(ck['critic'])
        disc.load_state_dict(ck['disc'])
        with torch.no_grad():
            log_std.copy_(ck['log_std'])
        mu, var, cnt, it0, push = ck['mu'], ck['var'], ck['cnt'], ck['it'] + 1, ck.get('push', 0.0)
        if WALK:
            cur_s = ck.get('cur_s', cur_s)
            if a.cur_reset:
                cur_s = a.cur_s0    # new, faster clips: walking starts slow again and speed up as he copes
        if 'amu' in ck and len(ck['amu']) == len(amu):
            amu, asd = ck['amu'], ck['asd']     # the discriminator keeps the input scaling it learned with
        if a.set_std > 0:
            with torch.no_grad():
                log_std.fill_(float(np.log(a.set_std)))
            print(f'exploration std set to {a.set_std}', flush=True)
        print(f'resumed {a.resume} at iteration {it0}', flush=True)
    Et = torch.tensor(np.concatenate([(E0 - amu) / asd, (E1 - amu) / asd], 1), dtype=torch.float32, device=dev)

    def np_layers():
        return [(np.ascontiguousarray(m.weight.detach().cpu().numpy().T.astype(np.float32)), m.bias.detach().cpu().numpy().astype(np.float32))
                for m in actor if isinstance(m, nn.Linear)]

    if WALK:
        # one speed fraction per MOVING clip of THIS run, by its full name (weapon variants included)
        seed_ = cur_s if not isinstance(cur_s, dict) else None
        old_ = cur_s if isinstance(cur_s, dict) else {}
        cur_s = {n: float(old_.get(n, old_.get(base_name(n), seed_ if seed_ is not None else 1.0)))
                 for n in names if base_name(n) in WALKING}
    print(f'AMP: {len(names)} clips ({len(E0)} expert transitions), obs {n_obs}, actions {n_act}, AMP features {n_amp}, '
          f'MLP {a.hid}x2, disc {a.dhid}x2, {a.workers} workers x {a.steps} steps, {dev}', flush=True)
    print(' iter |  steps  | ep len s | falls | walk-start s | speed x | task r | style r | speed err m/s | D expert / ours | push N | std  |  sps', flush=True)
    total = 0
    t_start = time.time()
    with Pool(a.workers, initializer=w_init, initargs=(names, a.seed, STAND, WALK, TRANS, a.slope, HITS, FALL)) as pool:
        for it in range(it0, a.iters):
            t0 = time.time()
            sd = np.sqrt(var) + 1e-3
            ls = log_std.detach().cpu().numpy().astype(np.float64)
            res = pool.map(w_rollout, [(np_layers(), ls, mu, sd, a.steps, push, cur_s)] * a.workers)
            O = np.concatenate([r[0] for r in res])
            bm, bv, bn = O.mean(0), O.var(0), len(O)
            delta = bm - mu
            tot = cnt + bn
            mu = mu + delta * bn / tot
            var = (var * cnt + bv * bn + delta ** 2 * cnt * bn / tot) / tot
            cnt = tot
            for gi in (NA + 2, NA + 3):
                mu[gi] = 0.0
                var[gi] = (GOAL_SD - 1e-3) ** 2
            AMs = np.concatenate([np.concatenate([r[9], r[10]], 1) for r in res])
            Am = torch.tensor(np.concatenate([(AMs[:, :n_amp] - amu) / asd, (AMs[:, n_amp:] - amu) / asd], 1),
                              dtype=torch.float32, device=dev)
            with torch.no_grad():
                dd = disc(Am).squeeze(-1)
                r_style_all = torch.clamp(1 - 0.25 * (dd - 1) ** 2, min=0).cpu().numpy()
            # advantages (GAE) per worker
            obs_all, act_all, lp_all, adv_all, ret_all = [], [], [], [], []
            ep_n, ep_d, rt_all, rs_all, se_all, ep_w = [], [], [], [], [], []
            ep_c = {}       # per moving clip: its trials' survival (steps)
            off = 0
            zn = lambda x: torch.tensor(np.clip((x - mu) / sd, -5, 5), dtype=torch.float32, device=dev)
            with torch.no_grad():
                for (Ob, Ac, Lp, Rt, Dn, Tr, Ls, last, eps, A0, A1, se, Gt) in res:
                    n = len(Rt)
                    rs = r_style_all[off:off + n]
                    off += n
                    # style pays in proportion to following the goal (standing still when asked to walk earns none)
                    Rw = W_TASK * Rt + W_STYLE * rs * Gt
                    V = critic(zn(Ob)).squeeze(-1).cpu().numpy()
                    Vlast = critic(zn(last[None])).item()
                    adv = np.zeros(n)
                    gae = 0.0
                    for k in range(n - 1, -1, -1):
                        if Dn[k]:
                            nv = 0.0
                            gae = 0.0
                        elif Tr[k]:
                            nv = critic(zn(Ls[k][None])).item()
                            gae = 0.0
                        else:
                            nv = Vlast if k == n - 1 else V[k + 1]
                        dl = Rw[k] + a.gamma * nv - V[k]
                        gae = dl + a.gamma * a.lam * gae
                        adv[k] = gae
                    obs_all.append(Ob)
                    act_all.append(Ac)
                    lp_all.append(Lp)
                    adv_all.append(adv)
                    ret_all.append(adv + V)
                    rt_all.append(Rt)
                    rs_all.append(rs)
                    se_all += se
                    for e in eps:
                        ep_n.append(e[0])
                        ep_d.append(e[1])
                        if e[2]:
                            ep_w.append(e[0])
                            ep_c.setdefault(e[3], []).append(e[0])
            Ob = zn(np.concatenate(obs_all))
            Ac = torch.tensor(np.concatenate(act_all), dtype=torch.float32, device=dev)
            Lp = torch.tensor(np.concatenate(lp_all), dtype=torch.float32, device=dev)
            Ad = torch.tensor(np.concatenate(adv_all), dtype=torch.float32, device=dev)
            Rt_ = torch.tensor(np.concatenate(ret_all), dtype=torch.float32, device=dev)
            Ad = (Ad - Ad.mean()) / (Ad.std() + 1e-8)
            N = len(Ob)
            d_exp = d_our = 0.0
            for ep in range(a.epochs):
                perm = torch.randperm(N, device=dev)
                for b0 in range(0, N, a.mb):
                    idx = perm[b0:b0 + a.mb]
                    m = actor(Ob[idx])
                    std = torch.exp(log_std)
                    lp = (-0.5 * (((Ac[idx] - m) / std) ** 2).sum(-1) - log_std.sum() - 0.5 * n_act * np.log(2 * np.pi))
                    ratio = torch.exp(lp - Lp[idx])
                    loss_a = -torch.min(ratio * Ad[idx], torch.clamp(ratio, 1 - a.clip, 1 + a.clip) * Ad[idx]).mean()
                    loss_a = loss_a + 10.0 * (torch.relu(m.abs() - 1.0) ** 2).sum(-1).mean()
                    opt_a.zero_grad()
                    loss_a.backward()
                    nn.utils.clip_grad_norm_(list(actor.parameters()) + [log_std], 1.0)
                    opt_a.step()
                    v = critic(Ob[idx]).squeeze(-1)
                    loss_c = ((v - Rt_[idx]) ** 2).mean()
                    opt_c.zero_grad()
                    loss_c.backward()
                    nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                    opt_c.step()
                    # DISCRIMINATOR: clips -> +1, ours -> -1 (least squares), gradient penalty on the clips
                    ei = torch.randint(0, len(Et), (len(idx),), device=dev)
                    xe = Et[ei].clone().requires_grad_(True)
                    xo = Am[idx]
                    de = disc(xe).squeeze(-1)
                    do = disc(xo).squeeze(-1)
                    g = torch.autograd.grad(de.sum(), xe, create_graph=True)[0]
                    loss_d = ((de - 1) ** 2).mean() + ((do + 1) ** 2).mean() + a.gp * (g ** 2).sum(-1).mean()
                    opt_d.zero_grad()
                    loss_d.backward()
                    opt_d.step()
                    d_exp, d_our = float(de.mean().detach()), float(do.mean().detach())
            with torch.no_grad():
                log_std.clamp_(-3.0, float(np.log(a.max_std)))
            total += N
            dt = time.time() - t0
            ml = np.mean(ep_n) * H if ep_n else float('nan')
            fall = np.mean(ep_d) if ep_d else float('nan')
            sea = np.mean([x[0] for x in se_all]) if se_all else float('nan')
            mw = np.mean(ep_w) * H if ep_w else float('nan')
            cmin = min(cur_s.values()) if isinstance(cur_s, dict) else cur_s
            print(f"{it:5d} | {total / 1e6:6.2f}M | {ml:8.2f} | {fall:5.0%} | {mw:12.2f} | {cmin:7.2f} | {np.mean(np.concatenate(rt_all)):6.3f} | "
                  f"{np.mean(np.concatenate(rs_all)):7.3f} | {sea:13.2f} | {d_exp:6.2f} / {d_our:5.2f} | {push:6.0f} | "
                  f"{float(torch.exp(log_std).detach().mean()):.2f} | {N / dt:5.0f}", flush=True)
            ck = {'actor': actor.state_dict(), 'critic': critic.state_dict(), 'disc': disc.state_dict(),
                  'log_std': log_std.detach(), 'mu': mu, 'var': var, 'cnt': cnt, 'it': it, 'push': push,
                  'n_obs': n_obs, 'n_act': n_act, 'hid': a.hid, 'amu': amu, 'asd': asd, 'cur_s': cur_s, 'v_max': V_MAX, 'goal_fixed': True,
                  'hits': HITS, 'fall': FALL}
            torch.save(ck, f'{OUTD}/latest.tmp')
            for _try in range(50):
                try:
                    os.replace(f'{OUTD}/latest.tmp', f'{OUTD}/latest.pt')   # never a half-written checkpoint
                    break
                except PermissionError:
                    time.sleep(0.2)     # another program is reading latest.pt (a copy, a test): try again
            if it % 25 == 0:
                torch.save(ck, f'{OUTD}/iter{it:05d}.pt')
            with open(f'{OUTD}/progress.csv', 'a') as f_:
                f_.write(f'{it},{total},{ml},{fall},{np.mean(np.concatenate(rt_all))},{np.mean(np.concatenate(rs_all))},'
                         f'{sea},{d_exp},{d_our},{push},{float(torch.exp(log_std).mean())},{time.time() - t_start}\n')
            # speed curriculum: walking starts get faster once he keeps walking-start trials up
            # PER-CLIP speed curriculum: a moving clip's starts speed up while its trials stay up (> cur_need s),
            # slow down again while they fail fast (< cur_low s) - the hard ones (backwards, running) get easier starts
            if WALK and isinstance(cur_s, dict):
                for cn, tl in ep_c.items():
                    if len(tl) < 3 or cn not in cur_s:
                        continue
                    m_ = np.mean(tl) * H
                    if m_ > a.cur_need and cur_s[cn] < 1.0:
                        cur_s[cn] = min(1.0, cur_s[cn] + 0.05)
                    elif m_ < a.cur_low and cur_s[cn] > a.cur_s0:
                        cur_s[cn] = max(a.cur_s0, cur_s[cn] - 0.05)
                if it % 10 == 0:
                    print('       speed fraction per clip: ' + ', '.join(f'{k} {v:.2f}' for k, v in sorted(cur_s.items())), flush=True)
            if ml > 8.0 and fall < 0.1 and not (HITS or FALL):
                push = max(push * 1.05, 40.0) if push > 0 else 40.0
            # train.ps1 stop / pause: flag files, checked between iterations (latest.pt is saved)
            if os.path.exists(f'{OUTD}/STOP'):
                os.remove(f'{OUTD}/STOP')
                print(f'STOPPED cleanly after iteration {it} ({OUTD}/latest.pt) - resume: train.ps1 start', flush=True)
                break
            if os.path.exists(f'{OUTD}/PAUSE'):
                print(f'PAUSED after iteration {it} - train.ps1 resume to continue', flush=True)
                while os.path.exists(f'{OUTD}/PAUSE') and not os.path.exists(f'{OUTD}/STOP'):
                    time.sleep(1)
                print('resumed', flush=True)


def evaluate(path, seconds=10.0):
    """the trained net on fixed goals: stand, walk forward / back / sideways"""
    import torch
    ck = torch.load(path, map_location='cpu', weights_only=False)
    sdict = ck['actor']
    keys = sorted({k.split('.')[0] for k in sdict.keys()}, key=int)
    layers = [(sdict[f'{k}.weight'].numpy().T.astype(np.float64), sdict[f'{k}.bias'].numpy().astype(np.float64)) for k in keys]
    mu, sd = ck['mu'], np.sqrt(ck['var']) + 1e-3
    env = AmpEnv(['idle'], 3)
    print('| goal | stayed up s | mean speed m/s (goal) | speed err m/s |')
    print('|---|---|---|---|')
    for gname, g in (('stand', (0, 0)), ('walk forward 1.0', (0, 1.0)), ('walk back 0.6', (0, -0.6)),
                     ('sidestep right 0.6', (0.6, 0)), ('walk forward 1.5', (0, 1.5))):
        env.reset()
        env.f = 0
        env.set_state(0)
        env.goal = np.array(g, float)
        env.goal_t = 1e9
        o = env.obs()
        sp, er, n = [], [], 0
        while n < seconds * 60:
            o, r, dead, trunc, info = env.step(ft.mlp_np(np.clip((o - mu) / sd, -5, 5), layers))
            n += 1
            if info:
                sp.append(info['speed'])
                er.append(info['speed_err'])
            if dead:
                break
        print(f"| {gname} | {n * H:.1f} | {np.mean(sp[60:]) if len(sp) > 60 else float('nan'):.2f} ({np.linalg.norm(g):.1f}) | {np.mean(er):.2f} |", flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--iters', type=int, default=100000)
    ap.add_argument('--workers', type=int, default=max(os.cpu_count() - 1, 1))
    ap.add_argument('--steps', type=int, default=1024)
    ap.add_argument('--hid', type=int, default=512)
    ap.add_argument('--dhid', type=int, default=512)
    ap.add_argument('--lr_a', type=float, default=5e-5)
    ap.add_argument('--lr_c', type=float, default=3e-4)
    ap.add_argument('--lr_d', type=float, default=1e-4)
    ap.add_argument('--gp', type=float, default=5.0)
    ap.add_argument('--gamma', type=float, default=0.99)
    ap.add_argument('--lam', type=float, default=0.95)
    ap.add_argument('--clip', type=float, default=0.2)
    ap.add_argument('--epochs', type=int, default=5)
    ap.add_argument('--mb', type=int, default=4096)
    ap.add_argument('--log_std', type=float, default=-1.0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--resume', default='')
    ap.add_argument('--set_std', type=float, default=0.0, help='on resume: set the exploration std (e.g. 0.12)')
    ap.add_argument('--eval', default='')
    ap.add_argument('--max_std', type=float, default=1.0, help='exploration std ceiling')
    ap.add_argument('--cur_s0', type=float, default=0.4, help='walking starts: initial fraction of the clip speed')
    ap.add_argument('--cur_need', type=float, default=6.0, help='walking-start survival (s) that raises the speed fraction')
    ap.add_argument('--stand', action='store_true', help='standing only (goal always stand; style from idle / walk_stop)')
    ap.add_argument('--walk', action='store_true', help='walking: goal = the start clip velocity; style from every upright clip')
    ap.add_argument('--trans', action='store_true', help='with --walk: the goal switches every 2-5 s')
    ap.add_argument('--cur_low', type=float, default=2.0, help='a clip whose walking-start trials last less (s) starts slower')
    ap.add_argument('--set', default=None, choices=list(SETS), help='a SPECIALIST: train on this clip set only')
    ap.add_argument('--hold', default=None, choices=('unarmed', 'pistol', 'rifle'), help='train with this weapon only')
    ap.add_argument('--out', default='amp', help='the run folder (checkpoints, progress, STOP / PAUSE flags)')
    ap.add_argument('--cur_reset', action='store_true', help='on resume: restart the speed curriculum at --cur_s0')
    ap.add_argument('--slope', type=float, default=0.0, help='slopes: max ground gradient per trial (0.3 = 17 deg); 30 pct stay flat')
    ap.add_argument('--hits', action='store_true', help='random hits (up to HIT_MAX N s) all through every trial, hit reactions')
    a = ap.parse_args()
    STAND = a.stand
    WALK = a.walk
    TRANS = a.trans
    HITS = a.hits
    FALL = a.set == 'fall'
    if a.eval:
        evaluate(a.eval)
    else:
        train(a)
