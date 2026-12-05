"""MOTION TRACKING on our Featherstone ragdoll - PPO (PyTorch) on the recorded clips (mocap/*.csv).

DeepMimic-style: every episode starts at a random frame of a random clip (reference state initialisation), on the
model that clip was measured on. The policy outputs RESIDUALS on top of the clip's joint targets (41 DOF) plus 6
muscle-stiffness groups (from 30 % tone); the solver tracks the targets implicitly. Reward: pose, joint speed,
feet / hands, pelvis. Early termination when the pelvis is > 25 cm or > 60 deg from the reference.

Simulation: fs_ref (the engine's twin) in worker processes; the learner runs on the GPU.

  python fs_track.py                 train (progress every iteration, checkpoints in tracking/)
  python fs_track.py --eval ckpt     evaluate a checkpoint on every clip
"""
import argparse
import os
import time
import numpy as np
import pandas as pd
from multiprocessing import Pool

import fs_ref as fs
import fs_joints as fj

H = 1 / 60
CLIPS = {'idle': 1.0, 'walk_fwd': 2.0, 'walk_back': 1.5, 'side_left': 1.5, 'side_right': 1.5,
         'stance_cycle': 1.0, 'turn': 1.0, 'walk_stop': 2.0, 'jump': 1.0,
         'crouch_idle': 1.0, 'crouch_down': 1.5, 'stand_up': 1.5, 'walk_crouch': 1.5, 'crouchwalk_stand': 1.5,
         **{f'crouch_{d}': 1.5 for d in ('fwd', 'back', 'left', 'right')},
         **{f'crouch_stop_{d}': 1.5 for d in ('fwd', 'back', 'left', 'right')},
         **{f'walk_stop_{d}': 1.5 for d in ('back', 'left', 'right')},
         **{f'run_{d}': 1.5 for d in ('fwd', 'back', 'left', 'right')}, 'sprint_fwd': 1.0}
# every clip is recorded per weapon: <motion>__unarmed / __pistol / __rifle, same weight per motion
CLIPS.update({f'{k}__{w}': v for k, v in list(CLIPS.items()) for w in ('unarmed', 'pistol', 'rifle')})
# only the clips recorded so far (mocap/<name>.csv)
CLIPS = {k: v for k, v in CLIPS.items() if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'mocap', k + '.csv'))}
GROUPS = {'legL': ('thighL', 'shinL', 'footL'), 'legR': ('thighR', 'shinR', 'footR'),
          'spine': ('spineLow', 'spineHigh', 'chest'), 'head': ('neck', 'head'),
          'armL': ('clavicleL', 'upperArmL', 'foreArmL', 'handL'), 'armR': ('clavicleR', 'upperArmR', 'foreArmR', 'handR')}
KMAX = {'thigh': 1500, 'shin': 1500, 'foot': 1200, 'spineLow': 1500, 'spineHigh': 1200, 'chest': 1000, 'neck': 150,
        'head': 80, 'clavicle': 150, 'upperArm': 150, 'foreArm': 60, 'hand': 15}
TMAX = {'thigh': 300, 'shin': 300, 'foot': 200, 'spineLow': 300, 'spineHigh': 250, 'chest': 200, 'neck': 50,
        'head': 30, 'clavicle': 80, 'upperArm': 100, 'foreArm': 60, 'hand': 10}
TONE = 0.3
RES_BALL = 0.4        # rad, residual range on 3-axis joints
RES_HINGE = 0.5
LOOK = 10             # frames ahead for the second reference
MAX_EP = 300          # steps (5 s)
END_POS = 0.25        # m, pelvis from the reference -> episode over
END_ANG = np.radians(60)


def key(name, table):
    return next(v for k, v in table.items() if name.startswith(k))


def qmul(a, b):
    return fs.qmul(a, b)


def qconj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=q.dtype)


def qangle(a, b):
    """angle between two unit quaternions"""
    d = abs(float(np.dot(a, b)))
    return 2 * np.arccos(min(d, 1.0))


def heading_rows(R):
    fx, fz = R[0, 2], R[2, 2]
    n = (fx * fx + fz * fz) ** 0.5
    if n < 1e-6:
        fx, fz, n = 0.0, 1.0, 1.0
    fx /= n
    fz /= n
    # rows: right = up x forward, up, forward
    return np.array([[fz, 0.0, -fx], [0.0, 1.0, 0.0], [fx, 0.0, fz]])


FACE_LINK = 'chest'   # the FACING frame of new nets: his chest's forward (the game turns the hips into a sidestep)


def face_loc(links, link=FACE_LINK):
    """his forward direction in a link's own frame, from the model's rest pose (feet and hips: fs_joints.body_frame)"""
    import fs_joints
    right, up, fwd = fs_joints.body_frame(links)
    i = [l.name for l in links].index(link)
    return np.asarray(links[i].rest_R, float).T @ fwd


def facing_rows(R_link, f_loc):
    """the facing frame's rows (right, up, forward) from a link's world rotation and his forward in that link's frame
    - heading_rows is the old pelvis-z frame (heading_rows(R) == facing_rows(R, (0, 0, 1)))"""
    f = R_link @ np.asarray(f_loc, float)
    fx, fz = f[0], f[2]
    n = (fx * fx + fz * fz) ** 0.5
    if n < 1e-6:
        fx, fz, n = 0.0, 1.0, 1.0
    fx /= n
    fz /= n
    return np.array([[fz, 0.0, -fx], [0.0, 1.0, 0.0], [fx, 0.0, fz]])


_REF_LINKS = None


def check_model(name, links, tol=0.02):
    """a clip's joint values only mean something in the model it was recorded in: refuse a clip recorded in another
    reference model than the one training / tools use (fs_joints.REF: ARAG_REF=sym or old)"""
    global _REF_LINKS
    if _REF_LINKS is None:
        _REF_LINKS = fs.load_model(fj.REF, dt=np.float64, joints=False)[0]
    d = max(float(np.abs(np.asarray(a.rr) - np.asarray(b.rr)).max() + np.abs(np.asarray(a.tree) - np.asarray(b.tree)).max())
            for a, b in zip(links, _REF_LINKS))
    if len(links) != len(_REF_LINKS) or d > tol:
        other = 'old' if fj.SYM else 'symmetric'
        raise ValueError(f'clip {name} was recorded in another reference model than {os.path.basename(fj.REF)} '
                         f'(differs by {d:.3f}) - probably the {other} one. Set ARAG_REF=' + ('old' if fj.SYM else 'sym')
                         + ' to use it, or re-record it: python jitterlab.py mocap --only ' + name
                         + (' --ref sym' if fj.SYM else ''))


class Clip:
    """one recorded clip on its own model: reference joint values, velocities, link world poses (FK)"""

    def __init__(self, name, clamp=None):
        """clamp: the anatomical joints (fs_joints.compute of the training model) to move every pose into the
        clinical ranges (the teacher: a spawn or a target past a limit is unreachable); None = as recorded"""
        self.name = name
        self.links, self.skin = fs.load_model(f'mocap/{name}_model.txt')
        check_model(name, self.links)
        df = pd.read_csv(f'mocap/{name}.csv')
        self.n = len(df)
        L = self.links
        self.joints = [i for i, l in enumerate(L) if l.jtype != 'free']
        self.root_q = df[['root.qw', 'root.qx', 'root.qy', 'root.qz']].to_numpy(np.float64)
        self.root_p = df[['root.px', 'root.py', 'root.pz']].to_numpy(np.float64)
        # the game's stance each frame (0 stand, 1 crouch, 2 prone; clips before the column: standing)
        self.stance = (df['ghost.stance'].to_numpy(np.float64) == 1).astype(np.float64) if 'ghost.stance' in df else np.zeros(len(df))
        # the CHARACTER (the game's soldier entity, recorder API 13): origin x / z relative to the start and forward as a
        # world yaw (atan2(x, z)); None for clips recorded before
        has_g = 'ghost.yaw' in df
        self.ghost_p = df[['ghost.px', 'ghost.pz']].to_numpy(np.float64) if has_g else None
        self.ghost_yaw = df['ghost.yaw'].to_numpy(np.float64) if has_g else None
        self.jq = {}
        for i in self.joints:
            l = L[i]
            if l.jtype == 'ball':
                q = df[[f'{l.name}.qw', f'{l.name}.qx', f'{l.name}.qy', f'{l.name}.qz']].to_numpy(np.float64)
                for k in range(1, len(q)):      # continuous sign
                    if np.dot(q[k], q[k - 1]) < 0:
                        q[k] = -q[k]
                self.jq[i] = q
            else:
                self.jq[i] = df[f'{l.name}.a'].to_numpy(np.float64)
        if clamp is not None:
            self.clamped = {}               # link name -> share of frames moved
            for i in self.joints:
                j = clamp[i]
                if j is None:
                    continue
                if L[i].jtype == 'ball':
                    q0 = self.jq[i]
                    q1 = np.array([fj.clamp_ball(qq, j) for qq in q0])
                    for k in range(1, len(q1)):
                        if np.dot(q1[k], q1[k - 1]) < 0:
                            q1[k] = -q1[k]
                    qn = q0 / np.linalg.norm(q0, axis=1, keepdims=True)
                    moved = 2 * np.arccos(np.clip(np.abs(np.sum(qn * q1, 1)), 0, 1)) > np.radians(0.1)
                else:
                    q1 = np.array([fj.clamp_hinge(a, j) for a in self.jq[i]])
                    moved = np.abs(q1 - self.jq[i]) > np.radians(0.1)
                if moved.any():
                    self.clamped[L[i].name] = float(moved.mean())
                self.jq[i] = q1
        # velocities (forward difference, child frame for balls)
        self.jv = {}
        for i in self.joints:
            l = L[i]
            if l.jtype == 'ball':
                q = self.jq[i]
                w = np.zeros((self.n, 3))
                for k in range(self.n - 1):
                    w[k] = fs.qlog(qmul(qconj(q[k]).astype(np.float32), q[k + 1].astype(np.float32))) / H
                w[-1] = w[-2]
                self.jv[i] = w
            else:
                a = self.jq[i]
                v = np.zeros(self.n)
                v[:-1] = np.diff(a) / H
                v[-1] = v[-2]
                self.jv[i] = v
        self.root_v = np.zeros((self.n, 3))
        self.root_v[:-1] = np.diff(self.root_p, axis=0) / H
        self.root_v[-1] = self.root_v[-2]
        self.root_w = np.zeros((self.n, 3))   # body frame
        for k in range(self.n - 1):
            self.root_w[k] = fs.qlog(qmul(qconj(self.root_q[k]).astype(np.float32), self.root_q[k + 1].astype(np.float32))) / H
        self.root_w[-1] = self.root_w[-2]
        # FK of every frame: link world rotations / origins, feet / hands centres
        sim = fs.Sim(L)
        self.rr = sim.rr
        self.rtree = sim.rtree
        names = [l.name for l in L]
        self.ee = [names.index(n) for n in ('footL', 'footR', 'handL', 'handR')]
        self.ee_p = np.zeros((self.n, 4, 3))
        self.R0 = np.zeros((self.n, 3, 3))
        for k in range(self.n):
            R, P = self.fk(k)
            self.R0[k] = R[0]
            for e, li in enumerate(self.ee):
                self.ee_p[k, e] = P[li] + R[li] @ L[li].com
        self.mass = np.array([l.mass for l in L])

    def fk(self, k):
        L = self.links
        R = [None] * len(L)
        P = [None] * len(L)
        for i, l in enumerate(L):
            if i == 0:
                R[i] = fs.qrot(self.root_q[k].astype(np.float32)).astype(np.float64)
                P[i] = self.root_p[k]
            else:
                Rq = fs.qrot(self.jq[i][k].astype(np.float32)) if l.jtype == 'ball' else fs.axis_rot(l.axis, np.float32(self.jq[i][k]), np.float32)
                R[i] = R[l.parent] @ self.rr[i] @ Rq
                P[i] = P[l.parent] + R[l.parent] @ self.rtree[i]
        return R, P


def qmul_v(a, b):
    """row-wise quaternion product (k,4) x (k,4)"""
    w1, x1, y1, z1 = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    w2, x2, y2, z2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], 1)


def qlog_v(q):
    q = np.where(q[:, :1] < 0, -q, q)
    s = np.linalg.norm(q[:, 1:], axis=1)
    k = np.where(s < 1e-9, 2.0, 2 * np.arctan2(s, q[:, 0]) / np.maximum(s, 1e-12))
    return q[:, 1:] * k[:, None]


def qexp_v(rv):
    th = np.linalg.norm(rv, axis=1)
    half = th / 2
    k = np.where(th < 1e-9, 0.5, np.sin(half) / np.maximum(th, 1e-12))
    return np.concatenate([np.cos(half)[:, None], rv * k[:, None]], 1)


class Env:
    """one simulated soldier tracking clips (compiled solver, vectorised joints).
    Joint blocks everywhere (obs, actions): the 3-axis joints first (link order), then the hinges (link order)."""

    def __init__(self, names, seed):
        import fs_nb
        self.rng = np.random.default_rng(seed)
        self.clips = [Clip(n) for n in names]
        self.weights = np.array([CLIPS[n] for n in names])
        self.weights /= self.weights.sum()
        c0 = self.clips[0]
        L0 = c0.links
        self.balls = np.array([i for i, l in enumerate(L0) if l.jtype == 'ball'])
        self.hinges = np.array([i for i, l in enumerate(L0) if l.jtype == 'rev'])
        self.joints = np.concatenate([self.balls, self.hinges])
        self.nb, self.nh = len(self.balls), len(self.hinges)
        self.ndof = 3 * self.nb + self.nh
        nl = len(L0)
        names_l = [l.name for l in L0]
        self.group = np.zeros(nl, np.int64)
        for gi, (g, mem) in enumerate(GROUPS.items()):
            for m in mem:
                self.group[names_l.index(m)] = gi
        self.kmax = np.array([key(l.name, KMAX) if l.jtype != 'free' else 0 for l in L0], float)
        tmax = np.array([key(l.name, TMAX) if l.jtype != 'free' else 0 for l in L0], float)
        self.chest = names_l.index('chest')
        self.n_act = self.ndof + len(GROUPS)
        self.sims = []
        for c in self.clips:
            sim = fs_nb.NbSim(c.links, H, skin=c.skin)
            sim.tmax[:] = tmax
            self.sims.append(sim)
            c.Qb = np.stack([c.jq[i] for i in self.balls], 1)
            c.Wb = np.stack([c.jv[i] for i in self.balls], 1)
            c.Ah = np.stack([c.jq[i] for i in self.hinges], 1)
            c.Vh = np.stack([c.jv[i] for i in self.hinges], 1)
            c.RVb = np.stack([qlog_v(c.Qb[:, b]) for b in range(self.nb)], 1)
            c.ee_com = np.array([c.links[li].com for li in c.ee])
        self.push = 0.0
        self.reset()
        self.n_obs = len(self.obs())

    def reset(self):
        ci = self.rng.choice(len(self.clips), p=self.weights)
        self.c = self.clips[ci]
        self.sim = self.sims[ci]
        self.f = int(self.rng.integers(0, max(self.c.n - 30, 1)))
        self.t = 0
        self.set_state(self.f)
        self.push_t = self.rng.uniform(0.3, 4.0) if self.push > 0 else 1e9
        self.push_dir = self.rng.uniform(0, 2 * np.pi)
        return self.obs()

    def set_state(self, f):
        c, s = self.c, self.sim
        s.q[0] = c.root_q[f]
        s.pos[:] = c.root_p[f]
        R0 = fs.qrot(c.root_q[f].astype(np.float32)).astype(np.float64)
        s.qd[:] = 0
        s.qd[0, :3] = c.root_w[f]
        s.qd[0, 3:] = R0.T @ c.root_v[f]
        s.q[self.balls] = c.Qb[f]
        s.qd[self.balls, :3] = c.Wb[f]
        s.q[self.hinges, 0] = c.Ah[f]
        s.qd[self.hinges, 0] = c.Vh[f]
        s.reset_contacts()
        s.ext[:] = 0
        s.fn[:] = 0
        self.R, self.P = s.fk()

    def obs(self):
        c, s = self.c, self.sim
        R, P = self.R, self.P
        Hd = heading_rows(R[0])
        k1 = min(self.f + 1, c.n - 1)
        k2 = min(self.f + LOOK, c.n - 1)
        w = R[0] @ s.qd[0, :3]
        v = R[0] @ s.qd[0, 3:]
        ang = np.concatenate([qlog_v(s.q[self.balls]).ravel(), s.q[self.hinges, 0]])
        vel = np.concatenate([s.qd[self.balls, :3].ravel(), s.qd[self.hinges, 0]])
        r1 = np.concatenate([c.RVb[k1].ravel(), c.Ah[k1]])
        r2 = np.concatenate([c.RVb[k2].ravel(), c.Ah[k2]])
        Rr1 = c.R0[k1]
        hr = heading_rows(Rr1)
        dh = np.arctan2(np.cross(Hd[2], hr[2])[1], np.dot(Hd[2], hr[2]))
        ee_now = P[c.ee[:2]] + np.einsum('kij,kj->ki', R[c.ee[:2]], c.ee_com[:2])
        o = [np.array([P[0][1]]), Hd @ R[0][:, 1], Hd @ R[0][:, 2], Hd @ v, Hd @ w, ang, vel * 0.1, r1,
             np.array([c.root_p[k1][1]]), Hd @ Rr1[:, 1], Hd @ c.root_v[k1], np.array([np.sin(dh), np.cos(dh)]),
             Hd @ (c.root_p[k1] - P[0]), r2, Hd @ (c.root_p[k2] - P[0]),
             Hd @ (c.ee_p[k1, 0] - ee_now[0]), Hd @ (c.ee_p[k1, 1] - ee_now[1])]
        return np.concatenate(o).astype(np.float32)

    def step(self, a):
        c, s = self.c, self.sim
        a = np.clip(a, -1, 1)
        k1 = min(self.f + 1, c.n - 1)
        stiff = np.clip(TONE + (1 - TONE) * a[self.ndof:], 0.05, 1.0)
        kp = self.kmax * stiff[self.group]
        s.kp[:] = kp[:, None]
        s.kd[:] = (0.08 * kp + 2)[:, None]
        s.kp[0] = 0
        s.kd[0] = 0
        rv = a[:3 * self.nb].reshape(self.nb, 3) * RES_BALL
        s.qt[self.balls] = qmul_v(c.Qb[k1], qexp_v(rv))
        s.angt[self.hinges] = c.Ah[k1] + a[3 * self.nb:self.ndof] * RES_HINGE
        tt = self.t * H
        s.ext[:] = 0
        if self.push > 0 and self.push_t <= tt < self.push_t + 0.1:
            s.ext[self.chest] = np.array([np.cos(self.push_dir), 0, np.sin(self.push_dir)]) * self.push
        s.step()
        self.f += 1
        self.t += 1
        self.R, self.P = s.fk()
        if not np.all(np.isfinite(self.P[0])):
            return self.obs() * 0, 0.0, True, False, {}
        r, info = self.reward()
        dead = info['pos_err'] > END_POS or info['ang_err'] > END_ANG
        trunc = (not dead) and (self.t >= MAX_EP or self.f >= c.n - 1)
        if dead:
            r = 0.0
        return self.obs(), r, dead, trunc, info

    def reward(self):
        c, s = self.c, self.sim
        f = self.f
        R, P = self.R, self.P
        d = np.abs(np.sum(s.q[self.balls] * c.Qb[f], axis=1))
        pose = float(np.sum((2 * np.arccos(np.minimum(d, 1.0))) ** 2) + np.sum((s.q[self.hinges, 0] - c.Ah[f]) ** 2))
        vel = float(np.sum((s.qd[self.balls, :3] - c.Wb[f]) ** 2) + np.sum((s.qd[self.hinges, 0] - c.Vh[f]) ** 2))
        ee_now = P[c.ee] + np.einsum('kij,kj->ki', R[c.ee], c.ee_com)
        dd = np.sum((ee_now - c.ee_p[f]) ** 2, axis=1)
        ee = float(dd[0] + dd[1] + 0.3 * (dd[2] + dd[3]))
        pos_err = float(np.linalg.norm(P[0] - c.root_p[f]))
        ang_err = qangle(s.q[0], c.root_q[f])
        r_p = np.exp(-2.0 * pose)
        r_v = np.exp(-0.05 * vel)
        r_e = np.exp(-20.0 * ee)
        r_c = np.exp(-10.0 * pos_err ** 2 - 2.0 * ang_err ** 2)
        r = 0.45 * r_p + 0.1 * r_v + 0.25 * r_e + 0.2 * r_c
        return float(r), {'pose': pose, 'ee': ee, 'pos_err': pos_err, 'ang_err': ang_err}


# -- workers -------------------------------------------------------------------------------------
W = {}


def w_init(names, seed):
    W['env'] = Env(names, seed + os.getpid())
    W['obs'] = W['env'].reset()
    W['ep_r'] = 0.0
    W['ep_n'] = 0


def mlp_np(x, layers):
    for i, (Wt, b) in enumerate(layers):
        x = x @ Wt + b
        if i < len(layers) - 1:
            x = np.tanh(x)
    return x


def w_rollout(args):
    layers, log_std, mu, sd, n_steps, push = args
    env = W['env']
    env.push = push
    std = np.exp(log_std)
    O, A, LP, Rw, D, T, Lst = [], [], [], [], [], [], []
    eps = []
    infos = {'pose': 0.0, 'ee': 0.0, 'pos_err': 0.0, 'n': 0}
    obs = W['obs']
    for _ in range(n_steps):
        z = np.clip((obs - mu) / sd, -5, 5)
        m = mlp_np(z, layers)
        a = m + std * env.rng.standard_normal(m.shape)
        lp = float(-0.5 * np.sum(((a - m) / std) ** 2) - np.sum(log_std) - 0.5 * len(m) * np.log(2 * np.pi))
        nobs, r, dead, trunc, info = env.step(a)
        O.append(obs)
        A.append(a)
        LP.append(lp)
        Rw.append(r)
        D.append(dead)
        T.append(trunc)
        W['ep_r'] += r
        W['ep_n'] += 1
        if info:
            for kk in ('pose', 'ee', 'pos_err'):
                infos[kk] += info[kk]
            infos['n'] += 1
        if dead or trunc:
            Lst.append(nobs)          # the observation to bootstrap from (truncation)
            eps.append((W['ep_r'], W['ep_n'], env.c.name, bool(dead)))
            W['ep_r'] = 0.0
            W['ep_n'] = 0
            obs = env.reset()
        else:
            Lst.append(None)
            obs = nobs
    W['obs'] = obs
    return (np.array(O), np.array(A), np.array(LP), np.array(Rw), np.array(D), np.array(T),
            [x for x in Lst], obs, eps, infos)


# -- learner -------------------------------------------------------------------------------------
def train(a):
    import torch
    import torch.nn as nn
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    names = list(CLIPS.keys())
    probe = Env(names, 0)
    n_obs, n_act = probe.n_obs, probe.n_act
    del probe
    os.makedirs('tracking', exist_ok=True)

    def mlp(i, o, hid):
        return nn.Sequential(nn.Linear(i, hid), nn.Tanh(), nn.Linear(hid, hid), nn.Tanh(), nn.Linear(hid, o))

    actor = mlp(n_obs, n_act, a.hid).to(dev)
    with torch.no_grad():
        actor[-1].weight.mul_(0.01)
        actor[-1].bias.zero_()
    critic = mlp(n_obs, 1, a.hid).to(dev)
    log_std = torch.full((n_act,), a.log_std, device=dev, requires_grad=True)
    opt_a = torch.optim.Adam(list(actor.parameters()) + [log_std], lr=a.lr_a)
    opt_c = torch.optim.Adam(critic.parameters(), lr=a.lr_c)
    mu = np.zeros(n_obs)
    var = np.ones(n_obs)
    cnt = 1e-4
    it0 = 0
    push = 0.0
    best = -1
    if a.resume and os.path.exists(a.resume):
        ck = torch.load(a.resume, map_location=dev)
        actor.load_state_dict(ck['actor'])
        critic.load_state_dict(ck['critic'])
        with torch.no_grad():
            log_std.copy_(ck['log_std'])
        mu, var, cnt, it0, push = ck['mu'], ck['var'], ck['cnt'], ck['it'] + 1, ck.get('push', 0.0)
        print(f'resumed {a.resume} at iteration {it0}', flush=True)

    def np_layers():
        out = []
        for m in actor:
            if isinstance(m, nn.Linear):
                out.append((m.weight.detach().cpu().numpy().T.astype(np.float64), m.bias.detach().cpu().numpy().astype(np.float64)))
        return out

    print(f'TRACKING: {len(names)} clips, obs {n_obs}, actions {n_act}, MLP {a.hid}x2, {a.workers} workers x {a.steps} steps, device {dev}', flush=True)
    print(' iter |  steps  | ep len s | reward/step | pose err | feet err cm | pelvis err cm | done by fall | push N | std  |  sps  | clips (mean ep s)', flush=True)
    total = 0
    t_start = time.time()
    with Pool(a.workers, initializer=w_init, initargs=(names, a.seed)) as pool:
        for it in range(it0, a.iters):
            t0 = time.time()
            sd = np.sqrt(var) + 1e-3
            layers = np_layers()
            ls = log_std.detach().cpu().numpy().astype(np.float64)
            res = pool.map(w_rollout, [(layers, ls, mu, sd, a.steps, push)] * a.workers)
            O = np.concatenate([r[0] for r in res])
            # observation statistics (Welford-style batch merge)
            bm, bv, bn = O.mean(0), O.var(0), len(O)
            delta = bm - mu
            tot = cnt + bn
            mu = mu + delta * bn / tot
            var = (var * cnt + bv * bn + delta ** 2 * cnt * bn / tot) / tot
            cnt = tot
            # advantages per worker (GAE), bootstrap at truncation and at the rollout end
            obs_all, act_all, lp_all, adv_all, ret_all = [], [], [], [], []
            ep_r, ep_n, ep_c, ep_d = [], [], [], []
            inf = {'pose': 0.0, 'ee': 0.0, 'pos_err': 0.0, 'n': 0}
            with torch.no_grad():
                for (Ob, Ac, Lp, Rw, Dn, Tr, Ls, last, eps, infos) in res:
                    zn = lambda x: torch.tensor(np.clip((x - mu) / sd, -5, 5), dtype=torch.float32, device=dev)
                    V = critic(zn(Ob)).squeeze(-1).cpu().numpy()
                    Vlast = critic(zn(last[None])).item()
                    n = len(Rw)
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
                    for e in eps:
                        ep_r.append(e[0])
                        ep_n.append(e[1])
                        ep_c.append(e[2])
                        ep_d.append(e[3])
                    for kk in inf:
                        inf[kk] += infos[kk]
            Ob = torch.tensor(np.clip((np.concatenate(obs_all) - mu) / sd, -5, 5), dtype=torch.float32, device=dev)
            Ac = torch.tensor(np.concatenate(act_all), dtype=torch.float32, device=dev)
            Lp = torch.tensor(np.concatenate(lp_all), dtype=torch.float32, device=dev)
            Ad = torch.tensor(np.concatenate(adv_all), dtype=torch.float32, device=dev)
            Rt = torch.tensor(np.concatenate(ret_all), dtype=torch.float32, device=dev)
            Ad = (Ad - Ad.mean()) / (Ad.std() + 1e-8)
            N = len(Ob)
            for ep in range(a.epochs):
                perm = torch.randperm(N, device=dev)
                for b0 in range(0, N, a.mb):
                    idx = perm[b0:b0 + a.mb]
                    m = actor(Ob[idx])
                    std = torch.exp(log_std)
                    lp = (-0.5 * (((Ac[idx] - m) / std) ** 2).sum(-1) - log_std.sum() - 0.5 * n_act * np.log(2 * np.pi))
                    ratio = torch.exp(lp - Lp[idx])
                    s1 = ratio * Ad[idx]
                    s2 = torch.clamp(ratio, 1 - a.clip, 1 + a.clip) * Ad[idx]
                    # keep the means inside the action box (a soft bound)
                    bound = (torch.relu(m.abs() - 1.0) ** 2).sum(-1).mean()
                    loss_a = -torch.min(s1, s2).mean() + 10.0 * bound
                    opt_a.zero_grad()
                    loss_a.backward()
                    nn.utils.clip_grad_norm_(list(actor.parameters()) + [log_std], 1.0)
                    opt_a.step()
                    v = critic(Ob[idx]).squeeze(-1)
                    loss_c = ((v - Rt[idx]) ** 2).mean()
                    opt_c.zero_grad()
                    loss_c.backward()
                    nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                    opt_c.step()
            with torch.no_grad():
                log_std.clamp_(-3.0, 0.0)
            total += N
            dt = time.time() - t0
            mean_len = np.mean(ep_n) * H if ep_n else float('nan')
            fall = np.mean(ep_d) if ep_d else float('nan')
            per = {}
            for cn, n_ in zip(ep_c, ep_n):
                per.setdefault(cn, []).append(n_ * H)
            pc = ' '.join(f'{k[:6]} {np.mean(v):.1f}' for k, v in sorted(per.items()))
            ni = max(inf['n'], 1)
            print(f"{it:5d} | {total / 1e6:6.2f}M | {mean_len:8.2f} | {np.mean(np.concatenate([r[3] for r in res])):11.3f} | "
                  f"{inf['pose'] / ni:8.3f} | {100 * np.sqrt(inf['ee'] / ni):11.1f} | {100 * inf['pos_err'] / ni:13.1f} | {fall:12.0%} | "
                  f"{push:6.0f} | {float(torch.exp(log_std).mean()):.2f} | {N / dt:5.0f} | {pc}", flush=True)
            ck = {'actor': actor.state_dict(), 'critic': critic.state_dict(), 'log_std': log_std.detach(),
                  'mu': mu, 'var': var, 'cnt': cnt, 'it': it, 'push': push, 'n_obs': n_obs, 'n_act': n_act, 'hid': a.hid}
            torch.save(ck, 'tracking/latest.pt')
            if it % 25 == 0:
                torch.save(ck, f'tracking/iter{it:05d}.pt')
            # curriculum: once episodes run long and rarely fall, add shoves (and grow them)
            if mean_len > 3.5 and fall < 0.15:
                push = max(push * 1.05, 40.0) if push > 0 else 40.0
            if mean_len > best:
                best = mean_len
                torch.save(ck, 'tracking/best.pt')
            with open('tracking/progress.csv', 'a') as f_:
                f_.write(f'{it},{total},{mean_len},{np.mean(np.concatenate([r[3] for r in res]))},{inf["pose"] / ni},'
                         f'{np.sqrt(inf["ee"] / ni)},{inf["pos_err"] / ni},{fall},{push},{float(torch.exp(log_std).mean())},{time.time() - t_start}\n')


def evaluate(path):
    import torch
    ck = torch.load(path, map_location='cpu', weights_only=False)
    names = list(CLIPS.keys())
    layers = []
    sd_ = ck['actor']
    keys = sorted({k.split('.')[0] for k in sd_.keys()}, key=int)
    for k in keys:
        layers.append((sd_[f'{k}.weight'].numpy().T.astype(np.float64), sd_[f'{k}.bias'].numpy().astype(np.float64)))
    mu, sd = ck['mu'], np.sqrt(ck['var']) + 1e-3
    print('| clip | tracked s (of) | pose err | feet err cm | pelvis err cm | ended by |')
    print('|---|---|---|---|---|---|')
    for nm in names:
        env = Env([nm], 1)
        env.reset()
        env.f = 0
        env.t = 0
        env.set_state(0)
        steps = 0
        pe = []
        fe = []
        pp = []
        why = 'clip end'
        o = env.obs()
        while True:
            m = mlp_np(np.clip((o - mu) / sd, -5, 5), layers)
            o, r, dead, trunc, info = env.step(m)
            steps += 1
            if info:
                pe.append(info['pose'])
                fe.append(info['ee'])
                pp.append(info['pos_err'])
            if dead:
                why = 'FELL / lost track'
                break
            if env.f >= env.c.n - 1:
                break
        print(f"| {nm} | {steps * H:.1f} ({env.c.n * H:.1f}) | {np.mean(pe):.3f} | {100 * np.sqrt(np.mean(fe)):.1f} | {100 * np.mean(pp):.1f} | {why} |", flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--iters', type=int, default=100000)
    ap.add_argument('--workers', type=int, default=max(os.cpu_count() - 1, 1))
    ap.add_argument('--steps', type=int, default=1024)
    ap.add_argument('--hid', type=int, default=256)
    ap.add_argument('--lr_a', type=float, default=1e-4)
    ap.add_argument('--lr_c', type=float, default=5e-4)
    ap.add_argument('--gamma', type=float, default=0.95)
    ap.add_argument('--lam', type=float, default=0.95)
    ap.add_argument('--clip', type=float, default=0.2)
    ap.add_argument('--epochs', type=int, default=5)
    ap.add_argument('--mb', type=int, default=4096)
    ap.add_argument('--log_std', type=float, default=-1.0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--resume', default='')
    ap.add_argument('--eval', default='')
    a = ap.parse_args()
    if a.eval:
        evaluate(a.eval)
    else:
        train(a)
