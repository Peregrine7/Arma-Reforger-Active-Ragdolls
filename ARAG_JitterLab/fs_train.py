"""ARS balance training on the Featherstone ragdoll (fs_ref) - the Python prototype.

MUSCLES in joint space: for every joint the policy sets a TARGET (offset from the take-over pose) and, per muscle
group, a STIFFNESS level (5..100 % of the joint's max). The solver tracks them implicitly (stable at any gain);
torque is capped per joint (muscle strength). Nothing hand-designed decides the balance: the policy does.

  python fs_train.py --gens 30                      (the reference 20-body model)
  python fs_train.py --model <profile>/fs_model.txt (the soldier's model exported by the engine)
"""
import argparse
import json
import os
import time
import numpy as np
from multiprocessing import Pool

import fs_ref as fs

GROUPS = {'legL': ('thighL', 'shinL', 'footL'), 'legR': ('thighR', 'shinR', 'footR'),
          'spine': ('spineLow', 'spineHigh', 'chest'), 'head': ('neck', 'head'),
          'armL': ('clavicleL', 'upperArmL', 'foreArmL', 'handL'), 'armR': ('clavicleR', 'upperArmR', 'foreArmR', 'handR')}
KMAX = {'thigh': 1500, 'shin': 1500, 'foot': 1200, 'spineLow': 1500, 'spineHigh': 1200, 'chest': 1000, 'neck': 150,
        'head': 80, 'clavicle': 150, 'upperArm': 150, 'foreArm': 60, 'hand': 15}
TMAX = {'thigh': 300, 'shin': 300, 'foot': 200, 'spineLow': 300, 'spineHigh': 250, 'chest': 200, 'neck': 50,
        'head': 30, 'clavicle': 80, 'upperArm': 100, 'foreArm': 60, 'hand': 10}
BALL_RANGE = 0.5      # rad, target offsets the policy can ask for
HINGE_RANGE = 0.7
DUR = 8.0             # long enough that a slow collapse costs: he must keep standing
SHOVE_T = (0.5, 6.0)  # the shove comes at a random moment in this window
# what the policy CONTROLS (the balance chain first); every other joint holds its take-over pose at full stiffness
SCOPES = {'balance': ('thighL', 'shinL', 'footL', 'thighR', 'shinR', 'footR', 'spineLow', 'spineHigh', 'chest'),
          'all': None}
SCOPE = 'all'        # the net controls EVERY joint
TONE = 0.3           # muscle tone at a 0 output (fraction of each joint's max); the net learns up / down from it
H = 1 / 60
CLIP = 5.0          # normalised inputs clipped (the engine does the same)
SD_FLOOR = 0.05     # a near-constant input must not blow the search up


def key(name, table):
    return next(v for k, v in table.items() if name.startswith(k))


class Body:
    """the model + the policy's view of it"""

    def __init__(self, model_path=None):
        if model_path:
            self.links, self.skin = fs.load_model(model_path)
        else:
            self.links, self.skin = fs.build_20body(), 0.003
        self.names = [l.name for l in self.links]
        allj = [i for i, l in enumerate(self.links) if l.jtype != 'free']
        want = SCOPES[SCOPE]
        self.joints = [i for i in allj if want is None or self.names[i] in want]      # controlled, link order
        self.held = [i for i in allj if i not in self.joints]
        self.ndof = sum(3 if self.links[i].jtype == 'ball' else 1 for i in self.joints)
        # stiffness groups: those with a controlled member, in GROUPS order
        self.gnames = [g for g, mem in GROUPS.items() if any(self.names[i] in mem for i in self.joints)]
        self.group_of = {}
        for gi, g in enumerate(self.gnames):
            for m in GROUPS[g]:
                if m in self.names:
                    self.group_of[self.names.index(m)] = gi
        self.n_act = self.ndof + len(self.gnames)
        self.feet = [self.names.index('footL'), self.names.index('footR')]
        self.chest = self.names.index('chest') if 'chest' in self.names else 0
        self.mass = np.array([l.mass for l in self.links])
        self.n_obs = 3 + 3 + 3 + 3 + 3 + 2 + self.ndof * 2


def make_sim(body, seed):
    links = body.links
    for l in links:
        if l.jtype != 'free':
            nd = 3 if l.jtype == 'ball' else 1
            l.kpv = np.zeros(nd, dtype=np.float32)
            l.kdv = np.zeros(nd, dtype=np.float32)
            l.tmax = key(l.name, TMAX)
    for i in body.held:
        # not controlled: hold the take-over pose at full stiffness
        l = links[i]
        km = key(l.name, KMAX)
        l.kpv[:] = km
        l.kdv[:] = 0.08 * km + 2
    sim = fs.Sim(links, np.float32, H, skin=body.skin)
    rng = np.random.default_rng(seed)
    for i in body.joints:
        sim.qd[i] = (sim.qd[i] + rng.normal(0, 0.03, sim.qd[i].shape)).astype(np.float32)
    return sim, rng


def heading(sim):
    """yaw-only frame of the pelvis (x right, z forward in his own sense)"""
    R0 = sim.R[0]
    f = R0[:, 2].copy()
    f[1] = 0
    if np.linalg.norm(f) < 1e-6:
        f = np.array([0, 0, 1.0])
    f /= np.linalg.norm(f)
    r = np.cross(np.array([0, 1.0, 0]), f)
    return np.stack([r, np.array([0, 1.0, 0]), f])      # rows: world -> heading


def observe(body, sim, prev_com):
    Hd = heading(sim)
    com_all = sim.world_points()
    com = (body.mass[:, None] * com_all).sum(0) / body.mass.sum()
    feet = com_all[body.feet]
    mid = feet.mean(0)
    comv = (com - prev_com) / H if prev_com is not None else np.zeros(3)
    up = sim.R[0][:, 1]
    cup = sim.R[body.chest][:, 1]
    w = sim.R[0] @ sim.qd[0][:3]
    fn = np.array([getattr(sim, 'link_fn', {}).get(i, 0.0) for i in body.feet]) / (body.mass.sum() * 9.81)
    ang = []
    vel = []
    for i in body.joints:
        l = body.links[i]
        if l.jtype == 'ball':
            ang.extend(fs.qlog(sim.q[i]))
            vel.extend(sim.qd[i])
        else:
            ang.append(float(sim.q[i]))
            vel.append(float(sim.qd[i][0]))
    rel = com - mid
    rel[1] = com[1] - mid[1]
    obs = np.concatenate([Hd @ up, Hd @ w, Hd @ rel, Hd @ comv, Hd @ cup, fn, ang, vel])
    return obs.astype(np.float64), com, mid, up


def apply_action(body, sim, a):
    a = np.clip(a, -1, 1)
    k = 0
    # stiffness: 0 output = TONE; +1 = full, down to 5 %
    stiff = np.clip(TONE + (1 - TONE) * a[body.ndof:], 0.05, 1.0)
    for i in body.joints:
        l = body.links[i]
        kmax = key(l.name, KMAX)
        frac = stiff[body.group_of.get(i, 0)]
        kp = kmax * frac
        if l.jtype == 'ball':
            rv = a[k:k + 3] * BALL_RANGE
            k += 3
            th = np.linalg.norm(rv)
            sim.qt[i] = np.array([1, 0, 0, 0], dtype=np.float32) if th < 1e-9 else \
                np.array([np.cos(th / 2), *(np.sin(th / 2) * rv / th)], dtype=np.float32)
            l.kpv[:] = kp
            l.kdv[:] = 0.08 * kp + 2
        else:
            sim.qt[i] = np.float32(a[k] * HINGE_RANGE)
            k += 1
            l.kpv[:] = kp
            l.kdv[:] = 0.08 * kp + 2
    return float(np.mean(stiff))


def episode(args):
    """one trial: returns (total reward, steps survived, obs samples for the normaliser)"""
    M, mu, sd, seed, shove = args
    bodies = WORKER['bodies']
    body = bodies[seed % len(bodies)]      # one of the take-over poses the engine exported
    sim, rng = make_sim(body, seed)
    ang = rng.uniform(0, 2 * np.pi)
    shove_dir = np.array([np.cos(ang), 0, np.sin(ang)], dtype=np.float32)
    shove_t = rng.uniform(*SHOVE_T)
    total = 0.0
    prev = None
    samples = []
    sim.step()
    y0 = sim.P[0][1]
    steps = int(DUR / H)
    for kstep in range(steps):
        obs, com, mid, up = observe(body, sim, prev)
        prev = com
        if kstep % 6 == 0:
            samples.append(obs)
        a = M @ np.clip((obs - mu) / sd, -CLIP, CLIP)
        sf = apply_action(body, sim, a)
        t = kstep * H
        sim.ext[body.chest][:3] = shove_dir * shove if shove_t <= t < shove_t + 0.1 else 0
        sim.step()
        if not np.all(np.isfinite(sim.P[0])):
            return -100.0, kstep, samples
        fallen = sim.P[0][1] < y0 - 0.25 or up[1] < 0.7
        if fallen:
            return total, kstep, samples
        off = np.hypot(com[0] - mid[0], com[2] - mid[2])
        qd2 = sum(float(np.sum(sim.qd[i] ** 2)) for i in body.joints)
        cv = float(np.hypot(*(obs[9:12][[0, 2]])))      # centre-of-mass speed (heading frame, horizontal)
        total += 1.0 - 3.0 * off - 0.3 * (1 - up[1]) - 0.05 * sf - 0.002 * qd2 - 0.5 * cv
    return total, steps, samples


WORKER = {}


def init_worker(model):
    WORKER['bodies'] = [Body(m) for m in model.split(',')] if model else [Body(None)]


def train(a):
    body = Body(a.model.split(',')[0] if a.model else None)
    n_obs, n_act = body.n_obs, body.n_act
    M = np.zeros((n_act, n_obs))
    mu = np.zeros(n_obs)
    sd = np.ones(n_obs)
    cnt, s1, s2 = 0, np.zeros(n_obs), np.zeros(n_obs)
    shove = a.shove
    if a.resume and os.path.exists(a.resume):
        d = np.load(a.resume)
        M, mu, sd = d['M'], d['mu'], d['sd']
        cnt, s1, s2 = 1000, mu * 1000, (sd ** 2 + mu ** 2) * 1000
        shove = float(d['shove']) * a.resume_shove
        print(f'resumed {a.resume} (gen {int(d["gen"])}), shove {shove:.0f} N', flush=True)
    out = a.out
    print(f'model: {len(body.links)} links, {body.ndof} joint DOF, obs {n_obs}, actions {n_act}; {a.dirs} directions, top {a.top}', flush=True)
    rng = np.random.default_rng(a.seed)
    with Pool(a.workers, initializer=init_worker, initargs=(a.model,)) as pool:
        for gen in range(a.gens):
            t0 = time.time()
            deltas = rng.normal(size=(a.dirs, n_act, n_obs))
            seeds = rng.integers(1 << 30, size=a.dirs)
            jobs = []
            for d in range(a.dirs):
                for sg in (1, -1):
                    jobs.append((M + sg * a.noise * deltas[d], mu, sd, int(seeds[d]), shove))
            res = pool.map(episode, jobs)
            r = np.array([x[0] for x in res]).reshape(a.dirs, 2)
            surv = np.array([x[1] for x in res]) * H
            for x in res:
                for o in x[2]:
                    cnt += 1
                    s1 += o
                    s2 += o * o
            order = np.argsort(-r.max(1))[:a.top]
            sigma = r[order].std() + 1e-6
            step = (a.lr / (a.top * sigma)) * sum((r[d, 0] - r[d, 1]) * deltas[d] for d in order)
            M = M + step
            if cnt > 100:
                mu = s1 / cnt
                sd = np.maximum(np.sqrt(np.maximum(s2 / cnt - mu * mu, 0)), SD_FLOOR)
            # evaluate the current policy (no noise) on a few fixed seeds
            ev = pool.map(episode, [(M, mu, sd, 1000 + k, shove) for k in range(4)])
            ev_r = np.mean([x[0] for x in ev])
            ev_s = np.mean([x[1] for x in ev]) * H
            print(f'gen {gen:3d}: shove {shove:5.0f} N | eval reward {ev_r:7.1f}, survives {ev_s:4.2f}/{DUR:.0f} s | '
                  f'rollouts mean {r.mean():7.1f}, best {r.max():7.1f}, survive {surv.mean():4.2f} s | {time.time() - t0:4.1f} s', flush=True)
            if ev_s >= DUR - 1e-6 and a.grow > 0:
                shove = shove * a.grow
            np.savez(out, M=M, mu=mu, sd=sd, shove=shove, gen=gen, n_obs=n_obs, n_act=n_act,
                     joints=np.array([body.names[i] for i in body.joints]), groups=np.array(body.gnames))
    print('saved', out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default=None)
    ap.add_argument('--gens', type=int, default=30)
    ap.add_argument('--dirs', type=int, default=32)
    ap.add_argument('--top', type=int, default=16)
    ap.add_argument('--noise', type=float, default=0.01)
    ap.add_argument('--lr', type=float, default=0.01)
    ap.add_argument('--shove', type=float, default=50)
    ap.add_argument('--grow', type=float, default=1.10)
    ap.add_argument('--workers', type=int, default=max(os.cpu_count() - 1, 1))
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='fs_policy.npz')
    ap.add_argument('--resume', default='')
    ap.add_argument('--resume_shove', type=float, default=0.6, help='x the checkpoint shove (the longer trials are harder)')
    train(ap.parse_args())
