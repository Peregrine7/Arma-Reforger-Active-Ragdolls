"""MULTI-TEACHER distillation: several specialists (walk, crouch) into ONE small net for the game, DAgger-style.
Each trial starts in a clip of one specialist's set; that specialist labels every state of the trial (the student
drives, with a little noise, after round 0). The student has its OWN input normalisation (from the states of both),
since a crouched pelvis is far outside the walker's range.

  python fs_distill_multi.py --teach walk=amp_walk/latest.pt --teach crouch=amp_crouch/latest.pt --out nets/walk_crouch
"""
import os
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import argparse
import numpy as np
from multiprocessing import Pool
import fs_amp as fa
import fs_track as ft
from fs_distill import load_layers, export

G = {}


def held(n):
    f = os.path.join('mocap', n + '_weapon.txt')
    if not os.path.exists(f):
        return None
    return int(open(f).read().split()[1])


def clip_owners(teachers, hold):
    """clip name -> teacher key (the FIRST teacher whose set has it: walk owns idle)"""
    want = {'unarmed': 0, 'pistol': 1, 'rifle': 2}.get(hold) if hold else None
    own = {}
    for key, _ in teachers:
        for n in ft.CLIPS:
            if fa.base_name(n) in fa.SETS[key] and n not in own and (want is None or held(n) == want):
                own[n] = key
    return own


def teacher_cur(path):
    import torch
    ck = torch.load(path, map_location='cpu', weights_only=False)
    cs = ck.get('cur_s', 1.0)
    return cs if isinstance(cs, dict) else {}


def w_init(teachers, owners, cur, seed, slope, hits=False, fall=False):
    fa.WALK = True
    fa.SLOPE = slope
    fa.HITS = hits
    fa.FALL = fall
    fa.CUR_S = cur
    G['T'] = {k: load_layers(p) for k, p in teachers}
    G['own'] = owners
    G['env'] = fa.AmpEnv(sorted(owners), seed + os.getpid())


def label(o, key):
    Lt, mu, sd = G['T'][key]
    return ft.mlp_np(np.clip((o - mu) / sd, -5, 5).astype(np.float32), Lt)


def w_collect(args):
    student, smu, ssd, n_steps, beta, noise = args
    env = G['env']
    X, Y, K = [], [], []
    o = env.reset()
    key = G['own'][env.c.name]
    for _ in range(n_steps):
        at = label(o, key)
        X.append(o.astype(np.float32))
        Y.append(at)
        K.append(key)
        if student is None or env.rng.random() < beta:
            a = at
        else:
            a = ft.mlp_np(np.clip((o - smu) / ssd, -5, 5).astype(np.float32), student)
        a = a + noise * env.rng.standard_normal(a.shape)
        o, r, dead, trunc, info = env.step(np.asarray(a, np.float64))
        if dead or trunc:
            o = env.reset()
            key = G['own'][env.c.name]
    return np.array(X), np.array(Y), K


def w_eval(args):
    layers, mu, sd, name, trials = args
    env = fa.AmpEnv([name], 7)
    out = []
    rew = []
    for _ in range(trials):
        o = env.reset()
        while True:
            z = np.clip((o - mu) / sd, -5, 5).astype(np.float32)
            o, r, dead, trunc, info = env.step(np.asarray(ft.mlp_np(z, layers), np.float64))
            rew.append(r)
            if dead or trunc:
                break
        out.append(env.t / 60)
    return name, (out, float(np.mean(rew)))


def main(a):
    import torch
    import torch.nn as nn
    teachers = [tuple(t.split('=', 1)) for t in a.teach]
    owners = clip_owners(teachers, a.hold)
    cur = {}
    for k, p in teachers:
        for n, v in teacher_cur(p).items():
            if owners.get(n) == k:
                cur[n] = v
    print('clips:', {k: [n for n in sorted(owners) if owners[n] == k] for k, _ in teachers})
    print('speed fractions (the teachers\'):', {n: round(v, 2) for n, v in sorted(cur.items())})
    Lt0, _, _ = load_layers(teachers[0][1])
    n_obs, n_act = Lt0[0][0].shape[0], Lt0[-1][0].shape[1]
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = nn.Sequential(nn.Linear(n_obs, a.hid), nn.Tanh(), nn.Linear(a.hid, a.hid), nn.Tanh(), nn.Linear(a.hid, n_act)).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)

    def student_layers():
        return [(m.weight.detach().cpu().numpy().T.astype(np.float32).copy(), m.bias.detach().cpu().numpy().astype(np.float32).copy())
                for m in net if isinstance(m, nn.Linear)]

    X = np.zeros((0, n_obs), np.float32)
    Y = np.zeros((0, n_act), np.float32)
    smu = ssd = None
    with Pool(a.workers, initializer=w_init, initargs=(teachers, owners, cur, 0, a.slope, a.hits, a.fall)) as pool:
        for rnd in range(a.rounds):
            beta = 1.0 if rnd == 0 else max(0.0, 0.5 - 0.1 * rnd)
            res = pool.map(w_collect, [(None if rnd == 0 else student_layers(), smu, ssd, a.steps, beta, 0.05)] * a.workers)
            X = np.concatenate([X] + [r[0] for r in res])[-a.keep:]
            Y = np.concatenate([Y] + [r[1] for r in res])[-a.keep:]
            keys = [k for r in res for k in r[2]]
            if smu is None:
                # the student's normalisation, fixed from round 0 (both teachers' states). Inputs that never vary
                # (weapon one-hot: unarmed only) keep sd 1, so a rifle in game is a small input, not a clipped spike
                smu = X.mean(0)
                ssd = X.std(0)
                ssd = np.where(ssd < 1e-2, 1.0, ssd + 1e-3).astype(np.float32)
                smu = smu.astype(np.float32)
                # the goal inputs: fixed normalisation (as training) - never clipped below sprint speed
                for gi in (fa.NA + 2, fa.NA + 3):
                    smu[gi] = 0.0
                    ssd[gi] = fa.GOAL_SD
            Z = np.clip((X - smu) / ssd, -5, 5).astype(np.float32)
            Xt = torch.tensor(Z, device=dev)
            Yt = torch.tensor(Y, device=dev)
            for ep in range(a.epochs):
                perm = torch.randperm(len(Xt), device=dev)
                tot = 0.0
                for b0 in range(0, len(Xt), 1024):
                    idx = perm[b0:b0 + 1024]
                    loss = ((net(Xt[idx]) - Yt[idx]) ** 2).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    tot += float(loss) * len(idx)
            share = {k: round(keys.count(k) / len(keys), 2) for k, _ in teachers}
            print(f'round {rnd}: {len(X)} states (this round by teacher {share}), beta {beta:.1f}, imitation loss {tot / len(Xt):.5f}', flush=True)
        L = student_layers()
        names = sorted(owners)
        T = {k: load_layers(p) for k, p in teachers}
        te = dict(pool.map(w_eval, [(T[owners[n]][0], T[owners[n]][1], T[owners[n]][2], n, a.trials) for n in names]))
        st = dict(pool.map(w_eval, [(L, smu, ssd, n, a.trials) for n in names]))
        print('| start clip | teacher | teacher survival s | student survival s | teacher reward | student reward |')
        print('|---|---|---|---|---|---|')
        for n in names:
            print(f'| {n} | {owners[n]} | {np.mean(te[n][0]):.1f} | {np.mean(st[n][0]):.1f} | {te[n][1]:.3f} | {st[n][1]:.3f} |', flush=True)
        print(f'| ALL | | {np.mean([np.mean(te[n][0]) for n in names]):.1f} | {np.mean([np.mean(st[n][0]) for n in names]):.1f} | '
              f'{np.mean([te[n][1] for n in names]):.3f} | {np.mean([st[n][1] for n in names]):.3f} |')
    os.makedirs(a.out, exist_ok=True)
    np.savez(os.path.join(a.out, 'student.npz'), mu=smu, sd=ssd, **{f'W{i}': w for i, (w, b) in enumerate(L)}, **{f'b{i}': b for i, (w, b) in enumerate(L)})
    export(L, smu, ssd, os.path.join(a.out, 'fs_amp_policy.txt'))
    print('saved', a.out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--teach', action='append', required=True, help='set=checkpoint, e.g. walk=amp_walk/latest.pt (first wins shared clips)')
    ap.add_argument('--out', default='nets/walk_crouch')
    ap.add_argument('--hold', default='unarmed', choices=('unarmed', 'pistol', 'rifle', ''))
    ap.add_argument('--hid', type=int, default=128)
    ap.add_argument('--slope', type=float, default=0.0)
    ap.add_argument('--rounds', type=int, default=8)
    ap.add_argument('--steps', type=int, default=2500)
    ap.add_argument('--epochs', type=int, default=8)
    ap.add_argument('--keep', type=int, default=600000)
    ap.add_argument('--trials', type=int, default=6)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--hits', action='store_true', help='trials with random hits (as fs_amp.py --hits)')
    ap.add_argument('--fall', action='store_true', help='fall trials (as the fall specialist: knocked over, soft landing)')
    main(ap.parse_args())
