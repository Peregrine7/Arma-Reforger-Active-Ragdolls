"""Distil an AMP policy (512x2) into a small net Enforce can run every decision (default 64x2, tanh), DAgger-style:
the STUDENT drives (with a little noise), the TEACHER labels every state it reaches, the student learns the
teacher's actions; repeat. Then the student is checked per start clip and exported for ARAG_FsAmpPolicy.

  python fs_distill.py amp_runs/walk_30hz_it800.pt --out nets/amp_small_it800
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

CLIPS_EVAL = tuple(n for n in ('idle', 'walk_fwd', 'walk_back', 'side_left', 'side_right', 'walk_stop', 'turn', 'jump',
                               'run_fwd', 'run_left', 'sprint_fwd') if n in ft.CLIPS)
G = {}


def load_layers(path):
    import torch
    ck = torch.load(path, map_location='cpu', weights_only=False)
    sd_ = ck['actor']
    keys = sorted({k.split('.')[0] for k in sd_}, key=int)
    L = [(sd_[f'{k}.weight'].numpy().T.astype(np.float32), sd_[f'{k}.bias'].numpy().astype(np.float32)) for k in keys]
    mu, sd = ck['mu'], np.sqrt(ck['var']) + 1e-3
    vm_old = ck.get('v_max', fa.V_MAX_OLD)
    if vm_old != fa.V_MAX:
        mu = mu.copy()
        sd = sd.copy()
        for gi in (fa.NA + 2, fa.NA + 3):     # its goal inputs were / vm_old: same net, today's scale
            mu[gi] *= vm_old / fa.V_MAX
            sd[gi] *= vm_old / fa.V_MAX
    n_env = fa.NA + fa.N_EXTRA   # the observation today: AMP features + foot loads + goal + slope + weapon + stance + hits
    if L[0][0].shape[0] < n_env:
        # an older net (fewer inputs, e.g. before the slope): the new inputs at zero weight - it acts as it did
        k_ = n_env - L[0][0].shape[0]
        L[0] = (np.concatenate([L[0][0], np.zeros((k_, L[0][0].shape[1]), np.float32)]), L[0][1])
        mu = np.concatenate([mu, np.zeros(k_)])
        sd = np.concatenate([sd, np.ones(k_)])
    return L, mu, sd


def w_init(teacher, seed, slope=0.0):
    fa.WALK = True
    fa.SLOPE = slope
    G['teacher'] = load_layers(teacher)
    G['env'] = fa.AmpEnv(list(CLIPS_EVAL), seed + os.getpid())


def w_collect(args):
    student, n_steps, beta, noise = args
    env = G['env']
    Lt, mu, sd = G['teacher']
    X, Y = [], []
    o = env.reset()
    for _ in range(n_steps):
        z = np.clip((o - mu) / sd, -5, 5).astype(np.float32)
        at = ft.mlp_np(z, Lt)
        X.append(z)
        Y.append(at)
        if student is None or env.rng.random() < beta:
            a = at
        else:
            a = ft.mlp_np(z, student)
        a = a + noise * env.rng.standard_normal(a.shape)
        o, r, dead, trunc, info = env.step(np.asarray(a, np.float64))
        if dead or trunc:
            o = env.reset()
    return np.array(X), np.array(Y)


def w_eval(args):
    layers, name, trials = args
    env = fa.AmpEnv([name], 7)
    Lt, mu, sd = G['teacher']
    out = []
    for _ in range(trials):
        o = env.reset()
        while True:
            z = np.clip((o - mu) / sd, -5, 5).astype(np.float32)
            o, r, dead, trunc, info = env.step(np.asarray(ft.mlp_np(z, layers), np.float64))
            if dead or trunc:
                break
        out.append(env.t / 60)
    return name, out


def main(a):
    import torch
    import torch.nn as nn
    Lt, mu, sd = load_layers(a.teacher)
    n_obs, n_act = Lt[0][0].shape[0], Lt[-1][0].shape[1]
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')   # the student's fitting (the workers stay on CPU)
    net = nn.Sequential(nn.Linear(n_obs, a.hid), nn.Tanh(), nn.Linear(a.hid, a.hid), nn.Tanh(), nn.Linear(a.hid, n_act)).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)

    def student_layers():
        return [(m.weight.detach().cpu().numpy().T.astype(np.float32).copy(), m.bias.detach().cpu().numpy().astype(np.float32).copy())
                for m in net if isinstance(m, nn.Linear)]

    X = np.zeros((0, n_obs), np.float32)
    Y = np.zeros((0, n_act), np.float32)
    with Pool(a.workers, initializer=w_init, initargs=(a.teacher, 0, a.slope)) as pool:
        for rnd in range(a.rounds):
            beta = 1.0 if rnd == 0 else max(0.0, 0.5 - 0.1 * rnd)
            res = pool.map(w_collect, [(None if rnd == 0 else student_layers(), a.steps, beta, 0.05)] * a.workers)
            X = np.concatenate([X] + [r[0] for r in res])[-a.keep:]
            Y = np.concatenate([Y] + [r[1] for r in res])[-a.keep:]
            Xt = torch.tensor(X, device=dev)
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
            print(f'round {rnd}: {len(X)} states, beta {beta:.1f}, imitation loss {tot / len(Xt):.5f}', flush=True)
        L = student_layers()
        print('| start clip | teacher survival s | student survival s |')
        print('|---|---|---|')
        te = dict(pool.map(w_eval, [(Lt, n, a.trials) for n in CLIPS_EVAL]))
        st = dict(pool.map(w_eval, [(L, n, a.trials) for n in CLIPS_EVAL]))
        for n in CLIPS_EVAL:
            print(f'| {n} | {np.mean(te[n]):.1f} | {np.mean(st[n]):.1f} |', flush=True)
    os.makedirs(a.out, exist_ok=True)
    np.savez(os.path.join(a.out, 'student.npz'), mu=mu, sd=sd, **{f'W{i}': w for i, (w, b) in enumerate(L)}, **{f'b{i}': b for i, (w, b) in enumerate(L)})
    export(L, mu, sd, os.path.join(a.out, 'fs_amp_policy.txt'))
    print('saved', a.out)


def export(L, mu, sd, path):
    """the text file ARAG_FsAmpPolicy reads: header, mu, sd, then per layer its weight ROWS (out x in) and bias"""
    with open(path, 'w', encoding='utf8') as f:
        f.write(f'fsamp 1 obs {L[0][0].shape[0]} act {L[-1][0].shape[1]} layers {len(L)} ctrl_sub {fa.CTRL_SUB} '
                f'ball_r {fa.BALL_R} hinge_r {fa.HINGE_R} tone {fa.TONE} v_max {fa.V_MAX}\n')
        f.write(' '.join(f'{x:.9g}' for x in mu) + '\n')
        f.write(' '.join(f'{x:.9g}' for x in sd) + '\n')
        for w, b in L:
            f.write(f'layer {w.shape[0]} {w.shape[1]}\n')
            for row in w.T:
                f.write(' '.join(f'{x:.7g}' for x in row) + '\n')
            f.write(' '.join(f'{x:.7g}' for x in b) + '\n')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('teacher')
    ap.add_argument('--out', default='nets/amp_small')
    ap.add_argument('--hid', type=int, default=64)
    ap.add_argument('--slope', type=float, default=0.25, help='slopes while distilling (as training)')
    ap.add_argument('--rounds', type=int, default=6)
    ap.add_argument('--steps', type=int, default=2000)
    ap.add_argument('--epochs', type=int, default=8)
    ap.add_argument('--keep', type=int, default=400000)
    ap.add_argument('--trials', type=int, default=6)
    ap.add_argument('--workers', type=int, default=max(os.cpu_count() - 1, 1))
    main(ap.parse_args())
