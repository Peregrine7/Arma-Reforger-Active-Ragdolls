"""Quick check of a training checkpoint, per start clip, flat and on slopes (light: a few CPU workers):
survival (s, the stall rule counts as a fall) and speed vs. goal.

  python eval_clips.py amp/latest.pt
"""
import os
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import sys
import numpy as np
from multiprocessing import Pool
import fs_amp as fa
import fs_track as ft
import fs_distill as fd

CLIPS = [n for n in ('idle', 'walk_fwd', 'walk_back', 'side_left', 'side_right', 'walk_stop', 'jump', 'run_fwd',
                     'run_back', 'run_left', 'run_right', 'sprint_fwd') if n in ft.CLIPS]


def one(args):
    path, name, slope, trials = args
    fa.WALK = True
    fa.SLOPE = slope
    L, mu, sd = fd.load_layers(path)
    env = fa.AmpEnv([name], 11 + int(slope * 100))
    up, ratio = [], []
    for _ in range(trials):
        o = env.reset()
        sp, gl = [], []
        while True:
            z = np.clip((o - mu) / sd, -5, 5).astype(np.float32)
            o, r, dead, trunc, info = env.step(np.asarray(ft.mlp_np(z, L), np.float64))
            if info:
                sp.append(info['speed'])
                gl.append(info['goal'])
            if dead or trunc:
                break
        up.append(env.t / 60)
        if gl and np.mean(gl) > 0.3:
            ratio.append(np.mean(sp) / np.mean(gl))
    return name, slope, float(np.mean(up)), (float(np.mean(ratio)) if ratio else None)


if __name__ == '__main__':
    path = sys.argv[1] if len(sys.argv) > 1 else 'amp/latest.pt'
    jobs = [(path, n, s, 4) for n in CLIPS for s in (0.0, 0.14)]
    with Pool(3) as pool:
        res = pool.map(one, jobs)
    print(f'| start clip | flat: up s | flat: speed / goal | 8 deg slope: up s | slope: speed / goal |')
    print('|---|---|---|---|---|')
    tab = {(n, s): (u, r) for n, s, u, r in res}
    for n in CLIPS:
        a, b = tab[(n, 0.0)], tab[(n, 0.14)]
        f = lambda r: '-' if r is None else f'{r:.2f}'
        print(f'| {n} | {a[0]:.1f} | {f(a[1])} | {b[0]:.1f} | {f(b[1])} |', flush=True)
