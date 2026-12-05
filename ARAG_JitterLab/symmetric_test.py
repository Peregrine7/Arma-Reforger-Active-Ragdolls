"""SYMMETRIC MODEL TEST: every frame of every recorded clip, old model vs the symmetric one.

Each old frame is converted the way the game will record it in the new model (symmetric_ref.convert_pose: the
recorder's bone frames, then the new joints; hinges keep their angle about x), then both models are posed (FK):

  frame err   the new model's link frame vs the bone frame the recorder measured (deg) - only hinge projection
              (the out-of-plane part of an elbow / knee / wrist / ankle the hinge can't do) may show here
  moved       how far each joint sits from where the OLD model put it (cm): the corrected hips / shoulders
  outside     share of frames past the clinical ranges, left / right, old table vs new table

  python symmetric_test.py              all clips (mocap/*.csv)
  python symmetric_test.py walk_fwd__unarmed run_fwd__unarmed
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

import fs_joints as fj
import fs_ref as fs
import refmodel_io as rio
import symmetric_ref as sr

HERE = os.path.dirname(os.path.abspath(__file__))


def table_outside(links, joints, q_of):
    """per link: frames outside its range (bool array) given q_of(i) -> per-frame joint values"""
    out = {}
    for i, (l, j) in enumerate(zip(links, joints)):
        if j is None:
            continue
        vals = q_of(i)
        if j.kind == 'ball':
            bad = []
            for R in vals:
                q = rot_to_quat(R)
                f, a, t = fj.ball_angles(q, j)
                fmin, fmax, amin, amax, tmin, tmax = j.rng
                F = fmax if f > 0 else -fmin
                A = amax if a > 0 else -amin
                bad.append((f / max(F, 1e-3)) ** 2 + (a / max(A, 1e-3)) ** 2 > 1.0 + 1e-6 or not tmin - 1e-6 <= t <= tmax + 1e-6)
            out[l.name] = np.array(bad)
        else:
            v = np.array(vals)
            out[l.name] = (v < j.lo - 1e-6) | (v > j.hi + 1e-6)
    return out


def rot_to_quat(R):
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2
    y = np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2
    z = np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2
    x = np.copysign(x, R[2, 1] - R[1, 2])
    y = np.copysign(y, R[0, 2] - R[2, 0])
    z = np.copysign(z, R[1, 0] - R[0, 1])
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


def fk(model, R0, P0, jq):
    n = len(model.links)
    W, P = [None] * n, [None] * n
    for i, l in enumerate(model.links):
        if l['parent'] < 0:
            W[i], P[i] = R0, P0
            continue
        p = l['parent']
        j = jq[i]
        Rq = sr.rx(j) if np.isscalar(j) else j
        W[i] = W[p] @ l['rr'] @ Rq
        P[i] = P[p] + W[p] @ l['tree']
    return W, P


def run(clips):
    old, new, D, Dc = sr.build(verbose=False)
    names = old.names
    n = len(names)
    Lo, _ = fs.load_model(sr.SRC, dt=np.float64, joints=False)
    Ln, _ = fs.load_model(sr.OUT, dt=np.float64, joints=False)
    Jo, Jn = fj.compute(Lo), fj.compute(Ln)
    agg_err = {nm: [] for nm in names}
    agg_mov = {nm: [] for nm in names}
    agg_out = {'old': {}, 'new': {}}
    worst_hinge = 0.0
    for name in clips:
        df = pd.read_csv(os.path.join(HERE, 'mocap', name + '.csv'))
        mfile = os.path.join(HERE, 'mocap', name + '_model.txt')
        cm = rio.read(mfile)
        same = max(np.abs(a['rr'] - b['rr']).max() + np.abs(a['tree'] - b['tree']).max() for a, b in zip(cm.links, old.links))
        if same > 1e-3:
            print(f'  {name}: recorded on another model (differs by {same:.4f}) - skipped')
            continue
        T = len(df)
        q_old = {i: [] for i in range(1, n)}
        q_new = {i: [] for i in range(1, n)}
        for k in range(T):
            r = df.iloc[k]
            R0 = fj.qrot([r['root.qw'], r['root.qx'], r['root.qy'], r['root.qz']])
            P0 = np.array([r['root.px'], r['root.py'], r['root.pz']])
            jq = {}
            for i in range(1, n):
                nm = names[i]
                if old.links[i]['type'] == 1:
                    jq[i] = fj.qrot([r[nm + '.qw'], r[nm + '.qx'], r[nm + '.qy'], r[nm + '.qz']])
                else:
                    jq[i] = float(r[nm + '.a'])
            W, P = fk(old, R0, P0, jq)
            R0n, jn, off = sr.convert_pose(old, new, Dc, R0, jq)
            worst_hinge = max(worst_hinge, off)
            Wn, Pn = fk(new, R0n, P0, jn)
            for i in range(n):
                Btrue = W[i] @ Dc[i]                       # the bone frame the recorder measured
                agg_err[names[i]].append(sr.deg(Btrue.T @ Wn[i]))
                agg_mov[names[i]].append(np.linalg.norm(Pn[i] - P[i]))
            for i in range(1, n):
                q_old[i].append(jq[i])
                q_new[i].append(jn[i])
        for tag, L, J, qq in (('old', Lo, Jo, q_old), ('new', Ln, Jn, q_new)):
            o = table_outside(L, J, lambda i: qq[i])
            for k2, v in o.items():
                agg_out[tag].setdefault(k2, []).append(v)
        print(f'  {name}: {T} frames', flush=True)
    print(f'\nworst hinge out-of-plane part (dropped by the hinge, as the game records it): {worst_hinge:.1f} deg')
    print(f'\n{"link":10s} {"frame err deg (mean / p99 / max)":34s} {"moved cm (mean / max)":24s}')
    for nm in names:
        e = np.array(agg_err[nm])
        mv = np.array(agg_mov[nm]) * 100
        print(f'{nm:10s} {e.mean():8.2f} {np.percentile(e, 99):8.2f} {e.max():8.2f}           {mv.mean():8.2f} {mv.max():8.2f}')
    print(f'\n{"joint":9s} {"outside clinical range: OLD L / R":36s} {"NEW L / R":20s}')
    for base in ('clavicle', 'upperArm', 'foreArm', 'hand', 'thigh', 'shin', 'foot'):
        row = []
        for tag in ('old', 'new'):
            vl = np.concatenate(agg_out[tag][base + 'L']).mean() * 100
            vr = np.concatenate(agg_out[tag][base + 'R']).mean() * 100
            row.append(f'{vl:6.1f}% / {vr:6.1f}%')
        print(f'{base:9s} {row[0]:36s} {row[1]:20s}')
    for base in ('spineLow', 'spineHigh', 'chest', 'neck', 'head'):
        vo = np.concatenate(agg_out['old'][base]).mean() * 100
        vn = np.concatenate(agg_out['new'][base]).mean() * 100
        print(f'{base:9s} {vo:6.1f}%{"":29s} {vn:6.1f}%')


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('-')]
    clips = args or sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(HERE, 'mocap', '*.csv')))
    run(clips)
