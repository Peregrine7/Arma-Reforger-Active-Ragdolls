"""LIMP DROP with the anatomical joints: the reference model, no muscles, dropped from the reference stance (and
pushed, and thrown from a height). Reports each joint's worst excursion past its range (anatomical degrees), the
solver's health, and where he ends up.

  python joint_drop_test.py           the numba solver (fast)
  python joint_drop_test.py --ref     the reference solver (fs_ref, slow)
  python joint_drop_test.py --old     the old box limits, for comparison
"""
import sys
import numpy as np

import fs_ref as fs
import fs_joints as fj

REF = fj.REF


def worst(links, q, joints):
    """per joint: how far past its range now (deg; 0 = inside)"""
    out = {}
    for i, l in enumerate(links):
        j = joints[i]
        if j is None:
            continue
        if j.kind == 'ball':
            f, a, t = fj.ball_angles(q[i], j)
            fmin, fmax, amin, amax, tmin, tmax = j.rng
            F = fmax if f > 0 else -fmin
            A = amax if a > 0 else -amin
            r = np.hypot(f / max(F, 1e-3), a / max(A, 1e-3))
            sw = np.hypot(f, a)
            past = max(0.0, sw - sw / r) if r > 1 else 0.0
            past = max(past, t - tmax, tmin - t, 0.0)
        else:
            ang = float(q[i] if np.ndim(q[i]) == 0 else q[i][0])
            past = max(0.0, ang - j.hi, j.lo - ang)
        out[l.name] = np.degrees(past)
    return out


def run(case, use_ref, joints):
    links, skin = fs.load_model(REF, dt=np.float64, joints=joints)
    measure = fj.compute(fs.load_model(REF, dt=np.float64, joints=False)[0])
    if use_ref:
        sim = fs.Sim(links, np.float64, skin=skin)
    else:
        import fs_nb
        sim = fs_nb.NbSim(links, skin=skin)
    secs = 4.0
    n = int(secs * 60)
    if case == 'height':
        if use_ref:
            sim.q[0][1] = sim.q[0][1] + np.array([0, 1.5, 0])
        else:
            sim.pos[1] += 1.5
    peak = {}
    ok = True
    for k in range(n):
        if case == 'push' and k < 6:
            if use_ref:
                sim.ext[3][:3] = np.array([0, 0, 600.0])
            else:
                sim.ext[3] = np.array([0, 0, 600.0])
        elif case == 'push':
            if use_ref:
                sim.ext[3][:] = 0
            else:
                sim.ext[3][:] = 0
        sim.step()
        q = sim.q if use_ref else [sim.q[i] if links[i].jtype != 'rev' else sim.q[i, 0] for i in range(len(links))]
        if not use_ref:
            q = [np.array(x) if np.ndim(x) else float(x) for x in q]
        w = worst(links, q, measure)
        for nm, v in w.items():
            peak[nm] = max(peak.get(nm, 0.0), v)
        st = sim.qd if use_ref else sim.qd
        if not np.all(np.isfinite(np.concatenate([np.ravel(x) for x in st]))):
            ok = False
            break
    pos = sim.q[0][1] if use_ref else sim.pos
    return ok, peak, pos


def main():
    use_ref = '--ref' in sys.argv
    joints = '--old' not in sys.argv
    print(f'solver {"fs_ref" if use_ref else "fs_nb"}, joints {"ANATOMICAL" if joints else "old box limits (anatomical ranges shown)"}')
    for case in ('drop', 'push', 'height'):
        ok, peak, pos = run(case, use_ref, joints)
        top = sorted(peak.items(), key=lambda kv: -kv[1])[:6]
        print(f'\n{case:6s} finite {ok}  pelvis at {np.round(pos, 2)}')
        print('   worst past range (deg): ' + '  '.join(f'{nm} {v:.1f}' for nm, v in top))


if __name__ == '__main__':
    main()
