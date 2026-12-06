"""SYMMETRIC SOLES for a solver model file (the idle capture ARAG_FsRefIdle.txt and copies).

The game builds each foot's four sole spheres LEVEL ON THE GROUND in the build pose (ARAG_Ragdoll StartFeatherstone).
The reference is built from the soldier's idle stance, where his left foot rests rolled ~12 deg on its edge: that
roll got frozen into the left foot (sole 1.1 cm deeper below the ankle, rolled 12 deg, 2 cm off-centre) - a built-in
limp. This rebuilds both soles from the flatter foot, in the foot BONE's frame (the model's `body` line): roll 0,
centred under the bone, the same depth / pitch / heel and ball positions on both feet, then back to each link frame.

  python symmetric_soles.py <model.txt> [...]     rewrite in place (a copy goes to mocap_archive/soles_<time>/ first)
  python symmetric_soles.py --check <model.txt>   print both soles, change nothing
"""
import os
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
HALF_WIDTH = 0.035      # m: each sphere's centre this far either side of the foot's middle (the builder's)


def parse(path):
    rows = open(path, newline='').read().split('\n')
    sph, body = {}, {}
    for k, r in enumerate(rows):
        t = r.split()
        if not t:
            continue
        if t[0] == 'sphere':
            sph.setdefault(int(t[1]), []).append((k, np.array(list(map(float, t[2:5]))), float(t[5])))
        elif t[0] == 'body' and t[2] in ('footL', 'footR'):
            body[t[2]] = (int(t[3]), np.array(list(map(float, t[4:13]))).reshape(3, 3), np.array(list(map(float, t[13:16]))))
    return rows, sph, body


def sole(sph, body, name):
    """the sole in the foot bone's frame: ankle, normal (ankle -> sole), toe direction, spheres (a along, w across)"""
    li, Rb, tv = body[name]
    P = np.array([(Rb @ (p - tv)) for _, p, _ in sph[li]])
    ank = Rb @ (-tv)
    c = P.mean(0)
    n = np.linalg.svd(P - c)[2][2]
    n = n if (c - ank) @ n > 0 else -n
    return li, Rb, tv, ank, n, P, c


def report(tag, ank, n, P, c):
    depth = (c - ank) @ n
    roll = np.degrees(np.arcsin(np.clip(n[0], -1, 1)))
    print(f'  {tag}: ankle -> sole {depth * 100:6.2f} cm   roll {roll:5.1f} deg   centre across {c[0] * 100:5.2f} cm   normal {np.round(n, 3)}')


def fix(path, check=False):
    rows, sph, body = parse(path)
    print(path)
    s = {nm: sole(sph, body, nm) for nm in ('footL', 'footR')}
    for nm, (_, _, _, ank, n, P, c) in s.items():
        report(nm, ank, n, P, c)
    if check:
        return
    # TEMPLATE: the flatter foot (smaller roll); its normal with the roll taken out, its depth, pitch, heel / ball
    tpl = min(s, key=lambda nm: abs(s[nm][4][0]))
    _, _, _, ank, n, P, c = s[tpl]
    depth = (c - ank) @ n
    n0 = np.array([0.0, n[1], n[2]])
    n0 /= np.linalg.norm(n0)
    f = np.array([0.0, n0[2], -n0[1]])          # along the sole, at right angles to the normal and the bone's x
    a = (P - ank) @ f
    if a.max() < -a.min():
        f, a = -f, -a
    order = np.argsort(a)
    heel, ball = a[order[:2]].mean(), a[order[2:]].mean()
    print(f'  template {tpl}: depth {depth * 100:.2f} cm, heel {heel * 100:.1f} / ball {ball * 100:.1f} cm along the sole, roll 0, centred')
    stamp = time.strftime('%Y%m%d_%H%M%S')
    arch = os.path.join(HERE, 'mocap_archive', 'soles_' + stamp)
    os.makedirs(arch, exist_ok=True)
    shutil.copy2(path, os.path.join(arch, os.path.basename(os.path.dirname(path)) + '__' + os.path.basename(path)))
    for nm, (li, Rb, tv, ank_s, _, _, _) in s.items():
        pts = [ank_s + depth * n0 + al * f + w * np.array([1.0, 0, 0]) for al in (heel, ball) for w in (-HALF_WIDTH, HALF_WIDTH)]
        for (k, _, r), pb in zip(sph[li], pts):
            pl = Rb.T @ pb + tv                     # back to the link frame
            cr = '\r' if rows[k].endswith('\r') else ''        # keep the file's line endings (CRLF)
            rows[k] = f'sphere {li} {pl[0]:g} {pl[1]:g} {pl[2]:g} {r:g}' + cr
    open(path, 'w', newline='').write('\n'.join(rows))
    rows, sph, body = parse(path)
    for nm in ('footL', 'footR'):
        _, _, _, ank, n, P, c = sole(sph, body, nm)
        report(nm + ' now', ank, n, P, c)
    print('  backup:', arch)


if __name__ == '__main__':
    args = sys.argv[1:]
    chk = '--check' in args
    for p in [x for x in args if x != '--check']:
        fix(p, chk)
