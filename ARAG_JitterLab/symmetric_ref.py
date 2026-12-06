"""SYMMETRIC REFERENCE MODEL: the solver model rebuilt left/right symmetric, in a NULL STANCE (T-pose).

The game's recorder captures a model (ARAG_FsRefIdle.txt, mocap --capture_idle) from the soldier's IDLE STANCE: link frames at odd fixed
angles to the bones, the left foot rolled and turned out, the limbs twisted unevenly - so left and right differ
(the old ankle hinges sit 12 / 2 deg off the knee axes, the elbow axes 34 deg from mirror). This builds a model
where they cannot differ:

  FRAMES   every link's frame = the BODY FRAME the game's recorder measures from his bones (SampleFsPose: y along
           the bone, x = the knee / elbow axis or his right). Those mirror exactly (local coords of a left part =
           a right part's with x negated); the right clavicle is turned 180 deg about its bone so it does too.
           Hinges (elbows, wrists, knees, ankles) turn about x, which the recorder makes the parent's x.
  GEOMETRY masses, inertias, centres of mass, joint offsets and contact spheres re-expressed in those frames and
           averaged with their mirror image (midline parts with their own).
  NULL     torso links upright with the idle stance's forward lean kept (natural spine curve), no sideways lean
  STANCE   or twist; clavicles as in the idle stance relative to the chest (averaged L/R); arms out sideways
           (T-pose), elbows and wrists straight, elbow axes vertical; legs straight down, knee axes across; feet
           flat (sole level), toes straight ahead.

The recorder's measurement is unchanged (same body frames); only the fixed link-to-body offsets in the file change,
so the game records in the new model's joints, and an old-model clip converts exactly (convert_pose).

  python symmetric_ref.py            build addons/ActiveRagdoll/ARAG_Data/ARAG_FsRefSym.txt (+ the joint table
                                     ARAG_FsJointsSym.txt via fs_joints) and print the asymmetries it removed
  python symmetric_ref.py --check    build in memory and print, write nothing
"""
import os
import sys

import numpy as np

import refmodel_io as rio

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.normpath(os.path.join(HERE, '..', 'addons', 'ActiveRagdoll', 'ARAG_Data'))
SRC = os.path.normpath(os.path.join(HERE, '..', 'profile', 'ARAG_FsRefIdle.txt'))   # the recorder's raw idle capture (mocap --capture_idle)
OUT = os.path.join(DATA, 'ARAG_FsRefSym.txt')

MX = np.diag([-1.0, 1.0, 1.0])
TORSO = ('pelvis', 'spineLow', 'spineHigh', 'chest', 'neck', 'head')


def rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def ortho(R):
    u, _, vt = np.linalg.svd(R)
    d = np.sign(np.linalg.det(u @ vt))
    return u @ np.diag([1, 1, d]) @ vt


def mirror_name(n):
    if n.endswith('L'):
        return n[:-1] + 'R'
    if n.endswith('R'):
        return n[:-1] + 'L'
    return n


def deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def body_frames(m):
    """per link, at the old model's rest:
      B   the BODY frame the old model was built in (world): link frame x the body offset O. The game built every
          body square to his FACING (Build: a symmetric neutral skeleton; TeleportToCharacter: x = his right)
      D   old link frame -> that body frame (= O): the geometry's map into the new frames
      Dc  old link frame -> the frame the recorder measures from his BONES (= Cc^T O): a recorded old pose's map.
          Differs from D on the torso only: the recorder's correction Cc was measured once, on his idle stance,
          whose hips are turned ~32 deg (chest 20, neck 17) - baked into every old recording since"""
    B, D, Dc = {}, {}, {}
    for b in m.bodies:
        li = b['li']
        F = m.links[li]['R']
        D[li] = ortho(b['O'])
        Dc[li] = ortho(m.mccorr[li].T @ b['O'])
        B[li] = ortho(F @ D[li])
    return B, D, Dc


def build(src=SRC, verbose=True):
    m = rio.read(src)
    n = len(m.links)
    names = m.names
    assert sorted(b['li'] for b in m.bodies) == list(range(n)), 'one body per link expected'
    pr = (lambda *a: print(*a)) if verbose else (lambda *a: None)
    B, D, Dc = body_frames(m)
    pr('recorder correction (idle-stance turn baked into old recordings), deg: '
       + ', '.join(f'{names[li]} {deg(m.mccorr[li]):.1f}' for li in range(n) if deg(m.mccorr[li]) > 0.5))

    # mirror convention: the right part's local coords = the left's with x negated. Find each pair's own
    # (from where its children / centre of mass sit) and turn the right link 180 deg about y where it differs.
    def local_pts(li, Dm):
        l = m.links[li]
        pts = [Dm[li].T @ l['com']]
        pts += [Dm[li].T @ k['tree'] for k in m.links if k['parent'] == li]
        pts += [Dm[li].T @ p for (s, p, r) in m.spheres if s == li]
        return np.array(pts)

    flip = {}
    # his mirror plane in the old model's world: across the hips
    ri = m.links[names.index('thighR')]['P'] - m.links[names.index('thighL')]['P']
    ri[1] = 0
    ri /= np.linalg.norm(ri)
    Mw = np.eye(3) - 2 * np.outer(ri, ri)
    for li, l in enumerate(m.links):
        nm = l['name']
        # hinges never: their x is the shared hinge axis (and their points sit on the bone, so the test can't tell)
        if not nm.endswith('R') or l['type'] != 1:
            continue
        lj = names.index(mirror_name(nm))
        # the two frames as his bones had them, across his mirror plane: the same (x mirrored) or 180 deg apart
        # about the bone (the idle stance is lopsided by tens of degrees, so this is decisive)
        e_x = deg((Mw @ B[lj] @ MX).T @ B[li])
        e_z = deg((Mw @ B[lj] @ MX).T @ B[li] @ np.diag([-1.0, 1, -1]))
        best = (e_z, np.diag([-1.0, 1, -1])) if e_z < e_x else (e_x, np.eye(3))
        pr(f'  {nm}: {e_x:5.1f} deg from its mirrored partner' + (f', {e_z:5.1f} turned 180 deg about its bone' if e_z < e_x else ''))
        if not np.allclose(best[1], np.eye(3)):
            flip[li] = best[1]
            D[li] = D[li] @ best[1]
            Dc[li] = Dc[li] @ best[1]
            B[li] = B[li] @ best[1]
            pr(f'  {nm}: turned 180 deg about its bone (its body frame mirrors with z, not x)')

    # every local quantity in the new frames
    loc = []
    for li, l in enumerate(m.links):
        Di = D[li]
        Dp = D[l['parent']] if l['parent'] >= 0 else np.eye(3)
        loc.append(dict(tree=Dp.T @ l['tree'], com=Di.T @ l['com'], Ic=Di.T @ l['Ic'] @ Di, mass=l['mass']))
    sph = {li: [(D[li].T @ p, r) for (s, p, r) in m.spheres if s == li] for li in range(n)}

    # -- how far from symmetric the old model was (in these frames), then the averages ------------------------------
    pr('\nASYMMETRY of the old model (left vs mirrored right, in the body frames):')
    pr(f'  {"part":10s} {"mass kg":>8s} {"com cm":>7s} {"joint cm":>8s} {"spheres cm":>10s} {"inertia %":>9s}')
    new = [dict(x) for x in loc]
    new_sph = {}
    done = set()
    for li, l in enumerate(m.links):
        nm = l['name']
        if li in done:
            continue
        lj = names.index(mirror_name(nm))
        done |= {li, lj}
        a, b = loc[li], loc[lj]
        # pair (lj = the mirror of li) or a midline part (lj = li): average with the mirror image
        dmass = abs(a['mass'] - b['mass'])
        dcom = np.linalg.norm(a['com'] - MX @ b['com'])
        dtree = np.linalg.norm(a['tree'] - MX @ b['tree']) if l['parent'] >= 0 else 0.0
        dI = np.abs(a['Ic'] - MX @ b['Ic'] @ MX).max() / max(np.abs(a['Ic']).max(), 1e-9)
        sa, sb = sph[li], [(MX @ p, r) for p, r in sph[lj]]
        assert len(sa) == len(sb), (nm, len(sa), len(sb))
        # match each sphere with its mirror partner (nearest), average
        used, pairs = set(), []
        for p, r in sa:
            k = min((k for k in range(len(sb)) if k not in used), key=lambda k: np.linalg.norm(sb[k][0] - p))
            used.add(k)
            pairs.append((p, r, sb[k][0], sb[k][1]))
        dsph = max([np.linalg.norm(p - q) for p, _, q, _ in pairs] or [0.0])
        pr(f'  {nm if li == lj else nm[:-1] + " L/R":10s} {dmass:8.3f} {dcom * 100:7.2f} {dtree * 100:8.2f} {dsph * 100:10.2f} {dI * 100:9.1f}')
        avg = dict(mass=(a['mass'] + b['mass']) / 2, com=(a['com'] + MX @ b['com']) / 2,
                   tree=(a['tree'] + MX @ b['tree']) / 2, Ic=(a['Ic'] + MX @ b['Ic'] @ MX) / 2)
        new[li] = dict(avg)
        new[lj] = dict(mass=avg['mass'], com=MX @ avg['com'], tree=MX @ avg['tree'], Ic=MX @ avg['Ic'] @ MX)
        sp = [((p + q) / 2, (r + s) / 2) for p, r, q, s in pairs]
        new_sph[li] = sp
        new_sph[lj] = [(MX @ p, r) for p, r in sp] if lj != li else sp

    # -- the null stance: every link's world frame --------------------------------------------------------------
    idx = {nm: i for i, nm in enumerate(names)}
    G = {}
    up = np.array([0.0, 1, 0])
    for nm in TORSO:
        Bi = B[idx[nm]]
        h = Bi[:, 2] - up * (Bi[:, 2] @ up)
        h /= np.linalg.norm(h)
        y = Bi[:, 1]
        p = np.arctan2(y @ h, y @ up)            # forward lean of the segment, kept
        G[nm] = rx(p)
    pr('\nNULL STANCE torso forward lean (deg, from the idle stance): '
       + ', '.join(f'{nm} {np.degrees(np.arctan2(G[nm][2, 1], G[nm][1, 1])):.1f}' for nm in TORSO))
    # clavicles: relative to the chest as in the idle stance, averaged with the mirror
    ch = idx['chest']
    # (the pose as his bones had it: the recorder's frames, Dc - the chest's facing-square model frame is 20 deg
    # off his turned chest, which would put +-20 deg of yaw on the two clavicles)
    Bc = {li: ortho(m.links[li]['R'] @ Dc[li]) for li in range(n)}
    rl = Bc[ch].T @ Bc[idx['clavicleL']]
    rr_ = Bc[ch].T @ Bc[idx['clavicleR']]
    rel = ortho((rl + MX @ rr_ @ MX) / 2)
    pr(f'  clavicles: L and mirrored R relative to the chest differed by {deg(rl.T @ MX @ rr_ @ MX):.1f} deg; averaged')
    G['clavicleL'] = G['chest'] @ rel
    G['clavicleR'] = G['chest'] @ MX @ rel @ MX
    H = np.diag([1.0, -1, -1])                    # hanging: x right (elbow / knee axis), y down, z back
    G['upperArmL'] = rz(-np.pi / 2) @ H           # T-pose: out sideways, elbow axis vertical, forearm bends forward
    G['upperArmR'] = rz(np.pi / 2) @ H
    for s in 'LR':
        G['foreArm' + s] = G['upperArm' + s]
        G['hand' + s] = G['upperArm' + s]
        G['thigh' + s] = H
        G['shin' + s] = H
    # feet: ankle turned so the sole is level (heel and ball spheres at one height), sole below the ankle
    for s in 'LR':
        sp = new_sph[idx['foot' + s]]
        P = np.array([p for p, _ in sp])
        # heel / ball: the two pairs along the foot (its y: ankle -> toes)
        c = P.mean(0)
        a_ = P[:, 1]
        heel, ball = P[np.argsort(a_)[:2]].mean(0), P[np.argsort(a_)[2:]].mean(0)
        best = None
        d = ball - heel
        for th0 in (np.arctan2(d[1], d[2]),):
            for th in (th0, th0 + np.pi):
                Gf = H @ rx(th)
                hgt = (Gf @ c)[1]
                fwd = (Gf @ d)[2]
                if hgt < 0 and fwd > 0 and (best is None or hgt < best[0]):
                    best = (hgt, Gf)
        assert best is not None, 'no ankle angle puts the sole level under the ankle, toes forward'
        G['foot' + s] = best[1]

    # -- the model in the null stance ---------------------------------------------------------------------------
    out = rio.Model()
    out.header = m.header
    for li, l in enumerate(m.links):
        nm = l['name']
        Gi = G[nm]
        Gp = G[names[l['parent']]] if l['parent'] >= 0 else np.eye(3)
        q = new[li]
        out.links.append(dict(i=li, name=nm, parent=l['parent'], type=l['type'], axis=np.array([1.0, 0, 0]),
                              tree=q['tree'], rr=Gp.T @ Gi, com=q['com'], mass=q['mass'], Ic=(q['Ic'] + q['Ic'].T) / 2,
                              R=Gi, P=np.zeros(3)))
    for li in range(n):
        for p, r in new_sph[li]:
            out.spheres.append([li, p, r])
    # positions: FK from the root, then the root lifted so the soles sit as low as the old model's did
    for l in out.links:
        if l['parent'] >= 0:
            pl = out.links[l['parent']]
            l['P'] = pl['P'] + pl['R'] @ l['tree']

    def lowest(mm):
        return min((mm.links[s]['P'] + mm.links[s]['R'] @ p)[1] - r for s, p, r in mm.spheres)
    h = lowest(m) - lowest(out)
    for l in out.links:
        l['P'] = l['P'] + np.array([0.0, h, 0.0])
    reshape_spheres(out)
    out.root = out.links[0]['P'].copy()
    # hinges: child = parent x a turn about x in the null stance (so the axis is x in both)
    for l in out.links:
        if l['type'] == 2:
            R = l['rr']
            err = np.degrees(np.arccos(np.clip(R[0, 0], -1, 1)))
            assert err < 1e-6, (l['name'], err)
    # the recorder's mapping: body frame = link frame (the right clavicle turned), no correction, same root
    for b in m.bodies:
        li = b['li']
        Dn = D[li]
        out.bodies.append(dict(bi=b['bi'], name=b['name'], li=li, O=flip.get(li, np.eye(3)).T, c=Dn.T @ b['c']))
        out.mcaxis[b['bi']] = m.mcaxis.get(b['bi'], 0)
    for li in range(n):
        out.mccorr[li] = np.eye(3)
    out.rootcorr = m.rootcorr.copy()
    # the old box limits only matter if the joint table fails to load; written from the table (wide for balls)
    out.limits = {}
    return m, out, D, Dc


# CONTACT SPHERES re-shaped (world, null stance: x = his left -> right is +x, y up, z = forward; metres).
# The capture turns each body's capsule into spheres along its bone: the torso capsules are short and run up the
# spine, so chest / spine came out as one ball each (~20 cm across, the body is 30-35) and arms crossing the body
# went through them. Torso parts become a ROW across the body; the head pair sat ~4 cm above the skull and the neck
# pair at the chin - both moved down. Self-collision pairs are built in this (T-) pose: nothing new overlaps there.
SHAPES = {
    #   part         spheres: (x, dy, dz) offsets from the captured centre, radius
    'chest':     [((-0.045, 0.0, 0.015), 0.095), ((0.0, 0.0, 0.015), 0.095), ((0.045, 0.0, 0.015), 0.095)],
    'spineHigh': [((-0.045, 0.0, 0.01), 0.09), ((0.0, 0.0, 0.01), 0.09), ((0.045, 0.0, 0.01), 0.09)],
    'spineLow':  [((-0.04, 0.0, 0.0), 0.085), ((0.0, 0.0, 0.0), 0.085), ((0.04, 0.0, 0.0), 0.085)],
    'neck':      [((0.0, -0.035, -0.008), 0.048), ((0.0, -0.025, -0.008), 0.048)],
    'head':      [((0.0, -0.045, -0.01), 0.092), ((0.0, -0.035, -0.01), 0.092)],
}


def reshape_spheres(out):
    """SHAPES: replace a part's spheres by offsets (world frame of the null stance) from their old centre"""
    names = [l['name'] for l in out.links]
    for nm, spec in SHAPES.items():
        li = names.index(nm)
        l = out.links[li]
        old = [(p, r) for s, p, r in out.spheres if s == li]
        cw = np.mean([l['P'] + l['R'] @ p for p, _ in old], axis=0)
        out.spheres = [sp for sp in out.spheres if sp[0] != li]
        for off, r in spec:
            w = cw + np.array(off, dtype=float)
            out.spheres.append([li, l['R'].T @ (w - l['P']), r])
        print(f'  spheres: {nm} {len(old)} -> {len(spec)}  (was centre {np.round(cw, 3)})')
    out.spheres.sort(key=lambda sp: sp[0])


def convert_pose(old, new, D, root_q_old, joint_old):
    """an OLD-model pose (root rotation 3x3, per-link joint rotations 3x3 or hinge angles) in the NEW model's joints:
    each link's world frame times its D, then joint = (parent x rest)^T x child; hinges -> their x angle.
    Returns (root rotation, {link: rotation or angle}, max off-axis deg over the hinges)."""
    n = len(old.links)
    W = [None] * n
    for i, l in enumerate(old.links):
        if l['parent'] < 0:
            W[i] = root_q_old
        else:
            j = joint_old[i]
            Rq = rx(j) if np.isscalar(j) else j
            W[i] = W[l['parent']] @ l['rr'] @ Rq
    Wn = [W[i] @ D[i] for i in range(n)]
    out, off = {}, 0.0
    for i, l in enumerate(new.links):
        if l['parent'] < 0:
            continue
        Rq = (Wn[l['parent']] @ l['rr']).T @ Wn[i]
        if l['type'] == 2:
            a = np.arctan2(Rq[2, 1], Rq[1, 1])
            off = max(off, deg(rx(a).T @ Rq))
            out[i] = a
        else:
            out[i] = Rq
    return Wn[0], out, off


def check_symmetry(mm):
    """mirror test of a model in its rest stance: every left part vs its mirrored right (world positions, frames)"""
    names = mm.names
    worst = dict(pos=0.0, frame=0.0, mass=0.0, com=0.0)
    root = mm.links[0]['P']
    for li, l in enumerate(mm.links):
        lj = names.index(mirror_name(l['name']))
        a, b = mm.links[li], mm.links[lj]
        pa = a['P'] - root
        pb = MX @ (b['P'] - root)
        worst['pos'] = max(worst['pos'], np.linalg.norm(pa - pb))
        worst['frame'] = max(worst['frame'], deg(a['R'].T @ MX @ b['R'] @ MX))
        worst['mass'] = max(worst['mass'], abs(a['mass'] - b['mass']))
        worst['com'] = max(worst['com'], np.linalg.norm(a['R'] @ a['com'] + pa - MX @ (b['R'] @ b['com'] + b['P'] - root)))
    return worst


def write_limits(out):
    import fs_joints as fj
    import fs_ref as fs
    tmp = OUT + '.tmp'
    rio.write(out, tmp)
    links, _ = fs.load_model(tmp, dt=np.float64, joints=False)
    joints = fj.compute(links)
    os.remove(tmp)
    for li, j in enumerate(joints):
        if j is None:
            continue
        if j.kind == 'ball':
            w = float(np.max(np.abs(j.rng)))
            out.limits[li] = (np.full(3, -w), np.full(3, w))
        else:
            out.limits[li] = (np.array([j.lo, 0, 0]), np.array([j.hi, 0, 0]))
    return joints


def main():
    check = '--check' in sys.argv
    old, new, D, Dc = build()
    s_old = check_symmetry(old)
    s_new = check_symmetry(new)
    print('\nMIRROR TEST (left vs mirrored right, each in its rest stance - the old one is his idle stance):')
    print(f'  old: joints {s_old["pos"] * 100:.2f} cm, centres of mass {s_old["com"] * 100:.2f} cm, mass {s_old["mass"]:.3f} kg')
    print(f'  new: joints {s_new["pos"] * 100:.4f} cm, frames {s_new["frame"]:.4f} deg, centres of mass {s_new["com"] * 100:.4f} cm, mass {s_new["mass"]:.4f} kg')
    print(f'  root height {new.root[1]:.3f} m (old {old.root[1]:.3f}); lowest sole at '
          f'{min((new.links[s]["P"] + new.links[s]["R"] @ p)[1] - r for s, p, r in new.spheres):.4f} m')
    write_limits(new)
    if check:
        return
    rio.write(new, OUT)
    print('\nwrote', OUT)
    # the joint table for it
    import subprocess
    env = dict(os.environ)
    subprocess.run([sys.executable, os.path.join(HERE, 'fs_joints.py')], env=env, check=True)


if __name__ == '__main__':
    main()
