"""ANATOMICAL JOINTS: realistic joint limits for the Featherstone ragdoll, the same in the game and in Python.

The old limits were box ranges on each joint's rotation vector, in the bone's own frame (which differs per side),
shifted by the reference stance's bend - so left and right disagreed (hip twist), the shoulder could swing the arm
138 deg across the chest, and nobody knew which sign meant what. Here every joint is described ANATOMICALLY, from
the model's reference geometry, independent of the bone axes:

  BALL joints (spine, neck, head, clavicles, shoulders, hips): SWING-TWIST.
    swing = the minimal turn of the segment's long axis away from its NEUTRAL direction, split into
            flex (+ forward) and abd (+ away from the midline; clavicle: + up; spine: + lean right).
            Limited by an ELLIPTICAL CONE: (flex / F)^2 + (abd / A)^2 <= 1, F and A chosen by the signs.
    twist = rotation about the segment's own axis (+ external for limbs, + turn right for the spine),
            relative to the reference stance.
  HINGES (elbows, wrists, knees, ankles): the model's own axis is KEPT (the bend-plane normal measured from the
    pose - the mocap clips are recorded in it); which way along it is anatomical flexion, and the reference
    stance's anatomical angle, turn the anatomical range into the joint's own angle.

  STOPS are muscle-like: inside each limit a SOFT BAND (default 10 deg) where a spring ramps up from nothing
  (torque k_soft x^2 / 2b, stiffness k_soft x / b, damping fading in), then the HARD stop past the limit
  (+ k_hard). All implicit, as the drives.

Neutral directions: shoulders / hips = hanging straight down; elbows / knees = straight; spine, neck, head,
clavicles, wrists, ankles = as in the reference stance (the standing pose).

  python fs_joints.py            build the table from ARAG_Data/ARAG_FsRefSym.txt, write ARAG_Data/ARAG_FsJointsSym.txt,
                                 print it and check the reference stance sits inside every range
  python fs_joints.py --check    print only

Used by fs_ref.Sim and fs_nb.NbSim (load_model attaches it); the game loads ARAG_FsJointsSym.txt (ARAG_FsRagdoll).
"""
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.normpath(os.path.join(HERE, '..', 'addons', 'ActiveRagdoll', 'ARAG_Data'))
# REFERENCE MODEL: the symmetric null-stance model (symmetric_ref.py) - the only one (the old idle-stance model is gone)
REF = os.path.join(DATA, 'ARAG_FsRefSym.txt')
OUT = os.path.join(DATA, 'ARAG_FsJointsSym.txt')

# soft stops (shared with the game: ARAG_FsRagdoll.m_fLimSoftK / m_fLimBand; hard = m_fLimKp, damping = m_fLimKd)
K_SOFT = 100.0           # N m / rad at the limit (the soft spring's stiffness where the band ends)
BAND_DEG = 10.0          # soft band inside each limit (at most a quarter of the range)

# RANGE OF MOTION, degrees from neutral: ball (flex-, flex+, abd-, abd+, twist-, twist+); hinge (lo, hi).
# flex- is extension, abd- adduction (clavicle: depression), twist- internal rotation (spine: turn left).
# Typical active ranges (AAOS / clinical tables), the spine and neck split over their links.
ROM = {
    # CLINICAL ranges, kept even where the game's clips go further (5 Dec: the clip-fitted, wider ranges of 3 Dec
    # looked worse). Clip frames past these can't be tracked exactly; the tracker gets as close as the body allows.
    'spineLow': (-15, 30, -15, 15, -10, 10),
    'spineHigh': (-10, 25, -12, 12, -15, 15),
    'chest': (-10, 20, -10, 10, -15, 15),
    'neck': (-30, 35, -25, 25, -40, 40),
    'head': (-25, 20, -15, 15, -30, 30),
    'clavicle': (-15, 15, -10, 30, -5, 5),
    'upperArm': (-50, 170, -35, 160, -80, 60),
    'thigh': (-20, 120, -25, 45, -35, 45),
    'foreArm': (0, 145),      # elbow: straight .. bent
    'hand': (-60, 60),        # wrist: its one axis is the elbow's (the model's) - + swings the hand forward
    'shin': (0, 140),         # knee: straight .. bent
    'foot': (-50, 20),        # ankle: plantarflexion (toes down) .. dorsiflexion (toes up)
}

# DESIGNED LIMITS: the director's JOINT DESIGN saves ARAG_Data/ARAG_JointLimits.txt ("rom key v1 .. vn", degrees, the
# order above); it overrides the table above, so the game and Python keep the same ranges.
LIMITS = os.path.join(DATA, 'ARAG_JointLimits.txt')
LIMITS_PROFILE = os.path.normpath(os.path.join(HERE, '..', 'profile', 'ARAG_JointLimits.txt'))
DESIGNED = {}


def load_limits(path=None):
    """read the designed ranges over ROM (the addon's file, else the profile's)"""
    for p in ([path] if path else [LIMITS, LIMITS_PROFILE]):
        if not p or not os.path.exists(p):
            continue
        with open(p, encoding='utf8') as f:
            for line in f:
                t = line.split()
                if len(t) >= 3 and t[0] == 'rom' and t[1] in ROM and len(t) - 2 == len(ROM[t[1]]):
                    ROM[t[1]] = tuple(float(x) for x in t[2:])
                    DESIGNED[t[1]] = ROM[t[1]]
        return p
    return None


LIMITS_USED = load_limits()


def key_of(name):
    for k in ROM:
        if name.startswith(k):
            return k
    return None


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


def body_frame(links):
    """the body's axes in the model's world at rest: right, up, forward (from the feet and the hips)"""
    by = {l.name: l for l in links}
    up = np.array([0.0, 1.0, 0.0])
    fwd = np.zeros(3)
    for s in 'LR':
        f = by['foot' + s]
        fwd += f.rest_R @ f.com
    fwd[1] = 0
    fwd = unit(fwd)
    right = by['thighR'].rest_P - by['thighL'].rest_P
    right[1] = 0
    right = unit(right - fwd * (right @ fwd))
    return right, up, fwd


def seg_dir(links, i):
    """the segment's long axis at rest (world): to its first child's joint, else to its own centre of mass"""
    kids = [k for k, l in enumerate(links) if l.parent == i]
    l = links[i]
    d = (links[kids[0]].rest_P - l.rest_P) if kids else (l.rest_R @ l.com)
    return unit(np.asarray(d, float))


def turn_axis(n, m):
    """the rotation axis that swings direction n toward direction m"""
    mp = m - n * (m @ n)
    return unit(np.cross(n, unit(mp)))


class Joint:
    """one joint's anatomical description; vectors in the CHILD frame at rest (= the frame the joint's own
    rotation acts in: child = Rr Rq, so at q = identity it is the reference stance)"""

    def __init__(self, kind):
        self.kind = kind          # 'ball' | 'rev'
        self.n = self.af = self.aa = self.c = None
        self.rng = None           # ball: rad (fmin, fmax, amin, amax, tmin, tmax)
        self.tsign = 1.0
        self.sgn = 1.0            # hinge: + anatomical flexion = sgn x the joint's angle
        self.lo = self.hi = 0.0   # hinge: range in the joint's own angle (rad)
        self.ref = None           # reference stance in anatomical degrees (for the printout)


def compute(links):
    """the anatomical joint for every link (None for the root / unknown names)"""
    right, up, fwd = body_frame(links)
    out = []
    for i, l in enumerate(links):
        k = key_of(l.name)
        if l.parent < 0 or k is None:
            out.append(None)
            continue
        side = 1.0 if l.name.endswith('R') else (-1.0 if l.name.endswith('L') else 0.0)
        lateral = right * side if side != 0 else right
        Rw = np.asarray(l.rest_R, float)                 # child -> world at rest
        c_w = seg_dir(links, i)
        par = links[l.parent]
        pseg = seg_dir(links, l.parent)
        if k in ('upperArm', 'thigh'):
            n_w = -up                                    # hanging straight down
        elif k in ('foreArm', 'shin'):
            n_w = pseg                                   # straight on from the parent
        else:
            n_w = c_w                                    # the reference stance is neutral
        if k in ('spineLow', 'spineHigh', 'chest', 'neck', 'head'):
            m_flex, m_abd = fwd, right
        elif k == 'clavicle':
            m_flex, m_abd = fwd, up
        elif k == 'shin':
            m_flex, m_abd = -fwd, lateral
        elif k == 'foot':
            m_flex, m_abd = up, lateral
        elif k == 'hand':
            m_flex, m_abd = fwd, lateral
        else:
            m_flex, m_abd = fwd, lateral
        j = Joint(l.jtype)
        if l.jtype == 'ball':
            af_w = turn_axis(n_w, m_flex)
            aa_w = turn_axis(n_w, m_abd)
            aa_w = unit(aa_w - af_w * (aa_w @ af_w))
            j.n, j.af, j.aa, j.c = (Rw.T @ v for v in (n_w, af_w, aa_w, c_w))
            j.rng = np.radians(np.array(ROM[k], float))
            j.tsign = -side if side != 0 else 1.0        # + external: about -segment on the right, +segment on the left
            f, a, t = ball_angles(np.array([1.0, 0, 0, 0]), j)
            j.ref = np.degrees([f, a, t])
        else:
            # the model's hinge axis (child coords; world at rest = Rw x it); + anatomical flexion = sgn x its angle
            a_w = unit(Rw @ np.asarray(l.axis if l.axis is not None else (1, 0, 0), float))
            sgn = 1.0 if a_w @ turn_axis(c_w, m_flex) > 0 else -1.0      # the CHILD segment's end moving toward m_flex
            ax_w = a_w * sgn
            # the reference angle: from neutral to the reference direction, about the axis (in its plane)
            npj = unit(n_w - ax_w * (n_w @ ax_w))
            cpj = unit(c_w - ax_w * (c_w @ ax_w))
            ref = np.arctan2(np.cross(npj, cpj) @ ax_w, npj @ cpj)
            lo, hi = np.radians(ROM[k])
            jl, jh = (lo - ref) / sgn, (hi - ref) / sgn
            j.lo, j.hi = min(jl, jh), max(jl, jh)
            j.sgn = sgn
            j.ref = np.degrees([ref, 0, 0])
        out.append(j)
    return out


# -- the maths (fs_nb has the same in numba; the game has it in ARAG_FsRagdoll.AnatBall) ----------------------------
def qrot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def ball_angles(q, j):
    """(flex, abd, twist) rad of a ball joint's rotation q (child relative to its rest)"""
    q = np.asarray(q, float)
    if q[0] < 0:
        q = -q
    d = qrot(q) @ j.c
    cr = np.cross(j.n, d)
    s = cr / max(np.linalg.norm(cr), 1e-12) * np.arctan2(np.linalg.norm(cr), j.n @ d)
    tw = 2 * np.arctan2(q[1:] @ j.c, q[0])
    return s @ j.af, s @ j.aa, j.tsign * tw


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def clamp_ball(q, j, band=0.0):
    """q moved into the joint's range (band > 0: that far inside it, into the soft band's start): the swing back
    to the cone's edge about its own swing axis, then the twist into its range (which leaves the swing alone)"""
    q = np.asarray(q, float) / np.linalg.norm(q)
    if q[0] < 0:
        q = -q
    fmin, fmax, amin, amax, tmin, tmax = j.rng
    d = qrot(q) @ j.c
    cr = np.cross(j.n, d)
    sn = np.linalg.norm(cr)
    if sn > 1e-9:
        ang = np.arctan2(sn, j.n @ d)
        u = cr / sn
        f, a = ang * (u @ j.af), ang * (u @ j.aa)
        F = fmax if f > 0 else -fmin
        A = amax if a > 0 else -amin
        r = np.sqrt((f / max(F, 1e-3)) ** 2 + (a / max(A, 1e-3)) ** 2)
        if r > 1e-9:
            rlim = ang / r
            edge = rlim - min(band, 0.25 * rlim)
            if ang > edge:
                th = edge - ang                                 # rotate d back toward neutral, about u
                q = _qmul(np.array([np.cos(th / 2), *(np.sin(th / 2) * u)]), q)
                q /= np.linalg.norm(q)
                if q[0] < 0:
                    q = -q
    raw = 2 * np.arctan2(q[1:] @ j.c, q[0])
    bt = min(band, 0.25 * (tmax - tmin))
    tw = j.tsign * raw
    twc = min(max(tw, tmin + bt), tmax - bt)
    if twc != tw:
        t = np.array([np.cos(raw / 2), *(np.sin(raw / 2) * j.c)])
        sw = _qmul(q, t * np.array([1, -1, -1, -1]))             # q = swing x twist (twist about c)
        nr = j.tsign * twc
        q = _qmul(sw, np.array([np.cos(nr / 2), *(np.sin(nr / 2) * j.c)]))
        q /= np.linalg.norm(q)
    return q


def clamp_hinge(a, j, band=0.0):
    """a hinge angle moved into its range (band > 0: that far inside it)"""
    b = min(band, 0.25 * (j.hi - j.lo))
    return float(min(max(a, j.lo + b), j.hi - b))


def soft_stop(x, band, k_soft, k_hard):
    """(torque magnitude, stiffness) of a stop x rad into its band (limit at x = band)"""
    if x <= 0:
        return 0.0, 0.0
    if x <= band:
        return k_soft * x * x / (2 * band), k_soft * x / band
    return k_soft * band / 2 + (k_soft + k_hard) * (x - band), k_soft + k_hard


def ball_terms(q, qd, j, h, k_soft, k_hard, k_d, band):
    """the limit's generalized torque (3, child coords) and its implicit matrix to add to D (3x3)"""
    q = np.asarray(q, float)
    if q[0] < 0:
        q = -q
    tau = np.zeros(3)
    Dm = np.zeros((3, 3))
    Rq = qrot(q)
    d = Rq @ j.c
    cr = np.cross(j.n, d)
    sn = np.linalg.norm(cr)
    fmin, fmax, amin, amax, tmin, tmax = j.rng
    if sn > 1e-9:
        ang = np.arctan2(sn, j.n @ d)
        u = cr / sn                                     # swing axis (rest coords)
        f = ang * (u @ j.af)
        a = ang * (u @ j.aa)
        F = fmax if f > 0 else -fmin
        A = amax if a > 0 else -amin
        r = np.sqrt((f / max(F, 1e-3)) ** 2 + (a / max(A, 1e-3)) ** 2)
        if r > 1e-9:
            rlim = ang / r                              # the cone's edge along this direction
            b = min(band, 0.25 * rlim)
            x = ang - (rlim - b)
            if x > 0:
                T, k = soft_stop(x, b, k_soft, k_hard)
                dl = k_d * min(x / b, 1.0)
                uc = Rq.T @ u                           # child coords (qd's frame)
                v = qd @ uc
                tau -= (T + k * h * v + dl * v) * uc
                Dm += (h * dl + h * h * k) * np.outer(uc, uc)
    tw = j.tsign * 2 * np.arctan2(q[1:] @ j.c, q[0])
    bt = min(band, 0.25 * (tmax - tmin))
    for sgm, x in ((1.0, tw - (tmax - bt)), (-1.0, (tmin + bt) - tw)):
        if x > 0:
            T, k = soft_stop(x, bt, k_soft, k_hard)
            dl = k_d * min(x / bt, 1.0)
            g = sgm * j.tsign
            v = g * (qd @ j.c)
            tau -= g * (T + k * h * v + dl * v) * j.c
            Dm += (h * dl + h * h * k) * np.outer(j.c, j.c)
    return tau, Dm


def hinge_terms(ang, qd1, lo, hi, h, k_soft, k_hard, k_d, band):
    """(torque, D addition) of a hinge's soft stops"""
    b = min(band, 0.25 * (hi - lo))
    tau = 0.0
    dd = 0.0
    for sgm, x in ((1.0, ang - (hi - b)), (-1.0, (lo + b) - ang)):
        if x > 0:
            T, k = soft_stop(x, b, k_soft, k_hard)
            dl = k_d * min(x / b, 1.0)
            v = sgm * qd1
            tau -= sgm * (T + k * h * v + dl * v)
            dd += h * dl + h * h * k
    return tau, dd


def attach(links, joints=None):
    """put the anatomical joints on a Link list (fs_ref / fs_nb read l.anat; hinges get their axis and range)"""
    if joints is None:
        joints = compute(links)
    for l, j in zip(links, joints):
        l.anat = j
        if j is None:
            continue
        if j.kind == 'ball':
            l.lim = None
        else:
            l.lim = np.array([[j.lo, j.hi]])
    return links


# -- the game's file ---------------------------------------------------------------------------------------------
def write(path, links, joints):
    def v3(v):
        return ' '.join(f'{x:.6f}' for x in v)
    with open(path, 'w', encoding='utf8') as f:
        f.write(f'# ARAG anatomical joints (fs_joints.py from {os.path.basename(REF)}). soft {K_SOFT} band {BAND_DEG}\n')
        f.write(f'joints {len(links)} soft {K_SOFT} band {np.radians(BAND_DEG):.6f}\n')
        for i, (l, j) in enumerate(zip(links, joints)):
            if j is None:
                continue
            if j.kind == 'ball':
                f.write(f'ball {i} {l.name} {v3(j.n)} {v3(j.af)} {v3(j.aa)} {v3(j.c)} {v3(j.rng)} {j.tsign:.0f}\n')
            else:
                # + the anatomical sign and reference angle (rad): the game's JOINT DESIGN edits hinges in anatomical degrees
                f.write(f'hinge {i} {l.name} {j.lo:.6f} {j.hi:.6f} {j.sgn:.0f} {np.radians(j.ref[0]):.6f}\n')


def report(links, joints):
    print(f'{"joint":11s} {"kind":5s} {"reference stance (anatomical deg)":36s} {"range (deg)":40s}')
    bad = 0
    for l, j in zip(links, joints):
        if j is None:
            continue
        k = key_of(l.name)
        rom = ROM[k]
        if j.kind == 'ball':
            f, a, t = j.ref
            refs = f'flex {f:6.1f}  abd {a:6.1f}  twist {t:5.1f}'
            rng = f'flex {rom[0]}..{rom[1]}  abd {rom[2]}..{rom[3]}  tw {rom[4]}..{rom[5]}'
            F = rom[1] if f > 0 else -rom[0]
            A = rom[3] if a > 0 else -rom[2]
            inside = (f / max(F, 1e-3)) ** 2 + (a / max(A, 1e-3)) ** 2 <= 1 and rom[4] <= t <= rom[5]
        else:
            refs = f'angle {j.ref[0]:6.1f}  (flex = {j.sgn:+.0f} x joint)'
            rng = f'{rom[0]}..{rom[1]}  (joint angle {np.degrees(j.lo):.0f}..{np.degrees(j.hi):.0f})'
            inside = rom[0] - 0.01 <= j.ref[0] <= rom[1] + 0.01
        if not inside:
            bad += 1
        print(f'{l.name:11s} {j.kind:5s} {refs:36s} {rng:40s} {"" if inside else "<- REFERENCE OUTSIDE"}')
    return bad


def main():
    import fs_ref as fs
    links, _ = fs.load_model(REF, dt=np.float64, joints=False)
    joints = compute(links)
    bad = report(links, joints)
    # mirror check: left and right should describe the same joint
    by = {l.name: (l, j) for l, j in zip(links, joints)}
    print()
    for nm in ('clavicle', 'upperArm', 'foreArm', 'hand', 'thigh', 'shin', 'foot'):
        jl, jr = by[nm + 'L'][1], by[nm + 'R'][1]
        print(f'{nm:9s} reference L {np.round(jl.ref, 1)}  R {np.round(jr.ref, 1)}')
    if LIMITS_USED:
        print(f'\ndesigned limits from {LIMITS_USED}: ' + ', '.join(f'{k} {v}' for k, v in DESIGNED.items()))
    if '--check' not in sys.argv:
        write(OUT, links, joints)
        print(f'\nwrote {OUT}')
    if bad:
        print(f'{bad} joint(s) start outside their range: check the neutral / sign for them')


if __name__ == '__main__':
    main()
