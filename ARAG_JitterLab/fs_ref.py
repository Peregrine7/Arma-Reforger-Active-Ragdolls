"""Reference FEATHERSTONE ragdoll (articulated-body algorithm, reduced coordinates) - the maths the Enforce
port will run, testable here without a recompile.

* 20 bodies (the ragdoll's 20-body layout and masses), 47 DOF: free root (pelvis), 3-DOF QUATERNION joints
  (spine x3, neck, head, clavicles, shoulders, hips), 1-DOF hinges (elbows, wrists, knees, ankles).
* Joints are exact by construction (no drift, no stretch, mass ratios irrelevant).
* Joint drives: IMPLICIT PD inside the ABA (D' = D + h Kd + h^2 Kp) - stable at any gain.
* Ground: IMPLICIT spring-damper contact folded into the touching link's articulated inertia (stable at any
  stiffness, O(n), no extra passes), on four spheres per foot against a plane a few mm ABOVE the real ground.
  Friction: STICK / SLIP per contact sphere (Coulomb). Stick: a tangential anchor spring-damper (no creep);
  when the solved friction force passes mu x normal force the contact SLIPS: no spring, an implicit drag sized
  to mu x the last normal force at the current slip speed (never more than Coulomb), back to stick below
  V_STICK. A contact that lands with a sideways speed starts slipping.
* dtype float32 by default (Enforce floats are 32-bit).

Frames: world y up, x right, z forward. Every link frame is world-aligned in the rest pose, origin at its joint.
"""
import numpy as np

G = 9.81
DEPEN_SPEED = 1.5      # m/s: a sphere starting inside the ground is pushed out no faster (game: s_fDepenSpeed)
V_STICK = 0.05         # m/s: a slipping contact slower than this sticks again (game: V_STICK)


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], dtype=v.dtype)


def Xmat(E, r):
    """Plucker transform A -> B: E rotates A coords into B coords, r = B's origin in A coords."""
    X = np.zeros((6, 6), dtype=E.dtype)
    X[:3, :3] = E
    X[3:, 3:] = E
    X[3:, :3] = -E @ skew(r)
    return X


def crm(v):
    m = np.zeros((6, 6), dtype=v.dtype)
    m[:3, :3] = skew(v[:3])
    m[3:, 3:] = skew(v[:3])
    m[3:, :3] = skew(v[3:])
    return m


def crf(v):
    return -crm(v).T


def spatial_inertia(m, c, Ic, dt):
    cx = skew(np.asarray(c, dtype=dt))
    I = np.zeros((6, 6), dtype=dt)
    I[:3, :3] = Ic + m * cx @ cx.T
    I[:3, 3:] = m * cx
    I[3:, :3] = m * cx.T
    I[3:, 3:] = m * np.eye(3, dtype=dt)
    return I


def point_inertia(r, K):
    """The implicit contact as an anisotropic 'mass' K (3x3) at point r (link coords)."""
    rx = skew(r)
    I = np.zeros((6, 6), dtype=r.dtype)
    I[:3, :3] = rx @ K @ rx.T
    I[:3, 3:] = rx @ K
    I[3:, :3] = K @ rx.T
    I[3:, 3:] = K
    return I


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], dtype=a.dtype)


def qexp(w, h):
    ang = np.linalg.norm(w) * h
    if ang < 1e-9:
        return np.array([1, *(0.5 * h * w)], dtype=w.dtype)
    ax = w / np.linalg.norm(w)
    return np.array([np.cos(ang / 2), *(np.sin(ang / 2) * ax)], dtype=w.dtype)


def qrot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]], dtype=q.dtype)


def qlog(q):
    """rotation vector of a unit quaternion (shortest way)"""
    if q[0] < 0:
        q = -q
    s = np.linalg.norm(q[1:])
    if s < 1e-9:
        return 2 * q[1:]
    return 2 * np.arctan2(s, q[0]) * q[1:] / s


def axis_rot(a, th, dt):
    a = np.asarray(a, dtype=dt)
    K = skew(a)
    return np.eye(3, dtype=dt) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def cyl_inertia(m, r, L, axis, dt):
    """solid cylinder: about its long axis m r^2 / 2, across m (3 r^2 + L^2) / 12"""
    long = 0.5 * m * r * r
    across = m * (3 * r * r + L * L) / 12
    d = np.full(3, across, dtype=dt)
    d[axis] = long
    return np.diag(d).astype(dt)


class Link:
    def __init__(self, name, parent, jtype, pivot, mass, com, Ic, axis=None):
        self.name, self.parent, self.jtype = name, parent, jtype
        self.pivot = np.asarray(pivot, float)       # world, rest pose
        self.mass, self.com, self.Ic = mass, np.asarray(com, float), Ic
        self.axis = axis
        self.contacts = []                          # (local point, radius)
        self.kp = 0.0
        self.kd = 0.0
        self.lim = None                             # per DOF (lo, hi) rad: implicit one-sided limit springs
        self.jd = None                              # joint damping N m s / rad (None = the sim's base)


def build_20body(dt=np.float32, foot_mass=1.1, scale_upper=1.0):
    """The ragdoll's 20-body layout and masses (ARAG_Ragdoll AddBody), standing, arms hanging."""
    L = []

    def add(name, parent, jtype, pivot, mass, com_world, Ic, axis=None):
        pl = Link(name, parent, jtype, pivot, mass, np.asarray(com_world) - np.asarray(pivot), Ic.astype(dt), axis)
        L.append(pl)
        return len(L) - 1

    su = scale_upper
    pel = add('pelvis', -1, 'free', (0, 0.95, 0), 11.0 * su, (0, 0.97, 0), np.diag([0.08, 0.08, 0.06]) * 11 / 11 * 0.5 * su)
    sl = add('spineLow', pel, 'ball', (0, 1.02, 0), 8.0 * su, (0, 1.085, 0), cyl_inertia(8 * su, 0.12, 0.13, 1, dt))
    sh = add('spineHigh', sl, 'ball', (0, 1.15, 0), 9.0 * su, (0, 1.215, 0), cyl_inertia(9 * su, 0.13, 0.13, 1, dt))
    ch = add('chest', sh, 'ball', (0, 1.28, 0), 10.0 * su, (0, 1.39, 0), cyl_inertia(10 * su, 0.14, 0.22, 1, dt))
    nk = add('neck', ch, 'ball', (0, 1.50, 0), 1.2 * su, (0, 1.54, 0), cyl_inertia(1.2 * su, 0.045, 0.08, 1, dt))
    add('head', nk, 'ball', (0, 1.58, 0), 5.0 * su, (0, 1.68, 0), np.eye(3) * 0.4 * 5 * su * 0.1 ** 2)
    for s, sx in (('L', -1), ('R', 1)):
        cl = add('clavicle' + s, ch, 'ball', (0.03 * sx, 1.45, 0), 1.5 * su, (0.105 * sx, 1.45, 0), cyl_inertia(1.5 * su, 0.04, 0.15, 0, dt))
        ua = add('upperArm' + s, cl, 'ball', (0.18 * sx, 1.45, 0), 2.2 * su, (0.18 * sx, 1.31, 0), cyl_inertia(2.2 * su, 0.05, 0.28, 1, dt))
        fa = add('foreArm' + s, ua, 'rev', (0.18 * sx, 1.17, 0), 1.4 * su, (0.18 * sx, 1.05, 0), cyl_inertia(1.4 * su, 0.042, 0.24, 1, dt), axis=(1, 0, 0))
        add('hand' + s, fa, 'rev', (0.18 * sx, 0.93, 0), 0.5 * su, (0.18 * sx, 0.89, 0), cyl_inertia(0.5 * su, 0.04, 0.08, 1, dt), axis=(1, 0, 0))
    for s, sx in (('L', -1), ('R', 1)):
        th = add('thigh' + s, pel, 'ball', (0.09 * sx, 0.90, 0), 8.0, (0.09 * sx, 0.70, 0), cyl_inertia(8, 0.07, 0.40, 1, dt))
        sn = add('shin' + s, th, 'rev', (0.09 * sx, 0.50, 0), 3.5, (0.09 * sx, 0.29, 0), cyl_inertia(3.5, 0.05, 0.42, 1, dt), axis=(1, 0, 0))
        ft = add('foot' + s, sn, 'rev', (0.09 * sx, 0.08, 0), foot_mass, (0.09 * sx, 0.04, 0.05), np.diag([0.0055, 0.0060, 0.0012]) * foot_mass / 1.1, axis=(1, 0, 0))
        # four contact spheres: heel / ball, left / right (local to the ankle pivot), r 2.5 cm
        for zc in (-0.06, 0.15):
            for xc in (-0.035, 0.035):
                L[ft].contacts.append((np.array([xc, 0.025 - 0.08, zc], dtype=dt), 0.025))
    # every other body: contact spheres along its segment (capsule as spheres), so a fallen ragdoll lies ON the ground
    seg = {'pelvis': [((-0.10, 0.02, 0), 0.10), ((0.10, 0.02, 0), 0.10), ((0, 0.04, 0), 0.11)],
           'spineLow': [((0, 0.065, 0), 0.11)], 'spineHigh': [((0, 0.065, 0), 0.12)],
           'chest': [((0, 0.07, 0), 0.13), ((0, 0.17, 0), 0.12)], 'neck': [((0, 0.04, 0), 0.045)],
           'head': [((0, 0.10, 0), 0.10)], 'clavicle': [((0.075, 0, 0), 0.04)],
           'upperArm': [((0, -0.06, 0), 0.05), ((0, -0.22, 0), 0.05)], 'foreArm': [((0, -0.05, 0), 0.042), ((0, -0.19, 0), 0.042)],
           'hand': [((0, -0.05, 0), 0.04)], 'thigh': [((0, -0.08, 0), 0.07), ((0, -0.30, 0), 0.065)],
           'shin': [((0, -0.10, 0), 0.05), ((0, -0.30, 0), 0.05)]}
    for l in L:
        for key, sph in seg.items():
            if l.name.startswith(key):
                side = 1 if l.name.endswith('R') else -1
                for (pt, rad) in sph:
                    pt = np.array(pt, dtype=dt)
                    if key == 'clavicle':
                        pt[0] *= side
                    l.contacts.append((pt, rad))
    # joint LIMITS (deg; x flex, y twist, z side) - signs from the rest pose (limbs down, spine up, foot forward)
    lims = {'spineLow': [(-15, 30), (-15, 15), (-15, 15)], 'spineHigh': [(-15, 30), (-15, 15), (-20, 20)],
            'chest': [(-10, 20), (-10, 10), (-15, 15)], 'neck': [(-30, 40), (-40, 40), (-25, 25)],
            'head': [(-20, 25), (-30, 30), (-15, 15)], 'clavicle': [(-15, 15), (-15, 15), (-15, 15)],
            'upperArm': [(-160, 50), (-40, 40), (-100, 100)], 'foreArm': [(-145, 0)], 'hand': [(-60, 60)],
            'thigh': [(-120, 20), (-40, 40), (-40, 40)], 'shin': [(0, 140)], 'foot': [(-25, 45)]}
    for l in L:
        for key, lv in lims.items():
            if l.name.startswith(key):
                l.lim = np.radians(np.array(lv, dtype=float)).astype(dt)
    # per-joint velocity damping (ragdoll practice 0.2..2, higher on the light ends: ankles, wrists)
    jd = {'spineLow': 0.5, 'spineHigh': 0.5, 'chest': 0.5, 'neck': 0.5, 'head': 0.5, 'clavicle': 0.5, 'upperArm': 0.5,
          'foreArm': 1.0, 'hand': 2.0, 'thigh': 0.5, 'shin': 1.0, 'foot': 2.0}
    for l in L:
        for key, v in jd.items():
            if l.name.startswith(key):
                l.jd = v
    return L


class Sim:
    def __init__(self, links, dt=np.float32, h=1 / 60, k_n=2e5, c_n=3000.0, k_t=1e5, c_t=2000.0, mu=1.0, skin=0.003,
                 ground_y=0.0, base_kd=2.0, lim_kp=1500.0, lim_kd=60.0, lim_band=0.0, lin_damp=0.05, ang_damp=0.85,
                 joint_damp=True, self_k=50000.0, self_c=600.0, lim_soft=None, lim_bandw=None, coulomb='lagged',
                 momentum_fix=True, energy_fix=True):
        import fs_joints
        # FRICTION LAW. 'lagged' (the old one, training until now): a slipping contact's drag is sized from the
        # normal force of the step before (first touch: the predicted spring force) - after impacts several times
        # mu x the real one (BUGS.md). 'exact': the friction is -mu s^ x the normal force of THIS solve, implicit in
        # the same solve (a non-symmetric contact 'mass' mn (n - mu s^) n^T); a slipping contact that ends up
        # pulling gets no friction, one whose slide the friction would reverse within the step sticks (a re-solve
        # of that step, rare). The game's ARAG_FsRagdoll since 2026-12-08.
        self.coulomb = coulomb
        # MOMENTUM BUDGET: semi-implicit Euler in joint coordinates is not momentum-conserving (a fast-spinning
        # body gains speed by itself: ~(h w)^2 / 2 a step; a joint slamming its limit kicks the whole body), and the
        # self-collision pairs are each solved against a fixed partner (their pushes do not cancel). After each
        # step the error is projected out: total linear and angular momentum change by the EXTERNAL wrench of the
        # solve only (contacts, gravity, damping, pushes; the pair forces are internal), as one rigid motion of
        # the whole body through the root. The game's ARAG_FsRagdoll the same (2026-12-08)
        self.momentum_fix = momentum_fix
        # ENERGY BUDGET (with the momentum budget): the explicit velocity-product terms make energy when joints spin
        # fast (a joint at 20 rad/s between pelvis and spine: NaN in 20 steps, no damping); the kinetic energy may
        # only grow by the work the forces did - the excess comes out of the internal motion
        self.energy_fix = energy_fix
        self.nofric, self.stick_now, self.slip_now = set(), set(), {}
        self.coulomb_redos = 0
        self.lim_soft = float(fs_joints.K_SOFT if lim_soft is None else lim_soft)
        self.lim_bandw = float(np.radians(fs_joints.BAND_DEG) if lim_bandw is None else lim_bandw)
        self.self_k, self.self_c = dt(self_k), dt(self_c)
        self.lin_damp, self.ang_damp, self.joint_damp = dt(lin_damp), dt(ang_damp), joint_damp
        self.base_kd, self.lim_kp, self.lim_kd, self.lim_band = dt(base_kd), dt(lim_kp), dt(lim_kd), dt(lim_band)
        self.L, self.dt, self.h = links, dt, dt(h)
        self.k_n, self.c_n, self.k_t, self.c_t, self.mu = dt(k_n), dt(c_n), dt(k_t), dt(c_t), dt(mu)
        self.ground = dt(ground_y + skin)     # OUR contact plane, a few mm above the real ground
        n = len(links)
        self.I = []
        self.rtree = []
        self.rr = []
        for i, l in enumerate(links):
            self.I.append(spatial_inertia(dt(l.mass), l.com.astype(dt), l.Ic.astype(dt), dt))
            if getattr(l, 'tree', None) is not None:
                self.rtree.append(np.asarray(l.tree, dtype=dt))
            else:
                par = links[l.parent].pivot if l.parent >= 0 else np.zeros(3)
                self.rtree.append((l.pivot - par).astype(dt))
            self.rr.append(np.asarray(getattr(l, 'rr', np.eye(3)), dtype=dt))
        # state
        self.q = []
        self.qd = []
        for l in links:
            if l.jtype == 'free':
                self.q.append([np.array([1, 0, 0, 0], dtype=dt), np.asarray(getattr(l, 'root_pos', l.pivot), dtype=dt)])
                self.qd.append(np.zeros(6, dtype=dt))
            elif l.jtype == 'ball':
                self.q.append(np.array([1, 0, 0, 0], dtype=dt))
                self.qd.append(np.zeros(3, dtype=dt))
            else:
                self.q.append(dt(0))
                self.qd.append(np.zeros(1, dtype=dt))
        self.qt = [None if l.jtype == 'free' else (np.array([1, 0, 0, 0], dtype=dt) if l.jtype == 'ball' else dt(0)) for l in links]
        self.anchor = {}          # (link, contact index) -> world anchor point
        self.slip = {}            # (link, contact index) -> slipping (Coulomb drag, no anchor spring)
        self.fns = {}             # (link, contact index) -> last solved normal force (N)
        self.ext = [np.zeros(6, dtype=dt) for _ in links]   # extra world force at the link COM (push tests)
        self.log_contact = []
        # SELF-COLLISION sphere pairs: bodies not joined to each other, minus sphere pairs already touching at rest
        self.pairs = []

        def rest(l, rc):
            if getattr(l, 'rest_R', None) is not None:
                return l.rest_P + l.rest_R @ rc
            return l.pivot + rc
        for a in range(n):
            for b in range(a + 1, n):
                if links[b].parent == a or links[a].parent == b:
                    continue
                for ia, (rca, ra) in enumerate(links[a].contacts):
                    for ib, (rcb, rb) in enumerate(links[b].contacts):
                        d0 = np.linalg.norm(rest(links[a], rca) - rest(links[b], rcb))
                        if d0 > ra + rb + 0.005:
                            self.pairs.append((a, ia, b, ib))
        self.self_pen = 0.0
        self.last_tau = [None] * n
        # the same pairs as arrays (one vectorised distance check per step)
        if self.pairs:
            self.pA = np.array([p[0] for p in self.pairs])
            self.pB = np.array([p[2] for p in self.pairs])
            self.pRA = np.array([links[p[0]].contacts[p[1]][0] for p in self.pairs], dtype=dt)
            self.pRB = np.array([links[p[2]].contacts[p[3]][0] for p in self.pairs], dtype=dt)
            self.pRad = np.array([links[p[0]].contacts[p[1]][1] + links[p[2]].contacts[p[3]][1] for p in self.pairs], dtype=dt)

    def S(self, l):
        dt = self.dt
        if l.jtype == 'free':
            return np.eye(6, dtype=dt)
        if l.jtype == 'ball':
            S = np.zeros((6, 3), dtype=dt)
            S[:3, :3] = np.eye(3, dtype=dt)
            return S
        S = np.zeros((6, 1), dtype=dt)
        S[:3, 0] = np.asarray(l.axis, dtype=dt)
        return S

    COULOMB_PASSES = 4

    def step(self):
        if self.coulomb != 'exact':
            return self._step()
        import copy
        self.nofric, self.stick_now, self.slip_now = set(), set(), {}
        for k in range(self.COULOMB_PASSES):
            trial = copy.deepcopy(self)
            trial.new_nofric, trial.new_stick, trial.new_slip = set(), set(), {}
            trial._step()
            if not (trial.new_nofric or trial.new_stick or trial.new_slip) or k == self.COULOMB_PASSES - 1:
                break
            self.nofric |= trial.new_nofric
            self.stick_now |= trial.new_stick
            for key, sd in trial.new_slip.items():
                self.slip_now[key] = sd
                self.stick_now.discard(key)
            self.coulomb_redos += 1
        trial.coulomb_redos = self.coulomb_redos
        trial.nofric, trial.stick_now, trial.slip_now = set(), set(), {}
        self.__dict__.update(trial.__dict__)

    def _step(self):
        L, dt, h = self.L, self.dt, self.h
        exact = self.coulomb == 'exact'
        slipx = {}                # exact slipping contacts this solve: key -> (slide direction, slide speed)
        stickx = {}               # exact sticking contacts this solve
        n = len(L)
        R = [None] * n
        P = [None] * n
        X = [None] * n
        v = [None] * n
        c = [None] * n
        IA = [None] * n
        pA = [None] * n
        Ss = [self.S(l) for l in L]
        gup = np.array([0, G, 0], dtype=dt)
        contacts = []
        # pass 1
        for i, l in enumerate(L):
            if l.jtype == 'free':
                quat, pos = self.q[i]
                R[i] = qrot(quat)
                P[i] = pos
                X[i] = Xmat(R[i].T, pos)
                v[i] = self.qd[i].copy()
                vJ = self.qd[i]
            else:
                Rj = self.rr[i] @ (qrot(self.q[i]) if l.jtype == 'ball' else axis_rot(l.axis, self.q[i], dt))
                R[i] = R[l.parent] @ Rj
                P[i] = P[l.parent] + R[l.parent] @ self.rtree[i]
                X[i] = Xmat(Rj.T, self.rtree[i])
                vJ = Ss[i] @ self.qd[i]
                v[i] = X[i] @ v[l.parent] + vJ
            c[i] = crm(v[i]) @ vJ
            IA[i] = self.I[i].copy()
            pA[i] = crf(v[i]) @ self.I[i] @ v[i]
            if self.lin_damp > 0 or self.ang_damp > 0:
                # BODY DAMPING, implicit: f = -cl m (v_com + h a_com), tau = -ca Ic (w + h alpha)
                rcm = l.com.astype(dt)
                Kc = (h * self.lin_damp * dt(l.mass)) * np.eye(3, dtype=dt)
                IA[i] = IA[i] + point_inertia(rcm, Kc)
                IA[i][:3, :3] = IA[i][:3, :3] + h * self.ang_damp * l.Ic.astype(dt)
                vcm = v[i][3:] + np.cross(v[i][:3], rcm)
                fd = -self.lin_damp * dt(l.mass) * vcm + Kc @ (R[i].T @ gup)     # + undo the fake +g
                pA[i] = pA[i] - np.concatenate([np.cross(rcm, fd), fd])
                pA[i][:3] = pA[i][:3] + self.ang_damp * (l.Ic.astype(dt) @ v[i][:3])
            if np.any(self.ext[i]):
                F = self.ext[i][:3]
                rc = l.com.astype(dt)
                fl = R[i].T @ F
                pA[i] = pA[i] - np.concatenate([np.cross(rc, fl), fl])
            # GROUND CONTACT (implicit spring-damper + anchored friction)
            for ci, (rc, rad) in enumerate(l.contacts):
                pw = P[i] + R[i] @ rc
                d = self.ground - (pw[1] - dt(rad))          # penetration of OUR plane (> 0 = in)
                key = (i, ci)
                if d <= 0 or (exact and key in self.nofric):
                    # (exact: released - its solved normal force pulled; the ground only pushes)
                    self.anchor.pop(key, None)
                    self.slip.pop(key, None)
                    continue
                # DEPENETRATION cap (as the game: ARAG_FsRagdoll.DepenCap): pushed out no faster than DEPEN_SPEED
                d = min(d, dt(DEPEN_SPEED * (h + self.c_n / self.k_n)))
                w = v[i][:3]
                vl = v[i][3:] + np.cross(w, rc)              # point velocity, link coords
                vw = R[i] @ vl
                vn = vw[1]
                vt = vw.copy()
                vt[1] = 0
                vtn = float(np.linalg.norm(vt))
                mn = h * h * self.k_n + h * self.c_n
                mt = h * h * self.k_t + h * self.c_t
                Fn0 = self.k_n * (d - h * vn) - self.c_n * vn
                if key not in self.anchor:
                    self.anchor[key] = np.array([pw[0], 0, pw[2]], dtype=dt)
                    self.slip[key] = vtn > V_STICK              # landing with a sideways speed: slips
                    self.fns[key] = max(float(Fn0), 0.0)
                held = exact and key in self.stick_now
                if held and self.slip[key]:
                    self.slip[key] = False                      # the friction would reverse its slide: sticks here
                    self.anchor[key] = np.array([pw[0], 0, pw[2]], dtype=dt)
                if exact and key in self.slip_now:
                    self.slip[key] = True                       # held more than mu x its normal force: slips now
                if self.slip[key] and vtn < V_STICK and not (exact and key in self.slip_now):
                    self.slip[key] = False                      # slowed down: sticks again, here
                    self.anchor[key] = np.array([pw[0], 0, pw[2]], dtype=dt)
                if not self.slip[key]:
                    s = pw - self.anchor[key]
                    s[1] = 0
                    Ft0 = -self.k_t * (s + h * vt) - self.c_t * vt
                    if vtn > V_STICK and np.linalg.norm(Ft0) > self.mu * self.fns[key] and not held:
                        self.slip[key] = True               # would hold more than Coulomb allows: slips now
                if self.slip[key] and exact:
                    # EXACT Coulomb: F = (n - mu s^) Fn, Fn = Fn0 - mn n.a - the friction follows this solve's
                    # normal force (no friction on a contact found pulling)
                    sh = self.slip_now.get(key) if vtn < 1e-4 or key in self.slip_now else None
                    if sh is None:
                        sh = (vt / vtn).astype(dt)
                    sh = np.asarray(sh, dtype=dt)
                    muk = self.mu
                    tdir = (np.array([0, 1, 0], dtype=dt) - muk * sh).astype(dt)
                    F0 = (tdir * Fn0).astype(dt)
                    Kw = (mn * np.outer(tdir, np.array([0, 1, 0], dtype=dt))).astype(dt)
                    slipx[key] = (sh, vtn)
                else:
                    if exact:
                        stickx[key] = vtn
                    if self.slip[key]:
                        # Coulomb: drag mu x normal force at this slip speed, implicit (it eases off as it slows)
                        cs = dt(self.mu * self.fns[key] / vtn)
                        mt = h * cs
                        Ft0 = -cs * vt
                    F0 = Ft0.copy()
                    F0[1] = Fn0
                    Kw = np.diag(np.array([mt, mn, mt], dtype=dt))
                # the fake +g base acceleration (gravity trick) shifts every acceleration: undo it here
                F0 = F0 + Kw @ gup
                Kl = R[i].T @ Kw @ R[i]
                IA[i] = IA[i] + point_inertia(rc, Kl)
                fl = R[i].T @ F0
                pA[i] = pA[i] - np.concatenate([np.cross(rc, fl), fl])
                contacts.append((i, ci, rc, Kw, F0))
        # SELF-COLLISION: each side implicit against the other's point moving at its current velocity
        self.self_pen = 0.0
        if self.pairs:
            Rs = np.array(R)
            Ps = np.array(P)
            PA = Ps[self.pA] + np.einsum('nij,nj->ni', Rs[self.pA], self.pRA)
            PB = Ps[self.pB] + np.einsum('nij,nj->ni', Rs[self.pB], self.pRB)
            DD = np.linalg.norm(PA - PB, axis=1)
            hits = np.nonzero(DD < self.pRad)[0]
        else:
            hits = []
        for hk in hits:
            (a, ia, b, ib) = self.pairs[hk]
            rca, ra = L[a].contacts[ia]
            rcb, rb = L[b].contacts[ib]
            pa = PA[hk]
            pb = PB[hk]
            dv = pa - pb
            dist = float(DD[hk])
            pen = dt(ra + rb - dist)
            if pen <= 0:
                continue
            self.self_pen = max(self.self_pen, float(pen))
            if self.self_k <= 0:
                continue
            nrm = (dv / dist).astype(dt) if dist > 1e-6 else np.array([0, 1, 0], dtype=dt)
            va = R[a] @ (v[a][3:] + np.cross(v[a][:3], rca))
            vb = R[b] @ (v[b][3:] + np.cross(v[b][:3], rcb))
            vn = dt(np.dot(va - vb, nrm))
            f = self.self_k * (pen - h * vn) - self.self_c * vn
            mn = h * h * self.self_k + h * self.self_c
            for (i, rc, nn) in ((a, rca, nrm), (b, rcb, -nrm)):
                Kw = (mn * np.outer(nn, nn)).astype(dt)
                F0 = nn * f + Kw @ gup
                Kl = R[i].T @ Kw @ R[i]
                IA[i] = IA[i] + point_inertia(rc, Kl)
                fl = R[i].T @ F0
                pA[i] = pA[i] - np.concatenate([np.cross(rc, fl), fl])
        # pass 2
        U = [None] * n
        W = [None] * n            # S^T IA (= U^T while every contact 'mass' is symmetric)
        Dinv = [None] * n
        u = [None] * n
        for i in range(n - 1, -1, -1):
            l = L[i]
            S = Ss[i]
            U[i] = IA[i] @ S
            W[i] = S.T @ IA[i]
            D = S.T @ U[i]
            tau = np.zeros(S.shape[1], dtype=dt)
            kpv = getattr(l, 'kpv', None)
            kdv = getattr(l, 'kdv', None)
            if kpv is None:
                kpv = np.full(S.shape[1], l.kp, dtype=dt)
                kdv = np.full(S.shape[1], l.kd, dtype=dt)
            if l.jtype != 'free' and (np.any(kpv > 0) or np.any(kdv > 0)):
                kpv = np.asarray(kpv, dtype=dt).copy()
                kdv = np.asarray(kdv, dtype=dt).copy()
                if l.jtype == 'ball':
                    err = qlog(qmul(np.array([self.qt[i][0], *(-self.qt[i][1:])], dtype=dt), self.q[i]))
                else:
                    err = np.array([self.q[i] - self.qt[i]], dtype=dt)
                tau = -kpv * (err + h * self.qd[i]) - kdv * self.qd[i]
                tmax = getattr(l, 'tmax', None)
                if tmax:
                    # MUSCLE STRENGTH: past the joint's max torque the gains shrink (still implicit, still stable)
                    over = np.abs(tau) / dt(tmax)
                    sc = np.where(over > 1, 1 / np.maximum(over, 1e-6), 1).astype(dt)
                    kpv *= sc
                    kdv *= sc
                    tau = tau * sc
                self.last_tau[i] = tau
                D = D + np.diag(h * kdv + h * h * kpv).astype(dt)
            if l.jtype != 'free':
                # base damping (always) + LIMITS: a stiff implicit spring on each DOF outside its range
                kb = dt(l.jd if (self.joint_damp and l.jd is not None) else self.base_kd)
                kdiag = np.full(S.shape[1], kb, dtype=dt)
                kpdiag = np.zeros(S.shape[1], dtype=dt)
                tau = tau - kb * self.qd[i]
                anat = getattr(l, 'anat', None)
                if anat is not None:
                    # ANATOMICAL limits: swing-twist cone / hinge range, soft band + hard stop (fs_joints)
                    import fs_joints
                    if l.jtype == 'ball':
                        tl, Dl = fs_joints.ball_terms(self.q[i], self.qd[i].astype(float), anat, float(h), self.lim_soft,
                                                      float(self.lim_kp), float(self.lim_kd), self.lim_bandw)
                    else:
                        tl, dd = fs_joints.hinge_terms(float(self.q[i]), float(self.qd[i][0]), anat.lo, anat.hi, float(h),
                                                       self.lim_soft, float(self.lim_kp), float(self.lim_kd), self.lim_bandw)
                        tl, Dl = np.array([tl]), np.array([[dd]])
                    tau = tau + tl.astype(dt)
                    D = D + Dl.astype(dt)
                elif l.lim is not None:
                    ang = qlog(self.q[i]) if l.jtype == 'ball' else np.array([self.q[i]], dtype=dt)
                    for k in range(S.shape[1]):
                        lo, hi = l.lim[k]
                        ex = ang[k] - hi if ang[k] > hi else (ang[k] - lo if ang[k] < lo else 0)
                        if ex != 0:
                            tau[k] = tau[k] - self.lim_kp * (ex + h * self.qd[i][k])
                            kpdiag[k] += self.lim_kp
                        if ang[k] > hi - self.lim_band or ang[k] < lo + self.lim_band:
                            # damping in a band BEFORE the limit too: a joint resting on its limit cannot chatter
                            tau[k] = tau[k] - self.lim_kd * self.qd[i][k]
                            kdiag[k] += self.lim_kd
                D = D + np.diag(h * kdiag + h * h * kpdiag).astype(dt)
            Dinv[i] = np.linalg.inv(D).astype(dt)
            u[i] = tau - S.T @ pA[i]
            if l.parent >= 0:
                Ia = IA[i] - U[i] @ Dinv[i] @ W[i]
                pa = pA[i] + Ia @ c[i] + U[i] @ (Dinv[i] @ u[i])
                IA[l.parent] = IA[l.parent] + X[i].T @ Ia @ X[i]
                pA[l.parent] = pA[l.parent] + X[i].T @ pa
        # pass 3
        a = [None] * n
        a0 = np.array([0, 0, 0, 0, G, 0], dtype=dt)
        qdd = [None] * n
        for i, l in enumerate(L):
            ap = X[i] @ (a0 if l.parent < 0 else a[l.parent]) + c[i]
            qdd[i] = Dinv[i] @ (u[i] - W[i] @ ap)
            a[i] = ap + Ss[i] @ qdd[i]
        if self.momentum_fix:
            # MOMENTUM BUDGET: P, L (about the COM) now, and their rates from the solve: sum of m a_com (Newton-
            # Euler: joint forces cancel). The self-collision forces stay in: each pair is implicit against a
            # fixed partner, so its two sides do not cancel exactly; correcting that as one rigid motion put
            # energy in at landings. The budget removes only the integrator's drift (symmetric pairs: later)
            mtot = 0.0
            xs, vs, acs = [], [], []
            for i, l in enumerate(L):
                rc = l.com.astype(np.float64)
                w = v[i][:3].astype(np.float64)
                vo = v[i][3:].astype(np.float64)
                al = a[i][:3].astype(np.float64)
                ao = a[i][3:].astype(np.float64)
                vc = vo + np.cross(w, rc)
                acl = ao + np.cross(al, rc) + np.cross(w, vc)
                xs.append(P[i] + R[i] @ rc)
                vs.append(R[i] @ vc)
                acs.append(R[i] @ acl - gup)
                mtot += float(l.mass)
            ms = np.array([float(l.mass) for l in L])
            xs, vs, acs = np.array(xs), np.array(vs), np.array(acs)
            com = (ms[:, None] * xs).sum(0) / mtot
            F = (ms[:, None] * acs).sum(0)
            Lc = np.zeros(3)
            T = np.zeros(3)
            for i, l in enumerate(L):
                Ic = l.Ic.astype(np.float64)
                w = v[i][:3].astype(np.float64)
                al = a[i][:3].astype(np.float64)
                rr = xs[i] - com
                Lc += np.cross(rr, ms[i] * vs[i]) + R[i] @ (Ic @ w)
                T += np.cross(rr, ms[i] * acs[i]) + R[i] @ (Ic @ al + np.cross(w, Ic @ w))
            P0 = (ms[:, None] * vs).sum(0)
            self._mom_target = (P0 + float(h) * F, Lc + float(h) * T, ms, mtot)
            # ENERGY BUDGET: the kinetic energy may grow only by the work the forces did this step - sum over links
            # of v_mid . f, f = I a + v x* I v (the net force on the link as solved, real accelerations), v_mid at
            # this configuration with the mean of the old and new joint rates: the joint constraint forces do no
            # work and drop out; the velocity-product terms (no work in reality, explicit here) are not counted
            E0 = 0.0
            Wk = 0.0
            v1 = [None] * n
            for i, l in enumerate(L):
                qd1 = (self.qd[i] + h * qdd[i]).astype(np.float64)
                vj = Ss[i].astype(np.float64) @ qd1
                v1[i] = vj if l.jtype == 'free' else X[i].astype(np.float64) @ v1[l.parent] + vj
                v0 = v[i].astype(np.float64)
                I6 = self.I[i].astype(np.float64)
                ar = a[i].astype(np.float64).copy()
                ar[3:] -= R[i].T @ gup
                f = I6 @ ar + crf(v0) @ I6 @ v0
                Wk += 0.5 * (v0 + v1[i]) @ f
                E0 += 0.5 * v0 @ I6 @ v0
            self._en_target = E0 + float(h) * Wk
        # contact forces as solved (for friction caps, logging)
        Fsum = np.zeros(3, dtype=dt)
        self.link_fn = {}
        self.contact_F = {}       # (link, contact index) -> solved contact force (world), for logging
        if exact:
            for (i, ci, rc, Kw, F0) in contacts:
                key = (i, ci)
                if key not in slipx:
                    continue
                aw = R[i] @ (a[i][3:] + np.cross(a[i][:3], rc)) - gup      # true point acceleration (world)
                Fc = F0 - Kw @ (aw + gup)
                sh, vtn = slipx[key]
                at = aw.copy()
                at[1] = 0
                if Fc[1] < 0 and key not in self.nofric:
                    self.new_nofric.add(key)
                elif vtn + h * float(np.dot(at, sh)) < 0 and key not in self.stick_now:
                    self.new_stick.add(key)
            for (i, ci, rc, Kw, F0) in contacts:
                key = (i, ci)
                if key not in stickx or key in self.slip_now:
                    continue
                aw = R[i] @ (a[i][3:] + np.cross(a[i][:3], rc))
                Fc = F0 - Kw @ aw
                ftv = Fc.copy()
                ftv[1] = 0
                ftn = float(np.linalg.norm(ftv))
                if Fc[1] < 0 and key not in self.nofric:
                    self.new_nofric.add(key)        # pulling: released
                elif Fc[1] > 0 and ftn > float(self.mu) * float(Fc[1]) * 1.02 + 1:
                    # a stick holding more than mu x its normal force: slips in this step, against that force
                    self.new_slip[key] = (-ftv / ftn).astype(dt)
        for (i, ci, rc, Kw, F0) in contacts:
            al = a[i][3:] + np.cross(a[i][:3], rc)            # fake-frame point accel, link coords
            aw = R[i] @ al
            F = F0 - Kw @ aw
            Fsum += F
            self.link_fn[i] = self.link_fn.get(i, 0.0) + float(F[1])
            self.contact_F[(i, ci)] = F
            key = (i, ci)
            fn = F[1]
            if fn <= 0:
                self.anchor.pop(key, None)
                self.slip.pop(key, None)
                continue
            self.fns[key] = float(fn)
            ft = np.array([F[0], 0, F[2]], dtype=dt)
            ftn = np.linalg.norm(ft)
            if ftn > self.mu * fn and not self.slip[key]:
                self.slip[key] = True       # held more than mu x normal force: slips from the next step
                pw = P[i] + R[i] @ rc
                s = pw - self.anchor[key]
                s[1] = 0
                sn = np.linalg.norm(s)
                if sn > 1e-9:
                    self.anchor[key] = np.array([pw[0], 0, pw[2]], dtype=dt) - s / sn * (self.mu * fn / self.k_t)
        self.last_force = Fsum
        # integrate (semi-implicit)
        for i, l in enumerate(L):
            self.qd[i] = (self.qd[i] + h * qdd[i]).astype(dt)
            if l.jtype == 'free':
                quat, pos = self.q[i]
                Rold = qrot(quat)
                pos = pos + h * (Rold @ self.qd[i][3:])
                quat = qmul(quat, qexp(self.qd[i][:3], h))
                quat = (quat / np.linalg.norm(quat)).astype(dt)
                self.q[i] = [quat, pos.astype(dt)]
            elif l.jtype == 'ball':
                qq = qmul(self.q[i], qexp(self.qd[i], h))
                self.q[i] = (qq / np.linalg.norm(qq)).astype(dt)
            else:
                self.q[i] = dt(self.q[i] + h * self.qd[i][0])
        if self.momentum_fix:
            self._project_momentum()
            if self.energy_fix:
                self._project_energy()
        self.R, self.P = R, P

    def _kin(self):
        L = self.L
        n = len(L)
        Rk, Pk, vk = [None] * n, [None] * n, [None] * n
        for i, l in enumerate(L):
            if l.jtype == 'free':
                quat, pos = self.q[i]
                Rk[i] = qrot(quat).astype(np.float64)
                Pk[i] = pos.astype(np.float64)
                vk[i] = self.qd[i].astype(np.float64)
            else:
                Rj = self.rr[i] @ (qrot(self.q[i]) if l.jtype == 'ball' else axis_rot(l.axis, self.q[i], self.dt))
                Rk[i] = Rk[l.parent] @ Rj
                Pk[i] = Pk[l.parent] + Rk[l.parent] @ self.rtree[i]
                vk[i] = Xmat(Rj.T, self.rtree[i]) @ vk[l.parent] + self.S(l) @ self.qd[i]
        return Rk, Pk, vk

    def _momenta(self):
        Rk, Pk, vk = self._kin()
        ms = self._mom_target[2]
        xs, vs = [], []
        for i, l in enumerate(self.L):
            rc = l.com.astype(np.float64)
            xs.append(Pk[i] + Rk[i] @ rc)
            vs.append(Rk[i] @ (vk[i][3:] + np.cross(vk[i][:3], rc)))
        xs, vs = np.array(xs), np.array(vs)
        com = (ms[:, None] * xs).sum(0) / ms.sum()
        Lc = np.zeros(3)
        Icomp = np.zeros((3, 3))
        for i, l in enumerate(self.L):
            rr = xs[i] - com
            Iw = Rk[i] @ l.Ic.astype(np.float64) @ Rk[i].T
            Lc += np.cross(rr, ms[i] * vs[i]) + Rk[i] @ (l.Ic.astype(np.float64) @ vk[i][:3])
            Icomp += Iw + ms[i] * (np.dot(rr, rr) * np.eye(3) - np.outer(rr, rr))
        return (ms[:, None] * vs).sum(0), Lc, com, Icomp, Rk[0], Pk[0]

    def _project_energy(self):
        """the kinetic energy above the work budget was made by the integration: taken out of the INTERNAL motion
        (the joint rates; momentum is then put back through the root). Internal energy (the kinetic energy beyond
        the rigid part P^2 / 2M + L Ic^-1 L / 2) scales with the square of the joint rates. Never adds energy"""
        Pt, Lt, ms, mtot = self._mom_target
        P1, L1, com, Icomp, R0, p0 = self._momenta()
        Rk, Pk, vk = self._kin()
        E1 = sum(0.5 * vk[i] @ self.I[i].astype(np.float64) @ vk[i] for i in range(len(self.L)))
        Erig = 0.5 * float(Pt @ Pt) / mtot + 0.5 * float(Lt @ np.linalg.solve(Icomp, Lt))
        Eint = E1 - Erig
        Eallow = self._en_target - Erig
        self.en_fix_last = 0.0
        if not (np.isfinite(Eint) and np.isfinite(Eallow)) or Eint <= 1e-9 or E1 <= self._en_target * 1.001 + 0.01:
            return
        sc = float(np.sqrt(max(Eallow, 0.0) / Eint))
        self.en_fix_last = E1 - self._en_target
        for i, l in enumerate(self.L):
            if l.jtype != 'free':
                self.qd[i] = (self.qd[i] * sc).astype(self.dt)
        self._project_momentum()

    def _project_momentum(self):
        Pt, Lt, ms, mtot = self._mom_target
        P1, L1, com, Icomp, R0, p0 = self._momenta()
        dv = (Pt - P1) / mtot
        dw = np.linalg.solve(Icomp, Lt - L1)
        # a rigid motion of the whole body: spin dw about the COM, plus dv; the root carries it
        vroot = dv + np.cross(dw, p0 - com)
        self.qd[0] = (self.qd[0] + np.concatenate([R0.T @ dw, R0.T @ vroot])).astype(self.dt)
        self.mom_fix_last = (float(np.linalg.norm(Pt - P1)), float(np.linalg.norm(Lt - L1)))

    def world_points(self):
        """every link's COM, world"""
        return np.array([self.P[i] + self.R[i] @ l.com.astype(self.dt) for i, l in enumerate(self.L)])


def set_gains(links, scale=1.0, ankle=None):
    """joint stiffness / damping (N m / rad, N m s / rad) to hold the standing pose: weight-bearing joints stiff"""
    base = {'spineLow': 1500, 'spineHigh': 1200, 'chest': 1000, 'neck': 150, 'head': 80, 'clavicle': 150,
            'upperArm': 150, 'foreArm': 60, 'hand': 15, 'thigh': 2000, 'shin': 2000, 'foot': 1200}
    for l in links:
        if l.jtype == 'free':
            continue
        k = next(v for kk, v in base.items() if l.name.startswith(kk))
        if ankle is not None and l.name.startswith('foot'):
            k = ankle
        l.kp = k * scale
        l.kd = 0.1 * k * scale


def run(seconds=6.0, h=1 / 60, dt=np.float32, foot_mass=1.1, scale_upper=1.0, gain=1.0, ankle=None, drop=0.0, push=0.0,
        **contact):
    links = build_20body(dt, foot_mass, scale_upper)
    set_gains(links, gain, ankle)
    sim = Sim(links, dt, h, **contact)
    if drop:
        sim.q[0][1] = sim.q[0][1] + dt(drop)
    steps = int(round(seconds / h))
    rec_com, rec_foot, rec_F, rec_jv = [], [], [], []
    foot_ids = [i for i, l in enumerate(links) if l.name.startswith('foot')]
    pel = 0
    for k in range(steps):
        t = k * h
        if push and 2.0 <= t < 2.1:
            sim.ext[3][:3] = np.array([0, 0, push], dtype=dt)          # a push on the chest, forward
        else:
            sim.ext[3][:] = 0
        sim.step()
        cw = sim.world_points()
        rec_com.append(cw)
        rec_foot.append(np.array([np.concatenate([sim.qd[i]]) for i in foot_ids]).ravel())
        rec_F.append(sim.last_force.copy())
        rec_jv.append(np.concatenate([np.atleast_1d(x) for x in sim.qd[1:]]))
        if not np.all(np.isfinite(cw)) or np.max(np.abs(cw)) > 1e3:
            return {'blew_up_at': t}
    com = np.array(rec_com, dtype=float)
    F = np.array(rec_F, dtype=float)
    jv = np.array(rec_jv, dtype=float)
    mass = sum(l.mass for l in links)
    k0 = int(0.5 / h)
    if push:
        k0 = int(3.5 / h)
    s = slice(k0, steps)
    vel = np.diff(com, axis=0) / h
    foot_v = vel[k0:, foot_ids, :]
    pel_y = com[:, pel, 1]
    out = {
        'force_mean': float(np.mean(F[s, 1]) / (mass * G)),
        'force_cv': float(np.std(F[s, 1]) / max(np.mean(F[s, 1]), 1e-6)),
        'foot_v_rms_cm': float(100 * np.sqrt(np.mean(foot_v ** 2))),
        'foot_vy_rms_cm': float(100 * np.sqrt(np.mean(foot_v[..., 1] ** 2))),
        'foot_creep_cm_s': float(100 * np.max(np.linalg.norm((com[-1, foot_ids] - com[k0, foot_ids])[:, [0, 2]], axis=1)) / ((steps - k0) * h)),
        'joint_v_rms': float(np.sqrt(np.mean(jv[s] ** 2))),
        'pelvis_v_rms_cm': float(100 * np.sqrt(np.mean(vel[k0:, pel] ** 2))),
        'pelvis_drop_cm': float(100 * (pel_y[0] - pel_y[-1])),
        'fell': bool(pel_y[-1] < 0.6),
    }
    x = F[s, 1] - np.mean(F[s, 1])
    if np.any(x):
        fr = np.fft.rfftfreq(len(x), h)
        pw = np.abs(np.fft.rfft(x)) ** 2
        out['force_peak_hz'] = float(fr[1:][np.argmax(pw[1:])])
    return out


if __name__ == '__main__':
    import sys, time
    t0 = time.time()
    r = run(2.0)
    print(r, f'{time.time() - t0:.1f}s')


def load_model(path, dt=np.float32, joints=True):
    """The model the ENGINE built from the soldier's bones (ARAG_FsRagdoll.Export): same links, frames, masses,
    spheres, limits - so a policy trained here runs on the same body there."""
    links = []
    root = None
    skin = 0.003
    for line in open(path, encoding='utf8'):
        p = line.split()
        if not p:
            continue
        if p[0] == 'fsmodel':
            skin = float(p[p.index('skin') + 1])
        elif p[0] == 'link':
            i, name, parent, typ = int(p[1]), p[2], int(p[3]), int(p[4])
            v = [float(x) for x in p[5:]]
            axis, tree = v[0:3], v[3:6]
            rr = np.array(v[6:15]).reshape(3, 3)
            com, mass = np.array(v[15:18]), v[18]
            ic = np.array(v[19:28]).reshape(3, 3)
            restR = np.array(v[28:37]).reshape(3, 3)
            restP = np.array(v[37:40])
            jt = {0: 'free', 1: 'ball', 2: 'rev'}[typ]
            l = Link(name, parent, jt, restP, mass, restP + restR @ com, ic.astype(dt), axis=tuple(axis) if jt == 'rev' else None)
            l.com = com
            l.tree = np.array(tree)
            l.rr = rr
            l.rest_R = restR
            l.rest_P = restP
            links.append(l)
        elif p[0] == 'sphere':
            i = int(p[1])
            links[i].contacts.append((np.array([float(x) for x in p[2:5]], dtype=dt), float(p[5])))
        elif p[0] == 'limit':
            i = int(p[1])
            lo = [float(x) for x in p[2:5]]
            hi = [float(x) for x in p[5:8]]
            n = 3 if links[i].jtype == 'ball' else 1
            links[i].lim = np.array([[lo[k], hi[k]] for k in range(n)], dtype=dt)
        elif p[0] == 'root':
            root = np.array([float(x) for x in p[1:4]])
    if root is not None:
        links[0].root_pos = root
    if joints:
        # ANATOMICAL joints (swing-twist cones, anatomical hinge axes, soft stops): fs_joints.py - as the game
        import fs_joints
        fs_joints.attach(links)
    return links, skin
