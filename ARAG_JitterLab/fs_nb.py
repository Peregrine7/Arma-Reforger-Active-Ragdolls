"""The Featherstone solver of fs_ref.py, compiled with numba (same maths, flat arrays, float64) - for training.
NbSim(links) takes the same Link list as fs_ref.Sim (build_20body / load_model) and steps it ~50-100x faster.

State: q[n,4] (root / ball: quaternion w x y z; hinge: angle in q[i,0]), pos[3] (root), qd[n,6] (root: w(0:3) v(3:6)
body frame; ball: w(0:3) child frame; hinge: rate in qd[i,0]). Drives: kp / kd [n,3] per axis, tmax[n], targets
qt[n,4] (ball) / angt[n] (hinge). ext[n,3]: world force at each link's COM. After step(): R / P (link frames at the
START of the step, as fs_ref), fn[n] (ground force y per link), force (total ground force).
"""
import numpy as np
from numba import njit

G = 9.81
DEPEN_SPEED = 1.5      # m/s (fs_ref.DEPEN_SPEED, ARAG_FsRagdoll.s_fDepenSpeed)
V_STICK = 0.05         # m/s: a slipping contact slower than this sticks again (fs_ref.V_STICK)


@njit(cache=True)
def skew(v):
    m = np.zeros((3, 3))
    m[0, 1] = -v[2]
    m[0, 2] = v[1]
    m[1, 0] = v[2]
    m[1, 2] = -v[0]
    m[2, 0] = -v[1]
    m[2, 1] = v[0]
    return m


@njit(cache=True)
def cross(a, b):
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


@njit(cache=True)
def qmul(a, b):
    return np.array([a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
                     a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
                     a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
                     a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]])


@njit(cache=True)
def qrot(q):
    w, x, y, z = q[0], q[1], q[2], q[3]
    R = np.empty((3, 3))
    R[0, 0] = 1 - 2 * (y * y + z * z)
    R[0, 1] = 2 * (x * y - w * z)
    R[0, 2] = 2 * (x * z + w * y)
    R[1, 0] = 2 * (x * y + w * z)
    R[1, 1] = 1 - 2 * (x * x + z * z)
    R[1, 2] = 2 * (y * z - w * x)
    R[2, 0] = 2 * (x * z - w * y)
    R[2, 1] = 2 * (y * z + w * x)
    R[2, 2] = 1 - 2 * (x * x + y * y)
    return R


@njit(cache=True)
def qexp(w, h):
    nw = np.sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2])
    ang = nw * h
    out = np.empty(4)
    if ang < 1e-9:
        out[0] = 1.0
        out[1] = 0.5 * h * w[0]
        out[2] = 0.5 * h * w[1]
        out[3] = 0.5 * h * w[2]
        return out
    s = np.sin(ang / 2) / nw
    out[0] = np.cos(ang / 2)
    out[1] = s * w[0]
    out[2] = s * w[1]
    out[3] = s * w[2]
    return out


@njit(cache=True)
def qlog(q0):
    q = q0.copy()
    if q[0] < 0:
        q = -q
    s = np.sqrt(q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
    if s < 1e-9:
        return np.array([2 * q[1], 2 * q[2], 2 * q[3]])
    k = 2 * np.arctan2(s, q[0]) / s
    return np.array([k * q[1], k * q[2], k * q[3]])


@njit(cache=True)
def axis_rot(a, th):
    K = skew(a)
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


@njit(cache=True)
def xmat(E, r):
    X = np.zeros((6, 6))
    X[:3, :3] = E
    X[3:, 3:] = E
    X[3:, :3] = -E @ skew(r)
    return X


@njit(cache=True)
def crm(v):
    m = np.zeros((6, 6))
    w = skew(v[:3])
    m[:3, :3] = w
    m[3:, 3:] = w
    m[3:, :3] = skew(v[3:])
    return m


@njit(cache=True)
def point_inertia(r, K):
    rx = skew(r)
    I = np.zeros((6, 6))
    I[:3, :3] = rx @ K @ rx.T
    I[:3, 3:] = rx @ K
    I[3:, :3] = K @ rx.T
    I[3:, 3:] = K
    return I


@njit(cache=True)
def fk(par, jtype, axis, tree, rr, q, pos, R, P):
    n = len(par)
    for i in range(n):
        if jtype[i] == 0:
            R[i] = qrot(q[i])
            P[i] = pos
        else:
            if jtype[i] == 1:
                Rq = qrot(q[i])
            else:
                Rq = axis_rot(axis[i], q[i, 0])
            R[i] = R[par[i]] @ (rr[i] @ Rq)
            P[i] = P[par[i]] + R[par[i]] @ tree[i]


@njit(cache=True)
def soft_stop(x, band, k_soft, k_hard):
    """(torque magnitude, stiffness) of a stop x rad into its band (limit at x = band) - fs_joints.soft_stop"""
    if x <= 0:
        return 0.0, 0.0
    if x <= band:
        return k_soft * x * x / (2 * band), k_soft * x / band
    return k_soft * band / 2 + (k_soft + k_hard) * (x - band), k_soft + k_hard


@njit(cache=True)
def anat_ball(q0, qd, nv, af, aa, cv, rng, ts, h, k_soft, k_hard, k_d, band, tau, D):
    """ANATOMICAL ball limit (fs_joints.ball_terms): swing cone + twist range, soft band + hard stop; adds to tau / D"""
    q = q0.copy()
    if q[0] < 0:
        q = -q
    Rq = qrot(q)
    d = Rq @ cv
    cr = cross(nv, d)
    sn = np.sqrt(cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2])
    if sn > 1e-9:
        ang = np.arctan2(sn, nv[0] * d[0] + nv[1] * d[1] + nv[2] * d[2])
        u = cr / sn
        f = ang * (u[0] * af[0] + u[1] * af[1] + u[2] * af[2])
        a = ang * (u[0] * aa[0] + u[1] * aa[1] + u[2] * aa[2])
        F = rng[1] if f > 0 else -rng[0]
        A = rng[3] if a > 0 else -rng[2]
        r = np.sqrt((f / max(F, 1e-3)) ** 2 + (a / max(A, 1e-3)) ** 2)
        if r > 1e-9:
            rlim = ang / r
            b = min(band, 0.25 * rlim)
            x = ang - (rlim - b)
            if x > 0:
                T, k = soft_stop(x, b, k_soft, k_hard)
                dl = k_d * min(x / b, 1.0)
                uc = Rq.T @ u
                v = qd[0] * uc[0] + qd[1] * uc[1] + qd[2] * uc[2]
                g = T + k * h * v + dl * v
                for r1 in range(3):
                    tau[r1] -= g * uc[r1]
                    for r2 in range(3):
                        D[r1, r2] += (h * dl + h * h * k) * uc[r1] * uc[r2]
    tw = ts * 2 * np.arctan2(q[1] * cv[0] + q[2] * cv[1] + q[3] * cv[2], q[0])
    bt = min(band, 0.25 * (rng[5] - rng[4]))
    qc = qd[0] * cv[0] + qd[1] * cv[1] + qd[2] * cv[2]
    for side in range(2):
        if side == 0:
            sgm = 1.0
            x = tw - (rng[5] - bt)
        else:
            sgm = -1.0
            x = (rng[4] + bt) - tw
        if x > 0:
            T, k = soft_stop(x, bt, k_soft, k_hard)
            dl = k_d * min(x / bt, 1.0)
            gs = sgm * ts
            v = gs * qc
            g = gs * (T + k * h * v + dl * v)
            for r1 in range(3):
                tau[r1] -= g * cv[r1]
                for r2 in range(3):
                    D[r1, r2] += (h * dl + h * h * k) * cv[r1] * cv[r2]


@njit(cache=True)
def step(par, jtype, nd, axis, tree, rr, I6, com, Ic, mass, jd, lim_on, lim_lo, lim_hi,
         an_kind, an_v, an_rng, an_ts,
         s_start, s_count, sph_p, sph_r, anc, has,
         pa_l, pb_l, pa_s, pb_s, p_rad,
         q, pos, qd, kp, kd, tmax, qt, angt, ext, prm,
         R, P, fn, force):
    h, kn, cn, kt, ct, mu, ground, lim_kp, lim_kd, lin_damp, ang_damp, self_k, self_c = (
        prm[0], prm[1], prm[2], prm[3], prm[4], prm[5], prm[6], prm[7], prm[8], prm[9], prm[10], prm[11], prm[12])
    # SLOPE: the ground is the plane y = ground + gx x + gz z (local); as the engine's terrain (height + normal per sphere)
    gx = prm[13]
    gz = prm[14]
    gnn = np.sqrt(gx * gx + 1.0 + gz * gz)
    gn = np.array([-gx / gnn, 1.0 / gnn, -gz / gnn])
    n = len(par)
    gup = np.array([0.0, G, 0.0])
    X = np.zeros((n, 6, 6))
    v = np.zeros((n, 6))
    c = np.zeros((n, 6))
    IA = np.zeros((n, 6, 6))
    pA = np.zeros((n, 6))
    S = np.zeros((n, 6, 6))
    for i in range(n):
        if jtype[i] == 0:
            S[i] = np.eye(6)
        elif jtype[i] == 1:
            for k in range(3):
                S[i, k, k] = 1.0
        else:
            S[i, 0, 0] = axis[i, 0]
            S[i, 1, 0] = axis[i, 1]
            S[i, 2, 0] = axis[i, 2]
    ns = len(sph_r)
    con_s = np.zeros(ns, np.int64)
    con_l = np.zeros(ns, np.int64)
    con_K = np.zeros((ns, 3, 3))
    con_F = np.zeros((ns, 3))
    con_N = np.zeros((ns, 3))
    nc = 0
    # PASS 1
    for i in range(n):
        if jtype[i] == 0:
            R[i] = qrot(q[i])
            P[i] = pos
            X[i] = xmat(R[i].T, pos)
            v[i] = qd[i]
            vJ = qd[i].copy()
        else:
            if jtype[i] == 1:
                Rq = qrot(q[i])
            else:
                Rq = axis_rot(axis[i], q[i, 0])
            Rj = rr[i] @ Rq
            R[i] = R[par[i]] @ Rj
            P[i] = P[par[i]] + R[par[i]] @ tree[i]
            X[i] = xmat(Rj.T, tree[i])
            vJ = np.ascontiguousarray(S[i, :, :nd[i]]) @ np.ascontiguousarray(qd[i, :nd[i]])
            v[i] = X[i] @ v[par[i]] + vJ
        c[i] = crm(v[i]) @ vJ
        IA[i] = I6[i].copy()
        Iv = I6[i] @ v[i]
        pA[i] = -crm(v[i]).T @ Iv
        Ri = R[i]
        if lin_damp > 0 or ang_damp > 0:
            rcm = com[i]
            Kc = (h * lin_damp * mass[i]) * np.eye(3)
            IA[i] += point_inertia(rcm, Kc)
            IA[i, :3, :3] += h * ang_damp * Ic[i]
            vcm = v[i, 3:] + cross(v[i, :3], rcm)
            fd = -lin_damp * mass[i] * vcm + Kc @ (Ri.T @ gup)
            pA[i, :3] -= cross(rcm, fd)
            pA[i, 3:] -= fd
            pA[i, :3] += ang_damp * (Ic[i] @ v[i, :3])
        if ext[i, 0] != 0 or ext[i, 1] != 0 or ext[i, 2] != 0:
            fl = Ri.T @ ext[i]
            pA[i, :3] -= cross(com[i], fl)
            pA[i, 3:] -= fl
        mn = h * h * kn + h * cn
        mt = h * h * kt + h * ct
        for s in range(s_start[i], s_start[i] + s_count[i]):
            rc = sph_p[s]
            pw = P[i] + Ri @ rc
            gy = ground + gx * pw[0] + gz * pw[2]
            d = gy - (pw[1] - sph_r[s])
            if d > -0.05:
                # the engine's: depth along the ground normal
                d = sph_r[s] - gn[1] * (pw[1] - gy)
            if d <= 0:
                has[s] = False
                continue
            d = min(d, DEPEN_SPEED * (h + cn / kn))     # depenetration cap (fs_ref / the game)
            vl = v[i, 3:] + cross(v[i, :3], rc)
            vw = Ri @ vl
            vn = vw[0] * gn[0] + vw[1] * gn[1] + vw[2] * gn[2]
            vt = vw - gn * vn
            vtn = np.sqrt(vt[0] * vt[0] + vt[1] * vt[1] + vt[2] * vt[2])
            fn0 = kn * (d - h * vn) - cn * vn
            # FRICTION, stick / slip (fs_ref): anc[s] = anchor xyz, slipping (0/1), last solved normal force
            if not has[s]:
                anc[s, 0] = pw[0]
                anc[s, 1] = pw[1]
                anc[s, 2] = pw[2]
                anc[s, 3] = 1.0 if vtn > V_STICK else 0.0
                anc[s, 4] = max(fn0, 0.0)
                has[s] = True
            if anc[s, 3] > 0.5 and vtn < V_STICK:
                anc[s, 3] = 0.0
                anc[s, 0] = pw[0]
                anc[s, 1] = pw[1]
                anc[s, 2] = pw[2]
            mtc = mt
            if anc[s, 3] < 0.5:
                sr0 = pw[0] - anc[s, 0]
                sr1 = pw[1] - anc[s, 1]
                sr2 = pw[2] - anc[s, 2]
                sdn = sr0 * gn[0] + sr1 * gn[1] + sr2 * gn[2]
                sv = np.array([sr0 - gn[0] * sdn, sr1 - gn[1] * sdn, sr2 - gn[2] * sdn])
                ft0 = (sv + vt * h) * (-kt) - vt * ct
                if vtn > V_STICK and np.sqrt(ft0[0] * ft0[0] + ft0[1] * ft0[1] + ft0[2] * ft0[2]) > mu * anc[s, 4]:
                    anc[s, 3] = 1.0
            if anc[s, 3] > 0.5:
                cs = mu * anc[s, 4] / vtn
                mtc = h * cs
                ft0 = vt * (-cs)
            dm = mn - mtc
            F0 = gn * fn0 + ft0 + np.array([0.0, mtc * G, 0.0]) + gn * (dm * gn[1] * G)
            Kw = np.zeros((3, 3))
            for a_ in range(3):
                Kw[a_, a_] = mtc
                for b_ in range(3):
                    Kw[a_, b_] += dm * gn[a_] * gn[b_]
            Kl = Ri.T @ Kw @ Ri
            IA[i] += point_inertia(rc, Kl)
            fl = Ri.T @ F0
            pA[i, :3] -= cross(rc, fl)
            pA[i, 3:] -= fl
            con_s[nc] = s
            con_l[nc] = i
            con_K[nc] = Kw
            con_F[nc] = F0
            con_N[nc] = gn
            nc += 1
    # SELF-COLLISION (each side implicit against the other's point at its current velocity)
    mns = h * h * self_k + h * self_c
    if self_k > 0:
        # every sphere's world centre once, then the pair checks in plain arithmetic
        sw = np.empty((ns, 3))
        for li in range(n):
            for s in range(s_start[li], s_start[li] + s_count[li]):
                for r_ in range(3):
                    sw[s, r_] = P[li, r_] + R[li, r_, 0] * sph_p[s, 0] + R[li, r_, 1] * sph_p[s, 1] + R[li, r_, 2] * sph_p[s, 2]
        for p in range(len(pa_s)):
            sa = pa_s[p]
            sb = pb_s[p]
            dx = sw[sa, 0] - sw[sb, 0]
            dy = sw[sa, 1] - sw[sb, 1]
            dz = sw[sa, 2] - sw[sb, 2]
            d2 = dx * dx + dy * dy + dz * dz
            if d2 >= p_rad[p] * p_rad[p]:
                continue
            la = pa_l[p]
            lb = pb_l[p]
            rca = sph_p[sa]
            rcb = sph_p[sb]
            dv = np.array([dx, dy, dz])
            dist = np.sqrt(d2)
            pen = p_rad[p] - dist
            if dist > 1e-6:
                nrm = dv / dist
            else:
                nrm = np.array([0.0, 1.0, 0.0])
            va = R[la] @ (v[la, 3:] + cross(v[la, :3], rca))
            vb = R[lb] @ (v[lb, 3:] + cross(v[lb, :3], rcb))
            vn = (va[0] - vb[0]) * nrm[0] + (va[1] - vb[1]) * nrm[1] + (va[2] - vb[2]) * nrm[2]
            f = self_k * (pen - h * vn) - self_c * vn
            for side in range(2):
                if side == 0:
                    li = la
                    rc = rca
                    nn = nrm
                else:
                    li = lb
                    rc = rcb
                    nn = -nrm
                Kw = mns * np.outer(nn, nn)
                F0 = nn * f + Kw @ gup
                Kl = R[li].T @ Kw @ R[li]
                IA[li] += point_inertia(rc, Kl)
                fl = R[li].T @ F0
                pA[li, :3] -= cross(rc, fl)
                pA[li, 3:] -= fl
    # PASS 2
    U = np.zeros((n, 6, 6))
    Dinv = np.zeros((n, 6, 6))
    u = np.zeros((n, 6))
    for i in range(n - 1, -1, -1):
        m = nd[i]
        Si = S[i, :, :m].copy()
        Ui = IA[i] @ Si
        D = Si.T @ Ui
        tau = np.zeros(m)
        if jtype[i] != 0:
            kpv = kp[i, :m].copy()
            kdv = kd[i, :m].copy()
            anyg = False
            for k in range(m):
                if kpv[k] > 0 or kdv[k] > 0:
                    anyg = True
            if anyg:
                if jtype[i] == 1:
                    qc = np.array([qt[i, 0], -qt[i, 1], -qt[i, 2], -qt[i, 3]])
                    err = qlog(qmul(qc, q[i]))
                else:
                    err = np.array([q[i, 0] - angt[i]])
                for k in range(m):
                    t = -kpv[k] * (err[k] + h * qd[i, k]) - kdv[k] * qd[i, k]
                    if tmax[i] > 0 and abs(t) > tmax[i]:
                        sc = tmax[i] / abs(t)
                        t *= sc
                        kpv[k] *= sc
                        kdv[k] *= sc
                    tau[k] = t
                    D[k, k] += h * kdv[k] + h * h * kpv[k]
            kb = jd[i]
            if jtype[i] == 1:
                ang = qlog(q[i])
            else:
                ang = np.array([q[i, 0]])
            if an_kind[i] == 1:
                # ANATOMICAL ball: swing cone + twist (fs_joints)
                anat_ball(q[i], qd[i, :3], an_v[i, 0], an_v[i, 1], an_v[i, 2], an_v[i, 3], an_rng[i], an_ts[i],
                          h, prm[15], lim_kp, lim_kd, prm[16], tau, D)
            elif an_kind[i] == 2:
                # ANATOMICAL hinge: soft band + hard stop on its range
                lo = lim_lo[i, 0]
                hi = lim_hi[i, 0]
                b = min(prm[16], 0.25 * (hi - lo))
                for side in range(2):
                    if side == 0:
                        sgm = 1.0
                        x = ang[0] - (hi - b)
                    else:
                        sgm = -1.0
                        x = (lo + b) - ang[0]
                    if x > 0:
                        T, kk = soft_stop(x, b, prm[15], lim_kp)
                        dl = lim_kd * min(x / b, 1.0)
                        vv = sgm * qd[i, 0]
                        tau[0] -= sgm * (T + kk * h * vv + dl * vv)
                        D[0, 0] += h * dl + h * h * kk
            for k in range(m):
                tau[k] -= kb * qd[i, k]
                kdd = kb
                kpd = 0.0
                if lim_on[i] and an_kind[i] == 0:
                    lo = lim_lo[i, k]
                    hi = lim_hi[i, k]
                    ex = 0.0
                    if ang[k] > hi:
                        ex = ang[k] - hi
                    elif ang[k] < lo:
                        ex = ang[k] - lo
                    if ex != 0:
                        tau[k] -= lim_kp * (ex + h * qd[i, k])
                        kpd += lim_kp
                    if ang[k] > hi or ang[k] < lo:
                        tau[k] -= lim_kd * qd[i, k]
                        kdd += lim_kd
                D[k, k] += h * kdd + h * h * kpd
        Di = np.linalg.inv(D)
        ui = tau - Si.T @ pA[i]
        U[i, :, :m] = Ui
        Dinv[i, :m, :m] = Di
        u[i, :m] = ui
        if par[i] >= 0:
            Ia = IA[i] - Ui @ Di @ Ui.T
            pa = pA[i] + Ia @ c[i] + Ui @ (Di @ ui)
            IA[par[i]] += X[i].T @ Ia @ X[i]
            pA[par[i]] += X[i].T @ pa
    # PASS 3
    a = np.zeros((n, 6))
    a0 = np.array([0.0, 0.0, 0.0, 0.0, G, 0.0])
    qdd = np.zeros((n, 6))
    for i in range(n):
        m = nd[i]
        if par[i] < 0:
            ap = X[i] @ a0 + c[i]
        else:
            ap = X[i] @ a[par[i]] + c[i]
        Ui = U[i, :, :m]
        qq = Dinv[i, :m, :m] @ (u[i, :m] - Ui.T @ ap)
        qdd[i, :m] = qq
        a[i] = ap + S[i, :, :m] @ qq
    mfix = prm[17] > 0
    Pt = np.zeros(3)
    Lt = np.zeros(3)
    efix = prm[18] > 0
    Et = 0.0
    if mfix:
        Pt, Lt = momentum_target(n, R, P, v, a, com, Ic, mass, gup, h)
        if efix:
            Et = energy_target(par, jtype, nd, X, S, qd, qdd, v, a, I6, R, gup, h)
    # contact forces as solved: friction anchors, per-link ground force
    force[0] = 0.0
    force[1] = 0.0
    force[2] = 0.0
    for i in range(n):
        fn[i] = 0.0
    for k in range(nc):
        s = con_s[k]
        i = con_l[k]
        rc = sph_p[s]
        al = a[i, 3:] + cross(a[i, :3], rc)
        aw = R[i] @ al
        F = con_F[k] - con_K[k] @ aw
        force += F
        fn[i] += F[1]
        cnn = con_N[k]
        fnn = F[0] * cnn[0] + F[1] * cnn[1] + F[2] * cnn[2]
        if fnn <= 0:
            has[s] = False
            continue
        anc[s, 4] = fnn
        ftv = F - cnn * fnn
        ftn = np.sqrt(ftv[0] * ftv[0] + ftv[1] * ftv[1] + ftv[2] * ftv[2])
        if ftn > mu * fnn and anc[s, 3] < 0.5:
            # held more than mu x the normal force: slips from the next step
            anc[s, 3] = 1.0
            pw = P[i] + R[i] @ rc
            s2r = pw - anc[s, :3]
            s2 = s2r - cnn * (s2r[0] * cnn[0] + s2r[1] * cnn[1] + s2r[2] * cnn[2])
            sl2 = np.sqrt(s2[0] * s2[0] + s2[1] * s2[1] + s2[2] * s2[2])
            if sl2 > 1e-9:
                f_ = mu * fnn / (kt * sl2)
                anc[s, 0] = pw[0] - s2[0] * f_
                anc[s, 1] = pw[1] - s2[1] * f_
                anc[s, 2] = pw[2] - s2[2] * f_
    # INTEGRATE (semi-implicit Euler)
    for i in range(n):
        m = nd[i]
        for k in range(m):
            qd[i, k] += h * qdd[i, k]
        if jtype[i] == 0:
            Rold = qrot(q[i])
            pos += h * (Rold @ qd[i, 3:6])
            qq = qmul(q[i], qexp(qd[i, :3], h))
            q[i] = qq / np.sqrt(np.sum(qq * qq))
        elif jtype[i] == 1:
            qq = qmul(q[i], qexp(qd[i, :3], h))
            q[i] = qq / np.sqrt(np.sum(qq * qq))
        else:
            q[i, 0] += h * qd[i, 0]
    if mfix:
        project_momentum(par, jtype, nd, axis, tree, rr, com, Ic, mass, I6, q, pos, qd, Pt, Lt)
        if efix:
            project_energy(par, jtype, nd, axis, tree, rr, com, Ic, mass, I6, q, pos, qd, Pt, Lt, Et)


@njit(cache=True)
def energy_target(par, jtype, nd, X, S, qd, qdd, v, a, I6, R, gup, h):
    """ENERGY BUDGET (fs_ref.Sim energy_fix, the game's MomentumTarget): kinetic energy now + h x the work the forces
    did - sum over links of v_mid . (I a + v x* I v), v_mid at this configuration with the mean old / new joint
    rates (joint constraint forces do no work; the velocity-product terms are not counted)"""
    n = len(par)
    v1 = np.zeros((n, 6))
    E0 = 0.0
    Wk = 0.0
    for i in range(n):
        m = nd[i]
        qd1 = qd[i, :m] + h * qdd[i, :m]
        vj = np.ascontiguousarray(S[i, :, :m]) @ np.ascontiguousarray(qd1)
        if par[i] < 0:
            v1[i] = vj
        else:
            v1[i] = X[i] @ v1[par[i]] + vj
        v0 = v[i]
        ar = a[i].copy()
        ar[3:] -= R[i].T @ gup
        Iv = I6[i] @ v0
        f = I6[i] @ ar - crm(v0).T @ Iv
        Wk += 0.5 * np.dot(v0 + v1[i], f)
        E0 += 0.5 * np.dot(v0, Iv)
    return E0 + h * Wk


@njit(cache=True)
def measure(par, jtype, axis, tree, rr, com, Ic, mass, I6, q, pos, qd):
    """the new state: momenta (L about the COM), composite inertia about it, kinetic energy, root frame"""
    n = len(par)
    Rk = np.zeros((n, 3, 3))
    Pk = np.zeros((n, 3))
    vk = np.zeros((n, 6))
    mt = 0.0
    cm = np.zeros(3)
    for i in range(n):
        if jtype[i] == 0:
            Rk[i] = qrot(q[i])
            Pk[i] = pos
            vk[i] = qd[i]
        else:
            if jtype[i] == 1:
                Rq = qrot(q[i])
                vJw = qd[i, :3].copy()
            else:
                Rq = axis_rot(axis[i], q[i, 0])
                vJw = axis[i] * qd[i, 0]
            Rj = rr[i] @ Rq
            Rk[i] = Rk[par[i]] @ Rj
            Pk[i] = Pk[par[i]] + Rk[par[i]] @ tree[i]
            vk[i, :3] = Rj.T @ vk[par[i], :3] + vJw
            vk[i, 3:] = Rj.T @ (vk[par[i], 3:] - cross(tree[i], vk[par[i], :3]))
        cm += (Pk[i] + Rk[i] @ com[i]) * mass[i]
        mt += mass[i]
    cm /= mt
    Pm = np.zeros(3)
    Lm = np.zeros(3)
    Icomp = np.zeros((3, 3))
    E = 0.0
    for i in range(n):
        r = Pk[i] + Rk[i] @ com[i] - cm
        mv = (Rk[i] @ (vk[i, 3:] + cross(vk[i, :3], com[i]))) * mass[i]
        Pm += mv
        Lm += cross(r, mv) + Rk[i] @ (Ic[i] @ vk[i, :3])
        Icomp += Rk[i] @ Ic[i] @ Rk[i].T + mass[i] * ((r[0] * r[0] + r[1] * r[1] + r[2] * r[2]) * np.eye(3) - np.outer(r, r))
        E += 0.5 * np.dot(vk[i], I6[i] @ vk[i])
    return Pm, Lm, cm, Icomp, E, mt, Rk[0].copy(), Pk[0].copy()


@njit(cache=True)
def project_energy(par, jtype, nd, axis, tree, rr, com, Ic, mass, I6, q, pos, qd, Pt, Lt, Et):
    """kinetic energy above the work budget came from the integration: out of the INTERNAL motion (joint rates
    scaled; momenta put back through the root). Never adds energy"""
    Pm, Lm, cm, Icomp, E, mt, R0, p0 = measure(par, jtype, axis, tree, rr, com, Ic, mass, I6, q, pos, qd)
    if not np.isfinite(E) or E <= Et * 1.001 + 0.01:
        return
    erig = 0.5 * np.dot(Pt, Pt) / mt + 0.5 * np.dot(Lt, np.linalg.solve(Icomp, Lt))
    eint = E - erig
    if eint <= 1e-9:
        return
    sc = np.sqrt(max(Et - erig, 0.0) / eint)
    for i in range(1, len(par)):
        for k in range(nd[i]):
            qd[i, k] *= sc
    project_momentum(par, jtype, nd, axis, tree, rr, com, Ic, mass, I6, q, pos, qd, Pt, Lt)


@njit(cache=True)
def momentum_target(n, R, P, v, a, com, Ic, mass, gup, h):
    """MOMENTUM BUDGET (fs_ref.Sim momentum_fix, the game's ARAG_FsRagdoll.MomentumTarget): P and L about the COM
    after this step = now + h x the wrench as solved (sum of m a_com, Newton-Euler: joint forces cancel; the
    self-collision forces stay in - see fs_ref). Removes only the integrator's drift. Real accelerations are the
    solved ones minus the fake +g"""
    mt = 0.0
    cm = np.zeros(3)
    for i in range(n):
        cm += (P[i] + R[i] @ com[i]) * mass[i]
        mt += mass[i]
    cm /= mt
    Pm = np.zeros(3)
    Lm = np.zeros(3)
    F = np.zeros(3)
    T = np.zeros(3)
    for i in range(n):
        rc = com[i]
        w = v[i, :3]
        vc = v[i, 3:] + cross(w, rc)
        acl = a[i, 3:] + cross(a[i, :3], rc) + cross(w, vc)
        r = P[i] + R[i] @ rc - cm
        mv = (R[i] @ vc) * mass[i]
        ma = (R[i] @ acl - gup) * mass[i]
        iw = Ic[i] @ w
        Pm += mv
        F += ma
        Lm += cross(r, mv) + R[i] @ iw
        T += cross(r, ma) + R[i] @ (Ic[i] @ a[i, :3] + cross(w, iw))
    return Pm + F * h, Lm + T * h


@njit(cache=True)
def project_momentum(par, jtype, nd, axis, tree, rr, com, Ic, mass, I6, q, pos, qd, Pt, Lt):
    """after the integration: the new state's momenta against the budget; the difference back as one rigid motion
    of the whole body (a spin about the COM and a drift) through the root"""
    Pm, Lm, cm, Icomp, E, mt, R0, p0 = measure(par, jtype, axis, tree, rr, com, Ic, mass, I6, q, pos, qd)
    dP = Pt - Pm
    dL = Lt - Lm
    if not (np.all(np.isfinite(dP)) and np.all(np.isfinite(dL))):
        return
    dw = np.linalg.solve(Icomp, dL)
    dv = dP / mt + cross(dw, p0 - cm)
    qd[0, :3] += R0.T @ dw
    qd[0, 3:6] += R0.T @ dv


class NbSim:
    """fs_ref's model (Link list) on the compiled solver"""

    def __init__(self, links, h=1 / 60, k_n=2e5, c_n=3000.0, k_t=1e5, c_t=2000.0, mu=1.0, skin=0.003, ground_y=0.0,
                 base_kd=2.0, lim_kp=1500.0, lim_kd=60.0, lin_damp=0.05, ang_damp=0.85, self_k=50000.0, self_c=600.0,
                 momentum_fix=True, energy_fix=True):
        import fs_ref as fs
        n = len(links)
        self.n = n
        self.links = links
        self.par = np.array([l.parent for l in links], np.int64)
        self.jtype = np.array([{'free': 0, 'ball': 1, 'rev': 2}[l.jtype] for l in links], np.int64)
        self.nd = np.array([6 if t == 0 else (3 if t == 1 else 1) for t in self.jtype], np.int64)
        self.axis = np.array([np.asarray(l.axis if l.axis is not None else (1, 0, 0), float) for l in links])
        ref = fs.Sim(links, np.float64, h, self_k=0)      # tree, rest rotations, spatial inertias, pairs
        self.tree = np.array(ref.rtree, float)
        self.rr = np.array(ref.rr, float)
        self.I6 = np.array(ref.I, float)
        self.com = np.array([l.com for l in links], float)
        self.Ic = np.array([l.Ic for l in links], float)
        self.mass = np.array([l.mass for l in links], float)
        self.jd = np.array([(l.jd if getattr(l, 'jd', None) is not None else base_kd) for l in links], float)
        self.lim_on = np.array([l.lim is not None for l in links])
        self.lim_lo = np.zeros((n, 3))
        self.lim_hi = np.zeros((n, 3))
        for i, l in enumerate(links):
            if l.lim is not None:
                for k in range(len(l.lim)):
                    self.lim_lo[i, k], self.lim_hi[i, k] = l.lim[k]
        # ANATOMICAL joints (fs_joints): 1 ball (n, flex axis, abd axis, segment; ranges; twist sign), 2 hinge (soft stops)
        self.an_kind = np.zeros(n, np.int64)
        self.an_v = np.zeros((n, 4, 3))
        self.an_rng = np.zeros((n, 6))
        self.an_ts = np.ones(n)
        for i, l in enumerate(links):
            j = getattr(l, 'anat', None)
            if j is None:
                continue
            if j.kind == 'ball':
                self.an_kind[i] = 1
                self.an_v[i] = np.array([j.n, j.af, j.aa, j.c], float)
                self.an_rng[i] = j.rng
                self.an_ts[i] = j.tsign
            else:
                self.an_kind[i] = 2
        starts, counts, sp, sr = [], [], [], []
        idx = {}
        for i, l in enumerate(links):
            starts.append(len(sr))
            counts.append(len(l.contacts))
            for ci, (rc, r) in enumerate(l.contacts):
                idx[(i, ci)] = len(sr)
                sp.append(np.asarray(rc, float))
                sr.append(float(r))
        self.s_start = np.array(starts, np.int64)
        self.s_count = np.array(counts, np.int64)
        self.sph_p = np.array(sp, float)
        self.sph_r = np.array(sr, float)
        self.anc = np.zeros((len(sr), 5))       # anchor xyz, slipping, last normal force
        self.has = np.zeros(len(sr), np.bool_)
        pr = ref.pairs
        self.pa_l = np.array([p[0] for p in pr], np.int64)
        self.pb_l = np.array([p[2] for p in pr], np.int64)
        self.pa_s = np.array([idx[(p[0], p[1])] for p in pr], np.int64)
        self.pb_s = np.array([idx[(p[2], p[3])] for p in pr], np.int64)
        self.p_rad = np.array([links[p[0]].contacts[p[1]][1] + links[p[2]].contacts[p[3]][1] for p in pr], float)
        import fs_joints
        self.prm = np.array([h, k_n, c_n, k_t, c_t, mu, ground_y + skin, lim_kp, lim_kd, lin_damp, ang_damp, self_k, self_c, 0.0, 0.0,
                             fs_joints.K_SOFT, np.radians(fs_joints.BAND_DEG), 1.0 if momentum_fix else 0.0,
                             1.0 if energy_fix else 0.0])
        self.h = h
        self.skin_ = skin
        # state
        self.q = np.zeros((n, 4))
        self.q[:, 0] = 1.0
        for i, l in enumerate(links):
            if l.jtype == 'rev':
                self.q[i, 0] = 0.0
        self.pos = np.asarray(getattr(links[0], 'root_pos', links[0].pivot), float).copy()
        self.qd = np.zeros((n, 6))
        self.kp = np.zeros((n, 3))
        self.kd = np.zeros((n, 3))
        self.tmax = np.zeros(n)
        self.qt = np.zeros((n, 4))
        self.qt[:, 0] = 1.0
        self.angt = np.zeros(n)
        self.ext = np.zeros((n, 3))
        self.R = np.zeros((n, 3, 3))
        self.P = np.zeros((n, 3))
        self.fn = np.zeros(n)
        self.force = np.zeros(3)
        self.Rn = np.zeros((n, 3, 3))
        self.Pn = np.zeros((n, 3))

    def reset_loads(self):
        """links back to their own masses (no held weapon)"""
        if not hasattr(self, '_base'):
            self._base = (self.mass.copy(), self.com.copy(), self.Ic.copy(), self.I6.copy())
        self.mass[:], self.com[:], self.Ic[:], self.I6[:] = (x.copy() for x in self._base)

    def add_point_mass(self, i, p, m):
        """a point mass m (kg) rigidly on link i at p (link coords) - a held weapon on a hand: mass, centre of mass,
        rotational inertia about it, and the spatial inertia about the link origin (exactly: + spatial_inertia(m, p, 0))"""
        if not hasattr(self, '_base'):
            self._base = (self.mass.copy(), self.com.copy(), self.Ic.copy(), self.I6.copy())
        if m <= 0:
            return
        p = np.asarray(p, float)
        m0, c0 = self.mass[i], self.com[i].copy()
        mt = m0 + m
        cn = (m0 * c0 + m * p) / mt

        def pa(r):      # parallel-axis term: |r|^2 I - r r^T
            return np.dot(r, r) * np.eye(3) - np.outer(r, r)
        self.Ic[i] = self.Ic[i] + m0 * pa(c0 - cn) + m * pa(p - cn)
        self.mass[i], self.com[i] = mt, cn
        px = np.array([[0, -p[2], p[1]], [p[2], 0, -p[0]], [-p[1], p[0], 0]])
        self.I6[i, :3, :3] += m * px @ px.T
        self.I6[i, :3, 3:] += m * px
        self.I6[i, 3:, :3] += m * px.T
        self.I6[i, 3:, 3:] += m * np.eye(3)

    def set_slope(self, gx, gz):
        """the ground plane's gradient: height rises gx per m of x, gz per m of z (local frame through the origin)"""
        self.prm[13] = gx
        self.prm[14] = gz

    def ground_at(self, x, z):
        """ground height (without the skin) at local x, z"""
        return self.prm[6] - self.skin_ + self.prm[13] * x + self.prm[14] * z

    def step(self):
        step(self.par, self.jtype, self.nd, self.axis, self.tree, self.rr, self.I6, self.com, self.Ic, self.mass, self.jd,
             self.lim_on, self.lim_lo, self.lim_hi, self.an_kind, self.an_v, self.an_rng, self.an_ts, self.s_start, self.s_count, self.sph_p, self.sph_r, self.anc, self.has,
             self.pa_l, self.pb_l, self.pa_s, self.pb_s, self.p_rad,
             self.q, self.pos, self.qd, self.kp, self.kd, self.tmax, self.qt, self.angt, self.ext, self.prm,
             self.R, self.P, self.fn, self.force)

    def fk(self):
        """link frames for the CURRENT state (after a step): Rn / Pn"""
        fk(self.par, self.jtype, self.axis, self.tree, self.rr, self.q, self.pos, self.Rn, self.Pn)
        return self.Rn, self.Pn

    def reset_contacts(self):
        self.has[:] = False
