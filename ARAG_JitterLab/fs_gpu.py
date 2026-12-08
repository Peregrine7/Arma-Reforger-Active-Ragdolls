"""The Featherstone solver of fs_nb.py on the GPU (NVIDIA Warp): many soldiers at once, one GPU thread per soldier,
the same maths line for line (articulated-body algorithm, implicit ground contacts with friction anchors, implicit
self-collision, anatomical joint limits, depenetration cap, implicit drives, body damping), in float32 like the game.

  sim = GpuSim(links, n_envs)            links: fs_ref.load_model(...)[0] (anatomical joints attached)
  sim.set_state(env, q, pos, qd)         numpy, the NbSim layout (q[n,4], pos[3], qd[n,6])
  sim.step()                             every env one step (R / P = link frames at the START of the step)
  sim.q / pos / qd / kp / kd / tmax / qt / angt / ext / mu / slope   torch tensors on the GPU (shared memory)

Per env: friction mu and ground slope (gx, gz) - randomised per episode by the trainer.
Parity with fs_nb (and so the game): gpu_parity.py.
"""
import os
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
import numpy as np
import torch
import warp as wp

wp.config.quiet = True
wp.init()

G = 9.81
DEPEN_SPEED = 1.5
V_STICK = 0.05          # fs_ref.V_STICK
mat66 = wp.spatial_matrix
vec6 = wp.spatial_vector


# -- small maths ------------------------------------------------------------------------------------------------
@wp.func
def skew(v: wp.vec3):
    return wp.mat33(0.0, -v[2], v[1], v[2], 0.0, -v[0], -v[1], v[0], 0.0)


@wp.func
def qrot(q: wp.vec4):
    w = q[0]
    x = q[1]
    y = q[2]
    z = q[3]
    return wp.mat33(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y),
                    2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x),
                    2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y))


@wp.func
def qmul(a: wp.vec4, b: wp.vec4):
    return wp.vec4(a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
                   a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
                   a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
                   a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0])


@wp.func
def qexp(w: wp.vec3, h: float):
    nw = wp.length(w)
    ang = nw * h
    if ang < 1.0e-9:
        return wp.vec4(1.0, 0.5 * h * w[0], 0.5 * h * w[1], 0.5 * h * w[2])
    s = wp.sin(ang * 0.5) / nw
    return wp.vec4(wp.cos(ang * 0.5), s * w[0], s * w[1], s * w[2])


@wp.func
def qlog(q0: wp.vec4):
    q = q0
    if q[0] < 0.0:
        q = -q0
    s = wp.sqrt(q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
    if s < 1.0e-9:
        return wp.vec3(2.0 * q[1], 2.0 * q[2], 2.0 * q[3])
    k = 2.0 * wp.atan2(s, q[0]) / s
    return wp.vec3(k * q[1], k * q[2], k * q[3])


@wp.func
def axis_rot(a: wp.vec3, th: float):
    K = skew(a)
    return wp.identity(n=3, dtype=float) + wp.sin(th) * K + (1.0 - wp.cos(th)) * (K * K)


@wp.func
def blocks(A: wp.mat33, B: wp.mat33, C: wp.mat33, D: wp.mat33):
    """[[A, B], [C, D]]"""
    M = mat66()
    for i in range(3):
        for j in range(3):
            M[i, j] = A[i, j]
            M[i, j + 3] = B[i, j]
            M[i + 3, j] = C[i, j]
            M[i + 3, j + 3] = D[i, j]
    return M


@wp.func
def xmat(E: wp.mat33, r: wp.vec3):
    Z = wp.mat33()
    return blocks(E, Z, -(E * skew(r)), E)


@wp.func
def crm(v: wp.spatial_vector):
    w = skew(wp.vec3(v[0], v[1], v[2]))
    return blocks(w, wp.mat33(), skew(wp.vec3(v[3], v[4], v[5])), w)


@wp.func
def point_inertia(r: wp.vec3, K: wp.mat33):
    rx = skew(r)
    return blocks(rx * K * wp.transpose(rx), rx * K, K * wp.transpose(rx), K)


@wp.func
def top(v: wp.spatial_vector):
    return wp.vec3(v[0], v[1], v[2])


@wp.func
def bot(v: wp.spatial_vector):
    return wp.vec3(v[3], v[4], v[5])


@wp.func
def sv(a: wp.vec3, b: wp.vec3):
    return wp.spatial_vector(a[0], a[1], a[2], b[0], b[1], b[2])


@wp.func
def soft_stop(x: float, band: float, k_soft: float, k_hard: float):
    """(torque magnitude, stiffness) of a stop x rad into its band - fs_joints.soft_stop"""
    if x <= 0.0:
        return wp.vec2(0.0, 0.0)
    if x <= band:
        return wp.vec2(k_soft * x * x / (2.0 * band), k_soft * x / band)
    return wp.vec2(k_soft * band * 0.5 + (k_soft + k_hard) * (x - band), k_soft + k_hard)


@wp.func
def chol_solve6(A: wp.spatial_matrix, b: wp.spatial_vector):
    """A x = b for a symmetric positive definite 6x6 (Cholesky)"""
    L = mat66()
    for j in range(6):
        s = A[j, j]
        for k in range(j):
            s = s - L[j, k] * L[j, k]
        ljj = wp.sqrt(wp.max(s, 1.0e-20))
        L[j, j] = ljj
        for i in range(j + 1, 6):
            t = A[i, j]
            for k in range(j):
                t = t - L[i, k] * L[j, k]
            L[i, j] = t / ljj
    y = wp.spatial_vector()
    for i in range(6):
        t = b[i]
        for k in range(i):
            t = t - L[i, k] * y[k]
        y[i] = t / L[i, i]
    x = wp.spatial_vector()
    for ii in range(6):
        i = 5 - ii
        t = y[i]
        for k in range(i + 1, 6):
            t = t - L[k, i] * x[k]
        x[i] = t / L[i, i]
    return x


@wp.func
def inv6(A: wp.spatial_matrix):
    M = mat66()
    for j in range(6):
        e = wp.spatial_vector()
        e[j] = 1.0
        col = chol_solve6(A, e)
        for i in range(6):
            M[i, j] = col[i]
    return M


# -- one step for every env --------------------------------------------------------------------------------------
@wp.kernel
def step_kernel(n: int, ns: int, npair: int,
                par: wp.array(dtype=int), jtype: wp.array(dtype=int), axis: wp.array(dtype=wp.vec3),
                tree: wp.array(dtype=wp.vec3), rr: wp.array(dtype=wp.mat33), I6: wp.array(dtype=mat66),
                com: wp.array(dtype=wp.vec3), Ic: wp.array(dtype=wp.mat33), mass: wp.array(dtype=float),
                jd: wp.array(dtype=float), lim_on: wp.array(dtype=int), lim_lo: wp.array(dtype=wp.vec3),
                lim_hi: wp.array(dtype=wp.vec3),
                an_kind: wp.array(dtype=int), an_n: wp.array(dtype=wp.vec3), an_f: wp.array(dtype=wp.vec3),
                an_a: wp.array(dtype=wp.vec3), an_c: wp.array(dtype=wp.vec3), an_r0: wp.array(dtype=wp.vec3),
                an_r1: wp.array(dtype=wp.vec3), an_ts: wp.array(dtype=float),
                s_start: wp.array(dtype=int), s_count: wp.array(dtype=int), sph_p: wp.array(dtype=wp.vec3),
                sph_r: wp.array(dtype=float),
                pa_l: wp.array(dtype=int), pb_l: wp.array(dtype=int), pa_s: wp.array(dtype=int),
                pb_s: wp.array(dtype=int), p_rad: wp.array(dtype=float),
                prm: wp.array(dtype=float),
                mu_e: wp.array(dtype=float), slope: wp.array(dtype=wp.vec2),
                q: wp.array2d(dtype=wp.vec4), pos: wp.array(dtype=wp.vec3), qd: wp.array2d(dtype=wp.spatial_vector),
                kp: wp.array2d(dtype=wp.vec3), kd: wp.array2d(dtype=wp.vec3), tmax: wp.array2d(dtype=float),
                qt: wp.array2d(dtype=wp.vec4), angt: wp.array2d(dtype=float), ext: wp.array2d(dtype=wp.vec3),
                anc: wp.array2d(dtype=wp.vec3), has: wp.array2d(dtype=int), sf: wp.array2d(dtype=wp.vec2),
                R: wp.array2d(dtype=wp.mat33), P: wp.array2d(dtype=wp.vec3), fn: wp.array2d(dtype=float),
                force: wp.array(dtype=wp.vec3),
                X: wp.array2d(dtype=mat66), V: wp.array2d(dtype=wp.spatial_vector), C: wp.array2d(dtype=wp.spatial_vector),
                IA: wp.array2d(dtype=mat66), PA: wp.array2d(dtype=wp.spatial_vector), U: wp.array2d(dtype=mat66),
                DI: wp.array2d(dtype=mat66), UU: wp.array2d(dtype=wp.spatial_vector), A: wp.array2d(dtype=wp.spatial_vector),
                QDD: wp.array2d(dtype=wp.spatial_vector),
                con_l: wp.array2d(dtype=int), con_K: wp.array2d(dtype=wp.mat33), con_F: wp.array2d(dtype=wp.vec3),
                con_N: wp.array2d(dtype=wp.vec3), SW: wp.array2d(dtype=wp.vec3),
                KR: wp.array2d(dtype=wp.mat33), KP: wp.array2d(dtype=wp.vec3), KV: wp.array2d(dtype=wp.spatial_vector)):
    e = wp.tid()
    h = prm[0]
    kn = prm[1]
    cn = prm[2]
    kt = prm[3]
    ct = prm[4]
    ground = prm[6]
    lim_kp = prm[7]
    lim_kd = prm[8]
    lin_damp = prm[9]
    ang_damp = prm[10]
    self_k = prm[11]
    self_c = prm[12]
    k_soft = prm[15]
    band = prm[16]
    mu = mu_e[e]
    gx = slope[e][0]
    gz = slope[e][1]
    gnn = wp.sqrt(gx * gx + 1.0 + gz * gz)
    gn = wp.vec3(-gx / gnn, 1.0 / gnn, -gz / gnn)
    gup = wp.vec3(0.0, G, 0.0)
    for s0 in range(ns):
        con_l[e, s0] = -1
    # PASS 1: kinematics, velocities, bias, ground contacts
    for i in range(n):
        vJ = wp.spatial_vector()
        if jtype[i] == 0:
            Ri = qrot(q[e, i])
            R[e, i] = Ri
            P[e, i] = pos[e]
            X[e, i] = xmat(wp.transpose(Ri), pos[e])
            V[e, i] = qd[e, i]
            vJ = qd[e, i]
        else:
            Rq = wp.mat33()
            if jtype[i] == 1:
                Rq = qrot(q[e, i])
                vJ = sv(top(qd[e, i]), wp.vec3())
            else:
                Rq = axis_rot(axis[i], q[e, i][0])
                vJ = sv(axis[i] * qd[e, i][0], wp.vec3())
            Rj = rr[i] * Rq
            pi = par[i]
            R[e, i] = R[e, pi] * Rj
            P[e, i] = P[e, pi] + R[e, pi] * tree[i]
            X[e, i] = xmat(wp.transpose(Rj), tree[i])
            V[e, i] = X[e, i] * V[e, pi] + vJ
        v = V[e, i]
        C[e, i] = crm(v) * vJ
        IAi = I6[i]
        PAi = -(wp.transpose(crm(v)) * (I6[i] * v))
        Ri = R[e, i]
        if lin_damp > 0.0 or ang_damp > 0.0:
            rcm = com[i]
            Kc = (h * lin_damp * mass[i]) * wp.identity(n=3, dtype=float)
            IAi = IAi + point_inertia(rcm, Kc)
            Ad = h * ang_damp * Ic[i]
            IAi = IAi + blocks(Ad, wp.mat33(), wp.mat33(), wp.mat33())
            vcm = bot(v) + wp.cross(top(v), rcm)
            fd = -lin_damp * mass[i] * vcm + Kc * (wp.transpose(Ri) * gup)
            PAi = PAi - sv(wp.cross(rcm, fd), fd)
            PAi = PAi + sv(ang_damp * (Ic[i] * top(v)), wp.vec3())
        ex = ext[e, i]
        if ex[0] != 0.0 or ex[1] != 0.0 or ex[2] != 0.0:
            fl = wp.transpose(Ri) * ex
            PAi = PAi - sv(wp.cross(com[i], fl), fl)
        mn = h * h * kn + h * cn
        mt = h * h * kt + h * ct
        for s in range(s_start[i], s_start[i] + s_count[i]):
            rc = sph_p[s]
            pw = P[e, i] + Ri * rc
            gy = ground + gx * pw[0] + gz * pw[2]
            d = gy - (pw[1] - sph_r[s])
            if d > -0.05:
                d = sph_r[s] - gn[1] * (pw[1] - gy)
            if d <= 0.0:
                has[e, s] = 0
                continue
            d = wp.min(d, DEPEN_SPEED * (h + cn / kn))
            vl = bot(v) + wp.cross(top(v), rc)
            vw = Ri * vl
            vn = wp.dot(vw, gn)
            vt = vw - gn * vn
            vtn = wp.length(vt)
            fn0 = kn * (d - h * vn) - cn * vn
            # FRICTION, stick / slip (fs_ref): sf = (slipping 0/1, last solved normal force)
            if has[e, s] == 0:
                anc[e, s] = pw
                has[e, s] = 1
                slp0 = float(0.0)
                if vtn > V_STICK:
                    slp0 = 1.0
                sf[e, s] = wp.vec2(slp0, wp.max(fn0, 0.0))
            sfs = sf[e, s]
            if sfs[0] > 0.5 and vtn < V_STICK:
                sfs = wp.vec2(0.0, sfs[1])
                sf[e, s] = sfs
                anc[e, s] = pw
            mtc = mt
            ft0 = wp.vec3()
            slp = sfs[0]
            if slp < 0.5:
                sr = pw - anc[e, s]
                svv = sr - gn * wp.dot(sr, gn)
                ft0 = (svv + vt * h) * (-kt) - vt * ct
                if vtn > V_STICK and wp.length(ft0) > mu * sfs[1]:
                    slp = 1.0
                    sf[e, s] = wp.vec2(1.0, sfs[1])
            if slp > 0.5:
                cs = mu * sfs[1] / vtn
                mtc = h * cs
                ft0 = vt * (-cs)
            dm = mn - mtc
            F0 = gn * fn0 + ft0 + wp.vec3(0.0, mtc * G, 0.0) + gn * (dm * gn[1] * G)
            Kw = mtc * wp.identity(n=3, dtype=float) + dm * wp.outer(gn, gn)
            Kl = wp.transpose(Ri) * Kw * Ri
            IAi = IAi + point_inertia(rc, Kl)
            fl2 = wp.transpose(Ri) * F0
            PAi = PAi - sv(wp.cross(rc, fl2), fl2)
            con_l[e, s] = i
            con_K[e, s] = Kw
            con_F[e, s] = F0
            con_N[e, s] = gn
        IA[e, i] = IAi
        PA[e, i] = PAi
    # SELF-COLLISION
    if self_k > 0.0:
        mns = h * h * self_k + h * self_c
        for li in range(n):
            for s in range(s_start[li], s_start[li] + s_count[li]):
                SW[e, s] = P[e, li] + R[e, li] * sph_p[s]
        for p in range(npair):
            sa = pa_s[p]
            sb = pb_s[p]
            dv = SW[e, sa] - SW[e, sb]
            d2 = wp.dot(dv, dv)
            if d2 >= p_rad[p] * p_rad[p]:
                continue
            la = pa_l[p]
            lb = pb_l[p]
            rca = sph_p[sa]
            rcb = sph_p[sb]
            dist = wp.sqrt(d2)
            pen = p_rad[p] - dist
            nrm = wp.vec3(0.0, 1.0, 0.0)
            if dist > 1.0e-6:
                nrm = dv / dist
            va = R[e, la] * (bot(V[e, la]) + wp.cross(top(V[e, la]), rca))
            vb = R[e, lb] * (bot(V[e, lb]) + wp.cross(top(V[e, lb]), rcb))
            vn = wp.dot(va - vb, nrm)
            f = self_k * (pen - h * vn) - self_c * vn
            for side in range(2):
                li2 = la
                rc2 = rca
                nn = nrm
                if side == 1:
                    li2 = lb
                    rc2 = rcb
                    nn = -nrm
                Kw2 = mns * wp.outer(nn, nn)
                F02 = nn * f + Kw2 * gup
                Kl2 = wp.transpose(R[e, li2]) * Kw2 * R[e, li2]
                IA[e, li2] = IA[e, li2] + point_inertia(rc2, Kl2)
                fl3 = wp.transpose(R[e, li2]) * F02
                PA[e, li2] = PA[e, li2] - sv(wp.cross(rc2, fl3), fl3)
    # PASS 2: articulated inertias, leaf to root
    for ii in range(n):
        i = n - 1 - ii
        IAi = IA[e, i]
        PAi = PA[e, i]
        Ui = mat66()
        Di = mat66()
        ui = wp.spatial_vector()
        jt = jtype[i]
        if jt == 0:
            Ui = IAi
            Di = inv6(IAi)
            ui = -PAi
        else:
            m = int(3)
            if jt == 2:
                m = int(1)
            # the joint's own torques and their implicit stiffness / damping (3x3, a hinge uses [0,0])
            D3 = wp.mat33()
            tau = wp.vec3()
            if jt == 1:
                for r in range(3):
                    for cc in range(3):
                        D3[r, cc] = IAi[r, cc]
            else:
                s6 = sv(axis[i], wp.vec3())
                D3[0, 0] = wp.dot(s6, IAi * s6)
            qdi = qd[e, i]
            kpv = kp[e, i]
            kdv = kd[e, i]
            anyg = int(0)
            for k in range(m):
                if kpv[k] > 0.0 or kdv[k] > 0.0:
                    anyg = int(1)
            if anyg == 1:
                err = wp.vec3()
                if jt == 1:
                    qq = qt[e, i]
                    qc = wp.vec4(qq[0], -qq[1], -qq[2], -qq[3])
                    err = qlog(qmul(qc, q[e, i]))
                else:
                    err = wp.vec3(q[e, i][0] - angt[e, i], 0.0, 0.0)
                for k in range(m):
                    t = -kpv[k] * (err[k] + h * qdi[k]) - kdv[k] * qdi[k]
                    kpk = kpv[k]
                    kdk = kdv[k]
                    tm = tmax[e, i]
                    if tm > 0.0 and wp.abs(t) > tm:
                        sc = tm / wp.abs(t)
                        t = t * sc
                        kpk = kpk * sc
                        kdk = kdk * sc
                    tau[k] = t
                    D3[k, k] = D3[k, k] + h * kdk + h * h * kpk
            if an_kind[i] == 1:
                # ANATOMICAL ball: swing cone + twist
                q0 = q[e, i]
                if q0[0] < 0.0:
                    q0 = -q0
                Rq = qrot(q0)
                cv = an_c[i]
                nv = an_n[i]
                dd = Rq * cv
                cr = wp.cross(nv, dd)
                sn = wp.length(cr)
                r0 = an_r0[i]
                r1 = an_r1[i]
                qd3 = top(qdi)
                if sn > 1.0e-9:
                    angg = wp.atan2(sn, wp.dot(nv, dd))
                    u = cr / sn
                    fflex = angg * wp.dot(u, an_f[i])
                    fabd = angg * wp.dot(u, an_a[i])
                    FF = -r0[0]
                    if fflex > 0.0:
                        FF = r0[1]
                    AA = -r0[2]
                    if fabd > 0.0:
                        AA = r1[0]
                    rr_ = wp.sqrt((fflex / wp.max(FF, 1.0e-3)) * (fflex / wp.max(FF, 1.0e-3)) + (fabd / wp.max(AA, 1.0e-3)) * (fabd / wp.max(AA, 1.0e-3)))
                    if rr_ > 1.0e-9:
                        rlim = angg / rr_
                        b = wp.min(band, 0.25 * rlim)
                        x = angg - (rlim - b)
                        if x > 0.0:
                            tk = soft_stop(x, b, k_soft, lim_kp)
                            dl = lim_kd * wp.min(x / b, 1.0)
                            uc = wp.transpose(Rq) * u
                            vv = wp.dot(qd3, uc)
                            g = tk[0] + tk[1] * h * vv + dl * vv
                            tau = tau - g * uc
                            D3 = D3 + (h * dl + h * h * tk[1]) * wp.outer(uc, uc)
                tw = an_ts[i] * 2.0 * wp.atan2(q0[1] * cv[0] + q0[2] * cv[1] + q0[3] * cv[2], q0[0])
                bt = wp.min(band, 0.25 * (r1[2] - r1[1]))
                qc3 = wp.dot(qd3, cv)
                for side in range(2):
                    sgm = float(1.0)
                    x2 = tw - (r1[2] - bt)
                    if side == 1:
                        sgm = float(-1.0)
                        x2 = (r1[1] + bt) - tw
                    if x2 > 0.0:
                        tk2 = soft_stop(x2, bt, k_soft, lim_kp)
                        dl2 = lim_kd * wp.min(x2 / bt, 1.0)
                        gs = sgm * an_ts[i]
                        vv2 = gs * qc3
                        g2 = gs * (tk2[0] + tk2[1] * h * vv2 + dl2 * vv2)
                        tau = tau - g2 * cv
                        D3 = D3 + (h * dl2 + h * h * tk2[1]) * wp.outer(cv, cv)
            elif an_kind[i] == 2:
                # ANATOMICAL hinge: soft band + hard stop on its range
                lo = lim_lo[i][0]
                hi = lim_hi[i][0]
                b2 = wp.min(band, 0.25 * (hi - lo))
                ang0 = q[e, i][0]
                for side in range(2):
                    sgm2 = float(1.0)
                    x3 = ang0 - (hi - b2)
                    if side == 1:
                        sgm2 = float(-1.0)
                        x3 = (lo + b2) - ang0
                    if x3 > 0.0:
                        tk3 = soft_stop(x3, b2, k_soft, lim_kp)
                        dl3 = lim_kd * wp.min(x3 / b2, 1.0)
                        vv3 = sgm2 * qdi[0]
                        tau[0] = tau[0] - sgm2 * (tk3[0] + tk3[1] * h * vv3 + dl3 * vv3)
                        D3[0, 0] = D3[0, 0] + h * dl3 + h * h * tk3[1]
            # base joint damping (and the old box limits on joints without anatomical ones)
            angv = wp.vec3(q[e, i][0], 0.0, 0.0)
            if jt == 1:
                angv = qlog(q[e, i])
            for k in range(m):
                kb = jd[i]
                tau[k] = tau[k] - kb * qdi[k]
                kdd = kb
                kpd = float(0.0)
                if lim_on[i] == 1 and an_kind[i] == 0:
                    lo2 = lim_lo[i][k]
                    hi2 = lim_hi[i][k]
                    exx = float(0.0)
                    if angv[k] > hi2:
                        exx = angv[k] - hi2
                    elif angv[k] < lo2:
                        exx = angv[k] - lo2
                    if exx != 0.0:
                        tau[k] = tau[k] - lim_kp * (exx + h * qdi[k])
                        kpd = kpd + lim_kp
                        tau[k] = tau[k] - lim_kd * qdi[k]
                        kdd = kdd + lim_kd
                D3[k, k] = D3[k, k] + h * kdd + h * h * kpd
            if jt == 1:
                for r in range(6):
                    for cc in range(3):
                        Ui[r, cc] = IAi[r, cc]
                Dinv3 = wp.inverse(D3)
                for r in range(3):
                    for cc in range(3):
                        Di[r, cc] = Dinv3[r, cc]
                ui = sv(tau - top(PAi), wp.vec3())
            else:
                s6 = sv(axis[i], wp.vec3())
                col = IAi * s6
                for r in range(6):
                    Ui[r, 0] = col[r]
                Di[0, 0] = 1.0 / D3[0, 0]
                ui[0] = tau[0] - wp.dot(s6, PAi)
        U[e, i] = Ui
        DI[e, i] = Di
        UU[e, i] = ui
        if par[i] >= 0:
            Ia = IAi - Ui * Di * wp.transpose(Ui)
            pa = PAi + Ia * C[e, i] + Ui * (Di * ui)
            pi = par[i]
            Xi = X[e, i]
            IA[e, pi] = IA[e, pi] + wp.transpose(Xi) * Ia * Xi
            PA[e, pi] = PA[e, pi] + wp.transpose(Xi) * pa
    # PASS 3: accelerations, root to leaf
    a0 = wp.spatial_vector(0.0, 0.0, 0.0, 0.0, G, 0.0)
    for i in range(n):
        ap = wp.spatial_vector()
        if par[i] < 0:
            ap = X[e, i] * a0 + C[e, i]
        else:
            ap = X[e, i] * A[e, par[i]] + C[e, i]
        qq6 = DI[e, i] * (UU[e, i] - wp.transpose(U[e, i]) * ap)
        jt = jtype[i]
        if jt == 0:
            QDD[e, i] = qq6
            A[e, i] = ap + qq6
        elif jt == 1:
            QDD[e, i] = sv(top(qq6), wp.vec3())
            A[e, i] = ap + sv(top(qq6), wp.vec3())
        else:
            QDD[e, i] = wp.spatial_vector(qq6[0], 0.0, 0.0, 0.0, 0.0, 0.0)
            A[e, i] = ap + sv(axis[i] * qq6[0], wp.vec3())
    # MOMENTUM BUDGET (fs_nb.momentum_target, the game's ARAG_FsRagdoll.MomentumTarget): P and L about the COM
    # after this step = now + h x the wrench as solved (sum of m a_com; self-collision stays in - see fs_ref)
    mfix = prm[17] > 0.5
    efix = prm[18] > 0.5
    Pt = wp.vec3()
    Lt = wp.vec3()
    Et = float(0.0)
    if mfix:
        mt = float(0.0)
        cm = wp.vec3()
        for i in range(n):
            cm = cm + (P[e, i] + R[e, i] * com[i]) * mass[i]
            mt = mt + mass[i]
        cm = cm / mt
        Fx = wp.vec3()
        Tx = wp.vec3()
        for i in range(n):
            Ri = R[e, i]
            rc = com[i]
            w = top(V[e, i])
            vc = bot(V[e, i]) + wp.cross(w, rc)
            ai = A[e, i]
            acl = bot(ai) + wp.cross(top(ai), rc) + wp.cross(w, vc)
            rv = P[e, i] + Ri * rc - cm
            mv = (Ri * vc) * mass[i]
            ma = (Ri * acl - gup) * mass[i]
            iw = Ic[i] * w
            Pt = Pt + mv
            Fx = Fx + ma
            Lt = Lt + wp.cross(rv, mv) + Ri * iw
            Tx = Tx + wp.cross(rv, ma) + Ri * (Ic[i] * top(ai) + wp.cross(w, iw))
        Pt = Pt + Fx * h
        Lt = Lt + Tx * h
        if efix:
            # ENERGY BUDGET (fs_nb.energy_target): E now + h x sum of v_mid . (I a + v x* I v); v_mid with the mean
            # old / new joint rates at this configuration (KV holds the new-rate velocities)
            E0 = float(0.0)
            Wk = float(0.0)
            for i in range(n):
                qdn = qd[e, i] + h * QDD[e, i]
                vj1 = wp.spatial_vector()
                jt3 = jtype[i]
                if jt3 == 0:
                    vj1 = qdn
                elif jt3 == 1:
                    vj1 = sv(top(qdn), wp.vec3())
                else:
                    vj1 = sv(axis[i] * qdn[0], wp.vec3())
                if par[i] < 0:
                    KV[e, i] = vj1
                else:
                    KV[e, i] = X[e, i] * KV[e, par[i]] + vj1
                v0 = V[e, i]
                ar = A[e, i] - sv(wp.vec3(), wp.transpose(R[e, i]) * gup)
                Iv0 = I6[i] * v0
                fl6 = I6[i] * ar - wp.transpose(crm(v0)) * Iv0
                Wk = Wk + 0.5 * wp.dot(v0 + KV[e, i], fl6)
                E0 = E0 + 0.5 * wp.dot(v0, Iv0)
            Et = E0 + h * Wk
    # contact forces as solved: friction anchors, per-link ground force
    ftot = wp.vec3()
    for i in range(n):
        fn[e, i] = 0.0
    for s in range(ns):
        i = con_l[e, s]
        if i < 0:
            continue
        rc = sph_p[s]
        ai = A[e, i]
        al = bot(ai) + wp.cross(top(ai), rc)
        aw = R[e, i] * al
        F = con_F[e, s] - con_K[e, s] * aw
        ftot = ftot + F
        fn[e, i] = fn[e, i] + F[1]
        cnn = con_N[e, s]
        fnn = wp.dot(F, cnn)
        if fnn <= 0.0:
            has[e, s] = 0
            continue
        sfs2 = sf[e, s]
        slip2 = sfs2[0]
        ftv = F - cnn * fnn
        if wp.length(ftv) > mu * fnn and slip2 < 0.5:
            slip2 = 1.0                  # held more than mu x the normal force: slips from the next step
            pw = P[e, i] + R[e, i] * rc
            s2r = pw - anc[e, s]
            s2 = s2r - cnn * wp.dot(s2r, cnn)
            sl2 = wp.length(s2)
            if sl2 > 1.0e-9:
                anc[e, s] = pw - s2 * (mu * fnn / (kt * sl2))
        sf[e, s] = wp.vec2(slip2, fnn)
    force[e] = ftot
    # INTEGRATE (semi-implicit Euler)
    for i in range(n):
        qdd = QDD[e, i]
        qdi = qd[e, i] + h * qdd
        qd[e, i] = qdi
        jt = jtype[i]
        if jt == 0:
            Rold = qrot(q[e, i])
            pos[e] = pos[e] + h * (Rold * bot(qdi))
            qn = qmul(q[e, i], qexp(top(qdi), h))
            q[e, i] = qn / wp.length(qn)
        elif jt == 1:
            qn = qmul(q[e, i], qexp(top(qdi), h))
            q[e, i] = qn / wp.length(qn)
        else:
            qo = q[e, i]
            q[e, i] = wp.vec4(qo[0] + h * qdi[0], 0.0, 0.0, 0.0)
    if mfix:
        # the new state's momenta (own kinematics in scratch) against the budget; the difference back as one rigid
        # motion of the whole body (a spin about the COM and a drift) through the root (fs_nb.project_momentum);
        # then kinetic energy above the work budget out of the internal motion (fs_nb.project_energy), and the
        # momenta once more
        for mp in range(3):
            if mp == 1 and not efix:
                break
            mt2 = float(0.0)
            cm2 = wp.vec3()
            for i in range(n):
                if jtype[i] == 0:
                    KR[e, i] = qrot(q[e, i])
                    KP[e, i] = pos[e]
                    KV[e, i] = qd[e, i]
                else:
                    Rq = wp.mat33()
                    vJw = wp.vec3()
                    if jtype[i] == 1:
                        Rq = qrot(q[e, i])
                        vJw = top(qd[e, i])
                    else:
                        Rq = axis_rot(axis[i], q[e, i][0])
                        vJw = axis[i] * qd[e, i][0]
                    Rj = rr[i] * Rq
                    pi = par[i]
                    KR[e, i] = KR[e, pi] * Rj
                    KP[e, i] = KP[e, pi] + KR[e, pi] * tree[i]
                    RjT = wp.transpose(Rj)
                    vp = KV[e, pi]
                    KV[e, i] = sv(RjT * top(vp) + vJw, RjT * (bot(vp) - wp.cross(tree[i], top(vp))))
                cm2 = cm2 + (KP[e, i] + KR[e, i] * com[i]) * mass[i]
                mt2 = mt2 + mass[i]
            cm2 = cm2 / mt2
            Pm = wp.vec3()
            Lm = wp.vec3()
            Icp = wp.mat33()
            E1 = float(0.0)
            for i in range(n):
                Rk = KR[e, i]
                vk = KV[e, i]
                rv = KP[e, i] + Rk * com[i] - cm2
                mv = (Rk * (bot(vk) + wp.cross(top(vk), com[i]))) * mass[i]
                Pm = Pm + mv
                Lm = Lm + wp.cross(rv, mv) + Rk * (Ic[i] * top(vk))
                Icp = Icp + Rk * Ic[i] * wp.transpose(Rk) + mass[i] * (wp.dot(rv, rv) * wp.identity(n=3, dtype=float) - wp.outer(rv, rv))
                E1 = E1 + 0.5 * wp.dot(vk, I6[i] * vk)
            if mp == 1:
                if not (E1 > Et * 1.001 + 0.01):
                    break
                erig = 0.5 * wp.dot(Pt, Pt) / mt2 + 0.5 * wp.dot(Lt, wp.inverse(Icp) * Lt)
                eint = E1 - erig
                if not (eint > 1.0e-9):
                    break
                scl = wp.sqrt(wp.max(Et - erig, 0.0) / eint)
                for i in range(1, n):
                    qd[e, i] = qd[e, i] * scl
                continue
            dP = Pt - Pm
            dL = Lt - Lm
            chk = wp.dot(dP, dP) + wp.dot(dL, dL)
            if chk == chk:
                dw = wp.inverse(Icp) * dL
                dv = dP / mt2 + wp.cross(dw, KP[e, 0] - cm2)
                R0T = wp.transpose(KR[e, 0])
                qd0 = qd[e, 0]
                qd[e, 0] = qd0 + sv(R0T * dw, R0T * dv)


@wp.kernel
def fk_kernel(n: int, par: wp.array(dtype=int), jtype: wp.array(dtype=int), axis: wp.array(dtype=wp.vec3),
              tree: wp.array(dtype=wp.vec3), rr: wp.array(dtype=wp.mat33),
              q: wp.array2d(dtype=wp.vec4), pos: wp.array(dtype=wp.vec3),
              R: wp.array2d(dtype=wp.mat33), P: wp.array2d(dtype=wp.vec3)):
    e = wp.tid()
    for i in range(n):
        if jtype[i] == 0:
            R[e, i] = qrot(q[e, i])
            P[e, i] = pos[e]
        else:
            Rq = wp.mat33()
            if jtype[i] == 1:
                Rq = qrot(q[e, i])
            else:
                Rq = axis_rot(axis[i], q[e, i][0])
            pi = par[i]
            R[e, i] = R[e, pi] * (rr[i] * Rq)
            P[e, i] = P[e, pi] + R[e, pi] * tree[i]


class GpuSim:
    """fs_ref's model (Link list) for n_envs soldiers on the GPU - the NbSim interface, batched"""

    def __init__(self, links, n_envs, h=1 / 60, k_n=2e5, c_n=3000.0, k_t=1e5, c_t=2000.0, mu=1.0, skin=0.003,
                 ground_y=0.0, base_kd=2.0, lim_kp=1500.0, lim_kd=60.0, lin_damp=0.05, ang_damp=0.85, self_k=50000.0,
                 self_c=600.0, device='cuda:0', momentum_fix=True, energy_fix=True):
        import fs_nb
        import fs_joints
        self.dev = device
        self.N = N = n_envs
        ref = fs_nb.NbSim(links, h=h, k_n=k_n, c_n=c_n, k_t=k_t, c_t=c_t, mu=mu, skin=skin, ground_y=ground_y,
                          base_kd=base_kd, lim_kp=lim_kp, lim_kd=lim_kd, lin_damp=lin_damp, ang_damp=ang_damp,
                          self_k=self_k, self_c=self_c, momentum_fix=momentum_fix, energy_fix=energy_fix)
        self.ref = ref
        self.links = links
        self.n = n = ref.n
        self.ns = ns = len(ref.sph_r)
        self.npair = len(ref.pa_s)
        f32 = np.float32

        def A(x, dtype):
            return wp.array(np.ascontiguousarray(x), dtype=dtype, device=device)
        self.m = dict(
            par=A(ref.par.astype(np.int32), int), jtype=A(ref.jtype.astype(np.int32), int),
            axis=A(ref.axis.astype(f32), wp.vec3), tree=A(ref.tree.astype(f32), wp.vec3), rr=A(ref.rr.astype(f32), wp.mat33),
            I6=A(ref.I6.astype(f32), mat66), com=A(ref.com.astype(f32), wp.vec3), Ic=A(ref.Ic.astype(f32), wp.mat33),
            mass=A(ref.mass.astype(f32), float), jd=A(ref.jd.astype(f32), float),
            lim_on=A(ref.lim_on.astype(np.int32), int), lim_lo=A(ref.lim_lo.astype(f32), wp.vec3), lim_hi=A(ref.lim_hi.astype(f32), wp.vec3),
            an_kind=A(ref.an_kind.astype(np.int32), int), an_n=A(ref.an_v[:, 0].astype(f32), wp.vec3),
            an_f=A(ref.an_v[:, 1].astype(f32), wp.vec3), an_a=A(ref.an_v[:, 2].astype(f32), wp.vec3),
            an_c=A(ref.an_v[:, 3].astype(f32), wp.vec3), an_r0=A(ref.an_rng[:, :3].astype(f32), wp.vec3),
            an_r1=A(ref.an_rng[:, 3:].astype(f32), wp.vec3), an_ts=A(ref.an_ts.astype(f32), float),
            s_start=A(ref.s_start.astype(np.int32), int), s_count=A(ref.s_count.astype(np.int32), int),
            sph_p=A(ref.sph_p.astype(f32), wp.vec3), sph_r=A(ref.sph_r.astype(f32), float),
            pa_l=A(ref.pa_l.astype(np.int32), int), pb_l=A(ref.pb_l.astype(np.int32), int),
            pa_s=A(ref.pa_s.astype(np.int32), int), pb_s=A(ref.pb_s.astype(np.int32), int),
            p_rad=A(ref.p_rad.astype(f32), float), prm=A(ref.prm.astype(f32), float))
        tdev = torch.device(device)

        def T(*shape):
            return torch.zeros(*shape, dtype=torch.float32, device=tdev)
        # STATE (torch, shared with warp - no copies)
        self.q = T(N, n, 4)
        self.pos = T(N, 3)
        self.qd = T(N, n, 6)
        self.kp = T(N, n, 3)
        self.kd = T(N, n, 3)
        self.tmax = T(N, n)
        self.qt = T(N, n, 4)
        self.angt = T(N, n)
        self.ext = T(N, n, 3)
        self.mu = torch.full((N,), float(mu), dtype=torch.float32, device=tdev)
        self.slope = T(N, 2)
        self.anc = T(N, ns, 3)
        self.has = torch.zeros(N, ns, dtype=torch.int32, device=tdev)
        self.sf = T(N, ns, 2)            # friction per sphere: slipping, last normal force
        self.R = T(N, n, 3, 3)
        self.P = T(N, n, 3)
        self.fn = T(N, n)
        self.force = T(N, 3)
        # every env starts as the model's rest pose (the NbSim defaults)
        self.q[:, :, 0] = 1.0
        for i, l in enumerate(links):
            if l.jtype == 'rev':
                self.q[:, i, 0] = 0.0
        self.pos[:] = torch.tensor(ref.pos, dtype=torch.float32, device=tdev)
        self.qt[:, :, 0] = 1.0
        self._scratch = dict(
            X=wp.zeros((N, n), dtype=mat66, device=device), V=wp.zeros((N, n), dtype=vec6, device=device),
            C=wp.zeros((N, n), dtype=vec6, device=device), IA=wp.zeros((N, n), dtype=mat66, device=device),
            PA=wp.zeros((N, n), dtype=vec6, device=device), U=wp.zeros((N, n), dtype=mat66, device=device),
            DI=wp.zeros((N, n), dtype=mat66, device=device), UU=wp.zeros((N, n), dtype=vec6, device=device),
            A=wp.zeros((N, n), dtype=vec6, device=device), QDD=wp.zeros((N, n), dtype=vec6, device=device),
            con_l=wp.zeros((N, ns), dtype=int, device=device), con_K=wp.zeros((N, ns), dtype=wp.mat33, device=device),
            con_F=wp.zeros((N, ns), dtype=wp.vec3, device=device), con_N=wp.zeros((N, ns), dtype=wp.vec3, device=device),
            SW=wp.zeros((N, ns), dtype=wp.vec3, device=device),
            KR=wp.zeros((N, n), dtype=wp.mat33, device=device), KP=wp.zeros((N, n), dtype=wp.vec3, device=device),
            KV=wp.zeros((N, n), dtype=vec6, device=device))

    def _w(self, t, dtype):
        return wp.from_torch(t, dtype=dtype)

    def step(self):
        m, sc = self.m, self._scratch
        wp.launch(step_kernel, dim=self.N, device=self.dev, inputs=[
            self.n, self.ns, self.npair,
            m['par'], m['jtype'], m['axis'], m['tree'], m['rr'], m['I6'], m['com'], m['Ic'], m['mass'], m['jd'],
            m['lim_on'], m['lim_lo'], m['lim_hi'], m['an_kind'], m['an_n'], m['an_f'], m['an_a'], m['an_c'],
            m['an_r0'], m['an_r1'], m['an_ts'], m['s_start'], m['s_count'], m['sph_p'], m['sph_r'],
            m['pa_l'], m['pb_l'], m['pa_s'], m['pb_s'], m['p_rad'], m['prm'],
            self._w(self.mu, wp.float32), self._w(self.slope, wp.vec2),
            self._w(self.q, wp.vec4), self._w(self.pos, wp.vec3), self._w(self.qd, vec6),
            self._w(self.kp, wp.vec3), self._w(self.kd, wp.vec3), self._w(self.tmax, wp.float32),
            self._w(self.qt, wp.vec4), self._w(self.angt, wp.float32), self._w(self.ext, wp.vec3),
            self._w(self.anc, wp.vec3), self._w(self.has, wp.int32), self._w(self.sf, wp.vec2),
            self._w(self.R, wp.mat33), self._w(self.P, wp.vec3), self._w(self.fn, wp.float32), self._w(self.force, wp.vec3),
            sc['X'], sc['V'], sc['C'], sc['IA'], sc['PA'], sc['U'], sc['DI'], sc['UU'], sc['A'], sc['QDD'],
            sc['con_l'], sc['con_K'], sc['con_F'], sc['con_N'], sc['SW'], sc['KR'], sc['KP'], sc['KV']])

    def fk(self):
        """link frames for the CURRENT state (after a step)"""
        m = self.m
        R = torch.zeros_like(self.R)
        P = torch.zeros_like(self.P)
        wp.launch(fk_kernel, dim=self.N, device=self.dev, inputs=[
            self.n, m['par'], m['jtype'], m['axis'], m['tree'], m['rr'], self._w(self.q, wp.vec4), self._w(self.pos, wp.vec3),
            self._w(R, wp.mat33), self._w(P, wp.vec3)])
        return R, P

    def set_state(self, env, q, pos, qd):
        self.q[env] = torch.as_tensor(np.asarray(q, np.float32), device=self.q.device)
        self.pos[env] = torch.as_tensor(np.asarray(pos, np.float32), device=self.q.device)
        self.qd[env] = torch.as_tensor(np.asarray(qd, np.float32), device=self.q.device)
        self.has[env] = 0
