"""PARITY GATE: the GPU solver (fs_gpu) against the compiled reference (fs_nb), which matches the game.
The same model and start states; both step; the root position and every joint compared over time.

  python gpu_parity.py            the parity cases, then a throughput measurement
  python gpu_parity.py --speed    throughput only

Contacts make the motion chaotic: a sphere on the edge of touching, or of slipping (Coulomb stick / slip), can
go either way between float32 (GPU) and float64, and from there the two runs part like any chaotic system
(fs_nb against ITSELF with the start nudged 1 um parts by 0.1-0.3 m in 2 s). So the gate is in two phases:
  EXACT  until the first step a contact or slip state differs: root within EXACT_MM, for at least MIN_EXACT steps
  CHAOS  after that: finite, and within CHAOS_MM (a maths error diverges by metres or blows up)
"""
import os
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
import sys
import time
import numpy as np
import torch

import fs_ref as fs
import fs_joints as fj
import fs_nb
import fs_gpu

EXACT_MM = 2.0
MIN_EXACT = 20
CHAOS_MM = 300.0


def cases():
    rng = np.random.default_rng(1)
    out = []
    out.append(('limp drop', dict()))
    out.append(('limp from 0.5 m', dict(lift=0.5)))
    out.append(('pushed', dict(push=(0, 0, 500.0))))
    out.append(('spinning start', dict(spin=rng.normal(0, 2, 3), vel=(1.0, 0.0, 0.5))))
    out.append(('drives to random targets', dict(drive=True, seed=2)))
    out.append(('slope 0.2 + friction 0.6', dict(slope=(0.2, 0.0), mu=0.6)))
    return out


def setup(sim, env, links, c, rng_seed=0):
    """the same start on an NbSim (env None) or a GpuSim env"""
    q = np.zeros((len(links), 4))
    q[:, 0] = 1.0
    for i, l in enumerate(links):
        if l.jtype == 'rev':
            q[i, 0] = 0.0
    pos = np.asarray(getattr(links[0], 'root_pos', links[0].pivot), float).copy()
    pos[1] += c.get('lift', 0.0)
    qd = np.zeros((len(links), 6))
    if 'spin' in c:
        qd[0, :3] = c['spin']
        qd[0, 3:] = c['vel']
    kp = np.zeros((len(links), 3))
    kd = np.zeros((len(links), 3))
    qt = q.copy()
    angt = np.zeros(len(links))
    if c.get('drive'):
        r = np.random.default_rng(c['seed'])
        for i, l in enumerate(links):
            if l.jtype == 'ball':
                kp[i] = 300.0
                kd[i] = 30.0
                rv = r.normal(0, 0.3, 3)
                th = np.linalg.norm(rv)
                qt[i] = [np.cos(th / 2), *(np.sin(th / 2) * rv / max(th, 1e-9))]
            elif l.jtype == 'rev':
                kp[i, 0] = 200.0
                kd[i, 0] = 20.0
                angt[i] = r.normal(0, 0.4)
    return q, pos, qd, kp, kd, qt, angt


def run_case(links, skin, name, c, steps=120):
    nb = fs_nb.NbSim(links, skin=skin, mu=c.get('mu', 1.0))
    gs = fs_gpu.GpuSim(links, 2, skin=skin, mu=c.get('mu', 1.0))
    q, pos, qd, kp, kd, qt, angt = setup(nb, None, links, c)
    nb.q[:], nb.pos[:], nb.qd[:] = q, pos, qd
    nb.kp[:], nb.kd[:], nb.qt[:], nb.angt[:] = kp, kd, qt, angt
    if 'slope' in c:
        nb.prm[13], nb.prm[14] = c['slope']
    dev = gs.q.device
    for e in range(2):
        gs.set_state(e, q, pos, qd)
    gs.kp[:] = torch.tensor(kp, dtype=torch.float32, device=dev)
    gs.kd[:] = torch.tensor(kd, dtype=torch.float32, device=dev)
    gs.qt[:] = torch.tensor(qt, dtype=torch.float32, device=dev)
    gs.angt[:] = torch.tensor(angt, dtype=torch.float32, device=dev)
    if 'slope' in c:
        gs.slope[:] = torch.tensor(c['slope'], dtype=torch.float32, device=dev)
    worst_pos = 0.0
    worst_ang = 0.0
    exact_pos = 0.0
    split = None
    at = 0
    for k in range(steps):
        push = c.get('push')
        if push is not None and k < 6:
            nb.ext[3] = push
            gs.ext[:, 3] = torch.tensor(push, dtype=torch.float32, device=dev)
        elif push is not None:
            nb.ext[3] = 0
            gs.ext[:, 3] = 0
        nb.step()
        gs.step()
        torch.cuda.synchronize()
        gp = gs.pos[0].cpu().numpy()
        dp = np.linalg.norm(gp - nb.pos) * 1000
        gq = gs.q[0].cpu().numpy()
        dq = 0.0
        for i, l in enumerate(links):
            if l.jtype == 'ball':
                a, b = nb.q[i], gq[i]
                dq = max(dq, np.degrees(2 * np.arccos(min(1.0, abs(float(np.dot(a, b)))))))
            elif l.jtype == 'rev':
                dq = max(dq, np.degrees(abs(nb.q[i, 0] - gq[i, 0])))
        if not np.all(np.isfinite(gp)):
            return name, float('inf'), float('inf'), k, False, float('inf'), k
        if split is None:
            hn = nb.has.astype(bool)
            hg = gs.has[0].cpu().numpy().astype(bool)
            sn = (nb.anc[:, 3] > 0.5) & hn
            sg = (gs.sf[0, :, 0].cpu().numpy() > 0.5) & hg
            if (hn != hg).any() or (sn != sg).any():
                split = k
            else:
                exact_pos = max(exact_pos, dp)
        if dp > worst_pos:
            worst_pos, at = dp, k
        worst_ang = max(worst_ang, dq)
    same = float(torch.max(torch.abs(gs.pos[0] - gs.pos[1])).cpu()) < 1e-5
    return name, worst_pos, worst_ang, at, same, exact_pos, (steps if split is None else split)


def speed(links, skin):
    print('\nthroughput (physics steps per second, all envs):')
    for N in (256, 1024, 4096, 8192):
        gs = fs_gpu.GpuSim(links, N, skin=skin)
        for _ in range(3):
            gs.step()
        torch.cuda.synchronize()
        t = time.time()
        k = 60
        for _ in range(k):
            gs.step()
        torch.cuda.synchronize()
        dt = time.time() - t
        print(f'  {N:5d} envs: {N * k / dt:10,.0f} steps/s  ({dt / k * 1000:.2f} ms per step)', flush=True)
    nb = fs_nb.NbSim(links, skin=skin)
    nb.step()
    t = time.time()
    for _ in range(300):
        nb.step()
    print(f'  fs_nb (one CPU core): {300 / (time.time() - t):,.0f} steps/s')


def main():
    links, skin = fs.load_model(fj.REF, dt=np.float64)
    if '--speed' not in sys.argv:
        print(f'{"case":28s} {"exact phase: mm, steps":>24s} {"after: root mm (worst)":>24s} {"joint deg":>10s}  {"envs agree":>10s}  result')
        ok_all = True
        for name, c in cases():
            nm, dp, da, at, same, ex, n_ex = run_case(links, skin, name, c)
            ok = ex < EXACT_MM and n_ex >= MIN_EXACT and dp < CHAOS_MM and same
            ok_all = ok_all and ok
            print(f'{nm:28s} {ex:12.3f} mm, {n_ex:4d} {dp:14.2f} (step {at:3d}) {da:10.2f}  {str(same):>10s}  {"PASS" if ok else "FAIL"}', flush=True)
        print('\nPARITY', 'PASS' if ok_all else 'FAIL')
    speed(links, skin)


if __name__ == '__main__':
    main()
