"""Self-collision tests for fs_ref: limbs driven INTO the body / each other, and a limp collapse.
Reports the deepest self-penetration and whether the pressed limbs buzz."""
import numpy as np
import fs_ref as fs


def qfromvec(rv):
    a = np.linalg.norm(rv)
    if a < 1e-9:
        return np.array([1, 0, 0, 0], dtype=np.float32)
    ax = np.asarray(rv) / a
    return np.array([np.cos(a / 2), *(np.sin(a / 2) * ax)], dtype=np.float32)


def run(case, self_k, secs=6.0, seed=0):
    links = fs.build_20body()
    if case != 'limp':
        fs.set_gains(links)
    sim = fs.Sim(links, self_k=self_k)
    idx = {l.name: i for i, l in enumerate(links)}
    if case == 'legs':
        # both thighs driven 25 deg INWARD (adduction): the legs press into each other
        sim.qt[idx['thighL']] = qfromvec([0, 0, np.radians(25)])
        sim.qt[idx['thighR']] = qfromvec([0, 0, np.radians(-25)])
    if case == 'arm':
        # right arm driven across the chest: shoulder forward + inward, elbow bent
        sim.qt[idx['upperArmR']] = qfromvec([-1.3, 0, -1.0])
        sim.qt[idx['foreArmR']] = np.float32(-1.6)
        links[idx['upperArmR']].kp *= 3
        links[idx['upperArmR']].kd *= 3
    if case == 'limp':
        rng = np.random.default_rng(seed)
        for i, l in enumerate(links):
            if l.jtype != 'free':
                sim.qd[i] = (sim.qd[i] + rng.normal(0, 0.05, sim.qd[i].shape)).astype(np.float32)
    pen = []
    com = []
    for k in range(int(secs * 60)):
        sim.step()
        pen.append(sim.self_pen)
        com.append(sim.world_points())
    com = np.array(com, float)
    v = np.linalg.norm(np.diff(com, axis=0) * 60, axis=2)
    last = v[-120:]
    names = [l.name for l in links]
    j = int(np.argmax(last.max(0)))
    return {'pen_max_mm': 1000 * max(pen), 'pen_end_mm': 1000 * pen[-1], 'rest_rms': 100 * np.sqrt((last ** 2).mean()),
            'rest_max': 100 * last.max(), 'worst': names[j]}


if __name__ == '__main__':
    import sys
    cases = sys.argv[1].split(',') if len(sys.argv) > 1 else ['stand', 'legs', 'arm', 'limp']
    print('| case | self-collision | deepest overlap mm | overlap at end mm | speed rms last 2 s cm/s | max cm/s (body) |')
    print('|---|---|---|---|---|---|')
    for case in cases:
        for k in (0.0, 50000.0):
            r = run(case, k)
            print(f"| {case} | {'on' if k else 'off'} | {r['pen_max_mm']:.1f} | {r['pen_end_mm']:.1f} | {r['rest_rms']:.4f} | {r['rest_max']:.3f} ({r['worst']}) |", flush=True)
