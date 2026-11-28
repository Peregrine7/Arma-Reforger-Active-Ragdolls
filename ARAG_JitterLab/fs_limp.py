"""limp collapse from slightly different starts: does every final pose come to REST?"""
import numpy as np, sys, fs_ref as fs


def limp(seed, secs=8.0, **kw):
    rng = np.random.default_rng(seed)
    links = fs.build_20body()
    sim = fs.Sim(links, **kw)
    for i, l in enumerate(links):
        if l.jtype != 'free':
            sim.qd[i] = (sim.qd[i] + rng.normal(0, 0.05, sim.qd[i].shape)).astype(np.float32)
    com = []
    lim_hits = []
    for k in range(int(secs * 60)):
        sim.step()
        com.append(sim.world_points())
    com = np.array(com, float)
    v = np.linalg.norm(np.diff(com, axis=0) * 60, axis=2)
    last = v[-120:]
    names = [l.name for l in links]
    worst = np.argmax(last.max(0))
    # which joints sit at a limit at the end
    at = []
    for i, l in enumerate(links):
        if l.lim is None:
            continue
        ang = fs.qlog(sim.q[i]) if l.jtype == 'ball' else np.array([sim.q[i]])
        for kk in range(len(ang)):
            lo, hi = l.lim[kk]
            if ang[kk] > hi - 0.01 or ang[kk] < lo + 0.01:
                at.append(f'{l.name}[{kk}]')
    return 100 * np.sqrt((last ** 2).mean()), 100 * last.max(), names[worst], at


if __name__ == '__main__':
    kw = {}
    for a in sys.argv[1:]:
        k, v = a.split('=')
        kw[k] = float(v)
    for seed in range(6):
        rms, mx, w, at = limp(seed, **kw)
        print(f'seed {seed}: rest rms {rms:.4f} cm/s, max {mx:.3f} ({w}); at limits: {", ".join(at)}', flush=True)
