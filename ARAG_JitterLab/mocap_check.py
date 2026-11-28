"""Replay recorded clips (mocap/*.csv) KINEMATICALLY on the model they were measured on (mocap/*_model.txt):
feet on the ground in stance? planted feet still? how often the animation asks past our joint limits?
Also draws a strip of frames (side view) per clip into mocap/check_<clip>.png."""
import sys
import numpy as np
import pandas as pd
import fs_ref as fs


def fk(links, sim, row, cols):
    """set the model's state from one clip row and return each link's world origin + rotation"""
    k = 0
    q0 = np.array([row['root.qw'], row['root.qx'], row['root.qy'], row['root.qz']], dtype=np.float32)
    sim.q[0] = [q0, np.array([row['root.px'], row['root.py'], row['root.pz']], dtype=np.float32)]
    for i, l in enumerate(links):
        if i == 0:
            continue
        if l.jtype == 'ball':
            sim.q[i] = np.array([row[f'{l.name}.qw'], row[f'{l.name}.qx'], row[f'{l.name}.qy'], row[f'{l.name}.qz']], dtype=np.float32)
        else:
            sim.q[i] = np.float32(row[f'{l.name}.a'])
    R = [None] * len(links)
    P = [None] * len(links)
    for i, l in enumerate(links):
        if i == 0:
            R[i] = fs.qrot(sim.q[0][0])
            P[i] = sim.q[0][1]
        else:
            Rq = fs.qrot(sim.q[i]) if l.jtype == 'ball' else fs.axis_rot(l.axis, sim.q[i], np.float32)
            R[i] = R[l.parent] @ sim.rr[i] @ Rq
            P[i] = P[l.parent] + R[l.parent] @ sim.rtree[i]
    return R, P


def check(name, draw=True):
    links, skin = fs.load_model(f'mocap/{name}_model.txt')
    sim = fs.Sim(links)
    df = pd.read_csv(f'mocap/{name}.csv')
    names = [l.name for l in links]
    feet = [names.index('footL'), names.index('footR')]
    lowest = []           # per frame, per foot: the lowest sole sphere bottom (m above the ground)
    foot_xz = []
    limit_hits = 0
    limit_total = 0
    worst_over = {}
    frames = []
    for k in range(len(df)):
        row = df.iloc[k]
        R, P = fk(links, sim, row, df.columns)
        lo = []
        fxz = []
        for f in feet:
            pts = [P[f] + R[f] @ rc for rc, r in links[f].contacts]
            bot = min(p[1] - r for p, (rc, r) in zip(pts, links[f].contacts))
            lo.append(bot)
            fxz.append(np.mean([p[[0, 2]] for p in pts], axis=0))
        lowest.append(lo)
        foot_xz.append(fxz)
        for i, l in enumerate(links):
            if l.lim is None:
                continue
            ang = fs.qlog(sim.q[i]) if l.jtype == 'ball' else np.array([sim.q[i]])
            for c in range(len(ang)):
                limit_total += 1
                lo_, hi_ = l.lim[c]
                over = max(ang[c] - hi_, lo_ - ang[c], 0)
                if over > np.radians(2):
                    limit_hits += 1
                    key = f'{l.name}[{"xyz"[c]}]'
                    worst_over[key] = max(worst_over.get(key, 0), np.degrees(over))
        if draw and k % 30 == 0:
            frames.append([(P[i], P[l.parent]) for i, l in enumerate(links) if l.parent >= 0])
    lowest = np.array(lowest)
    foot_xz = np.array(foot_xz)
    # stance = the lower foot, within 2 cm of the ground: how fast does it slide?
    slide = []
    for f in range(2):
        down = lowest[:, f] < lowest[:, f].min() + 0.02
        v = np.linalg.norm(np.diff(foot_xz[:, f], axis=0), axis=1) * 60
        slide.append(np.median(v[down[1:]]) if down[1:].any() else np.nan)
    out = {'clip': name, 'frames': len(df),
           'sole_min_cm': 100 * lowest.min(), 'sole_lower_foot_mean_cm': 100 * np.mean(lowest.min(1)),
           'stance_slide_cm_s': 100 * np.nanmean(slide), 'limit_over_pct': 100 * limit_hits / max(limit_total, 1),
           'worst_over': sorted(worst_over.items(), key=lambda x: -x[1])[:4]}
    if draw:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(min(2 + 1.1 * len(frames), 18), 3.2))
        for n_, segs in enumerate(frames):
            off = n_ * 0.8
            for a_, b_ in segs:
                ax.plot([a_[2] - foot_xz[n_ * 30, :, 1].mean() + off, b_[2] - foot_xz[n_ * 30, :, 1].mean() + off], [a_[1], b_[1]], 'k-', lw=1.5)
        ax.axhline(0, color='0.6', lw=0.8)
        ax.set_aspect('equal')
        ax.set_title(f'{name}: side view every 0.5 s')
        ax.axis('off')
        fig.savefig(f'mocap/check_{name}.png', dpi=90, bbox_inches='tight')
        plt.close(fig)
    return out


if __name__ == '__main__':
    clips = sys.argv[1].split(',') if len(sys.argv) > 1 else ['idle', 'walk_fwd', 'walk_back', 'side_left', 'side_right', 'stance_cycle', 'turn', 'walk_stop']
    print('| clip | lowest sole cm | lower foot mean cm above ground | planted foot slide cm/s | joint DOF past our limits | worst (deg past) |')
    print('|---|---|---|---|---|---|')
    for c in clips:
        r = check(c)
        w = ', '.join(f'{k} {v:.0f}' for k, v in r['worst_over'])
        print(f"| {c} | {r['sole_min_cm']:.1f} | {r['sole_lower_foot_mean_cm']:.1f} | {r['stance_slide_cm_s']:.1f} | {r['limit_over_pct']:.1f}% | {w} |", flush=True)
