"""Watch an AMP checkpoint: run the net on a goal and save an animated stick figure (side + top view) as a GIF.
  python amp_view.py amp/latest.pt walk        (goals: stand, walk, back, side, fast, tour)
"""
import os
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
import sys
import numpy as np
import fs_amp as fa
import fs_track as ft

GOALS = {'stand': [(0, (0, 0))], 'walk': [(0, (0, 1.5))], 'back': [(0, (0, -1.5))], 'side': [(0, (1.0, 0))],
         'tour': [(0, (0, 0)), (2, (0, 1.5)), (5, (1.0, 0)), (7, (0, -1.5)), (9, (0, 0))]}


def run(path, goal='walk', seconds=10.0, out=None, clip=None):
    import torch
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    ck = torch.load(path, map_location='cpu', weights_only=False)
    sdict = ck['actor']
    keys = sorted({k.split('.')[0] for k in sdict.keys()}, key=int)
    layers = [(sdict[f'{k}.weight'].numpy().T.astype(np.float32), sdict[f'{k}.bias'].numpy().astype(np.float32)) for k in keys]
    mu, sd = ck['mu'], np.sqrt(ck['var']) + 1e-3
    env = fa.AmpEnv([clip or 'idle'], 5)
    env.reset()
    if clip:
        # start INSIDE the clip, at its speed, with its own goal (as training does)
        fa.WALK = True
        env.f = env.clips[0].n // 2
        env.set_state(env.f)
        env.goal_w = env.clips[0].vgoal[env.f].copy() if hasattr(env.clips[0], 'vgoal') else np.zeros(2)
        plan = [(0, None)]
    else:
        env.f = 0
        env.set_state(0)
        plan = GOALS[goal]
        env.set_goal_heading(*plan[0][1])
    env.goal_t = 1e9
    o = env.obs()
    frames = []
    fell = None
    L = env.c.links
    for n in range(int(seconds * 60)):
        t = n / 60
        for (t0, g) in plan:
            if g is not None and abs(t - t0) < 1e-9:
                env.set_goal_heading(*g)
        z = np.clip((o - mu) / sd, -5, 5).astype(np.float32)
        o, r, dead, trunc, info = env.step(ft.mlp_np(z, layers).astype(np.float64))
        if n % 3 == 0:
            frames.append(([(env.P[i].copy(), env.P[l.parent].copy()) for i, l in enumerate(L) if l.parent >= 0], env.goal_heading() * fa.V_MAX, t))
        if dead:
            fell = t
            break
    out = out or f'amp/view_{clip or goal}.gif'
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4.5))

    def draw(k):
        segs, g, t = frames[k]
        c = segs[0][1]
        for ax in (ax1, ax2):
            ax.clear()
        for a_, b_ in segs:
            ax1.plot([a_[2], b_[2]], [a_[1], b_[1]], 'k-', lw=2)
            ax2.plot([a_[0], b_[0]], [a_[2], b_[2]], 'k-', lw=1.5)
        ax1.axhline(0, color='0.6')
        ax1.set_xlim(c[2] - 1.2, c[2] + 1.2)
        ax1.set_ylim(-0.05, 2.0)
        ax1.set_aspect('equal')
        ax1.set_title(f'side  t {t:.1f} s  goal (right, fwd) {g[0]:.1f}, {g[1]:.1f} m/s')
        ax2.set_xlim(-4, 4)
        ax2.set_ylim(-4, 8)
        ax2.set_aspect('equal')
        ax2.set_title('top (whole run)')
    anim = FuncAnimation(fig, draw, frames=len(frames))
    anim.save(out, writer=PillowWriter(fps=20))
    plt.close(fig)
    return out, fell


if __name__ == '__main__':
    path = sys.argv[1] if len(sys.argv) > 1 else 'amp/latest.pt'
    goal = sys.argv[2] if len(sys.argv) > 2 else 'walk'
    clip = sys.argv[3] if len(sys.argv) > 3 else None
    out, fell = run(path, goal, clip=clip)
    print(out, 'fell at %.1f s' % fell if fell is not None else 'stayed up')
