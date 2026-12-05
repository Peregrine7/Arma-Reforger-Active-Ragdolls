"""RUN REPORT for a tracking-teacher run (fs_teacher.py): an Obsidian page with graphs, the per-clip table and GIFs
of the latest recorded eval (the net in blue, the clip in grey). fs_teacher starts it after every eval, in its own
low-priority process; it can also be run by hand at any time.

  python teacher_report.py track_stand_unarmed            graphs + page
  python teacher_report.py track_stand_unarmed --gifs     + a GIF per clip from eval_latest.npz (<run>__<clip>__itNNNNN.gif;
                                                           older sets are removed once the new set is in place)

Outputs: <vault>/Neural Net/Runs/<run>.md, <vault>/media/runs/<run>__*.png / *.gif
"""
import csv
import json
import os
import sys
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

HERE = os.path.dirname(os.path.abspath(__file__))
VAULT = os.environ.get('ARAG_VAULT') or os.path.join(os.path.expanduser('~'), 'Documents', 'Obsidian Vault', 'Claude', 'Active Ragdoll 2026-11')
MEDIA = os.path.join(VAULT, 'media', 'runs')
PAGES = os.path.join(VAULT, 'Neural Net', 'Runs')

# palette (dataviz reference instance, light surface)
SURFACE = '#ffffff'
INK = '#191919'
INK2 = '#666666'
GRID = '#e6e6e6'
SERIES = '#257de0'           # the net
GHOST = '#9c9c9c'            # the clip
SEQ = ['#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0e3d7e']   # sequential blue 100..700

plt.rcParams.update({'font.size': 9, 'text.color': INK, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.edgecolor': GRID, 'axes.facecolor': SURFACE, 'figure.facecolor': SURFACE, 'axes.grid': True,
                     'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.titlesize': 10, 'axes.titleweight': 'bold'})


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def col(rows, k):
    out = []
    for r in rows:
        try:
            out.append(float(r[k]))
        except (KeyError, ValueError, TypeError):
            out.append(np.nan)
    return np.array(out)


def smooth(y, n=10):
    if len(y) < n:
        return y
    k = np.ones(n) / n
    ys = np.convolve(np.nan_to_num(y, nan=np.nanmean(y)), k, mode='valid')
    return np.concatenate([np.full(n - 1, np.nan), ys])


def progress_png(run, prog, path):
    it = col(prog, 'it')
    panels = [('Success (no fall, speed and turn kept)', col(prog, 'success') * 100, '%', False),
              ('Held per clip, average', col(prog, 'held_s'), 's', False),
              ('Training episode length', col(prog, 'ep_s'), 's', True),
              ('Training episodes that fell', col(prog, 'fell') * 100, '%', True),
              ('Reward per decision', col(prog, 'reward'), '', True),
              ('Exploration (action std)', col(prog, 'std'), '', False),
              ('Speed', col(prog, 'dps') / 1000, 'k decisions/s', True),
              ('GPU temperature', col(prog, 'gpu_c'), '°C', False)]
    fig, axs = plt.subplots(2, 4, figsize=(14, 5.6))
    for ax, (title, y, unit, sm) in zip(axs.flat, panels):
        ok = np.isfinite(y)
        if sm and ok.sum() > 20:
            ax.plot(it[ok], y[ok], color=SERIES, lw=1, alpha=0.25)
            ax.plot(it, smooth(y), color=SERIES, lw=2)
        else:
            ax.plot(it[ok], y[ok], color=SERIES, lw=2)
        ax.set_title(title, loc='left')
        ax.set_ylabel(unit)
        ax.set_xlabel('iteration')
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    fig.suptitle(f'{run}: training progress', x=0.01, ha='left', fontweight='bold')
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def clips_png(run, ev, path):
    its = sorted({int(float(r['it'])) for r in ev})
    clips = list(dict.fromkeys(r['clip'] for r in ev))
    M = np.full((len(clips), len(its)), np.nan)
    for r in ev:
        M[clips.index(r['clip']), its.index(int(float(r['it'])))] = min(float(r['held_s']) / max(float(r['clip_s']), 1e-6), 1.0)
    cmap = LinearSegmentedColormap.from_list('seq', SEQ)
    fig, ax = plt.subplots(figsize=(min(14, 6.5 + 0.12 * len(its)), 0.32 * len(clips) + 1.4))
    im = ax.imshow(M, aspect='auto', cmap=cmap, vmin=0, vmax=1, interpolation='nearest')
    ax.set_yticks(range(len(clips)), [c.replace('__unarmed', '') for c in clips])
    step = max(1, len(its) // 12)
    ax.set_xticks(range(0, len(its), step), [str(its[i]) for i in range(0, len(its), step)])
    ax.set_xlabel('iteration (eval)')
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01)
    cb.set_label('share of the clip held (1 = to the end)')
    cb.outline.set_visible(False)
    ax.set_title(f'{run}: share of each clip held, per eval', loc='left')
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def gif(run, npz, k, path):
    from matplotlib.animation import FuncAnimation, PillowWriter
    sim, ref, live, par = npz['sim'][:, k].astype(np.float32), npz['ref'][:, k].astype(np.float32), npz['live'][:, k], npz['par']
    name = str(npz['names'][k])
    dt = float(npz['dt'])
    n_live = int(live.sum())
    last = min(len(sim), n_live + int(0.5 / dt))
    sim, ref = sim[:last], ref[:last]
    # side view along the clip's travel (or world x when it barely moves)
    d = ref[-1, 0, [0, 2]] - ref[0, 0, [0, 2]]
    fwd = d / np.linalg.norm(d) if np.linalg.norm(d) > 0.3 else np.array([1.0, 0.0])
    side = np.array([-fwd[1], fwd[0]])
    segs = [(p, i) for i, p in enumerate(par) if p >= 0]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.8, 3.4), gridspec_kw={'width_ratios': [1.4, 1], 'wspace': 0.3})
    ttl = fig.suptitle('', fontsize=9, x=0.02, ha='left')
    lines = {}
    for ax, nm in ((a1, 'side'), (a2, 'front')):
        ax.set_aspect('equal')
        ax.set_ylim(-0.05, 1.95)
        ax.set_title(nm, loc='left', fontsize=8, fontweight='normal', color=INK2)
        ax.tick_params(labelsize=7)
        ax.axhline(0, color=INK2, lw=1)
        lines[nm] = ([ax.plot([], [], color=GHOST, lw=2, solid_capstyle='round')[0] for _ in segs],
                     [ax.plot([], [], color=SERIES, lw=2, solid_capstyle='round')[0] for _ in segs])
    fig.text(0.98, 0.02, 'blue: net   grey: clip', ha='right', fontsize=7, color=INK2)

    def h(P, axis):
        return P[:, [0, 2]] @ axis

    def draw(f):
        for nm, ax, axis in (('side', a1, fwd), ('front', a2, side)):
            cen = float(h(ref[f, :1], axis)[0])
            for (g_l, s_l), (p, i) in zip(zip(*lines[nm]), segs):
                for L, X in ((g_l, ref[f]), (s_l, sim[f])):
                    x = h(X[[p, i]], axis)
                    L.set_data(x, X[[p, i], 1])
            ax.set_xlim(cen - (1.4 if nm == 'side' else 1.0), cen + (1.4 if nm == 'side' else 1.0))
        state = 'tracking' if f < n_live else ('FELL' if n_live < len(live) and not live[-1] else 'clip over')
        ttl.set_text(f'{name.replace("__unarmed", "")}  t {f * dt:4.1f} s  {state}   (eval at iteration {int(npz["it"])})')
        return []
    anim = FuncAnimation(fig, draw, frames=range(0, last, 2))
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    anim.save(path, writer=PillowWriter(fps=15))
    plt.close(fig)


def page(run, prog, ev, gifs, started):
    last = prog[-1] if prog else {}
    its = sorted({int(float(r['it'])) for r in ev})
    latest = [r for r in ev if its and int(float(r['it'])) == its[-1]]
    hist = {}
    for r in ev:
        hist.setdefault(r['clip'], []).append(float(r['held_s']))
    hours = (time.time() - started) / 3600 if started else float('nan')
    f = lambda k, fmt: (fmt.format(float(last[k])) if last.get(k) not in (None, '') else '-')
    L = ['---', 'cssclasses:', '  - full-width', '---', f'Date: {time.strftime("%Y-%m-%d")}', f'Title: {run}',
         'Tags: #active-ragdoll #training #run', '', f'# Run: {run}', '',
         f'Back to [[Training Plan]] · written by `teacher_report.py` after every eval; refresh the page to update.', '',
         '| iteration | decisions | running | success | held (avg) | speed | GPU | updated |', '|---|---|---|---|---|---|---|---|',
         f'| {f("it", "{:.0f}")} | {f("decisions", "{:,.0f}")} | {hours:.1f} h | {f("success", "{:.0%}")} | {f("held_s", "{:.1f} s")} | '
         f'{f("dps", "{:,.0f}/s")} | {f("gpu_c", "{:.0f} °C")} | {time.strftime("%H:%M")} |', '',
         '## Progress', f'![[{run}__progress.png]]', '', '## Clips', f'![[{run}__clips.png]]', '']
    if latest:
        L += [f'Latest eval (iteration {its[-1]}). Each clip is taken over at its first frame and at 3 random '
              'points (the same every eval), at friction 0.6 and 1.0, deterministic. Held and of: average seconds '
              'from take-over to a fall or the clip end. Speed: his average speed vs the clip\'s. Success: share of '
              'those 8 runs with no fall, speed within 15 % and turn rate within 20 % of the clip\'s.', '',
              '| clip | held | of | speed (m/s) | success | last 5 evals (held s) |', '|---|---|---|---|---|---|']
        for r in latest:
            h5 = ' → '.join(f'{v:.1f}' for v in hist[r['clip']][-5:])
            sp = f'{float(r["speed"]):.1f} / {float(r["clip_speed"]):.1f}' if r.get('speed') not in (None, '') else '-'
            L.append(f'| {r["clip"].replace("__unarmed", "")} | {float(r["held_s"]):.1f} s | {float(r["clip_s"]):.1f} s | {sp} | '
                     f'{"✅" if float(r["success"]) >= 0.99 else f"{float(r['success']):.0%}"} | {h5} |')
        L.append('')
    if gifs:
        it = gifs['it']
        L += [f'## Eval GIFs (iteration {it})', 'Blue: the net. Grey: the clip. Each from the clip\'s first frame at '
              'friction 1; the GIF stops 0.5 s after a fall. Drawn every `--gif_every` iterations (about a minute to draw).', '']
        for n in gifs['names']:
            fn = f'{run}__{n}__it{it:05d}.gif'
            if os.path.exists(os.path.join(MEDIA, fn)):
                L += [f'### {n.replace("__unarmed", "")}', f'![[{fn}]]', '']
    os.makedirs(PAGES, exist_ok=True)
    out = os.path.join(PAGES, f'{run}.md')
    tmpf = f'{out}.{os.getpid()}.tmp'
    open(tmpf, 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    for _ in range(10):                   # the GIF process and the graphs process both write the page
        try:
            os.replace(tmpf, out)
            break
        except PermissionError:
            time.sleep(0.3)


def main():
    run = sys.argv[1].rstrip('/\\')
    rdir = run if os.path.isabs(run) else os.path.join(HERE, run)
    run = os.path.basename(rdir)
    os.makedirs(MEDIA, exist_ok=True)
    prog = read_csv(os.path.join(rdir, 'progress.csv'))
    ev = read_csv(os.path.join(rdir, 'eval.csv'))
    if prog:
        progress_png(run, prog, os.path.join(MEDIA, f'{run}__progress.png'))
    if ev:
        clips_png(run, ev, os.path.join(MEDIA, f'{run}__clips.png'))
    npz_path = os.path.join(rdir, 'eval_latest.npz')
    if '--gifs' in sys.argv and os.path.exists(npz_path):
        with np.load(npz_path) as z:          # copy out and close: the trainer swaps this file
            npz = {k: z[k] for k in z.files}
        it = int(npz['it'])
        # drawn off to the side, then swapped in all together: the page never shows a half-written or mixed set,
        # and the iteration in the name makes Obsidian load the new GIF instead of a cached one
        tmp = os.path.join(rdir, 'gifs_tmp')
        os.makedirs(tmp, exist_ok=True)
        names = [str(n) for n in npz['names']]
        for k, n in enumerate(names):
            gif(run, npz, k, os.path.join(tmp, f'{run}__{n}__it{it:05d}.gif'))
        for n in names:
            os.replace(os.path.join(tmp, f'{run}__{n}__it{it:05d}.gif'), os.path.join(MEDIA, f'{run}__{n}__it{it:05d}.gif'))
        json.dump(dict(it=it, names=names), open(os.path.join(rdir, 'gifs.json'), 'w'))
        # older sets go, but the one before this stays: a page written a moment ago by the graphs process may
        # still link to it until its next update
        import re
        sets = sorted({int(m.group(1)) for fn in os.listdir(MEDIA)
                       if fn.startswith(run + '__') and (m := re.search(r'__it(\d{5})\.gif$', fn))})
        keep_its = set(sets[-2:]) | {it}
        for fn in os.listdir(MEDIA):
            m = re.search(r'__it(\d{5})\.gif$', fn)
            if fn.startswith(run + '__') and fn.endswith('.gif') and not (m and int(m.group(1)) in keep_its):
                try:
                    os.remove(os.path.join(MEDIA, fn))
                except OSError:
                    pass
        print(time.strftime('%H:%M:%S'), f'GIFs of iteration {it} written', flush=True)
        prog = read_csv(os.path.join(rdir, 'progress.csv'))
        ev = read_csv(os.path.join(rdir, 'eval.csv'))
    gj = os.path.join(rdir, 'gifs.json')
    gifs = json.load(open(gj)) if os.path.exists(gj) else None
    meta = os.path.join(rdir, 'meta.json')
    started = os.path.getmtime(meta) if os.path.exists(meta) else None
    page(run, prog, ev, gifs, started)
    print(time.strftime('%H:%M:%S'), 'report written', flush=True)


if __name__ == '__main__':
    main()
