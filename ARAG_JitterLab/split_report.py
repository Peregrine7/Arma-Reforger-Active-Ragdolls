"""SPLIT REPORT (fs_split.py): the vault page Neural Net/Runs/<run>.md with its graphs, rebuilt after every eval.

  python split_report.py <run folder>

Graphs (media/runs/<run>__*.png):
  ownership  clip x iteration: which net owns each clip (colour = net, grey = not yet owned), x = handed to the rest,
             + = came back (held without training on it), dot = held at that eval (vs the teacher)
  progress   the net training now: share of its pool held, and its pool size, over iterations (one panel each)
  clips      the latest eval per clip vs the teacher: time up (share of the teacher's) and success
"""
import json
import run_names as RN
import os
import sys
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D

import teacher_report as TR

INK, INK2, GRID, CAT = TR.INK, TR.INK2, TR.GRID, TR.CAT
UNOWNED = '#d9d9d9'


def short(c):
    return c.replace('__unarmed', '')


def style(ax):
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def owners_at(state, ev):
    """clip -> net id owning it at this eval (0 = not owned yet / in the current net's rest)"""
    o = {c: 0 for c in state['clips']}
    for n in state['nets']:
        if n['id'] < ev['net'] and n.get('end_it') is not None:
            for c in n['pool']:
                o[c] = n['id']
    cur = next((n for n in state['nets'] if n['id'] == ev['net']), None)
    pool = cur['pool'] if cur is not None and cur.get('end_it') == ev['it'] else ev['pool']    # its last eval: what it kept
    for c in pool:
        o[c] = ev['net']
    return o


def fig_ownership(state, run, path):
    clips, evs = state['clips'], state['evals']
    M = np.array([[owners_at(state, e)[c] for e in evs] for c in clips], float)
    nn_ = max([n['id'] for n in state['nets']] + [1])
    cmap = ListedColormap([UNOWNED] + CAT[:nn_])
    its = [e['it'] for e in evs]
    fig, ax = plt.subplots(figsize=(11, 0.28 * len(clips) + 1.6))
    ax.imshow(M, aspect='auto', cmap=cmap, vmin=-0.5, vmax=nn_ + 0.5, interpolation='nearest')
    ax.grid(False)
    for j, e in enumerate(evs):
        for i, c in enumerate(clips):
            if e['held'].get(c):
                ax.plot(j, i, 'o', ms=2.2, color='white', mec='none')
    for n in state['nets']:
        for d in n['drops']:
            if d[0] in its:
                ax.plot(its.index(d[0]), clips.index(d[1]), 'x', ms=7, mew=2, color=INK)
        for su in n.get('sur', []):
            if su['it'] in its:
                ax.plot(its.index(su['it']), clips.index(su['clip']), '>', ms=6, color=INK)
        for ad in n.get('adds', []):
            if ad[0] in its:
                ax.plot(its.index(ad[0]), clips.index(ad[1]), '+', ms=8, mew=2, color=INK)
    ax.set_yticks(range(len(clips)))
    ax.set_yticklabels([short(c) for c in clips], fontsize=8)
    step = max(1, len(its) // 12)
    ax.set_xticks(range(0, len(its), step))
    ax.set_xticklabels([its[k] for k in range(0, len(its), step)])
    ax.set_xlabel('iteration')
    hand = [Line2D([], [], marker='s', ls='', ms=9, color=CAT[k], label=f'net {k + 1}') for k in range(nn_)]
    hand += [Line2D([], [], marker='s', ls='', ms=9, color=UNOWNED, label='not owned yet'),
             Line2D([], [], marker='o', ls='', ms=4, color='white', mec=INK2, label='held (vs teacher)'),
             Line2D([], [], marker='x', ls='', ms=7, mew=2, color=INK, label='handed to the rest'),
             Line2D([], [], marker='>', ls='', ms=6, color=INK, label='given up to surpass'),
             Line2D([], [], marker='+', ls='', ms=8, mew=2, color=INK, label='came back')]
    ax.legend(handles=hand, fontsize=7, frameon=False, ncol=len(hand), loc='upper left', bbox_to_anchor=(0, -0.06 - 0.6 / len(clips)))
    ax.set_title('Which net owns each clip over training', loc='left', fontweight='bold')
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def fig_progress(state, run, path):
    fig, (a1, a3, a2) = plt.subplots(3, 1, figsize=(11, 7.8), sharex=True)
    tsc = state['teacher_scores']
    for n in state['nets']:
        evs = [e for e in state['evals'] if e['net'] == n['id']]
        if not evs:
            continue
        x = [e['it'] for e in evs]
        frac = [sum(e['held'][c] for c in e['pool']) / max(len(e['pool']), 1) for e in evs]
        size = [len(e.get('pool_after', e['pool'])) for e in evs]
        col = CAT[(n['id'] - 1) % len(CAT)]
        a1.plot(x, frac, color=col, lw=2, label=f'net {n["id"]}')
        a2.step(x, size, where='post', color=col, lw=2, label=f'net {n["id"]}')
        # mean success over the clips it trains on now, against the teacher's on the same clips
        a3.plot(x, [np.mean([e['scores'][c][0] for c in e['pool']]) if e['pool'] else np.nan for e in evs], color=col, lw=2,
                label=f'net {n["id"]}')
        a3.plot(x, [np.mean([tsc[c][0] for c in e['pool']]) if e['pool'] else np.nan for e in evs], color=col, lw=1.2, ls='--',
                label=f'teacher on net {n["id"]} clips')
        if n.get('sur_start') is not None:
            for ax in (a1, a3, a2):
                ax.axvline(n['sur_start'], color=col, lw=1, alpha=0.6)
            a3.text(n['sur_start'], 0.02, ' surpass', color=INK2, fontsize=8)
        for su in n.get('sur', []):
            a3.axvline(su['it'], color=col, lw=0.8, ls=':', alpha=0.7)
            if su.get('after') is not None:
                a3.annotate(f'{su["before"]:+.2f}→{su["after"]:+.2f}', (su['it'], 1.0), fontsize=7, color=INK2,
                            rotation=90, va='top', ha='right')
        for d in n['drops']:
            a1.axvline(d[0], color=col, lw=0.8, ls=':', alpha=0.7)
    a1.axhline(1.0, color=INK2, lw=1, ls='--')
    a1.set_ylim(0, 1.05)
    a1.set_ylabel('share of its clips held')
    a1.set_title('Each net: how much of its own pool it holds (dotted: a clip handed on; done at 1.0)', loc='left', fontweight='bold')
    a3.set_ylim(0, 1.05)
    a3.set_ylabel('mean success')
    a3.set_title('Mean success on its clips vs the teacher (dashed); surpass give-ups labelled slope before→after /100 it', loc='left')
    a3.legend(fontsize=7, frameon=False, ncol=2, loc='lower right')
    a2.set_ylabel('clips in its pool')
    a2.set_xlabel('iteration')
    a2.set_title('Pool size', loc='left')
    for ax in (a1, a2, a3):
        style(ax)
    a1.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def fig_clips(state, run, path):
    ev = state['evals'][-1]
    tsc = state['teacher_scores']
    own = owners_at(state, ev)
    clips = state['clips']
    y = np.arange(len(clips))
    up = [ev['scores'][c][1] / max(tsc[c][1], 1e-6) for c in clips]
    col = [CAT[(own[c] - 1) % len(CAT)] if own[c] else UNOWNED for c in clips]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 0.28 * len(clips) + 1.4), sharey=True)
    a1.barh(y, up, color=col, height=0.7)
    a1.axvline(state['keep'], color=INK, lw=1, ls='--')
    a1.set_xlim(0, 1.1)
    a1.set_xlabel("time up, share of the teacher's")
    a1.set_title(f'Latest eval (iteration {ev["it"]}): staying up', loc='left', fontweight='bold')
    s = [ev['scores'][c][0] for c in clips]
    t = [tsc[c][0] for c in clips]
    a2.barh(y, s, color=col, height=0.7, label='student')
    a2.plot(t, y, '|', ms=12, mew=2.5, color=INK, label='teacher')
    a2.set_xlim(0, 1.05)
    a2.set_xlabel('success (speed + turn kept, no fall)')
    a2.set_title('Success vs the teacher', loc='left')
    a2.legend(fontsize=8, frameon=False, loc='lower right')
    a1.set_yticks(y)
    a1.set_yticklabels([short(c) for c in clips], fontsize=8)
    a1.invert_yaxis()
    for ax in (a1, a2):
        style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main(rdir):
    rdir = rdir if os.path.isabs(rdir) else os.path.join(TR.HERE, rdir)
    run = os.path.basename(rdir.rstrip('/\\'))
    state = json.load(open(os.path.join(rdir, 'split.json')))
    os.makedirs(TR.MEDIA, exist_ok=True)
    imgs = []
    if state['evals']:
        for nm, fn in (('ownership', fig_ownership), ('progress', fig_progress), ('clips', fig_clips)):
            fn(state, run, os.path.join(TR.MEDIA, f'{run}__{nm}.png'))
            imgs.append(f'{run}__{nm}.png')
    tsc = state['teacher_scores']
    L = ['---', 'cssclasses:', '  - full-width', '---', f'Date: {time.strftime("%Y-%m-%d")}', f'Title: {run}',
         'Tags: #active-ragdoll #training #run', '', f'# Split: {run}', '',
         f'Back to [[Training Plan]] · `fs_split.py` · {RN.teacher_link(state)} · '
         f'nets of {"-".join(map(str, state["hid"]))} · updated {time.strftime("%Y-%m-%d %H:%M")}', '',
         f'Each small net takes as many clips as it can **hold**: up ≥ {state["keep"]:.0%} of the teacher\'s time and success '
         f'at most {state["slack"]:.3g} below the teacher\'s. The worst clip it does not hold goes to the rest every '
         f'{state["drop_every"]} iterations (first after {state["settle"]}); a rest clip it holds anyway comes back. '
         'Once it holds its whole pool it tries to **surpass** the teacher: it gives up the clip it is furthest behind on every '
         f'{state.get("surpass", {}).get("every", "-")} iterations while the slope of its mean success (before vs after, same clips) '
         f'still pays, down to {state.get("surpass", {}).get("floor", 0.25):.0%} of its clips at most. '
         'The next net starts from its weights on the rest. In game a selector picks ONE net per decision.', '']
    L += ['## Nets', '', '| net | clips | iterations | status |', '|---|---|---|---|']
    for n in state['nets']:
        its = (n.get('end_it') or state['it']) - n['start_it']
        stt = 'done' if n.get('done') else ('surpassing' if n.get('phase') == 'surpass' else 'training')
        L.append(f'| {n["id"]} | {len(n["pool"])}: {", ".join(short(c) for c in n["pool"])} | {its} | {stt} |')
    if state.get('weak'):
        L.append(f'| - | below the teacher (kept by the last net): {", ".join(short(c) for c in state["weak"])} | | |')
    if state.get('unheld'):
        L.append(f'| - | not held by any: {", ".join(short(c) for c in state["unheld"])} | | |')
    L.append('')
    if imgs:
        L += ['## Ownership', '', f'![[{imgs[0]}]]', '', '## Progress', '', f'![[{imgs[1]}]]', '', '## Clips now', '', f'![[{imgs[2]}]]', '']
        ev = state['evals'][-1]
        own = owners_at(state, ev)
        L += ['| clip | net | up (s) student / teacher | success student / teacher | held |', '|---|---|---|---|---|']
        for c in state['clips']:
            s_, t_ = ev['scores'][c], tsc[c]
            L.append(f'| {short(c)} | {own[c] or "-"} | {s_[1]:.1f} / {t_[1]:.1f} | {s_[0]:.0%} / {t_[0]:.0%} | {"✅" if ev["held"][c] else ""} |')
        L.append('')
    L += ['## Events', '']
    for e in state['evals']:
        if e.get('note'):
            L.append(f'- it {e["it"]} (net {e["net"]}): {e["note"]}')
    open(os.path.join(TR.PAGES, f'{run}.md'), 'w', encoding='utf8').write('\n'.join(L) + '\n')
    print('page', run)


if __name__ == '__main__':
    main(sys.argv[1])
