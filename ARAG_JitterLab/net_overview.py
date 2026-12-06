"""NET OVERVIEW for the run pages: what each input is (in order, grouped and coloured) and the network's layers.

The layouts here mirror fs_teacher.TrackEnv.obs and fs_student.StudentEnv.obs (and the game's ARAG_FsStudentPolicy)
in order; inputs_of() checks the sizes add up to the net's n_obs.

  python net_overview.py <run folder>          writes the PNG + prints the markdown
"""
import os
import sys

# groups: colour (validated categorical slots 1-4, light mode), what they are
GROUPS = {
    'body': ('#257de0', 'his own body'),
    'command': ('#f47230', 'the command (what the game asks)'),
    'clip': ('#00b894', 'the clip cue (teacher only: the game has no clip)'),
    'memory': ('#f2a600', 'his last action'),
}


def teacher_layout(nb, nh, n_act, n_links, look_s):
    j = 3 * nb + nh
    return [
        ('body', 'pelvis height', 1, 'above the ground'),
        ('body', 'pelvis up axis', 3, 'character frame'),
        ('body', 'pelvis forward axis', 3, 'character frame'),
        ('body', 'pelvis velocity', 3, 'character frame'),
        ('body', 'pelvis spin', 3, 'character frame'),
        ('body', 'joint angles', j, f'{nb} ball joints as log-quaternions (3 each) + {nh} hinges'),
        ('body', 'joint speeds x 0.1', j, 'same order'),
        ('clip', 'clip pose, next decision', j, 'the clip\'s joint angles: what the residual actions are around'),
        ('clip', f'clip pose, {look_s:.2f} s ahead', j, 'look-ahead'),
        ('clip', 'clip pelvis height', 1, ''),
        ('clip', 'clip pelvis up axis', 3, ''),
        ('clip', 'clip pelvis velocity', 3, ''),
        ('command', 'velocity command, now', 3, 'character frame; + the correction toward the commanded position (function stages), capped'),
        ('command', f'velocity command, {look_s:.2f} s ahead', 3, 'same, from the clip ahead'),
        ('command', 'turn rate command, now', 1, 'rad/s (+ steady-radius turn)'),
        ('command', f'turn rate command, {look_s:.2f} s ahead', 1, ''),
        ('body', 'body velocity', 3, 'centre of mass over the last decision, character frame'),
        ('body', 'facing turn rate', 1, 'over the last decision'),
        ('clip', 'body shape vs the clip\'s', 3 * n_links, f'{n_links} parts, each relative to the pelvis'),
        ('command', 'facing vs the character', 2, 'sin, cos'),
        ('clip', 'clip facing vs the character', 2, 'sin, cos'),
        ('body', 'foot loads', 2, 'per foot, / his weight, 0..2'),
        ('memory', 'last action', n_act, 'residuals + stiffness groups'),
    ]


def student_layout(nb, nh, n_act, stance):
    j = 3 * nb + nh
    L = [
        ('body', 'pelvis height', 1, 'above the ground under it'),
        ('body', 'pelvis up axis', 3, 'character frame'),
        ('body', 'pelvis forward axis', 3, 'character frame'),
        ('body', 'pelvis velocity', 3, 'character frame'),
        ('body', 'pelvis spin', 3, 'character frame'),
        ('body', 'joint angles', j, f'{nb} ball joints as log-quaternions (3 each) + {nh} hinges'),
        ('body', 'joint speeds x 0.1', j, 'same order'),
        ('command', 'velocity command', 3, 'character frame; + the correction toward the commanded position, capped (nets with vcorr)'),
        ('command', 'turn rate command', 1, 'rad/s'),
    ]
    if stance:
        L.append(('command', 'stance', 1, '1 crouched, 0 standing'))
    L += [
        ('body', 'body velocity', 3, 'centre of mass over the last decision, character frame'),
        ('body', 'facing turn rate', 1, 'over the last decision'),
        ('command', 'facing vs the character', 2, 'sin, cos'),
        ('body', 'foot loads', 2, 'per foot, / his weight, 0..2'),
        ('memory', 'last action', n_act, 'absolute joint targets + stiffness groups'),
    ]
    return L


def inputs_of(meta):
    """(kind, layout, networks) from a run's meta.json; networks = [(name, [sizes], act)]"""
    nb, nh, n_act, n_obs = len(meta['balls']), len(meta['hinges']), meta['n_act'], meta['n_obs']
    if meta.get('teacher'):              # a student
        kind = 'student'
        L = student_layout(nb, nh, n_act, meta.get('inputs') != 'command_only_v1')
        hid = list(meta.get('hid', [512, 512, 256]))
        ne = meta.get('experts', 1)
        if ne > 1:
            nets = [('gate', [n_obs, 64, ne], 'softmax, top 2 blended')] + \
                   [(f'expert {k + 1}', [n_obs] + hid + [n_act], '') for k in range(ne)]
        else:
            nets = [('policy', [n_obs] + hid + [n_act], '')]
    else:
        kind = 'teacher'
        rest = sum(x[2] for x in teacher_layout(nb, nh, n_act, 0, 0.0))
        nl = (n_obs - rest) // 3
        L = teacher_layout(nb, nh, n_act, nl, meta.get('look', 10) / 60.0)
        hid = list(meta.get('hid', [512, 512, 256]))
        nets = [('actor (the policy)', [n_obs] + hid + [n_act], 'Gaussian, learned std'),
                ('critic (training only)', [n_obs] + hid + [1], 'value')]
    tot = sum(x[2] for x in L)
    assert tot == n_obs, f'{kind} layout {tot} != n_obs {n_obs}'
    return kind, L, nets


def macs(sizes):
    return sum(a * b for a, b in zip(sizes[:-1], sizes[1:]))


def params(sizes):
    return sum(a * b + b for a, b in zip(sizes[:-1], sizes[1:]))


def png(meta, path, title=''):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, FancyBboxPatch
    kind, L, nets = inputs_of(meta)
    n_obs = meta['n_obs']
    TXT, TXT2, GRID = '#191919', '#666666', '#d9d9d9'
    rows = len(L)
    fig = plt.figure(figsize=(15, 1.6 + 0.30 * rows + 1.0))
    gs = fig.add_gridspec(2, 2, width_ratios=[2.1, 1], height_ratios=[0.9, rows * 0.30 + 0.6], hspace=0.25, wspace=0.08)
    # 1. the input vector to scale, one strip
    ax = fig.add_subplot(gs[0, :])
    x = 0
    for g, name, n, _ in L:
        ax.add_patch(Rectangle((x, 0), n, 1, facecolor=GROUPS[g][0], edgecolor='white', linewidth=1.0))
        if n / n_obs > 0.035:
            ax.text(x + n / 2, 0.5, f'{name}\n{n}', ha='center', va='center', fontsize=7.5, color='white', fontweight='bold')
        x += n
    ax.set_xlim(0, n_obs)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.set_xticks([0, n_obs])
    ax.tick_params(colors=TXT2, labelsize=8)
    for s in ax.spines.values():
        s.set_visible(False)
    hdr = f'{kind.upper()} INPUTS: {n_obs} numbers, in order (to scale)'
    ax.set_title((title + ' - ' if title else '') + hdr, loc='left', fontsize=11, color=TXT)
    # legend: group totals
    tots = {}
    for g, _, n, _ in L:
        tots[g] = tots.get(g, 0) + n
    hs = [Rectangle((0, 0), 1, 1, facecolor=GROUPS[g][0]) for g in GROUPS if g in tots]
    ax.legend(hs, [f'{GROUPS[g][1]}: {tots[g]}' for g in GROUPS if g in tots], loc='upper center',
              bbox_to_anchor=(0.5, -0.35), ncol=4, frameon=False, fontsize=8.5, labelcolor=TXT)
    # 2. the blocks as rows
    ax = fig.add_subplot(gs[1, 0])
    mx = max(n for _, _, n, _ in L)
    i0 = 0
    for r, (g, name, n, note) in enumerate(L):
        y = rows - 1 - r
        bw = 0.22 * max(n / mx, 0.02)        # name | bar (to scale) + size | notes: three columns, no overlap
        ax.text(0.06, y + 0.5, f'{i0}-{i0 + n - 1}' if n > 1 else f'{i0}', ha='right', va='center', fontsize=7.5, color=TXT2)
        ax.text(0.08, y + 0.5, name, ha='left', va='center', fontsize=8.5, color=TXT)
        ax.add_patch(Rectangle((0.54, y + 0.18), bw, 0.64, facecolor=GROUPS[g][0], edgecolor='none'))
        ax.text(0.54 + bw + 0.008, y + 0.5, str(n), ha='left', va='center', fontsize=8, color=TXT)
        if note:
            ax.text(0.81, y + 0.5, note, ha='left', va='center', fontsize=7.5, color=TXT2)
        i0 += n
    ax.set_xlim(0, 1.72)
    ax.set_ylim(-0.2, rows)
    ax.axis('off')
    # 3. the network(s)
    ax = fig.add_subplot(gs[1, 1])
    ax.axis('off')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    shown = nets if len(nets) <= 3 else nets[:2]
    colw = 1.0 / len(shown)
    wmax = max(max(s) for _, s, _ in shown)
    for c, (nm, sizes, note) in enumerate(shown):
        cx = colw * (c + 0.5)
        nL = len(sizes)
        for k, s in enumerate(sizes):
            y = 0.86 - k * (0.72 / max(nL - 1, 1))
            w = colw * (0.25 + 0.55 * (s / wmax) ** 0.5)
            first, last = k == 0, k == nL - 1
            fc = '#efefef' if first else ('#ffffff' if last else '#dce8f8')
            ax.add_patch(FancyBboxPatch((cx - w / 2, y - 0.025), w, 0.05, boxstyle='round,pad=0.004,rounding_size=0.01',
                                        facecolor=fc, edgecolor='#9c9c9c', linewidth=0.8))
            lab = f'{s} inputs' if first else (f'{s} output' + ('s' if s > 1 else '') if last else f'{s} ELU')
            ax.text(cx, y, lab, ha='center', va='center', fontsize=8.5, color=TXT)
            if not first:
                ax.annotate('', xy=(cx, y + 0.027), xytext=(cx, y + 0.72 / max(nL - 1, 1) - 0.027),
                            arrowprops=dict(arrowstyle='->', color='#9c9c9c', lw=0.8))
        ax.text(cx, 0.97, nm, ha='center', va='center', fontsize=9.5, color=TXT, fontweight='bold')
        ax.text(cx, 0.05, f'{params(sizes):,} weights\n{macs(sizes):,} multiply-adds / decision' + (f'\n{note}' if note else ''),
                ha='center', va='center', fontsize=7.5, color=TXT2)
    if len(nets) > len(shown):
        ax.text(0.5, -0.04, f'+ {len(nets) - len(shown)} more experts like the last', ha='center', fontsize=7.5, color=TXT2)
    fig.savefig(path, dpi=105, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def markdown(meta, img):
    """the page section: the figure + the same as a table (the colours are never the only label)"""
    kind, L, nets = inputs_of(meta)
    out = ['## Inputs and network', f'![[{img}]]', '']
    if kind == 'teacher':
        out.append('The teacher sees the clip (its pose now and ahead, its pelvis, its body shape and facing) on top of '
                   'what the game has; it outputs **residuals** around the clip\'s next pose + stiffness. The game '
                   'cannot run it: a student learns to do the same from the command alone.')
    else:
        out.append('The student sees only what the game has: no clip. It outputs **absolute** joint targets + '
                   'stiffness groups, and runs in game (`ARAG_FsStudentPolicy`) with the same inputs in the same order.')
    out += ['', '| # | group | input | size | notes |', '|---|---|---|---|---|']
    i0 = 0
    for g, name, n, note in L:
        out.append(f'| {i0}{"-" + str(i0 + n - 1) if n > 1 else ""} | {g} | {name} | {n} | {note} |')
        i0 += n
    out += ['', '| network | layers | weights | multiply-adds / decision |', '|---|---|---|---|']
    for nm, sizes, note in nets:
        out.append(f'| {nm} | {" → ".join(str(s) for s in sizes)} (hidden ELU, output linear{", " + note if note else ""}) '
                   f'| {params(sizes):,} | {macs(sizes):,} |')
    out.append('')
    return out


if __name__ == '__main__':
    import json
    rdir = sys.argv[1]
    m = json.load(open(os.path.join(rdir, 'meta.json'), encoding='utf8'))
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(rdir, 'net_overview.png')
    png(m, out, os.path.basename(os.path.normpath(rdir)))
    print('\n'.join(markdown(m, os.path.basename(out))))
