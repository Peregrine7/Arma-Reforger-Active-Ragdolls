"""MOCAP LIBRARY: every recorded clip (mocap/<clip>.csv, recorded from the game) measured and drawn.

Per clip: length, what it is (motion, stance, held weapon + kg), how it moves (speed forward / sideways in his own
heading frame, peak speed, turning), pelvis height, and how far its joints go PAST the anatomical ranges
(fs_joints) - a clip that does cannot be tracked on the new body. A stick-figure GIF of each (side, front, top).

  python mocap_library.py                 everything: mocap_library.json + GIFs + the vault page
  python mocap_library.py --no-gif        the numbers and the page only
  python mocap_library.py walk_fwd idle   just these clips (GIFs + numbers; the page is rewritten with all known)

Outputs: ARAG_JitterLab/mocap_library.json, <vault>/media/mocap/<clip>.gif, <vault>/Neural Net/Mocap Library.md
"""
import json
import os
import sys
import time
import numpy as np

import clip_sets as cs
import fs_joints as fj
import fs_track as ft

HERE = os.path.dirname(os.path.abspath(__file__))
VAULT = os.environ.get('ARAG_VAULT') or os.path.join(os.path.expanduser('~'), 'Documents', 'Obsidian Vault', 'Claude', 'Active Ragdoll 2026-11')
GIF_DIR = os.path.join(VAULT, 'media', 'mocap')
PAGE = os.path.join(VAULT, 'Neural Net', 'Mocap Library.md')
OUT = os.path.join(HERE, 'mocap_library.json')
WEAPONS = {0: 'nothing', 1: 'pistol', 2: 'rifle'}
H = 1 / 60
STEP = 3          # GIF: every 3rd frame (20 fps)


def clip_names():
    return sorted(f[:-4] for f in os.listdir(os.path.join(HERE, 'mocap')) if f.endswith('.csv'))


def weapon(name):
    f = os.path.join(HERE, 'mocap', name + '_weapon.txt')
    if os.path.exists(f):
        p = open(f).read().split()
        return int(p[1]), float(p[3])
    if name.endswith('__pistol'):
        return 1, 1.128
    return 0, 0.0      # the older clips: the US AMG soldier held nothing


def measure(name):
    c = ft.Clip(name)
    n = c.n
    joints = fj.compute(c.links)
    # velocity in his own FACING frame (right, forward) - his facing from the feet / hips at rest (fs_joints),
    # carried by the pelvis (its own z axis is NOT his facing on this model), smoothed over 0.25 s
    # (the CHEST: the game turns his hips toward a sidestep while he keeps facing / aiming ahead)
    right0, up0, fwd0 = fj.body_frame(c.links)
    ich = [l.name for l in c.links].index('chest')
    f_loc = np.asarray(c.links[ich].rest_R, float).T @ fwd0
    vr = np.zeros(n)
    vf = np.zeros(n)
    yaw = np.zeros(n)
    for k in range(n):
        if c.ghost_yaw is not None:
            # the CHARACTER's forward (the game's soldier entity, recorder API 13)
            F = np.array([np.sin(c.ghost_yaw[k]), 0.0, np.cos(c.ghost_yaw[k])])
        else:
            Rk, Pk = c.fk(k)
            F = Rk[ich] @ f_loc
        F[1] = 0
        F /= max(np.linalg.norm(F), 1e-9)
        Rt = np.array([F[2], 0.0, -F[0]])
        v = c.root_v[k]
        vr[k], vf[k] = v @ Rt, v @ F
        yaw[k] = np.degrees(np.arctan2(F[0], F[2]))
    win = max(1, int(0.25 / H))
    ker = np.ones(win) / win
    vr_s = np.convolve(vr, ker, mode='same')
    vf_s = np.convolve(vf, ker, mode='same')
    hs = np.hypot(vr_s, vf_s)
    mid = slice(n // 4, max(n // 4 + 1, 3 * n // 4))
    dyaw = np.degrees(np.unwrap(np.radians(yaw)))
    # joints past their anatomical range (deg), worst per joint
    past = {}
    for i, l in enumerate(c.links):
        j = joints[i]
        if j is None:
            continue
        worst = 0.0
        for k in range(0, n, 2):
            if j.kind == 'ball':
                f, a, t = fj.ball_angles(c.jq[i][k], j)
                fmin, fmax, amin, amax, tmin, tmax = j.rng
                F = fmax if f > 0 else -fmin
                A = amax if a > 0 else -amin
                r = np.hypot(f / max(F, 1e-3), a / max(A, 1e-3))
                sw = np.hypot(f, a)
                p = max(sw - sw / r if r > 1 else 0.0, t - tmax, tmin - t, 0.0)
            else:
                ang = float(c.jq[i][k])
                p = max(ang - j.hi, j.lo - ang, 0.0)
            worst = max(worst, np.degrees(p))
        if worst > 0.5:
            past[l.name] = round(worst, 1)
    wt, wkg = weapon(name)
    return c, {
        'clip': name,
        'motion': name.split('__')[0],
        'weapon': WEAPONS[wt], 'weapon_kg': wkg,
        'frames': n, 'seconds': round(n * H, 2),
        'crouched': round(float(c.stance.mean()), 2),
        'v_fwd_mid': round(float(vf_s[mid].mean()), 2), 'v_right_mid': round(float(vr_s[mid].mean()), 2),
        'speed_mid': round(float(hs[mid].mean()), 2), 'speed_peak': round(float(hs.max()), 2),
        'turn_deg': round(float(dyaw[-1] - dyaw[0]), 1),
        'pelvis_mean': round(float(c.root_p[:, 1].mean()), 2), 'pelvis_min': round(float(c.root_p[:, 1].min()), 2),
        'past_range_deg': past,
        'sets': cs.sets_of(name),
    }


def gif(c, name, info):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    L = c.links
    frames = []
    for k in range(0, c.n, STEP):
        R, P = c.fk(k)
        frames.append([(P[i], P[l.parent]) for i, l in enumerate(L) if l.parent >= 0] + [(c.ee_p[k, e], P[c.ee[e]]) for e in range(4)])
    # his own frame at the start: views from his side and his front
    right0, up0, fwd0 = fj.body_frame(c.links)
    ich = [l.name for l in c.links].index('chest')
    R0f, P0f = c.fk(0)
    if c.ghost_yaw is not None:
        F0 = np.array([np.sin(c.ghost_yaw[0]), 0.0, np.cos(c.ghost_yaw[0])])
    else:
        F0 = R0f[ich] @ (np.asarray(c.links[ich].rest_R, float).T @ fwd0)
    F0[1] = 0
    F0 /= max(np.linalg.norm(F0), 1e-9)
    Hd0 = np.array([[F0[2], 0.0, -F0[0]], [0.0, 1.0, 0.0], [F0[0], 0.0, F0[2]]])
    o = c.root_p[0].copy()
    o[1] = 0
    path = np.array([Hd0 @ (p - o) for p in c.root_p])
    segs = [[(Hd0 @ (a_ - o), Hd0 @ (b_ - o)) for a_, b_ in fr] for fr in frames]
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(8.4, 3.0), dpi=70)
    for ax in (a1, a2):
        ax.axhline(0, color='0.6')
        ax.set_ylim(-0.05, 2.0)
        ax.set_aspect('equal')
        ax.set_xticks([])
    a3.plot(path[:, 0], path[:, 2], color='0.75', lw=1)
    span = max(1.5, np.abs(path[:, [0, 2]]).max() + 0.6)
    a3.set_xlim(-span, span)
    a3.set_ylim(-span, span)
    a3.set_aspect('equal')
    a1.set_title('side (forward ->)', fontsize=8)
    a2.set_title('front (his right ->)', fontsize=8)
    a3.set_title('top (path, forward up)', fontsize=8)
    nl = len(segs[0])
    l1 = [a1.plot([], [], 'k-', lw=2)[0] for _ in range(nl)]
    l2 = [a2.plot([], [], 'k-', lw=2)[0] for _ in range(nl)]
    l3 = [a3.plot([], [], 'k-', lw=1.2)[0] for _ in range(nl)]
    ttl = fig.suptitle('', fontsize=9)

    def draw(k):
        cen = segs[k][0][1]
        for j, (A, B) in enumerate(segs[k]):
            l1[j].set_data([A[2], B[2]], [A[1], B[1]])
            l2[j].set_data([A[0], B[0]], [A[1], B[1]])
            l3[j].set_data([A[0], B[0]], [A[2], B[2]])
        a1.set_xlim(cen[2] - 1.1, cen[2] + 1.1)
        a2.set_xlim(cen[0] - 1.1, cen[0] + 1.1)
        ttl.set_text(f'{name}   t {k * STEP * H:.1f}/{c.n * H:.1f} s   {info["speed_mid"]} m/s   {info["weapon"]}')
        return l1 + l2 + l3
    anim = FuncAnimation(fig, draw, frames=len(segs))
    os.makedirs(GIF_DIR, exist_ok=True)
    out = os.path.join(GIF_DIR, f'{name}.gif')
    anim.save(out, writer=PillowWriter(fps=int(60 / STEP)))
    plt.close(fig)
    return out


def page(rows):
    def past(r):
        p = r['past_range_deg']
        if not p:
            return '-'
        top = sorted(p.items(), key=lambda kv: -kv[1])[:2]
        return ', '.join(f'{k} {v:.0f}' for k, v in top)
    def row(r):
        wk = r['weapon'] + (f' {r["weapon_kg"]:.2f} kg' if r['weapon_kg'] else '')
        return (f'| {r["clip"]} | [[{r["clip"]}.gif]] | {r["seconds"]} | {wk} | {r["crouched"]:.0%} | {r["v_fwd_mid"]} | {r["v_right_mid"]} | '
                     f'{r["speed_peak"]} | {r["turn_deg"]:.0f} | {r["pelvis_mean"]} | {past(r)} | {", ".join(r.get("sets") or []) or "-"} |')

    lines = ['---', 'cssclasses:', '  - full-width', '---', 'Date: ' + time.strftime('%Y-%m-%d'), 'Title: Mocap Library', 'Tags: #active-ragdoll #training #mocap', '',
             '# Mocap Library', '', 'Back to [[Neural Net MOC]] · [[Training Plan]]', '',
             'Every clip recorded from the game (`ARAG_JitterLab/mocap/`), drawn as stick figures (side, front, top).', '',
             '- **Model:** recorded in the ' + ('SYMMETRIC reference model (`ARAG_FsRefSym.txt`, null stance T-pose)' if fj.SYM else 'OLD reference model (`ARAG_FsRef.txt`, his idle stance)') + f', {time.strftime("%d %b %Y")}. Joint values only mean something in that model.',
             "- **Velocities:** in the character's own facing frame (the game's soldier entity; older clips: his chest), the mean over the middle half, 0.25 s smoothing. `accel_fwd` ramps walk -> run -> sprint, so its mean is the middle of the ramp; see peak.",
             '- **Past range:** the worst joints beyond the joint ranges (deg). Those frames cannot be tracked exactly on our body.',
             '- **Names:** every clip says what he holds: `__unarmed`, `__pistol` (1.1 kg), `__rifle` (4.0 kg).',
             '- **Training sets** (`clip_sets.py`): ' + ' · '.join(f'**{k}** {len(v)} clips' for k, v in cs.SETS.items()) + '. The set column says which.',
             '- **Gaps:** see Coverage; no reaction clips (flinch, grab).',
             '- Regenerate: `python mocap_library.py` (GIFs + numbers + this page).', '',
             '[[#Unarmed]] · [[#Pistol]] · [[#Rifle]] · [[#Coverage]]', '']
    groups = [('Unarmed', 'nothing'), ('Pistol', 'pistol'), ('Rifle', 'rifle')]
    for title, w in groups:
        rg = [r for r in rows if r['weapon'] == w]
        if not rg:
            continue
        lines += [f'## {title}', '', f'{len(rg)} clips.', '',
                  '| clip | gif | s | weapon | crouched | fwd m/s | right m/s | peak m/s | turn ° | pelvis m | past range | set |',
                  '|---|---|---|---|---|---|---|---|---|---|---|---|']
        lines += [row(r) for r in rg]
        lines += ['', f'### {title} gallery', '']
        for r in rg:
            lines += [f'#### {r["clip"]}', f'![[{r["clip"]}.gif]]', '']
    motions = sorted({r['motion'] for r in rows})
    have = {}
    for r in rows:
        have.setdefault(r['motion'], set()).add(r['weapon'])
    lines += ['', '## Coverage', '', '| motion | nothing | pistol | rifle |', '|---|---|---|---|']
    for m in motions:
        lines.append(f'| {m} | ' + ' | '.join('yes' if w in have[m] else '**missing**' for w in ('nothing', 'pistol', 'rifle')) + ' |')
    os.makedirs(os.path.dirname(PAGE), exist_ok=True)
    open(PAGE, 'w', encoding='utf-8').write('\n'.join(lines) + '\n')


def work(args):
    nm, do_gif = args
    c, info = measure(nm)
    if do_gif:
        gif(c, nm, info)
    return info


def main():
    from multiprocessing import Pool
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    names = args or clip_names()
    do_gif = '--no-gif' not in sys.argv
    old = {}
    if os.path.exists(OUT):
        old = {r['clip']: r for r in json.load(open(OUT))}
    with Pool(min(8, len(names))) as pool:
        for info in pool.imap_unordered(work, [(nm, do_gif) for nm in names]):
            old[info['clip']] = info
            print(f'{info["clip"]:24s} {info["seconds"]:5.1f} s  fwd {info["v_fwd_mid"]:5.2f}  right {info["v_right_mid"]:5.2f}  '
                  f'peak {info["speed_peak"]:4.2f}  {info["weapon"]:7s}{"  gif" if do_gif else ""}', flush=True)
    rows = [old[k] for k in sorted(old) if os.path.exists(os.path.join(HERE, 'mocap', k + '.csv'))]
    json.dump(rows, open(OUT, 'w'), indent=1)
    page(rows)
    print(f'{len(rows)} clips -> {OUT}')
    print(f'page -> {PAGE}')


if __name__ == '__main__':
    main()
