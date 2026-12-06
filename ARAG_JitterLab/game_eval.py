"""GAME EVAL: a student's TRAINING EVAL run again in the game, and the two compared.

The eval the student was scored on (fs_teacher.Evaluator through fs_student.student_evaluator: every clip, taken over
at frame 0 and at 3 fixed points, at friction 0.6 and 1.0, 12 s of the clip's commands, the function stage's
success rule) is run here on the GPU, decision by decision, and written out as REPLAY CASES: each run's start state
(every joint and velocity), its friction and its command stream (the character's yaw, velocity, turn rate, stance,
the commanded path, the clip heights the fall rule uses). Workbench (JITTER LAB "fsreplay", ARAG_FsReplay) runs the
same cases with the game's solver and the game's student code, and records the same things.

Three game runs (one job each, in one Workbench play):
  game     the game's code as it is: the net's inputs come from link frames a solver step old (none at all before
           the first decision), the first decision's body velocity is the root's, its turn rate 0
  frames   the same, with fresh link frames each decision (as the training)
  exact    fresh frames and the training's first-decision body velocity / turn rate: should match Python
           (what is left is float32 vs float64 and the chaos of contacts)

  python game_eval.py --student 09_StudentRL_1                      Python, cases, the 3 game jobs, the page
  python game_eval.py --student 09_StudentRL_1 --modes game         one game run only
  python game_eval.py --student 09_StudentRL_1 --compare 41,42,43   the page again from finished jobs
Output: game_eval/<student run>/ (cases, Python's record, the game's), the vault page
Neural Net/Runs/Game eval - <student run>.md (+ media/game_eval/).
"""
import os
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
import argparse
import glob
import json
import shutil
import time

import numpy as np
import torch

import fs_joints as fj
import fs_ref as fs
import fs_student as S
import fs_teacher as T
import labio
import run_names as RN
from fs_teacher import DEV, SUB, H, mv

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'game_eval')
MEDIA = os.path.join(RN.VAULT, 'media', 'game_eval')
LAB_API = 15
MODES = {'game': dict(frames=0, start=0), 'frames': dict(frames=1, start=0), 'exact': dict(frames=1, start=1)}
MODE_TEXT = {'game': 'the game as it is', 'frames': 'fresh link frames', 'exact': 'fresh frames + the training\'s first decision'}
OBS_BLOCKS = [('pelvis height', 1), ('pelvis up', 3), ('pelvis forward', 3), ('pelvis velocity', 3), ('pelvis spin', 3),
              ('joint angles', None), ('joint speeds', None), ('velocity command', 3), ('turn rate command', 1),
              ('stance', 1), ('body velocity', 3), ('body turn rate', 1), ('facing sin cos', 2), ('foot loads', 2),
              ('last action', 'act')]


def student_path(name):
    """a student run (name, short name or folder) -> its best.pt; or a checkpoint path"""
    if name.endswith('.pt'):
        return name
    return os.path.join(HERE, RN.resolve(name), 'best.pt')


def teacher_ckpt(meta):
    """the teacher checkpoint the student came from (its file name + iteration, in its run folder)"""
    run = RN.resolve(RN.current(meta.get('teacher_run')) or '')
    best = None
    for p in glob.glob(os.path.join(HERE, run, '**', meta.get('teacher', '')), recursive=True):
        it = torch.load(p, map_location='cpu', weights_only=False).get('it')
        if it == meta.get('teacher_it'):
            return p
        best = best or p
    return best


# -- Python: the eval, recorded run by run ----------------------------------------------------------
def python_eval(st, ev, io_k):
    """the student evaluator's runs, every decision: commands, his centre of mass, the commanded path, falls"""
    E, ref = ev.ev, ev.ref
    N = E.N
    E.reset(torch.arange(N, device=DEV), cid=ev.cid)
    E.gs.mu[:] = ev.mu
    if ev.turn_dir and ev.radius > 0:
        xw = E.vclip[ev.cid] / ev.radius * float(ev.turn_dir)
        E.wyaw += xw - E.xw
        E.xw[:] = xw
    gs = E.gs
    start = dict(q=gs.q.cpu().numpy().astype(np.float64), pos=gs.pos.cpu().numpy().astype(np.float64),
                 qd=gs.qd.cpu().numpy().astype(np.float64), mu=gs.mu.cpu().numpy(),
                 vcom=E.vcom.cpu().numpy(), wyaw=E.wyaw.cpu().numpy())
    D = int(round(T.EP_LEN / (SUB * H)))
    cmd = np.zeros((N, D, 11))
    cm = np.zeros((N, D, 3))
    pdes = np.zeros((N, D, 3))
    fell = np.zeros((N, D), bool)
    obs, act = [], []
    alive = torch.ones(N, dtype=torch.bool, device=DEV)
    done = torch.zeros(N, dtype=torch.bool, device=DEV)
    held = torch.zeros(N, device=DEV)
    dfe = torch.zeros(N, device=DEV)
    with torch.no_grad():
        o = E.obs()
        for k in range(D):
            g, k1 = E.gidx(0), E.gidx(SUB)
            G = E.Gx(g)
            yaw = ref.gyaw[g] + E.xyaw
            goal = mv(G.transpose(1, 2), ref.Gvg[k1])
            w = ref.yawr[k1] + E.xw
            stn = ref.st[k1]
            pv = E.cmd_world_v()
            a = st.pi(st.norm(o))
            if k < io_k:
                obs.append(o.cpu().numpy())
                aa = a.clone()
                aa[:, E.ndof:] = aa[:, E.ndof:].clamp(-1, 1)
                act.append(aa.cpu().numpy())
            r, dead, end, info = E.step(a)
            g2 = E.gidx(0)
            cmd[:, k] = torch.cat([yaw[:, None], goal, w[:, None], stn[:, None], pv, ref.rp[g2, 1:2],
                                   ref.C[g2][:, ref.head, 1:2]], 1).cpu().numpy()
            cm[:, k] = E.cm_prev.cpu().numpy()
            pdes[:, k] = E.pdes.cpu().numpy()
            fell[:, k] = dead.cpu().numpy()
            on = ~done
            dfe = torch.where(on, E.drift, dfe)
            alive &= ~(dead & on)
            held += on.float()
            done |= dead | end
            o = E.obs()
    ok = (alive & done & (dfe <= T.DRIFT_TOL)).cpu().numpy()
    ss = np.tile(ev.start_s.reshape(-1), len(ev.mus))
    names = [ref.names[int(c)] + (T.TURN_TAG[ev.turn_dir] if ev.turn_dir else '') + f'@{s_:.2f}s'
             for c, s_ in zip(ev.cid.cpu().numpy(), ss)]
    return dict(start=start, cmd=cmd, cm=cm, pdes=pdes, fell=fell, obs=np.stack(obs, 1), act=np.stack(act, 1),
                alive=alive.cpu().numpy(), held=(held * SUB * H).cpu().numpy(), drift=dfe.cpu().numpy(), ok=ok,
                names=names, start_s=ss,
                ndof=E.ndof, nb=E.nb)


def write_cases(path, py, links):
    """the replay cases file (ARAG_FsReplay.ReadCases); x / z moved so each run starts at the origin"""
    st = py['start']
    N, D = py['cmd'].shape[:2]
    jt = [l.jtype for l in links]
    shift = np.zeros((N, 3))
    shift[:, [0, 2]] = st['pos'][:, [0, 2]]
    f = lambda xs: ' '.join(f'{float(x):.9g}' for x in xs)
    with open(path, 'w', encoding='utf8', newline='\n') as fo:
        fo.write(f'fsreplay 1 cases {N} sub {SUB} h {H:.9g} ep_len {T.EP_LEN:g} drift_tol {T.DRIFT_TOL:g} '
                 f'fall_pelvis {T.FALL_PELVIS:g} fall_head {T.FALL_HEAD:g} contact_n {T.CONTACT_N:g}\n')
        for i in range(N):
            fo.write(f'case {i} {py["names"][i]} {st["mu"][i]:.6g} {D}\n')
            q, qd = st['q'][i], st['qd'][i]
            fo.write(f'root {f(q[0])} {f(st["pos"][i] - shift[i])} {f(qd[0, :3])} {f(qd[0, 3:])}\n')
            for li in range(1, len(links)):
                if jt[li] == 'ball':
                    fo.write(f'j {li} {f(q[li])} {f(qd[li, :3])}\n')
                else:
                    fo.write(f'j {li} {q[li, 0]:.9g} 0 0 0 {qd[li, 0]:.9g} 0 0\n')
            fo.write(f'start {f(st["vcom"][i])} {st["wyaw"][i]:.9g}\n')
            c = py['cmd'][i].copy()
            for k in range(D):
                fo.write(f'd {f(c[k])}\n')
            fo.write('end\n')
    return shift


# -- the game ------------------------------------------------------------------------------------------
def run_game(lab, mode, policy, cases, parallel, budget):
    job = dict(scenario='fsreplay', ref_model=1, cases=cases, policy=policy, parallel=parallel, budget_ms=budget,
               io_k=4, duration=1, **MODES[mode])
    jid = lab.submit(job)
    t0 = time.time()
    print(f'[game eval] job {jid}: {mode} ({MODE_TEXT[mode]}) ...', flush=True)
    done = lab.wait_done(jid, timeout=3600)
    print(f'[game eval]   {done.get("status")}: {done.get("note", "")} ({time.time() - t0:.0f} s)', flush=True)
    return jid, done


def load_game(jid, N, D, n_obs, n_act):
    import pandas as pd
    d = os.path.join(labio.LAB)
    out = pd.read_csv(os.path.join(d, f'replay_out_{jid}.csv'))
    cm = np.full((N, D, 3), np.nan)
    pdes = np.full((N, D, 3), np.nan)
    drift = np.full((N, D), np.nan)
    c, k = out['case'].to_numpy(int), out['k'].to_numpy(int) - 1
    cm[c, k] = out[['cmx', 'cmy', 'cmz']].to_numpy()
    pdes[c, k, 0], pdes[c, k, 2] = out['pdx'].to_numpy(), out['pdz'].to_numpy()
    drift[c, k] = out['drift'].to_numpy()
    alive = np.ones(N, bool)
    held = np.zeros(N)
    dend = np.zeros(N)
    ok = np.zeros(N, bool)
    for line in open(os.path.join(d, f'replay_sum_{jid}.txt'), encoding='utf8'):
        t = line.split()
        if not t or t[0].startswith('#'):
            continue
        i = int(t[0])
        kv = dict(zip(t[2::2], t[3::2]))
        alive[i] = kv['alive'] == '1'
        held[i] = float(kv['held'])
        dend[i] = float(kv['drift'])
        ok[i] = kv['success'] == '1'
    obs = np.full((N, 4, n_obs), np.nan)
    act = np.full((N, 4, n_act), np.nan)
    for line in open(os.path.join(d, f'replay_io_{jid}.csv'), encoding='utf8').read().splitlines()[1:]:
        ci, ki, kind, vals = line.split(',', 3)
        v = np.array([float(x) for x in vals.split()])
        (obs if kind == 'obs' else act)[int(ci), int(ki), :len(v)] = v
    return dict(cm=cm, pdes=pdes, drift=drift, alive=alive, held=held, dend=dend, ok=ok, obs=obs, act=act)


# -- the page ------------------------------------------------------------------------------------------
def obs_blocks(ndof, n_act):
    out, i = [], 0
    for name, n in OBS_BLOCKS:
        n = ndof if n is None else (n_act if n == 'act' else n)
        out.append((name, i, i + n))
        i += n
    return out


def clip_of(name):
    return name.split('@')[0]


def page(run, py, games, shift, meta, out_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    os.makedirs(MEDIA, exist_ok=True)
    names = py['names']
    clips = list(dict.fromkeys(clip_of(n) for n in names))
    N = len(names)
    modes = list(games)
    col = {'python': '#5b6b7f', 'game': '#e8590c', 'frames': '#2f9e44', 'exact': '#1971c2'}
    L = [f'# Game eval - {run}', '',
         f'The training eval of [[{run}]] ({RN.teacher_link(meta)}) run again in the game: the same {N} runs (each clip '
         f'taken over at frame 0 and 3 fixed points, friction 0.6 and 1.0, 12 s of the clip\'s commands), the same start '
         f'states, commands, fall and success rules. Python (GPU, the training\'s solver) against Workbench (the game\'s '
         f'solver and student code). Made by `game_eval.py`.', '',
         '## Summary', '',
         '| | ' + ' | '.join(['Python'] + [f'Game: {MODE_TEXT[m]}' for m in modes]) + ' |',
         '|---|' + '---|' * (1 + len(modes))]
    def row(lbl, f):
        return f'| {lbl} | ' + ' | '.join([f(py)] + [f(games[m]) for m in modes]) + ' |'
    L.append(row('success', lambda r: f'{r["ok"].mean():.0%}'))
    L.append(row('fell', lambda r: f'{(~r["alive"]).mean():.0%}'))
    L.append(row('mean time up (s)', lambda r: f'{r["held"].mean():.1f}'))
    L.append(row('mean drift at the end (m)', lambda r: f'{np.nanmean(r["drift"] if r is py else r["dend"]):.2f}'))
    same = {m: (games[m]['ok'] == py['ok']).mean() for m in modes}
    L.append('| same outcome as Python | - | ' + ' | '.join(f'{same[m]:.0%}' for m in modes) + ' |')
    L += ['', 'The game modes:', '',
          '- **the game as it is**: the net\'s inputs are read from the link frames our solver computed at the START '
          'of its last step (one step, 1/60 s, old); before the first step there are none (zeros). The first decision\'s '
          'body velocity is the root\'s velocity, its turn rate 0.',
          '- **fresh link frames**: the frames brought up to date before each decision (as the training reads them).',
          '- **+ the training\'s first decision**: also the first decision\'s body velocity / turn rate as the training '
          'sets them (the clip\'s). This one should match Python: what is left is float32 (GPU) vs float64 (game) '
          'and the chaos of contacts.', '']
    # per clip
    L += ['## Per clip', '', '| clip | ' + ' | '.join(['Python'] + modes) + ' |', '|---|' + '---|' * (1 + len(modes))]
    for c in clips:
        ix = [i for i in range(N) if clip_of(names[i]) == c]
        L.append(f'| {c} | ' + ' | '.join([f'{py["ok"][ix].mean():.0%}'] + [f'{games[m]["ok"][ix].mean():.0%}' for m in modes]) + ' |')
    # inputs at the first decisions
    blocks = obs_blocks(py['ndof'], py['act'].shape[-1])
    L += ['', '## The net\'s inputs and outputs: game vs Python', '',
          'Largest difference over all runs, per input group, at each of the first 4 decisions (the same state, before '
          'the two runs part). Large at decision 0 / 1 and not later = a start-up difference; large everywhere = a '
          'difference in how the input is computed.', '']
    for m in modes:
        g = games[m]
        L += [f'**{MODE_TEXT[m]}**', '', '| input | ' + ' | '.join(f'decision {k}' for k in range(4)) + ' |', '|---|---|---|---|---|']
        for name, a, b in blocks:
            d = np.abs(g['obs'][:, :, a:b] - py['obs'][:, :, a:b])
            L.append(f'| {name} | ' + ' | '.join(f'{np.nanmax(d[:, k]):.3g}' for k in range(4)) + ' |')
        d = np.abs(g['act'] - py['act'])
        L.append('| **the net\'s outputs** | ' + ' | '.join(f'**{np.nanmax(d[:, k]):.3g}**' for k in range(4)) + ' |')
        L.append('')
    # paths
    mu1 = py['start']['mu'] >= 0.99
    L += ['## Paths', '', 'Top-down centre-of-mass paths, friction 1.0: the commanded path (dashed), Python, the game modes. '
          'A cross = fell.', '']
    for c in clips:
        ix = [i for i in range(N) if clip_of(names[i]) == c and mu1[i]]
        fig, axs = plt.subplots(1, len(ix), figsize=(3.2 * len(ix), 3.4), squeeze=False)
        for ax, i in zip(axs[0], ix):
            pd_ = py['pdes'][i] - shift[i]
            ax.plot(pd_[:, 0], pd_[:, 2], '--', color='#adb5bd', lw=1.5, label='commanded')
            def draw(cm, alive_k, lbl, cl):
                k = np.where(~np.isnan(cm[:, 0]))[0]
                if len(k) == 0:
                    return
                ax.plot(cm[k, 0], cm[k, 2], color=cl, lw=1.6, label=lbl)
                if not alive_k:
                    ax.plot(cm[k[-1], 0], cm[k[-1], 2], 'x', color=cl, ms=9, mew=2)
            last = np.argmax(py['fell'][i]) if py['fell'][i].any() else len(py['fell'][i]) - 1
            pc = (py['cm'][i] - shift[i]).copy()
            pc[last + 1:] = np.nan
            draw(pc, py['alive'][i], 'Python', col['python'])
            for m in modes:
                draw(games[m]['cm'][i], games[m]['alive'][i], m, col[m])
            ax.set_title(names[i].split('@')[1], fontsize=9)
            ax.set_aspect('equal', 'datalim')
            ax.tick_params(labelsize=7)
            ax.grid(alpha=0.25)
        axs[0][0].legend(fontsize=7, loc='best')
        fig.suptitle(c, fontsize=10)
        fig.tight_layout()
        fn = f'{run}__{c}.png'
        fig.savefig(os.path.join(MEDIA, fn), dpi=90)
        plt.close(fig)
        L += [f'### {c}', '', f'![[{fn}]]', '']
    L += ['## Per run', '', '| run | friction | Python | ' + ' | '.join(modes) + ' |', '|---|---|---|' + '---|' * len(modes)]
    fmt = lambda r, i, drift: ('ok' if r['ok'][i] else ('fell' if not r['alive'][i] else 'off path')) + f' {r["held"][i]:.1f} s, {drift:.2f} m'
    for i in range(N):
        L.append(f'| {names[i]} | {py["start"]["mu"][i]:.1f} | {fmt(py, i, py["drift"][i])} | '
                 + ' | '.join(fmt(games[m], i, games[m]['dend'][i]) for m in modes) + ' |')
    L += ['', f'Files: `ARAG_JitterLab/game_eval/{run}/`. Again: `python game_eval.py --student {run}`.', '']
    p = os.path.join(RN.PAGES, f'Game eval - {run}.md')
    with open(p, 'w', encoding='utf8', newline='\n') as f:
        f.write('\n'.join(L))
    print(f'[game eval] page: {p}', flush=True)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--student', required=True, help='student run (09_StudentRL_1, its folder) or a checkpoint')
    ap.add_argument('--modes', default='game,frames,exact')
    ap.add_argument('--radius', type=float, default=0.0, help='> 0: the turn categories too, at this radius (m)')
    ap.add_argument('--parallel', type=int, default=3, help='runs at once in game (each shown on a soldier)')
    ap.add_argument('--budget_ms', type=int, default=12)
    ap.add_argument('--compare', default='', help='job ids (one per mode, in --modes order): only the page')
    ap.add_argument('--python_only', action='store_true')
    a = ap.parse_args()
    sp = student_path(a.student)
    run = RN.current(os.path.basename(os.path.dirname(os.path.abspath(sp))))
    out_dir = os.path.join(OUT, run)
    os.makedirs(out_dir, exist_ok=True)
    st, meta = S.load_student(sp)
    tp = teacher_ckpt(meta)
    if tp:
        tk = torch.load(tp, map_location='cpu', weights_only=False)
        T.apply_settings((tk.get('cur') or {}).get('settings', {}))
    T.REWARD = 'func'
    T.EP_LEN = float((meta.get('stage') or {}).get('ep_len', 12.0))
    links, skin = fs.load_model(fj.REF)
    print(f'[game eval] {run}: teacher {tp}; loading the reference ...', flush=True)
    ref = T.Reference(meta['clips'], links)
    evs = [S.student_evaluator(ref, links, skin)]
    if a.radius > 0:
        for d in (1, -1):
            e = S.student_evaluator(ref, links, skin, turn_dir=d)
            e.radius = a.radius
            evs.append(e)
    pys = [python_eval(st, e, 4) for e in evs]
    py = pys[0]
    for q in pys[1:]:
        for k in ('cmd', 'cm', 'pdes', 'fell', 'obs', 'act', 'alive', 'held', 'drift', 'ok', 'start_s'):
            py[k] = np.concatenate([py[k], q[k]])
        py['names'] += q['names']
        for k in py['start']:
            py['start'][k] = np.concatenate([py['start'][k], q['start'][k]])
    res, _ = evs[0].run(st)
    print(f'[game eval] Python: {py["ok"].mean():.1%} of {len(py["ok"])} runs succeed (the trainer\'s own eval: '
          f'{np.mean([v[0] for v in res.values()]):.1%})', flush=True)
    cases = os.path.join(labio.LAB, 'replay_cases.txt')
    shift = write_cases(cases, py, links)
    shutil.copy(cases, os.path.join(out_dir, 'replay_cases.txt'))
    np.savez_compressed(os.path.join(out_dir, 'python.npz'), **{k: v for k, v in py.items() if k not in ('start', 'names')},
                        names=np.array(py['names']), shift=shift, **{'start_' + k: v for k, v in py['start'].items()})
    net = os.path.join(labio.PROFILE, 'ARAG_JitterLab', 'replay_net.txt')
    S.export(sp, net)
    if a.python_only:
        return
    modes = [m for m in a.modes.split(',') if m]
    N, D = py['cmd'].shape[:2]
    n_obs, n_act = py['obs'].shape[-1], py['act'].shape[-1]
    jids = [int(x) for x in a.compare.split(',') if x] if a.compare else []
    if not jids:
        lab = labio.Lab()
        print('[game eval] waiting for Workbench: compile scripts, director on REPLACE + "JITTER LAB", Play', flush=True)
        lab.wait_alive(timeout=1e9)
        lab.wait_api(LAB_API)
        for m in modes:
            jid, done = run_game(lab, m, '$profile:ARAG_JitterLab/replay_net.txt', '$profile:ARAG_JitterLab/replay_cases.txt',
                                 a.parallel, a.budget_ms)
            if done.get('status') != 'ok':
                raise SystemExit(f'job {jid} {done.get("status")}: {done.get("note")}')
            jids.append(jid)
    games = {}
    for m, jid in zip(modes, jids):
        for f in (f'replay_out_{jid}.csv', f'replay_io_{jid}.csv', f'replay_sum_{jid}.txt'):
            shutil.copy(os.path.join(labio.LAB, f), os.path.join(out_dir, f'{m}_{f}'))
        games[m] = load_game(jid, N, D, n_obs, n_act)
        print(f'[game eval] game ({m}): {games[m]["ok"].mean():.1%} succeed, same outcome as Python in '
              f'{(games[m]["ok"] == py["ok"]).mean():.0%}', flush=True)
    json.dump(dict(student=sp, modes=modes, jobs=jids), open(os.path.join(out_dir, 'jobs.json'), 'w'), indent=1)
    page(run, py, games, shift, meta, out_dir)


if __name__ == '__main__':
    main()
