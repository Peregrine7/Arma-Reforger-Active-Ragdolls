"""Test a trained net IN ENFUSION, one command: distil (if a .pt) -> install the net in the profile -> run the
NET TEST in Workbench through the JITTER LAB -> copy the recordings here -> GIFs + summary.

  python enf_test.py amp/latest.pt --name walk_v3            checkpoint: distil first (fs_distill.py)
  python enf_test.py nets/amp_small_it800/fs_amp_policy.txt   already-distilled net
  python enf_test.py amp/latest.pt --name walk_v3 --no-install   test only, keep the in-game default net
  python enf_test.py --view walk_v3                           re-render GIFs of a test already in enf_tests/
  python enf_test.py amp/latest.pt --name x --no-run          install only (then run mode NET TEST yourself)

Workbench must be PLAYING the test world with the director on Replace + mode "JITTER LAB" (the script waits).
Results: enf_tests/<name>/  summary.txt (the table), <trial>.csv (every step), <trial>.gif, all.gif, distill.txt
LATEST, automatically after every run (unless --no-install):
  $profile:ARAG_FsAmp.txt     = this net (the in-game default: every take-over, NET TEST); the previous one is
                                archived to $profile:ARAG_Nets/archive/ARAG_FsAmp_<date_time>.txt
  $profile:ARAG_Tests/latest  = this test (director mode PLAYBACK with Test name empty plays it); every test also
                                stays under its own name
"""
import os
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
import argparse
import shutil
import subprocess
import sys
import time
import numpy as np
from labio import PROFILE, Lab

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'enf_tests')
NETS = os.path.join(PROFILE, 'ARAG_Nets')
TESTS = os.path.join(PROFILE, 'ARAG_Tests')
# name goal_right goal_fwd start: goal 'm m' = HIS OWN MOTION at the take-over; start - = standing,
# fwd / back / left / right = walking that way (':2' running, ':3' sprinting) into the take-over
# a trailing '!' = the GAME kills him mid-move (the real path: the life-state hook takes over)
TRIALS = ('stand 0 0 -; stop 0 0 fwd; start 0 1.5 -; walk m m fwd; back m m back; right m m right; '
          'left m m left; run m m fwd:2; sprint m m fwd:3; shot_walk m m fwd!; shot_run m m fwd:2!; '
          'walk_unarmed m m fwd @unarmed; walk_pistol m m fwd @pistol; stand_pistol 0 0 - @pistol')
SLOPES = '4,8'      # the slope runs: the SLOPE PATCH ramps (2 / 4 / 6 / 8 deg) beside the director, facing uphill
SLOPE_TRIALS = ('stand', 'start', 'walk', 'back', 'right', 'left', 'shot_walk')
LAB_API = 10          # the Workbench build this test needs (ARAG_JitterLab.API)
BATCH = 3            # soldiers per in-game job (Workbench stutters with many at once)
LANE = 5.0           # m between soldiers (as ARAG_NetTest.LANE)


def read_rec(path):
    """one NET TEST recording: meta (name, h, origin, goal), parents, t, com (n,3), P (n,L,3), Q (n,L,4)"""
    meta, parents, names, rows = {}, [], [], []
    with open(path, encoding='utf8') as f:
        header = False
        for line in f:
            if line.startswith('#'):
                tk = line[1:].split()
                if tk and tk[0] == 'parents':
                    parents = [int(x) for x in tk[1:]]
                elif tk and tk[0] == 'names':
                    names = tk[1:]
                else:
                    for i in range(0, len(tk) - 1):
                        if tk[i] in ('name', 'links', 'h'):
                            meta[tk[i]] = tk[i + 1]
                        if tk[i] in ('origin',):
                            meta['origin'] = [float(x) for x in tk[i + 1:i + 4]]
                        if tk[i] in ('goal_w', 'goal_heading', 'facing'):
                            meta[tk[i]] = [float(x) for x in tk[i + 1:i + 3]]
                continue
            if not header:
                header = True
                continue
            rows.append([float(x) for x in line.strip().split(',')])
    A = np.array(rows)
    L = int(meta['links'])
    blk = A[:, 4:4 + 7 * L].reshape(len(A), L, 7)
    return {'meta': meta, 'parents': parents, 'names': names, 't': A[:, 0], 'com': A[:, 1:4], 'P': blk[:, :, :3], 'Q': blk[:, :, 3:]}


def heading_frame(rec):
    """(right, fwd) unit vectors of his start facing: the character's (recorded), else the pelvis link's z axis"""
    if 'facing' in rec['meta']:
        fx, fz = rec['meta']['facing']
        fwd = np.array([fx, 0.0, fz])
    else:
        w, x, y, z = rec['Q'][0, 0]
        fwd = np.array([2 * (x * z + w * y), 0.0, 1 - 2 * (x * x + y * y)])   # third COLUMN of R (local z in world)
    fwd /= max(np.linalg.norm(fwd), 1e-6)
    right = np.array([fwd[2], 0.0, -fwd[0]])
    return right, fwd


def render(folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    trials = []
    with open(os.path.join(folder, 'index.txt'), encoding='utf8') as f:
        for line in f:
            tk = line.split()
            if tk and tk[0] == 'trial':
                trials.append((tk[1], os.path.join(folder, tk[2]), float(tk[3]), float(tk[4])))
    recs = []
    for name, path, gr, gf in trials:
        r = read_rec(path)
        right, fwd = heading_frame(r)
        P = r['P'] - r['P'][0, 0][None, None, :] * np.array([1, 0, 1])   # start pelvis at x = z = 0
        r['X'] = P @ right        # his right
        r['Y'] = P[:, :, 1]       # up
        r['Z'] = P @ fwd          # his forward
        r['goal'] = (gr, gf)
        recs.append((name, r))
    step = 4   # 15 fps from 60 Hz
    n = max(len(r['t']) for _, r in recs)
    frames = range(0, n, step)

    def segs(r, k):
        k = min(k, len(r['t']) - 1)
        return [(i, p) for i, p in enumerate(r['parents']) if p >= 0], k

    # one GIF per trial: side (forward / up) and top (right / forward)
    for name, r in recs:
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(8, 4))

        def draw(k, r=r, name=name):
            sg, k = segs(r, k)
            for ax in (a1, a2):
                ax.clear()
            cz = r['Z'][k, 0]
            for i, p in sg:
                a1.plot([r['Z'][k, i], r['Z'][k, p]], [r['Y'][k, i], r['Y'][k, p]], 'k-', lw=2)
                a2.plot([r['X'][k, i], r['X'][k, p]], [r['Z'][k, i], r['Z'][k, p]], 'k-', lw=1.2)
            a2.plot(r['X'][:k + 1, 0], r['Z'][:k + 1, 0], color='tab:blue', lw=0.8)
            a1.axhline(0, color='0.6')
            a1.set_xlim(cz - 1.2, cz + 1.2)
            a1.set_ylim(-0.05, 2.0)
            a1.set_aspect('equal')
            a1.set_title(f'{name}  t {r["t"][k]:.1f} s  goal {r["goal"][0]:+.1f}, {r["goal"][1]:+.1f} m/s', fontsize=9)
            a2.set_xlim(-8, 8)
            a2.set_ylim(-8, 16)
            a2.set_aspect('equal')
            a2.set_title('top (his right / forward)', fontsize=9)
        FuncAnimation(fig, draw, frames=frames).save(os.path.join(folder, f'{name}.gif'), writer=PillowWriter(fps=15))
        plt.close(fig)

    # all trials side by side (side views)
    fig, axs = plt.subplots(1, len(recs), figsize=(2.6 * len(recs), 3.6), squeeze=False)

    def draw_all(k):
        for ax, (name, r) in zip(axs[0], recs):
            ax.clear()
            sg, kk = segs(r, k)
            cz = r['Z'][kk, 0]
            for i, p in sg:
                ax.plot([r['Z'][kk, i], r['Z'][kk, p]], [r['Y'][kk, i], r['Y'][kk, p]], 'k-', lw=1.8)
            ax.axhline(0, color='0.6')
            ax.set_xlim(cz - 1.0, cz + 1.0)
            ax.set_ylim(-0.05, 2.0)
            ax.set_aspect('equal')
            ax.set_xticks([])
            ax.set_title(f'{name} {r["t"][kk]:.1f}s', fontsize=9)
    FuncAnimation(fig, draw_all, frames=frames).save(os.path.join(folder, 'all.gif'), writer=PillowWriter(fps=15))
    plt.close(fig)
    return [n for n, _ in recs]


def merge_batches(name, nb, n_trials):
    """the batch folders -> one test folder $profile:ARAG_Tests/<name> (one index, one summary, lanes side by side)"""
    out = os.path.join(TESTS, name)
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(out)
    head, rows, index, net_lines, lane = [], [], [], [], 0
    for k in range(nb):
        bd = os.path.join(TESTS, f'{name}__b{k}')
        if not os.path.isdir(bd):
            continue
        for fn in os.listdir(bd):
            if fn.endswith('.csv'):
                shutil.copy(os.path.join(bd, fn), out)
        with open(os.path.join(bd, 'index.txt'), encoding='utf8') as f:
            for line in f:
                tk = line.split()
                if tk and tk[0] == 'trial':
                    tk[5] = f'{(lane - (n_trials - 1) * 0.5) * LANE:g}'   # one row of lanes across every batch
                    lane += 1
                    index.append(' '.join(tk))
                elif k == 0:
                    net_lines.append(line.rstrip())
        with open(os.path.join(bd, 'summary.txt'), encoding='utf8') as f:
            for line in f:
                line = line.rstrip()
                if line.startswith('|') and not line.startswith('| trial') and not line.startswith('|---'):
                    rows.append(line)
                elif line.startswith('ground:'):
                    if line not in head:
                        head.insert(min(3, len(head)), line)
                elif k == 0:
                    head.append(line)
        shutil.rmtree(bd)
    with open(os.path.join(out, 'index.txt'), 'w', encoding='utf8') as f:
        f.write('\n'.join(net_lines + index) + '\n')
    with open(os.path.join(out, 'summary.txt'), 'w', encoding='utf8') as f:
        f.write('\n'.join(head + rows) + '\n')
    return out


class TrainingPaused:
    """training holds (train.ps1 pause) while the test distils and Workbench plays; resumed after, if we paused it"""

    def __enter__(self):
        # every run: the generalist (amp) and the specialists (amp_walk, amp_crouch, ...)
        runs = [d for d in os.listdir(HERE) if d.startswith(('amp', 'track_')) and os.path.exists(os.path.join(HERE, d, 'latest.pt'))]
        self.mine = []
        for d in runs:
            flag = os.path.join(HERE, d, 'PAUSE')
            if not os.path.exists(flag):
                open(flag, 'w').close()
                self.mine.append(flag)
        if self.mine:
            print('[test] training PAUSED for the test (resumes after): ' + ', '.join(os.path.basename(os.path.dirname(f)) for f in self.mine), flush=True)

    def __exit__(self, *exc):
        for flag in self.mine:
            if os.path.exists(flag):
                os.remove(flag)
        if self.mine:
            print('[test] training resumed', flush=True)


def make_default(src):
    """this net becomes $profile:ARAG_FsAmp.txt (every take-over in game); the previous one is archived"""
    cur = os.path.join(PROFILE, 'ARAG_FsAmp.txt')
    if os.path.exists(cur):
        arch = os.path.join(NETS, 'archive')
        os.makedirs(arch, exist_ok=True)
        dst = os.path.join(arch, time.strftime('ARAG_FsAmp_%Y%m%d_%H%M%S.txt', time.localtime(os.path.getmtime(cur))))
        shutil.copy(cur, dst)
        print(f'[test] previous in-game net archived: {dst}', flush=True)
    shutil.copy(src, cur)
    print('[test] in-game default net ($profile:ARAG_FsAmp.txt) = ' + src, flush=True)
    # ...and the copy BUNDLED with the addon (what players get; the profile copy overrides it on this machine)
    bundle = os.path.join(HERE, '..', 'addons', 'ActiveRagdoll', 'ARAG_Data')
    os.makedirs(bundle, exist_ok=True)
    shutil.copy(src, os.path.join(bundle, 'ARAG_FsAmp.txt'))
    ref = os.path.join(PROFILE, 'ARAG_FsRef.txt')
    if os.path.exists(ref):
        shutil.copy(ref, os.path.join(bundle, 'ARAG_FsRef.txt'))
    print('[test] bundled with the addon: addons/ActiveRagdoll/ARAG_Data/ARAG_FsAmp.txt (+ ARAG_FsRef.txt)', flush=True)


def distil(ckpt, name, slope=0.25):
    out = os.path.join(HERE, 'nets', name)
    os.makedirs(out, exist_ok=True)
    print(f'[test] distilling {ckpt} -> {out} (a few minutes)', flush=True)
    with open(os.path.join(out, 'distill.txt'), 'w', encoding='utf8') as log:
        p = subprocess.Popen([sys.executable, 'fs_distill.py', ckpt, '--out', out, '--workers', '12', '--slope', f'{slope:g}'], cwd=HERE,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            if 'Warn' in line:
                continue
            print('  ' + line.rstrip(), flush=True)
            log.write(line)
        if p.wait() != 0:
            raise SystemExit('distillation failed - see ' + os.path.join(out, 'distill.txt'))
    return os.path.join(out, 'fs_amp_policy.txt')


def main(a):
    if a.view:
        folder = os.path.join(OUT, a.view)
        print('rendered', render(folder), 'in', folder)
        return
    with TrainingPaused():
        dst = run_test(a)
    if dst:
        finish(dst, a.name or os.path.splitext(os.path.basename(a.net))[0])


def run_test(a):
    src = a.net
    name = a.name or os.path.splitext(os.path.basename(src))[0]
    if src.endswith('.pt'):
        src = distil(src, name, a.slope)
    with open(src, encoding='utf8') as f:
        if not f.readline().startswith('fsamp'):
            raise SystemExit(src + ' is not an AMP net (fsamp)')
    os.makedirs(NETS, exist_ok=True)
    shutil.copy(src, os.path.join(NETS, name + '.txt'))
    print(f'[test] net installed: $profile:ARAG_Nets/{name}.txt', flush=True)
    if a.no_run:
        if not a.no_install:
            make_default(src)
        return
    lab = Lab()
    trials = [t.strip() for t in a.trials.split(';') if t.strip()]
    batches = [(trials[i:i + a.batch], 0.0) for i in range(0, len(trials), a.batch)] if a.ground != 'slope' else []
    if a.ground in ('slope', 'both'):
        import math
        for deg in [float(x) for x in a.slopes.split(',') if x.strip()]:
            st = [f"{t.split(None, 1)[0]}_s{deg:g} {t.split(None, 1)[1]}" for t in trials if t.split()[0] in SLOPE_TRIALS]
            batches += [(st[i:i + a.batch], math.tan(math.radians(deg))) for i in range(0, len(st), a.batch)]
    trials = [t for b, _ in batches for t in b]
    print(f'[test] waiting for Workbench (Play, director on Replace + "JITTER LAB"): {len(trials)} soldiers in '
          f'{len(batches)} jobs of {a.batch}...', flush=True)
    lab.wait_alive(timeout=1e9)     # as long as it takes you to press Play
    warned = False
    while True:
        st, age = lab.status()
        if st and age < 8 and int(float(st.get('api', 0))) >= LAB_API:
            break
        if not warned:
            print(f'[test] Workbench is playing an OLDER build (lab api {st.get("api", "none") if st else "none"}, need {LAB_API}): '
                  'recompile scripts and press Play again - waiting', flush=True)
            warned = True
        time.sleep(2)
    t0 = time.time()
    for k, (b, slope) in enumerate(batches):
        job = {'scenario': 'amptest', 'policy': f'$profile:ARAG_Nets/{name}.txt', 'out': f'{name}__b{k}',
               'duration': f'{a.duration:g}', 'trials': '; '.join(b), 'slope': f'{slope:g}'}
        jid, done = lab.run(job, timeout_extra=120)
        print(f'[test]   job {jid} ({", ".join(t.split()[0] for t in b)}): {done.get("status")} at {time.time() - t0:.0f} s', flush=True)
    src_dir = merge_batches(name, len(batches), len(trials))
    dst = os.path.join(OUT, name)
    if os.path.exists(dst):
        shutil.rmtree(dst)
    shutil.copytree(src_dir, dst)
    log = os.path.join(HERE, 'nets', name, 'distill.txt')
    if os.path.exists(log):
        shutil.copy(log, dst)
    with open(os.path.join(dst, 'summary.txt'), encoding='utf8') as f:
        print(f.read())
    ok = os.path.getsize(os.path.join(src_dir, 'index.txt')) > 0 and any(
        l.startswith('trial') for l in open(os.path.join(src_dir, 'index.txt'), encoding='utf8'))
    if not ok:
        print('[test] EVERY soldier FAILED (see the notes above) - nothing installed, nothing to render', flush=True)
        return
    if not a.no_install:
        make_default(src)
        latest = os.path.join(TESTS, 'latest')
        if os.path.exists(latest):
            shutil.rmtree(latest)
        shutil.copytree(src_dir, latest)
        print(f'[test] $profile:ARAG_Tests/latest = {name} (PLAYBACK with Test name empty)', flush=True)
    return dst


def finish(dst, name):
    print('[test] rendering GIFs (training already resumed)...', flush=True)
    render(dst)
    print(f'[test] done: {dst}  (all.gif = every soldier side by side; in game: director mode PLAYBACK, Test name {name})')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('net', nargs='?', help='a checkpoint (.pt, distilled first) or a distilled net (.txt)')
    ap.add_argument('--name', help='test / net name (default: the file name)')
    ap.add_argument('--duration', type=float, default=10.0)
    ap.add_argument('--trials', default=TRIALS, help='"name right fwd; ..." goal velocities, m/s')
    ap.add_argument('--slope', type=float, default=0.25, help='slopes while distilling (0 for a flat-ground net)')
    ap.add_argument('--ground', default='both', choices=('flat', 'slope', 'both'), help='flat ground, a slope near the director, or both')
    ap.add_argument('--slopes', default=SLOPES, help='slope runs on the ramps, degrees (2 / 4 / 6 / 8 exist), comma list')
    ap.add_argument('--batch', type=int, default=BATCH, help='soldiers per in-game job')
    ap.add_argument('--no-install', action='store_true', help='do not make it the in-game default / latest test')
    ap.add_argument('--no-run', action='store_true', help='install the net only')
    ap.add_argument('--view', help='re-render enf_tests/<name>')
    a = ap.parse_args()
    if not a.net and not a.view:
        ap.error('give a net or --view')
    main(a)
