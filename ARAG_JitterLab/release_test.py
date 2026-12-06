"""RELEASE TEST (Obsidian: Ragdoll Test Strategy): runs the suites in Workbench through the lab channel, evaluates
every case against release_thresholds.json (and the last good run, the baseline), writes the report and puts any
FAIL on the vault's buglist.

  python release_test.py                      # every suite built so far
  python release_test.py --only world         # one suite
  python release_test.py --eval <run>         # evaluate an existing run again (no Workbench)
  python release_test.py --set-baseline <run> # this run becomes the baseline

Workbench: ActiveRagdollTest.ent playing, director Replace on + mode JITTER LAB. Training is paused meanwhile.
"""
import argparse
import json
import os
import time
import numpy as np
import pandas as pd
from labio import Lab
from enf_test import TrainingPaused

HERE = os.path.dirname(os.path.abspath(__file__))
PROFILE = os.path.join(HERE, '..', 'profile')
RAW = os.path.join(PROFILE, 'ARAG_Tests', 'release')
OUT = os.path.join(HERE, 'enf_tests', 'release')
VAULT = os.environ.get('ARAG_VAULT') or os.path.join(os.path.expanduser('~'), 'Documents', 'Obsidian Vault', 'Claude', 'Active Ragdoll 2026-11')
LAB_API = 11
THRESH = os.path.join(HERE, 'release_thresholds.json')

# suite -> batches of cases run side by side (3 at a time: Workbench stutters with more)
SUITES = {     # ONE soldier per batch (pairs run one after the other), except the load batch
    'world': [['w0_trace'], ['w2_flat'], ['w2_r4'], ['w2_r8'], ['w3_slab'], ['w4_wall'], ['w4_table'], ['w4_stairs']],
    'poses': [['p1_fetal'], ['p1_hands_to_face'], ['p1_protective_curl'], ['p1_brace'], ['p1_standing'], ['p1_attention'],
              ['p1_face_cover'], ['p1_neck_grab_l'], ['p1_side_grab_l'], ['p1_side_grab_r'], ['p1_kick'], ['p1_leg_pump']],
    'net': [['n3_shove20'], ['n3_shove40'], ['f9_fall_net'], ['f9_fall_nofallnet'],
            ['n1_fwd'], ['n1_back'], ['n1_left'], ['n1_right'],
            ['n4_back10'], ['n4_back20'], ['n4_back40'], ['n4_back60'], ['n4_back80'], ['n4_side40'],
            ['n5_chest_l'], ['n5_chest_r'], ['n6_walk_hits'], ['n7_hands_weak'], ['n7_attention_blip']],
    # STARTING STATES: the game walks / runs / crouches him, then the net takes over and keeps his motion
    'starts': [['s1_walk_fwd'], ['s1_walk_back'], ['s1_walk_left'], ['s1_walk_right'], ['s2_run_fwd'],
               ['s3_crouch_idle'], ['s3_crouch_fwd']],
    # COMMANDS (command_tests.py in game): the character's velocity / turn / stance / ground friction over time
    'commands': [['c1_start_stop'], ['c2_speed_ramp'], ['c3_reversal'], ['c4_turn_spot'], ['c5_circle'],
                 ['c6_crouch'], ['c7_crouch_walk'], ['c8_walk_crouch'], ['c9_ice20'], ['c9_ice10'],
                 ['c10_up4'], ['c10_down4'], ['c10_up8'], ['c10_down8']],
    'load': [['l1_a', 'l1_b', 'l1_c', 'l1_d', 'l1_e', 'l1_f', 'l1_g', 'l1_h']],
}
# (the director's RELEASE TEST mode runs the same list: ARAG_ReleaseRun.BATCHES - keep them in step)


def read_kv(path):
    d = {}
    with open(path, encoding='utf8') as f:
        for line in f:
            if '=' in line:
                k, v = line.split('=', 1)
                d[k.strip()] = v.strip()
    return d


def run_suites(run, suites):
    lab = Lab()
    print('[release] waiting for Workbench (ActiveRagdollTest.ent, director Replace + JITTER LAB)...', flush=True)
    lab.wait_alive(timeout=1e9)
    lab.wait_api(LAB_API)
    for suite in suites:
        for b in SUITES[suite]:
            job = {'scenario': 'releasetest', 'run': run, 'suite': suite, 'cases': '; '.join(b), 'duration': '0'}
            t0 = time.time()
            jid, done = lab.run(job, timeout_extra=120)
            print(f'[release] {suite}: {", ".join(b)} -> {done.get("status")} ({time.time() - t0:.0f} s){done.get("note", "")}', flush=True)


# -- metrics -----------------------------------------------------------------------------------
def world_metrics(df, kv):
    m = {}
    m['failed'] = int(df['failed'].max()) if len(df) else 1
    m['clamps'] = int(df['clamps'].max()) if len(df) else 0
    m['min_clear'] = float(df['clear'].min())
    m['rest_clear'] = float(df['clear'][df['t'] >= df['t'].iloc[-1] - 1.0].min())
    m['touch_frames'] = int((df['touch'] > 0).sum())
    t = df['t'].to_numpy()
    ke = df['ke'].to_numpy()
    m['ke_end'] = float(ke[t >= t[-1] - 0.5].mean())
    # comes to rest: the last time KE was over 1 J
    over = np.nonzero(ke > 1.0)[0]
    m['rest_by'] = float(t[over[-1]]) if len(over) else 0.0
    vy = df['vy'].to_numpy()
    late = t > 0.5
    s = np.sign(vy[late] * (np.abs(vy[late]) > 0.3))
    s = s[s != 0]
    m['bounces'] = int(np.sum(s[1:] != s[:-1]) // 2) if len(s) > 1 else 0
    py = df['py'].to_numpy()
    m['pelvis_above_surface'] = float(py[-1] - float(kv.get('surface_y', 0)))
    last5 = t >= t[-1] - 5
    m['drift'] = float(py[last5][0] - py[last5][-1]) if last5.sum() > 2 else 0.0   # + = sinking
    return m


def pose_metrics(df, kv):
    m = {'jerr_mean': float(kv.get('jerr_mean', -1)), 'jerr_max': float(kv.get('jerr_max', -1)),
         'failed': int(df['failed'].max()) if len(df) else 1}
    le = {}
    for tok in kv.get('link_err', '').split():
        if ':' in tok:
            k, v = tok.split(':')
            le[k] = float(v)
    sym = 0.0
    for k, v in le.items():
        if k.endswith('L') and k[:-1] + 'R' in le:
            sym = max(sym, abs(v - le[k[:-1] + 'R']))
    m['sym'] = sym
    m['worst_link'] = max(le, key=le.get) if le else '-'
    return m


def net_metrics(df, kv, push_t=1.0):
    """NET cases: after the push - did he stay up, step, settle; did the fall handler switch; how hard he landed"""
    t = df['t'].to_numpy()
    after = t >= push_t
    hgt = df['hgt'].to_numpy()
    m = {'failed': int(df['failed'].max()) if len(df) else 1}
    m['fell'] = int(np.any(hgt[after] < 0.5))
    p = df[['px', 'pz']].to_numpy()
    i0 = int(np.argmax(after))
    m['moved'] = float(np.linalg.norm(p[-1] - p[i0]))
    sp = np.hypot(df['vx'].to_numpy(), df['vz'].to_numpy())
    m['speed_end'] = float(sp[t >= t[-1] - 0.5].mean())
    modes = df['mode'].astype(str).to_numpy()
    sw = np.nonzero(modes == 'fall')[0]
    m['switched'] = int(len(sw) > 0)
    m['not_switched'] = 1 - m['switched']
    m['switch_t'] = float(t[sw[0]] - push_t) if len(sw) else -1.0
    m['peak_g'] = float(df['gforce'].to_numpy()[after].max())
    # walking: speed over the last 4 s against the goal speed (name -> goal m/s)
    goal = {'n1_fwd': 1.4, 'n1_back': 1.0, 'n1_left': 1.0, 'n1_right': 1.0, 'n6_walk_hits': 1.4}.get(kv.get('case', ''))
    if goal:
        last4 = t >= t[-1] - 4
        m['speed_ratio'] = float(sp[last4].mean() / goal)
        m['speed_ratio_lo'] = 0.0
    # weak pose blends: how much closer the hands come to the head while it lasts (hands to face)
    if 'hands_head' in df and kv.get('case', '').startswith('n7_hands'):
        hh = df['hands_head'].to_numpy()
        before = hh[(t > push_t - 0.5) & (t < push_t)]
        during = hh[(t >= push_t + 0.5) & (t <= push_t + 3.0)]
        if len(before) and len(during):
            m['hands_closer'] = float(before.mean() - during.min())
    if 'fdt' in df:
        m['frame_ms'] = float(df['fdt'].mean() * 1000)
    # the grab: closest the hand gets to the wound within 1.2 s of the shot
    if 'grab' in df:
        g = df['grab'].to_numpy()
        win = after & (t <= push_t + 1.2) & (g >= 0)
        if win.any():
            m['grab_min'] = float(g[win].min())
    return m


STAND_LINE = 0.5     # m: pelvis below this above the ground = down (standing)
CROUCH_DROP = 0.35   # m: the line drops this much while crouched (the crouch lowers the pelvis ~0.49 m)
STANCE_LAG = 2.5     # s: after a stand-up command the line stays low this long (as command_tests.py)


def fall_line(t, st):
    """the down line over time: lowered while the stance command was crouched within the last STANCE_LAG s"""
    lo = np.array([st[(t > ti - STANCE_LAG) & (t <= ti)].max() for ti in t]) if len(t) else st
    return STAND_LINE - CROUCH_DROP * lo


def start_metrics(df, kv):
    """S cases: taken over while walking / running / crouched; the net should keep doing it"""
    t = df['t'].to_numpy()
    hgt = df['hgt'].to_numpy()
    crouched = kv.get('case', '').startswith('s3_')
    m = {'failed': int(df['failed'].max()) if len(df) else 1}
    m['fell'] = int(np.any(hgt < (STAND_LINE - CROUCH_DROP if crouched else STAND_LINE)))
    sp = np.hypot(df['vx'].to_numpy(), df['vz'].to_numpy())
    v0 = float(sp[t <= 0.3].mean()) if (t <= 0.3).any() else 0.0
    m['speed_start'] = v0
    m['speed_end'] = float(sp[t >= t[-1] - 3].mean())
    if v0 > 0.3:
        m['speed_keep'] = m['speed_end'] / v0
        m['speed_keep_lo'] = 0.0
    if crouched:
        m['crouch_hgt'] = float(np.median(hgt[t >= t[-1] - 3]))
        m['crouch_hgt_lo'] = 0.0
    modes = df['mode'].astype(str).to_numpy()
    m['net_share'] = float(np.mean(modes == 'net'))
    return m


def command_metrics(df, kv):
    """C cases: the commands are logged per row (cvx, cvz world m/s, cw rad/s, cst stance, mu friction)"""
    t = df['t'].to_numpy()
    hgt = df['hgt'].to_numpy()
    st = df['cst'].to_numpy() if 'cst' in df else np.zeros(len(t))
    m = {'failed': int(df['failed'].max()) if len(df) else 1}
    down = hgt < fall_line(t, st)
    m['fell'] = int(down.any())
    up = ~np.maximum.accumulate(down)                  # rows before he first went down
    m['fell_at'] = float(t[np.argmax(down)]) if down.any() else -1.0
    v = df[['vx', 'vz']].to_numpy()
    c = df[['cvx', 'cvz']].to_numpy() if 'cvx' in df else np.zeros_like(v)
    dv = np.linalg.norm(v - c, axis=1)
    m['v_err'] = float(dv[up].mean()) if up.any() else 9.9
    # the commanded path (integrated) vs his: drift at the end, or when he went down
    dt = np.diff(t, prepend=t[0])
    cp = df[['px', 'pz']].to_numpy()[0] + np.cumsum(c * dt[:, None], 0)
    k = int(np.nonzero(up)[0][-1]) if up.any() else 0
    m['drift'] = float(np.linalg.norm(df[['px', 'pz']].to_numpy()[k] - cp[k]))
    crouch = (st > 0.5) & up & (t > 0)
    if crouch.any():
        # crouched for 1.5 s+ after the command: his pelvis should be down by then
        settled = crouch & (np.array([st[(t > ti - 1.5) & (t <= ti)].min() for ti in t]) > 0.5)
        if settled.any():
            m['crouch_hgt'] = float(np.median(hgt[settled]))
            m['crouch_hgt_lo'] = 0.0
    modes = df['mode'].astype(str).to_numpy()
    m['net_share'] = float(np.mean(modes == 'net'))
    return m


def check(name, m, th):
    """[(metric, value, limit, verdict)] for one case"""
    out = []
    t = dict(th.get('_all', {}))
    t.update(th.get(name[0] + '*', {}))           # the whole family (s*, c*)
    t.update(th.get(name.split('_')[0], {}))
    t.update(th.get(name, {}))
    for k, lim in t.items():
        if k not in m:
            continue
        v = m[k]
        if k.endswith('_lo'):
            continue
        lo = t.get(k + '_lo')
        bad = (v > lim) if lo is None else (v > lim or v < lo)
        if k in ('min_clear', 'rest_clear'):
            bad = v < lim   # a floor, not a ceiling
        out.append((k, v, lim if lo is None else f'{lo}..{lim}', 'FAIL' if bad else 'PASS'))
    return out


def evaluate(run):
    th = json.load(open(THRESH, encoding='utf8'))
    base_p = os.path.join(OUT, 'baseline.json')
    base = json.load(open(base_p, encoding='utf8')) if os.path.exists(base_p) else {}
    rows, allm, fails = [], {}, []
    rd = os.path.join(RAW, run)
    for suite in sorted(os.listdir(rd)) if os.path.isdir(rd) else []:
        for f in sorted(os.listdir(os.path.join(rd, suite))):
            if not f.endswith('.txt'):
                continue
            name = f[:-4]
            kv = read_kv(os.path.join(rd, suite, f))
            csv = os.path.join(rd, suite, name + '.csv')
            probe = os.path.join(rd, suite, name + '.probe')
            if os.path.exists(probe):
                txt = open(probe, encoding='utf8').read()
                hits = [l for l in txt.splitlines() if 'ent ' in l and 'ent NULL' not in l.split('|')[1]]
                rows.append((suite, name, 'trace combos that hit the slab', len(hits), '>= 1', 'PASS' if hits else 'FAIL'))
                print(txt)
                if not hits:
                    fails.append('trace diagnostic: no trace combination hits the course slab')
                continue
            if kv.get('status') != 'ok' or not os.path.exists(csv):
                rows.append((suite, name, 'status', kv.get('note', '?'), 'ok', 'FAIL'))
                fails.append(f'{name}: {kv.get("note", "no data")}')
                continue
            df = pd.read_csv(csv)
            if suite == 'poses':
                m = pose_metrics(df, kv)
            elif suite in ('net', 'load'):
                m = net_metrics(df, kv)
            elif suite == 'starts':
                m = start_metrics(df, kv)
            elif suite == 'commands':
                m = command_metrics(df, kv)
            else:
                m = world_metrics(df, kv)
            allm[name] = {k: v for k, v in m.items() if isinstance(v, (int, float))}
            for k, v, lim, verdict in check(name, m, th):
                b = base.get(name, {}).get(k)
                if verdict == 'PASS' and b is not None and isinstance(v, float) and abs(b) > 1e-6 and k != 'min_clear' and v > b * 1.2 + 1e-3:
                    verdict = 'WARN'
                rows.append((suite, name, k, round(v, 4) if isinstance(v, float) else v, lim, verdict))
                if verdict == 'FAIL':
                    fails.append(f'{name}: {k} = {v:.3g} (limit {lim})')
            if suite == 'poses':
                rows.append((suite, name, 'worst_link', m['worst_link'], '-', 'INFO'))
            if suite in ('starts', 'commands'):
                info = ['net_share', 'speed_start', 'speed_end'] + (['fell_at'] if m.get('fell') else [])
                for k in info:
                    if k in m:
                        rows.append((suite, name, k, round(m[k], 3), '-', 'INFO'))
    a_, b_ = allm.get('f9_fall_net'), allm.get('f9_fall_nofallnet')
    if a_ and b_ and b_.get('peak_g', 0) > 0:
        r_ = a_['peak_g'] / b_['peak_g']
        lim = th.get('f9_pair', {}).get('peak_vs_nofall', 0.9)
        v_ = 'FAIL' if r_ > lim else 'PASS'
        rows.append(('net', 'f9 pair', 'peak_vs_nofall', round(r_, 3), lim, v_))
        if v_ == 'FAIL':
            fails.append(f'fall net lands no softer: peak ground force {r_:.2f} x the walk net alone (limit {lim})')
    lm = [v for n, v in allm.items() if n.startswith('l1_')]
    if lm:
        fell = sum(v.get('fell', 0) for v in lm)
        fms = float(np.mean([v.get('frame_ms', 0) for v in lm]))
        rows.append(('load', f'{len(lm)} at once', 'fell', fell, 0, 'PASS' if fell == 0 else 'FAIL'))
        rows.append(('load', f'{len(lm)} at once', 'frame ms', round(fms, 1), 33, 'PASS' if fms <= 33 else 'WARN'))
        if fell:
            fails.append(f'load: {fell} of {len(lm)} soldiers fell with 8 at once')
    held = [int(n[7:]) for n in allm if n.startswith('n4_back') and allm[n].get('fell') == 0]
    tried = [int(n[7:]) for n in allm if n.startswith('n4_back')]
    if tried:
        top = max(held) if held else 0
        rows.append(('net', 'n4 ladder', 'highest shove from behind held (N s)', top, '>= 40', 'PASS' if top >= 40 else 'FAIL'))
        if top < 40:
            fails.append(f'shove ladder: holds only {top} N s from behind (want 40)')
    od = os.path.join(OUT, run)
    os.makedirs(od, exist_ok=True)
    json.dump(allm, open(os.path.join(od, 'metrics.json'), 'w'), indent=1)
    nf = sum(1 for r in rows if r[5] == 'FAIL')
    nw = sum(1 for r in rows if r[5] == 'WARN')
    lines = [f'# Release test {run}', '', f'**{nf} FAIL, {nw} WARN**, {len(rows)} checks. Raw data: `profile/ARAG_Tests/release/{run}`.', '',
             '| suite | case | metric | value | limit | verdict |', '|---|---|---|---|---|---|']
    icon = {'PASS': '🟢', 'WARN': '🟡', 'FAIL': '🔴', 'INFO': '⚪'}
    for r in rows:
        lines.append(f'| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} | {icon[r[5]]} {r[5]} |')
    rep = '\n'.join(lines) + '\n'
    open(os.path.join(od, 'report.md'), 'w', encoding='utf8').write(rep)
    try:
        print(rep)
    except UnicodeEncodeError:
        print(rep.encode('ascii', 'replace').decode())
    write_vault(run, rep, fails)
    return nf


def write_vault(run, rep, fails):
    """the latest report as a vault page, and the FAILs as the buglist's 'Test findings' section"""
    if not os.path.isdir(VAULT):
        return
    hdr = '---\ncssclasses:\n  - full-width\n---\n'
    page = (hdr + f'Date: {time.strftime("%Y-%m-%d")}\nTitle: Ragdoll Test Results\nTags: #active-ragdoll #testing\n\n'
            '# Ragdoll Test Results\n\nBack to [[Ragdoll Test Strategy]] · the latest `release_test.py` run (overwritten every run)\n\n'
            + rep.split('\n', 2)[2])
    open(os.path.join(VAULT, 'Ragdoll Test Results.md'), 'w', encoding='utf8').write(page)
    bl = os.path.join(VAULT, 'Ragdoll Buglist.md')
    if not os.path.exists(bl):
        return
    s = open(bl, encoding='utf8').read()
    sec = f'## Test findings (release_test {run})\n' + (''.join(f'- [ ] {x}\n' for x in fails) if fails else '- none\n')
    i = s.find('## Test findings')
    if i >= 0:
        j = s.find('\n## ', i + 5)
        s = s[:i] + sec + ('\n' + s[j + 1:] if j >= 0 else '')
    else:
        s = s.rstrip() + '\n\n' + sec
    open(bl, 'w', encoding='utf8').write(s)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default='', help='comma list of suites (default: all)')
    ap.add_argument('--eval', default='', help='evaluate this run again, no Workbench')
    ap.add_argument('--set-baseline', default='', help='this run becomes the baseline')
    a = ap.parse_args()
    if a.set_baseline:
        src = os.path.join(OUT, a.set_baseline, 'metrics.json')
        os.makedirs(OUT, exist_ok=True)
        open(os.path.join(OUT, 'baseline.json'), 'w').write(open(src).read())
        print('baseline =', a.set_baseline)
    elif a.eval:
        run = a.eval
        if run == 'latest':
            # the director's RELEASE TEST mode writes its run name here
            run = open(os.path.join(RAW, 'latest.txt'), encoding='utf8').read().strip()
            print('[release] latest run:', run)
        evaluate(run)
    else:
        run = time.strftime('%Y%m%d_%H%M%S')
        suites = [s for s in (a.only.split(',') if a.only else SUITES) if s]
        with TrainingPaused():
            run_suites(run, suites)
        evaluate(run)
