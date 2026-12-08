"""JITTER LAB driver: runs trials in Workbench, finds jitter, digs down to its source, fixes it, verifies
it and writes the fix into the body model's tuning file ($profile:ARAG_Tuning_<body>.txt), which every
ragdoll of that body loads when it builds.

In Workbench: test director -> Rag Replace on, replace mode "JITTER LAB", then Play. Then here:

    python jitterlab.py status                       is Workbench listening?
    python jitterlab.py once --body 1 --rate 240 --scenario hold
    python jitterlab.py once --body 2 --scenario net --set j.ankleL.d=0.5 --set g.dv_max=2
    python jitterlab.py analyse 17                   re-analyse a recording (job 17)
    python jitterlab.py autotune --bodies 1,2,0 --rates 60,120,240 --scenarios hold,stand,net
    python jitterlab.py selftest                     the detector on synthetic signals (no Workbench)

AUTOTUNE, per round:
  1. MEASURE   every (body, rate, scenario) cell, with the current tuning (cached until that body changes)
  2. PICK      the worst sustained burst not yet marked unfixable
  3. DIAGNOSE  energy flow: which torque source pumps it (own torques, else the engine / a neighbour)
  4. CONFIRM   causal test: that knob turned well down (or up) in the same cell - the burst must shrink
               by half. Not confirmed -> the next suspect: other sources, the neighbouring joints, globals
  5. SEARCH    bisection for the gentlest setting that keeps it gone (+ margin)
  6. GUARD     accepted only if the whole body's jitter doesn't grow and he still stands / holds posture
  7. WRITE     into the tuning file (with the evidence as a comment), then PROPAGATE: the other body
               models with the same joint and the same burst try the same fix
  8. VERIFY    the next round re-measures everything at every rate
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time

import numpy as np

import analyse as an
from labio import BODY_TAGS, COMP_NAMES, LAB, Lab, Rec, read_tuning, tuning_path, write_tuning

HERE = os.environ.get('ARAG_LAB_HOME') or os.path.dirname(os.path.abspath(__file__))
STATE = os.path.join(HERE, 'lab_state.json')
HISTORY = os.path.join(HERE, 'lab_history.md')
PLOTS = os.path.join(HERE, 'plots')

PROBE_DOWN = 0.3
PROBE_UP = 2.0
MASS_UP = 1.5        # body masses: at most +50 % (the first run reached for a 2x head)


def up_limit(knob):
    return MASS_UP if knob.startswith("b.") else PROBE_UP
CONFIRM = 0.5       # the probe must at least halve the burst
OK_FRAC = 0.5       # a fix must at least HALVE the burst (trial-to-trial noise made a quarter unreachable); later rounds take the rest
MARGIN = 0.85       # the accepted setting is this much further toward the probe


PROTOCOL = {'symmetric': 1, 'glue': 0}   # fixed start (build pose) and NO foot glue: fewer variables, engine contact only
SCENARIOS = {'hold': ('hold', {}), 'plant': ('hold', {'a.lift': 0.0}), 'limp': ('limp', {}),
             'stand': ('stand', {}), 'net': ('net', {})}


def mirror_key(k):
    """j.shoulderR.ks <-> j.shoulderL.ks, m.adductorsL.d <-> m.adductorsR.d (None if the key has no side)"""
    parts = k.split('.')
    hit = False
    for i, p in enumerate(parts):
        m = re.fullmatch(r'(.*[a-z])([LR])', p)
        if m:
            parts[i] = m.group(1) + ('R' if m.group(2) == 'L' else 'L')
            hit = True
    return '.'.join(parts) if hit else None


def log(msg):
    print(msg, flush=True)
    with open(HISTORY, 'a', encoding='utf8') as f:
        f.write(msg + '\n')


class Tuner:
    def __init__(self, args):
        self.args = args
        self.lab = Lab(keep_recordings=args.keep)
        self.state = {'cache': {}, 'unfixable': [], 'fixes': [], 'no_net': [], 'jobs': 0}
        if os.path.exists(STATE) and not getattr(args, 'fresh', False):
            with open(STATE, encoding='utf8') as f:
                self.state.update(json.load(f))
        self.metas = {}

    def save(self):
        with open(STATE, 'w', encoding='utf8') as f:
            json.dump(self.state, f, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))

    # -- running trials -----------------------------------------------------------------------------
    def job(self, body, rate, scenario, overrides=None, duration=None):
        sc, extra = SCENARIOS.get(scenario, (scenario, {}))
        j = {'body': body, 'rate': rate, 'scenario': sc, 'duration': duration or self.args.duration}
        if not getattr(self.args, 'legacy', False):
            j.update(PROTOCOL)
        if self.args.knee > 0:
            j['knee'] = self.args.knee
        for k, v in {**extra, **(overrides or {})}.items():
            j[k] = f'{v:.6g}'
        return j

    def trial(self, body, rate, scenario, overrides=None):
        """Runs reps trials; returns the averaged analysis (findings from the first rep)."""
        results = []
        for _ in range(self.args.reps):
            job = self.job(body, rate, scenario, overrides)
            jid, done = self.lab.run(job)
            self.state['jobs'] += 1
            if done.get('status') != 'ok':
                log(f'    job {jid}: {done.get("status")} ({done.get("note", "")})')
                return {'broken': True, 'jid': jid, 'jitter': 99.0, 'findings': [], 'function': {'upright_s': 0, 'drift_deg': 99},
                        'duration': 1, 'slip': {}, 'events': 0, 'fs': rate, 'frame_rate': 0}
            if 'NO trained net' in done.get('note', '') and scenario == 'net' and body not in self.state['no_net']:
                self.state['no_net'].append(body)
                log(f'    no trained net for {BODY_TAGS[body]} - its "net" cells are skipped from now on')
            rec = Rec(self.lab.rec_path(jid), self.lab.meta_path(jid), job)
            self.metas[body] = rec.meta
            res = an.analyse(rec)
            res['jid'] = jid
            res['_rec'] = rec
            results.append(res)
        out = results[0]
        out['jitter'] = float(np.mean([r['jitter'] for r in results]))
        out['jitter_sd'] = float(np.std([r['jitter'] for r in results], ddof=1)) if len(results) > 1 else 0.0
        out['function'] = {k: float(np.mean([r['function'][k] for r in results])) for k in out['function']}
        out['reps'] = results
        return out

    @staticmethod
    def target(res, f):
        if res.get('broken'):
            return 99.0
        reps = res.get('reps', [res])
        return float(np.mean([an.finding_score(r, f['joint'], f['axis'], f['band']) for r in reps]))

    # -- the tuning files -----------------------------------------------------------------------------
    def tuning_hash(self, body):
        t = read_tuning(BODY_TAGS[body])
        return hashlib.md5(json.dumps(t, sort_keys=True).encode()).hexdigest()[:10]

    def baseline(self, body, rate, scenario):
        key = f'{body}|{rate}|{scenario}|{self.tuning_hash(body)}|{self.args.duration}|{self.args.knee}'
        c = self.state['cache'].get(key)
        if c is not None:
            return c, None
        res = self.trial(body, rate, scenario)
        slim = {'jitter': res['jitter'], 'function': res['function'], 'duration': res['duration'], 'jid': res['jid'],
                'broken': res.get('broken', False),
                'findings': [{k: v for k, v in f.items()} for f in res['findings'][:20]]}
        self.state['cache'][key] = slim
        self.save()
        return slim, res

    def knob_keys(self, body, knob):
        """'mus:<joint>.d' -> every muscle crossing the joint; anything else is itself."""
        if knob.startswith('mus:'):
            joint, what = knob[4:].rsplit('.', 1)
            meta = self.metas.get(body)
            if not meta:
                return []
            keys = [f'm.{m}.{what}' for m, (_, _, js) in meta.muscles.items() if joint in js]
        else:
            keys = [knob]
        # MIRRORED: a left-side fix is tried and written on both sides together (he stays symmetric)
        for k in list(keys):
            mk = mirror_key(k)
            if mk and mk not in keys:
                keys.append(mk)
        return keys

    def overrides(self, body, knob, factor):
        t = read_tuning(BODY_TAGS[body])
        return {k: t.get(k, 1.0) * factor for k in self.knob_keys(body, knob)}

    def write_fix(self, body, knob, factor, why):
        tag = BODY_TAGS[body]
        t = read_tuning(tag)
        notes = self.state.setdefault('notes', {}).setdefault(tag, {})
        for k in self.knob_keys(body, knob):
            t[k] = t.get(k, 1.0) * factor
            notes[k] = why
        write_tuning(tag, t, notes)
        self.save()

    # -- diagnosis ------------------------------------------------------------------------------------
    def suspects(self, body, rec, f):
        """Knobs to test, most likely first: (knob, direction, reason)"""
        out = []
        j = f['joint']
        meta = rec.meta
        ji = meta.joints[j]

        def add(knob, d, why):
            if knob not in [o[0] for o in out]:
                out.append((knob, d, why))

        def own(joint, src, why):
            for c, v in sorted(src.items(), key=lambda kv: -kv[1]):
                if v <= 0:
                    continue
                w = f'{why}{COMP_NAMES[c]} pumps +{v:.0f}/s'
                if c == 'mp':
                    add(f'j.{joint}.k', 'down', w)
                elif c == 'md':
                    add(f'j.{joint}.d', 'down', w)
                elif c == 'vi':
                    add(f'j.{joint}.visc', 'down', w)
                elif c in ('sb', 'bo'):
                    add(f'j.{joint}.ks', 'down', w)
                elif c == 'cl':
                    add(f'j.{joint}.cap', 'down', w)
                    add(f'j.{joint}.cap', 'up', w)
                elif c == 'mu':
                    add(f'mus:{joint}.d', 'down', w)
                    add(f'mus:{joint}.k', 'down', w)
                elif c == 'res':
                    jj = meta.joints[joint]
                    add(f'j.{joint}.springd', 'down', w + ' (engine spring damping)')
                    add(f'j.{joint}.spring', 'down', w + ' (engine spring)')
                    add(f'b.{jj.child}.mass', 'up', w + ' (light child body)')
        own(j, f['sources'], '')
        if f['kind'] == 'contact chatter':
            add(f'b.{ji.child}.mass', 'up', 'contact chatter (light body on the ground)')
            add('s.foot_glue', 'toggle', 'contact chatter (foot glue)')
        # dive deeper: neighbours that pump energy in the same band and window
        nb = []
        for o in an.joint_neighbours(rec, j):
            for ax in range(3):
                src = an.power_rates(rec, o, ax, f['lo'], f['hi'], f['a'], f['b'])
                best = max((v for c, v in src.items() if c != 'res'), default=0)
                nb.append((best, o, src))
        for best, o, src in sorted(nb, key=lambda x: -x[0])[:3]:
            if best > 0:
                own(o, {c: v for c, v in src.items() if c != 'res'}, f'neighbour {o}: ')
        add('g.dv_max', 'down', 'global per-step torque cap')
        add('g.damp_limit', 'down', 'global damping budget')
        add('s.body_spin_damping', 'up', 'engine body spin damping')
        return out

    def judge(self, base, res, f):
        """(ok, reason) for a candidate setting"""
        tb = self.target(base, f)
        tr = self.target(res, f)
        gone = tr <= max(OK_FRAC * tb, 1e-4)
        if res.get('broken'):
            return False, 'broke'
        if not gone:
            return False, f'burst {tb:.3f} -> {tr:.3f}'
        if res['jitter'] > base['jitter'] * 1.05 + 0.005:
            return False, f'jitter moved elsewhere ({base["jitter"]:.3f} -> {res["jitter"]:.3f})'
        bf, rf = base['function'], res['function']
        if rf['upright_s'] < 0.9 * bf['upright_s'] - 0.2:
            return False, f'stands shorter ({bf["upright_s"]:.1f} -> {rf["upright_s"]:.1f} s)'
        if rf['drift_deg'] > 1.3 * bf['drift_deg'] + 2:
            return False, f'posture drifts ({bf["drift_deg"]:.1f} -> {rf["drift_deg"]:.1f} deg)'
        return True, f'burst {tb:.3f} -> {tr:.3f}, jitter {base["jitter"]:.3f} -> {res["jitter"]:.3f}'

    def fix(self, body, rate, scenario, base, rec, f):
        sig = f"{BODY_TAGS[body]} {f['joint']} {an.AXES[f['axis']]} {f['band']}"
        log(f'\n### {sig} ({scenario}, {rate} Hz)\n- burst: {an.describe(f)}')
        for knob, d, why in self.suspects(body, rec, f):
            if self.state['jobs'] >= self.args.max_jobs:
                return False
            if d == 'toggle':
                cur = read_tuning(BODY_TAGS[body]).get(knob, 1.0)
                probe = {knob: 0.0 if cur > 0.5 else 1.0}
            else:
                keys = self.knob_keys(body, knob)
                if not keys:
                    continue
                probe = self.overrides(body, knob, PROBE_DOWN if d == "down" else up_limit(knob))
            res = self.trial(body, rate, scenario, probe)
            tb, tr = self.target(base, f), self.target(res, f)
            confirmed = tr <= CONFIRM * tb and not res.get('broken')
            log(f'- test {knob} {d} ({why}): burst {tb:.3f} -> {tr:.3f} {"CONFIRMED" if confirmed else "no"} (job {res["jid"]})')
            if not confirmed:
                continue
            if d == 'toggle':
                ok, reason = self.judge(base, res, f)
                if ok:
                    tag = BODY_TAGS[body]
                    t = read_tuning(tag)
                    t[knob] = probe[knob]
                    notes = self.state.setdefault('notes', {}).setdefault(tag, {})
                    notes[knob] = f'jitter lab {time.strftime("%Y-%m-%d")}: {sig} - {why}'
                    write_tuning(tag, t, notes)
                    log(f'- FIXED: {knob} = {probe[knob]} ({reason})')
                    self.state['fixes'].append({'body': body, 'knob': knob, 'factor': probe[knob], 'why': why})
                    self.save()
                    return True
                continue
            factor = self.search(body, rate, scenario, base, f, knob, d)
            if factor is None:
                continue
            res = self.trial(body, rate, scenario, self.overrides(body, knob, factor))
            ok, reason = self.judge(base, res, f)
            log(f'- final x{factor:.3g}: {"ACCEPTED" if ok else "rejected"} - {reason} (job {res["jid"]})')
            if not ok:
                continue
            why_full = f'jitter lab {time.strftime("%Y-%m-%d")}: {sig} ({scenario} {rate} Hz) - {why}; x{factor:.3g}, {reason}'
            self.write_fix(body, knob, factor, why_full)
            self.state['fixes'].append({'body': body, 'knob': knob, 'factor': factor, 'why': why_full})
            self.save()
            self.plot(base, res, f, sig, knob, factor)
            self.propagate(body, rate, scenario, f, knob, factor, why_full)
            return True
        self.state['unfixable'].append(sig)
        self.save()
        log(f'- NOT FIXED by any knob - marked; needs a look (see the jobs above)')
        return False

    def search(self, body, rate, scenario, base, f, knob, d):
        """Bisection for the gentlest factor that makes the burst go (geometric, 4 steps), then the margin"""
        good = PROBE_DOWN if d == "down" else up_limit(knob)
        bad = 1.0
        for _ in range(self.args.bisect):
            mid = float(np.sqrt(good * bad))
            res = self.trial(body, rate, scenario, self.overrides(body, knob, mid))
            ok, reason = self.judge(base, res, f)
            log(f'  - x{mid:.3g}: {"ok" if ok else "not yet"} ({reason})')
            if ok:
                good = mid
            else:
                bad = mid
        if d == 'down':
            return max(good * MARGIN, PROBE_DOWN)
        return min(good / MARGIN, up_limit(knob))

    def propagate(self, body, rate, scenario, f, knob, factor, why):
        for other in self.args.bodies:
            if other == body:
                continue
            meta = self.metas.get(other)
            if meta and f['joint'] not in meta.joints:
                continue
            base, full = self.baseline(other, rate, scenario)
            same = [g for g in base['findings'] if g['joint'] == f['joint'] and g['band'] == f['band'] and g['axis'] == f['axis']]
            if not same:
                continue
            res = self.trial(other, rate, scenario, self.overrides(other, knob, factor))
            ok, reason = self.judge(base, res, same[0])
            log(f'- propagate to {BODY_TAGS[other]}: {"applied" if ok else "not applied"} ({reason})')
            if ok:
                self.write_fix(other, knob, factor, why + f' (propagated from {BODY_TAGS[body]})')

    def plot(self, base, res, f, sig, knob, factor):
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
        except ImportError:
            return
        os.makedirs(PLOTS, exist_ok=True)
        fig, ax = plt.subplots(2, 1, figsize=(10, 6))
        for r, lab in ((base, 'before'), (res, f'after {knob} x{factor:.2g}')):
            rec = r.get('_rec') or (r.get('reps') or [{}])[0].get('_rec')
            if rec is None or f['joint'] not in rec.joints:
                continue
            xb = an.bandpass(rec.joints[f['joint']]['w'][:, f['axis']], f['lo'], f['hi'], rec.fs)
            amp, _ = an.amplitude_deg(xb, rec.fs, f['lo'])
            ax[0].plot(rec.t[:len(amp)], amp, label=lab)
        ax[0].axhline(an.THR_DEG[f['band']], color='k', ls=':', lw=1)
        ax[0].set_ylabel('wobble (deg)')
        ax[0].set_title(sig)
        ax[0].legend()
        src = f['sources']
        ax[1].bar([COMP_NAMES[c][:18] for c in src], list(src.values()))
        ax[1].set_ylabel('energy in (1/s)')
        ax[1].tick_params(axis='x', rotation=30)
        fig.tight_layout()
        fig.savefig(os.path.join(PLOTS, f"{sig.replace(' ', '_')}_{int(time.time())}.png"))
        plt.close(fig)

    # -- the loop ---------------------------------------------------------------------------------------
    def autotune(self):
        log(f'\n## autotune {time.strftime("%Y-%m-%d %H:%M")} - bodies {self.args.bodies}, rates {self.args.rates}, '
            f'scenarios {self.args.scenarios}, {self.args.reps} reps, up to {self.args.max_jobs} jobs')
        while self.state['jobs'] < self.args.max_jobs:
            worst = None
            table = []
            for body in self.args.bodies:
                for rate in self.args.rates:
                    for sc in self.args.scenarios:
                        if sc == 'net' and body in self.state['no_net']:
                            continue
                        base, full = self.baseline(body, rate, sc)
                        table.append((body, rate, sc, base))
                        for g in base['findings']:
                            sig = f"{BODY_TAGS[body]} {g['joint']} {an.AXES[g['axis']]} {g['band']}"
                            if sig in self.state['unfixable']:
                                continue
                            imp = g['score'] / max(base['duration'], 0.1)
                            if worst is None or imp > worst[0]:
                                worst = (imp, body, rate, sc, base, g)
            log('\n| body | rate | scenario | jitter | upright s | drift deg | worst burst |\n|---|---|---|---|---|---|---|')
            for body, rate, sc, b in table:
                wb = an.describe(b['findings'][0]).split(' | ')[0] if b['findings'] else '-'
                log(f"| {BODY_TAGS[body]} | {rate} | {sc} | {b['jitter']:.3f} | {b['function']['upright_s']:.1f} | "
                    f"{b['function']['drift_deg']:.1f} | {wb} |")
            if worst is None or worst[0] < self.args.stop:
                log('\nCLEAN: no sustained jitter above the threshold in any cell.')
                break
            _, body, rate, sc, base, g = worst
            res = self.trial(body, rate, sc)      # fresh recording to dig into
            same = [h for h in res['findings'] if h['joint'] == g['joint'] and h['axis'] == g['axis'] and h['band'] == g['band']]
            if not same:
                log(f"\n(burst {g['joint']} {an.AXES[g['axis']]} {g['band']} did not come back in a fresh trial - flaky; re-measuring)")
                self.state['cache'] = {k: v for k, v in self.state['cache'].items() if not k.startswith(f'{body}|{rate}|{sc}|')}
                continue
            self.fix(body, rate, sc, res, res['_rec'], same[0])
        self.save()
        log(f"\nfixes so far: {len(self.state['fixes'])}, unfixable: {self.state['unfixable']}, jobs: {self.state['jobs']}")


def mirror_files():
    """Gives every one-sided fix in the tuning files its mirror image (same factor), with the note carried over."""
    for tag in BODY_TAGS.values():
        t = read_tuning(tag)
        if not t:
            continue
        notes = {}
        p = tuning_path(tag)
        last = None
        for line in open(p, encoding='utf8'):
            line = line.strip()
            if line.startswith('# jitter lab') or (line.startswith('#') and last is None and 'lab' in line and '=' not in line):
                last = line[2:]
            elif '=' in line and not line.startswith('#'):
                k = line.split('=', 1)[0].strip()
                if last and last.startswith('jitter lab'):
                    notes[k] = last
                last = None
        added = []
        for k, v in list(t.items()):
            mk = mirror_key(k)
            if mk and mk not in t:
                t[mk] = v
                notes[mk] = (notes.get(k, '') + f' (mirrored from {k})').strip()
                added.append(f'{mk} = {v:.6g}')
        if added:
            write_tuning(tag, t, notes)
        print(f'{tag}: ' + (', '.join(added) if added else 'already symmetric'))


def noise(a):
    """The measurement noise floor: the SAME trial repeated. Conditions: built defaults vs the tuning files,
    in the fixed protocol (+ the old protocol once, for comparison)."""
    lab = Lab(keep_recordings=max(a.keep, 200))
    conds = []
    for sc in a.scenarios:
        conds.append((sc, 'tuned', {}))
        conds.append((sc, 'built', {'tuning': 0}))
    if a.legacy_check:
        conds.insert(0, ('hold', 'tuned, OLD protocol', {'legacy': True}))
    rows = []
    for sc, label, opt in conds:
        res = []
        for r in range(a.reps):
            scn, extra = SCENARIOS[sc]
            job = {'body': a.body, 'rate': a.rate, 'scenario': scn, 'duration': a.duration}
            if not opt.get('legacy'):
                job.update(PROTOCOL)
            job.update({k: v for k, v in extra.items()})
            if 'tuning' in opt:
                job['tuning'] = opt['tuning']
            jid, done = lab.run(job)
            if done.get('status') != 'ok':
                print(f'  job {jid}: {done.get("status")} {done.get("note", "")}')
                continue
            rec = Rec(lab.rec_path(jid), lab.meta_path(jid), job)
            x = an.analyse(rec)
            pel = rec.bodies['pelvis']['pos'][:, 1]
            x['sink_cm'] = float(100 * (pel[0] - np.mean(pel[-int(rec.fs):])))
            res.append(x)
            print(f'  {sc:5s} {label:20s} rep {r + 1}: job {jid} jitter {x["jitter"]:.3f}, sink {x["sink_cm"]:.1f} cm, '
                  + ', '.join(f'{f}: slide {s["slide_cm_per_s"]:.1f} cm/s flick {s["flicker_per_s"]:.1f}/s gap-share {s.get("gap_share", 0):.0%}'
                              for f, s in x['slip'].items()), flush=True)
        if res:
            rows.append((sc, label, res))

    def ms(v):
        v = np.array(v, dtype=float)
        sd = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
        return f'{np.mean(v):.3f} +- {sd:.3f} (spread {sd / max(abs(np.mean(v)), 1e-6):.0%})'

    out = [f'\n## noise floor {time.strftime("%Y-%m-%d %H:%M")} - {BODY_TAGS[a.body]}, {a.rate} Hz, {a.duration:g} s, {a.reps} reps',
           '', '| scenario | condition | jitter (mean +- sd) | sink cm | foot slide cm/s | flicker /s | slide in gaps | worst burst, per rep |',
           '|---|---|---|---|---|---|---|---|']
    for sc, label, res in rows:
        sl = [np.mean([s['slide_cm_per_s'] for s in x['slip'].values()]) for x in res if x['slip']]
        fl = [np.mean([s['flicker_per_s'] for s in x['slip'].values()]) for x in res if x['slip']]
        gs = [np.mean([s.get('gap_share', 0) for s in x['slip'].values()]) for x in res if x['slip']]
        worst = '; '.join((f"{x['findings'][0]['joint']} {an.AXES[x['findings'][0]['axis']]} {x['findings'][0]['freq']:.0f} Hz"
                           if x['findings'] else 'none') for x in res)
        out.append(f"| {sc} | {label} | {ms([x['jitter'] for x in res])} | {np.mean([x['sink_cm'] for x in res]):.1f} | "
                   f"{np.mean(sl) if sl else 0:.1f} | {np.mean(fl) if fl else 0:.1f} | {np.mean(gs) if gs else 0:.0%} | {worst} |")
    text = '\n'.join(out)
    print(text)
    with open(HISTORY, 'a', encoding='utf8') as f:
        f.write(text + '\n')


LEG_BASE = {'scenario': 'leg', 'rate': 60, 'duration': 6}
CALM = {'load_body': 1}
BAL = {'load_body': 1, 'balance': 1}
LEG_SETS = {
    'calm': [
        ('calm base: passive ankle, load as a body', CALM),
        ('engine spring', {**CALM, 'ankle': 1}),
        ('ankle locked', {**CALM, 'ankle': 2}),
        ('muscles + holding (current)', {**CALM, 'ankle': 3}),
        ('muscles, no holding', {**CALM, 'ankle': 4}),
        ('stable-PD torque', {**CALM, 'ankle': 5}),
        ('muscles as torque pair', {**CALM, 'ankle': 6}),
        ('stable-PD muscles', {**CALM, 'ankle': 7}),
        ('stable-PD muscles, torque pair', {**CALM, 'ankle': 8}),
        ('stable-PD torque, 5 deg toe-down', {**CALM, 'ankle': 5, 'target': 5}),
        ('stable-PD muscles, 5 deg toe-down', {**CALM, 'ankle': 7, 'target': 5}),
        ('grip test, passive', {**CALM, 'push': 0.5}),
    ],
    # PASSIVE ENGINE PHYSICS: no motors, no muscles - what makes the foot buzz / slide / the joint give way?
    'physics': [
        # pure contact: the foot ALONE carrying his whole weight (41.6 kg) / its own weight (1.1 kg)
        ('foot alone 41.6 kg, twin sole', {'foot_only': 1, 'foot_mass': 41.6}),
        ('foot alone 41.6 kg, single capsule', {'foot_only': 1, 'foot_mass': 41.6, 'foot_shape': 1}),
        ('foot alone 41.6 kg, box', {'foot_only': 1, 'foot_mass': 41.6, 'foot_shape': 2}),
        ('foot alone 1.1 kg, twin sole', {'foot_only': 1}),
        ('foot alone 1.1 kg, single capsule', {'foot_only': 1, 'foot_shape': 1}),
        ('foot alone 1.1 kg, box', {'foot_only': 1, 'foot_shape': 2}),
        # a RIGID leg standing on its own 1.1 kg foot (locked ankle, free to tip)
        ('rigid leg, twin sole', {**BAL, 'ankle': 2}),
        ('rigid leg, single capsule', {**BAL, 'ankle': 2, 'foot_shape': 1}),
        ('rigid leg, box', {**BAL, 'ankle': 2, 'foot_shape': 2}),
        ('rigid leg, twin sole r 3.5 cm', {**BAL, 'ankle': 2, 'sole_r': 0.035}),
        ('rigid leg, twin sole r 5 cm', {**BAL, 'ankle': 2, 'sole_r': 0.05}),
        ('rigid leg, twin sole spacing 2 cm', {**BAL, 'ankle': 2, 'sole_half': 0.02}),
        ('rigid leg, twin sole spacing 5 cm', {**BAL, 'ankle': 2, 'sole_half': 0.05}),
        ('rigid leg, twin sole length 15 cm', {**BAL, 'ankle': 2, 'sole_len': 0.15}),
        ('rigid leg, twin sole length 25 cm', {**BAL, 'ankle': 2, 'sole_len': 0.25}),
        ('rigid leg, single capsule r 5 cm', {**BAL, 'ankle': 2, 'foot_shape': 1, 'sole_r': 0.05}),
        ('rigid leg, body material', {**BAL, 'ankle': 2, 'sole_mat': 1}),
        ('rigid leg, flesh material', {**BAL, 'ankle': 2, 'sole_mat': 2}),
        ('rigid leg, WELDED ankle, twin sole', {**BAL, 'ankle': 12}),
        ('rigid leg, WELDED ankle, single capsule', {**BAL, 'ankle': 12, 'foot_shape': 1}),
        ('rigid leg, twin sole, 3.3 kg foot', {**BAL, 'ankle': 2, 'foot_mass': 3.3}),
        # free (passive) ankle, leg held upright: does the joint stretch under the contacts?
        ('free ankle, single capsule r 5 cm', {**CALM, 'foot_shape': 1, 'sole_r': 0.05}),
        ('free ankle, twin sole r 3.5 cm', {**CALM, 'sole_r': 0.035}),
        ('free ankle, hinge (passive)', {**CALM, 'ankle': 10}),
    ],
    # the PIVOT-TO-CENTRE-OF-MASS hypothesis: the ragdoll's thin twin sole and 1.1 kg foot, a rigid leg free
    # to tip; only the foot's centre of mass (shape unchanged) or the ankle pivot's height moves
    'com': [
        ('rigid leg, base (falls)', {**BAL, 'ankle': 2}),
        ('rigid leg, foot COM up 2 cm', {**BAL, 'ankle': 2, 'com_up': 0.02}),
        ('rigid leg, foot COM up 4 cm', {**BAL, 'ankle': 2, 'com_up': 0.04}),
        ('rigid leg, foot COM at the ankle', {**BAL, 'ankle': 2, 'com_up': 0.05, 'com_fwd': -0.05}),
        ('rigid leg, foot COM back 5 cm (under the ankle)', {**BAL, 'ankle': 2, 'com_fwd': -0.05}),
        ('rigid leg, ankle pivot at 5 cm', {**BAL, 'ankle': 2, 'ankle_h': 0.05}),
        ('rigid leg, ankle pivot at 3.5 cm', {**BAL, 'ankle': 2, 'ankle_h': 0.035}),
        ('rigid leg, foot COM at the ankle, sole r 5 cm', {**BAL, 'ankle': 2, 'com_up': 0.02, 'com_fwd': -0.05, 'sole_r': 0.05}),
        ('free ankle, foot COM at the ankle', {**CALM, 'com_up': 0.05, 'com_fwd': -0.05}),
        ('free ankle, base', CALM),
        ('rigid leg, foot COM at the ankle, 240 Hz', {**BAL, 'ankle': 2, 'com_up': 0.05, 'com_fwd': -0.05, 'rate': 240}),
        ('rigid leg, foot COM at the ankle, 120 Hz', {**BAL, 'ankle': 2, 'com_up': 0.05, 'com_fwd': -0.05, 'rate': 120}),
    ],
    # TERRAIN vs a STATIC BOX FLOOR: the same passive tests on both grounds
    'floor': [
        ('terrain: foot alone 1.1 kg, big capsule r 5 cm (rolls)', {'foot_only': 1, 'foot_shape': 1, 'sole_r': 0.05}),
        ('FLOOR:   foot alone 1.1 kg, big capsule r 5 cm', {'foot_only': 1, 'foot_shape': 1, 'sole_r': 0.05, 'floor': 1}),
        ('terrain: foot alone 1.1 kg, box', {'foot_only': 1, 'foot_shape': 2}),
        ('FLOOR:   foot alone 1.1 kg, box', {'foot_only': 1, 'foot_shape': 2, 'floor': 1}),
        ('terrain: foot alone 1.1 kg, twin sole', {'foot_only': 1}),
        ('FLOOR:   foot alone 1.1 kg, twin sole', {'foot_only': 1, 'floor': 1}),
        ('terrain: rigid leg, big capsule r 5 cm, 3.5/10 kg (fell)', {**BAL, 'ankle': 2, 'foot_shape': 1, 'sole_r': 0.05, 'load': 10}),
        ('FLOOR:   rigid leg, big capsule r 5 cm, 3.5/10 kg', {**BAL, 'ankle': 2, 'foot_shape': 1, 'sole_r': 0.05, 'load': 10, 'floor': 1}),
        ('terrain: rigid leg, big capsule r 5 cm, 37 kg (rocks)', {**BAL, 'ankle': 2, 'foot_shape': 1, 'sole_r': 0.05}),
        ('FLOOR:   rigid leg, big capsule r 5 cm, 37 kg', {**BAL, 'ankle': 2, 'foot_shape': 1, 'sole_r': 0.05, 'floor': 1}),
        ('terrain: rigid leg, twin thin (fell)', {**BAL, 'ankle': 2}),
        ('FLOOR:   rigid leg, twin thin', {**BAL, 'ankle': 2, 'floor': 1}),
        ('terrain: free ankle, big capsule r 5 cm', {**CALM, 'foot_shape': 1, 'sole_r': 0.05}),
        ('FLOOR:   free ankle, big capsule r 5 cm', {**CALM, 'foot_shape': 1, 'sole_r': 0.05, 'floor': 1}),
        ('FLOOR:   rigid leg, big capsule r 5 cm, 37 kg, 240 Hz', {**BAL, 'ankle': 2, 'foot_shape': 1, 'sole_r': 0.05, 'floor': 1, 'rate': 240}),
        ('FLOOR:   grip test, big capsule r 5 cm', {**CALM, 'foot_shape': 1, 'sole_r': 0.05, 'floor': 1, 'push': 0.5}),
    ],
    # SPHERE FOOT on terrain and on a box floor (the shape that has one correct contact point on anything)
    'spheres': [
        ('terrain: foot alone, 4 spheres r 2.5 cm', {'foot_only': 1, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.035}),
        ('FLOOR:   foot alone, 4 spheres r 2.5 cm', {'foot_only': 1, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.035, 'floor': 1}),
        ('terrain: foot alone 41.6 kg, 4 spheres', {'foot_only': 1, 'foot_mass': 41.6, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.035}),
        ('FLOOR:   foot alone 41.6 kg, 4 spheres', {'foot_only': 1, 'foot_mass': 41.6, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.035, 'floor': 1}),
        ('terrain: free ankle, 4 spheres', {**CALM, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.035}),
        ('FLOOR:   free ankle, 4 spheres', {**CALM, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.035, 'floor': 1}),
        ('terrain: rigid leg, 4 spheres', {**BAL, 'ankle': 2, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.035}),
        ('FLOOR:   rigid leg, 4 spheres', {**BAL, 'ankle': 2, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.035, 'floor': 1}),
        ('terrain: rigid leg, 4 spheres r 4 cm', {**BAL, 'ankle': 2, 'foot_shape': 3, 'sole_r': 0.04, 'sole_half': 0.035}),
        ('FLOOR:   rigid leg, 4 spheres r 4 cm', {**BAL, 'ankle': 2, 'foot_shape': 3, 'sole_r': 0.04, 'sole_half': 0.035, 'floor': 1}),
        ('terrain: rigid leg, 4 spheres, 3.5/10 kg', {**BAL, 'ankle': 2, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.035, 'load': 10}),
        ('FLOOR:   rigid leg, 4 spheres, 3.5/10 kg', {**BAL, 'ankle': 2, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.035, 'load': 10, 'floor': 1}),
        ('terrain: grip test, 4 spheres', {**CALM, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.035, 'push': 0.5}),
        ('FLOOR:   grip test, 4 spheres', {**CALM, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.035, 'push': 0.5, 'floor': 1}),
    ],
    # ONE RIGID BODY (the whole leg, no joints) standing free on a four-sphere sole: does contact alone let a
    # tall heavy body settle?
    'rigid': [
        ('terrain: one-body leg, 41.6 kg, sole 30 cm', {'rigid_body': 1, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.035, 'sole_len': 0.30}),
        ('FLOOR:   one-body leg, 41.6 kg, sole 30 cm', {'rigid_body': 1, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.035, 'sole_len': 0.30, 'floor': 1}),
        ('terrain: one-body leg, 41.6 kg, sole 20 cm', {'rigid_body': 1, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.035}),
        ('FLOOR:   one-body leg, 41.6 kg, sole 20 cm', {'rigid_body': 1, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.035, 'floor': 1}),
        ('terrain: one-body leg, 14.6 kg, sole 30 cm', {'rigid_body': 1, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.035, 'sole_len': 0.30, 'load': 10}),
        ('FLOOR:   one-body leg, 14.6 kg, sole 30 cm', {'rigid_body': 1, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.035, 'sole_len': 0.30, 'load': 10, 'floor': 1}),
    ],
    # ONE JOINT: four-sphere foot + one upper body (shin + load), joined at the ankle, no harness, no weld
    # WIDE SOLE (20 cm across: statically safe) - joint TYPES compared, recorded from spawn
    # HINGE CARRYING TORQUE: the hinge's limits hold the leg up (no harness)
    # MASS RATIO vs absolute load, both joint types (wide sole, free standing)
    'ratio2': [
        ('hinge: foot 7 (ratio 6)', {'foot_mass': 7, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.10, 'sole_len': 0.30, 'settle': 0, 'load_body': 2, 'harness': 0, 'ankle': 10, 'hinge_lo': 0, 'hinge_hi': 0}),
        ('hinge: foot 5.2 (ratio 8)', {'foot_mass': 5.2, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.10, 'sole_len': 0.30, 'settle': 0, 'load_body': 2, 'harness': 0, 'ankle': 10, 'hinge_lo': 0, 'hinge_hi': 0}),
        ('hinge: foot 10 (ratio 4), FLOOR', {'foot_mass': 10, 'floor': 1, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.10, 'sole_len': 0.30, 'settle': 0, 'load_body': 2, 'harness': 0, 'ankle': 10, 'hinge_lo': 0, 'hinge_hi': 0}),
        ('hinge: foot 10 (ratio 4), NARROW sole', {'foot_mass': 10, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.035, 'sole_len': 0.30, 'settle': 0, 'load_body': 2, 'harness': 0, 'ankle': 10, 'hinge_lo': 0, 'hinge_hi': 0}),
        ('hinge: foot 10, grip push 0.5', {'foot_mass': 10, 'push': 0.5, 'harness': 1, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.10, 'sole_len': 0.30, 'settle': 0, 'load_body': 2, 'ankle': 10, 'hinge_lo': 0, 'hinge_hi': 0}),
    ],
    'ratio': [
        ('6DOF: foot 1.1, upper 41.6 (ratio 38)', {'ankle': 2, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.10, 'sole_len': 0.30, 'settle': 0, 'load_body': 2, 'harness': 0}),
        ('6DOF: foot 3.3, upper 41.6 (ratio 13)', {'ankle': 2, 'foot_mass': 3.3, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.10, 'sole_len': 0.30, 'settle': 0, 'load_body': 2, 'harness': 0}),
        ('6DOF: foot 1.1, upper 14.5 (ratio 13)', {'ankle': 2, 'load': 10, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.10, 'sole_len': 0.30, 'settle': 0, 'load_body': 2, 'harness': 0}),
        ('6DOF: foot 10,  upper 41.6 (ratio 4)', {'ankle': 2, 'foot_mass': 10, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.10, 'sole_len': 0.30, 'settle': 0, 'load_body': 2, 'harness': 0}),
        ('6DOF: foot 1.1, upper 4.5 (ratio 4)', {'ankle': 2, 'load': 0.01, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.10, 'sole_len': 0.30, 'settle': 0, 'load_body': 2, 'harness': 0}),
        ('6DOF: foot 1.1 inertia x10, upper 41.6', {'ankle': 2, 'foot_inertia': 10, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.10, 'sole_len': 0.30, 'settle': 0, 'load_body': 2, 'harness': 0}),
        ('hinge: foot 1.1, upper 41.6 (ratio 38)', {'ankle': 10, 'hinge_lo': 0, 'hinge_hi': 0, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.10, 'sole_len': 0.30, 'settle': 0, 'load_body': 2, 'harness': 0}),
        ('hinge: foot 3.3, upper 41.6 (ratio 13)', {'ankle': 10, 'hinge_lo': 0, 'hinge_hi': 0, 'foot_mass': 3.3, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.10, 'sole_len': 0.30, 'settle': 0, 'load_body': 2, 'harness': 0}),
        ('hinge: foot 1.1, upper 14.5 (ratio 13)', {'ankle': 10, 'hinge_lo': 0, 'hinge_hi': 0, 'load': 10, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.10, 'sole_len': 0.30, 'settle': 0, 'load_body': 2, 'harness': 0}),
        ('hinge: foot 10,  upper 41.6 (ratio 4)', {'ankle': 10, 'hinge_lo': 0, 'hinge_hi': 0, 'foot_mass': 10, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.10, 'sole_len': 0.30, 'settle': 0, 'load_body': 2, 'harness': 0}),
        ('hinge: foot 1.1, upper 4.5 (ratio 4)', {'ankle': 10, 'hinge_lo': 0, 'hinge_hi': 0, 'load': 0.01, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.10, 'sole_len': 0.30, 'settle': 0, 'load_body': 2, 'harness': 0}),
        ('hinge: foot 1.1 inertia x10, upper 41.6', {'ankle': 10, 'hinge_lo': 0, 'hinge_hi': 0, 'foot_inertia': 10, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.10, 'sole_len': 0.30, 'settle': 0, 'load_body': 2, 'harness': 0}),
    ],
    'hingetorque': [
        ('wide:   LOCKED hinge (0..0), free standing', {'load_body': 2, 'harness': 0, 'ankle': 10, 'hinge_lo': 0, 'hinge_hi': 0, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.10, 'sole_len': 0.30, 'settle': 0}),
        ('wide:   LOCKED hinge, FLOOR', {'load_body': 2, 'harness': 0, 'ankle': 10, 'hinge_lo': 0, 'hinge_hi': 0, 'floor': 1, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.10, 'sole_len': 0.30, 'settle': 0}),
        ('wide:   LOCKED hinge, stiff limit (soft 1, bias 0.9)', {'load_body': 2, 'harness': 0, 'ankle': 10, 'hinge_lo': 0, 'hinge_hi': 0, 'hinge_soft': 1, 'hinge_bias': 0.9, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.10, 'sole_len': 0.30, 'settle': 0}),
        ('wide:   LOCKED hinge, soft limit (bias 0.1)', {'load_body': 2, 'harness': 0, 'ankle': 10, 'hinge_lo': 0, 'hinge_hi': 0, 'hinge_bias': 0.1, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.10, 'sole_len': 0.30, 'settle': 0}),
        ('wide:   hinge +-3 deg, free standing', {'load_body': 2, 'harness': 0, 'ankle': 10, 'hinge_lo': -3, 'hinge_hi': 3, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.10, 'sole_len': 0.30, 'settle': 0}),
        ('wide:   LOCKED hinge, 10 kg load', {'load_body': 2, 'harness': 0, 'ankle': 10, 'hinge_lo': 0, 'hinge_hi': 0, 'load': 10, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.10, 'sole_len': 0.30, 'settle': 0}),
        ('NARROW: LOCKED hinge, free standing', {'load_body': 2, 'harness': 0, 'ankle': 10, 'hinge_lo': 0, 'hinge_hi': 0, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.035, 'sole_len': 0.30, 'settle': 0}),
        ('wide:   locked 6DOF (reference)', {'load_body': 2, 'harness': 0, 'ankle': 2, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.10, 'sole_len': 0.30, 'settle': 0}),
    ],
    'wide': [
        ('terrain: ONE body, wide sole (control)', {'rigid_body': 1, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.10, 'sole_len': 0.30, 'settle': 0}),
        ('terrain: locked 6DOF ankle, free standing', {'load_body': 2, 'harness': 0, 'ankle': 2, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.10, 'sole_len': 0.30, 'settle': 0}),
        ('FLOOR:   locked 6DOF ankle, free standing', {'load_body': 2, 'harness': 0, 'ankle': 2, 'floor': 1, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.10, 'sole_len': 0.30, 'settle': 0}),
        ('terrain: weld ankle, free standing', {'load_body': 2, 'harness': 0, 'ankle': 12, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.10, 'sole_len': 0.30, 'settle': 0}),
        ('terrain: locked 6DOF, 10 kg foot', {'load_body': 2, 'harness': 0, 'ankle': 2, 'foot_mass': 10, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.10, 'sole_len': 0.30, 'settle': 0}),
        ('terrain: free 6DOF ankle, harness', {'load_body': 2, 'ankle': 0, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.10, 'sole_len': 0.30, 'settle': 0}),
        ('terrain: passive hinge, harness', {'load_body': 2, 'ankle': 10, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.10, 'sole_len': 0.30, 'settle': 0}),
        ('FLOOR:   passive hinge, harness', {'load_body': 2, 'ankle': 10, 'floor': 1, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.10, 'sole_len': 0.30, 'settle': 0}),
    ],
    'onejoint': [
        ('terrain: locked ankle, standing free', {'load_body': 2, 'harness': 0, 'ankle': 2, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.035, 'sole_len': 0.30}),
        ('FLOOR:   locked ankle, standing free', {'load_body': 2, 'harness': 0, 'ankle': 2, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.035, 'sole_len': 0.30, 'floor': 1}),
        ('terrain: locked ankle, 10 kg load', {'load_body': 2, 'harness': 0, 'ankle': 2, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.035, 'sole_len': 0.30, 'load': 10}),
        ('terrain: locked ankle, 3.3 kg foot', {'load_body': 2, 'harness': 0, 'ankle': 2, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.035, 'sole_len': 0.30, 'foot_mass': 3.3}),
        ('terrain: locked ankle, the knee weld back in', {'load_body': 1, 'harness': 0, 'ankle': 2, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.035, 'sole_len': 0.30}),
        ('terrain: locked ankle, the harness back in (balance)', {'load_body': 2, 'balance': 1, 'ankle': 2, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.035, 'sole_len': 0.30}),
        ('terrain: free ankle, harness holding it upright', {'load_body': 2, 'ankle': 0, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.035, 'sole_len': 0.30}),
        ('terrain: free ankle, harness, the knee weld back in', {'load_body': 1, 'ankle': 0, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.035, 'sole_len': 0.30}),
        ('terrain: hinge (passive), harness', {'load_body': 2, 'ankle': 10, 'foot_shape': 3, 'sole_r': 0.025, 'sole_half': 0.035, 'sole_len': 0.30}),
    ],
    'hinge': [
        ('HINGE passive, balance (must fall)', {**BAL, 'ankle': 10}),
        ('HINGE motor, balance', {**BAL, 'ankle': 9}),
        ('HINGE motor, other sign, balance', {**BAL, 'ankle': 9, 'hinge_sign': -1}),
        ('HINGE motor kv 25, balance', {**BAL, 'ankle': 9, 'hinge_kv': 25}),
        ('HINGE motor kv 4, balance', {**BAL, 'ankle': 9, 'hinge_kv': 4}),
        ('HINGE motor, 6 kg foot, balance', {**BAL, 'ankle': 9, 'foot_mass': 6}),
        ('HINGE motor, foot inertia x10, balance', {**BAL, 'ankle': 9, 'foot_inertia': 10}),
        ('HINGE motor, 5 deg toe-down, balance', {**BAL, 'ankle': 9, 'target': 5}),
        ('HINGE engine target-angle motor, balance', {**BAL, 'ankle': 11}),
        ('HINGE motor, not balancing (calm check)', {**CALM, 'ankle': 9}),
        ('locked 6DOF, foot inertia x10, balance', {**BAL, 'ankle': 2, 'foot_inertia': 10}),
        ('locked 6DOF, foot inertia x30, balance', {**BAL, 'ankle': 2, 'foot_inertia': 30}),
        ('calm base, response 0', {**CALM, 'response': 0}),
        ('calm base, response 1', {**CALM, 'response': 1}),
        ('calm base, response 2', {**CALM, 'response': 2}),
    ],
    'balance': [
        ('policy: standing', {'scenario': 'fsskin', 'fs_policy': 1, 'duration': 10}),
        ('policy: shoved 100 N forward', {'scenario': 'fsskin', 'fs_policy': 1, 'push': 100, 'push_t': 0.5, 'push_dir': 90}),
        ('policy: shoved 100 N back', {'scenario': 'fsskin', 'fs_policy': 1, 'push': 100, 'push_t': 0.5, 'push_dir': 270}),
        ('policy: shoved 100 N right', {'scenario': 'fsskin', 'fs_policy': 1, 'push': 100, 'push_t': 0.5, 'push_dir': 0}),
        ('policy: shoved 100 N left', {'scenario': 'fsskin', 'fs_policy': 1, 'push': 100, 'push_t': 0.5, 'push_dir': 180}),
    ],
    'ladder': [
        ('base: passive ankle, twin sole, 1.1 kg foot, load as force', {}),
        ('foot 3.3 kg (x3)', {'foot_mass': 3.3}),
        ('load as a real body', {'load_body': 1}),
        ('ankle locked', {'ankle': 2}),
        ('ankle engine spring', {'ankle': 1}),
        ('ankle muscles + holding', {'ankle': 3}),
        ('ankle muscles, no holding', {'ankle': 4}),
        ('240 Hz', {'rate': 240}),
        ('box foot', {'foot_shape': 2}),
        ('grip test: push', {'push': 0.5}),
    ],
}


def leg(a):
    lab = Lab(keep_recordings=max(a.keep, 200))
    sets = LEG_SETS[a.set_name]
    if a.only:
        sets = [sets[int(i)] for i in a.only.split(',')]
    rows = []
    for label, opt in sets:
        res = []
        for r in range(a.reps):
            job = {**LEG_BASE, 'rate': a.rate, 'duration': a.duration, **opt}
            jid, done = lab.run(job)
            if done.get('status') != 'ok':
                print(f'  {label} rep {r + 1}: job {jid} {done.get("status")} {done.get("note", "")}', flush=True)
                res.append(None)
                continue
            rec = Rec(lab.rec_path(jid), lab.meta_path(jid), job)
            m = an.leg_metrics(rec, job)
            m['jitter'] = an.analyse(rec)['jitter']
            m['flicker'] = an.slip_metrics(rec)['foot']['flicker_per_s']
            res.append(m)
            print(f"  {label} rep {r + 1}: job {jid} force {m['force_mean']:.2f}x weight (reported {m['reported']:.2f}), spread {m['force_cv']:.0%}, "
                  f"no-contact steps {m['force_zero']:.0%}, flicker {m['flicker']:.1f}/s, foot spin {m['spin_rms']:.2f} rad/s, "
                  f"bounce {m['vy_rms']:.1f} cm/s, creep {m['creep_cm_s']:.2f} cm/s, ankle jitter {m['jitter']:.2f}, "
                  f"lean max {m['lean_max']:.1f} deg, shin spin {m['shin_spin']:.2f}, ankle gap max {m['gap_mm']:.1f} mm" + (' FELL' if m['fell'] else '')
                  + (f", slips at mu {m['slip_mu']:.2f}" if m['slip_mu'] is not None else ''), flush=True)
        rows.append((label, [x for x in res if x], len(res)))

    def ms(vals, fmt):
        v = np.array([x for x in vals if x is not None and not np.isnan(x)], dtype=float)
        if not v.size:
            return '-'
        if v.size == 1:
            return fmt.format(v[0])
        return fmt.format(np.mean(v)) + ' +- ' + fmt.format(np.std(v, ddof=1))

    out = [f'\n## leg rig {time.strftime("%Y-%m-%d %H:%M")} - {a.set_name}, {a.rate} Hz base, {a.duration:g} s, {a.reps} reps', '',
           '| variant | force spread | steps under 10 % | foot spin rad/s | bounce cm/s | creep cm/s | shin spin rad/s | lean max deg | fell | force peak Hz | slips at mu |',
           '|---|---|---|---|---|---|---|---|---|---|---|']
    for label, res, n in rows:
        if not res:
            out.append(f'| {label} | failed ({n} jobs) |||||||||| ')
            continue
        g = lambda k: [x[k] for x in res]
        out.append(f"| {label} | {ms(g('force_cv'), '{:.0%}')} | {ms(g('force_zero'), '{:.0%}')} | "
                   f"{ms(g('spin_rms'), '{:.2f}')} | {ms(g('vy_rms'), '{:.1f}')} | {ms(g('creep_cm_s'), '{:.2f}')} | "
                   f"{ms(g('shin_spin'), '{:.2f}')} | {ms(g('lean_max'), '{:.1f}')} | {sum(x['fell'] for x in res)}/{len(res)} | {ms(g('force_peak_hz'), '{:.0f}')} | "
                   f"{ms(g('slip_mu'), '{:.2f}') if any(x['slip_mu'] is not None for x in res) else ''} |")
    text = chr(10).join(out)
    print(text)
    with open(HISTORY, 'a', encoding='utf8') as f:
        f.write(text + chr(10))


LEGS_BASE = {'scenario': 'legs', 'rate': 60, 'duration': 6, 'settle': 0}
HUMAN = {}                                                      # 1.1 / 3.5 / 8 / 10 + 30 kg (75 kg)
HEAVY_END = {'foot_mass': 3, 'shin_mass': 6, 'thigh_mass': 10, 'pelvis_mass': 10, 'load': 12}   # ratios <= 4 down the chain
M21 = {'pelvis_mass': 10, 'load': 12.22, 'thigh_mass': 5.56, 'shin_mass': 8.33, 'foot_mass': 12.5}   # 2:1 through every joint, 75 kg
LEGS_SETS = {
    'chain2': [
        ('LOCKED chain, 6 kg links r 2 cm (last run)', {**M21, 'hip_j': 8, 'chain_n': 3, 'link_mass': 6}),
        ('LOCKED chain, 6 kg links r 8 cm', {**M21, 'hip_j': 8, 'chain_n': 3, 'link_mass': 6, 'link_r': 0.08}),
        ('LOCKED chain, 6 kg links r 15 cm', {**M21, 'hip_j': 8, 'chain_n': 3, 'link_mass': 6, 'link_r': 0.15}),
        ('LOCKED chain, 6 kg r 8 cm, hinges 3 cm apart', {**M21, 'hip_j': 8, 'chain_n': 3, 'link_mass': 6, 'link_r': 0.08, 'link_off': 0.03}),
        ('LOCKED chain, 12 kg r 8 cm, 3 cm apart', {**M21, 'hip_j': 8, 'chain_n': 3, 'link_mass': 12, 'link_r': 0.08, 'link_off': 0.03}),
        ('LOCKED 2-chain, 6 kg r 8 cm, 3 cm apart', {**M21, 'hip_j': 8, 'link_mass': 6, 'link_r': 0.08, 'link_off': 0.03}),
        ('FREE+harness chain, 6 kg r 8 cm', {**M21, 'harness': 1, 'hip_j': 8, 'chain_n': 3, 'chain_free': 1, 'link_mass': 6, 'link_r': 0.08}),
        ('FREE+harness chain, 6 kg r 8 cm, 3 cm apart', {**M21, 'harness': 1, 'hip_j': 8, 'chain_n': 3, 'chain_free': 1, 'link_mass': 6, 'link_r': 0.08, 'link_off': 0.03}),
        ('FREE+harness chain, 6 kg r 15 cm, 3 cm apart', {**M21, 'harness': 1, 'hip_j': 8, 'chain_n': 3, 'chain_free': 1, 'link_mass': 6, 'link_r': 0.15, 'link_off': 0.03}),
        ('FREE+harness: ball-socket hips (reference)', {**M21, 'harness': 1, 'hip_j': 4}),
    ],
    'jtypes': [
        ('LOCKED, free standing: hinges (reference)', {**M21}),
        ('LOCKED: cone-twist hips', {**M21, 'hip_j': 5}),
        ('LOCKED: cone-twist everywhere', {**M21, 'hip_j': 5, 'knee_j': 5, 'ankle_j': 5}),
        ('LOCKED: hip = 2-hinge chain, 1 kg link', {**M21, 'hip_j': 8, 'link_mass': 1}),
        ('LOCKED: hip = 2-hinge chain, 6 kg link', {**M21, 'hip_j': 8, 'link_mass': 6}),
        ('LOCKED: hip = 3-hinge chain, 6 kg links', {**M21, 'hip_j': 8, 'chain_n': 3, 'link_mass': 6}),
        ('FREE + harness: hinge hips (flex only)', {**M21, 'harness': 1, 'hip_j': 3}),
        ('FREE + harness: ball-socket hips', {**M21, 'harness': 1, 'hip_j': 4}),
        ('FREE + harness: cone-twist hips (swing 30, twist 20)', {**M21, 'harness': 1, 'hip_j': 5, 'cone_swing': 30, 'cone_twist': 20}),
        ('FREE + harness: 6DOF hips, turning +-30', {**M21, 'harness': 1, 'hip_j': 6}),
        ('FREE + harness: 3-hinge chain hips, 1 kg links', {**M21, 'harness': 1, 'hip_j': 8, 'chain_n': 3, 'chain_free': 1, 'link_mass': 1}),
        ('FREE + harness: 3-hinge chain hips, 6 kg links', {**M21, 'harness': 1, 'hip_j': 8, 'chain_n': 3, 'chain_free': 1, 'link_mass': 6}),
        ('FREE + harness: ball-socket ankles, hinge hips', {**M21, 'harness': 1, 'hip_j': 3, 'ankle_j': 4}),
        ('FREE + harness: cone-twist ankles (swing 20, twist 5)', {**M21, 'harness': 1, 'ankle_j': 5, 'cone_swing': 20, 'cone_twist': 5}),
    ],
    'chain': [
        ('3:1, L 20 (95 kg)', {'pelvis_mass': 10, 'load': 30, 'thigh_mass': 6.67, 'shin_mass': 8.89, 'foot_mass': 11.85}),
        ('2.5:1, L 20 (110 kg)', {'pelvis_mass': 10, 'load': 30, 'thigh_mass': 8.0, 'shin_mass': 11.2, 'foot_mass': 15.68}),
        ('2:1 at 75 kg (foot 12.5, shin 8.33, thigh 5.56)', {'pelvis_mass': 10, 'load': 12.222222222222221, 'thigh_mass': 5.56, 'shin_mass': 8.33, 'foot_mass': 12.5}),
        ('2:1 at 75 kg, FLOOR', {'pelvis_mass': 10, 'load': 12.222222222222221, 'thigh_mass': 5.56, 'shin_mass': 8.33, 'foot_mass': 12.5, 'floor': 1}),
        ('2:1 at 75 kg, all locked 6DOF', {'pelvis_mass': 10, 'load': 12.222222222222221, 'thigh_mass': 5.56, 'shin_mass': 8.33, 'foot_mass': 12.5, 'hip_j': 1, 'knee_j': 1, 'ankle_j': 1}),
        ('2:1 at 75 kg, all welds', {'pelvis_mass': 10, 'load': 12.222222222222221, 'thigh_mass': 5.56, 'shin_mass': 8.33, 'foot_mass': 12.5, 'hip_j': 2, 'knee_j': 2, 'ankle_j': 2}),
        ('2:1 at 75 kg, narrow stance (hip_half 0.06)', {'pelvis_mass': 10, 'load': 12.222222222222221, 'thigh_mass': 5.56, 'shin_mass': 8.33, 'foot_mass': 12.5, 'hip_half': 0.06}),
    ],
    # LOAD THROUGH EACH JOINT <= k x the body below it: masses GROW toward the ground (per leg: L = half the pelvis)
    'bottomheavy': [
        ('4:1 through every joint (thigh 5, shin 6.3, foot 7.8; 79 kg)', {'thigh_mass': 5, 'shin_mass': 6.3, 'foot_mass': 7.8}),
        ('4:1, FLOOR', {'thigh_mass': 5, 'shin_mass': 6.3, 'foot_mass': 7.8, 'floor': 1}),
        ('4:1, all locked 6DOF', {'thigh_mass': 5, 'shin_mass': 6.3, 'foot_mass': 7.8, 'hip_j': 1, 'knee_j': 1, 'ankle_j': 1}),
        ('2:1 through every joint (thigh 10, shin 15, foot 22.5; 135 kg)', {'thigh_mass': 10, 'shin_mass': 15, 'foot_mass': 22.5}),
        ('4:1, light upper body (pelvis 10 + 10: thigh 2.5, shin 3.1, foot 3.9)', {'load': 10, 'thigh_mass': 2.5, 'shin_mass': 3.1, 'foot_mass': 3.9}),
        ('only the FOOT heavy (foot 9, rest human)', {'foot_mass': 9}),
        ('4:1, harness (reference)', {'thigh_mass': 5, 'shin_mass': 6.3, 'foot_mass': 7.8, 'harness': 1}),
    ],
    # PASSIVE pelvis-down, standing free: which joint TYPE and which MASSES keep the engine still
    'first': [
        ('human masses, all locked hinges', {**HUMAN}),
        ('human masses, all locked hinges, FLOOR', {**HUMAN, 'floor': 1}),
        ('human masses, all locked 6DOF', {**HUMAN, 'hip_j': 1, 'knee_j': 1, 'ankle_j': 1}),
        ('human masses, all welds', {**HUMAN, 'hip_j': 2, 'knee_j': 2, 'ankle_j': 2}),
        ('human masses, hinges, ankles 6DOF', {**HUMAN, 'ankle_j': 1}),
        ('ratio-safe masses, all locked hinges', {**HEAVY_END}),
        ('ratio-safe masses, all locked 6DOF', {**HEAVY_END, 'hip_j': 1, 'knee_j': 1, 'ankle_j': 1}),
        ('human masses, hinges, harness (reference)', {**HUMAN, 'harness': 1}),
    ],
}


def legs(a):
    lab = Lab(keep_recordings=max(a.keep, 200))
    sets = LEGS_SETS[a.set_name]
    if a.only:
        sets = [sets[int(i)] for i in a.only.split(',')]
    cols = [('force spread', 'force_cv', '{:.0%}'), ('foot spin rad/s', 'spin_rms', '{:.2f}'), ('foot bounce cm/s', 'vy_rms', '{:.1f}'),
            ('foot creep cm/s', 'creep_cm_s', '{:.2f}'), ('pelvis spin', 'pelvis_spin', '{:.2f}'), ('pelvis bounce', 'pelvis_vy', '{:.1f}'),
            ('lean max deg', 'lean_max', '{:.1f}'), ('gap ankle/knee/hip mm', None, None), ('fell', 'fell', None), ('force peak Hz', 'force_peak_hz', '{:.0f}')]
    out = [chr(10) + f'## legs rig {time.strftime("%Y-%m-%d %H:%M")} - {a.set_name}, {a.rate} Hz, {a.duration:g} s', '',
           '| variant | ' + ' | '.join(c[0] for c in cols) + ' |', '|---|' + '---|' * len(cols)]
    for label, opt in sets:
        job = {**LEGS_BASE, 'rate': a.rate, 'duration': a.duration, **opt}
        jid, done = lab.run(job)
        if done.get('status') != 'ok':
            print(f'  {label}: job {jid} {done.get("status")} {done.get("note", "")}', flush=True)
            out.append(f'| {label} | {done.get("status")} |' + ' |' * (len(cols) - 1))
            continue
        rec = Rec(lab.rec_path(jid), lab.meta_path(jid), job)
        m = an.legs_metrics(rec, lab.rec_path(jid))
        cells = []
        for _, k, fmt in cols:
            if k is None:
                cells.append(f"{m['gap_ankle_mm']:.1f} / {m['gap_knee_mm']:.1f} / {m['gap_hip_mm']:.1f}")
            elif k == 'fell':
                cells.append('FELL' if m['fell'] else '')
            else:
                cells.append(fmt.format(m[k]))
        print(f'  {label}: job {jid} ' + ', '.join(f'{c[0]} {v}' for c, v in zip(cols, cells)), flush=True)
        out.append(f'| {label} | ' + ' | '.join(cells) + ' |')
    text = chr(10).join(out)
    print(text)
    with open(HISTORY, 'a', encoding='utf8') as f:
        f.write(text + chr(10))


def fsbench(a):
    """Script FEATHERSTONE cost per step (upper bound: unoptimised), and what that means per ragdoll at 60 Hz."""
    lab = Lab(keep_recordings=200)
    print('| joints | steps timed | ms per step | ms per 60 Hz tick at 1 / 4 / 8 substeps | ragdolls in 2 ms at 4 substeps |')
    print('|---|---|---|---|---|')
    for n in a.links:
        jid, done = lab.run({'scenario': 'fsbench', 'rate': 60, 'links': n, 'passes': a.passes, 'duration': 1})
        note = done.get('note', '')
        if done.get('status') != 'ok' or 'per_step_ms' not in note:
            print(f'| {n} | failed: {done.get("status")} {note} |||')
            continue
        kv = note.split()
        d = {kv[i]: kv[i + 1] for i in range(1, len(kv) - 1, 2)}
        total = float(d['total_ms']); per = total / max(a.passes, 1)
        print(f"| {n} | {a.passes} | {per:.3f} | {per:.2f} / {4 * per:.2f} / {8 * per:.2f} | {2 / max(4 * per, 1e-6):.1f} |   (q {d['q_last']}, qd {d['qd_last']})", flush=True)


FS_SETS = {
    # FRICTION sanity: the limp ragdoll sliding at 3 m/s, game solver vs Python (BUGS.md: impacts / sinking
    # stop bodies dead). Same physics both sides = same slide; the drop / sink cases show the impact friction
    'friction': [
        ('limp, sliding 3 m/s, mu 1.0', {'limp': 1, 'vx': 3, 'mu': 1.0, 'duration': 4}),
        ('limp, sliding 3 m/s, mu 0.6', {'limp': 1, 'vx': 3, 'mu': 0.6, 'duration': 4}),
        ('limp, sliding 3 m/s, dropped 10 cm', {'limp': 1, 'vx': 3, 'mu': 1.0, 'drop': 0.1, 'duration': 4}),
        ('limp, sliding 3 m/s, starts sunk 1 cm', {'limp': 1, 'vx': 3, 'mu': 1.0, 'sink': 0.01, 'duration': 4}),
        ('limp, sliding 3 m/s, sunk 2 cm, OLD lagged law', {'limp': 1, 'vx': 3, 'mu': 1.0, 'sink': 0.02, 'lagged': 1, 'duration': 4}),
        ('limp, sliding 3 m/s, mu 0.6, NO body damping', {'limp': 1, 'vx': 3, 'mu': 0.6, 'lin_damp': 0, 'ang_damp': 0, 'duration': 4}),
    ],
    # the soldier with the TRAINED balance policy (fs_train.py -> fs_export_policy.py)
    'balance': [
        ('policy: standing 10 s', {'scenario': 'fsskin', 'fs_policy': 1, 'duration': 10}),
        ('policy: shoved 100 N forward', {'scenario': 'fsskin', 'fs_policy': 1, 'push': 100, 'push_t': 0.5, 'push_dir': 90, 'duration': 8}),
        ('policy: shoved 100 N back', {'scenario': 'fsskin', 'fs_policy': 1, 'push': 100, 'push_t': 0.5, 'push_dir': 270, 'duration': 8}),
        ('policy: shoved 100 N right', {'scenario': 'fsskin', 'fs_policy': 1, 'push': 100, 'push_t': 0.5, 'push_dir': 0, 'duration': 8}),
        ('policy: shoved 100 N left', {'scenario': 'fsskin', 'fs_policy': 1, 'push': 100, 'push_t': 0.5, 'push_dir': 180, 'duration': 8}),
    ],
    # the soldier with the TRAINED balance policy (fs_train.py -> fs_export_policy.py)
    # OUR solver running the real soldier's ragdoll (built from his bones), skin posed from it
    'skin': [
        ('soldier: holding his take-over pose', {'scenario': 'fsskin'}),
        ('soldier: LIMP collapse', {'scenario': 'fsskin', 'limp': 1, 'duration': 8}),
        ('soldier: pushed 300 N (falls, rests?)', {'scenario': 'fsskin', 'push': 300, 'duration': 10}),
    ],
    'self': [
        ('stand (self-collision on)', {}),
        ('legs driven 25 deg into each other', {'legs_in': 25}),
        ('legs into each other, self-collision OFF', {'legs_in': 25, 'self_k': 0}),
        ('right arm driven across the chest', {'arm_cross': 1}),
        ('LIMP collapse', {'limp': 1, 'duration': 8}),
        ('LIMP collapse, self-collision OFF', {'limp': 1, 'duration': 8, 'self_k': 0}),
        ('pushed 300 N (falls, rests?)', {'push': 300, 'duration': 10}),
    ],
    'first': [
        ('stand: 80.6 kg, 1.1 kg feet', {}),
        ('stand: feet 12.5 kg', {'foot_mass': 12.5}),
        ('stand: upper body x2', {'upper': 2}),
        ('stand: stiff joints x10', {'gain': 10}),
        ('stand: stiff ground 2e6', {'k_n': 2e6, 'c_n': 10000, 'k_t': 1e6, 'c_t': 6000}),
        ('dropped 5 cm onto his feet', {'drop': 0.05}),
        ('pushed 300 N, 0.1 s (falls, then rests?)', {'push': 300, 'duration': 10}),
        ('LIMP collapse (comes to rest?)', {'limp': 1, 'duration': 8}),
    ],
}


def fs_metrics(csv, push=False, h=1 / 60):
    import pandas as pd
    df = pd.read_csv(csv).apply(pd.to_numeric, errors='coerce').dropna()
    names = [c[:-2] for c in df.columns if c.endswith('.x')]
    com = np.stack([df[[f'{n}.x', f'{n}.y', f'{n}.z']].to_numpy() for n in names], axis=1)
    F = df['fy'].to_numpy()
    n = len(df)
    k0 = int((3.5 if push else 0.5) / h)
    vel = np.diff(com, axis=0) / h
    feet = [names.index('footL'), names.index('footR')]
    fv = vel[k0:, feet]
    last = vel[-int(2 / h):]
    return {'force_cv': float(np.std(F[k0:]) / max(np.mean(F[k0:]), 1e-6)),
            'foot_v_cm': float(100 * np.sqrt(np.mean(fv ** 2))),
            'foot_vy_cm': float(100 * np.sqrt(np.mean(fv[..., 1] ** 2))),
            'pelvis_v_cm': float(100 * np.sqrt(np.mean(vel[k0:, 0] ** 2))),
            'rest_v_cm': float(100 * np.sqrt(np.mean(last ** 2))),
            'rest_max_cm': float(100 * np.max(np.abs(last))),
            'pelvis_y': float(com[-1, 0, 1] - np.min(com[0, :, 1]) + 0.0),
            'com': com, 'names': names}


def fsrag(a):
    """our Featherstone ragdoll IN ENGINE, each case beside the Python reference (fs_ref.py, same model)"""
    import fs_ref
    lab = Lab(keep_recordings=200)
    sets = FS_SETS[a.set_name]
    if a.only:
        sets = [sets[int(i)] for i in a.only.split(',')]
    out = [chr(10) + f'## fs ragdoll {time.strftime("%Y-%m-%d %H:%M")} - {a.set_name}', '',
           '| case | force spread | foot speed cm/s | foot bounce cm/s | pelvis speed cm/s | speed rms last 2 s cm/s (max) | ms per step (burst) | vs Python: max pelvis diff mm | self overlap at end mm |',
           '|---|---|---|---|---|---|---|---|---|']
    for label, opt in sets:
        dur = opt.get('duration', 6)
        job = {'scenario': 'fsrag', 'rate': 60, 'duration': dur, **opt}
        jid, done = lab.run(job)
        note = done.get('note', '')
        if done.get('status') != 'ok':
            out.append(f'| {label} | {done.get("status")} {note} |||||||')
            print(out[-1], flush=True)
            continue
        kv = note.split()
        ms = float(kv[kv.index('burst300_ms') + 1]) / 300 if 'burst300_ms' in kv else float('nan')
        spen = float(kv[kv.index('self_pen_mm') + 1]) if 'self_pen_mm' in kv else float('nan')
        m = fs_metrics(lab.rec_path(jid), push=bool(opt.get('push')))
        spen = float(kv[kv.index('self_pen_mm') + 1]) if 'self_pen_mm' in kv else float('nan')
        if opt.get('scenario') == 'fsskin':
            row = (f"| {label} | {m['force_cv']:.3%} | {m['foot_v_cm']:.4f} | {m['foot_vy_cm']:.4f} | {m['pelvis_v_cm']:.3f} | "
                   f"{m['rest_v_cm']:.4f} ({m['rest_max_cm']:.3f}) | - | (his own model) | {spen:.1f} |")
            out.append(row)
            print(row, flush=True)
            continue
        # the reference, same case
        kw = {'foot_mass': opt.get('foot_mass', 1.1), 'scale_upper': opt.get('upper', 1.0)}
        links = fs_ref.build_20body(np.float32, kw['foot_mass'], kw['scale_upper'])
        if not opt.get('limp'):
            fs_ref.set_gains(links, opt.get('gain', 1.0), opt.get('ankle'))
        ckw = {k: opt[k] for k in ('k_n', 'c_n', 'k_t', 'c_t', 'mu', 'self_k', 'self_c', 'lin_damp', 'ang_damp') if k in opt}
        sim = fs_ref.Sim(links, np.float32, 1 / 60, coulomb='lagged' if opt.get('lagged') else 'exact',
                         momentum_fix=not opt.get('nomomfix'), energy_fix=not opt.get('noenfix'), **ckw)
        ix = {l.name: i for i, l in enumerate(links)}
        import fs_self
        if opt.get('legs_in'):
            sim.qt[ix['thighL']] = fs_self.qfromvec([0, 0, np.radians(opt['legs_in'])])
            sim.qt[ix['thighR']] = fs_self.qfromvec([0, 0, -np.radians(opt['legs_in'])])
        if opt.get('arm_cross'):
            sim.qt[ix['upperArmR']] = fs_self.qfromvec([-1.3, 0, -1.0])
            sim.qt[ix['foreArmR']] = np.float32(-1.6)
            links[ix['upperArmR']].kp *= 3
            links[ix['upperArmR']].kd *= 3
        if opt.get('drop'):
            sim.q[0][1] = sim.q[0][1] + np.float32(opt['drop'])
        if opt.get('sink'):
            sim.q[0][1] = sim.q[0][1] - np.float32([0, opt['sink'], 0])
        if opt.get('vx'):
            sim.qd[0][3:] = np.array([opt['vx'], 0, 0], dtype=np.float32)
        steps = len(m['com'])
        py = []
        for k in range(steps):
            t = k / 60
            sim.ext[3][:3] = np.array([0, 0, opt['push']], dtype=np.float32) if opt.get('push') and 2.0 <= t < 2.1 else 0
            sim.step()
            py.append(sim.world_points()[0])
        py = np.array(py, float)
        eng = m['com'][:, 0, :].copy()
        eng -= eng[0] - py[0]                      # same start (the engine stands him on the terrain)
        diff = 1000 * float(np.max(np.linalg.norm(eng - py, axis=1)))
        row = (f"| {label} | {m['force_cv']:.3%} | {m['foot_v_cm']:.4f} | {m['foot_vy_cm']:.4f} | {m['pelvis_v_cm']:.3f} | "
               f"{m['rest_v_cm']:.4f} ({m['rest_max_cm']:.3f}) | {ms:.3f} | {diff:.2f} | {spen:.1f} |")
        out.append(row)
        print(row, flush=True)
        if opt.get('vx'):
            slide = (f"|   slide ({opt['vx']} m/s): game {eng[-1, 0] - eng[0, 0]:.2f} m, Python {py[-1, 0] - py[0, 0]:.2f} m"
                     f" (pelvis, along x) ||||||||")
            out.append(slide)
            print(slide, flush=True)
    text = chr(10).join(out)
    print(text)
    with open(HISTORY, 'a', encoding='utf8') as f:
        f.write(text + chr(10))


UNARMED = '{2F912ED6E399FF47}Prefabs/Characters/Factions/BLUFOR/US_Army/Character_US_Unarmed.et'
PISTOL = '{42A502E3BB727CEB}Prefabs/Characters/Factions/BLUFOR/US_Army/Character_US_HeliPilot.et'
RIFLE = '{6058AB54781A0C52}Prefabs/Characters/Factions/BLUFOR/US_Army/Character_US_AMG.et'   # a rifleman kit; the lab log says 'NO rifle' if not
MOCAP_API = 13          # the Workbench build the recorder needs (ARAG_JitterLab.API): reference limits per its bend
MOCAP_CLIPS = [
    ('idle', {'motion': 0, 'duration': 6, 'make_ref': 1}),   # FIRST; --capture_idle: its model -> $profile:ARAG_FsRefIdle.txt (symmetric_ref.py's source)
    ('walk_fwd', {'motion': 1, 'speed': 1, 'duration': 6}),
    ('walk_back', {'motion': 2, 'speed': 1, 'duration': 6}),
    ('side_left', {'motion': 3, 'speed': 1, 'duration': 6}),
    ('side_right', {'motion': 4, 'speed': 1, 'duration': 6}),
    ('stance_cycle', {'motion': 5, 'duration': 8}),     # stand -> crouch -> prone -> back up
    ('turn', {'motion': 6, 'turn_rate': 60, 'duration': 6}),
    ('walk_stop', {'motion': 7, 'speed': 1, 'duration': 6}),
    ('jump', {'motion': 9, 'duration': 6}),
    ('sprint_fwd', {'motion': 1, 'speed': 3, 'duration': 5}),     # the game sprints forward only
    # ACCELERATION: one smooth forward clip, walk -> run -> sprint (speed ramp rt/rv knots, recorder API 13)
    ('accel_fwd', {'motion': 1, 'speed': 1, 'duration': 12, 'rt0': 1.5, 'rv0': 1, 'rt1': 4.5, 'rv1': 2, 'rt2': 6.5, 'rv2': 2,
                   'rt3': 9.5, 'rv3': 3}),
] + [(f'run_{d}', {'motion': m, 'speed': 2, 'duration': 5}) for d, m in (('fwd', 1), ('back', 2), ('left', 3), ('right', 4))]
# CROUCH + TRANSITIONS (scripted motion 20: start stance, one stance switch at stance_t, walking over [move_t0, move_t1))
_DIRS = (('fwd', 1), ('back', 2), ('left', 3), ('right', 4))
MOCAP_CLIPS += [('crouch_idle', {'motion': 20, 'stance0': 1, 'duration': 6})]
MOCAP_CLIPS += [(f'crouch_{d}', {'motion': 20, 'stance0': 1, 'move': m, 'speed': 1, 'duration': 6}) for d, m in _DIRS]
MOCAP_CLIPS += [(f'crouch_stop_{d}', {'motion': 20, 'stance0': 1, 'move': m, 'move_t0': 1, 'move_t1': 3, 'speed': 1, 'duration': 6})
                for d, m in _DIRS]
MOCAP_CLIPS += [(f'walk_stop_{d}', {'motion': 20, 'stance0': 0, 'move': m, 'move_t0': 1, 'move_t1': 3, 'speed': 1, 'duration': 6})
                for d, m in _DIRS[1:]]
MOCAP_CLIPS += [('crouch_down', {'motion': 20, 'stance0': 0, 'stance_t': 1.5, 'duration': 5}),
                ('stand_up', {'motion': 20, 'stance0': 1, 'stance_t': 1.5, 'duration': 5}),
                ('walk_crouch', {'motion': 20, 'stance0': 0, 'stance_t': 2, 'move': 1, 'speed': 1, 'duration': 6}),
                ('crouchwalk_stand', {'motion': 20, 'stance0': 1, 'stance_t': 2, 'move': 1, 'speed': 1, 'duration': 6})]
CROUCH_DYN = 0.4      # the crouch HEIGHT (dynamic stance): 0.4 = the game reports CROUCH, pelvis 0.45 m (ForceStance alone did nothing)
MOCAP_CLIPS = [(n, {**o, 'dyn': CROUCH_DYN} if o.get('motion') == 20 else o) for n, o in MOCAP_CLIPS]
CROUCH_SET = [n for n, o in MOCAP_CLIPS if o.get('motion') == 20]
# Every clip is named by what he holds. UNARMED = the US unarmed soldier, for EVERY motion (the director's own soldier
# is unarmed too, so un-suffixed clips would only duplicate these). idle__unarmed is first and builds the reference model.
_BASE = MOCAP_CLIPS
_WV = ('idle', 'walk_fwd', 'walk_back', 'side_left', 'side_right', 'walk_stop', 'jump', 'run_fwd', 'sprint_fwd')
MOCAP_CLIPS = [(f'{n}__unarmed', {**o, 'prefab': UNARMED}) for n, o in _BASE]
# PISTOL: the walking set with a pistol in hand (a heli pilot, his sidearm)
MOCAP_CLIPS += [(f'{n}__pistol', {**o, 'prefab': PISTOL, 'weapon': 'pistol'}) for n, o in _BASE if n in _WV]
# RIFLE: a US assistant MG with his rifle in hand (most soldiers in game carry one). The walking set without the jump
# (the jump clips swing past range) plus the whole crouch / transition set
RIFLE_NEW = [f'{n}__rifle' for n, o in _BASE if (n in _WV and n != 'jump') or n in CROUCH_SET]
MOCAP_CLIPS += [(f'{n}__rifle', {**o, 'prefab': RIFLE, 'weapon': 'rifle'}) for n, o in _BASE if f'{n}__rifle' in RIFLE_NEW]
MOCAP_CLIPS = [(n, {k: v for k, v in o.items() if not (k == 'make_ref' and n != 'idle__unarmed')}) for n, o in MOCAP_CLIPS]


def mocap(a):
    """record reference motion: a ghost soldier animates, his pose in OUR joint coordinates, 60 Hz"""
    import shutil
    import pandas as pd
    lab = Lab(keep_recordings=400)
    lab.wait_api(MOCAP_API)     # never record on an older Workbench build
    # training holds while Workbench records (every run that is not paused already); resumed at the end
    paused = []
    for d in os.listdir('.'):
        if d.startswith(('amp', 'track_')) and os.path.exists(os.path.join(d, 'latest.pt')) and not os.path.exists(os.path.join(d, 'PAUSE')):
            open(os.path.join(d, 'PAUSE'), 'w').close()
            paused.append(os.path.join(d, 'PAUSE'))
    if paused:
        print('training PAUSED while recording: ' + ', '.join(os.path.dirname(f) for f in paused), flush=True)
    try:
        _mocap_clips(a, lab)
    finally:
        for f in paused:
            if os.path.exists(f):
                os.remove(f)
        if paused:
            print('training resumed', flush=True)


def _mocap_clips(a, lab):
    import shutil
    import pandas as pd
    if os.path.isdir('mocap') and not a.only:
        # the previous clips are kept: mocap_archive/<date_time>/
        arch = os.path.join('mocap_archive', time.strftime('%Y%m%d_%H%M%S'))
        shutil.copytree('mocap', arch)
        print('previous clips archived to', arch)
    os.makedirs('mocap', exist_ok=True)
    if a.only == 'stand':           # the standing training set + the acceleration clip
        import clip_sets
        want = list(clip_sets.SETS['stand_unarmed']) + ['accel_fwd__unarmed']
    else:
        want = RIFLE_NEW if a.only == 'rifle' else (a.only.split(',') if a.only else None)   # --only rifle: the rifle set
    clips = MOCAP_CLIPS if not want else [c for c in MOCAP_CLIPS if c[0] in want]
    if not getattr(a, 'capture_idle', False):
        # the reference (symmetric) model is built by symmetric_ref.py, never by the game: no raw capture unless asked
        clips = [(n, {k: v for k, v in o.items() if k != 'make_ref'}) for n, o in clips]
    print('recording in the SYMMETRIC reference model (ARAG_FsRefSym.txt)', flush=True)
    if a.only:
        # the clips about to be overwritten are kept: mocap_archive/<date_time>/
        old = [f for n, _ in clips for f in (n + '.csv', n + '_model.txt', n + '_weapon.txt') if os.path.exists(os.path.join('mocap', f))]
        if old:
            arch = os.path.join('mocap_archive', time.strftime('%Y%m%d_%H%M%S'))
            os.makedirs(arch, exist_ok=True)
            for f in old:
                shutil.copy2(os.path.join('mocap', f), os.path.join(arch, f))
            print(f'{len(old)} files about to be re-recorded archived to', arch)
    print('| clip | frames | frame-0 largest joint angle deg | root moved m | mean ghost speed m/s | root height m (min / max) |')
    print('|---|---|---|---|---|---|')
    for name, opt in clips:
        job = {'scenario': 'mocap', 'rate': 60, **opt}
        jid, done = lab.run(job)
        if done.get('status') != 'ok':
            print(f'| {name} | {done.get("status")} {done.get("note", "")} |||||', flush=True)
            continue
        dst = os.path.join('mocap', name + '.csv')
        shutil.copy(lab.rec_path(jid), dst)
        shutil.copy(os.path.join(lab.dir, 'fs_model.txt'), os.path.join('mocap', name + '_model.txt'))
        # what he held (the recorder's note: "weapon <type 0/1/2> kg <weight>")
        mw = re.search(r'weapon (\d) kg ([0-9.]+)', done.get('note', ''))
        if mw:
            with open(os.path.join('mocap', name + '_weapon.txt'), 'w') as fw:
                fw.write(f'type {mw.group(1)} kg {mw.group(2)}' + chr(10))
        if opt.get('make_ref'):
            # a NEW raw capture of his idle stance: the soles level on the ground of his (lopsided) stance - make
            # both feet the same (symmetric_soles.py); symmetric_ref.py builds the reference model from it
            import symmetric_soles
            prof = os.path.join(os.path.dirname(lab.dir), 'ARAG_FsRefIdle.txt')
            symmetric_soles.fix(prof)
            print('NEW idle capture ($profile:ARAG_FsRefIdle.txt): python symmetric_ref.py rebuilds the reference model from it', flush=True)
        df = pd.read_csv(dst)
        r0 = df.iloc[0]
        worst = 0.0
        for c in df.columns:
            if c.endswith('.qw') and not c.startswith('root'):
                worst = max(worst, float(np.degrees(2 * np.arccos(np.clip(abs(r0[c]), 0, 1)))))
            elif c.endswith('.a'):
                worst = max(worst, float(np.degrees(abs(r0[c]))))
        moved = float(np.hypot(df['root.px'].iloc[-1] - r0['root.px'], df['root.pz'].iloc[-1] - r0['root.pz']))
        held = f'weapon {mw.group(1)} ({mw.group(2)} kg)' if mw else 'weapon ?'
        print(f"| {name} | {len(df)} | {worst:.1f} | {moved:.2f} | {df['ghost.speed'].mean():.2f} | {df['root.py'].min():.3f} / {df['root.py'].max():.3f} | {held} |", flush=True)


def parse_sets(sets):
    out = {}
    for s in sets or []:
        k, v = s.split('=', 1)
        out[k.strip()] = float(v)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('once')
    p.add_argument('--body', type=int, default=1)
    p.add_argument('--rate', type=int, default=240)
    p.add_argument('--scenario', default='hold')
    p.add_argument('--duration', type=float, default=6)
    p.add_argument('--knee', type=float, default=0)
    p.add_argument('--set', action='append')
    p.add_argument('--keep', type=int, default=40)
    p = sub.add_parser('analyse')
    p.add_argument('id', type=int)
    p = sub.add_parser('status')
    p = sub.add_parser('selftest')
    p = sub.add_parser('mirror')
    p = sub.add_parser('leg', help='the knee-down rig: foot vs ground, one change at a time')
    p.add_argument('--set-name', default='ladder')
    p.add_argument('--only', default='', help='comma list of variant numbers (0 = base)')
    p.add_argument('--rate', type=int, default=60)
    p.add_argument('--duration', type=float, default=6)
    p.add_argument('--reps', type=int, default=3)
    p.add_argument('--keep', type=int, default=200)
    p = sub.add_parser('legs', help='the pelvis-down rig: two legs, passive')
    p.add_argument('--set-name', default='first')
    p.add_argument('--only', default='')
    p.add_argument('--rate', type=int, default=60)
    p.add_argument('--duration', type=float, default=6)
    p.add_argument('--keep', type=int, default=200)
    p = sub.add_parser('fsbench', help='script Featherstone step cost')
    p.add_argument('--links', default='12,36,60')
    p.add_argument('--passes', type=int, default=200)
    p = sub.add_parser('fsrag', help='our Featherstone ragdoll in engine vs the Python reference')
    p.add_argument('--set-name', default='first')
    p.add_argument('--only', default='')
    p = sub.add_parser('mocap', help='record reference motion from a ghost soldier (our joint coordinates)')
    p.add_argument('--only', default='', help="comma list of clips, 'rifle' (the rifle set) or 'stand' (stand_unarmed + accel_fwd)")
    p.add_argument('--capture_idle', action='store_true', help="idle__unarmed also saves the raw idle-stance model ($profile:ARAG_FsRefIdle.txt) symmetric_ref.py builds the reference from")
    p = sub.add_parser('noise')
    p.add_argument('--body', type=int, default=0)
    p.add_argument('--rate', type=int, default=60)
    p.add_argument('--scenarios', default='hold,plant')
    p.add_argument('--reps', type=int, default=5)
    p.add_argument('--duration', type=float, default=6)
    p.add_argument('--keep', type=int, default=200)
    p.add_argument('--legacy-check', action='store_true', help='also run the old protocol (animated start stance) once over')
    p = sub.add_parser('autotune')
    p.add_argument('--bodies', default='1,2,0')
    p.add_argument('--rates', default='60,120,240')
    p.add_argument('--scenarios', default='hold,plant', help='hold, plant (feet carry the weight), limp; stand/net need a net that stands')
    p.add_argument('--legacy', action='store_true', help='old protocol: animated start stance')
    p.add_argument('--duration', type=float, default=6)
    p.add_argument('--knee', type=float, default=0)
    p.add_argument('--reps', type=int, default=3)
    p.add_argument('--bisect', type=int, default=4)
    p.add_argument('--max-jobs', type=int, default=400)
    p.add_argument('--stop', type=float, default=0.01, help='stop when the worst burst scores below this (deg)')
    p.add_argument('--keep', type=int, default=40)
    p.add_argument('--fresh', action='store_true', help='forget the cached measurements / unfixable list')
    a = ap.parse_args()

    if a.cmd == 'status':
        st, age = Lab().status()
        print('no heartbeat yet' if st is None else f'heartbeat {age:.1f} s ago: {st}')
    elif a.cmd == 'selftest':
        import selftest
        sys.exit(selftest.main())
    elif a.cmd == 'analyse':
        lab = Lab()
        rec = Rec(lab.rec_path(a.id), lab.meta_path(a.id))
        print(an.summary(an.analyse(rec), top=12))
    elif a.cmd == 'once':
        lab = Lab(keep_recordings=a.keep)
        scn, extra = SCENARIOS.get(a.scenario, (a.scenario, {}))
        job = {'body': a.body, 'rate': a.rate, 'scenario': scn, 'duration': a.duration, **PROTOCOL, **extra}
        if a.knee > 0:
            job['knee'] = a.knee
        job.update(parse_sets(a.set))
        jid, done = lab.run(job)
        print(f'job {jid}: {done}')
        if done.get('status') == 'ok':
            rec = Rec(lab.rec_path(jid), lab.meta_path(jid), job)
            print(an.summary(an.analyse(rec), top=12))
    elif a.cmd == 'leg':
        leg(a)
    elif a.cmd == 'legs':
        legs(a)
    elif a.cmd == 'mocap':
        mocap(a)
    elif a.cmd == 'fsrag':
        fsrag(a)
    elif a.cmd == 'fsbench':
        a.links = [int(x) for x in a.links.split(',')]
        fsbench(a)
    elif a.cmd == 'mirror':
        mirror_files()
    elif a.cmd == 'noise':
        a.scenarios = a.scenarios.split(',')
        noise(a)
    elif a.cmd == 'autotune':
        a.bodies = [int(x) for x in a.bodies.split(',')]
        a.rates = [int(x) for x in a.rates.split(',')]
        a.scenarios = a.scenarios.split(',')
        Tuner(a).autotune()


if __name__ == '__main__':
    main()
