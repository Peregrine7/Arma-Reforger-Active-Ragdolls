"""SPLIT: small student nets that each take as many clips as they can hold, in turn (Obsidian: Training Plan).

Net 1 trains (DAgger from the teacher, as fs_student) on every clip. Every eval scores each clip against the TEACHER:
  a clip is HELD when he stays up >= KEEP x the teacher's time on it and his success is at most SLACK below the
  teacher's (SLACK = one take-over of the eval's 8).
After SETTLE iterations, and every DROP_EVERY after a change, the worst clip of its pool that is not held goes to the
REST pile. A rest clip it holds anyway (2 evals running, not trained on) comes back, once. The net is DONE when its
whole pool is held 2 evals running (or after MAX_NET iterations: the clips not held go to the rest). Net 2 starts from
net 1's weights on the rest, and so on until nothing is left. The number of nets comes out of this.
SURPASS: a net that holds its whole pool does not stop there. Every SURPASS_EVERY iterations it gives up the clip it is
furthest behind the teacher on, judged by the slope of its mean success over the clips it keeps (before vs after the
give-up): it goes on while that still pays, and when the slope evens out the last clip comes back and it is done.
Never below FLOOR (1/4) of the clips it started with. The given-up clips go to the next net (it may beat the teacher there).
At most MAX_NETS (4) nets: a net never drops below its FLOOR (hold phase too), and the last net keeps every clip left.
Then a selector (fs_selector.py) learns which net owns a state, so the game runs ONE small net at a time.

  python fs_split.py --teacher snapshots/walk_crouch_ramp_unarmed_6746.pt --teacher_run 08_Teacher_WalkCrouchRamp_Unarmed_6746 \
                     --init 08_Distillation_2_WalkCrouchRamp_Unarmed_128x128_520/latest.pt
  python fs_split.py ... --resume
Run folder Student_<n>_<Set>_Split (net<k>.pt per finished net, latest.pt for the one training, split.json = the
whole history). Report: split_report.py (graphs on the vault page). Control files: PAUSE, STOP.
"""
import os
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
import argparse
import csv
import json
import subprocess
import time
import numpy as np
import torch
import torch.nn as nn

import fs_joints as fj
import fs_ref as fs
import fs_student as S
import fs_teacher as T
import run_names as RN
from fs_teacher import DEV, SUB, RES_BALL, RES_HINGE

HERE = os.path.dirname(os.path.abspath(__file__))


def teacher_scores(run):
    """the teacher's last eval: clip -> (success, held s, clip s)"""
    rows = list(csv.DictReader(open(os.path.join(HERE, RN.resolve(run), 'eval.csv'))))
    last = max(int(r['it']) for r in rows)
    return {r['clip']: (float(r['success']), float(r['held_s']), float(r['clip_s'])) for r in rows if int(r['it']) == last}, last


def held(s, t, keep, slack):
    """student (success, held) vs teacher (success, held): held?"""
    return s[1] >= keep * t[1] and s[0] >= t[0] - slack


def floor_of(net, a):
    """the fewest clips a net is broken down to: FLOOR x the clips it started with"""
    return max(1, int(np.ceil(a.floor * net.get('n0', len(net['pool']) + len(net['rest'])))))


def pool_slope(state, k, pool, lo, hi):
    """slope of the mean success over THESE clips, per 100 iterations, from net k's evals in (lo, hi]"""
    ev = [e for e in state['evals'] if e['net'] == k and lo < e['it'] <= hi]
    if len(ev) < 3 or not pool:
        return None
    x = np.array([e['it'] for e in ev], float) / 100.0
    y = np.array([np.mean([e['scores'][c][0] for c in pool]) for e in ev])
    return float(np.polyfit(x, y, 1)[0])


def surpass_step(net, state, a, it, sc, ok, tsc):
    """SURPASS phase (the net already holds its whole pool vs the teacher): every SURPASS_EVERY iterations give up the
    clip it is furthest behind the teacher on (lowest success surplus), and judge each give-up by the slope of the mean
    success over the clips it keeps: before the give-up vs after it (same clips, so the drop itself does not count).
    Keep giving up while it still pays (slope after >= MIN_SLOPE, or it rose by >= MIN_DELTA). When the slope has evened
    out the last give-up bought nothing: that clip comes back (if still held) and the net is done. Never below FLOOR."""
    k, pool = net['id'], net['pool']
    if it - net['changed_it'] < a.surpass_every:
        if it - net['sur_start'] >= a.max_surpass:
            net['done'] = True
            return '  DONE: surpass time limit'
        return ''
    note = ''
    if net['sur']:
        last = net['sur'][-1]
        before = pool_slope(state, k, pool, last['lo'], last['it'])
        after = pool_slope(state, k, pool, last['it'], it)
        if before is None or after is None:
            return ''
        last['before'], last['after'], last['delta'] = before, after, after - before
        note += f'  slope {before:+.3f} -> {after:+.3f} /100 it'
        if not (after >= a.min_slope or after - before >= a.min_delta):
            c = last['clip']
            if ok.get(c) and c in net['rest']:
                net['rest'].remove(c)
                pool.append(c)
                net['adds'].append([it, c])
                note += f'; evened out: {c} back (giving it up bought nothing)'
            else:
                note += '; evened out'
            net['done'] = True
            return note + '  DONE (surpass)'
    if len(pool) <= floor_of(net, a):
        net['done'] = True
        return note + f'  DONE: at the floor ({len(pool)} clips)'
    worst = min(pool, key=lambda c: (sc[c][0] - tsc[c][0], sc[c][1] / max(tsc[c][1], 1e-6)))
    pool.remove(worst)
    net['rest'].append(worst)
    net['readded'].append(worst)          # not re-added just for being held: only the slope brings it back
    net['sur'].append(dict(it=it, clip=worst, lo=net['changed_it'], score=sc[worst], teacher=tsc[worst]))
    net['changed_it'] = it
    return note + f'  > {worst} given up to surpass (success {sc[worst][0]:.0%} vs teacher {tsc[worst][0]:.0%})'


def save_state(run, st):
    tmp = os.path.join(run, 'split.tmp')
    json.dump(st, open(tmp, 'w'), indent=1)
    os.replace(tmp, os.path.join(run, 'split.json'))


def report(run):
    flags = 0x00004000 if os.name == 'nt' else 0
    log = open(os.path.join(run, 'report.log'), 'a')
    return subprocess.Popen(['python', os.path.join(HERE, 'split_report.py'), run], cwd=HERE, stdout=log,
                            stderr=subprocess.STDOUT, creationflags=flags)


def main(a):
    tk = torch.load(a.teacher, map_location=DEV, weights_only=False)
    tm = tk['meta']
    names = tm['clips']
    tsc, t_it = teacher_scores(a.teacher_run)
    hid = tuple(int(x) for x in a.hid.split('-'))
    if a.run:
        run = os.path.join(HERE, RN.resolve(a.run))
    elif a.resume:
        cands = [d for d in os.listdir(HERE) if RN.parse(d) and RN.parse(d).kind == 'Distillation' and '_Split' in d
                 and os.path.isdir(os.path.join(HERE, d))]
        run = os.path.join(HERE, max(cands, key=lambda d: (RN.parse(d).cohort, RN.parse(d).k or 0)))
    else:
        run = os.path.join(HERE, RN.next_name('Distillation', tm['set'], cohort=RN.cohort_of(a.teacher_run),
                                              tag=f'{a.hid.replace("-", "x")}_Split'))
    os.makedirs(run, exist_ok=True)
    print(f'run folder {os.path.basename(run)}', flush=True)
    links, skin = fs.load_model(fj.REF)
    ref = T.Reference(names, links)
    teacher = T.Agent(tm['n_obs'], tm['n_act']).to(DEV)
    teacher.load_state_dict(tk['agent'])
    teacher.eval()
    w_all = np.array([T.ft.CLIPS.get(n, 1.0) for n in names], float)
    mu = tuple(float(x) for x in a.mu.split(','))
    env = S.make_env(ref, links, skin, a.envs, w_all / w_all.sum(), mu, a.seed)
    evaluator = S.student_evaluator(ref, links, skin)
    sp = os.path.join(run, 'split.json')
    if a.resume and os.path.exists(sp):
        state = json.load(open(sp))
    else:
        state = dict(set=tm['set'], clips=names, teacher=os.path.basename(a.teacher), teacher_run=a.teacher_run, teacher_it=t_it,
                     teacher_scores=tsc, hid=list(hid), keep=a.keep_held, slack=a.slack, settle=a.settle, drop_every=a.drop_every,
                     max_net=a.max_net, init=a.init, nets=[], evals=[], it=0, done=False)
    state['surpass'] = dict(on=a.surpass, every=a.surpass_every, min_slope=a.min_slope, min_delta=a.min_delta, floor=a.floor)
    if state['done']:
        print('split already finished', flush=True)
        return
    scale = torch.ones(env.n_act, device=DEV)
    scale[:3 * env.nb] = 1 / RES_BALL
    scale[3 * env.nb:env.ndof] = 1 / RES_HINGE

    while True:
        # -- the net now: resume it, or start the next one on what is left ---------------------------------------
        if state['nets'] and not state['nets'][-1].get('done'):
            net = state['nets'][-1]
        else:
            owned = {c for n_ in state['nets'] for c in n_['pool']}
            left = [c for c in names if c not in owned]
            if not left:
                break
            net = dict(id=len(state['nets']) + 1, last=len(state['nets']) + 1 >= a.max_nets, pool=left, n0=len(left), rest=[], readded=[], start_it=state['it'], changed_it=state['it'],
                       drops=[], adds=[], streak={}, done=False)
            state['nets'].append(net)
            print(f'\n== NET {net["id"]}: {len(left)} clips', flush=True)
        k = net['id']
        st = S.Student(env.n_obs, env.n_act, hid).to(DEV)
        opt = torch.optim.Adam(st.parameters(), lr=a.lr)
        lp = os.path.join(run, 'latest.pt')
        if os.path.exists(lp) and torch.load(lp, map_location='cpu', weights_only=False).get('net') == k:
            ck = torch.load(lp, map_location=DEV, weights_only=False)
            st.load_state_dict(ck['student'])
            opt.load_state_dict(ck['opt'])
            print(f'net {k}: resumed at iteration {state["it"]}', flush=True)
        else:
            src = a.init if k == 1 else os.path.join(run, f'net{k - 1}.pt')       # from the previous net's skills
            if src:
                st.load_state_dict(torch.load(src, map_location=DEV, weights_only=False)['student'])
                print(f'net {k}: starts from {os.path.relpath(src, HERE)}', flush=True)
        meta = dict(set=tm['set'], clips=names, teacher=os.path.basename(a.teacher), teacher_it=tk['it'], n_obs=env.n_obs,
                    n_act=env.n_act, sub=SUB, frame='character', inputs='command_only_v2' if S.STANCE_IN else 'command_only_v1',
                    balls=ref.balls, hinges=ref.hinges, ref_model=os.path.basename(fj.REF), mu=mu, tone=T.TONE, hid=list(hid),
                    experts=1, split_net=k)

        def set_pool():
            w = np.array([w_all[i] if names[i] in net['pool'] else 0.0 for i in range(len(names))])
            if w.sum() <= 0:
                return
            env.weights = torch.tensor(w / w.sum(), dtype=torch.float32, device=DEV)
        set_pool()
        Tn, N, K = a.horizon, a.envs, a.keep
        cap = Tn * N * K
        bo = torch.zeros(cap, env.n_obs, device=DEV)
        bl = torch.zeros(cap, env.n_act, device=DEV)
        nfill = head = 0
        env.reset(torch.arange(N, device=DEV))
        rep = None
        while True:
            state['it'] += 1
            it = state['it']
            t0 = time.time()
            st.eval()
            falls = []
            with torch.no_grad():
                for _ in range(Tn):
                    so, to = env.obs(), env.tobs()
                    lab = env.to_abs(teacher.pi(teacher.norm(to)), env.gidx(SUB))
                    act = st.pi(st.norm(so))
                    j = (torch.arange(N, device=DEV) + head) % cap
                    bo[j], bl[j] = so, lab
                    head = (head + N) % cap
                    nfill = min(nfill + N, cap)
                    r, dead, end, info = env.step(act)
                    fin = dead | end
                    if bool(fin.any()):
                        idx = fin.nonzero().squeeze(-1)
                        falls.append(dead[idx].float().mean().item())
                        env.reset(idx)
            st.norm.update(bo[(torch.arange(N * Tn, device=DEV) + head - N * Tn) % cap])
            st.train()
            losses = []
            for _ in range(a.steps):
                j = (head - nfill + torch.randint(0, nfill, (a.mb,), device=DEV)) % cap
                loss = (((st.pi(st.norm(bo[j])) - bl[j]) * scale) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(st.parameters(), 1.0)
                opt.step()
                losses.append(loss.item())
            dt = time.time() - t0
            line = f'it {it:5d}  net {k}  pool {len(net["pool"]):2d}  loss {np.mean(losses):.4f}  fell {np.mean(falls) if falls else 0:4.0%}  {dt:4.1f} s'
            # -- eval: every clip vs the teacher; drop / re-add / done ------------------------------------------------
            if it % a.eval_every == 0:
                st.eval()
                res, _ = evaluator.run(st)
                sc = {c: (float(v[0]), float(v[1]), float(v[2])) for c, v in res.items()}
                ok = {c: held(sc[c], tsc[c], a.keep_held, a.slack) for c in names}
                for c in names:
                    net['streak'][c] = net['streak'].get(c, 0) + 1 if ok[c] else 0
                pool_ok = all(ok[c] for c in net['pool'])
                since = it - net['changed_it']
                need = a.settle if not net['drops'] else a.drop_every
                ev_ = dict(it=it, net=k, pool=list(net['pool']), scores=sc, held=ok)
                state['evals'].append(ev_)                                      # the slope judge sees this eval
                held_pool, pool_n = sum(ok[c] for c in net['pool']), len(net['pool'])
                note = ''
                # a rest clip held without training on it: back into the pool (once)
                for c in list(net['rest']):
                    if net['streak'][c] >= 2 and c not in net['readded']:
                        net['rest'].remove(c)
                        net['pool'].append(c)
                        net['readded'].append(c)
                        net['adds'].append([it, c])
                        net['changed_it'] = it
                        note += f'  + {c} back (held untrained)'
                phase = net.get('phase', 'hold')
                if phase == 'surpass':
                    note += surpass_step(net, state, a, it, sc, ok, tsc)
                elif pool_ok and since >= a.settle and all(net['streak'][c] >= 2 for c in net['pool']):
                    if a.surpass and not net.get('last') and len(net['pool']) > floor_of(net, a):
                        net['phase'] = 'surpass'
                        net['sur_start'] = net['changed_it'] = it
                        net['sur'] = []
                        note += f'  HOLDS its whole pool -> SURPASS: gives up clips while the success slope says it pays (floor {floor_of(net, a)})'
                    else:
                        net['done'] = True
                        note += '  DONE: holds its whole pool'
                elif it - net['start_it'] >= a.max_net:
                    bad = sorted([c for c in net['pool'] if not ok[c]], key=lambda c: (sc[c][1] / max(tsc[c][1], 1e-6), sc[c][0] - tsc[c][0]))
                    if net.get('last'):                                        # the last net keeps everything left
                        state['weak'] = bad
                        note += f'  DONE at the limit (last net keeps all; {len(bad)} below the teacher)'
                    else:
                        gone = 0
                        for c in bad:
                            if len(net['pool']) <= floor_of(net, a):
                                break
                            net['pool'].remove(c)
                            net['rest'].append(c)
                            net['drops'].append([it, c, sc[c], tsc[c]])
                            gone += 1
                        note += f'  DONE at the limit: {gone} not held -> rest'
                    net['done'] = True
                elif not pool_ok and since >= need and not net.get('last') and len(net['pool']) > floor_of(net, a):
                    bad = [c for c in net['pool'] if not ok[c]]
                    # the worst: least of the teacher's time held, then success short of the teacher's
                    worst = min(bad, key=lambda c: (sc[c][1] / max(tsc[c][1], 1e-6), sc[c][0] - tsc[c][0]))
                    net['pool'].remove(worst)
                    net['rest'].append(worst)
                    net['drops'].append([it, worst, sc[worst], tsc[worst]])
                    net['changed_it'] = it
                    set_pool()
                    note += f'  - {worst} to the rest ({sc[worst][1]:.1f}/{tsc[worst][1]:.1f} s up, success {sc[worst][0]:.0%}/{tsc[worst][0]:.0%})'
                if net['done'] and not net['pool']:
                    note += '  (held nothing)'
                set_pool()                                                     # drops, re-adds, restores
                ev_['phase'] = net.get('phase', 'hold')
                ev_['note'] = note.strip()
                ev_['pool_after'] = list(net['pool'])
                line += f'  | eval: holds {held_pool}/{pool_n} of its pool, {sum(ok.values())}/{len(names)} overall{note}'
            print(line, flush=True)
            ck = dict(student=st.state_dict(), opt=opt.state_dict(), it=it, net=k, meta=meta)
            if it % a.save_every == 0 or net['done'] or os.path.exists(os.path.join(run, 'STOP')):
                torch.save(ck, os.path.join(run, 'latest.tmp'))
                os.replace(os.path.join(run, 'latest.tmp'), lp)
                save_state(run, state)
            if it % a.eval_every == 0 and (rep is None or rep.poll() is not None):
                rep = report(run)
            if net['done']:
                torch.save(ck, os.path.join(run, f'net{k}.pt'))
                net['end_it'] = it
                save_state(run, state)
                print(f'== NET {k} done: {len(net["pool"])} clips: {", ".join(c.replace("__unarmed", "") for c in net["pool"])}', flush=True)
                if not net['pool']:
                    # a net that holds nothing: the rest cannot be split further at this size
                    state['unheld'] = net['rest']
                    state['done'] = True
                break
            if os.path.exists(os.path.join(run, 'STOP')):
                print('STOP file: saved and stopped', flush=True)
                return
            while os.path.exists(os.path.join(run, 'PAUSE')):
                time.sleep(5)
            if a.duty < 1.0:
                time.sleep(dt * (1.0 / a.duty - 1.0))
            if it % 5 == 0:
                temp = T.gpu_temp()
                if temp is not None and temp >= a.max_temp:
                    print(f'  GPU {temp:.0f} C >= {a.max_temp:.0f} C: cooling ...', flush=True)
                    while temp is not None and temp > a.max_temp - 10:
                        time.sleep(10)
                        temp = T.gpu_temp()
        if state['done']:
            break
    state['done'] = True
    save_state(run, state)
    print('\n== SPLIT DONE: ' + ', '.join(f'net {n_["id"]}: {len(n_["pool"])} clips' for n_ in state['nets'])
          + (f'; not held by any: {len(state.get("unheld", []))}' if state.get('unheld') else ''), flush=True)
    if rep is not None:
        rep.wait()
    report(run).wait()
    RN.finish(run, state['it'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--teacher', required=True)
    ap.add_argument('--teacher_run', required=True, help='the teacher run folder (its eval.csv: the per-clip bar)')
    ap.add_argument('--init', default='', help='net 1 starts from this single-net student (same --hid)')
    ap.add_argument('--hid', default='128-128')
    ap.add_argument('--run', default=None)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--keep_held', type=float, default=0.9, help='held: up >= this x the teacher time on the clip')
    ap.add_argument('--slack', type=float, default=0.125, help='held: success >= the teacher success - this')
    ap.add_argument('--settle', type=int, default=100, help='iterations before the first drop (and before done)')
    ap.add_argument('--drop_every', type=int, default=75, help='iterations between drops')
    ap.add_argument('--max_net', type=int, default=800, help='iterations per net at most (hold phase)')
    ap.add_argument('--max_nets', type=int, default=4, help='nets at most: the last one keeps every clip left (no drops)')
    ap.add_argument('--surpass', type=int, default=1, help='1: after holding its pool, give up clips to beat the teacher')
    ap.add_argument('--surpass_every', type=int, default=150, help='iterations per surpass give-up (the slope window)')
    ap.add_argument('--min_slope', type=float, default=0.02, help='keep giving up while success still rises this much /100 it')
    ap.add_argument('--min_delta', type=float, default=0.02, help='... or a give-up raised the slope this much')
    ap.add_argument('--floor', type=float, default=0.25, help='never below this share of the clips the net started with')
    ap.add_argument('--max_surpass', type=int, default=3000, help='iterations in the surpass phase at most')
    ap.add_argument('--envs', type=int, default=4096)
    ap.add_argument('--horizon', type=int, default=32)
    ap.add_argument('--keep', type=int, default=4)
    ap.add_argument('--steps', type=int, default=96)
    ap.add_argument('--mb', type=int, default=8192)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--mu', default='0.6,1.0')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--eval_every', type=int, default=25)
    ap.add_argument('--save_every', type=int, default=10)
    ap.add_argument('--duty', type=float, default=0.8)
    ap.add_argument('--max_temp', type=float, default=80.0)
    main(ap.parse_args())
