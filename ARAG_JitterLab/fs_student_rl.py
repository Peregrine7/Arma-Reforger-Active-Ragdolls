"""STUDENT FINE-TUNE BY RL: the distilled command-only student (fs_student.py) trained further by PPO on the
teacher's own function reward and curriculum (fs_teacher CURRICULUM: function -> steady-radius turns from r_start,
x tighten each time the gate is passed, down to r_min).

  actor  = the student (its inputs only: what the game has; absolute targets) - what the game runs
  critic = the teacher's critic, warm-started from it, sees the TEACHER's inputs (the clip too: training only,
           'asymmetric actor-critic': the value can use what the actor may not see)
  + an imitation term toward the teacher's labels (DAgger), fading (bc0, halves every bc_half iterations), so the
    student is held near the teacher while the critic settles, then free to beat it.

  python fs_student_rl.py --student 09_Distillation_1_Walk_Unarmed_128x128/iter00300.pt
         --teacher 09_Teacher_Walk_Unarmed_Curriculum/keep_k2_r15_it1975/best_turn_r15.0.pt
  python fs_student_rl.py --run 09_StudentRL_1 --resume
Checkpoints are student files (fs_student.py --export works on them). Control files: PAUSE, STOP.
"""
import os
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
import argparse
import csv
import json
import time
import numpy as np
import torch
import torch.nn as nn

import fs_joints as fj
import fs_ref as fs
import fs_teacher as T
import fs_student as S
import run_names as RN
from fs_teacher import DEV, SUB, H, RES_BALL, RES_HINGE

HERE = os.path.dirname(os.path.abspath(__file__))


class RLStudent(nn.Module):
    """actor = the student (norm, pi: the same names as fs_student.Student, so its files export as students);
    critic = the teacher's (vnorm, v) on the teacher's inputs"""

    def __init__(self, n_obs, n_act, hid, n_cobs):
        super().__init__()
        self.norm = T.RunningNorm(n_obs)
        self.pi = T.mlp(n_obs, n_act, hid)
        self.vnorm = T.RunningNorm(n_cobs)
        self.v = T.mlp(n_cobs, 1)
        self.log_std = nn.Parameter(torch.zeros(n_act))
        self.ret = T.RunningNorm(1, clip=1e9)

    def dist(self, x):
        return torch.distributions.Normal(self.pi(x), self.log_std.exp().expand(x.shape[0], -1))

    def value(self, c):
        return self.v(self.vnorm(c)).squeeze(-1) * torch.sqrt(self.ret.var + 1e-8) + self.ret.mean

    def student_sd(self):
        return {k: v for k, v in self.state_dict().items() if k.startswith('norm.') or k.startswith('pi.')}


def train(a):
    sk = torch.load(a.student, map_location=DEV, weights_only=False) if a.student else None
    tk = torch.load(a.teacher, map_location=DEV, weights_only=False)
    tm = tk['meta']
    names = tm['clips']
    tcur = tk.get('cur') or {}
    T.apply_settings(tcur.get('settings', {}))
    T.EP_LEN = float(tcur.get('ep_len', a.ep_len))
    if a.resume:
        run = os.path.join(HERE, RN.resolve(a.run))
    else:
        hid_ = sk['meta'].get('hid', [512, 512, 256])
        run = os.path.join(HERE, RN.next_name('StudentRL', tm['set'], cohort=RN.cohort_of(a.teacher),
                                              tag='x'.join(str(h) for h in hid_)))
    print(f'run folder {os.path.basename(run)}', flush=True)
    os.makedirs(run, exist_ok=True)
    links, skin = fs.load_model(fj.REF)
    print(f'teacher {a.teacher} (iteration {tk["it"]}), {len(names)} clips; loading the reference ...', flush=True)
    ref = T.Reference(names, links)
    teacher = T.Agent(tm['n_obs'], tm['n_act']).to(DEV)
    teacher.load_state_dict(tk['agent'])
    teacher.eval()
    for p_ in teacher.parameters():
        p_.requires_grad_(False)
    w = np.array([T.ft.CLIPS.get(n, 1.0) for n in names], float)
    mu = tuple(float(x) for x in a.mu.split(','))
    env = S.make_env(ref, links, skin, a.envs, w / w.sum(), mu, a.seed)
    ev0 = S.student_evaluator(ref, links, skin)
    gate0 = S.student_evaluator(ref, links, skin, starts=15, seed=11)
    turn_evals = [S.student_evaluator(ref, links, skin, turn_dir=d) for d in (1, -1)]
    gate_turns = [S.student_evaluator(ref, links, skin, starts=15, seed=11, turn_dir=d) for d in (1, -1)]
    all_evals = [ev0, gate0] + turn_evals + gate_turns
    n_obs, n_act, n_cobs = env.n_obs, env.n_act, tm['n_obs']
    # residual units (the teacher's) for the imitation loss and the exploration noise
    scale = torch.ones(n_act, device=DEV)
    scale[:3 * env.nb] = RES_BALL
    scale[3 * env.nb:env.ndof] = RES_HINGE
    cur = dict(stage='func', radius=0.0, stage_it=0, best=-1.0, hist=[], gate_it=-10 ** 9, ep_len=T.EP_LEN)
    it0, lr = 0, a.lr
    fail = np.full(len(names), 0.5)
    miss = np.full(len(names), 0.5)
    if a.resume:
        ck = torch.load(os.path.join(run, 'latest.pt'), map_location=DEV, weights_only=False)
        meta = ck['meta']
        hid = tuple(meta['hid'])
        agent = RLStudent(n_obs, n_act, hid, n_cobs).to(DEV)
        agent.load_state_dict(ck['rl'])
        opt = torch.optim.Adam(agent.parameters(), lr=lr)
        opt.load_state_dict(ck['opt'])
        it0, lr, cur = ck['it'], ck['lr'], ck['cur']
        fail, miss = np.array(ck['fail']), np.array(ck['miss'])
        print(f'resumed at iteration {it0}', flush=True)
    else:
        sm = sk['meta']
        hid = tuple(sm.get('hid', (512, 512, 256)))
        agent = RLStudent(n_obs, n_act, hid, n_cobs).to(DEV)
        sd = agent.state_dict()
        for k, v in sk['student'].items():          # actor: the distilled student
            sd[k] = v
        for k, v in tk['agent'].items():            # critic: the teacher's (+ its input / return statistics)
            if k.startswith('v.'):
                sd[k] = v
            elif k.startswith('norm.'):
                sd['v' + k] = v
            elif k.startswith('ret.'):
                sd[k] = v
        sd['log_std'] = torch.log(a.std0 * scale)
        agent.load_state_dict(sd)
        opt = torch.optim.Adam(agent.parameters(), lr=lr)
        meta = dict(sm)
        meta.update(rl=dict(init=os.path.relpath(a.student, HERE), bc0=a.bc0, bc_half=a.bc_half, std0=a.std0),
                    teacher=os.path.basename(a.teacher), teacher_run=RN.teacher_run_of(a.teacher), teacher_it=tk['it'],
                    vcorr=dict(k=T.K_CORR, d0=T.CORR_D0, tau=T.CORR_TAU, v_top=env.v_top0 * T.V_CAP_SCALE))
        json.dump(meta, open(os.path.join(run, 'meta.json'), 'w'), indent=1)
    best_sd = agent.student_sd()
    T.set_stage(cur, env, all_evals, a.turn_share)
    env.reset(torch.arange(env.N, device=DEV))
    print(f'stage {cur["stage"]}' + (f', radius {cur["radius"]:.1f} m' if cur['stage'] == 'turn' else '')
          + f'; settings ' + ', '.join(f'{k} {v:g}' for k, v in T.settings().items()), flush=True)
    stage_log = os.path.join(run, 'stages.json')
    log_path, ev_path = os.path.join(run, 'progress.csv'), os.path.join(run, 'eval.csv')
    new_log = not a.resume or not os.path.exists(log_path)
    logf = open(log_path, 'w' if new_log else 'a', newline='')
    log = csv.writer(logf)
    if new_log:
        log.writerow(['it', 'decisions', 'dps', 'reward', 'ep_s', 'fell', 'lr', 'kl', 'std', 'success', 'held_s', 'gpu_c', 'bc'])
        with open(ev_path, 'w', newline='') as fe:
            csv.writer(fe).writerow(T.EVAL_COLS)
    Tn, N = a.horizon, a.envs
    buf_o = torch.zeros(Tn, N, n_obs, device=DEV)
    buf_c = torch.zeros(Tn, N, n_cobs, device=DEV)
    buf_a = torch.zeros(Tn, N, n_act, device=DEV)
    buf_l = torch.zeros(Tn, N, n_act, device=DEV)
    buf_lp = torch.zeros(Tn, N, device=DEV)
    buf_v = torch.zeros(Tn, N, device=DEV)
    buf_r = torch.zeros(Tn, N, device=DEV)
    buf_d = torch.zeros(Tn, N, device=DEV)
    ep_len = torch.zeros(N, device=DEV)
    obs, cobs = env.obs(), env.tobs()
    success = held_s = kl = float('nan')
    total = it0 * Tn * N
    temp = T.gpu_temp()
    report = gifjob = None
    fwin = []
    for it in range(it0 + 1, a.iters + 1):
        t0 = time.time()
        bc = a.bc0 * 0.5 ** ((it - 1) / a.bc_half) if a.bc_half > 0 else a.bc0
        sw_ = w * (1.0 + fail + miss)
        env.weights = torch.tensor(sw_ / sw_.sum(), dtype=torch.float32, device=DEV)
        n_ep, n_fall = np.zeros(len(names)), np.zeros(len(names))
        ends = []
        fwin.append([0, 0])
        del fwin[:-20]
        agent.eval()
        with torch.no_grad():
            for t in range(Tn):
                x = agent.norm(obs)
                d = agent.dist(x)
                act = d.sample()
                v = agent.value(cobs)
                lab = env.to_abs(teacher.pi(teacher.norm(cobs)), env.gidx(SUB))
                r, dead, end, info = env.step(act)
                ep_len += 1
                nxt, nxc = env.obs(), env.tobs()
                if bool(end.any()):          # time up, not fallen: bootstrap where he got to
                    r = r.clone()
                    r[end] += a.gamma * agent.value(nxc[end])
                fin = dead | end
                buf_o[t], buf_c[t], buf_a[t], buf_l[t] = obs, cobs, act, lab
                buf_lp[t], buf_v[t], buf_r[t], buf_d[t] = d.log_prob(act).sum(-1), v, r, fin.float()
                if bool(fin.any()):
                    idx = fin.nonzero().squeeze(-1)
                    c = env.cid[idx].cpu().numpy()
                    dd = dead[idx].cpu().numpy()
                    np.add.at(n_ep, c, 1)
                    np.add.at(n_fall, c, dd)
                    fwin[-1][0] += int(dd.sum())
                    fwin[-1][1] += len(dd)
                    ends.append(ep_len[idx].mean().item() * SUB * H)
                    ep_len[idx] = 0
                    env.reset(idx)
                    nxt[idx] = env.obs()[idx]
                    nxc[idx] = env.tobs()[idx]
                obs, cobs = nxt, nxc
            last_v = agent.value(cobs)
        seen = n_ep > 0
        fail[seen] = 0.8 * fail[seen] + 0.2 * (n_fall[seen] / n_ep[seen])
        adv = torch.zeros(Tn, N, device=DEV)
        g = torch.zeros(N, device=DEV)
        for t in reversed(range(Tn)):
            nv = last_v if t == Tn - 1 else buf_v[t + 1]
            nonterm = 1.0 - buf_d[t]
            delta = buf_r[t] + a.gamma * nv * nonterm - buf_v[t]
            g = delta + a.gamma * a.lam * nonterm * g
            adv[t] = g
        ret = adv + buf_v
        agent.ret.update(ret.reshape(-1, 1))
        agent.train()
        bo, bc_o, ba = buf_o.reshape(-1, n_obs), buf_c.reshape(-1, n_cobs), buf_a.reshape(-1, n_act)
        bl, blp = buf_l.reshape(-1, n_act), buf_lp.reshape(-1)
        badv = adv.reshape(-1)
        badv = (badv - badv.mean()) / (badv.std() + 1e-8)
        bret = ((ret.reshape(-1) - agent.ret.mean) / torch.sqrt(agent.ret.var + 1e-8)).detach()
        B = bo.shape[0]
        mb = B // a.minibatches
        kls = []
        nd = env.ndof
        for ep in range(a.epochs):
            perm = torch.randperm(B, device=DEV)
            for s in range(0, B, mb):
                j = perm[s:s + mb]
                d = agent.dist(agent.norm(bo[j]))
                lp = d.log_prob(ba[j]).sum(-1)
                ratio = torch.exp(lp - blp[j])
                pl = -torch.min(ratio * badv[j], ratio.clamp(1 - a.clip, 1 + a.clip) * badv[j]).mean()
                vl = ((agent.v(agent.vnorm(bc_o[j])).squeeze(-1) - bret[j]) ** 2).mean()
                bound = (torch.relu(d.mean[:, nd:].abs() - 1.1) ** 2).mean()     # stiffness inside its range
                imit = (((d.mean - bl[j]) / scale) ** 2).mean()
                loss = pl + a.vf * vl + bound + bc * imit
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
                opt.step()
                with torch.no_grad():
                    kls.append(((ratio - 1) - (lp - blp[j])).mean().item())
            kl = float(np.mean(kls[-a.minibatches:]))
            if kl > 2 * a.kl:
                lr = max(lr / 1.5, 1e-5)
            elif kl < a.kl / 2:
                lr = min(lr * 1.5, a.lr_max)
            for pg in opt.param_groups:
                pg['lr'] = lr
        with torch.no_grad():
            agent.norm.update(bo)
            agent.vnorm.update(bc_o)
        total += Tn * N
        dt = time.time() - t0
        if it % a.eval_every == 0 or it == 1:
            agent.eval()
            gifs = it % a.gif_every == 0
            res, traj = T.run_evals(agent, [ev0] + turn_evals, record=gifs)
            success = float(np.mean([v[0] for v in res.values()]))
            held_s = float(np.mean([v[1] for v in res.values()]))
            for n, v in res.items():
                if n in names:
                    miss[names.index(n)] = 1.0 - v[0]
            with open(ev_path, 'a', newline='') as fe:
                cw = csv.writer(fe)
                for n, v in res.items():
                    cw.writerow([it, n, round(v[0], 3), round(v[1], 3), round(v[2], 3), round(v[3], 3), round(v[4], 3),
                                 round(v[6], 3), round(v[7], 3), round(v[8], 1)] + [round(x, 3) for x in v[5]]
                                + [round(v[9], 3), round(v[10], 3), round(v[11], 3)])
            if traj is not None:
                tmp = os.path.join(run, 'eval_latest.tmp.npz')
                np.savez_compressed(tmp, it=it, **traj)
                for _ in range(20):
                    try:
                        os.replace(tmp, os.path.join(run, 'eval_latest.npz'))
                        break
                    except PermissionError:
                        time.sleep(0.5)
            print(f'  eval at {it}: success {success:.0%}, held {held_s:.1f} s on average')
            for n, v in res.items():
                bar = '#' * int(round(20 * min(v[1] / max(v[2], 1e-6), 1.0)))
                print(f'    {n.replace("__unarmed", ""):24s} {bar:20s} {v[1]:4.1f} / {v[2]:3.1f} s  fell {v[6]:4.0%}  '
                      f'off {v[9]:4.2f} m  {v[0]:4.0%}', flush=True)
            # the curriculum (as fs_teacher): best per stage, plateau -> gate -> next radius
            cur['hist'].append([it, success])
            ck_s = lambda sd_: dict(student=sd_, it=it, success=success, cur=cur, meta=meta)
            if success > cur['best']:
                cur['best'] = success
                best_sd = {k: v.clone() for k, v in agent.student_sd().items()}
                torch.save(ck_s(best_sd), os.path.join(run, 'best.pt'))
                torch.save(ck_s(best_sd), os.path.join(run, f'best_{cur["stage"]}'
                                                       + (f'_r{cur["radius"]:.1f}' if cur['stage'] == 'turn' else '') + '.pt'))
            slope = T.plateau_slope(cur['hist'], it, a.plateau_win)
            print(f'  curriculum: stage {cur["stage"]}' + (f' r {cur["radius"]:.1f} m' if cur['stage'] == 'turn' else '')
                  + f', best {cur["best"]:.0%}, slope ' + (f'{slope:+.3f}' if slope is not None else '-') + f' /100 it, imitation {bc:.3f}', flush=True)
            if (it - cur['stage_it'] >= a.min_stage and slope is not None and slope < a.plateau_slope
                    and it - cur['gate_it'] >= a.plateau_win):
                cur['gate_it'] = it
                sd = agent.state_dict()
                sd.update(best_sd)                       # plateaued: on from the stage's best
                agent.load_state_dict(sd)
                gres, _ = T.run_evals(agent, [gate0] + gate_turns)
                up = min(1.0 - v[6] for v in gres.values())
                gsc = float(np.mean([v[0] for v in gres.values()]))
                why = f'gate: upright {up:.0%} (worst clip), success {gsc:.0%} on {2 * gate0.S} runs a clip'
                nxt = None
                if up >= a.gate_up and gsc >= a.gate_succ:
                    if cur['stage'] == 'func':
                        nxt = ('turn', a.r_start)
                    elif cur['radius'] > a.r_min + 1e-6:
                        nxt = ('turn', max(a.r_min, cur['radius'] * a.tighten))
                    else:
                        why += ' - the tightest radius is mastered'
                else:
                    why += ' - not passed, training on'
                print(f'  == plateau: {why}', flush=True)
                lg = json.load(open(stage_log)) if os.path.exists(stage_log) else []
                lg.append(dict(it=it, stage=cur['stage'], radius=cur['radius'], best=cur['best'], why=why,
                               next=None if nxt is None else dict(stage=nxt[0], radius=nxt[1])))
                json.dump(lg, open(stage_log, 'w'), indent=1)
                if nxt is not None:
                    cur.update(stage=nxt[0], radius=nxt[1], stage_it=it, best=-1.0, hist=[], gate_it=it)
                    T.set_stage(cur, env, all_evals, a.turn_share)
                    env.reset(torch.arange(N, device=DEV))
                    obs, cobs = env.obs(), env.tobs()
                    ep_len[:] = 0
                    print(f'  == STAGE {cur["stage"]}' + (f', radius {cur["radius"]:.1f} m' if cur['stage'] == 'turn' else ''), flush=True)
            if report is None or report.poll() is not None:
                report = T.start_report(run, False)
            if gifs and (gifjob is None or gifjob.poll() is not None):
                gifjob = T.start_report(run, True)
        rew = buf_r.mean().item()
        ep_s = float(np.mean(ends)) if ends else float('nan')
        nf, ne = sum(x[0] for x in fwin), sum(x[1] for x in fwin)
        fell = nf / ne if ne else float('nan')
        std = (agent.log_std.exp() / scale).mean().item()
        print(f'it {it:5d}  {total / 1e6:6.1f} M  {Tn * N / dt:7,.0f}/s  reward {rew:.3f}  episode {ep_s:4.1f} s  fell {fell:4.0%}  '
              f'lr {lr:.1e}  kl {kl:.4f}  std {std:.3f}  imitation {bc:.3f}  success {success:.0%} (held {held_s:.1f} s)', flush=True)
        log.writerow([it, total, round(Tn * N / dt), round(rew, 4), round(ep_s, 3), round(fell, 4), lr, round(kl, 5),
                      round(std, 4), round(success, 4), round(held_s, 3), temp if temp is not None else '', round(bc, 4)])
        logf.flush()
        stop = os.path.exists(os.path.join(run, 'STOP'))
        if it % a.save_every == 0 or it == a.iters or stop:
            ck = dict(student=agent.student_sd(), rl=agent.state_dict(), opt=opt.state_dict(), it=it, lr=lr, meta=meta,
                      cur=cur, fail=fail.tolist(), miss=miss.tolist())
            torch.save(ck, os.path.join(run, 'latest.tmp'))
            os.replace(os.path.join(run, 'latest.tmp'), os.path.join(run, 'latest.pt'))
            if it % (a.save_every * 4) == 0:
                torch.save(dict(student=agent.student_sd(), it=it, meta=meta, cur=cur), os.path.join(run, f'iter{it:05d}.pt'))
        if stop:
            print('STOP file: saved and stopped', flush=True)
            break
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
    RN.finish(run, it, (report, gifjob))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--student', default='', help='the distilled student checkpoint to start from')
    ap.add_argument('--teacher', required=True, help='teacher checkpoint: its critic, its labels, its stage settings')
    ap.add_argument('--run', default=None)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--envs', type=int, default=2048)
    ap.add_argument('--horizon', type=int, default=24)
    ap.add_argument('--iters', type=int, default=20000)
    ap.add_argument('--lr', type=float, default=5e-5)
    ap.add_argument('--lr_max', type=float, default=3e-4)
    ap.add_argument('--gamma', type=float, default=0.99)
    ap.add_argument('--lam', type=float, default=0.95)
    ap.add_argument('--clip', type=float, default=0.2)
    ap.add_argument('--epochs', type=int, default=5)
    ap.add_argument('--minibatches', type=int, default=4)
    ap.add_argument('--vf', type=float, default=1.0)
    ap.add_argument('--kl', type=float, default=0.01)
    ap.add_argument('--std0', type=float, default=0.15, help='exploration noise at the start, in the teacher\'s residual units')
    ap.add_argument('--bc0', type=float, default=1.0, help='imitation weight at the start')
    ap.add_argument('--bc_half', type=float, default=150, help='iterations for the imitation weight to halve (0: constant)')
    ap.add_argument('--mu', default='0.6,1.0')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--eval_every', type=int, default=25)
    ap.add_argument('--save_every', type=int, default=25)
    ap.add_argument('--gif_every', type=int, default=100)
    ap.add_argument('--duty', type=float, default=0.7)
    ap.add_argument('--max_temp', type=float, default=80.0)
    ap.add_argument('--plateau_win', type=int, default=150)
    ap.add_argument('--plateau_slope', type=float, default=0.02)
    ap.add_argument('--min_stage', type=int, default=200)
    ap.add_argument('--gate_succ', type=float, default=0.9)
    ap.add_argument('--gate_up', type=float, default=1.0)
    ap.add_argument('--r_start', type=float, default=20.0)
    ap.add_argument('--r_min', type=float, default=1.5)
    ap.add_argument('--tighten', type=float, default=0.75)
    ap.add_argument('--ep_len', type=float, default=12.0)
    ap.add_argument('--turn_share', type=float, default=0.6)
    train(ap.parse_args())
