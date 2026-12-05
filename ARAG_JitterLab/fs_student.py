"""COMMAND-ONLY STUDENT: the tracking teacher (fs_teacher) distilled into a net that needs no clip.

The teacher acts as residuals on a clip's next pose and sees the clip's targets, so it can only run beside a clip.
The student sees what the game has at run time and nothing of the clip:
  his own body (pelvis height, up / forward, root velocities, joint angles + speeds), the CHARACTER's command in the
  character frame (velocity right / up / forward, turn rate: NOW only, no look-ahead), his body velocity and turn rate,
  his facing vs the character's, foot ground forces (body weights), and his own last action.
It outputs ABSOLUTE joint targets (ball joints as log-quaternions, hinge angles) + the 6 stiffness groups.

DAgger: N soldiers on the clips (random frames, as the teacher trained); each decision the teacher labels the state
(its residual action -> the absolute target it means); what is EXECUTED is the teacher's action with probability beta
(1 -> 0 over the first iterations), else the student's, so the student learns from the states it gets itself into.
Loss: squared error in the teacher's residual units (ball / RES_BALL, hinge / RES_HINGE, stiffness).

  python fs_student.py --teacher snapshots/walk_unarmed_sym_1350.pt            run folder student_<set>/
  python fs_student.py --teacher ... --resume
  python fs_student.py --eval student_walk_unarmed/latest.pt                    the teacher's clip eval, student driving
Control files in the run folder: PAUSE, STOP (as fs_teacher).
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
from fs_teacher import DEV, SUB, H, RES_BALL, RES_HINGE, TONE, qmul, qlog, qexp, mv, wrap

HERE = os.path.dirname(os.path.abspath(__file__))


def qconj(q):
    return torch.cat([q[..., :1], -q[..., 1:]], -1)


STANCE_IN = True      # the stance command (1 crouched, 0 standing) after cmd_w; nets before it (command_only_v1) lack it


class StudentEnv(T.TrackEnv):
    """TrackEnv driven by ABSOLUTE targets. obs() = the student's inputs; tobs() = the teacher's (needs the clip).
    cmd: None = the clip's character commands; else a dict of tensors (N,) / (N, 3) set by the caller:
    gyaw (character yaw, world), v (velocity in the character frame), w (turn rate) - command_tests.py."""

    cmd = None
    prev_abs = None

    def init_student(self):
        self.prev_abs = torch.zeros(self.N, self.n_act, device=DEV)
        self.cmd = None
        self.prev_abs[:] = self.pose_abs()
        self.n_obs = self.obs().shape[1]

    def reset(self, idx, cid=None):
        super().reset(idx, cid)
        if self.prev_abs is not None and len(idx):
            self.prev_abs[idx] = self.pose_abs()[idx]

    def pose_abs(self):
        """his current joint angles as an action (stiffness channels 0 = TONE + 0.7 / 2)"""
        gs = self.gs
        a = torch.zeros(self.N, self.n_act, device=DEV)
        a[:, :3 * self.nb] = qlog(gs.q[:, self.balls]).flatten(1)
        a[:, 3 * self.nb:self.ndof] = gs.q[:, self.hinges, 0]
        return a

    # -- conversions ---------------------------------------------------------------------------------
    def to_abs(self, ta, k1):
        ta = ta.clamp(-1, 1)
        ref = self.ref
        rv = ta[:, :3 * self.nb].view(-1, self.nb, 3) * RES_BALL
        ball = qlog(qmul(ref.Qb[k1], qexp(rv))).flatten(1)
        hinge = ref.Ah[k1] + ta[:, 3 * self.nb:self.ndof] * RES_HINGE
        return torch.cat([ball, hinge, ta[:, self.ndof:]], 1)

    def to_res(self, ab, k1):
        ref = self.ref
        qb = qexp(ab[:, :3 * self.nb].view(-1, self.nb, 3))
        rb = qlog(qmul(qconj(ref.Qb[k1]), qb)).flatten(1) / RES_BALL
        rh = (ab[:, 3 * self.nb:self.ndof] - ref.Ah[k1]) / RES_HINGE
        return torch.cat([rb, rh, ab[:, self.ndof:]], 1).clamp(-1, 1)

    # -- inputs ----------------------------------------------------------------------------------------
    def tobs(self):
        return T.TrackEnv.obs(self)

    def commands(self):
        """(character frame rows G (N,3,3), character yaw (N,), velocity in G (N,3), turn rate (N,))"""
        if self.cmd is not None:
            c = self.cmd
            st = c.get('stance', torch.zeros_like(c['w']))
            return T.yaw_rows_t(c['gyaw']), c['gyaw'], c['v'], c['w'], st
        ref = self.ref
        g, k1 = self.gidx(0), self.gidx(SUB)
        return self.Gx(g), ref.gyaw[g] + self.xyaw, ref.Gvg[k1], ref.yawr[k1] + self.xw, ref.st[k1]

    def obs(self):
        ref, gs = self.ref, self.gs
        R, P, C = self.frames()
        self.R, self.P, self.C = R, P, C
        G, gyaw, v, w, st = self.commands()
        R0 = R[:, 0]
        hv = lambda x: mv(G, x)
        ang = torch.cat([qlog(gs.q[:, self.balls]).flatten(1), gs.q[:, self.hinges, 0]], 1)
        vel = torch.cat([gs.qd[:, self.balls, :3].flatten(1), gs.qd[:, self.hinges, 0]], 1)
        dpsi = wrap(self.yaw(R[:, ref.chest]) - gyaw)
        fn = (gs.fn[:, self.feet] / self.wt).clamp(0.0, 2.0)
        ground = gs.slope[:, 0] * P[:, 0, 0] + gs.slope[:, 1] * P[:, 0, 2]     # pelvis height above the ground under it
        o = [(P[:, 0, 1] - ground).unsqueeze(1), hv(R0[:, :, 1]), hv(R0[:, :, 2]), hv(mv(R0, gs.qd[:, 0, 3:])),
             hv(mv(R0, gs.qd[:, 0, :3])), ang, vel * 0.1,
             v, w.unsqueeze(1)] + ([st.unsqueeze(1)] if STANCE_IN else []) + [hv(self.vcom), self.wyaw.unsqueeze(1),
             torch.stack([dpsi.sin(), dpsi.cos()], 1), fn,
             self.prev_abs if self.prev_abs is not None else torch.zeros(self.N, self.n_act, device=DEV)]
        return torch.nan_to_num(torch.cat(o, 1), 0.0, 0.0, 0.0)

    # -- one decision, absolute targets -------------------------------------------------------------------
    def step(self, ab):
        ref, gs = self.ref, self.gs
        k1 = self.gidx(SUB)
        ab = torch.cat([ab[:, :self.ndof], ab[:, self.ndof:].clamp(-1, 1)], 1)
        stiff = (TONE + (1 - TONE) * ab[:, self.ndof:]).clamp(0.05, 1.0)
        kp = self.kmax * stiff[:, self.group]
        kp[:, 0] = 0
        gs.kp[:] = kp.unsqueeze(-1)
        gs.kd[:] = (0.08 * kp + 2 * (kp > 0)).unsqueeze(-1)
        gs.qt[:, self.balls] = qexp(ab[:, :3 * self.nb].view(-1, self.nb, 3))
        gs.angt[:, self.hinges] = ab[:, 3 * self.nb:self.ndof]
        for _ in range(SUB):
            gs.step()
        self.prev_abs = ab
        self.prev_a = self.to_res(ab, k1)          # the teacher's last action, as it would have set it
        self.advance_turn()
        self.f += SUB
        self.t += 1
        R, P = gs.fk()
        C = P + mv(R, self.com.expand(P.shape))
        cm = self.cmass(C)
        yw = self.yaw(R[:, ref.chest])
        dy = torch.remainder(yw - self.yaw_prev + np.pi, 2 * np.pi) - np.pi
        self.vcom = (cm - self.cm_prev) / (SUB * H)
        self.wyaw = dy / (SUB * H)
        self.cm_prev, self.yaw_prev = cm, yw
        r, info = self.reward()
        dead = info['fell']
        end = (~dead) & (self.f + SUB > ref.len[self.cid] - 1)
        return r, dead, end, info


def yaw_rows_t(yaw):
    fx, fz = torch.sin(yaw), torch.cos(yaw)
    z, o = torch.zeros_like(fx), torch.ones_like(fx)
    return torch.stack([torch.stack([fz, z, -fx], -1), torch.stack([z, o, z], -1), torch.stack([fx, z, fz], -1)], -2)


T.yaw_rows_t = yaw_rows_t


class Student(nn.Module):
    def __init__(self, n_obs, n_act, hid=(512, 512, 256)):
        super().__init__()
        self.norm = T.RunningNorm(n_obs)
        self.pi = T.mlp(n_obs, n_act, hid)


def make_env(ref, links, skin, N, w, mu, seed):
    env = StudentEnv(ref, links, skin, N, w, mu=mu, seed=seed)
    env.init_student()
    return env


def load_student(path, links=None, skin=None):
    ck = torch.load(path, map_location=DEV, weights_only=False)
    m = ck['meta']
    global STANCE_IN
    STANCE_IN = m.get('inputs') != 'command_only_v1'
    st = Student(m['n_obs'], m['n_act']).to(DEV)
    st.load_state_dict(ck['student'])
    st.eval()
    return st, m


def student_evaluator(ref, links, skin):
    ev = T.Evaluator(ref, links, skin)
    ev.ev.__class__ = StudentEnv
    ev.ev.init_student()
    ev.ev.turn_p = 0.0
    return ev


def train(a):
    tk = torch.load(a.teacher, map_location=DEV, weights_only=False)
    tm = tk['meta']
    names = tm['clips']
    import run_names as RN
    run = os.path.join(HERE, RN.resolve(a.run) if a.run else (RN.latest('Student', tm['set']) if a.resume else None) or RN.next_name('Student', tm['set']))
    print(f'run folder {os.path.basename(run)}', flush=True)
    os.makedirs(run, exist_ok=True)
    links, skin = fs.load_model(fj.REF)
    print(f'teacher {a.teacher} (iteration {tk["it"]}), {len(names)} clips; loading the reference ...', flush=True)
    ref = T.Reference(names, links)
    teacher = T.Agent(tm['n_obs'], tm['n_act']).to(DEV)
    teacher.load_state_dict(tk['agent'])
    teacher.eval()
    w = np.array([T.ft.CLIPS.get(n, 1.0) for n in names], float)
    mu = tuple(float(x) for x in a.mu.split(','))
    env = make_env(ref, links, skin, a.envs, w / w.sum(), mu, a.seed)
    assert env.tobs().shape[1] == tm['n_obs'], 'the teacher was trained on other inputs'
    evaluator = student_evaluator(ref, links, skin)
    st = Student(env.n_obs, env.n_act).to(DEV)
    opt = torch.optim.Adam(st.parameters(), lr=a.lr)
    it0 = 0
    if a.resume and os.path.exists(os.path.join(run, 'latest.pt')):
        ck = torch.load(os.path.join(run, 'latest.pt'), map_location=DEV, weights_only=False)
        st.load_state_dict(ck['student'])
        opt.load_state_dict(ck['opt'])
        it0 = ck['it']
        print(f'resumed at iteration {it0}', flush=True)
    meta = dict(set=tm['set'], clips=names, teacher=os.path.basename(a.teacher), teacher_it=tk['it'], n_obs=env.n_obs,
                n_act=env.n_act, sub=SUB, frame='character', inputs='command_only_v2' if STANCE_IN else 'command_only_v1', balls=ref.balls, hinges=ref.hinges,
                ref_model=os.path.basename(fj.REF), mu=mu, tone=TONE)
    json.dump(meta, open(os.path.join(run, 'meta.json'), 'w'), indent=1)
    # loss scale: the teacher's residual units
    scale = torch.ones(env.n_act, device=DEV)
    scale[:3 * env.nb] = 1 / RES_BALL
    scale[3 * env.nb:env.ndof] = 1 / RES_HINGE
    Tn, N, K = a.horizon, a.envs, a.keep
    cap = Tn * N * K
    bo = torch.zeros(cap, env.n_obs, device=DEV)
    bl = torch.zeros(cap, env.n_act, device=DEV)
    nfill, head = 0, 0
    log_path, ev_path = os.path.join(run, 'progress.csv'), os.path.join(run, 'eval.csv')
    new = not a.resume or not os.path.exists(log_path)
    logf = open(log_path, 'w' if new else 'a', newline='')
    log = csv.writer(logf)
    if new:
        log.writerow(['it', 'beta', 'loss', 'fell', 'ep_s', 'success', 'held_s', 'secs'])
        with open(ev_path, 'w', newline='') as fe:
            csv.writer(fe).writerow(T.EVAL_COLS)
    ep_len = torch.zeros(N, device=DEV)
    success = held_s = float('nan')
    temp = T.gpu_temp()
    report = gifjob = None
    for it in range(it0 + 1, a.iters + 1):
        t0 = time.time()
        beta = a.beta0 * (0.5 ** ((it - 1) / a.beta_half)) if it <= a.beta_iters else 0.0
        st.eval()
        ends, falls = [], []
        with torch.no_grad():
            for t in range(Tn):
                so = env.obs()
                to = env.tobs()
                k1 = env.gidx(SUB)
                lab = env.to_abs(teacher.pi(teacher.norm(to)), k1)
                sa = st.pi(st.norm(so))
                use_t = (torch.rand(N, device=DEV) < beta).unsqueeze(1)
                act = torch.where(use_t, lab, sa)
                j = (torch.arange(N, device=DEV) + head) % cap
                bo[j], bl[j] = so, lab
                head = (head + N) % cap
                nfill = min(nfill + N, cap)
                r, dead, end, info = env.step(act)
                ep_len += 1
                fin = dead | end
                if bool(fin.any()):
                    idx = fin.nonzero().squeeze(-1)
                    ends.append(ep_len[idx].mean().item() * SUB * H)
                    falls.append(dead[idx].float().mean().item())
                    ep_len[idx] = 0
                    env.reset(idx)
        st.norm.update(bo[(torch.arange(N * Tn, device=DEV) + head - N * Tn) % cap])
        st.train()
        losses = []
        for _ in range(a.steps):
            j = torch.randint(0, nfill, (a.mb,), device=DEV)
            j = (head - nfill + j) % cap
            pred = st.pi(st.norm(bo[j]))
            loss = (((pred - bl[j]) * scale) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(st.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        dt = time.time() - t0
        if it % a.eval_every == 0 or it == 1:
            st.eval()
            gifs = it % a.gif_every == 0
            res, traj = evaluator.run(st, record=gifs)
            success = float(np.mean([v[0] for v in res.values()]))
            held_s = float(np.mean([v[1] for v in res.values()]))
            with open(ev_path, 'a', newline='') as fe:
                cw = csv.writer(fe)
                for n, v in res.items():
                    cw.writerow([it, n, round(v[0], 3), round(v[1], 3), round(v[2], 3), round(v[3], 3), round(v[4], 3),
                                 round(v[6], 3), round(v[7], 3), round(v[8], 1)] + [round(x, 3) for x in v[5]]
                                + [round(v[9], 3), round(v[10], 3), round(v[11], 3)])
            if traj is not None:
                tmp = os.path.join(run, 'eval_latest.tmp.npz')
                np.savez_compressed(tmp, it=it, **traj)
                os.replace(tmp, os.path.join(run, 'eval_latest.npz'))
            print(f'  eval at {it}: success {success:.0%}, held {held_s:.1f} s on average')
            for n, v in res.items():
                bar = '#' * int(round(20 * min(v[1] / max(v[2], 1e-6), 1.0)))
                print(f'    {n.replace("__unarmed", ""):18s} {bar:20s} {v[1]:4.1f} / {v[2]:3.1f} s  speed {v[3]:4.1f} / {v[4]:3.1f} m/s  '
                      f'drift {v[9]:4.2f} m  {v[0]:4.0%}', flush=True)
            if report is None or report.poll() is not None:
                report = T.start_report(run, False)
            if gifs and (gifjob is None or gifjob.poll() is not None):
                gifjob = T.start_report(run, True)
        ep_s = float(np.mean(ends)) if ends else float('nan')
        fell = float(np.mean(falls)) if falls else float('nan')
        print(f'it {it:5d}  beta {beta:.2f}  loss {np.mean(losses):.4f}  episode {ep_s:4.1f} s  fell {fell:4.0%}  '
              f'{dt:4.1f} s  success {success:.0%} (held {held_s:.1f} s)', flush=True)
        log.writerow([it, round(beta, 3), round(float(np.mean(losses)), 5), round(fell, 4), round(ep_s, 3), round(success, 4),
                      round(held_s, 3), round(dt, 2)])
        logf.flush()
        ck = dict(student=st.state_dict(), opt=opt.state_dict(), it=it, meta=meta)
        if it % a.save_every == 0 or it == a.iters or os.path.exists(os.path.join(run, 'STOP')):
            torch.save(ck, os.path.join(run, 'latest.tmp'))
            os.replace(os.path.join(run, 'latest.tmp'), os.path.join(run, 'latest.pt'))
            if it % (a.save_every * 10) == 0:
                torch.save(ck, os.path.join(run, f'iter{it:05d}.pt'))
        if os.path.exists(os.path.join(run, 'STOP')):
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
    if it0 < a.iters:
        RN.finish(run, it, (report, gifjob))     # the folder (+ vault page, media) gets its last iteration


def export(path, out):
    """the student as the text file the game will read (a new reader: the AMP reader wants 'fsamp' and refuses this).
    Header line, then the input layout, mean, std (normalise: clip((x - mean) / std, -5, 5)), then per layer
    'layer <in> <out>', its weight ROWS (out x in) and its bias. Hidden layers ELU, output linear.
    Outputs: ball joints as log-quaternions (3 each, in the order of 'balls'), hinge angles ('hinges'),
    stiffness groups in [-1, 1] -> kp = KMAX * clamp(TONE + (1 - TONE) s, 0.05, 1)."""
    ck = torch.load(path, map_location='cpu', weights_only=False)
    m = ck['meta']
    sd_ = ck['student']
    mean = sd_['norm.mean'].numpy()
    std = np.sqrt(sd_['norm.var'].numpy() + 1e-8)
    lin = sorted({int(k.split('.')[1]) for k in sd_ if k.startswith('pi.') and k.endswith('.weight')})
    L = [(sd_[f'pi.{i}.weight'].numpy(), sd_[f'pi.{i}.bias'].numpy()) for i in lin]
    links, _ = fs.load_model(fj.REF)
    nm = [l.name for l in links]
    groups = list(T.ft.GROUPS)
    fl = T.ft.face_loc(links)
    layout = ('pelvis_h 1, up_G 3, fwd_G 3, root_v_G 3, root_w_G 3, ball_logq 3x%d, hinge_q %d, ball_w*0.1 3x%d, hinge_w*0.1 %d, '
              'cmd_v_G 3, cmd_w 1, %svcom_G 3, wyaw 1, dpsi_sin_cos 2, foot_fn/weight 2, prev_action %d'
              % (len(m['balls']), len(m['hinges']), len(m['balls']), len(m['hinges']), 'cmd_stance 1, ' if m.get('inputs') != 'command_only_v1' else '', m['n_act']))
    with open(out, 'w', encoding='utf8', newline='\n') as f:
        f.write(f'fsstudent 1 obs {m["n_obs"]} act {m["n_act"]} layers {len(L)} hidden_act elu sub {m["sub"]} tone {TONE} '
                f'norm_clip 5 face_link {T.ft.FACE_LINK} face_x {fl[0]:.9g} face_y {fl[1]:.9g} face_z {fl[2]:.9g} '
                f'it {ck["it"]} set {m["set"]} teacher {m["teacher"]}@{m["teacher_it"]} ref {m["ref_model"]}\n')
        f.write('balls ' + ' '.join(nm[i] for i in m['balls']) + '\n')
        f.write('hinges ' + ' '.join(nm[i] for i in m['hinges']) + '\n')
        f.write('groups ' + ' '.join(groups) + '\n')
        f.write('inputs ' + layout + '\n')
        f.write(' '.join(f'{x:.9g}' for x in mean) + '\n')
        f.write(' '.join(f'{x:.9g}' for x in std) + '\n')
        for w, b in L:
            f.write(f'layer {w.shape[1]} {w.shape[0]}\n')
            for row in w:
                f.write(' '.join(f'{x:.7g}' for x in row) + '\n')
            f.write(' '.join(f'{x:.7g}' for x in b) + '\n')
    # self-check: the file's net == the torch net on random inputs
    x = np.random.default_rng(0).standard_normal((4, m['n_obs'])).astype(np.float32) * std + mean
    h = np.clip((x - mean) / std, -5, 5)
    for k, (w, b) in enumerate(L):
        h = h @ w.T + b
        if k < len(L) - 1:
            h = np.where(h > 0, h, np.expm1(h))
    st, _ = load_student(path)
    with torch.no_grad():
        ref = st.pi(st.norm(torch.tensor(x, device=DEV))).cpu().numpy()
    # the game's check on load: one raw input row and the outputs it must give
    with open(out, 'a', encoding='utf8', newline='\n') as f:
        f.write('check ' + ' '.join(f'{v:.9g}' for v in x[0]) + '\n')
        f.write('expect ' + ' '.join(f'{v:.9g}' for v in ref[0]) + '\n')
    print(f'exported {out}: {os.path.getsize(out) / 1e6:.1f} MB, max diff vs torch {np.abs(h - ref).max():.2e}')


def evaluate(path):
    st, m = load_student(path)
    links, skin = fs.load_model(fj.REF)
    ref = T.Reference(m['clips'], links)
    res, _ = student_evaluator(ref, links, skin).run(st)
    for n, v in res.items():
        print(f'{n:28s} success {v[0]:4.0%}  held {v[1]:4.1f} / {v[2]:4.1f} s  speed {v[3]:4.2f} / {v[4]:4.2f}  '
              f'turn err {v[8]:4.0f} deg/s  drift {v[9]:4.2f} m  ' + ' '.join(f'{x:.2f}' for x in v[5]))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--teacher', default='snapshots/walk_unarmed_sym_1350.pt')
    ap.add_argument('--run', default=None)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--eval', default=None)
    ap.add_argument('--export', default=None, help='write this checkpoint as the game text file (--out)')
    ap.add_argument('--out', default=None)
    ap.add_argument('--envs', type=int, default=4096)
    ap.add_argument('--horizon', type=int, default=32)
    ap.add_argument('--keep', type=int, default=4, help='iterations of samples kept')
    ap.add_argument('--steps', type=int, default=96, help='gradient steps per iteration')
    ap.add_argument('--mb', type=int, default=8192)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--beta0', type=float, default=1.0)
    ap.add_argument('--beta_half', type=float, default=4.0, help='iterations for the teacher share to halve')
    ap.add_argument('--beta_iters', type=int, default=40)
    ap.add_argument('--iters', type=int, default=1500)
    ap.add_argument('--mu', default='0.6,1.0')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--eval_every', type=int, default=25)
    ap.add_argument('--gif_every', type=int, default=100)
    ap.add_argument('--save_every', type=int, default=10)
    ap.add_argument('--duty', type=float, default=0.8)
    ap.add_argument('--starts', default='')
    ap.add_argument('--start_p', type=float, default=0.25)
    ap.add_argument('--turn_p', type=float, default=0.0)
    ap.add_argument('--turn_max', type=float, default=1.0)
    ap.add_argument('--max_temp', type=float, default=80.0)
    a = ap.parse_args()
    T.STARTS, T.START_P = tuple(x for x in a.starts.split(',') if x), a.start_p
    T.TURN_P, T.TURN_MAX = a.turn_p, a.turn_max
    if a.export:
        export(a.export, a.out or os.path.splitext(a.export)[0] + '.txt')
    elif a.eval:
        evaluate(a.eval)
    else:
        train(a)
