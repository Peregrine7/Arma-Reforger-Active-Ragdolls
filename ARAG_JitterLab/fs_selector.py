"""SELECTOR: the split nets run as the game will run them - ONE net per decision, picked from the state alone.

The selector is a small net: the student's observation (body + the character's commands, nothing about clips) -> which
net. It learns from the split: in training every state is labelled with the net that owns the clip being played (the
label is training data only; the selector never sees it). DAgger: at first the owner drives, then the selector itself,
so it learns on the states its own choices lead to (including the hand-overs).

  python fs_selector.py --split 08_Distillation_4_WalkCrouchRamp_Unarmed_128x128_Split      -> <split>/selector.pt
  python fs_student.py --eval <split>/selector.pt          the clip eval, selector driving (no cues)
  python command_tests.py <split>/selector.pt              the command tests (no clips at all)

selector.pt loads through fs_student.load_student like any student (kind 'split'), so every test runs it unchanged.
"""
import os
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
import argparse
import json
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import fs_joints as fj
import fs_ref as fs
import fs_student as S
import fs_teacher as T
from fs_teacher import DEV

HERE = os.path.dirname(os.path.abspath(__file__))


class Split(nn.Module):
    """the game's policy: the selector picks ONE net per decision from the observation; that net acts.
    (Here every net is evaluated and one row gathered - same result; the game runs only the chosen one.)"""

    def __init__(self, n_obs, n_act, hid, K, sel_hid):
        super().__init__()
        self.K = K
        self.nets = nn.ModuleList([S.Student(n_obs, n_act, hid) for _ in range(K)])
        self.snorm = T.RunningNorm(n_obs)
        self.sel = T.mlp(n_obs, K, sel_hid)
        self.norm = nn.Identity()           # each net has its own norm
        self.force = None                   # training only: per-env net ids to use instead of the selector's
        self.log = None                     # set to a (N, K) tensor to count choices per env

    def choose(self, o):
        return self.sel(self.snorm(o)).argmax(-1)

    def pi(self, o):
        k = self.choose(o) if self.force is None else self.force
        ys = torch.stack([n.pi(n.norm(o)) for n in self.nets], 1)
        if self.log is not None and self.log.shape[0] == o.shape[0]:
            self.log[torch.arange(o.shape[0], device=o.device), k] += 1
        return ys[torch.arange(o.shape[0], device=o.device), k]


def load(ck):
    m = ck['meta']
    sp = Split(m['n_obs'], m['n_act'], tuple(m['hid']), m['K'], tuple(m['sel_hid'])).to(DEV)
    sp.load_state_dict(ck['split'])
    sp.eval()
    return sp, m


def owners(rdir, state):
    """net id (1..K) per clip, and the net checkpoint per id. An unfinished last net (latest.pt) takes what is left."""
    own, paths = {}, {}
    for n in state['nets']:
        p = os.path.join(rdir, f'net{n["id"]}.pt')
        if not os.path.exists(p):
            p = os.path.join(rdir, 'latest.pt')
            if torch.load(p, map_location='cpu', weights_only=False).get('net') != n['id']:
                continue
        paths[n['id']] = p
        for c in n['pool']:
            own[c] = n['id']
    last = max(paths)
    for c in state['clips']:
        own.setdefault(c, last)
    return own, paths


def clip_eval(sp, evaluator, names):
    """per clip: success, held s, and the share of decisions each net made"""
    ev = evaluator.ev
    sp.log = torch.zeros(ev.N, sp.K, device=DEV)
    res, _ = evaluator.run(sp)
    cnt = sp.log
    sp.log = None
    use = {}
    cid = evaluator.cid.cpu().numpy()
    for i, c in enumerate(evaluator.names):
        rows = cnt[torch.tensor(cid == evaluator.keep[i], device=DEV)].sum(0)
        use[c] = (rows / rows.sum().clamp_min(1)).cpu().numpy()
    return res, use


def main(a):
    rdir = os.path.join(HERE, a.split) if not os.path.isabs(a.split) else a.split
    state = json.load(open(os.path.join(rdir, 'split.json')))
    own, paths = owners(rdir, state)
    ids = sorted(paths)
    K = len(ids)
    idx = {k: i for i, k in enumerate(ids)}
    ck0 = torch.load(paths[ids[0]], map_location=DEV, weights_only=False)
    m0 = ck0['meta']
    S.STANCE_IN = m0.get('inputs') != 'command_only_v1'
    names = m0['clips']
    links, skin = fs.load_model(fj.REF)
    ref = T.Reference(names, links)
    sel_hid = tuple(int(x) for x in a.sel_hid.split('-'))
    sp = Split(m0['n_obs'], m0['n_act'], tuple(m0['hid']), K, sel_hid).to(DEV)
    for k in ids:
        sp.nets[idx[k]].load_state_dict(torch.load(paths[k], map_location=DEV, weights_only=False)['student'])
    for p in sp.nets.parameters():
        p.requires_grad_(False)
    print(f'{K} nets: ' + ', '.join(f'net {k} ({sum(own[c] == k for c in names)} clips, {os.path.relpath(paths[k], rdir)})' for k in ids), flush=True)
    w = np.array([T.ft.CLIPS.get(n, 1.0) for n in names], float)
    mu = tuple(float(x) for x in a.mu.split(','))
    env = S.make_env(ref, links, skin, a.envs, w / w.sum(), mu, a.seed)
    evaluator = S.student_evaluator(ref, links, skin)
    lab_of = torch.tensor([idx[own[c]] for c in names], device=DEV)
    opt = torch.optim.Adam(sp.sel.parameters(), lr=a.lr)
    meta = dict(m0, kind='split', K=K, net_ids=ids, owners=own, sel_hid=list(sel_hid), split=os.path.basename(rdir.rstrip('/\\')))
    out = os.path.join(rdir, a.out)
    Tn, N = a.horizon, a.envs
    cap = Tn * N * a.keep
    bo = torch.zeros(cap, env.n_obs, device=DEV)
    bl = torch.zeros(cap, dtype=torch.long, device=DEV)
    nfill = head = 0
    env.reset(torch.arange(N, device=DEV))
    hist = []
    for it in range(1, a.iters + 1):
        t0 = time.time()
        beta = max(0.0, 1.0 - it / a.beta_iters)                 # share of decisions the owner makes (at first)
        sp.eval()
        falls, agree = [], []
        with torch.no_grad():
            for _ in range(Tn):
                o = env.obs()
                lab = lab_of[env.cid]
                ch = sp.choose(o)
                agree.append((ch == lab).float().mean().item())
                sp.force = torch.where(torch.rand(N, device=DEV) < beta, lab, ch)
                act = sp.pi(o)
                sp.force = None
                j = (torch.arange(N, device=DEV) + head) % cap
                bo[j], bl[j] = o, lab
                head = (head + N) % cap
                nfill = min(nfill + N, cap)
                r, dead, end, info = env.step(act)
                fin = dead | end
                if bool(fin.any()):
                    i_ = fin.nonzero().squeeze(-1)
                    falls.append(dead[i_].float().mean().item())
                    env.reset(i_)
        sp.snorm.update(bo[(torch.arange(N * Tn, device=DEV) + head - N * Tn) % cap])
        sp.sel.train()
        losses = []
        for _ in range(a.steps):
            j = (head - nfill + torch.randint(0, nfill, (a.mb,), device=DEV)) % cap
            loss = F.cross_entropy(sp.sel(sp.snorm(bo[j])), bl[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        line = (f'it {it:4d}  owner drives {beta:4.0%}  loss {np.mean(losses):.3f}  picks the owner {np.mean(agree):4.0%}  '
                f'fell {np.mean(falls) if falls else 0:4.0%}  {time.time() - t0:4.1f} s')
        if it % a.eval_every == 0 or it == a.iters:
            sp.eval()
            res, use = clip_eval(sp, evaluator, names)
            succ = np.mean([v[0] for v in res.values()])
            own_pick = np.mean([use[c][idx[own[c]]] for c in res])
            line += f'  | eval: success {succ:.0%}, picks the owner {own_pick:.0%} of decisions'
            hist.append(dict(it=it, res={c: v[:3] for c, v in res.items()}, use={c: u.tolist() for c, u in use.items()}))
            torch.save(dict(kind='split', split=sp.state_dict(), meta=meta, it=it, hist=hist), out)
        print(line, flush=True)
    # the per-clip table: selector-driven vs the owning net alone (its last split eval)
    last_own = {}
    for e in state['evals']:
        for c in e['pool']:
            if own.get(c) == e['net']:
                last_own[c] = e['scores'][c]
    tsc = state['teacher_scores']
    print(f'\n{"clip":26s} owner  success: selector / owner alone / teacher   decisions by net ' + ' '.join(f'{k:>4d}' for k in ids))
    for c in res:
        lo = last_own.get(c)
        print(f'{c.replace("__unarmed", ""):26s} {own[c]:5d}  {res[c][0]:4.0%} / {lo[0] if lo else float("nan"):4.0%} / {tsc[c][0]:4.0%}'
              f'{"":24s}' + ' '.join(f'{u:4.0%}' for u in use[c]))
    print(f'saved {os.path.relpath(out, HERE)}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', required=True, help='the split run folder (split.json + net<k>.pt)')
    ap.add_argument('--out', default='selector.pt')
    ap.add_argument('--sel_hid', default='64-64', help='selector hidden layers (small: it runs every decision in game)')
    ap.add_argument('--iters', type=int, default=150)
    ap.add_argument('--beta_iters', type=int, default=40, help='iterations until the selector alone drives')
    ap.add_argument('--envs', type=int, default=4096)
    ap.add_argument('--horizon', type=int, default=32)
    ap.add_argument('--keep', type=int, default=4)
    ap.add_argument('--steps', type=int, default=64)
    ap.add_argument('--mb', type=int, default=8192)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--mu', default='0.6,1.0')
    ap.add_argument('--seed', type=int, default=3)
    ap.add_argument('--eval_every', type=int, default=25)
    main(ap.parse_args())
