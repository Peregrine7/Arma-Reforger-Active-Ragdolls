"""COMMAND TESTS: a command-only net (fs_student) driven by generated commands, no clip anywhere.

Every test starts from the idle clip's first frame (the standing start only) and then runs on commands alone:
the CHARACTER's velocity (in its own frame: right, up, forward) and turn rate, as the game would give them, smoothed
over 0.5 s like the clips' commands the teacher learnt. The character's yaw and position are integrated from the
commands, so "where he should be" is known all the time.

Tests (each a batch of variants on the GPU solver):
  start_stop     idle -> walk -> walk another way -> stop
  circle         walking a circle that tightens until he falls (left / right, two speeds)
  circle_fixed   steady circles, radius 6 / 4 / 2 / 1 m
  speed_ramp     a smooth ramp to 1.3x the clip's speed and back, each direction
  turn_spot      turning on the spot at fixed rates
  reversal       forward <-> back, left <-> right, forward <-> left every 2 s
  push           a 0.2 s shove on the chest, 4 directions x 6 strengths, standing and walking
  slope          walking up / down / across a slope, and standing on it, 0..25 %
  noise          walking forward with noise on the velocity and turn commands
  friction       walking, the ground's friction dropping to 0.05..1.0 for 4 s, then back

  python command_tests.py student_walk_unarmed/latest.pt [--only circle,friction] [--no-gifs]
Outputs: <vault>/Neural Net/Runs/<cohort>_StudentTest_<k>_<Set>_<it>.md (run_names.py), media in <vault>/media/command_tests/
"""
import os
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
import argparse
import time
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import fs_joints as fj
import fs_ref as fs
import fs_teacher as T
import fs_student as S
import teacher_report as TR
from fs_teacher import DEV, SUB, H, mv, wrap

DT = SUB * H                     # one decision: 1/30 s
SMOOTH = T.CMD_SMOOTH // SUB     # decisions: the commands are averaged over 0.5 s, as the clips' were
NENV = 64
MEDIA = os.path.join(TR.VAULT, 'media', 'command_tests')
INK, INK2, GRID, BLUE, GHOST, SEQ, CAT = TR.INK, TR.INK2, TR.GRID, TR.SERIES, TR.GHOST, TR.SEQ, TR.CAT


def secs(s):
    return int(round(s / DT))


def smooth_t(x, n=SMOOTH):
    """moving average along axis 1 (time), edges held"""
    if n <= 1:
        return x
    pad = [(0, 0)] * x.ndim
    pad[1] = (n // 2, n - 1 - n // 2)
    xp = np.pad(x, pad, mode='edge')
    c = np.cumsum(xp, axis=1)
    c = np.concatenate([np.zeros_like(c[:, :1]), c], 1)
    return (c[:, n:] - c[:, :-n]) / n


def ramp(t, t0, t1):
    """0 before t0, 1 after t1, smooth (sin^2) between"""
    u = np.clip((t - t0) / max(t1 - t0, 1e-6), 0, 1)
    return np.sin(0.5 * np.pi * u) ** 2


EASE = 2.0      # s: every change of command (start, stop, new direction, new turn rate) eases over this


def profile(t, knots, ease=EASE):
    """a command over time from knots [(t_i, value_i), ...]: the value holds from t_i, and eases (sin^2) from the
    previous value to it over `ease` seconds starting at t_i. Values: scalars or vectors."""
    t0, x0 = knots[0]
    x = np.zeros((len(t),) + np.shape(x0)) + np.asarray(x0, float)
    for (ta, xa), (tb, xb) in zip(knots[:-1], knots[1:]):
        k = ramp(t, tb, tb + ease)
        k = k.reshape((-1,) + (1,) * np.ndim(xb))
        x = x + k * (np.asarray(xb, float) - np.asarray(xa, float))
    return x


def blank(nv, dur):
    Td = secs(dur)
    return dict(v=np.zeros((nv, Td, 3)), w=np.zeros((nv, Td)), stance=np.zeros((nv, Td)), mu=np.ones((nv, Td)), slope=np.zeros((nv, 2)),
                push=np.zeros((nv, Td, 3)), t=np.arange(Td) * DT)


def v3(V2):
    return np.array([V2[0], 0.0, V2[1]])


ZERO = np.zeros(3)


# -- the tests: each returns (labels, timeline dict) -----------------------------------------------------
def t_start_stop(V):
    """idle 1.5 s, ease into a (2 s), hold 3 s, cross-fade to b (2 s), hold 3 s, ease to a stop (2 s), idle"""
    seqs = [('fwd', 'right'), ('fwd', 'left'), ('back', 'left'), ('right', 'fwd'), ('left', 'back')]
    sc = blank(len(seqs), 18.0)
    t = sc['t']
    for i, (a, b) in enumerate(seqs):
        sc['v'][i] = profile(t, [(0, ZERO), (1.5, v3(V[a])), (6.5, v3(V[b])), (11.5, ZERO)])
    return [f'idle → {a} → {b} → stop' for a, b in seqs], sc


def t_circle(V):
    """ease into walking (2 s), ease into a turn of radius 8 m (2 s), then the radius tightens to 0.25 m over 30 s"""
    var = [('left', 1.0), ('right', 1.0), ('left', 0.6), ('right', 0.6)]
    sc = blank(len(var), 38.0)
    t = sc['t']
    v = np.linalg.norm(V['fwd'])
    R = 8.0 * (0.25 / 8.0) ** np.clip((t - 6.0) / 30.0, 0, 1)
    go = ramp(t, 1.0, 1.0 + EASE)
    turn = ramp(t, 4.0, 4.0 + EASE)
    for i, (side, k) in enumerate(var):
        sc['v'][i, :, 2] = k * v * go
        sc['w'][i] = (1 if side == 'left' else -1) * k * v * turn / R
    sc['R'] = np.tile(R, (len(var), 1))
    return [f'{side}, {k:.1f}× walk speed' for side, k in var], sc


def t_circle_fixed(V):
    radii = [6.0, 4.0, 2.0, 1.0]
    var = [(r, s) for s in ('left', 'right') for r in radii]
    sc = blank(len(var), 18.0)
    t = sc['t']
    v = np.linalg.norm(V['fwd'])
    go = ramp(t, 1.0, 1.0 + EASE)
    turn = ramp(t, 4.0, 4.0 + EASE)
    for i, (r, side) in enumerate(var):
        sc['v'][i, :, 2] = v * go
        sc['w'][i] = (1 if side == 'left' else -1) * v * turn / r
    sc['R'] = np.array([[r] for r, _ in var]) * np.ones((1, len(t)))
    return [f'R {r:g} m {side}' for r, side in var], sc


def t_speed_ramp(V):
    dirs = ['fwd', 'back', 'left', 'right']
    sc = blank(len(dirs), 16.0)
    t = sc['t']
    k = 1.3 * (ramp(t, 1.0, 7.0) - ramp(t, 9.0, 15.0))
    for i, d in enumerate(dirs):
        sc['v'][i][:, [0, 2]] = np.outer(k, V[d])
    return [f'{d}: 0 → 1.3× → 0 (6 s ramps)' for d in dirs], sc


def t_turn_spot(V):
    rates = [0.5, 1.0, 1.5, 2.0, 3.0, -1.0, -2.0]
    sc = blank(len(rates), 13.0)
    t = sc['t']
    for i, r in enumerate(rates):
        sc['w'][i] = profile(t, [(0, 0.0), (1.0, r), (9.0, 0.0)])
    return [f'{r:+.1f} rad/s' for r in rates], sc


def t_reversal(V):
    """a, b, a, b ... each held 2 s, each change eased over 2 s (through standing for opposite directions)"""
    pairs = [('fwd', 'back'), ('left', 'right'), ('fwd', 'left')]
    sc = blank(len(pairs), 21.0)
    t = sc['t']
    for i, (a, b) in enumerate(pairs):
        kn = [(0, ZERO)] + [(1.0 + 4 * k, v3(V[a if k % 2 == 0 else b])) for k in range(4)] + [(17.0, ZERO)]
        sc['v'][i] = profile(t, kn)
    return [f'{a} ↔ {b} (2 s hold, 2 s change)' for a, b in pairs], sc


PUSH_N = [100, 200, 300, 450, 600, 800]
PUSH_DIRS = [('from the front', (0, 0, -1)), ('from behind', (0, 0, 1)), ('from the left', (1, 0, 0)), ('from the right', (-1, 0, 0))]
PUSH_T = 4.5


def t_push(V):
    var = [(st, dn, dv, f) for st in ('standing', 'walking') for dn, dv in PUSH_DIRS for f in PUSH_N]
    sc = blank(len(var), 8.0)
    t = sc['t']
    on = ((t >= PUSH_T) & (t < PUSH_T + 0.2)).astype(float)
    for i, (st, dn, dv, f) in enumerate(var):
        if st == 'walking':
            sc['v'][i, :, 2] = np.linalg.norm(V['fwd']) * ramp(t, 1.0, 1.0 + EASE)
        sc['push'][i] = np.outer(on, np.array(dv, float) * f)          # character frame; turned to world in run()
    sc['push_in_g'] = True
    return [f'{st}, {f} N {dn}' for st, dn, dv, f in var], sc


SLOPE_G = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25]
SLOPE_H = ['uphill', 'downhill', 'across', 'standing']


def t_slope(V):
    var = [(h, g) for h in SLOPE_H for g in SLOPE_G]
    sc = blank(len(var), 10.0)
    t = sc['t']
    sc['slope_g'] = np.zeros((len(var), 2))       # slope in the character frame (right, forward); turned in run()
    for i, (h, g) in enumerate(var):
        if h != 'standing':
            sc['v'][i, :, 2] = np.linalg.norm(V['fwd']) * ramp(t, 1.0, 1.0 + EASE)
        sc['slope_g'][i] = {'uphill': (0, g), 'downhill': (0, -g), 'across': (g, 0), 'standing': (0, g)}[h]
    return [f'{h} {g:.0%}' for h, g in var], sc


NOISE = [(0.0, 0.0), (0.1, 0.2), (0.2, 0.4), (0.3, 0.6), (0.5, 1.0)]


def t_noise(V, seeds=3):
    var = [(sv, sw, s) for sv, sw in NOISE for s in range(seeds)]
    sc = blank(len(var), 14.0)
    t = sc['t']
    v = np.linalg.norm(V['fwd'])
    go = ramp(t, 1.0, 1.0 + EASE)
    for i, (sv, sw, s) in enumerate(var):
        rng = np.random.default_rng(100 + s)
        # Ornstein-Uhlenbeck, 0.5 s correlation, stationary std sv / sw, then the 0.5 s command smoothing
        th = DT / 0.5
        nx = np.zeros((len(t), 3))
        for k in range(1, len(t)):
            nx[k] = nx[k - 1] * (1 - th) + np.sqrt(2 * th) * rng.standard_normal(3)
        sc['v'][i, :, 2] = v * go + sv * nx[:, 0] * go
        sc['v'][i, :, 0] = sv * nx[:, 1] * go
        sc['w'][i] = sw * nx[:, 2] * go
    sc['v'], sc['w'] = smooth_t(sc['v']), smooth_t(sc['w'])
    return [f'σv {sv:.1f} m/s, σω {sw:.1f} rad/s, seed {s}' for sv, sw, s in var], sc


FRICTION = [1.0, 0.8, 0.6, 0.4, 0.3, 0.2, 0.15, 0.1, 0.05]
LOW_MU = (4.5, 8.5)


def t_friction(V):
    sc = blank(len(FRICTION), 12.0)
    t = sc['t']
    low = (t >= LOW_MU[0]) & (t < LOW_MU[1])
    for i, m in enumerate(FRICTION):
        sc['v'][i, :, 2] = np.linalg.norm(V['fwd']) * ramp(t, 1.0, 1.0 + EASE)
        sc['mu'][i] = np.where(low, m, 1.0)
    return [f'μ 1.0 → {m:g} ({LOW_MU[0]:g}–{LOW_MU[1]:g} s) → 1.0' for m in FRICTION], sc


def t_crouch(V):
    """the stance command (1 crouched, 0 standing) SWITCHES, as the game's does (the clips switch it in one frame);
    velocities ease over 2 s as everywhere; crouch speeds = the crouch clips'"""
    var = [('stand → crouch → stand', None), ('crouch-walk fwd', 'c_fwd'), ('crouch-walk back', 'c_back'),
           ('crouch-walk left', 'c_left'), ('crouch-walk right', 'c_right'), ('walk fwd, crouch, stand up', 'fwd'),
           ('crouch-walk fwd at walking speed', 'fwd')]
    sc = blank(len(var), 18.0)
    t = sc['t']
    for i, (lab, d) in enumerate(var):
        if d is None:                                   # in place: down at 1.5 s, up at 8 s
            sc['stance'][i] = profile(t, [(0, 0.0), (1.5, 1.0), (8.0, 0.0)], ease=DT)
        elif i == 5:                                    # walking: crouch at 5 s while walking, stand at 10 s, stop at 14 s
            sc['v'][i] = profile(t, [(0, ZERO), (1.0, v3(V[d])), (14.0, ZERO)])
            sc['stance'][i] = profile(t, [(0, 0.0), (5.0, 1.0), (10.0, 0.0)], ease=DT)
        else:                                           # crouch at 1 s, walk 4-10 s, stop, stand at 13 s
            sc['stance'][i] = profile(t, [(0, 0.0), (1.0, 1.0), (13.0, 0.0)], ease=DT)
            sc['v'][i] = profile(t, [(0, ZERO), (4.0, v3(V[d])), (10.0, ZERO)])
    return [lab for lab, _ in var], sc


TESTS = dict(start_stop=t_start_stop, circle=t_circle, circle_fixed=t_circle_fixed, speed_ramp=t_speed_ramp,
             turn_spot=t_turn_spot, reversal=t_reversal, push=t_push, slope=t_slope, noise=t_noise, friction=t_friction,
             crouch=t_crouch)
STANCE_LAG = 2.5    # s: after the stance command rises, the fall line stays at the crouch height this long (he gets up slower)


# -- running ---------------------------------------------------------------------------------------------
class Runner:
    def __init__(self, st, ref, links, skin):
        self.st, self.ref = st, ref
        self.idle = ref.names.index('idle__unarmed')
        self.env = S.make_env(ref, links, skin, NENV, np.ones(len(ref.names)), (1.0, 1.0), 0)
        self.par = np.array([l.parent for l in links])
        self.nonfoot = self.env.nonfoot
        # crouch height drop (pelvis, head; the crouch_idle clip vs the idle clip's first frame): the fall line follows it
        self.dh = self.dhh = 0.0
        if 'crouch_idle__unarmed' in ref.names:
            ci = ref.names.index('crouch_idle__unarmed')
            o0, L = int(ref.off[ci]), int(ref.len[ci])
            Pi, Pc = ref.P[int(ref.off[self.idle])], ref.P[o0:o0 + L].mean(0)
            self.dh = float(Pc[0, 1] - Pi[0, 1])
            self.dhh = float(Pc[ref.head, 1] - Pi[ref.head, 1])

    def run(self, sc):
        """all variants, NENV at a time"""
        nv = sc['w'].shape[0]
        outs = []
        for c0 in range(0, nv, NENV):
            sl = slice(c0, min(nv, c0 + NENV))
            sub = {k: (x[sl] if isinstance(x, np.ndarray) and x.ndim >= 1 and x.shape[0] == nv and k != 't' else x)
                   for k, x in sc.items()}
            outs.append(self.run_chunk(sub))
        if len(outs) == 1:
            return outs[0]
        o = {}
        for k, x in outs[0].items():
            o[k] = np.concatenate([q[k] for q in outs]) if isinstance(x, np.ndarray) and x.shape[0] == outs[0]['tfall'].shape[0] and k != 't' else x
        return o

    def run_chunk(self, sc):
        env, gs, ref = self.env, self.env.gs, self.ref
        nv, Td = sc['w'].shape
        ix = np.minimum(np.arange(NENV), nv - 1)
        tt = lambda x: torch.tensor(np.asarray(x)[ix], dtype=torch.float32, device=DEV)
        v, w, mu, push = tt(sc['v']), tt(sc['w']), tt(sc['mu']), tt(sc['push'])
        stn = np.asarray(sc['stance']) if 'stance' in sc else np.zeros((nv, Td))
        lag = secs(STANCE_LAG)       # the fall line: the most crouched stance command over the last STANCE_LAG s
        stl = np.stack([stn[:, max(0, k - lag):k + 1].max(1) for k in range(Td)], 1)
        st, stl = tt(stn), tt(stl)
        allidx = torch.arange(NENV, device=DEV)
        env.start_f = torch.zeros(NENV, dtype=torch.long, device=DEV)
        env.reset(allidx, cid=torch.full((NENV,), self.idle, dtype=torch.long, device=DEV))
        # foot forces (an input) would be the last run's: start them at his standing weight, even on both feet
        gs.fn.zero_()
        gs.fn[:, env.feet] = env.wt / 2
        # repeats: a tiny nudge of the joint speeds (rad/s), seeded per variant, so a knife-edge shows up
        if 'jitter' in sc:
            jt = tt(sc['jitter'])
            gen = torch.Generator(device=DEV)
            gen.manual_seed(int(sc.get('seed', 0)))
            gs.qd[:, 1:, :3] += jt[:, None, None] * torch.randn(gs.qd[:, 1:, :3].shape, device=DEV, generator=gen)
        gyaw = ref.gyaw[ref.off[self.idle]].repeat(NENV).clone()
        G0 = S.yaw_rows_t(gyaw)
        # slope / push given in the character frame: to world (x, z)
        if 'slope_g' in sc:
            sg = tt(sc['slope_g'])
            sw_ = mv(G0.transpose(1, 2), torch.stack([sg[:, 0], torch.zeros_like(sg[:, 0]), sg[:, 1]], 1))
            slope = sw_[:, [0, 2]]
        else:
            slope = tt(sc['slope'])
        gs.slope[:] = slope
        gs.pos[:, 1] += slope[:, 0] * gs.pos[:, 0] + slope[:, 1] * gs.pos[:, 2]
        if sc.get('push_in_g'):
            push = mv(G0.transpose(1, 2).unsqueeze(1), push)
        R, P, C = env.frames()
        env.cm_prev = env.cmass(C)
        env.prev_abs = env.pose_abs()
        gnd = lambda X: slope[:, 0] * X[..., 0] + slope[:, 1] * X[..., 2]
        h0 = (P[:, 0, 1] - gnd(P[:, 0])).clone()
        hh0 = (P[:, ref.head, 1] - gnd(P[:, ref.head])).clone()
        charp = env.cmass(C)[:, [0, 2]].clone()
        alive = torch.ones(NENV, dtype=torch.bool, device=DEV)
        tfall = torch.full((NENV,), float('nan'), device=DEV)
        rec = {k: [] for k in ('P', 'com', 'yaw', 'vg', 'wy', 'charp', 'gyaw', 'alive', 'ph')}
        chest = ref.chest
        with torch.no_grad():
            for k in range(Td):
                gs.mu[:] = mu[:, k]
                gs.ext.zero_()
                gs.ext[:, chest] = push[:, k]
                env.cmd = dict(gyaw=gyaw, v=v[:, k], w=w[:, k], stance=st[:, k])
                o = env.obs()
                a = self.st.pi(self.st.norm(o))
                env.step(a)
                G = S.yaw_rows_t(gyaw)
                charp = charp + mv(G.transpose(1, 2), v[:, k])[:, [0, 2]] * DT
                gyaw = gyaw + w[:, k] * DT
                R, P, C = env.frames()
                ok = torch.isfinite(P).all(-1).all(-1)
                fell = ((P[:, 0, 1] - gnd(P[:, 0]) < h0 + stl[:, k] * self.dh - T.FALL_PELVIS)
                        | (P[:, ref.head, 1] - gnd(P[:, ref.head]) < hh0 + stl[:, k] * self.dhh - T.FALL_HEAD)
                        | (gs.fn[:, self.nonfoot] > T.CONTACT_N).any(1) | ~ok)
                tfall = torch.where(alive & fell, torch.full_like(tfall, (k + 1) * DT), tfall)
                alive &= ~fell
                rec['P'].append(torch.nan_to_num(P).cpu().numpy().astype(np.float32))
                rec['com'].append(torch.nan_to_num(env.cmass(C)).cpu().numpy())
                rec['yaw'].append(env.yaw_prev.cpu().numpy())
                rec['vg'].append(torch.nan_to_num(mv(S.yaw_rows_t(gyaw), env.vcom)).cpu().numpy())
                rec['wy'].append(env.wyaw.cpu().numpy())
                rec['charp'].append(charp.cpu().numpy())
                rec['gyaw'].append(gyaw.cpu().numpy())
                rec['alive'].append(alive.cpu().numpy())
                rec['ph'].append((P[:, 0, 1] - gnd(P[:, 0])).cpu().numpy())
        gs.ext.zero_()
        gs.slope.zero_()
        env.cmd = None
        out = {k: np.stack(x, 1)[:nv] for k, x in rec.items()}       # (nv, Td, ...)
        out['yaw'] = np.unwrap(out['yaw'], axis=1)
        out['gyaw'] = np.unwrap(out['gyaw'], axis=1)
        out['tfall'] = tfall.cpu().numpy()[:nv]
        out['slope'] = slope.cpu().numpy()[:nv]
        out['cmd_v'], out['cmd_w'], out['mu'], out['t'] = sc['v'], sc['w'], sc['mu'], sc['t'] + DT
        out['cmd_st'] = stn
        out['ph_cmd'] = h0.cpu().numpy()[:nv, None] + stn * self.dh       # the pelvis height the stance command asks for
        out['push_w'] = push.cpu().numpy()[:nv]
        return out


def metrics(o):
    """per variant: survived, fall time, velocity error (m/s, character frame, while up), facing error (deg),
    position drift at the end / fall (m), turn-rate error (rad/s)"""
    al = o['alive']
    n = al.sum(1).clip(1)
    dv = np.linalg.norm(o['vg'][..., [0, 2]] - o['cmd_v'][..., [0, 2]], axis=-1)
    dpsi = np.abs(wrap(torch.tensor(o['yaw'] - o['gyaw'])).numpy())
    drift = np.linalg.norm(o['com'][..., [0, 2]] - o['charp'], axis=-1)
    last = (al.sum(1) - 1).clip(0)
    return dict(ok=al[:, -1], tfall=o['tfall'], v_err=(dv * al).sum(1) / n, face=np.degrees((dpsi * al).sum(1) / n),
                drift=drift[np.arange(len(last)), last], w_err=(np.abs(o['wy'] - o['cmd_w']) * al).sum(1) / n,
                drift_t=drift)


# -- drawing -------------------------------------------------------------------------------------------
def style(ax):
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def save(fig, name):
    os.makedirs(MEDIA, exist_ok=True)
    fig.savefig(os.path.join(MEDIA, name), dpi=100)
    plt.close(fig)
    return name


def mu_color(m):
    """ground tint by friction: earth grey when grippy (1.0), fading to pale ice (0); neutral, so the blue soldier stands out"""
    k = float(np.clip(m, 0, 1))
    earth, ice = np.array([0xc9, 0xc0, 0xb2]), np.array([0xe6, 0xf3, 0xfa])
    c = ice + (earth - ice) * k
    return '#%02x%02x%02x' % tuple(int(x) for x in c)


def gif_job(args):
    """one GIF: side + front view following his pelvis, the ground drawn (slope, friction tint), the character's
    position as a grey marker on the ground"""
    (path, P, par, alive, charp, gyaw, slope, mu, title, t, extra) = args
    from matplotlib.animation import FuncAnimation, PillowWriter
    import matplotlib.patches as mp
    gx, gz = slope
    Td = len(P)
    nl = int(alive.sum())
    last = min(Td, nl + int(1.5 / DT)) if nl < Td else Td
    y0 = gyaw[0]
    fwd = np.array([np.sin(y0), np.cos(y0)])
    if extra.get('follow_heading'):
        fwd = None
    segs = [(p, i) for i, p in enumerate(par) if p >= 0]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.5), gridspec_kw={'width_ratios': [1.5, 1], 'wspace': 0.25})
    ttl = fig.suptitle('', fontsize=9, x=0.02, ha='left')
    art = {}
    for ax, nm in ((a1, 'side'), (a2, 'front')):
        ax.set_aspect('equal')
        ax.set_title(nm, loc='left', fontsize=8, color=INK2)
        ax.tick_params(labelsize=7)
        ax.set_axisbelow(True)
        poly = mp.Polygon(np.zeros((4, 2)), closed=True, color=mu_color(1.0), lw=0)
        ax.add_patch(poly)
        gl, = ax.plot([], [], color=INK2, lw=1.2)
        ch, = ax.plot([], [], marker='^', color=GHOST, ms=9, ls='none')
        body = [ax.plot([], [], color=BLUE, lw=2.2, solid_capstyle='round')[0] for _ in segs]
        art[nm] = (poly, gl, ch, body)
    mtxt = fig.text(0.98, 0.02, '', ha='right', fontsize=7, color=INK2)

    def draw(f):
        fw = fwd if fwd is not None else np.array([np.sin(gyaw[f]), np.cos(gyaw[f])])
        sd = np.array([fw[1], -fw[0]])            # his right
        pel = P[f, 0, [0, 2]]
        for nm, ax, axis in (('side', a1, fw), ('front', a2, sd)):
            poly, gl, ch, body = art[nm]
            c = float(pel @ axis)
            half = 1.5 if nm == 'side' else 1.1
            s = np.linspace(-half, half, 2)
            pts = pel[None, :] + (s[:, None] - 0) * axis[None, :]
            gyv = gx * pts[:, 0] + gz * pts[:, 1]
            xs = c + s
            gl.set_data(xs, gyv)
            ymid = float(gx * pel[0] + gz * pel[1])
            poly.set_xy(np.array([[xs[0], gyv[0]], [xs[1], gyv[1]], [xs[1], ymid - 1.0], [xs[0], ymid - 1.0]]))
            poly.set_color(mu_color(mu[min(f, len(mu) - 1)]))
            cp = charp[f]
            ch.set_data([float(cp @ axis)], [float(gx * cp[0] + gz * cp[1]) + 0.04])
            for L, (p, i) in zip(body, segs):
                L.set_data(P[f, [p, i]][:, [0, 2]] @ axis, P[f, [p, i], 1])
                L.set_color(BLUE if alive[f] else TR.CAT[7])
            ax.set_xlim(c - half, c + half)
            ax.set_ylim(ymid - 0.25, ymid + 2.0)
        state = '' if alive[f] else '  FELL'
        ttl.set_text(f'{title}   t {t[f]:4.1f} s{state}')
        mtxt.set_text(f'μ {mu[min(f, len(mu) - 1)]:.2f}   grey ▲: where the character is' + extra.get('note', ''))
        return []
    anim = FuncAnimation(fig, draw, frames=range(0, last, 2))
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    anim.save(path, writer=PillowWriter(fps=15))
    plt.close(fig)
    return os.path.basename(path)


def gif_args(o, i, run, test, title, extra=None):
    name = f'{run}__{test}__{i:02d}.gif'
    return (os.path.join(MEDIA, name), o['P'][i], o['par'], o['alive'][i], o['charp'][i], o['gyaw'][i], o['slope'][i],
            o['mu'][i], title, o['t'], extra or {})


def top_panel(ax, o, i, color=BLUE, mark_fall=True):
    cp, cm = o['charp'][i], o['com'][i][:, [0, 2]]
    al = o['alive'][i]
    ax.plot(cp[:, 0], cp[:, 1], color=GHOST, lw=1.6, ls='--', label='commanded (character)')
    ax.plot(np.where(al, cm[:, 0], np.nan), np.where(al, cm[:, 1], np.nan), color=color, lw=1.8, label='him (centre of mass)')
    ax.plot(cm[0, 0], cm[0, 1], 'o', color=INK, ms=4)
    if mark_fall and not al[-1]:
        k = int(al.sum())
        ax.plot(cm[k, 0], cm[k, 1], 'x', color=TR.CAT[7], ms=10, mew=2.5)
    ax.set_aspect('equal', 'datalim')
    style(ax)


REPS = 3            # every variant runs 3 times: as given, and twice with the joint speeds nudged (JITTER rad/s)
JITTER = 0.02


def expand(sc, nv):
    """each variant REPS times in a row (the first unperturbed)"""
    out = {k: (np.repeat(x, REPS, 0) if isinstance(x, np.ndarray) and x.ndim >= 1 and x.shape[0] == nv and k != 't' else x)
           for k, x in sc.items()}
    out['jitter'] = np.tile([0.0] + [JITTER] * (REPS - 1), nv)
    return out


def reduce(o_all, m_all, nv):
    """traces: the unperturbed run of each variant; outcome: held in how many of the REPS"""
    n = nv * REPS
    o = {k: (x[::REPS] if isinstance(x, np.ndarray) and x.ndim >= 1 and x.shape[0] == n and k != 't' else x) for k, x in o_all.items()}
    m = {k: x[::REPS] for k, x in m_all.items()}
    m['held_k'] = m_all['ok'].reshape(nv, REPS).sum(1)
    m['ok'] = m['held_k'] == REPS
    return o, m


def outcome(m, i, plain=False):
    """plain: for figure titles (matplotlib draws no emoji)"""
    k = int(m['held_k'][i])
    if k == REPS:
        return f'held {k}/{REPS}' if plain else f'✅ {k}/{REPS}'
    tf = m['tfall'][i]
    return (f'fell at {tf:.1f} s' if np.isfinite(tf) else 'held') + f' (held {k}/{REPS})'


# -- per-test figures + page sections -------------------------------------------------------------------
def fig_start_stop(o, m, labels, run):
    nv = len(labels)
    fig, axs = plt.subplots(nv, 2, figsize=(12, 2.3 * nv), gridspec_kw={'width_ratios': [2.2, 1]}, squeeze=False)
    t = o['t']
    for i in range(nv):
        ax = axs[i, 0]
        al = o['alive'][i]
        for c, (k, lab) in enumerate(((2, 'forward'), (0, 'right'))):
            ax.plot(t, o['cmd_v'][i, :, k], color=CAT[c], lw=1.4, ls='--')
            ax.plot(t, np.where(al, o['vg'][i, :, k], np.nan), color=CAT[c], lw=1.6, label=f'{lab}: him (dashed: command)')
        ax.set_title(f'{labels[i]}  ({outcome(m, i, plain=True)}, drift {m["drift"][i]:.2f} m)', loc='left', fontsize=9)
        ax.set_ylabel('m/s')
        style(ax)
        top_panel(axs[i, 1], o, i)
    axs[0, 0].legend(fontsize=7, frameon=False, ncol=2)
    axs[0, 1].legend(fontsize=7, frameon=False)
    axs[-1, 0].set_xlabel('s')
    fig.suptitle('Start / stop: velocity in the character frame (left), path from above (right)', x=0.01, ha='left', fontweight='bold')
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return [save(fig, f'{run}__start_stop.png')]


def fig_circle(o, m, labels, run, fixed=False):
    nv = len(labels)
    nc = 4
    nr = (nv + nc - 1) // nc
    fig, axs = plt.subplots(nr, nc, figsize=(14, 3.6 * nr + 0.6), squeeze=False)
    for i in range(nv):
        ax = axs.flat[i]
        top_panel(ax, o, i)
        al = o['alive'][i]
        if fixed:
            # path radius: fit his centre-of-mass circle over the last 6 s he was up
            sub = o['com'][i][:, [0, 2]][al][-secs(6):]
            if len(sub) > 30:
                A = np.c_[2 * sub, np.ones(len(sub))]
                cx, cz, cc = np.linalg.lstsq(A, (sub ** 2).sum(1), rcond=None)[0]
                rr = np.sqrt(cc + cx * cx + cz * cz)
                sub_t = f'his radius {rr:.2f} m'
            else:
                sub_t = ''
            ax.set_title(f'{labels[i]}: {outcome(m, i, plain=True)}\n{sub_t}, drift {m["drift"][i]:.2f} m', loc='left', fontsize=9)
        else:
            k = int(al.sum()) - 1
            Rk = o['R'][i][k]
            wk = o['cmd_w'][i][k]
            st = f'held to R {Rk:.2f} m' if al[-1] else f'fell at R {Rk:.2f} m (ω {abs(wk):.2f} rad/s)'
            ax.set_title(f'{labels[i]}: {st}', loc='left', fontsize=9)
    for ax in axs.flat[nv:]:
        ax.set_visible(False)
    axs.flat[0].legend(fontsize=7, frameon=False, loc='lower left')
    ttl = 'Steady circles from above' if fixed else 'Tightening circle from above (radius 8 m → 0.25 m over 30 s, from 6 s)'
    fig.suptitle(ttl + ': grey dashed = commanded path, blue = him, × = fell', x=0.01, ha='left', fontweight='bold')
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return [save(fig, f'{run}__{"circle_fixed" if fixed else "circle"}.png')]


def fig_lines(o, m, labels, run, test, comps, ttl, ylab='m/s', shade=None):
    nv = len(labels)
    fig, axs = plt.subplots(nv, 1, figsize=(11, 2.0 * nv + 0.6), sharex=True, squeeze=False)
    t = o['t']
    for i in range(nv):
        ax = axs[i, 0]
        al = o['alive'][i]
        for c, (key, ck, k, lab) in enumerate(comps):
            ax.plot(t, o[ck][i][:, k] if k is not None else o[ck][i], color=CAT[c], lw=1.3, ls='--')
            y = o[key][i][:, k] if k is not None else o[key][i]
            ax.plot(t, np.where(al, y, np.nan), color=CAT[c], lw=1.7, label=lab)
        if shade is not None:
            s = shade(i)
            if s is not None:
                ax.axvspan(*s, color=GRID, zorder=0)
        ax.set_title(f'{labels[i]}  ({outcome(m, i, plain=True)})', loc='left', fontsize=9)
        ax.set_ylabel(ylab)
        style(ax)
    axs[0, 0].legend(fontsize=7, frameon=False, ncol=4)
    axs[-1, 0].set_xlabel('s')
    fig.suptitle(ttl + ' (dashed: command)', x=0.01, ha='left', fontweight='bold')
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return [save(fig, f'{run}__{test}.png')]


def fig_turn(o, m, labels, run):
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(15, 4.2))
    t = o['t']
    for i in range(len(labels)):
        al = o['alive'][i]
        c = CAT[i % len(CAT)]
        a1.plot(t, o['gyaw'][i] - o['gyaw'][i][0], color=c, lw=1.2, ls='--')
        a1.plot(t, np.where(al, o['yaw'][i] - o['yaw'][i][0], np.nan), color=c, lw=1.7, label=labels[i])
        a2.plot(t, np.where(al, m['drift_t'][i], np.nan), color=c, lw=1.6)
        cw = o['cmd_w'][i][secs(3):secs(9)].mean()
        ww = np.nanmean(np.where(al, o['wy'][i], np.nan)[secs(3):secs(9)]) if al[secs(3):secs(9)].any() else np.nan
        a3.plot([cw], [ww], 'o', color=c, ms=9, mec='white', mew=2)
    lim = 3.3
    a3.plot([-lim, lim], [-lim, lim], color=GHOST, lw=1, ls='--')
    a1.set(title='heading (dashed: command)', xlabel='s', ylabel='rad')
    a2.set(title='centre of mass off the spot', xlabel='s', ylabel='m')
    a3.set(title='turn rate held (3–9 s mean)', xlabel='commanded rad/s', ylabel='his rad/s')
    for ax in (a1, a2, a3):
        style(ax)
    a1.legend(fontsize=7, frameon=False)
    fig.suptitle('Turning on the spot', x=0.01, ha='left', fontweight='bold')
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return [save(fig, f'{run}__turn_spot.png')]


def fig_grid(m, rows, cols, idx, run, test, ttl, rowlab, collab, val=None, vfmt=None):
    """outcome matrix: cell blue (darker = better) = held, with the value; light grey = fell, with the time"""
    fig, ax = plt.subplots(figsize=(1.3 * len(cols) + 2.5, 0.6 * len(rows) + 1.4))
    for r, rv in enumerate(rows):
        for c, cv in enumerate(cols):
            i = idx(r, c)
            if 0 < m['held_k'][i] < REPS:
                col, ink, txt = SEQ[1], INK, f'held {int(m["held_k"][i])}/{REPS}'
            elif m['ok'][i]:
                q = 1.0 if val is None else float(np.clip(1 - val[i] / 2.0, 0.2, 1))
                col = SEQ[int(2 + q * (len(SEQ) - 3))]
                txt = 'held' if val is None else vfmt(val[i])
                ink = 'white'
            else:
                col, ink = '#eeeeee', INK
                txt = f'fell {m["tfall"][i]:.1f}s'
            ax.add_patch(plt.Rectangle((c, r), 0.94, 0.9, color=col))
            ax.text(c + 0.47, r + 0.45, txt, ha='center', va='center', fontsize=8, color=ink)
    ax.set_xlim(0, len(cols))
    ax.set_ylim(len(rows), 0)
    ax.set_xticks(np.arange(len(cols)) + 0.47, [str(c) for c in cols])
    ax.set_yticks(np.arange(len(rows)) + 0.45, rows)
    ax.set_xlabel(collab)
    ax.set_ylabel(rowlab)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(ttl + f'\n(light blue: held in some of the {REPS} repeats only)', loc='left', fontsize=10, fontweight='bold')
    fig.tight_layout()
    return save(fig, f'{run}__{test}.png')


def fig_friction(o, m, labels, run):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.4), gridspec_kw={'width_ratios': [2, 1]})
    t = o['t']
    nv = len(labels)
    for i in range(nv):
        c = SEQ[int(round(i / max(nv - 1, 1) * (len(SEQ) - 1)))]
        al = o['alive'][i]
        a1.plot(t, np.where(al, o['vg'][i][:, 2], np.nan), color=c, lw=1.6, label=f'μ {FRICTION[i]:g}')
        if not al[-1]:
            k = int(al.sum()) - 1
            a1.plot(t[k], o['vg'][i][k, 2], 'x', color=TR.CAT[7], ms=9, mew=2)
        top_panel(a2, o, i, color=c, mark_fall=True)
    a1.plot(t, o['cmd_v'][0][:, 2], color=GHOST, ls='--', lw=1.4, label='command')
    a1.axvspan(*LOW_MU, color=GRID, zorder=0)
    a1.text(sum(LOW_MU) / 2, a1.get_ylim()[1] * 0.95, 'low friction', ha='center', fontsize=8, color=INK2)
    a1.set(title='forward speed (× = fell)', xlabel='s', ylabel='m/s')
    style(a1)
    a1.legend(fontsize=7, frameon=False, ncol=2)
    a2.set_title('paths from above (darker = grippier)', loc='left', fontsize=9)
    fig.suptitle('Friction dropping mid-walk', x=0.01, ha='left', fontweight='bold')
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return [save(fig, f'{run}__friction.png')]


def fig_noise(o, m, labels, run):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.2), gridspec_kw={'width_ratios': [2, 1]})
    t = o['t']
    seeds = len(labels) // len(NOISE)
    for j, (sv, sw) in enumerate(NOISE):
        i = j * seeds
        c = SEQ[1 + j]
        al = o['alive'][i]
        a1.plot(t, o['cmd_v'][i][:, 2] + 2.0 * j, color=GHOST, lw=1.1, ls='--')
        a1.plot(t, np.where(al, o['vg'][i][:, 2], np.nan) + 2.0 * j, color=c, lw=1.6, label=f'σv {sv}, σω {sw}')
    a1.set(title='forward speed, seed 0 of each level (offset 2 m/s per level; dashed: noisy command)', xlabel='s', ylabel='m/s (offset)')
    style(a1)
    a1.legend(fontsize=7, frameon=False)
    x = np.array([sv for sv, _ in NOISE])
    for key, lab, c in (('v_err', 'velocity error (m/s)', CAT[0]), ('drift', 'drift at the end (m)', CAT[1])):
        y = np.array([m[key][j * seeds:(j + 1) * seeds].mean() for j in range(len(NOISE))])
        a2.plot(x, y, 'o-', color=c, lw=1.8, label=lab)
    held = np.array([m['ok'][j * seeds:(j + 1) * seeds].mean() for j in range(len(NOISE))])
    a2.plot(x, held, 's--', color=INK2, lw=1.2, label='share held')
    a2.set(title='by noise level (mean of seeds)', xlabel='σv (m/s); σω = 2 σv')
    style(a2)
    a2.legend(fontsize=7, frameon=False)
    fig.suptitle('Noisy commands', x=0.01, ha='left', fontweight='bold')
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return [save(fig, f'{run}__noise.png')]


def table(labels, m, extra=None):
    L = ['| variant | outcome | velocity error | facing error | turn-rate error | drift at end |' + (' ' + extra[0] + ' |' if extra else ''),
         '|---|---|---|---|---|---|' + ('---|' if extra else '')]
    for i, lab in enumerate(labels):
        L.append(f'| {lab} | {outcome(m, i)} | {m["v_err"][i]:.2f} m/s | {m["face"][i]:.0f}° | {m["w_err"][i]:.2f} rad/s | '
                 f'{m["drift"][i]:.2f} m |' + (f' {extra[1](i)} |' if extra else ''))
    return L


# -- main ------------------------------------------------------------------------------------------------
INTRO = {
    'start_stop': 'Standing 1.5 s, easing into walking one way (2 s), holding 3 s, cross-fading to another way (2 s), holding 3 s, easing to a stop (2 s). The velocity in between is a blend he never saw: how he interpolates.',
    'circle': 'Easing into walking (1–3 s), then into an 8 m circle (4–6 s); from 6 s the radius tightens to 0.25 m over 30 s, until he falls. '
              'The clips he learnt from have no turning while walking.',
    'circle_fixed': 'Easing into walking (1–3 s), then into the circle (4–6 s). His radius is fitted to his last 6 s of path.',
    'speed_ramp': 'Speed ramped smoothly from 0 to 1.3× the clip\'s walking speed, held, and back, in each direction.',
    'turn_spot': 'Standing, easing into a turn rate (1–3 s), holding it, easing out (9–11 s). He learnt no turning clip (the set has none).',
    'reversal': 'Direction changed every 4 s: 2 s easing (through standing for opposite directions), 2 s held.',
    'push': f'A 0.2 s shove on the chest at t = {PUSH_T} s (impulse = force × 0.2 s), standing or walking forward.',
    'slope': 'Walking at the clip\'s speed up, down and across a slope, or standing on it. He learnt on flat ground only.',
    'noise': 'Walking forward with smooth random noise (0.5 s correlation) on the velocity and turn commands, 3 seeds per level.',
    'crouch': 'The stance command (1 crouched, 0 standing), switched at once as the game does (velocities still ease over 2 s): crouching and standing in place, crouch-walking each way (crouch at 1 s, walk 4–10 s, stand at 13 s), crouching and standing up while walking forward, and crouch-walking at walking speed (a speed no crouch clip has). The fall line drops with the stance and stays down 2.5 s after he is told to stand. Upper graph: pelvis height vs the height the command asks for (crouch_idle clip).',
    'friction': 'Walking forward; the ground\'s friction drops from 1.0 to the level for 3–7 s, then back to 1.0. He learnt at 0.6–1.0.'.replace('3–7 s', f'{LOW_MU[0]:g}–{LOW_MU[1]:g} s'),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ckpt')
    ap.add_argument('--only', default=None)
    ap.add_argument('--no-gifs', action='store_true')
    ap.add_argument('--procs', type=int, default=4)
    a = ap.parse_args()
    st, meta = S.load_student(a.ckpt)
    student = os.path.basename(os.path.dirname(os.path.abspath(a.ckpt)))
    ck = torch.load(a.ckpt, map_location='cpu', weights_only=False)
    import run_names as RN
    if ck.get('kind') == 'split' and not RN.parse(student):       # a selector in a sub-folder of the split run
        student = os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(a.ckpt)))) + '_' + student
    run = RN.test_name(student, ck['it'])          # <cohort>_StudentTest_<k>_<Set>_<it>: page + media names
    print(f'page {run}', flush=True)
    links, skin = fs.load_model(fj.REF)
    ref = T.Reference(meta['clips'], links)
    # the clips' walking velocities (character frame, x right / z forward), cruising part
    V = {}
    for d, n in (('fwd', 'walk_fwd'), ('back', 'walk_back'), ('left', 'side_left'), ('right', 'side_right')):
        ci = ref.names.index(f'{n}__unarmed')
        o0, L = int(ref.off[ci]), int(ref.len[ci])
        V[d] = ref.Gvg[o0:o0 + L][:, [0, 2]].mean(0).cpu().numpy()
    for d, n in (('c_fwd', 'crouch_fwd'), ('c_back', 'crouch_back'), ('c_left', 'crouch_left'), ('c_right', 'crouch_right')):
        if f'{n}__unarmed' in ref.names:
            ci = ref.names.index(f'{n}__unarmed')
            o0, L = int(ref.off[ci]), int(ref.len[ci])
            V[d] = ref.Gvg[o0:o0 + L][:, [0, 2]].mean(0).cpu().numpy()
    print('walking velocities (right, fwd):', {k: np.round(v, 2).tolist() for k, v in V.items()})
    runner = Runner(st, ref, links, skin)
    tests = a.only.split(',') if a.only else list(TESTS)
    if 'crouch' in tests and not (S.STANCE_IN and 'c_fwd' in V):
        print('crouch: skipped (this net has no stance input or its set no crouch clips)')
        tests.remove('crouch')
    os.makedirs(MEDIA, exist_ok=True)
    page = ['---', 'cssclasses:', '  - full-width', '---', f'Date: {time.strftime("%Y-%m-%d")}', f'Title: {run}',
            'Tags: #active-ragdoll #training #tests', '', f'# Command tests: {run}', '',
            f'Back to [[Training Plan]] · student [[{student}]] · `python command_tests.py {student}/latest.pt` · net at iteration {ck["it"]} '
            f'({RN.teacher_link(meta)}) · {time.strftime("%Y-%m-%d %H:%M")}', '',
            'No clip anywhere: he starts from the idle clip\'s first frame and then gets only the character\'s commands '
            '(velocity in its own frame and turn rate, as the game gives them). The character\'s heading and position are '
            'integrated from the commands. **Drift** = his centre of mass vs that position. Velocity, facing and turn-rate '
            'errors are means while he is up. GIFs: blue = him (red once fallen), grey ▲ = where the character is, the '
            'ground drawn tilted on slopes and tinted by friction (earth grey = grippy, pale ice = slippery). '
            f'**Repeats:** every variant runs {REPS} times, as given and with the joint speeds nudged by {JITTER} rad/s; '
            f'✅ = held in all {REPS}. Graphs and GIFs show the unperturbed run.', '',
            f'Walking velocities used (the clips\', m/s, right / forward): ' +
            ', '.join(f'{k} ({v[0]:.2f}, {v[1]:.2f})' for k, v in V.items()), '']
    summary = ['## Summary', '', '| test | held | notes |', '|---|---|---|']
    body = []
    gifs = []
    for test in tests:
        t0 = time.time()
        labels, sc = TESTS[test](V)
        nv = len(labels)
        o_all = runner.run(expand(sc, nv))
        o, m = reduce(o_all, metrics(o_all), nv)
        o['par'] = runner.par
        if 'R' in sc:
            o['R'] = sc['R']
        print(f'{test}: {int(m["ok"].sum())}/{len(labels)} held  ({time.time() - t0:.0f} s)', flush=True)
        for i, lab in enumerate(labels):
            print(f'   {lab:40s} {outcome(m, i):16s} v err {m["v_err"][i]:.2f}  face {m["face"][i]:4.0f}  drift {m["drift"][i]:.2f}')
        sec = [f'## {test.replace("_", " ").capitalize()}', '', INTRO[test], '']
        note = ''
        if test == 'start_stop':
            imgs = fig_start_stop(o, m, labels, run)
            gifs += [gif_args(o, i, run, test, labels[i]) for i in range(len(labels))]
        elif test in ('circle', 'circle_fixed'):
            imgs = fig_circle(o, m, labels, run, fixed=test == 'circle_fixed')
            if test == 'circle':
                Rf = [o['R'][i][int(o['alive'][i].sum()) - 1] for i in range(len(labels))]
                note = 'fell at R ' + ', '.join(f'{r:.2f}' for r in Rf) + ' m'
                gifs += [gif_args(o, i, run, test, labels[i], dict(follow_heading=True)) for i in range(len(labels))]
        elif test == 'speed_ramp':
            comps = [('vg', 'cmd_v', 2, 'forward'), ('vg', 'cmd_v', 0, 'right')]
            imgs = fig_lines(o, m, labels, run, test, comps, 'Speed ramps: velocity in the character frame')
        elif test == 'reversal':
            comps = [('vg', 'cmd_v', 2, 'forward'), ('vg', 'cmd_v', 0, 'right')]
            imgs = fig_lines(o, m, labels, run, test, comps, 'Reversals: velocity in the character frame')
            gifs += [gif_args(o, i, run, test, labels[i]) for i in range(len(labels))]
        elif test == 'turn_spot':
            imgs = fig_turn(o, m, labels, run)
            gifs += [gif_args(o, i, run, test, labels[i], dict(follow_heading=True)) for i in (1, 3)]
        elif test == 'push':
            nd, nf = len(PUSH_DIRS), len(PUSH_N)
            imgs = []
            for si, stn in enumerate(('standing', 'walking')):
                imgs.append(fig_grid(m, [d for d, _ in PUSH_DIRS], PUSH_N, lambda r, c, si=si: si * nd * nf + r * nf + c, run,
                                     f'push_{stn}', f'Push, {stn}: held (darker = less drift; number = drift m) or fell',
                                     'shove', 'force (N) for 0.2 s', val=m['drift'], vfmt=lambda x: f'{x:.2f} m'))
                # the strongest shove held from each direction, as a GIF
                for r in range(nd):
                    held = [c for c in range(nf) if m['ok'][si * nd * nf + r * nf + c]]
                    c = held[-1] if held else 0
                    nxt = min(c + 1, nf - 1)
                    for cc in sorted({c, nxt}):
                        i = si * nd * nf + r * nf + cc
                        gifs.append(gif_args(o, i, run, test, labels[i]))
            note = ', '.join(f'{stn}: up to ' + '/'.join(
                str(max([PUSH_N[c] for c in range(nf) if m['ok'][si * nd * nf + r * nf + c]] or [0])) for r in range(nd)) + ' N (front/back/left/right)'
                for si, stn in enumerate(('standing', 'walking')))
        elif test == 'slope':
            ng = len(SLOPE_G)
            imgs = [fig_grid(m, SLOPE_H, [f'{g:.0%}' for g in SLOPE_G], lambda r, c: r * ng + c, run, test,
                             'Slopes: held (number = velocity error m/s) or fell', 'walking', 'grade',
                             val=m['v_err'], vfmt=lambda x: f'{x:.2f}')]
            for r in range(len(SLOPE_H)):
                for c in (2, 4):
                    gifs.append(gif_args(o, r * ng + c, run, test, labels[r * ng + c]))
        elif test == 'noise':
            imgs = fig_noise(o, m, labels, run)
            gifs.append(gif_args(o, len(labels) - 3, run, test, labels[-3]))
        elif test == 'crouch':
            imgs = fig_lines(o, m, labels, run, 'crouch_height', [('ph', 'ph_cmd', None, 'pelvis height')],
                             'Crouch: pelvis height above the ground', ylab='m')
            imgs += fig_lines(o, m, labels, run, test, [('vg', 'cmd_v', 2, 'forward'), ('vg', 'cmd_v', 0, 'right')],
                              'Crouch: velocity in the character frame')
            gifs += [gif_args(o, i, run, test, labels[i]) for i in range(len(labels))]
        elif test == 'friction':
            imgs = fig_friction(o, m, labels, run)
            gifs += [gif_args(o, i, run, test, labels[i]) for i in range(len(labels))]
        sec += [f'![[{x}]]' for x in imgs] + ['']
        sec += table(labels, m) + ['']
        mygifs = [os.path.basename(g[0]) for g in gifs if f'__{test}__' in g[0]]
        if a.no_gifs:       # graphs only: still link the GIFs already drawn (the runs are deterministic)
            mygifs = [g for g in mygifs if os.path.exists(os.path.join(MEDIA, g))]
        if mygifs:
            sec += ['GIFs:', ''] + [f'![[{g}]]' for g in mygifs] + ['']
        body += sec
        summary.append(f'| {test.replace("_", " ")} | {int(m["ok"].sum())} / {len(labels)} (some repeats: {int(((m["held_k"] > 0) & ~m["ok"]).sum())}) | {note} |')
    if gifs and not a.no_gifs:
        print(f'drawing {len(gifs)} GIFs ...', flush=True)
        from multiprocessing import Pool
        with Pool(a.procs) as pool:
            for k, g in enumerate(pool.imap_unordered(gif_job, gifs)):
                if k % 10 == 0:
                    print(f'   {k + 1}/{len(gifs)} {g}', flush=True)
    path = os.path.join(TR.PAGES, f'{run}.md')
    open(path, 'w', encoding='utf8').write('\n'.join(page + summary + [''] + body))
    print('page:', path)


if __name__ == '__main__':
    main()
