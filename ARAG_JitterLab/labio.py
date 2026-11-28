"""Talking to Workbench (replace mode 6, JITTER LAB) through files in the profile folder, and loading
what it records.

    job.txt        we write (atomically): key = value lines, a new id = a new job
    done_N.txt     the lab writes when job N is finished
    meta_N.txt     the model as built (bodies, joints with inertia / gains, muscles, tuning in effect)
    rec_N.csv      one row per physics step
    lab_status.txt heartbeat every 2 s
"""
import os
import re
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

PROFILE = os.environ.get('ARAG_PROFILE') or os.path.join(os.path.expanduser('~'), 'Documents', 'My Games', 'ArmaReforgerWorkbench', 'profile')
LAB = os.path.join(PROFILE, 'ARAG_JitterLab')
BODY_TAGS = {0: '20body', 1: '11body', 2: '11bodyAnkle'}
COMPS = ['mp', 'md', 'vi', 'sb', 'cl', 'bo', 'mu']
COMP_NAMES = {
    'mp': 'motor stiffness', 'md': 'motor damping', 'vi': 'joint viscosity', 'sb': 'spring-back (past the soft range)',
    'cl': 'per-step torque cap', 'bo': 'limit restitution', 'mu': 'muscles', 'res': 'ENGINE (springs, limits, contacts, constraint forces from neighbours)',
}


def tuning_path(tag):
    return os.path.join(PROFILE, f'ARAG_Tuning_{tag}.txt')


def replace_retry(src, dst, tries=80):
    """os.replace, retried: Workbench has job.txt open for a moment 4x a second (Windows refuses then)"""
    for i in range(tries):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            time.sleep(0.025 + 0.005 * i)
    os.replace(src, dst)


def _read_lines(path, tries=40):
    for i in range(tries):
        try:
            with open(path, encoding='utf8', errors='replace') as f:
                return f.read().splitlines()
        except PermissionError:
            time.sleep(0.025)
    return []


def read_kv(path):
    out = {}
    if not os.path.exists(path):
        return out
    if True:
        for line in _read_lines(path):
            line = line.strip()
            if not line or line.startswith('#') or '=' not in line:
                continue
            k, v = line.split('=', 1)
            out[k.strip()] = v.strip()
    return out


def read_tuning(tag):
    vals = {}
    for k, v in read_kv(tuning_path(tag)).items():
        try:
            vals[k] = float(v)
        except ValueError:
            pass
    return vals


def write_tuning(tag, vals, notes):
    """vals: key -> value; notes: key -> why (evidence). Keeps a one-time backup of the original file."""
    p = tuning_path(tag)
    if os.path.exists(p) and not os.path.exists(p + '.orig'):
        with open(p, encoding='utf8') as a, open(p + '.orig', 'w', encoding='utf8') as b:
            b.write(a.read())
    lines = [f'# ARAG tuning for the {tag} ragdoll - written by the jitter lab ({time.strftime("%Y-%m-%d %H:%M")}).',
             '# Every ragdoll of this body model loads it when it builds. Delete a line to undo that fix.', '']
    for k in sorted(vals):
        if k in notes:
            lines.append(f'# {notes[k]}')
        lines.append(f'{k} = {vals[k]:.6g}')
    tmp = p + '.tmp'
    with open(tmp, 'w', encoding='utf8') as f:
        f.write('\n'.join(lines) + '\n')
    replace_retry(tmp, p)


class Lab:
    def __init__(self, folder=LAB, keep_recordings=40):
        self.dir = folder
        os.makedirs(folder, exist_ok=True)
        self.keep = keep_recordings
        self.next_id = self._first_free_id()

    def _first_free_id(self):
        ids = [int(m.group(1)) for n in os.listdir(self.dir) for m in [re.match(r'(?:done|rec|meta)_(\d+)\.', n)] if m]
        return max(ids, default=0) + 1

    def status(self):
        p = os.path.join(self.dir, 'lab_status.txt')
        if not os.path.exists(p):
            return None, None
        return read_kv(p), time.time() - os.path.getmtime(p)

    def wait_alive(self, timeout=600):
        t0 = time.time()
        warned = False
        while True:
            st, age = self.status()
            if st is not None and age < 8:
                return st
            if not warned:
                print('[lab] waiting for Workbench: Play the world with the test director on REPLACE + replace mode '
                      '"JITTER LAB" (no lab heartbeat in ' + self.dir + ')')
                warned = True
            if time.time() - t0 > timeout:
                raise TimeoutError('no JITTER LAB heartbeat from Workbench')
            time.sleep(1)

    def wait_api(self, need):
        """wait for Workbench playing a build at least this new (ARAG_JitterLab.API in its heartbeat)"""
        warned = False
        while True:
            st, age = self.status()
            if st and age is not None and age < 8 and int(float(st.get('api', 0))) >= need:
                return
            if not warned:
                print(f'[lab] waiting for Workbench playing a build with lab api >= {need} (now: '
                      f'{st.get("api", "none") if st else "no heartbeat"}) - recompile scripts and press Play', flush=True)
                warned = True
            time.sleep(2)

    def submit(self, job):
        """job: dict of keys (scenario, body, rate, duration, tuning overrides...). Returns the job id."""
        jid = self.next_id
        self.next_id += 1
        lines = [f'id = {jid}'] + [f'{k} = {v}' for k, v in job.items()]
        tmp = os.path.join(self.dir, 'job.tmp')
        with open(tmp, 'w', encoding='utf8') as f:
            f.write('\n'.join(lines) + '\n')
        replace_retry(tmp, os.path.join(self.dir, 'job.txt'))
        return jid

    def wait_done(self, jid, timeout):
        p = os.path.join(self.dir, f'done_{jid}.txt')
        t0 = time.time()
        while not os.path.exists(p):
            if time.time() - t0 > timeout:
                raise TimeoutError(f'job {jid} not finished after {timeout:.0f} s')
            st, age = self.status()
            if age is not None and age > 30:
                print(f'[lab] Workbench heartbeat is {age:.0f} s old - is it still playing in lab mode?')
                self.wait_alive()
            time.sleep(0.25)
        time.sleep(0.2)
        return read_kv(p)

    def run(self, job, timeout_extra=60):
        self.wait_alive()
        jid = self.submit(job)
        done = self.wait_done(jid, float(job.get('duration', 6)) + timeout_extra)
        self._prune()
        return jid, done

    def _prune(self):
        recs = sorted((int(m.group(1)), n) for n in os.listdir(self.dir) for m in [re.match(r'rec_(\d+)\.csv$', n)] if m)
        for _, n in recs[:-self.keep] if self.keep > 0 else []:
            try:
                os.remove(os.path.join(self.dir, n))
            except OSError:
                pass

    def rec_path(self, jid):
        return os.path.join(self.dir, f'rec_{jid}.csv')

    def meta_path(self, jid):
        return os.path.join(self.dir, f'meta_{jid}.txt')


@dataclass
class JointInfo:
    name: str
    parent: str
    child: str
    inertia: np.ndarray
    K: np.ndarray
    D: np.ndarray
    Ks: np.ndarray
    max_torque: float
    passive: bool


@dataclass
class Meta:
    tag: str = ''
    phys_dt: float = 1 / 60
    muscles_on: bool = False
    bodies: dict = field(default_factory=dict)      # name -> (mass, has_sole)
    joints: dict = field(default_factory=dict)      # name -> JointInfo
    muscles: dict = field(default_factory=dict)     # name -> (kcap, dcap, [joints])
    tune: dict = field(default_factory=dict)


def _b(s):
    return s.strip().lower() in ('1', 'true')


def load_meta(path):
    m = Meta()
    with open(path, encoding='utf8', errors='replace') as f:
        for line in f:
            p = line.split()
            if not p:
                continue
            if p[0] == 'tag':
                m.tag = p[1]
            elif p[0] == 'phys_dt':
                m.phys_dt = float(p[1])
            elif p[0] == 'muscles':
                m.muscles_on = _b(p[1])
            elif p[0] == 'body':
                m.bodies[p[1]] = (float(p[2]), _b(p[3]))
            elif p[0] == 'joint':
                v = [float(x) if x.lower() not in ('true', 'false') else float(_b(x)) for x in p[4:]]
                m.joints[p[1]] = JointInfo(p[1], p[2], p[3], np.array(v[0:3]), np.array(v[3:6]), np.array(v[6:9]),
                                           np.array(v[9:12]), v[12], bool(v[13]))
            elif p[0] == 'muscle':
                js = [] if p[4] == '-' else p[4].split('|')
                m.muscles[p[1]] = (float(p[2]), float(p[3]), js)
            elif p[0] == 'tune':
                try:
                    m.tune[p[1]] = float(p[2])
                except ValueError:
                    pass
    return m


class Rec:
    """One recording, aligned per physics step k:
       bodies[name]['pos'|'vel'|'w'] (N,3)  state read at step k
       bodies[name]['imp'] (N,)               ground impulse during step k -> k+1 (N s)
       joints[name]['w'] (N,3)                relative spin (joint axes: 0 flex, 1 twist, 2 abd) at step k
       joints[name]['a'] (N,3)                raw angles (rad)
       joints[name]['tau'][c] (N,3)           torque by source, applied over step k -> k+1
    """

    def __init__(self, csv_path, meta_path, job=None):
        self.meta = load_meta(meta_path)
        self.job = job or {}
        df = pd.read_csv(csv_path, on_bad_lines='skip', engine='c')
        df = df.apply(pd.to_numeric, errors='coerce').dropna()
        if len(df) < 20:
            raise ValueError(f'recording too short ({len(df)} rows)')
        n = len(df) - 1
        cur = df.iloc[:n].reset_index(drop=True)
        nxt = df.iloc[1:n + 1].reset_index(drop=True)
        self.n = n
        self.t = cur['t'].to_numpy()
        self.dt = float(np.median(df['dt']))
        self.fs = 1.0 / self.dt
        self.ctrl = cur['ctrl'].to_numpy()
        self.assist = cur['assist'].to_numpy()
        self.step_scale = float(np.median(df['step_scale']))
        self.bodies = {}
        for b, (mass, sole) in self.meta.bodies.items():
            if f'{b}.px' not in df:
                continue
            d = {'mass': mass,
                 'pos': cur[[f'{b}.px', f'{b}.py', f'{b}.pz']].to_numpy(),
                 'vel': cur[[f'{b}.vx', f'{b}.vy', f'{b}.vz']].to_numpy(),
                 'w': cur[[f'{b}.wx', f'{b}.wy', f'{b}.wz']].to_numpy(),
                 'imp': nxt[f'{b}.imp'].to_numpy(), 'nc': nxt[f'{b}.nc'].to_numpy(),
                 'glued': cur[f'{b}.glued'].to_numpy()}
            if sole and f'{b}.sx' in df:
                d['sole'] = cur[[f'{b}.sx', f'{b}.sy', f'{b}.sz']].to_numpy()
            self.bodies[b] = d
        self.joints = {}
        for j in self.meta.joints:
            if f'{j}.w0' not in df:
                continue
            self.joints[j] = {
                'w': nxt[[f'{j}.w0', f'{j}.w1', f'{j}.w2']].to_numpy(),
                'a': nxt[[f'{j}.a0', f'{j}.a1', f'{j}.a2']].to_numpy(),
                'tau': {c: nxt[[f'{j}.{c}.0', f'{j}.{c}.1', f'{j}.{c}.2']].to_numpy() for c in COMPS},
            }
        # leg rig: how far the ankle's two pivot points are apart each step (joint stretch), if recorded
        self.gap = cur['ankle.gap'].to_numpy() if 'ankle.gap' in df else None
        self.mass = sum(b['mass'] for b in self.bodies.values())
        self.weight = self.mass * 9.81
        self.duration = self.n * self.dt

    def frame_rate(self):
        c = self.ctrl
        if c[-1] <= c[0] or self.duration <= 0:
            return 0.0
        return (c[-1] - c[0]) / self.duration
