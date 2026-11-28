"""The detector and the source attribution on synthetic recordings with known answers (no Workbench).
Each case must come out as stated - this is what keeps floor impacts from being called jitter."""
import numpy as np

import analyse as an
from labio import COMPS, JointInfo, Meta


class FakeRec:
    def __init__(self, fs, dur=5.0, seed=0):
        rng = np.random.default_rng(seed)
        self.fs = fs
        self.dt = 1.0 / fs
        self.n = int(dur * fs)
        self.duration = self.n * self.dt
        self.t = np.arange(self.n) * self.dt
        self.ctrl = np.floor(self.t * 60)
        self.meta = Meta(tag='fake')
        self.job = {'scenario': 'hold'}
        self.joints = {}
        self.bodies = {}
        for name, par, ch, ie in (('kneeL', 'thighL', 'shinL', 0.05), ('ankleL', 'shinL', 'footL', 0.005), ('hipL', 'pelvis', 'thighL', 0.3)):
            self.meta.joints[name] = JointInfo(name, par, ch, np.full(3, ie), np.ones(3), np.ones(3), np.ones(3), 100, False)
            self.joints[name] = {'w': rng.normal(0, 0.002, (self.n, 3)), 'a': np.zeros((self.n, 3)),
                                 'tau': {c: rng.normal(0, 1e-4, (self.n, 3)) for c in COMPS}}
        for name, m in (('pelvis', 11.0), ('thighL', 8.0), ('shinL', 3.5), ('footL', 1.1)):
            self.meta.bodies[name] = (m, name == 'footL')
            b = {'mass': m, 'pos': np.zeros((self.n, 3)), 'vel': np.zeros((self.n, 3)), 'w': np.zeros((self.n, 3)),
                 'imp': np.zeros(self.n), 'nc': np.zeros(self.n), 'glued': np.zeros(self.n)}
            if name == 'pelvis':
                b['pos'][:, 1] = 1.0
            if name == 'footL':
                b['sole'] = np.zeros((self.n, 3))
                b['imp'][:] = 30.0 * 9.81 * self.dt      # standing: carries weight every step
                b['nc'][:] = 1
            self.bodies[name] = b
        self.mass = sum(b['mass'] for b in self.bodies.values())
        self.weight = self.mass * 9.81

    def frame_rate(self):
        return 60.0

    def osc(self, joint, axis, f_hz, amp_deg, t0, t1, decay=None, pump='md'):
        """Adds an oscillation (angle amplitude amp_deg) and a torque source in phase with the spin (pumping)."""
        t = self.t
        on = (t >= t0) & (t < t1)
        env = np.where(on, 1.0, 0.0)
        if decay:
            env = env * np.exp(-np.maximum(t - t0, 0) / decay)
        if f_hz >= self.fs / 2 - 1e-6:
            carrier = np.where(np.arange(self.n) % 2 == 0, 1.0, -1.0)
        else:
            carrier = np.sin(2 * np.pi * f_hz * t)
        aw = np.radians(amp_deg) * 2 * np.pi * min(f_hz, self.fs / 2)
        w = env * aw * carrier
        self.joints[joint]['w'][:, axis] += w
        ie = self.meta.joints[joint].inertia[axis]
        w_next = np.concatenate([w[1:], [0.0]])
        if pump and f_hz >= self.fs / 2 - 1e-6:
            # every-other-step jitter the way it really arises: an OVER-damping torque (D dt / I > 1) that
            # opposes the spin but reverses it each step
            self.joints[joint]['tau'][pump][:, axis] -= 2.5 * ie * w / self.dt
        elif pump:
            self.joints[joint]['tau'][pump][:, axis] += 20.0 * ie * w_next     # energy in
            self.joints[joint]['tau']['vi'][:, axis] -= 5.0 * ie * w_next      # some damping

    def impact(self, body, t, size=3.0):
        k = int(t * self.fs)
        self.bodies[body]['imp'][k] += size * self.weight * self.dt
        self.bodies[body]['imp'][max(k - 4, 0):k] = 0.0     # in the air just before
        self.bodies[body]['nc'][max(k - 4, 0):k] = 0


def check(name, cond, detail):
    print(f"{'PASS' if cond else 'FAIL'}  {name}: {detail}")
    return cond


def main():
    ok = True
    for fs in (60, 120, 240):
        r = FakeRec(fs)
        res = an.analyse(r)
        ok &= check(f'{fs} Hz quiet standing', not res['findings'], f"{len(res['findings'])} bursts")

        r = FakeRec(fs)
        r.impact('footL', 2.0)
        r.osc('ankleL', 0, fs / 4, 3.0, 2.0, 2.6, decay=0.05)
        r.osc('kneeL', 0, min(fs / 4, 40), 1.5, 2.0, 2.6, decay=0.06)
        res = an.analyse(r)
        ok &= check(f'{fs} Hz landing impact ringing down', not res['findings'],
                    f"{len(res['findings'])} bursts {[an.describe(f) for f in res['findings'][:2]]}")

        r = FakeRec(fs)
        r.osc('kneeL', 0, fs / 2, 0.5, 1.5, 4.0, pump='md')
        res = an.analyse(r)
        f0 = res['findings'][0] if res['findings'] else None
        top = max(f0['sources'], key=f0['sources'].get) if f0 else None
        ok &= check(f'{fs} Hz knee every-other-step jitter from motor damping',
                    bool(f0) and f0['joint'] == 'kneeL' and f0['band'] == 'hi' and f0['kind'] == 'jitter' and top == 'md',
                    an.describe(f0) if f0 else 'not found')

        r = FakeRec(fs)
        r.impact('footL', 1.5)
        r.osc('ankleL', 2, fs / 3, 0.6, 1.5, 4.0, pump='mp')
        res = an.analyse(r)
        f0 = res['findings'][0] if res['findings'] else None
        ok &= check(f'{fs} Hz impact that keeps ringing = jitter', bool(f0) and f0['kind'] == 'jitter after impact' and f0['joint'] == 'ankleL',
                    an.describe(f0) if f0 else 'not found')

        r = FakeRec(fs)
        for tt in np.arange(1.0, 3.5, 0.1):
            r.impact('footL', tt, 1.5)
        r.osc('ankleL', 0, min(fs / 4, 30), 1.0, 1.0, 3.5, pump=None)
        res = an.analyse(r)
        kinds = {f['kind'] for f in res['findings']}
        ok &= check(f'{fs} Hz foot tapping 10x a second = contact chatter', 'contact chatter' in kinds, str(kinds))

        if fs >= 120:
            r = FakeRec(fs)
            r.osc('hipL', 0, 8.0, 1.0, 1.0, 4.5, pump='mu')
            res = an.analyse(r)
            f0 = res['findings'][0] if res['findings'] else None
            top = max(f0['sources'], key=f0['sources'].get) if f0 else None
            ok &= check(f'{fs} Hz 8 Hz hip shake from the muscles', bool(f0) and f0['band'] == 'mid' and top == 'mu',
                        an.describe(f0) if f0 else 'not found')
    print('ALL PASS' if ok else 'SOME FAILED')
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
