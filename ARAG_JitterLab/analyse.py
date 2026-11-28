"""Jitter detection and source attribution on one recording.

DETECTION (per joint and axis, two bands):
  hi   above fs/6 up to the physics Nyquist - numerical instability of an explicit force (period 2-6 steps)
  mid  5 Hz .. fs/6                        - visible shaking / limit cycles (controller, contacts, muscles)
  The band-passed relative spin becomes an ANGLE amplitude (deg) from its own frequency, so one threshold
  means the same visible wobble at 60, 120 or 240 Hz.

IMPACTS ARE NOT JITTER: the recording carries the real ground contact impulses (Contact.Impulse). A burst
that starts at an impact and dies within RING_S is a ring-down and is ignored. A burst that outlasts the
ring-down, or impacts that keep coming (> CHATTER_HZ: a foot tapping / chattering), IS jitter.

ATTRIBUTION (energy flow): in the burst's band, the power each torque source puts into the joint's
oscillation, P_c = <tau_c(k) * w(k+1)> (the spin the step ends with). Positive = it pumps energy in (the source); negative = it damps. What the
joint's own torques don't explain (I_e * alpha * w - sum P_c) is the ENGINE's share (engine springs,
limits, contacts, constraint forces from neighbouring joints) - then the neighbours are searched.
"""
import numpy as np
from scipy import signal

from labio import COMPS, COMP_NAMES

THR_DEG = {'hi': 0.15, 'mid': 0.5}   # visible-wobble threshold, angle amplitude (deg)
MID_LO = 6.0        # Hz: below this is sway / settling / falling, not jitter (first real run: 2-5 Hz peaks)
NARROW = 0.45       # a burst must be an OSCILLATION: this share of its band power near one frequency
AIR_S = 0.03        # a body counts as having LANDED only after this long without contact (shorter = flicker)
MIN_S = 0.15        # a burst must last this long
GAP_S = 0.05        # gaps shorter than this join bursts
RING_S = 0.30       # an impact may ring this long
CHATTER_HZ = 6.0    # impacts per second inside a burst = contact chatter
SKIP_S = 0.30       # the start of every trial (reset transient) is not judged
AXES = ['flex', 'twist', 'sideways']


def band_ranges(fs):
    out = {'hi': (fs / 6.0, None)}
    if fs / 6.0 > 7.0:
        out['mid'] = (MID_LO, fs / 6.0)
    return out


def bandpass(x, lo, hi, fs):
    if hi is None:
        sos = signal.butter(2, lo, btype='highpass', fs=fs, output='sos')
    else:
        sos = signal.butter(2, [lo, hi], btype='bandpass', fs=fs, output='sos')
    if len(x) < 30:
        return np.zeros_like(x)
    return signal.sosfiltfilt(sos, x, axis=0)


def movavg(x, n):
    n = max(int(n), 1)
    k = np.ones(n) / n
    return np.convolve(x, k, mode='same')


def amplitude_deg(xb, fs, lo):
    """Angle amplitude (deg) of a band-passed spin signal and its local frequency (Hz)."""
    w = max(3, int(0.06 * fs))
    rms = np.sqrt(np.maximum(movavg(xb * xb, w), 0))
    sc = np.abs(np.diff(np.signbit(xb).astype(np.int8), prepend=0))
    f = movavg(sc.astype(float), w) * fs / 2.0
    f = np.maximum(f, lo)
    return np.degrees(np.sqrt(2.0) * rms / (2 * np.pi * f)), f


def segments(mask, fs):
    gap = int(GAP_S * fs)
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    segs = []
    s = p = idx[0]
    for i in idx[1:]:
        if i - p > gap:
            segs.append((s, p + 1))
            s = i
        p = i
    segs.append((s, p + 1))
    return [(a, b) for a, b in segs if (b - a) / fs >= MIN_S]


def impact_events(rec):
    """Impacts: a body touching down after >= AIR_S in the air, or its ground force jumping above 1.5 x the
    whole body's weight. Contact FLICKER (gaps shorter than AIR_S on a planted foot) is not an impact.
    Returns (step indices, body names)."""
    steps, names = [], []
    air_n = max(2, int(round(AIR_S * rec.fs)))
    for name, b in rec.bodies.items():
        imp = b['imp']
        touching = imp > 1e-6
        run = air_n
        prev = False
        spike_prev = False
        for k in range(rec.n):
            if touching[k]:
                if not prev and run >= air_n and k > 0:
                    steps.append(k)
                    names.append(name)
                run = 0
            else:
                run += 1
            prev = touching[k]
            sp = imp[k] / rec.dt > 1.5 * rec.weight
            if sp and not spike_prev:
                steps.append(k)
                names.append(name)
            spike_prev = sp
    order = np.argsort(steps, kind='stable')
    return np.array(steps, dtype=int)[order], [names[i] for i in order]


def limb_bodies(rec, j, reach=2):
    """Bodies within `reach` joints of joint j's two bodies (the limb a contact can shake it through)"""
    me = rec.meta.joints[j]
    near = {me.parent, me.child}
    for _ in range(reach):
        grow = set(near)
        for oj in rec.meta.joints.values():
            if oj.parent in near or oj.child in near:
                grow |= {oj.parent, oj.child}
        near = grow
    return near


def joint_neighbours(rec, j):
    me = rec.meta.joints[j]
    out = []
    for o, oj in rec.meta.joints.items():
        if o != j and (oj.parent in (me.parent, me.child) or oj.child in (me.parent, me.child)):
            out.append(o)
    return out


def power_rates(rec, j, axis, lo, hi, a, b):
    """Energy-flow rates (1/s, + = pumping) of each torque source on joint j, axis, band, steps [a, b)."""
    J = rec.joints[j]
    ie = max(float(rec.meta.joints[j].inertia[axis]), 1e-6)
    wb = bandpass(J['w'][:, axis], lo, hi, rec.fs)
    seg = slice(a, min(b, rec.n - 1))
    # the work a torque applied over step k -> k+1 does is tau_k * w_(k+1) * dt (the engine moves the bodies
    # with the NEW spin). Averaging w_k and w_(k+1) would cancel exactly at the every-other-step jitter, and
    # this is what shows an over-damping torque (D dt / I > 1: it reverses the spin) as the pump it is
    wmid = wb[seg.start + 1:seg.stop + 1]
    e_osc = 0.5 * ie * np.mean(wb[seg] ** 2) + 1e-12
    out = {}
    tot_own = 0.0
    for c in COMPS:
        tb = bandpass(J['tau'][c][:, axis], lo, hi, rec.fs)
        p = float(np.mean(tb[seg] * wmid))
        out[c] = p / e_osc
        tot_own += p
    alpha = (wb[seg.start + 1:seg.stop + 1] - wb[seg]) / rec.dt
    p_tot = float(np.mean(ie * alpha * wmid))
    out['res'] = (p_tot - tot_own) / e_osc
    return out


def analyse(rec, thr=None):
    thr = thr or THR_DEG
    fs = rec.fs
    skip = int(SKIP_S * fs)
    events, ev_body = impact_events(rec)
    ev_t = events / fs
    ev_body = np.array(ev_body, dtype=object)
    func = function_metrics(rec)
    # judged while he is UP (lying on the ground and rolling is another matter); limp: all of it
    end = rec.n
    if str(rec.job.get('scenario', 'hold')) != 'limp':
        end = min(rec.n, int(func['upright_s'] * fs))
    judged = max(end - skip, 1) / fs
    findings = []
    for j, J in rec.joints.items():
        for axis in range(3):
            for band, (lo, hi) in band_ranges(fs).items():
                xb = bandpass(J['w'][:, axis], lo, hi, fs)
                amp, freq = amplitude_deg(xb, fs, lo)
                mask = amp > thr[band]
                mask[:skip] = False
                mask[end:] = False
                limb = limb_bodies(rec, j)
                for a, b in segments(mask, fs):
                    t0, t1 = a / fs, b / fs
                    win = (ev_t >= t0 - 0.06) & (ev_t <= t1)
                    inside = ev_t[win]
                    local = np.array([bn in limb for bn in ev_body[win]], dtype=bool)
                    kind = 'jitter'
                    a2 = a
                    if inside.size:
                        rate = local.sum() / max(t1 - t0, 1e-3)
                        if rate > CHATTER_HZ and local.sum() >= 3:
                            kind = 'contact chatter'
                        else:
                            tail = int((inside.max() + RING_S) * fs)
                            if b - tail < MIN_S * fs:
                                continue     # an impact ringing down: not jitter
                            a2 = max(a, tail)
                            kind = 'jitter after impact'
                    # an OSCILLATION, not motion: most of the band power near one frequency
                    xs = xb[a2:b] - np.mean(xb[a2:b])
                    if len(xs) < 8:
                        continue
                    fr, pw = signal.periodogram(xs, fs=fs)
                    inb = (fr >= lo) & ((fr <= hi) if hi else (fr > 0))
                    if not inb.any() or pw[inb].sum() <= 0:
                        continue
                    fp = float(fr[inb][np.argmax(pw[inb])])
                    near = inb & (fr >= 0.75 * fp) & (fr <= 1.33 * fp)
                    narrow = float(pw[near].sum() / pw[inb].sum())
                    if narrow < NARROW and kind != 'contact chatter':
                        continue
                    seg_amp = float(np.mean(amp[a2:b]))
                    findings.append({'narrow': narrow,
                        'joint': j, 'band': band, 'lo': lo, 'hi': hi, 'kind': kind,
                        'start': a2 / fs, 'end': t1, 'dur': (b - a2) / fs, 'amp_deg': seg_amp,
                        'peak_deg': float(np.max(amp[a2:b])), 'freq': fp,
                        'score': seg_amp * (b - a2) / fs, 'a': int(a2), 'b': int(b), 'axis': int(axis),
                    })
    for f in findings:
        f['sources'] = power_rates(rec, f['joint'], f['axis'], f['lo'], f['hi'], f['a'], f['b'])
    findings.sort(key=lambda f: -f['score'])
    return {
        'findings': findings,
        'jitter': sum(f['score'] for f in findings) / judged,
        'judged_s': judged,
        'events': int(events.size),
        'function': func,
        'slip': slip_metrics(rec),
        'fs': fs, 'frame_rate': rec.frame_rate(), 'duration': rec.duration,
    }


def finding_score(result, joint, axis, band):
    return sum(f['score'] for f in result['findings'] if f['joint'] == joint and f['axis'] == axis and f['band'] == band) \
        / max(result.get('judged_s', result['duration'] - SKIP_S), 0.1)


def function_metrics(rec):
    """Upright time (pelvis above 60 % of its start height over the ground) and posture drift (deg)."""
    out = {'upright_s': rec.duration, 'drift_deg': 0.0}
    if 'pelvis' in rec.bodies:
        soles = [b['sole'][:, 1] for b in rec.bodies.values() if 'sole' in b]
        ground = min(float(np.min(s[:max(3, int(0.1 * rec.fs))])) for s in soles) if soles else 0.0
        h = rec.bodies['pelvis']['pos'][:, 1] - ground
        k0 = min(int(SKIP_S * rec.fs), rec.n - 1)
        down = np.flatnonzero(h[k0:] < 0.6 * h[k0])
        if down.size:
            out['upright_s'] = (k0 + down[0]) / rec.fs
    k0 = min(int(SKIP_S * rec.fs), rec.n - 1)
    end = min(int(out['upright_s'] * rec.fs), rec.n)
    ds = []
    for j, J in rec.joints.items():
        if j.startswith(('shoulder', 'elbow', 'wrist', 'clavicle', 'neck', 'head')):
            continue
        if end > k0 + 2:
            ds.append(np.degrees(np.mean(np.abs(J['a'][k0:end] - J['a'][k0]))))
    out['drift_deg'] = float(np.mean(ds)) if ds else 0.0
    return out


def slip_metrics(rec):
    """ICE: how fast each sole slides sideways while it carries weight (m/s, and cm per loaded second)."""
    out = {}
    for name, b in rec.bodies.items():
        if 'sole' not in b:
            continue
        load = b['imp'] / rec.dt
        loaded = load > 0.15 * rec.weight
        v = np.diff(b['sole'], axis=0, append=b['sole'][-1:]) / rec.dt
        vh = np.hypot(v[:, 0], v[:, 2])
        # FLICKER: a planted foot losing contact for a step or two (short gaps between contact)
        touching = b['imp'] > 1e-6
        air_n = max(2, int(round(AIR_S * rec.fs)))
        gaps = 0
        run = 0
        seen = False
        for k in range(rec.n):
            if touching[k]:
                if seen and 0 < run < air_n:
                    gaps += 1
                run = 0
                seen = True
            else:
                run += 1
        flick = gaps / max(rec.duration, 0.1)
        # ICE or FLICKER: of the distance the sole slides while it is AT the ground (within 3 cm of its lowest),
        # how much happens in the steps it has no contact (no normal force = no friction: flicker's fault)
        # vs while touching (friction / solver: the material or the contact itself)
        sy = b['sole'][:, 1]
        at_ground = sy < np.percentile(sy, 5) + 0.03
        dist = vh * rec.dt
        tot = dist[at_ground].sum()
        gap_share = float(dist[at_ground & ~touching].sum() / tot) if tot > 1e-6 else 0.0
        touch_slide = float(100 * np.mean(vh[at_ground & touching])) if (at_ground & touching).sum() > 5 else 0.0
        if loaded.sum() < 5:
            out[name] = {'loaded_s': loaded.sum() / rec.fs, 'slip_ms': 0.0, 'slide_cm_per_s': 0.0, 'flicker_per_s': flick,
                         'gap_share': gap_share, 'touch_slide_cm_per_s': touch_slide}
            continue
        out[name] = {'loaded_s': float(loaded.sum() / rec.fs), 'slip_ms': float(np.mean(vh[loaded])),
                     'slide_cm_per_s': float(100 * np.mean(vh[loaded])), 'flicker_per_s': flick,
                     'gap_share': gap_share, 'touch_slide_cm_per_s': touch_slide}
    return out


def describe(f):
    src = sorted(((v, c) for c, v in f['sources'].items()), reverse=True)
    pumps = [f'{COMP_NAMES[c]} +{v:.0f}/s' for v, c in src if v > 0][:3]
    return (f"{f['joint']} {AXES[f['axis']]} [{f['band']}] {f['kind']}: {f['amp_deg']:.2f} deg at {f['freq']:.0f} Hz, "
            f"{f['start']:.2f}-{f['end']:.2f} s | energy in from: " + (', '.join(pumps) if pumps else 'nothing positive'))


def summary(res, top=6):
    lines = [f"jitter index {res['jitter']:.3f} (deg of visible wobble, summed over joints) | "
             f"{len(res['findings'])} bursts | {res['events']} impacts | physics {res['fs']:.0f} Hz, "
             f"controller {res['frame_rate']:.0f} Hz | upright {res['function']['upright_s']:.1f} s, "
             f"drift {res['function']['drift_deg']:.1f} deg"]
    for name, s in res['slip'].items():
        if s['loaded_s'] > 0.2 or s['flicker_per_s'] > 0:
            lines.append(f"  foot {name}: slides {s['slide_cm_per_s']:.1f} cm/s while loaded ({s['loaded_s']:.1f} s loaded), "
                         f"contact flickers {s['flicker_per_s']:.1f}/s, {s['gap_share']:.0%} of its sliding while out of contact")
    for f in res['findings'][:top]:
        lines.append('  ' + describe(f))
    return '\n'.join(lines)


def leg_metrics(rec, job):
    """The knee-down rig: is the foot's ground force RELIABLE, and does the foot stay still?
    steady part = from SKIP_S to the push (if any)."""
    fs = rec.fs
    foot = rec.bodies['foot']
    push = float(job.get('push', 0) or 0)
    k0 = min(int(SKIP_S * fs), rec.n - 1)
    k1 = rec.n if push <= 0 else min(rec.n, int(3.0 * fs))
    s = slice(k0, k1)
    # TRUE ground force from momentum (the engine's contact reports miss up to 90 % of steps on a resting
    # foot): every body's mass x (its up acceleration + g); the harness gives no vertical force. A load given
    # as a force is a constant on top.
    g = 9.81
    load_body = float(job.get('load_body', 0) or 0) > 0.5
    F = np.zeros(rec.n)
    for name, bd in rec.bodies.items():
        if name == 'load' and not load_body:
            F += bd['mass'] * g
            continue
        acc = np.gradient(bd['vel'][:, 1], rec.dt)
        F += bd['mass'] * (acc + g)
    Fs = F[s]
    out = {
        'force_mean': float(np.mean(Fs) / rec.weight),                       # x his weight (1 = all of it)
        'force_cv': float(np.std(Fs) / max(np.mean(Fs), 1e-6)),               # step-to-step spread of the force
        'force_zero': float(np.mean(Fs <= 1e-6)),                              # share of steps with NO ground force
        'spin_rms': float(np.sqrt(np.mean(np.sum(foot['w'][s] ** 2, axis=1)))),  # rad/s
        'vy_rms': float(100 * np.sqrt(np.mean(foot['vel'][s, 1] ** 2))),      # cm/s
        'drift_cm': float(100 * np.hypot(*(foot['pos'][k1 - 1, [0, 2]] - foot['pos'][k0, [0, 2]]))),
        'creep_cm_s': 0.0, 'slip_mu': None,
        'reported': float(np.mean(foot['imp'][s] / rec.dt) / rec.weight),
    }
    # LEAN (balance runs): the shin's tilt from vertical (shin centre -> knee / load), deg
    up = rec.bodies['load']['pos'] - rec.bodies['shin']['pos']
    lean = np.degrees(np.arctan2(np.hypot(up[:, 0], up[:, 2]), up[:, 1]))
    out['lean_max'] = float(np.max(lean))
    out['lean_rms'] = float(np.sqrt(np.mean(lean[s] ** 2)))
    out['fell'] = bool(np.max(lean) > 30)
    gap = getattr(rec, 'gap', None)
    out['gap_mm'] = float(1000 * np.max(gap[s])) if gap is not None else float('nan')
    w_s = rec.bodies['shin']['w'][s]
    out['shin_spin'] = float(np.sqrt(np.mean(np.sum(w_s ** 2, axis=1))))
    out['creep_cm_s'] = out['drift_cm'] / max((k1 - k0) / fs, 0.1)
    # force spectrum: where the force fluctuation sits (Hz) - a solver buzz sits at the top (fs/2)
    x = Fs - np.mean(Fs)
    if len(x) > 16 and np.any(x):
        fr, pw = signal.periodogram(x, fs=fs)
        out['force_peak_hz'] = float(fr[1:][np.argmax(pw[1:])])
        out['force_nyq_share'] = float(pw[fr > fs / 4].sum() / max(pw[1:].sum(), 1e-12))
    else:
        out['force_peak_hz'] = 0.0
        out['force_nyq_share'] = 0.0
    if push > 0:
        v = np.hypot(foot['vel'][:, 0], foot['vel'][:, 2])
        t = np.arange(rec.n) / fs
        run = int(0.1 * fs)
        for k in range(int(3.0 * fs), rec.n - run):
            if np.all(v[k:k + run] > 0.05):
                out['slip_mu'] = float(push * (t[k] - 3.0))
                break
        if out['slip_mu'] is None:
            out['slip_mu'] = float('nan')     # never slid within the trial
    return out


def legs_metrics(rec, csv_path):
    """The pelvis-down rig (two legs, passive): ground force reliability, feet still, pelvis upright, joints tight.
    steady part = from SKIP_S on. Gaps / pelvis-up come from the csv directly."""
    import pandas as pd
    fs = rec.fs
    k0 = min(int(SKIP_S * fs), rec.n - 1)
    s = slice(k0, rec.n)
    g = 9.81
    F = np.zeros(rec.n)
    for bd in rec.bodies.values():
        F += bd['mass'] * (np.gradient(bd['vel'][:, 1], rec.dt) + g)
    Fs = F[s]
    feet = [rec.bodies[n] for n in ('footL', 'footR')]
    pel = rec.bodies['pelvis']
    out = {
        'force_mean': float(np.mean(Fs) / rec.weight),
        'force_cv': float(np.std(Fs) / max(np.mean(Fs), 1e-6)),
        'force_zero': float(np.mean(Fs <= 1e-6)),
        'spin_rms': max(float(np.sqrt(np.mean(np.sum(f['w'][s] ** 2, axis=1)))) for f in feet),
        'vy_rms': max(float(100 * np.sqrt(np.mean(f['vel'][s, 1] ** 2))) for f in feet),
        'creep_cm_s': max(float(100 * np.hypot(*(f['pos'][rec.n - 1, [0, 2]] - f['pos'][k0, [0, 2]]))) for f in feet) / max((rec.n - k0) / fs, 0.1),
        'pelvis_spin': float(np.sqrt(np.mean(np.sum(pel['w'][s] ** 2, axis=1)))),
        'pelvis_vy': float(100 * np.sqrt(np.mean(pel['vel'][s, 1] ** 2))),
        'pelvis_drop_cm': float(100 * (pel['pos'][k0, 1] - np.min(pel['pos'][s, 1]))),
    }
    df = pd.read_csv(csv_path, on_bad_lines='skip').apply(pd.to_numeric, errors='coerce').dropna()
    uy = df['pelvis.uy'].to_numpy()[:rec.n]
    lean = np.degrees(np.arccos(np.clip(uy, -1, 1)))
    out['lean_max'] = float(np.max(lean))
    out['fell'] = bool(np.max(lean) > 30 or out['pelvis_drop_cm'] > 20)
    gaps = {c[4:]: df[c].to_numpy()[:rec.n] for c in df.columns if c.startswith('gap.')}
    for grp in ('ankle', 'knee', 'hip'):
        v = [1000 * np.max(x[k0:]) for n, x in gaps.items() if n.startswith(grp)]
        out[f'gap_{grp}_mm'] = float(max(v)) if v else float('nan')
    x = Fs - np.mean(Fs)
    if len(x) > 16 and np.any(x):
        fr, pw = signal.periodogram(x, fs=fs)
        out['force_peak_hz'] = float(fr[1:][np.argmax(pw[1:])])
    else:
        out['force_peak_hz'] = 0.0
    return out
