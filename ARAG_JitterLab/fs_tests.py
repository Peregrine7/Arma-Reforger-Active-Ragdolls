"""Checks + buzz/jitter tests for the Featherstone reference (fs_ref.py)."""
import numpy as np
import fs_ref as fs


def freefall():
    links = fs.build_20body()
    fs.set_gains(links)
    sim = fs.Sim(links, ground_y=-100)
    y0 = float(sim.q[0][1][1])
    for _ in range(60):
        sim.step()
    y1 = float(sim.q[0][1][1])
    # semi-implicit Euler over 60 steps of 1/60: sum k=1..60 of g k h^2 = g h^2 * 60*61/2
    expect = fs.G * (1 / 60) ** 2 * 60 * 61 / 2
    return y0 - y1, expect


def limp():
    links = fs.build_20body()
    sim = fs.Sim(links)
    for _ in range(180):
        sim.step()
    return float(sim.q[0][1][1])


def energy_pendulum():
    """two-link chain hanging from a fixed... (free root far above ground, no gains, no gravity check):
    the whole body tumbling in zero g must keep its momentum - angular momentum check"""
    links = fs.build_20body()
    sim = fs.Sim(links, ground_y=-100)
    fs.G_saved = fs.G
    return None


TESTS = [
    ('base: 80.6 kg, 1.1 kg feet, 60 Hz, float32', {}),
    ('float64 (precision check)', {'dt': np.float64}),
    ('feet 12.5 kg (the Bullet 2:1 masses)', {'foot_mass': 12.5}),
    ('upper body x2 (heavy load on light feet)', {'scale_upper': 2.0}),
    ('upper body x3', {'scale_upper': 3.0}),
    ('soft joints (gains x0.25)', {'gain': 0.25}),
    ('stiff joints (gains x10)', {'gain': 10}),
    ('very stiff joints (gains x100)', {'gain': 100}),
    ('soft ankles (300)', {'ankle': 300}),
    ('stiff ground (k 2e6)', {'k_n': 2e6, 'c_n': 10000, 'k_t': 1e6, 'c_t': 6000}),
    ('soft ground (k 5e4)', {'k_n': 5e4, 'c_n': 1500}),
    ('ground at our plane only (skin 0)', {'skin': 0.0}),
    ('dropped 5 cm onto his feet', {'drop': 0.05}),
    ('pushed: 300 N on the chest for 0.1 s', {'push': 300}),
    ('low friction (mu 0.3)', {'mu': 0.3}),
    ('120 Hz', {'h': 1 / 120}),
]

if __name__ == '__main__':
    import sys
    d, e = freefall()
    print(f'free fall 1 s: dropped {d:.4f} m, semi-implicit Euler expects {e:.4f} m')
    print(f'no joint gains, 3 s: pelvis height {limp():.3f} m (stands 0.95; must collapse)')
    only = [int(x) for x in sys.argv[1].split(',')] if len(sys.argv) > 1 else range(len(TESTS))
    print('| test | ground force x weight | force spread | foot speed rms cm/s | foot bounce cm/s | foot creep cm/s | joint speed rms rad/s | pelvis speed rms cm/s | pelvis drop cm | fell | force peak Hz |')
    print('|---|---|---|---|---|---|---|---|---|---|---|')
    for i in only:
        name, kw = TESTS[i]
        r = fs.run(6.0, **kw)
        if 'blew_up_at' in r:
            print(f'| {name} | BLEW UP at {r["blew_up_at"]:.2f} s |||||||||')
            continue
        print(f"| {name} | {r['force_mean']:.3f} | {r['force_cv']:.3%} | {r['foot_v_rms_cm']:.4f} | {r['foot_vy_rms_cm']:.4f} | {r['foot_creep_cm_s']:.4f} | "
              f"{r['joint_v_rms']:.4f} | {r['pelvis_v_rms_cm']:.3f} | {r['pelvis_drop_cm']:.2f} | {'FELL' if r['fell'] else ''} | {r.get('force_peak_hz', 0):.1f} |", flush=True)
