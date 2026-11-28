"""Which crouch? Records a crouched idle three ways and prints his pelvis height (the game's default crouch, dyn 0.6,
dyn 0.4), so the crouch clips use a real crouch.   python crouch_probe.py
"""
import numpy as np
import pandas as pd
from labio import Lab

lab = Lab(keep_recordings=400)
lab.wait_api(8)
print('| crouch | stance column | pelvis at 0.5 / 1 / 2 / 4 s (m) | min / max |')
print('|---|---|---|---|')
for label, dyn in (('game default (ForceStance only)', None), ('dyn 0.6', 0.6), ('dyn 0.4', 0.4)):
    job = {'scenario': 'mocap', 'rate': 60, 'motion': 20, 'stance0': 1, 'duration': 4}
    if dyn is not None:
        job['dyn'] = dyn
    jid, done = lab.run(job)
    d = pd.read_csv(lab.rec_path(jid))
    t, y = d['t'].to_numpy(), d['root.py'].to_numpy()
    at = [float(y[min(np.searchsorted(t, a), len(y) - 1)]) for a in (0.5, 1, 2, 3.9)]
    print(f"| {label} | {sorted(d['ghost.stance'].unique().tolist())} | {' / '.join(f'{v:.2f}' for v in at)} | "
          f'{y.min():.2f} / {y.max():.2f} |', flush=True)
