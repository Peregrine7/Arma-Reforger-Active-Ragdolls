"""TRAINING SETS: which recorded clips (mocap/<clip>.csv) each training run uses. One place for the trainer, the
library page (mocap_library.py) and the checks.

  python clip_sets.py            every set, its clips, and any clip that is missing
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))

# STANDING, unarmed: on his feet the whole clip, upright stance. Left out: jump (its right arm swings ~120 deg past
# range), stance_cycle (goes prone), and everything crouched or changing stance (crouch_*, crouch_down, stand_up,
# walk_crouch, crouchwalk_stand). sprint_fwd left out (5 Dec): the game snaps him from standing to 5.6 m/s; it comes
# back as accel_fwd (walk -> run -> sprint in one smooth clip) once that is recorded.
_STAND = ('idle', 'turn',
          'walk_fwd', 'walk_back', 'side_left', 'side_right',
          'walk_stop', 'walk_stop_back', 'walk_stop_left', 'walk_stop_right',
          'run_fwd', 'run_back', 'run_left', 'run_right')

# WALK: standing still and walking every direction (with the stops), unarmed - the first set on the symmetric model
_WALK = ('idle',
         'walk_fwd', 'walk_back', 'side_left', 'side_right',
         'walk_stop', 'walk_stop_back', 'walk_stop_left', 'walk_stop_right')

# WALK + CROUCH + SPEED RAMP (6 Dec): the walk set, every crouch clip (idle, moving, stops, going down / up), and
# accel_fwd (walk -> run -> sprint). No standing starts: moving clips start at cruising speed (start_frame).
_CROUCH = ('crouch_idle', 'crouch_fwd', 'crouch_back', 'crouch_left', 'crouch_right',
           'crouch_stop_fwd', 'crouch_stop_back', 'crouch_stop_left', 'crouch_stop_right',
           'crouch_down', 'stand_up', 'walk_crouch', 'crouchwalk_stand')
_WALK_CROUCH_RAMP = _WALK + _CROUCH + ('accel_fwd',)

SETS = {
    'walk_unarmed': tuple(f'{m}__unarmed' for m in _WALK),
    'walk_crouch_ramp_unarmed': tuple(f'{m}__unarmed' for m in _WALK_CROUCH_RAMP),
    'stand_unarmed': tuple(f'{m}__unarmed' for m in _STAND),
}


# STARTS: the recorder starts every clip from standstill and the game snaps the soldier up to speed (0.15-0.75 s,
# no body could do it). The net takes over a soldier who is already moving, so these clips start where the root first
# reaches cruising speed: training spawns and evals all begin mid-stride. A clip with a game SNAP early on (turn: the
# game spins him ~165 deg in 0.2 s) starts once he has settled after it.
MOVING = ('walk', 'side', 'run', 'sprint', 'accel', 'crouch_fwd', 'crouch_back', 'crouch_left', 'crouch_right',
          'crouch_stop', 'crouchwalk')
RAMP = ('accel', 'crouchwalk')   # speed changing through the clip: start once he moves at RAMP_V, not at 90 % of the top speed
RAMP_V = {'accel': 1.0, 'crouchwalk': 0.7}

SETTLE = 6          # frames past the 90 %-of-cruise point


SNAP_DEG_S = 600.0  # the game turning his pelvis faster than this (deg/s) is a snap (turn: ~1000); strafing
                    # swings the pelvis ~100 deg at up to ~430 deg/s, which is real
SETTLE_SPEED = 0.15 # m/s: after a snap, start once the root is this slow again


def snap_end(root_p, root_q):
    """after a game SNAP in the first 60 % of the clip (the turn clip spins him ~165 deg in 0.2 s): the first frame
    where he has settled (slow root, slow yaw); 0 if no snap"""
    import numpy as np
    w, x, y, z = np.asarray(root_q, float).T
    yaw = np.unwrap(np.arctan2(2 * (x * z + w * y), 1 - 2 * (x * x + y * y)))
    rate = np.degrees(np.abs(np.convolve(np.gradient(yaw) * 60.0, np.ones(5) / 5, 'same')))
    n = len(yaw)
    snaps = np.nonzero(rate[:int(0.6 * n)] > SNAP_DEG_S)[0]
    if len(snaps) == 0:
        return 0
    p = np.asarray(root_p)[:, [0, 2]]
    v = np.convolve(np.linalg.norm(np.gradient(p, axis=0), axis=1) * 60.0, np.ones(9) / 9, 'same')
    for k in range(snaps[-1] + 1, n):
        if v[k] < SETTLE_SPEED and rate[k] < 30.0:
            return k
    return 0


def start_frame(name, root_p, root_q=None):
    """first frame used of clip `name` (root_p / root_q: its root positions and rotations): 0, where it reaches
    cruising speed (moving clips), or where he has settled after a game snap (turn)"""
    import numpy as np
    if not name.split('__')[0].startswith(MOVING):
        return snap_end(root_p, root_q) if root_q is not None else 0
    p = np.asarray(root_p)[:, [0, 2]]
    v = np.linalg.norm(np.diff(p, axis=0), axis=1) * 60.0
    v = np.convolve(v, np.ones(15) / 15, 'same')
    cruise = np.percentile(v, 90)
    if name.split('__')[0].startswith(RAMP):
        rv = next(x for k_, x in RAMP_V.items() if name.split('__')[0].startswith(k_))
        return min(int(np.argmax(v >= rv)) + SETTLE, len(p) // 2)
    if cruise < 0.3:
        return 0
    return min(int(np.argmax(v >= 0.9 * cruise)) + SETTLE, len(p) // 2)


def recorded(name):
    return os.path.exists(os.path.join(HERE, 'mocap', name + '.csv'))


def clips(set_name):
    """the set's clips that are recorded (raises if any is missing: a set never trains on part of itself silently)"""
    want = SETS[set_name]
    miss = [c for c in want if not recorded(c)]
    if miss:
        raise FileNotFoundError(f'{set_name}: not recorded: {", ".join(miss)}')
    return list(want)


def sets_of(clip):
    return [s for s, cs in SETS.items() if clip in cs]


if __name__ == '__main__':
    for s, cs in SETS.items():
        miss = [c for c in cs if not recorded(c)]
        print(f'{s}: {len(cs)} clips' + (f', MISSING {miss}' if miss else ', all recorded'))
        for c in cs:
            line = c
            if recorded(c):
                import pandas as pd
                df = pd.read_csv(os.path.join(HERE, 'mocap', c + '.csv'), usecols=['root.px', 'root.py', 'root.pz', 'root.qw', 'root.qx', 'root.qy', 'root.qz'])
                s = start_frame(c, df[['root.px', 'root.py', 'root.pz']].to_numpy(), df[['root.qw', 'root.qx', 'root.qy', 'root.qz']].to_numpy())
                line += f'  {len(df) / 60:.1f} s' + (f', starts {s / 60:.2f} s in' if s else '')
            print('  ', line)
