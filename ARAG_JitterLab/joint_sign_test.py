"""JOINT SIGN TEST: turn each joint by a KNOWN anatomical motion (built from the body's own right / up / forward
axes, not from the joint table) and check the table reads it with the expected sign and size.

  hip / shoulder:  swing the limb forward (flex +), out to its own side (abd +), turn its front outward (twist +)
  spine / neck:    bend forward (flex +), lean right (abd +), turn right (twist +)
  clavicle:        tip forward (flex +), raise (abd +)
  knee:            shin swings back (flex +);  elbow: forearm swings forward (flex +)
  ankle:           toes up (flex +);           wrist: hand swings forward (flex +)

  python joint_sign_test.py
"""
import numpy as np

import fs_ref as fs
import fs_joints as fj

DEG = 20.0


def rot(axis, deg):
    a = fj.unit(np.asarray(axis, float))
    th = np.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def to_quat(R):
    w = np.sqrt(max(1e-12, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    return np.array([w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)])


def main():
    links, _ = fs.load_model(fj.REF, dt=np.float64, joints=False)
    joints = fj.compute(links)
    right, up, fwd = fj.body_frame(links)
    fails = 0
    for i, (l, j) in enumerate(zip(links, joints)):
        if j is None:
            continue
        side = 1.0 if l.name.endswith('R') else (-1.0 if l.name.endswith('L') else 0.0)
        lateral = right * side if side else right
        seg = fj.seg_dir(links, i)
        Rw = np.asarray(l.rest_R, float)
        k = fj.key_of(l.name)
        if j.kind == 'ball':
            # world rotation axes that make each motion (right-hand rule on the segment's end)
            if k in ('spineLow', 'spineHigh', 'chest', 'neck', 'head'):
                tests = {'flex': np.cross(seg, fwd), 'abd': np.cross(seg, right), 'twist': up}
            elif k == 'clavicle':
                tests = {'flex': np.cross(seg, fwd), 'abd': np.cross(seg, up)}
            else:
                # the limb's front turned outward: about -segment on the right, +segment on the left (external)
                tests = {'flex': np.cross(seg, fwd), 'abd': np.cross(seg, lateral), 'twist': -seg * side}
            for what, ax_w in tests.items():
                # a world rotation of the child about ax_w = a joint rotation in the child's rest frame
                Rj = Rw.T @ rot(ax_w, DEG) @ Rw
                f, a, t = np.degrees(fj.ball_angles(to_quat(Rj), j))
                got = {'flex': f, 'abd': a, 'twist': t}[what]
                ok = got > DEG * 0.5
                fails += not ok
                print(f'{l.name:10s} {what:5s} +{DEG:.0f} -> flex {f:6.1f} abd {a:6.1f} twist {t:6.1f}   {"ok" if ok else "WRONG SIGN"}')
        else:
            m_flex = {'shin': -fwd, 'foot': up}.get(k, fwd)
            # the motion: the segment's end moves toward m_flex
            ax_w = np.cross(seg, m_flex)
            a_w = Rw @ np.asarray(l.axis if l.axis is not None else (1, 0, 0), float)
            # the joint angle that moves it so: + about the hinge axis if it lines up with ax_w
            dq = np.radians(DEG) * (1 if a_w @ ax_w > 0 else -1)
            anat = j.sgn * dq
            ok = anat > 0
            fails += not ok
            print(f'{l.name:10s} flex  +{DEG:.0f} -> joint angle {np.degrees(dq):6.1f}, anatomical {np.degrees(anat):6.1f}   {"ok" if ok else "WRONG SIGN"}')
    print(f'\n{fails} wrong sign(s)')


if __name__ == '__main__':
    main()
