"""JOINT AUDIT: the ragdoll model the game built (ARAG_FsRef.txt / fs_model.txt) in ANATOMICAL terms.

For every joint: which of its link-frame axes is the body's side / up / forward axis, and its current limits as
anatomical motions, per side, so sign and range mistakes show up:
  flex  + = forward bend (spine / neck / head bend forward, hip / shoulder swing the limb forward,
            knee / elbow bend, ankle toes-up, wrist palm-side)
  abd   + = away from the midline (limbs out sideways; spine / neck / head lean to that side's right)
  twist + = about the segment's own long axis (external rotation for limbs; turn right for the spine)

  python joint_audit.py                    the shipped reference model
  python joint_audit.py path/to/model.txt  any exported model
"""
import os
import sys
import numpy as np

import fs_ref as fs

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = os.path.join(HERE, '..', 'addons', 'ActiveRagdoll', 'ARAG_Data', 'ARAG_FsRef.txt')


def body_frame(links):
    """the body's anatomical axes in the model's world: right, up, forward (from the feet and the hips)"""
    by = {l.name: l for l in links}
    up = np.array([0.0, 1.0, 0.0])
    fwd = np.zeros(3)
    for s in 'LR':
        f = by['foot' + s]
        fwd += f.rest_R @ f.com          # the foot's centre of mass lies ahead of the ankle
    fwd[1] = 0
    fwd /= np.linalg.norm(fwd)
    right = by['thighR'].rest_P - by['thighL'].rest_P
    right[1] = 0
    right -= fwd * (right @ fwd)
    right /= np.linalg.norm(right)
    if np.cross(right, up) @ fwd < 0:
        print('note: the model world is LEFT-handed for right/up/forward; flex signs below use right x up = forward')
    return right, up, fwd


def segment_dir(links, i):
    """the segment's long axis at rest (world): towards its child's joint, else towards its own centre of mass"""
    kids = [k for k, l in enumerate(links) if l.parent == i]
    l = links[i]
    if kids:
        d = links[kids[0]].rest_P - l.rest_P
    else:
        d = l.rest_R @ l.com
    n = np.linalg.norm(d)
    return d / n if n > 1e-6 else np.array([0.0, 1.0, 0.0])


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT
    links, _ = fs.load_model(path, dt=np.float64)
    right, up, fwd = body_frame(links)
    print(f'model: {os.path.normpath(path)}')
    print(f'body axes (model world): right {np.round(right, 3)}  up {np.round(up, 3)}  forward {np.round(fwd, 3)}\n')
    hdr = f'{"joint":11s} {"type":5s} {"seg dir (R,U,F)":18s} | {"axis map":30s} | {"flex deg":>13s} {"abd deg":>13s} {"twist deg":>13s}'
    print(hdr)
    print('-' * len(hdr))
    for i, l in enumerate(links):
        if l.parent < 0:
            continue
        side = 1 if l.name.endswith('R') else (-1 if l.name.endswith('L') else 0)
        seg = segment_dir(links, i)
        segb = np.array([seg @ right, seg @ up, seg @ fwd])
        # anatomical rotation axes (world): flex about the body's right axis, signed so + swings the segment's end
        # FORWARD; abduction about the body's forward axis, signed so + swings it AWAY from the midline (for the
        # midline chain: towards the right); twist about the segment itself
        flex_ax = right * (1 if np.cross(right, seg) @ fwd > 0 else -1)
        out = right * (side if side != 0 else 1)
        abd_ax = fwd * (1 if np.cross(fwd, seg) @ out > 0 else -1)
        tw_ax = seg * (side if side != 0 else 1)
        lim = l.lim
        R = l.rest_R          # link axes in world (columns)
        names = []
        anat = {}
        n = 3 if l.jtype == 'ball' else 1
        for k in range(n):
            e = R[:, k] if l.jtype == 'ball' else R @ np.asarray(l.axis, dtype=float)
            dots = {'flex': e @ flex_ax, 'abd': e @ abd_ax, 'twist': e @ tw_ax}
            best = max(dots, key=lambda q: abs(dots[q]))
            sg = 1 if dots[best] > 0 else -1
            names.append(f'{"xyz"[k]}={"+" if sg > 0 else "-"}{best}({abs(dots[best]):.2f})')
            if lim is not None:
                lo, hi = np.degrees(lim[k])
                a, b = sorted((sg * lo, sg * hi))
                anat[best] = (a, b)
        def fmt(q):
            return f'{anat[q][0]:6.0f}..{anat[q][1]:<5.0f}' if q in anat else f'{"-":>13s}'
        print(f'{l.name:11s} {l.jtype:5s} {np.array2string(np.round(segb, 2), separator=","):18s} | {" ".join(names):30s} | '
              f'{fmt("flex")} {fmt("abd")} {fmt("twist")}')
    print('\nlimits are box ranges on the rotation vector; a hinge uses one axis. Compare L with R: they should match.')


if __name__ == '__main__':
    main()
