"""fs_train's .npz -> the text file ARAG_FsPolicy reads ($profile:ARAG_JitterLab/fs_policy.txt)"""
import sys, os, numpy as np
src = sys.argv[1] if len(sys.argv) > 1 else 'fs_policy_soldier.npz'
dst = sys.argv[2] if len(sys.argv) > 2 else os.path.join('..', 'profile', 'ARAG_JitterLab', 'fs_policy.txt')
d = np.load(src)
M, mu, sd = d['M'], d['mu'], d['sd']
with open(dst, 'w', encoding='utf8') as f:
    f.write(f'fspolicy {M.shape[1]} {M.shape[0]}\n')
    f.write('joints ' + ' '.join(str(x) for x in d['joints']) + '\n')
    f.write('groups ' + ' '.join(str(x) for x in d['groups']) + '\n')
    f.write(' '.join(f'{x:.9g}' for x in mu) + '\n')
    f.write(' '.join(f'{x:.9g}' for x in sd) + '\n')
    for row in M:
        f.write(' '.join(f'{x:.9g}' for x in row) + '\n')
print(f'wrote {dst}: obs {M.shape[1]}, act {M.shape[0]}, trained to gen {int(d["gen"])}, shove {float(d["shove"]):.0f} N')
