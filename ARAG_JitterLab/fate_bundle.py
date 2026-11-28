"""Ship the FATE DESIGN work with the addon: copy the fate table and the designed poses from the profile
($profile:ARAG_Fates.txt, $profile:ARAG_Poses.txt - written by SAVE in director mode FATE DESIGN) into
addons/ActiveRagdoll/ARAG_Data/, which the game reads when the profile has no copy.

  python fate_bundle.py          copy both (the old addon copies are kept as *.bak)
  python fate_bundle.py --show   print what the profile holds, copy nothing
"""
import os
import shutil
import sys

from labio import PROFILE

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.normpath(os.path.join(HERE, '..', 'addons', 'ActiveRagdoll', 'ARAG_Data'))
FILES = ['ARAG_Fates.txt', 'ARAG_Poses.txt']


def main():
    show = '--show' in sys.argv
    for name in FILES:
        src = os.path.join(PROFILE, name)
        if not os.path.exists(src):
            print(f'[fate] {name}: not in the profile (SAVE in FATE DESIGN first) - skipped')
            continue
        with open(src, encoding='utf-8') as f:
            lines = [l.rstrip() for l in f if l.strip() and not l.startswith('#')]
        kinds = {}
        for l in lines:
            k = l.split('|', 1)[0]
            kinds[k] = kinds.get(k, 0) + 1
        print(f'[fate] {name}: ' + ', '.join(f'{v} {k}' for k, v in sorted(kinds.items())))
        if show:
            for l in lines:
                print('   ' + l)
            continue
        dst = os.path.join(DATA, name)
        if os.path.exists(dst):
            shutil.copy2(dst, dst + '.bak')
        shutil.copy2(src, dst)
        print(f'[fate]   -> {dst}')


if __name__ == '__main__':
    main()
