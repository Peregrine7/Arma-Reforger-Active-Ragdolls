"""Dev -> release: get addons/ActiveRagdoll ready to pack, and install a pack for the in-game test.

The whole pipeline (Python steps marked *):

  1. Choose the net      * python release_prep.py --net <exported student .txt>
                           (export a checkpoint first: python fs_student.py --export <ckpt> --out <file>.txt)
  2. Ship FATE DESIGN    * python release_prep.py --fates   (profile ARAG_Fates/Poses.txt -> ARAG_Data)
     JOINT DESIGN SAVE already writes ARAG_Data (then python fs_joints.py, as always).
  3. Check + bundle      * python release_prep.py           (checks, then bundle_data.py)
  4. Compile release     * python release_prep.py --compile (Workbench on the release addon alone; close yours first)
  5. Pack                  Workbench (release addon) -> Publish. The pack is made in
                           %LOCALAPPDATA%\\Temp\\Arma Reforger Workbench\\Publishing\\<GUID>\\ before the upload,
                           so it is there even when you cancel the upload or it fails.
  6. Install + test      * python release_prep.py --install, then play (Steam launch options below)
  7. Publish               Workbench -> Publish again, let the upload finish. Commit.

Steps can be combined: python release_prep.py --fates --compile
"""
import argparse
import glob
import os
import re
import shutil
import struct
import subprocess
import sys
import time
import zlib

from labio import PROFILE

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ADDON = os.path.join(ROOT, 'addons', 'ActiveRagdoll')
DATA = os.path.join(ADDON, 'ARAG_Data')
SCRIPTS = os.path.join(ADDON, 'scripts')
SETTINGS = os.path.join(SCRIPTS, 'Game', 'ActiveRagdoll', 'Ragdoll', 'ARAG_RagdollSettings.c')
BUNDLED = os.path.join(SCRIPTS, 'Game', 'ActiveRagdoll', 'Data', 'ARAG_BundledData.c')
GUID = '714AA7680AA13FFA'
PUBLISHING = os.path.join(os.environ.get('LOCALAPPDATA', ''), 'Temp', 'Arma Reforger Workbench', 'Publishing', GUID)
LOCAL_MODS = r'C:\ArmaLocalMods'
INSTALL = os.path.join(LOCAL_MODS, 'ActiveRagdoll_' + GUID)
WORKBENCH = r'C:\Program Files (x86)\Steam\steamapps\common\Arma Reforger Tools\Workbench'
GAME_ADDONS = r'D:\SteamLibrary\steamapps\common\Arma Reforger\addons'
WB_LOGS = os.path.join(ROOT, 'logs')

problems = []


def bad(msg):
    problems.append(msg)
    print('  !! ' + msg)


def ok(msg):
    print('  ok ' + msg)


def note(msg):
    print('  -- ' + msg)


# ---------------------------------------------------------------- the net

def policy_name():
    m = re.search(r's_sFsPolicy\s*=\s*"\$profile:([^"]+)"', open(SETTINGS, encoding='utf-8').read())
    return m.group(1) if m else None


def take_net(src):
    print('[net]')
    if not os.path.isfile(src):
        bad(f'{src}: no such file')
        return
    with open(src, encoding='utf-8') as f:
        head = f.readline()
    if 'student' not in head.lower():
        note(f'first line is "{head.strip()[:60]}" - the game takes student nets only; check it is one')
    name = os.path.basename(src)
    if not name.startswith('ARAG_'):
        name = 'ARAG_' + name
    old = policy_name()
    if old and old != name and os.path.exists(os.path.join(DATA, old)):
        os.makedirs(os.path.join(DATA, 'old'), exist_ok=True)
        shutil.move(os.path.join(DATA, old), os.path.join(DATA, 'old', old))
        note(f'the old net {old} -> ARAG_Data/old/ (not shipped)')
    shutil.copy2(src, os.path.join(DATA, name))
    text = open(SETTINGS, encoding='utf-8').read()
    text = re.sub(r'(s_sFsPolicy\s*=\s*"\$profile:)[^"]+(")', lambda m: m.group(1) + name + m.group(2), text, count=1)
    with open(SETTINGS, 'w', encoding='utf-8', newline='') as f:
        f.write(text)
    ok(f'ships {name} (ARAG_RagdollSettings.s_sFsPolicy)')


# ---------------------------------------------------------------- checks

def needed_files():
    """Every $profile:ARAG_*.txt the release scripts read through Resolve (the shipped data)."""
    names = set()
    for p in glob.glob(os.path.join(SCRIPTS, '**', '*.c'), recursive=True):
        if p == BUNDLED:
            continue
        src = open(p, encoding='utf-8', errors='replace').read()
        names.update(re.findall(r'"\$profile:(ARAG_[A-Za-z0-9_]+\.txt)"', src))
    names.discard('ARAG_FsRefIdle.txt')      # the recorder's raw capture: dev only, never read in release
    names.discard('ARAG_FsBalance.txt')      # ARAG_Ragdoll's field default; ApplyTo always sets s_sFsPolicy
    return names


def text_of(path):
    """The file's bytes with CRLF folded to LF (git and Workbench differ on line endings; the content is what counts)."""
    with open(path, 'rb') as f:
        return f.read().replace(b'\r\n', b'\n')


def check():
    print('[data] addons/ActiveRagdoll/ARAG_Data')
    net = policy_name()
    if not net:
        bad('s_sFsPolicy not found in ARAG_RagdollSettings.c')
    have = {f for f in os.listdir(DATA) if f.endswith('.txt')}
    need = needed_files()
    for n in sorted(need):
        if n in have:
            ok(f'{n} ({os.path.getsize(os.path.join(DATA, n)) // 1024} KB)' + ('  <- the net' if n == net else ''))
        else:
            bad(f'{n}: read by the release scripts but missing from ARAG_Data')
    for n in sorted(have - need):
        note(f'{n}: not read by the release scripts - shipped anyway (move it out of ARAG_Data to drop it)')

    print('[profile] copies that override the shipped data in Workbench (your tests would not test what ships)')
    same = True
    for n in sorted(need & have):
        p = os.path.join(PROFILE, n)
        if os.path.exists(p) and text_of(p) != text_of(os.path.join(DATA, n)):
            same = False
            hint = '  (--fates ships it)' if n in ('ARAG_Fates.txt', 'ARAG_Poses.txt') else ''
            note(f'profile/{n} differs from ARAG_Data/{n}{hint}')
    if same:
        ok('none differ')

    print('[scripts] release must not use the dev addon')
    hits = []
    for p in glob.glob(os.path.join(SCRIPTS, '**', '*.c'), recursive=True):
        for i, line in enumerate(open(p, encoding='utf-8', errors='replace'), 1):
            code = line.split('//', 1)[0].replace('$ActiveRagdollDev:', '')   # a file-system path is fine without it
            if 'ActiveRagdollDev' in code:
                hits.append(f'{os.path.relpath(p, ADDON)}:{i}')
    for h in hits:
        bad(f'{h} names ActiveRagdollDev')
    gproj = open(os.path.join(ADDON, 'addon.gproj'), encoding='utf-8').read()
    if '777499CE1834503C' in gproj:
        bad('addon.gproj depends on the dev addon')
    if not hits and '777499CE1834503C' not in gproj:
        ok('no references')


def bundle():
    print('[bundle] bundle_data.py')
    r = subprocess.run([sys.executable, os.path.join(HERE, 'bundle_data.py')], capture_output=True, text=True)
    for line in (r.stdout + r.stderr).strip().splitlines():
        print('   ' + line)
    if r.returncode:
        bad('bundle_data.py failed')


# ---------------------------------------------------------------- compile

def workbench_running():
    r = subprocess.run(['tasklist', '/FO', 'CSV', '/NH'], capture_output=True, text=True)
    return [l.split(',')[0].strip('"') for l in r.stdout.splitlines() if 'armareforgerworkbench' in l.lower()]


def compile_release(timeout=240):
    print('[compile] Workbench on addons/ActiveRagdoll alone')
    running = workbench_running()
    if running:
        bad(f'Workbench is open ({running[0]}) - close it (or compile there) and run --compile again')
        return
    before = set(os.listdir(WB_LOGS)) if os.path.isdir(WB_LOGS) else set()
    exe = os.path.join(WORKBENCH, 'ArmaReforgerWorkbenchSteamDiag.exe')
    proc = subprocess.Popen([exe, '-addonsDir', GAME_ADDONS + ',' + os.path.join(ROOT, 'addons'),
                             '-gproj', os.path.join(ADDON, 'addon.gproj')], cwd=WORKBENCH)
    t0 = time.time()
    log = None
    result = None
    try:
        while time.time() - t0 < timeout:
            time.sleep(2)
            if log is None:
                new = sorted(set(os.listdir(WB_LOGS)) - before)
                if new:
                    log = os.path.join(WB_LOGS, new[-1], 'script.log')
                continue
            if not os.path.exists(log):
                continue
            text = open(log, encoding='utf-8', errors='replace').read()
            errs = [l for l in text.splitlines() if 'SCRIPT' in l and '(E)' in l]
            if errs or 'Module: Game; loaded' in text or "Can't compile" in text:
                time.sleep(1)
                text = open(log, encoding='utf-8', errors='replace').read()
                errs = [l for l in text.splitlines() if ('SCRIPT' in l and '(E)' in l) or "Can't compile" in l]
                ours = [l for l in text.splitlines() if 'ActiveRagdoll' in l and '(W)' in l]
                result = (errs, ours)
                break
            if proc.poll() is not None:
                break
    finally:
        if proc.poll() is None:
            subprocess.run(['taskkill', '/PID', str(proc.pid), '/T', '/F'], capture_output=True)
    if result is None:
        bad(f'no compile result in {timeout}s (log: {log})')
        return
    errs, ours = result
    for l in errs:
        bad(l.strip())
    if not errs:
        ok('compiles' + (f' ({len(ours)} warnings in our scripts)' if ours else ''))
    note(f'log: {log}')


# ---------------------------------------------------------------- install the pack

def pak_files(path):
    """{name: (offset, packed size, size)} of an Enfusion PAC1 pak (the FILE chunk's tree)."""
    with open(path, 'rb') as f:
        end = os.path.getsize(path)
        pos = 12
        buf = None
        while pos < end:
            f.seek(pos)
            cid = f.read(4)
            sz = struct.unpack('>I', f.read(4))[0]
            if cid == b'FILE':
                buf = f.read(sz)
                break
            pos += 8 + sz
    out = {}
    i = 0

    def entry(prefix):
        nonlocal i
        t, n = buf[i], buf[i + 1]
        name = buf[i + 2:i + 2 + n].decode('utf8', 'replace')
        i += 2 + n
        p = prefix + name
        if t == 0:
            cnt = struct.unpack_from('<I', buf, i)[0]
            i += 4
            for _ in range(cnt):
                entry(p + '/' if p else '')
        else:
            off, cs, us = struct.unpack_from('<III', buf, i)
            i += 24
            out[p] = (off, cs, us)

    if buf:
        entry('')
    return out


def pak_read(path, ent):
    off, cs, us = ent
    with open(path, 'rb') as f:
        f.seek(off)
        d = f.read(cs)
    return zlib.decompress(d) if cs != us else d


def install():
    print('[install] the Workbench pack -> ' + INSTALL)
    pak = os.path.join(PUBLISHING, 'data.pak')
    if not os.path.exists(pak):
        bad(f'no pack at {PUBLISHING} - Workbench (release addon) -> Publish first; cancelling the upload is fine')
        return
    age = (time.time() - os.path.getmtime(pak)) / 60
    note(f'pack from {time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(pak)))} ({age:.0f} min ago)')
    names = pak_files(pak)
    key = next((n for n in names if n.endswith('ARAG_BundledData.c')), None)
    if not key:
        bad('the pack has no ARAG_BundledData.c - the game would find no net')
    elif pak_read(pak, names[key]).replace(b'\r\n', b'\n') != open(BUNDLED, 'rb').read().replace(b'\r\n', b'\n'):
        bad('the pack has an older ARAG_BundledData.c than the addon - Publish again so it ships the current data')
    else:
        ok(f'{len(names)} files, ARAG_BundledData.c in and current')
    if problems:
        bad('not installed')
        return
    if os.path.exists(INSTALL):
        shutil.rmtree(INSTALL)
    shutil.copytree(PUBLISHING, INSTALL)
    ok('installed')
    note('Steam -> Arma Reforger -> Properties -> Launch options:')
    print(f'       -addonsDir "{LOCAL_MODS}" -addons {GUID}')
    note('it will not show in the in-game Mod manager (that lists Workshop downloads); check Settings -> Active Ragdoll')
    note('game log: Documents\\My Games\\ArmaReforger\\logs (look for "[ActiveRagdoll] started")')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--net', help='ship this exported student net (copied into ARAG_Data, s_sFsPolicy updated)')
    ap.add_argument('--fates', action='store_true', help='ship the profile FATE DESIGN files (fate_bundle.py)')
    ap.add_argument('--compile', action='store_true', help='compile the release addon alone in Workbench')
    ap.add_argument('--install', action='store_true', help='only install the Workbench pack for the in-game test')
    a = ap.parse_args()

    if a.install:
        install()
    else:
        if a.net:
            take_net(a.net)
        if a.fates:
            print('[fates] fate_bundle.py')
            r = subprocess.run([sys.executable, os.path.join(HERE, 'fate_bundle.py')], capture_output=True, text=True)
            for line in (r.stdout + r.stderr).strip().splitlines():
                print('   ' + line)
        check()
        if not problems:
            bundle()
        if a.compile and not problems:
            compile_release()

    print()
    if problems:
        print(f'NOT READY: {len(problems)} problem(s) above')
        sys.exit(1)
    if not a.install:
        print('READY to pack: Workbench (release addon) -> Publish; then python release_prep.py --install')


if __name__ == '__main__':
    main()
