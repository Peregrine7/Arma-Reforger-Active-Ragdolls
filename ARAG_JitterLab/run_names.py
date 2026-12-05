"""RUN NAMES: <Kind>_<number>_<Set>_<Weapon>[_<tag>][_<last iteration>]

  Teacher_8_WalkCrouchRamp_Unarmed_6746     fs_teacher run folder (+ its vault page Neural Net/Runs/<name>.md)
  Student_2_WalkCrouchRamp_Unarmed          fs_student run folder, still training (no iteration yet)
  StudentTest_1_Walk_Unarmed_552            command_tests page of Student_1 at iteration 552

The number counts up by one per kind (folders in ARAG_JitterLab and pages in the vault's Runs folder both count).
A run gets its last iteration appended when it ends (STOP or done): finish() renames the folder, its vault page and
media and every mention in the vault. A resumed run continues in its folder and is renamed again when it ends.
"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
VAULT = os.path.join(os.path.expanduser('~'), 'Documents', 'Obsidian Vault', 'Claude', 'Active Ragdoll 2026-11')
PAGES = os.path.join(VAULT, 'Neural Net', 'Runs')
MEDIA = [os.path.join(VAULT, 'media', 'runs'), os.path.join(VAULT, 'media', 'command_tests')]
KINDS = ('StudentTest', 'Teacher', 'Student')          # longest first: StudentTest_ also starts with Student
RX = re.compile(r'^(StudentTest|Teacher|Student)_(\d+)_(.+?)(?:_(\d+))?$')


def label(set_name):
    """walk_crouch_ramp_unarmed -> WalkCrouchRamp_Unarmed (the last word is the weapon)"""
    p = set_name.split('_')
    return ''.join(w.capitalize() for w in p[:-1]) + '_' + p[-1].capitalize()


def parse(name):
    """-> (kind, number, label incl. any tag, last iteration or None) or None"""
    m = RX.match(os.path.basename(name.rstrip('/\\')))
    return (m.group(1), int(m.group(2)), m.group(3), int(m.group(4)) if m.group(4) else None) if m else None


LEGACY = {'student_walk_crouch_ramp_unarmed': 'Student_2_WalkCrouchRamp_Unarmed'}    # was training during the rename


def _all():
    names = [d for d in os.listdir(HERE) if os.path.isdir(os.path.join(HERE, d))]
    names = [LEGACY.get(d, d) for d in names]
    if os.path.isdir(PAGES):
        names += [f[:-3] for f in os.listdir(PAGES) if f.endswith('.md')]
    return [p for p in map(parse, names) if p]


def next_name(kind, set_name):
    n = max([p[1] for p in _all() if p[0] == kind] + [0]) + 1
    return f'{kind}_{n}_{label(set_name)}'


def latest(kind, set_name):
    """the highest-numbered run folder of this kind for this set (any tag / iteration), or None"""
    lab = label(set_name)
    best = None
    for d in os.listdir(HERE):
        p = parse(d)
        if p and p[0] == kind and os.path.isdir(os.path.join(HERE, d)) and (p[2] == lab or p[2].startswith(lab + '_')):
            if best is None or p[1] > best[0]:
                best = (p[1], d)
    return best[1] if best else None


def resolve(run):
    """a run folder by its name, or by 'Teacher_8' / 'Student_2' alone (whatever its iteration now is)"""
    if os.path.isdir(os.path.join(HERE, run)) or os.path.isabs(run):
        return run
    m = re.match(r'^(StudentTest|Teacher|Student)_(\d+)$', run)
    if m:
        for d in os.listdir(HERE):
            p = parse(d)
            if p and p[0] == m.group(1) and p[1] == int(m.group(2)) and os.path.isdir(os.path.join(HERE, d)):
                return d
    return run


def with_iter(name, it):
    p = parse(name)
    base = name if p is None or p[3] is None else name[:name.rfind('_')]
    return f'{base}_{it}'


def _rx(old):
    # old, not inside a longer name: track_walk_unarmed must not hit track_walk_unarmed_v5 (but does hit <old>__x.png)
    return re.compile(r'(?<![A-Za-z0-9_])' + re.escape(old) + r'(?![A-Za-z0-9]|_(?!_))')


def rename_everywhere(old, new, text_dirs=()):
    """the run folder, its vault page + media (<old>__*), and every mention in the vault's .md files"""
    if old == new:
        return
    src, dst = os.path.join(HERE, old), os.path.join(HERE, new)
    if os.path.isdir(src):
        os.rename(src, dst)
    for f in ('', 'Command tests - '):
        pg = os.path.join(PAGES, f'{f}{old}.md')
        if os.path.exists(pg):
            os.replace(pg, os.path.join(PAGES, f'{new}.md'))
    for md in MEDIA:
        if os.path.isdir(md):
            for f in os.listdir(md):
                if f.startswith(old + '__'):
                    os.replace(os.path.join(md, f), os.path.join(md, new + f[len(old):]))
    rx = _rx(old)
    files = []
    for root, _, fs_ in os.walk(VAULT):
        files += [os.path.join(root, f) for f in fs_ if f.endswith('.md')]
    for d in (dst,) + tuple(text_dirs):
        if os.path.isdir(d):
            files += [os.path.join(d, f) for f in os.listdir(d) if f.endswith(('.json', '.log', '.csv')) and f != 'progress.csv']
    for path in files:
        try:
            s = open(path, encoding='utf8').read()
        except (UnicodeDecodeError, OSError):
            continue
        t = rx.sub(new, s)
        if t != s:
            with open(path, 'w', encoding='utf8', newline='') as f:
                f.write(t)


def finish(run, it, procs=()):
    """at the end of a run (STOP or done): wait for its report processes, then append the last iteration"""
    for p in procs:
        if p is not None:
            try:
                p.wait(timeout=600)
            except Exception:
                pass
    stop = os.path.join(run, 'STOP')
    if os.path.exists(stop):
        os.remove(stop)             # handled: a resume must not stop at once
    old = os.path.basename(run.rstrip('/\\'))
    if parse(LEGACY.get(old, old)) is None:
        return run
    new = with_iter(LEGACY.get(old, old), it)
    try:
        rename_everywhere(old, new)
        print(f'run renamed: {new}', flush=True)
        return os.path.join(os.path.dirname(run.rstrip('/\\')), new)
    except OSError as e:
        print(f'run not renamed ({e}); still {old}', flush=True)
        return run


def test_name(student, it):
    """StudentTest_<n>_<the student's label>_<it>; the same student + iteration reuses its number"""
    p = parse(student)
    lab = p[2] if p else student
    for q in _all():
        if q[0] == 'StudentTest' and q[2] == lab and q[3] == it and os.path.exists(os.path.join(PAGES, f'StudentTest_{q[1]}_{lab}_{it}.md')):
            return f'StudentTest_{q[1]}_{lab}_{it}'
    n = max([q[1] for q in _all() if q[0] == 'StudentTest'] + [0]) + 1
    return f'StudentTest_{n}_{lab}_{it}'


if __name__ == '__main__':
    # python run_names.py finish <run folder>     rename a stopped run by hand (its last iteration from latest.pt)
    import sys
    import torch
    if len(sys.argv) == 3 and sys.argv[1] == 'finish':
        d = os.path.join(HERE, resolve(sys.argv[2]))
        it = torch.load(os.path.join(d, 'latest.pt'), map_location='cpu', weights_only=False)['it']
        finish(d, it)
    else:
        print(__doc__)
