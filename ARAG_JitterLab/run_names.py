"""RUN NAMES: <cohort>_<Kind>[_<k>]_<Set>_<Weapon>[_<tag>][_<last iteration>]

The COHORT is the teacher a line of work starts from: a teacher run is its own cohort (09_Teacher_...), and every
net made from it - distilled, RL-trained, tested - carries that teacher's number.

  09_Teacher_Walk_Unarmed_Curriculum             fs_teacher run folder (+ its vault page Neural Net/Runs/<name>.md)
  09_Distillation_1_Walk_Unarmed_128x128         fs_student / fs_split run: the 1st distillation of teacher 09
  09_StudentRL_1_Walk_Unarmed_128x128            fs_student_rl run: the 1st RL fine-tune in cohort 09
  08_StudentTest_2_WalkCrouchRamp_Unarmed_821    command_tests page of a cohort-08 student at iteration 821

k counts up by one per cohort and kind (folders in ARAG_JitterLab and pages in the vault's Runs folder both count).
A run gets its last iteration appended when it ends (STOP or done): finish() renames the folder, its vault page and
media and every mention in the vault. A resumed run continues in its folder and is renamed again when it ends.
Older names (Teacher_9_..., Student_6_...) map to the new ones through renames.json (checkpoints still hold them).
"""
import json
import os
import re
from collections import namedtuple

HERE = os.path.dirname(os.path.abspath(__file__))
VAULT = os.path.join(os.path.expanduser('~'), 'Documents', 'Obsidian Vault', 'Claude', 'Active Ragdoll 2026-11')
PAGES = os.path.join(VAULT, 'Neural Net', 'Runs')
PAGE_DIRS = [PAGES, os.path.join(PAGES, 'Old')]
MEDIA = [os.path.join(VAULT, 'media', 'runs'), os.path.join(VAULT, 'media', 'command_tests'), os.path.join(VAULT, 'media', 'game_eval')]
KINDS = ('Teacher', 'Distillation', 'StudentRL', 'StudentTest')
RX = re.compile(r'^(\d{2})_(Teacher|Distillation|StudentRL|StudentTest)(?:_(\d+))?_([A-Z].*?)(?:_(\d+))?$')
Run = namedtuple('Run', 'kind cohort k label it')
RENAMES_P = os.path.join(HERE, 'renames.json')


def renames():
    """old run name -> new (the cohort rename of 6 Dec)"""
    try:
        return json.load(open(RENAMES_P, encoding='utf8'))
    except Exception:
        return {}


def current(name):
    """a run name as it is now (old names through renames.json)"""
    return renames().get(name, name) if name else name


# teacher snapshots (snapshots/*.pt) -> the teacher run they came from
SNAP_TEACHER = {'walk_unarmed_sym_1350.pt': '05_Teacher_Walk_Unarmed_1350',
                'walk_unarmed_sym_1222.pt': '05_Teacher_Walk_Unarmed_1350',
                'walk_crouch_ramp_unarmed_6746.pt': '08_Teacher_WalkCrouchRamp_Unarmed_6746'}


def teacher_run_of(path):
    """the teacher run folder a checkpoint path belongs to (a teacher run name in the path, or a known snapshot)"""
    parts = os.path.normpath(str(path)).replace('\\', '/').split('/')
    for q in parts:
        q = current(q)
        p = parse(q)
        if p and p.kind == 'Teacher':
            return q
    return SNAP_TEACHER.get(parts[-1])


def cohort_of(teacher_path_or_run):
    """the cohort number of a teacher checkpoint path or run name (None if unknown)"""
    r = teacher_run_of(teacher_path_or_run)
    p = parse(r) if r else None
    return p.cohort if p else None


def teacher_link(meta):
    """'teacher [[run page]] (iteration N)' for a student's meta / state dict"""
    run = current(meta.get('teacher_run')) or teacher_run_of(meta.get('teacher', ''))
    it = meta.get('teacher_it')
    name = f'[[{run}]]' if run else str(meta.get('teacher'))
    return f'teacher {name}' + (f' (iteration {it}, `{meta.get("teacher")}`)' if it is not None else '')


def label(set_name):
    """walk_crouch_ramp_unarmed -> WalkCrouchRamp_Unarmed (the last word is the weapon)"""
    p = set_name.split('_')
    return ''.join(w.capitalize() for w in p[:-1]) + '_' + p[-1].capitalize()


def parse(name):
    """-> Run(kind, cohort, k or None, label incl. any tag, last iteration or None) or None"""
    m = RX.match(os.path.basename(str(name).rstrip('/\\')))
    if not m:
        return None
    return Run(m.group(2), int(m.group(1)), int(m.group(3)) if m.group(3) else None, m.group(4),
               int(m.group(5)) if m.group(5) else None)


def _all():
    names = [d for d in os.listdir(HERE) if os.path.isdir(os.path.join(HERE, d))]
    for pd in PAGE_DIRS:
        if os.path.isdir(pd):
            names += [f[:-3] for f in os.listdir(pd) if f.endswith('.md')]
    return [p for p in map(parse, names) if p]


def make(kind, cohort, k, lab, it=None):
    return f'{cohort:02d}_{kind}' + (f'_{k}' if k is not None else '') + f'_{lab}' + (f'_{it}' if it is not None else '')


def next_name(kind, set_name, cohort=None, tag=''):
    """a new run name. Teacher: the next cohort. Others: the next k in the given cohort."""
    lab = label(set_name) + (f'_{tag}' if tag else '')
    runs = _all()
    if kind == 'Teacher':
        return make(kind, max([p.cohort for p in runs if p.kind == 'Teacher'] + [0]) + 1, None, lab)
    assert cohort is not None, f'{kind} needs its cohort (the teacher it starts from)'
    k = max([p.k or 0 for p in runs if p.kind == kind and p.cohort == cohort] + [0]) + 1
    return make(kind, cohort, k, lab)


def latest(kind, set_name, cohort=None):
    """the newest run folder of this kind for this set (any tag / iteration), or None"""
    lab = label(set_name)
    best = None
    for d in os.listdir(HERE):
        p = parse(d)
        if p and p.kind == kind and os.path.isdir(os.path.join(HERE, d)) and (p.label == lab or p.label.startswith(lab + '_')) \
                and (cohort is None or p.cohort == cohort):
            key = (p.cohort, p.k or 0)
            if best is None or key > best[0]:
                best = (key, d)
    return best[1] if best else None


def resolve(run):
    """a run folder by its name (old names too), or short: '09_Teacher', '09_StudentRL_1', '09_Distillation_1'"""
    run = current(run)
    if os.path.isdir(os.path.join(HERE, run)) or os.path.isabs(run):
        return run
    m = re.match(r'^(\d{2})_(Teacher|Distillation|StudentRL|StudentTest)(?:_(\d+))?$', run)
    if m:
        for d in os.listdir(HERE):
            p = parse(d)
            if p and p.kind == m.group(2) and p.cohort == int(m.group(1)) and (m.group(3) is None or p.k == int(m.group(3))) \
                    and os.path.isdir(os.path.join(HERE, d)):
                return d
    return run


def with_iter(name, it):
    p = parse(name)
    if p is None:
        return f'{name}_{it}'
    return make(p.kind, p.cohort, p.k, p.label, it)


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
    for pd in PAGE_DIRS:
        for f in ('', 'Command tests - ', 'Game eval - '):
            pg = os.path.join(pd, f'{f}{old}.md')
            if os.path.exists(pg):
                os.replace(pg, os.path.join(pd, f'{f}{new}.md'))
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
    # remember it: checkpoints keep the old name
    r = renames()
    for k_, v in list(r.items()):
        if v == old:
            r[k_] = new
    r[old] = new
    json.dump(r, open(RENAMES_P, 'w', encoding='utf8'), indent=1)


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
    if parse(old) is None:
        return run
    new = with_iter(old, it)
    try:
        rename_everywhere(old, new)
        print(f'run renamed: {new}', flush=True)
        return os.path.join(os.path.dirname(run.rstrip('/\\')), new)
    except OSError as e:
        print(f'run not renamed ({e}); still {old}', flush=True)
        return run


def test_name(student, it):
    """<cohort>_StudentTest_<k>_<the student's label>_<it>; the same student + iteration reuses its name"""
    p = parse(current(student))
    lab = p.label if p else student
    cohort = p.cohort if p else 0
    for q in _all():
        if q.kind == 'StudentTest' and q.cohort == cohort and q.label == lab and q.it == it:
            return make('StudentTest', cohort, q.k, lab, it)
    k = max([q.k or 0 for q in _all() if q.kind == 'StudentTest' and q.cohort == cohort] + [0]) + 1
    return make('StudentTest', cohort, k, lab, it)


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
