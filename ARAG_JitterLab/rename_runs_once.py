"""One-off (6 Dec): the old run names -> Teacher_/Student_/StudentTest_<n>_... (run_names.py). --go to do it."""
import os
import sys
import run_names as RN

TEACHERS = [      # by start time
    ('track_stand_unarmed_v1', 'Teacher_1_Stand_Unarmed_1813'),
    ('track_stand_unarmed_v2', 'Teacher_2_Stand_Unarmed_7890'),
    ('track_stand_unarmed_v3_aborted', 'Teacher_3_Stand_Unarmed_Aborted_20'),
    ('track_stand_unarmed', 'Teacher_4_Stand_Unarmed_32'),
    ('track_walk_unarmed', 'Teacher_5_Walk_Unarmed_1350'),
    ('track_v5_smoke', 'Teacher_6_Walk_Unarmed_Smoke_1'),
    ('track_walk_unarmed_v5', 'Teacher_7_Walk_Unarmed_1836'),
    ('track_walk_crouch_ramp_unarmed', 'Teacher_8_WalkCrouchRamp_Unarmed_6746'),
    ('student_walk_unarmed', 'Student_1_Walk_Unarmed_552'),
    ('student_walk_crouch_ramp_unarmed', 'Student_2_WalkCrouchRamp_Unarmed'),
]
TEST_OLD, TEST_NEW = 'Command tests - student_walk_unarmed', 'StudentTest_1_Walk_Unarmed_552'
go = '--go' in sys.argv


def say(*a):
    print(('' if go else '[dry] ') + ' '.join(map(str, a)))


# 1. the command-test page and its media first (its media share the student's prefix)
ct = RN.MEDIA[1]
pg = os.path.join(RN.PAGES, TEST_OLD + '.md')
say('page', TEST_OLD, '->', TEST_NEW)
if go and os.path.exists(pg):
    s = open(pg, encoding='utf8').read().replace('student_walk_unarmed__', TEST_NEW + '__')
    s = s.replace('Title: ' + TEST_OLD, 'Title: ' + TEST_NEW)
    open(os.path.join(RN.PAGES, TEST_NEW + '.md'), 'w', encoding='utf8', newline='').write(s)
    os.remove(pg)
n = 0
for f in os.listdir(ct):
    if f.startswith('student_walk_unarmed__'):
        n += 1
        if go:
            os.replace(os.path.join(ct, f), os.path.join(ct, TEST_NEW + f[len('student_walk_unarmed'):]))
say(n, 'command-test media renamed')
if go:
    for root, _, fs_ in os.walk(RN.VAULT):
        for f in fs_:
            if f.endswith('.md'):
                p = os.path.join(root, f)
                s = open(p, encoding='utf8').read()
                if TEST_OLD in s:
                    open(p, 'w', encoding='utf8', newline='').write(s.replace(TEST_OLD, TEST_NEW))

# 2. the runs, longest old names first (track_walk_unarmed_v5 before track_walk_unarmed)
for old, new in sorted(TEACHERS, key=lambda x: -len(x[0])):
    have = [os.path.isdir(os.path.join(RN.HERE, old)), os.path.exists(os.path.join(RN.PAGES, old + '.md'))]
    say(f'{old:34s} -> {new:40s} folder {have[0]}  page {have[1]}')
    if go:
        RN.rename_everywhere(old, new)
