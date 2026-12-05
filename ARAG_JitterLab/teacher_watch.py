"""WATCHDOG for fs_teacher.py: restarts training from latest.pt when it crashes or hangs.

The laptop GPU throws occasional driver faults (CUDA 715 "illegal instruction", Windows nvlddmkm event 13) that kill
the trainer. latest.pt is saved every 25 iterations, so a restart loses at most that much.

  python teacher_watch.py --set stand_unarmed            (any fs_teacher.py arguments; --resume is added for you)
  Run folder: the set's latest Teacher_<n>_<Set> (run_names.py) goes on; --new starts Teacher_<n+1>; --run picks one.

- Exit 0 (finished, or the STOP file): the watchdog ends too. A STOP file always ends it.
- A crash: logged to <run>/crashes.log, 30 s rest, then fs_teacher --resume.
- A hang: no new progress.csv row for HANG_S (and no PAUSE file): the trainer is killed and restarted.
- More than MAX_CRASHES crashes within an hour: it gives up (something is really broken).
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
HANG_S = 900            # a cool-down pause is ~1-2 min, an eval + report ~1 min: 15 min without a row is a hang
REST_S = 30
MAX_CRASHES = 6


def arg(args, name, default=None):
    return args[args.index(name) + 1] if name in args else default


def main():
    import run_names as RN
    args = sys.argv[1:]
    new = '--new' in args
    args = [x for x in args if x != '--new']
    st = arg(args, '--set', 'stand_unarmed')
    if arg(args, '--run'):
        name = RN.resolve(arg(args, '--run'))
        args[args.index('--run') + 1] = name
    else:          # the set's latest Teacher_<n> run goes on; --new (or none yet) starts the next number
        name = (None if new else RN.latest('Teacher', st)) or RN.next_name('Teacher', st)
        args += ['--run', name]
    run = os.path.join(HERE, name)
    os.makedirs(run, exist_ok=True)
    stop, pause, prog = (os.path.join(run, n) for n in ('STOP', 'PAUSE', 'progress.csv'))
    if os.path.exists(stop):
        os.remove(stop)
    crashes = []
    while True:
        cmd = [sys.executable, '-u', os.path.join(HERE, 'fs_teacher.py')] + args
        if '--resume' not in args and os.path.exists(os.path.join(run, 'latest.pt')):
            cmd.append('--resume')
        print(f'[watch {time.strftime("%H:%M:%S")}] start: {" ".join(cmd[2:])}', flush=True)
        p = subprocess.Popen(cmd, cwd=HERE)
        last = time.time()
        hung = False
        while p.poll() is None:
            time.sleep(10)
            if os.path.exists(prog):
                last = max(last, os.path.getmtime(prog))
            if os.path.exists(pause):
                last = time.time()
            if time.time() - last > HANG_S:
                hung = True
                p.kill()
                p.wait()
        code = p.returncode
        if os.path.exists(stop) or (code == 0 and not hung):
            print(f'[watch {time.strftime("%H:%M:%S")}] trainer ended (exit {code}): done', flush=True)
            return
        why = 'hung' if hung else f'crashed (exit {code})'
        with open(os.path.join(run, 'crashes.log'), 'a') as f:
            f.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")} {why}\n')
        now = time.time()
        crashes = [t for t in crashes if now - t < 3600] + [now]
        if len(crashes) > MAX_CRASHES:
            print(f'[watch] {len(crashes)} crashes within an hour: giving up', flush=True)
            sys.exit(1)
        print(f'[watch {time.strftime("%H:%M:%S")}] trainer {why}: restarting from latest.pt in {REST_S} s', flush=True)
        time.sleep(REST_S)


if __name__ == '__main__':
    main()
