#!/usr/bin/env python
"""Wait for all Round 4 primary runs, score the external datasets once, then run the planned analysis.
Stage B (s7_*) jobs of this project are paused (SIGSTOP) while scoring so that the same 96 cores are used, then resumed.
Nothing is scored unless every run in the registry has finished.
Usage: p3_07_score_driver.py <queue_runner_pid>     [--test r1,r2 --pids FILE]: score IDRiD only, no analysis"""
import os
import queue
import signal
import subprocess
import sys
import threading
import time
import pandas as pd
import p3_lib as L

HERE = os.path.dirname(os.path.abspath(__file__)); PY = sys.executable
TEST = sys.argv[sys.argv.index("--test") + 1].split(",") if "--test" in sys.argv else None
PIDS = sys.argv[sys.argv.index("--pids") + 1] if "--pids" in sys.argv else f"{L.P3}/logs/s6/pids.txt"
LOGD = f"{L.P3}/logs/score{'_test' if TEST else ''}"; os.makedirs(LOGD, exist_ok=True)
runs = TEST or pd.read_csv(f"{L.P3}/registry/stage6.tsv", sep="\t").run.tolist()
COST = {"swin": 0, "resn": 1, "effn": 2}
runs = sorted(runs, key=lambda r: COST[r.split("_")[1][:4]])  # slowest first


def say(*m):
    print(time.strftime("%F %T"), *m, flush=True)


def alive(pid):
    return os.path.exists(f"/proc/{pid}")


def stage_b():
    """Process groups of live s7 jobs; the command line must contain the job name (guards against reused pids)."""
    g = []
    for l in open(PIDS):
        name, pid = l.split()[:2]
        try:
            if name.startswith("s7_") and name in open(f"/proc/{pid}/cmdline").read().replace("\0", " ") and os.getpgid(int(pid)) == int(pid):
                g.append((name, int(pid)))
        except (FileNotFoundError, ProcessLookupError):
            pass
    return g


def send(sig):
    for name, pid in stage_b():
        try:
            os.killpg(pid, sig)
        except ProcessLookupError:
            pass


def done(r):
    return os.path.exists(f"{L.P3}/runs/{r}/meta.json")


signal.signal(signal.SIGTERM, lambda *a: sys.exit("terminated"))
qpid = int(sys.argv[1])
while not all(map(done, runs)):
    if not alive(qpid):
        sys.exit(f"queue runner stopped with {sum(map(done, runs))}/{len(runs)} runs finished; nothing scored")
    time.sleep(60)
say(f"all {len(runs)} runs finished; scoring starts")
todo = queue.Queue(); bad = []
for r in runs:
    todo.put(r)


def worker(k):
    cpu = ",".join(str(c + o) for o in (0, 128) for c in range(6 * k, 6 * k + 6))
    while True:
        try:
            r = todo.get_nowait()
        except queue.Empty:
            return
        cmd = ["nice", "-n", "10", "taskset", "-c", cpu, PY, f"{HERE}/p3_ext_score.py", "--runs", r, "--threads", "6"]
        with open(f"{LOGD}/{r}.log", "w") as f:
            rc = subprocess.call(cmd + (["--sets", "idrid"] if TEST else []), stdout=f, stderr=f, cwd=HERE)
        say(r, "exit", rc, "left", todo.qsize())
        if rc:
            bad.append(r)


try:
    th = [threading.Thread(target=worker, args=(k,), daemon=True) for k in range(16)]
    send(signal.SIGSTOP); say("paused", [n for n, _ in stage_b()])
    for t in th:
        t.start()
    while any(t.is_alive() for t in th):
        time.sleep(5 if TEST else 30)
        send(signal.SIGSTOP)  # also catches a job launched after scoring began
finally:
    send(signal.SIGCONT); say("resumed", [n for n, _ in stage_b()])
if bad:
    sys.exit(f"SCORING FAILED for {bad}")
say("scoring finished")
if not TEST:
    rc = subprocess.call(["nice", "-n", "10", "taskset", "-c", "0-95", PY, f"{HERE}/p3_eval4.py", "round4"], cwd=HERE,
                         env=dict(os.environ, PROCS="16", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"))
    say("analysis exit", rc)
