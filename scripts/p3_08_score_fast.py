#!/usr/bin/env python
"""Faster replacement for the scoring step of p3_07_score_driver.py (same models, images and preprocessing).
96 single-thread workers score shards of the external datasets in batches of 8; finished files and shards are kept, so a
restart continues. Stage B (s7_*) jobs are paused meanwhile. Runs the planned analysis when every file exists.
Usage: p3_08_score_fast.py [--workers 96] [--test run1,run2]   (--test: IDRiD only, no pausing, no analysis)"""
import os
import signal
import subprocess
import sys
# freed memory is reused instead of returned to the system (avoids millions of page faults); must be set before start
ENV = dict(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", MALLOC_MMAP_THRESHOLD_="33554432",
           MALLOC_TRIM_THRESHOLD_="4294967296", MALLOC_TOP_PAD_="67108864", HF_HUB_OFFLINE="1")
if os.environ.get("P3FAST") != "1":
    os.environ.update(ENV, P3FAST="1")
    os.execv(sys.executable, [sys.executable] + sys.argv)
import json
import multiprocessing as mp
import queue
import time
import numpy as np
import pandas as pd
import torch
import p3_lib as L

NW = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 96
TEST = sys.argv[sys.argv.index("--test") + 1].split(",") if "--test" in sys.argv else None
SETS = ["idrid"] if TEST else ["eyepacs", "deepdrid", "sustech", "paraguay", "fdr26"]
PARTS = f"{L.P3}/cache/score_parts"; os.makedirs(PARTS, exist_ok=True)
PIDS = f"{L.P3}/logs/s6/pids.txt"
SHARD, BS = 200 if TEST else 2200, 8


def say(*m):
    print(time.strftime("%F %T"), *m, flush=True)


def final(r, ck, d):
    return f"{L.P3}/runs/{r}/ext_{d}_{ck}.npy"


def save(path, x):
    tmp = f"{path}.{os.getpid()}.tmp.npy"
    np.save(tmp, x); os.replace(tmp, path)


def worker(k, tasks, out):
    os.nice(10)
    node = range(0, 64) if k % 96 < 64 else range(64, 96)
    os.sched_setaffinity(0, {c + o for c in node for o in (0, 128)})
    torch.set_num_threads(1)
    band = json.load(open(f"{L.P3}/splits/geometry.json"))["band"]
    T = {d: L.load_table(d) for d in SETS}
    have = None
    while True:
        x = tasks.get()
        if x is None:
            return
        r, ck, d, a, b, path = x
        try:
            if have != (r, ck):
                c = json.load(open(f"{L.P3}/runs/{r}/config.json")); s = int("".join(ch for ch in c["input"] if ch.isdigit()))
                mk = L.input_mask(c["input"], band)
                mk = torch.from_numpy(mk).float().view(1, 1, s, s) if mk is not None else None
                m = L.Net(c["arch"], 1, s); m.load_state_dict(torch.load(f"{L.P3}/runs/{r}/{ck}.pt", map_location="cpu")); m.eval()
                have = (r, ck)
            ds = L.FundusArr(d, T[d].iloc[a:b], c["input"], False); sc = []
            with torch.no_grad():
                for i in range(0, b - a, BS):
                    xb = torch.stack([torch.as_tensor(ds[j][0]) for j in range(i, min(i + BS, b - a))])
                    sc.append(L.ref_score(m(m.prep(xb, mk))[0]).numpy())
            sc = np.concatenate(sc).astype(np.float32)
            assert len(sc) == b - a and np.isfinite(sc).all()
            save(path, sc); out.put((b - a, None))
        except Exception as e:
            have = None; out.put((0, f"{r} {ck} {d} {a}: {e!r}"))


def stage_b(sig):
    n = 0
    for l in open(PIDS):
        name, pid = l.split()[:2]; pid = int(pid)
        try:  # the command line must contain the job name (guards against reused pids)
            if name.startswith("s7_") and name in open(f"/proc/{pid}/cmdline").read().replace("\0", " ") and os.getpgid(pid) == pid:
                os.killpg(pid, sig); n += 1
        except (FileNotFoundError, ProcessLookupError):
            pass
    return n


def main():
    runs = TEST or pd.read_csv(f"{L.P3}/registry/stage6.tsv", sep="\t").run.tolist()
    assert all(os.path.exists(f"{L.P3}/runs/{r}/meta.json") for r in runs), "not all runs are finished"
    n = {d: len(L.load_table(d)) for d in SETS}
    order = {"swin": 0, "resn": 1, "effn": 2}
    files = [(r, ck, d) for r in sorted(runs, key=lambda r: order[r.split("_")[1][:4]]) for ck in ("best", "last") for d in SETS
             if not os.path.exists(final(r, ck, d))]
    cuts = {f: [(a, min(a + SHARD, n[f[2]]), f"{PARTS}/{'__'.join(f)}__{a}.npy") for a in range(0, n[f[2]], SHARD)] for f in files}
    todo = [(*f, *c) for f in files for c in cuts[f] if not os.path.exists(c[2])]
    total = sum(t[4] - t[3] for t in todo)
    say(f"{len(files)} files missing, {len(todo)} shards, {total} image scores, {NW} workers")
    ctx = mp.get_context("spawn"); tasks, out = ctx.Queue(), ctx.Queue()
    for t in todo + [None] * NW:
        tasks.put(t)
    signal.signal(signal.SIGTERM, lambda *a: sys.exit("terminated"))
    ws = [ctx.Process(target=worker, args=(k, tasks, out), daemon=True) for k in range(NW)]
    bad, got, k, t0, last = [], 0, 0, time.time(), time.time()
    try:
        if not TEST:
            say("paused Stage B jobs:", stage_b(signal.SIGSTOP))
        for w in ws:
            w.start()
        while k < len(todo):
            try:
                c, err = out.get(timeout=60); k += 1; got += c
                if err:
                    bad.append(err); say("ERROR", err)
            except queue.Empty:
                pass
            if any(w.exitcode not in (None, 0) for w in ws):
                bad.append("a worker died"); say("ERROR a worker died"); break
            if time.time() - last > 600:
                last = time.time(); v = got / (last - t0)
                say(f"{got}/{total} scored, {v:.0f} per s, about {(total - got) / max(v, 1e-9) / 3600:.1f} h left")
                if not TEST:
                    stage_b(signal.SIGSTOP)  # catches a job launched after scoring began
    finally:
        if not TEST:
            say("resumed Stage B jobs:", stage_b(signal.SIGCONT))
    if bad:
        sys.exit(f"SCORING FAILED: {len(bad)} shards; rerun to continue")
    for f in files:
        x = np.concatenate([np.load(c[2]) for c in cuts[f]])
        assert len(x) == n[f[2]]
        save(final(*f), x)
    say(f"scoring finished in {(time.time() - t0) / 60:.0f} min")
    if not TEST:
        env = dict(os.environ, PROCS="16", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        rc = subprocess.call(["nice", "-n", "10", "taskset", "-c", "0-95", sys.executable, f"{L.P3}/../scripts/p3_eval4.py", "round4"],
                             env=env, cwd=os.path.dirname(os.path.abspath(__file__)))
        say("analysis exit", rc)


if __name__ == "__main__":
    main()
