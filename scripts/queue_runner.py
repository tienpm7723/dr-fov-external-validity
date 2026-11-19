#!/usr/bin/env python
"""Tiny CPU job queue: launch jobs into core slots as they free up.

jobs file (TSV, no header): name <TAB> opp_ok (0/1) <TAB> command   ({threads} -> slot core count)
Slots:
  primary       : clean cores, usable as soon as free
  opportunistic : used only if idle (< --idle_pct busy) at launch time, and only for jobs with opp_ok=1
                  (light models), so heavy jobs never get stuck on contended cores
--busy "cores=pid": slots occupied by an earlier phase; freed when that PID exits.
Each job is pinned to its slot cores + their hyperthread siblings (core+128, for data-loader workers)
and started in its own session so it survives this process.
"""
import argparse, os, subprocess, time


def expand(r):
    out = []
    for part in r.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def pid_alive(pid):
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:  # treat zombies as dead
        return open(f"/proc/{pid}/stat").read().split(")")[-1].split()[0] != "Z"
    except OSError:
        return False


def busy_pct(cores, secs=3):
    def snap():
        st = {}
        for line in open("/proc/stat"):
            if line.startswith("cpu") and line[3].isdigit():
                f = line.split()
                v = list(map(int, f[1:]))
                st[int(f[0][3:])] = (v[3] + v[4], sum(v))
        return st
    a = snap(); time.sleep(secs); b = snap()
    vals = [100 * (1 - (b[c][0] - a[c][0]) / max(b[c][1] - a[c][1], 1)) for c in cores]
    return sum(vals) / len(vals)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--primary", nargs="*", default=[])
    ap.add_argument("--opportunistic", nargs="*", default=[])
    ap.add_argument("--busy", nargs="*", default=[])
    ap.add_argument("--logdir", required=True)
    ap.add_argument("--pidfile", required=True)
    ap.add_argument("--idle_pct", type=float, default=8.0)
    ap.add_argument("--poll", type=int, default=60)
    a = ap.parse_args()
    jobs = []
    for l in open(a.jobs):
        if l.strip() and not l.startswith("#"):
            name, opp, cmd = l.rstrip("\n").split("\t", 2)
            jobs.append({"name": name, "opp": opp == "1", "cmd": cmd})
    slots = [{"cores": s, "opp": False, "ext": None, "proc": None} for s in a.primary] + \
            [{"cores": s, "opp": True, "ext": None, "proc": None} for s in a.opportunistic]
    all_slot_cores = set(c for s in slots for c in expand(s["cores"]))
    for b in a.busy:
        cores, pid = b.split("=")
        for s in slots:
            if set(expand(s["cores"])) & set(expand(cores)):
                s["ext"] = int(pid)
    log = open(os.path.join(a.logdir, "queue_runner.log"), "a")
    pidf = open(a.pidfile, "a")

    def say(m):
        log.write(time.strftime("%F %T ") + m + "\n"); log.flush()

    def occupied(s):
        if s["ext"] and not pid_alive(s["ext"]):
            say(f"slot {s['cores']} freed (external pid {s['ext']} exited)"); s["ext"] = None
        if s["proc"] is not None and s["proc"].poll() is not None:
            say(f"slot {s['cores']} freed ({s['name']} exit code {s['proc'].returncode})"); s["proc"] = None
        return bool(s["ext"] or s["proc"] is not None)

    say(f"start: {len(jobs)} jobs, {len(slots)} slots")
    while True:
        busy = [occupied(s) for s in slots]
        own_running = any(s["proc"] is not None for s in slots)
        if not jobs and not own_running:
            break
        for s in sorted(slots, key=lambda s: s["opp"]):
            if not jobs or occupied(s):
                continue
            cand = [j for j in jobs if (j["opp"] or not s["opp"])]
            if not cand:
                continue
            cores = expand(s["cores"])
            if s["opp"] and busy_pct(cores) > a.idle_pct:
                continue
            j = cand[0]
            jobs.remove(j)
            sib = [c + 128 for c in cores if c < 128 and (c + 128) not in all_slot_cores]
            cpu = ",".join(map(str, cores + sib))
            env = dict(os.environ, OMP_NUM_THREADS=str(len(cores)), MKL_NUM_THREADS=str(len(cores)))
            full = f"exec nice -n 10 taskset -c {cpu} " + j["cmd"].replace("{threads}", str(len(cores)))
            s["proc"] = subprocess.Popen(full, shell=True, env=env, stdin=subprocess.DEVNULL,
                                         stdout=open(os.path.join(a.logdir, f"{j['name']}.log"), "w"),
                                         stderr=subprocess.STDOUT, start_new_session=True)
            s["name"] = j["name"]
            pidf.write(f"{j['name']} {s['proc'].pid} {s['cores']}\n"); pidf.flush()
            say(f"launched {j['name']} pid {s['proc'].pid} on {cpu} ({'opportunistic' if s['opp'] else 'primary'})")
        time.sleep(a.poll)
    say("all jobs finished")


if __name__ == "__main__":
    main()
