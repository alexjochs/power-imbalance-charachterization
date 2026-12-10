#!/usr/bin/env python3
"""Workloads with known millisecond structure for the meter/counter probe."""
import json, os, random, sys, time
import torch

out, label = sys.argv[1], sys.argv[2]
SEG_S = float(os.environ.get("SEG_S", 20))
IDLE_S = float(os.environ.get("IDLE_S", 15))
SQUARES = [int(x) for x in os.environ.get("SQUARES", "1,2,5,10,20,50,100").split(",")]
n = torch.cuda.device_count()
devs = [torch.device(f"cuda:{i}") for i in range(n)]
for d in devs:
    torch.zeros(1, device=d)
torch.cuda.synchronize()
random.seed(0)

A = [torch.randn(4096, 4096, device=d, dtype=torch.float16) for d in devs]
B = [torch.randn(4096, 4096, device=d, dtype=torch.float16) for d in devs]
A8 = [torch.randn(8192, 8192, device=d, dtype=torch.float16) for d in devs]
E = [torch.randn(1 << 29, device=d, dtype=torch.float32) for d in devs]  # 2 GB
streams = [torch.cuda.Stream(device=d) for d in devs]

def mm_once():
    for d, s, a, b in zip(devs, streams, A, B):
        with torch.cuda.stream(s):
            torch.mm(a, b)

def ew_once():
    for d, s, e in zip(devs, streams, E):
        with torch.cuda.stream(s):
            e.mul_(1.0000001)

def sync():
    torch.cuda.synchronize()

# calibrate the kernel durations so a burst of T ms can be built
def time_op(fn, reps=20):
    sync(); t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    sync()
    return (time.perf_counter() - t0) / reps

mm_dt = time_op(mm_once)
ew_dt = time_op(ew_once)

segs = []
program = {}
def record(name, fn):
    sync(); t0 = time.time()
    extra = fn()
    sync(); t1 = time.time()
    segs.append({"name": name, "t_start": t0, "t_stop": t1, "ok": True})
    if extra:
        program[name] = extra
    time.sleep(2)

def idle():
    time.sleep(IDLE_S)

def steady(op):
    t_end = time.time() + SEG_S
    while time.time() < t_end:
        for _ in range(10):
            op()
        sync()

def square(op, dt, T_ms):
    reps = max(1, int(round(T_ms / 1000.0 / dt)))
    t_end = time.time() + SEG_S
    edges = []
    while time.time() < t_end:
        t_on = time.time()
        for _ in range(reps):
            op()
        sync()
        t_off = time.time()
        edges.append((t_on, t_off))
        time.sleep(T_ms / 1000.0)
    return {"T_ms": T_ms, "reps": reps, "edges": edges}

def mix():
    t_end = time.time() + SEG_S
    slots = []
    while time.time() < t_end:
        kind = random.choice(["mm", "ew", "gap"])
        T = random.uniform(1, 20) / 1000.0
        t0 = time.time()
        if kind == "gap":
            time.sleep(T)
        else:
            op, dt = (mm_once, mm_dt) if kind == "mm" else (ew_once, ew_dt)
            for _ in range(max(1, int(round(T / dt)))):
                op()
            sync()
        slots.append((kind, t0, time.time()))
    return {"slots": slots}

record("idle", idle)
record("mm_steady", lambda: steady(mm_once))
for T in SQUARES:
    record(f"mm_sq_{T}ms", lambda T=T: square(mm_once, mm_dt, T))
record("ew_steady", lambda: steady(ew_once))
for T in SQUARES:
    record(f"ew_sq_{T}ms", lambda T=T: square(ew_once, ew_dt, T))
record("mix_random", mix)
record("idle_end", idle)
d = {"label": label, "segments": segs, "n_gpu": n, "mm_dt_s": mm_dt, "ew_dt_s": ew_dt,
     "program": program}
json.dump(d, open(out, "w"), indent=1)
print("METER_PROBE_DONE", label, f"mm {mm_dt*1e3:.2f} ms ew {ew_dt*1e3:.2f} ms",
      [(s["name"], round(s["t_stop"] - s["t_start"], 1)) for s in segs])
