#!/usr/bin/env python3
"""Fixed workload for measuring the power overhead of nsys GPU-metrics sampling."""
import json, os, sys, time
import torch

out, label = sys.argv[1], sys.argv[2]
IDLE_S = float(os.environ.get("IDLE_S", 15))
SEG_S = float(os.environ.get("SEG_S", 15))
n = torch.cuda.device_count()
devs = [torch.device(f"cuda:{i}") for i in range(n)]
for d in devs:
    torch.zeros(1, device=d)
torch.cuda.synchronize()

segs = []
def record(name, fn):
    torch.cuda.synchronize()
    t0 = time.time()
    fn()
    torch.cuda.synchronize()
    segs.append({"name": name, "t_start": t0, "t_stop": time.time(), "ok": True})
    time.sleep(2)

def idle():
    time.sleep(IDLE_S)

def spin():
    ts = [torch.ones(32, device=d) for d in devs]
    streams = [torch.cuda.Stream(device=d) for d in devs]
    t_end = time.time() + SEG_S
    while time.time() < t_end:
        for d, s, t in zip(devs, streams, ts):
            with torch.cuda.stream(s):
                for _ in range(200):
                    t.add_(1e-9)
        time.sleep(0.001)
    torch.cuda.synchronize()

def matmul():
    a = [torch.randn(8192, 8192, device=d, dtype=torch.float16) for d in devs]
    b = [torch.randn(8192, 8192, device=d, dtype=torch.float16) for d in devs]
    t_end = time.time() + SEG_S
    while time.time() < t_end:
        for x, y in zip(a, b):
            for _ in range(5):
                torch.mm(x, y)
        time.sleep(0.0005)
    torch.cuda.synchronize()

record("idle", idle)
record("spin", spin)
record("matmul", matmul)
record("idle_end", idle)
d = {"label": label, "segments": segs, "n_gpu": n}
prev = json.load(open(out)) if os.path.exists(out) else {"runs": []}
prev["runs"].append(d)
json.dump(prev, open(out, "w"), indent=1)
print("GPM_OVERHEAD_DONE", label, [(s["name"], round(s["t_stop"]-s["t_start"], 1)) for s in segs])
