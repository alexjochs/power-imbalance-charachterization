#!/usr/bin/env python3
"""Poll the NVML instantaneous-power field as fast as NVML allows, with the field's own update timestamp, on a subset of GPUs.

Usage: power_sampler_fast.py OUT_CSV [GPU_IDX,...] [MAX_HZ]
Columns: t_call (unix s), gpu, uuid, p_inst_w, ts_us, latency_us, p_avg_w
"""
import sys, time, signal
import pynvml as nv

out_path = sys.argv[1]
sel = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 and sys.argv[2] else None
max_hz = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
nv.nvmlInit()
n = nv.nvmlDeviceGetCount()
idx = sel if sel is not None else list(range(n))
handles = [nv.nvmlDeviceGetHandleByIndex(i) for i in idx]
uuids = []
for h in handles:
    u = nv.nvmlDeviceGetUUID(h)
    uuids.append(u.decode() if isinstance(u, bytes) else u)
stop = False
def _sig(*a):
    global stop
    stop = True
signal.signal(signal.SIGTERM, _sig)
signal.signal(signal.SIGINT, _sig)
f = open(out_path, "w", buffering=1 << 16)
f.write("t_call,gpu,uuid,p_inst_w,ts_us,latency_us,p_avg_w\n")
k = 0
period = 1.0 / max_hz if max_hz > 0 else 0.0
while not stop:
    t0 = time.time()
    for i, h, u in zip(idx, handles, uuids):
        try:
            v = nv.nvmlDeviceGetFieldValues(h, [186])[0]
            pa = nv.nvmlDeviceGetPowerUsage(h) / 1000.0
            if v.nvmlReturn == 0:
                f.write(f"{t0:.6f},{i},{u},{v.value.uiVal / 1000.0:.3f},{v.timestamp},{v.latencyUsec},{pa:.1f}\n")
            else:
                f.write(f"{t0:.6f},{i},{u},,,{v.nvmlReturn},{pa:.1f}\n")
        except Exception as e:
            f.write(f"{t0:.6f},{i},{u},,,err,\n")
    k += 1
    if k % 2000 == 0:
        f.flush()
    if period:
        dt = time.time() - t0
        if dt < period:
            time.sleep(period - dt)
f.close()
