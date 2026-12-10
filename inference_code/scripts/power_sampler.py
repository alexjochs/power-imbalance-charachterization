#!/usr/bin/env python3
"""Sample per-GPU power/clocks/util via NVML at a fixed interval; CSV to stdout-file.

Usage: power_sampler.py OUT_CSV [INTERVAL_S]
Columns: t_wall (unix s), gpu (nvml idx), uuid, power_w (avg counter),
power_w_inst (instant field if supported, else ''), sm_mhz, mem_mhz,
util_gpu, util_mem, temp_c
Runs until SIGTERM/SIGINT; flushes every ~1 s.
"""
import sys, time, signal

import pynvml as nv

out_path = sys.argv[1]
interval = float(sys.argv[2]) if len(sys.argv) > 2 else 0.05

nv.nvmlInit()
n = nv.nvmlDeviceGetCount()
handles = [nv.nvmlDeviceGetHandleByIndex(i) for i in range(n)]
uuids = [nv.nvmlDeviceGetUUID(h) for h in handles]
uuids = [u.decode() if isinstance(u, bytes) else u for u in uuids]

# instant-power field (Hopper+): NVML_FI_DEV_POWER_INSTANT = 186
HAVE_INSTANT = True
def instant_power(h):
    global HAVE_INSTANT
    if not HAVE_INSTANT:
        return ""
    try:
        v = nv.nvmlDeviceGetFieldValues(h, [186])[0]
        if v.nvmlReturn != 0:
            HAVE_INSTANT = False
            return ""
        return v.value.uiVal / 1000.0
    except Exception:
        HAVE_INSTANT = False
        return ""

stop = False
def _sig(*a):
    global stop
    stop = True
signal.signal(signal.SIGTERM, _sig)
signal.signal(signal.SIGINT, _sig)

f = open(out_path, "w", buffering=1)
f.write("t_wall,gpu,uuid,power_w,power_w_inst,sm_mhz,mem_mhz,util_gpu,util_mem,temp_c\n")
last_flush = time.time()
while not stop:
    t0 = time.time()
    for i, h in enumerate(handles):
        try:
            p = nv.nvmlDeviceGetPowerUsage(h) / 1000.0
            pi = instant_power(h)
            sm = nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM)
            mem = nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_MEM)
            u = nv.nvmlDeviceGetUtilizationRates(h)
            t = nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU)
            f.write(f"{t0:.4f},{i},{uuids[i]},{p:.1f},{pi},{sm},{mem},{u.gpu},{u.memory},{t}\n")
        except Exception as e:
            f.write(f"{t0:.4f},{i},{uuids[i]},,,,,,,\n")
    dt = time.time() - t0
    if dt < interval:
        time.sleep(interval - dt)
f.close()
