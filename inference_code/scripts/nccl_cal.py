#!/usr/bin/env python3
"""8-GPU NCCL all-reduce power calibration.

Usage (under torchrun --nproc_per_node=8):
    nccl_cal.py SEGMENTS_JSON [--seg-s 22] [--idle-s 25] [--gap-s 9] [--smoke]
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import threading
import time
import traceback
from datetime import timedelta

import torch
import torch.distributed as dist

MB = 1 << 20
GB = 1 << 30

PAYLOADS = [("16m", 16 * MB), ("128m", 128 * MB), ("1g", 1 * GB)]

TARGET_BATCH_S = 0.25   # work between two control broadcasts
SPIN_DELAY_S = 1.0
SPIN_BYTES = 1 * MB
MATMUL_N = 8192
PG_TIMEOUT_S = 300

RANK = 0
WORLD = 1
LOCAL_RANK = 0
DEV = "cuda:0"

segments: list[dict] = []
failures: list[dict] = []
_flag: torch.Tensor | None = None
_out_path = "segments.json"


def log(msg: str) -> None:
    print(f"[rank {RANK} {time.time():.3f}] {msg}", flush=True)


def bcast_int(v: int) -> int:
    """Broadcast one control word from rank 0; every rank must call this."""
    _flag.fill_(int(v))
    dist.broadcast(_flag, src=0)
    return int(_flag.item())


def sync_ranks() -> None:
    t = torch.zeros(1, device=DEV, dtype=torch.float32)
    dist.all_reduce(t)
    torch.cuda.synchronize()


def consensus(ok: bool) -> int:
    """Number of ranks reporting success."""
    t = torch.tensor([1.0 if ok else 0.0], device=DEV, dtype=torch.float32)
    dist.all_reduce(t)
    torch.cuda.synchronize()
    return int(round(float(t.item())))


def measure_iter_s(work, n: int = 5) -> float:
    """Seconds per iteration, measured on this rank and then broadcast."""
    work()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n):
        work()
    torch.cuda.synchronize()
    return max((time.time() - t0) / n, 1e-6)


def agreed_batch(work, target_s: float = TARGET_BATCH_S) -> int:
    per = measure_iter_s(work)
    n = int(max(1, min(200000, target_s / per)))
    n = bcast_int(n)
    return max(1, n)


def smi_sample_async(slot: dict, delay_s: float):
    """Record nvidia-smi utilization once, mid-segment, from rank 0."""
    def run():
        try:
            time.sleep(delay_s)
            r = subprocess.run(
                ["nvidia-smi",
                 "--query-gpu=index,utilization.gpu,utilization.memory,power.draw",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=15)
            slot["smi"] = [ln.strip() for ln in r.stdout.strip().splitlines()]
        except Exception as e:  # never let the sanity record break the run
            slot["smi_error"] = f"{type(e).__name__}: {e}"[:150]
    th = threading.Thread(target=run, daemon=True)
    th.start()
    return th


def write_segments(meta_extra: dict) -> None:
    """Rank 0 only. Atomic, and called after every segment."""
    if RANK != 0:
        return
    meta = dict(meta_extra)
    meta["segments"] = segments
    meta["failures"] = failures
    tmp = _out_path + ".tmp"
    try:
        with open(tmp, "w") as f:
            json.dump(meta, f, indent=1)
        os.replace(tmp, _out_path)
    except Exception as e:
        log(f"WARN could not write {_out_path}: {type(e).__name__}: {e}")


def record(name: str, fn, gap_s: float, meta_extra: dict, expect_s: float):
    """Run one segment, bounded by barriers, and persist what happened."""
    sync_ranks()
    slot: dict = {}
    th = None
    if RANK == 0:
        th = smi_sample_async(slot, max(1.0, expect_s * 0.5))
    torch.cuda.synchronize()
    t0 = time.time()
    log(f"segment {name} start")
    ok, err = True, None
    try:
        fn()
    except Exception as e:
        ok = False
        err = f"{type(e).__name__}: {e}"[:300]
        log(f"[FAIL] segment {name}: {err}")
        traceback.print_exc()
    try:
        torch.cuda.synchronize()
    except Exception as e:
        ok = False
        err = err or f"sync: {type(e).__name__}: {e}"[:300]
    t1 = time.time()
    if th is not None:
        th.join(timeout=2.0)
    rec = {"name": name, "t_start": t0, "t_stop": t1, "ok": ok}
    rec.update(slot)
    if err:
        rec["error"] = err
        failures.append({"name": name, "rank": RANK, "error": err})
    segments.append(rec)
    write_segments(meta_extra)
    log(f"segment {name} done ({t1 - t0:.1f}s) ok={ok}")
    time.sleep(gap_s)
    try:
        n_ok = consensus(ok)
    except Exception as e:
        log(f"[ABORT] consensus after {name} failed: {type(e).__name__}: {e}")
        return False
    if n_ok == 0 and not ok:
        log(f"[SKIP] segment {name} failed on all {WORLD} ranks; continuing")
        return True
    if n_ok != WORLD:
        log(f"[ABORT] segment {name}: {n_ok}/{WORLD} ranks ok; stopping")
        return False
    return True


def loop_segment(work, batch: int, seconds: float, pre_batch=None) -> None:
    """Continuous work; rank 0 decides when to stop, granularity one batch."""
    end = time.time() + seconds
    while bcast_int(1 if time.time() < end else 0):
        if pre_batch is not None:
            pre_batch()
        for _ in range(batch):
            work()
        torch.cuda.synchronize()


def burst_segment(work, batch: int, on_s: float, off_s: float,
                  cycles: int, pre_batch=None) -> None:
    """on_s of work, off_s of nothing, repeated for a whole number of cycles."""
    for _ in range(cycles):
        on_end = time.time() + on_s
        while bcast_int(1 if time.time() < on_end else 0):
            if pre_batch is not None:
                pre_batch()
            for _ in range(batch):
                work()
            torch.cuda.synchronize()
        time.sleep(off_s)


def spinwait_segment(buf: torch.Tensor, seconds: float,
                     delay_s: float = SPIN_DELAY_S) -> None:
    """Seven ranks inside the all-reduce kernel, one rank late."""
    end = time.time() + seconds
    step = 0
    n_delayed = 0
    while bcast_int(1 if (time.time() < end or step % WORLD) else 0):
        buf.fill_(1e-3)          # keep the SUM finite; ~microseconds
        if RANK == step % WORLD:
            time.sleep(delay_s)
            n_delayed += 1
        dist.all_reduce(buf)
        torch.cuda.synchronize()
        step += 1
    log(f"spinwait steps={step} delayed_here={n_delayed}")


def main() -> int:
    global RANK, WORLD, LOCAL_RANK, DEV, _flag, _out_path

    ap = argparse.ArgumentParser()
    ap.add_argument("segments_json")
    ap.add_argument("--seg-s", type=float, default=22.0)
    ap.add_argument("--idle-s", type=float, default=25.0)
    ap.add_argument("--gap-s", type=float, default=9.0)
    ap.add_argument("--burst-on-s", type=float, default=2.0)
    ap.add_argument("--burst-off-s", type=float, default=2.0)
    ap.add_argument("--burst-cycles", type=int, default=6)
    ap.add_argument("--spin-s", type=float, default=24.0)
    ap.add_argument("--smoke", action="store_true",
                    help="short program for an end-to-end shakeout")
    args = ap.parse_args()
    if args.smoke:
        args.seg_s, args.idle_s, args.gap_s = 4.0, 4.0, 2.0
        args.spin_s, args.burst_cycles = 4.0, 2

    _out_path = args.segments_json
    RANK = int(os.environ.get("RANK", "0"))
    WORLD = int(os.environ.get("WORLD_SIZE", "1"))
    LOCAL_RANK = int(os.environ.get("LOCAL_RANK", "0"))

    if not torch.cuda.is_available():
        print("NCCL_CAL_FAILED no CUDA", flush=True)
        return 2
    torch.cuda.set_device(LOCAL_RANK)
    DEV = f"cuda:{LOCAL_RANK}"

    dist.init_process_group(backend="nccl",
                            timeout=timedelta(seconds=PG_TIMEOUT_S))
    _flag = torch.zeros(1, device=DEV, dtype=torch.int32)
    log(f"init world={WORLD} local_rank={LOCAL_RANK} host={socket.gethostname()} "
        f"dev={torch.cuda.get_device_name(LOCAL_RANK)}")

    try:
        props = torch.cuda.get_device_properties(LOCAL_RANK)
        uuid = str(getattr(props, "uuid", ""))
    except Exception:
        uuid = ""
    me = {"rank": RANK, "local_rank": LOCAL_RANK, "uuid": uuid,
          "host": socket.gethostname(),
          "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "")}
    ranks = [None] * WORLD
    try:
        dist.all_gather_object(ranks, me)
    except Exception as e:
        log(f"WARN all_gather_object failed: {type(e).__name__}: {e}")
        ranks = [me]

    try:
        nccl_ver = ".".join(str(x) for x in torch.cuda.nccl.version())
    except Exception:
        nccl_ver = ""

    meta_extra = {
        "run": "nccl_cal",
        "world_size": WORLD,
        "device_name": torch.cuda.get_device_name(LOCAL_RANK),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "torch_version": torch.__version__,
        "nccl_version": nccl_ver,
        "ranks": ranks,
        "spin_delay_s": SPIN_DELAY_S,
        "payload_bytes": {n: b for n, b in PAYLOADS},
        "started": time.time(),
    }
    write_segments(meta_extra)

    bufs: dict[str, torch.Tensor] = {}
    batches: dict[str, int] = {}
    built: list[str] = []
    for name, nbytes in PAYLOADS:
        key = f"allreduce_{name}"
        try:
            t = torch.full((nbytes // 2,), 1e-3, device=DEV, dtype=torch.float16)
            dist.all_reduce(t)          # first call also pays NCCL setup
            torch.cuda.synchronize()
            bufs[key] = t
            batches[key] = agreed_batch(lambda t=t: dist.all_reduce(t))
            built.append(key)
            log(f"warmup {key} batch={batches[key]}")
        except Exception as e:
            log(f"[SKIP] {key}: {type(e).__name__}: {e}")
            failures.append({"name": key, "rank": RANK,
                             "error": f"build: {type(e).__name__}: {e}"[:300]})
            bufs.pop(key, None)
    try:
        spin = torch.full((SPIN_BYTES // 2,), 1e-3, device=DEV,
                          dtype=torch.float16)
        dist.all_reduce(spin)
        torch.cuda.synchronize()
    except Exception as e:
        log(f"[SKIP] spinwait buffer: {type(e).__name__}: {e}")
        spin = None
    try:
        a = torch.randn(MATMUL_N, MATMUL_N, device=DEV, dtype=torch.float16)
        b = torch.randn(MATMUL_N, MATMUL_N, device=DEV, dtype=torch.float16)
        c = torch.empty(MATMUL_N, MATMUL_N, device=DEV, dtype=torch.float16)
        mm = lambda: torch.mm(a, b, out=c)
        batches["matmul_ref"] = agreed_batch(mm)
        log(f"warmup matmul_ref batch={batches['matmul_ref']}")
    except Exception as e:
        log(f"[SKIP] matmul_ref buffers: {type(e).__name__}: {e}")
        mm = None

    keys = [f"allreduce_{n}" for n, _ in PAYLOADS] + ["spinwait", "matmul_ref"]
    local = [1.0 if k in bufs else 0.0 for k in keys[:len(PAYLOADS)]]
    local += [1.0 if spin is not None else 0.0, 1.0 if mm is not None else 0.0]
    try:
        h = torch.tensor(local, device=DEV, dtype=torch.float32)
        dist.all_reduce(h, op=dist.ReduceOp.MIN)
        torch.cuda.synchronize()
        agreed = {k: bool(v) for k, v in zip(keys, h.tolist())}
    except Exception as e:
        log(f"[ABORT] could not agree on the program: {type(e).__name__}: {e}")
        write_segments(meta_extra)
        return 3
    for k, v in agreed.items():
        if not v and k not in [f["name"] for f in failures]:
            failures.append({"name": k, "rank": RANK,
                             "error": "dropped: not built on every rank"})
    if not any(agreed.values()):
        log("[ABORT] no workload built on every rank")
        write_segments(meta_extra)
        return 3
    meta_extra["program_agreed"] = agreed
    log(f"warmup done, built={built}, agreed={agreed}")
    time.sleep(args.gap_s)

    def refill(t):
        return lambda: t.fill_(1e-3)

    program = []
    program.append(("idle", lambda: time.sleep(args.idle_s), args.idle_s))
    for name, _nbytes in PAYLOADS:
        key = f"allreduce_{name}"
        if not agreed.get(key):
            continue
        t, n = bufs[key], batches[key]
        program.append((key,
                        lambda t=t, n=n: loop_segment(
                            lambda: dist.all_reduce(t), n, args.seg_s,
                            pre_batch=refill(t)),
                        args.seg_s))
    if agreed.get("allreduce_128m"):
        t = bufs["allreduce_128m"]
        nb = max(1, batches["allreduce_128m"] // 3)   # crisper burst edges
        cyc = args.burst_cycles
        burst_s = cyc * (args.burst_on_s + args.burst_off_s)
        program.append(("allreduce_burst",
                        lambda t=t, nb=nb, c=cyc: burst_segment(
                            lambda: dist.all_reduce(t), nb,
                            args.burst_on_s, args.burst_off_s, c,
                            pre_batch=refill(t)),
                        burst_s))
    if agreed.get("spinwait"):
        program.append(("spinwait_skew",
                        lambda: spinwait_segment(spin, args.spin_s),
                        args.spin_s))
    if agreed.get("matmul_ref"):
        program.append(("matmul_ref",
                        lambda: loop_segment(mm, batches["matmul_ref"], args.seg_s),
                        args.seg_s))
    program.append(("idle_end", lambda: time.sleep(args.idle_s), args.idle_s))

    log(f"program: {[p[0] for p in program]}")
    for name, fn, expect_s in program:
        if not record(name, fn, args.gap_s, meta_extra, expect_s):
            break

    meta_extra["finished"] = time.time()
    write_segments(meta_extra)
    log(f"wrote {_out_path} segments={len(segments)} failures={len(failures)}")
    try:
        dist.destroy_process_group()
    except Exception:
        pass
    print("NCCL_CAL_DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
