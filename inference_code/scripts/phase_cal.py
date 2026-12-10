"""Phase-skew control programme for the per-GPU differential (torchrun, 8 ranks)."""
from __future__ import annotations

import argparse
import os
import socket
import sys
import time
from datetime import timedelta

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nccl_cal as nc  # noqa: E402

MB = 1 << 20
GEMM_N = 4096            # per-kernel ~0.15-0.25 ms at 1785 MHz
BLOCK_S = 1.5e-3         # target GEMM block length between barriers
SLEEP_S = 1.0e-3         # device-side gap in duty_free
SKEW_US = 100
ELEM_BYTES = 1 << 30     # 1 GiB per operand for the bandwidth-bound loop


def dev_sleep_cycles(seconds: float) -> int:
    """Calibrate torch.cuda._sleep: cycles per second of the device timer."""
    torch.cuda._sleep(1_000_000)
    torch.cuda.synchronize()
    t0 = time.time()
    torch.cuda._sleep(50_000_000)
    torch.cuda.synchronize()
    per_cycle = (time.time() - t0) / 50_000_000
    return int(max(1, seconds / per_cycle))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("segments_json")
    ap.add_argument("--seg-s", type=float, default=22.0)
    ap.add_argument("--idle-s", type=float, default=25.0)
    ap.add_argument("--gap-s", type=float, default=9.0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--block-ms", type=float, default=BLOCK_S * 1e3,
                    help="GEMM block length between barriers / sleeps")
    ap.add_argument("--sleep-ms", type=float, default=SLEEP_S * 1e3,
                    help="device-side gap in duty_free")
    ap.add_argument("--post-ms", type=float, default=0.0,
                    help="device-side gap after each all-reduce in tp_emul_* "
                         "(0 = none; >0 brings the duty cycle below the cap)")
    ap.add_argument("--elem-sleep-ms", type=float, default=0.0,
                    help=">0 turns elementwise_free into a duty cycle: ~block-ms "
                         "of bandwidth-bound work then this device-side gap")
    args = ap.parse_args()
    block_s, sleep_s = args.block_ms * 1e-3, args.sleep_ms * 1e-3
    if args.smoke:
        args.seg_s, args.idle_s, args.gap_s = 4.0, 4.0, 2.0

    nc._out_path = args.segments_json
    nc.RANK = int(os.environ.get("RANK", "0"))
    nc.WORLD = int(os.environ.get("WORLD_SIZE", "1"))
    nc.LOCAL_RANK = int(os.environ.get("LOCAL_RANK", "0"))
    if not torch.cuda.is_available():
        print("PHASE_CAL_FAILED no CUDA", flush=True)
        return 2
    torch.cuda.set_device(nc.LOCAL_RANK)
    nc.DEV = f"cuda:{nc.LOCAL_RANK}"
    DEV = nc.DEV
    RANK, WORLD = nc.RANK, nc.WORLD

    dist.init_process_group(backend="nccl",
                            timeout=timedelta(seconds=nc.PG_TIMEOUT_S))
    nc._flag = torch.zeros(1, device=DEV, dtype=torch.int32)
    log = nc.log
    log(f"init world={WORLD} local_rank={nc.LOCAL_RANK} host={socket.gethostname()} "
        f"dev={torch.cuda.get_device_name(nc.LOCAL_RANK)}")

    try:
        uuid = str(getattr(torch.cuda.get_device_properties(nc.LOCAL_RANK), "uuid", ""))
    except Exception:
        uuid = ""
    me = {"rank": RANK, "local_rank": nc.LOCAL_RANK, "uuid": uuid,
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
        "run": "phase_cal",
        "world_size": WORLD,
        "device_name": torch.cuda.get_device_name(nc.LOCAL_RANK),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "torch_version": torch.__version__,
        "nccl_version": nccl_ver,
        "ranks": ranks,
        "gemm_n": GEMM_N, "block_s": block_s, "sleep_s": sleep_s,
        "post_s": args.post_ms * 1e-3, "elem_sleep_s": args.elem_sleep_ms * 1e-3,
        "skew_us": SKEW_US, "elem_bytes": ELEM_BYTES,
        "started": time.time(),
    }
    nc.write_segments(meta_extra)

    # ---- buffers and per-segment batch sizes, all outside every segment
    ok = True
    try:
        a = torch.randn(GEMM_N, GEMM_N, device=DEV, dtype=torch.float16)
        b = torch.randn(GEMM_N, GEMM_N, device=DEV, dtype=torch.float16)
        c = torch.empty(GEMM_N, GEMM_N, device=DEV, dtype=torch.float16)
        mm = lambda: torch.mm(a, b, out=c)
        A = torch.randn(nc.MATMUL_N, nc.MATMUL_N, device=DEV, dtype=torch.float16)
        B = torch.randn(nc.MATMUL_N, nc.MATMUL_N, device=DEV, dtype=torch.float16)
        C = torch.empty(nc.MATMUL_N, nc.MATMUL_N, device=DEV, dtype=torch.float16)
        mm_big = lambda: torch.mm(A, B, out=C)
        ea = torch.randn(ELEM_BYTES // 2, device=DEV, dtype=torch.float16)
        eb = torch.empty_like(ea)
        elem = lambda: torch.add(ea, 1.0, out=eb)
        buf16 = torch.full((16 * MB // 2,), 1e-3, device=DEV, dtype=torch.float16)
        buf1 = torch.full((1 * MB // 2,), 1e-3, device=DEV, dtype=torch.float16)
        dist.all_reduce(buf16); dist.all_reduce(buf1)
        torch.cuda.synchronize()
    except Exception as e:
        log(f"[FAIL] buffers: {type(e).__name__}: {e}")
        ok = False
    if nc.consensus(ok) != WORLD:
        log("[ABORT] buffers not built on every rank")
        nc.write_segments(meta_extra)
        return 3

    # kernel time -> GEMMs per block (rank 0 decides, broadcast)
    mm_s = nc.measure_iter_s(mm, n=20)
    k_blk = nc.bcast_int(int(max(1, round(block_s / mm_s))))
    sleep_cyc = nc.bcast_int(dev_sleep_cycles(sleep_s))
    post_cyc = nc.bcast_int(dev_sleep_cycles(args.post_ms * 1e-3)) if args.post_ms > 0 else 0
    elem_s = nc.measure_iter_s(elem, n=20)
    k_elem = nc.bcast_int(int(max(1, round(block_s / elem_s))))
    elem_sleep_cyc = nc.bcast_int(dev_sleep_cycles(args.elem_sleep_ms * 1e-3)) if args.elem_sleep_ms > 0 else 0
    skew_cyc = nc.bcast_int(dev_sleep_cycles(SKEW_US * 1e-6))
    log(f"gemm {GEMM_N}^2 = {mm_s*1e3:.3f} ms; k_blk={k_blk}; "
        f"sleep_cyc={sleep_cyc}; skew_cyc={skew_cyc} (x rank)")
    meta_extra.update({"gemm_ms_rank0": mm_s * 1e3, "gemms_per_block": k_blk,
                       "sleep_cycles": sleep_cyc, "skew_cycles_per_rank": skew_cyc,
                       "post_cycles": post_cyc, "elem_ms_rank0": elem_s * 1e3,
                       "elems_per_block": k_elem, "elem_sleep_cycles": elem_sleep_cyc})

    def block():
        for _ in range(k_blk):
            mm()

    def duty_iter():
        block()
        torch.cuda._sleep(sleep_cyc)

    def post():
        if post_cyc:
            torch.cuda._sleep(post_cyc)

    def tp16_iter():
        block()
        dist.all_reduce(buf16)
        post()

    def tp1_iter():
        block()
        dist.all_reduce(buf1)
        post()

    def tpskew_iter():
        if RANK:
            torch.cuda._sleep(skew_cyc * RANK)
        block()
        dist.all_reduce(buf16)
        post()

    def elem_iter():
        if elem_sleep_cyc:
            for _ in range(k_elem):
                elem()
            torch.cuda._sleep(elem_sleep_cyc)
        else:
            elem()

    def refill(t):
        return lambda: t.fill_(1e-3)

    batches = {
        "elementwise_free": nc.agreed_batch(elem_iter),
        "matmul_free": nc.agreed_batch(mm_big),
        "duty_free": nc.agreed_batch(duty_iter),
        "tp_emul_16m": nc.agreed_batch(tp16_iter),
        "tp_emul_1m": nc.agreed_batch(tp1_iter),
        "tp_emul_skew": nc.agreed_batch(tpskew_iter),
    }
    meta_extra["batches"] = batches
    log(f"batches {batches}")
    nc.write_segments(meta_extra)
    time.sleep(args.gap_s)

    S = args.seg_s
    program = [
        ("idle", lambda: time.sleep(args.idle_s), args.idle_s),
        ("elementwise_free", lambda: nc.loop_segment(elem_iter, batches["elementwise_free"], S), S),
        ("matmul_free", lambda: nc.loop_segment(mm_big, batches["matmul_free"], S), S),
        ("duty_free", lambda: nc.loop_segment(duty_iter, batches["duty_free"], S), S),
        ("tp_emul_16m", lambda: nc.loop_segment(tp16_iter, batches["tp_emul_16m"], S,
                                                pre_batch=refill(buf16)), S),
        ("tp_emul_1m", lambda: nc.loop_segment(tp1_iter, batches["tp_emul_1m"], S,
                                               pre_batch=refill(buf1)), S),
        ("tp_emul_skew", lambda: nc.loop_segment(tpskew_iter, batches["tp_emul_skew"], S,
                                                 pre_batch=refill(buf16)), S),
        ("idle_end", lambda: time.sleep(args.idle_s), args.idle_s),
    ]
    log(f"program: {[p[0] for p in program]}")
    for name, fn, expect_s in program:
        if not nc.record(name, fn, args.gap_s, meta_extra, expect_s):
            break

    meta_extra["finished"] = time.time()
    nc.write_segments(meta_extra)
    log(f"wrote {nc._out_path} segments={len(nc.segments)} failures={len(nc.failures)}")
    log("NCCL_CAL_DONE")
    try:
        dist.destroy_process_group()
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
