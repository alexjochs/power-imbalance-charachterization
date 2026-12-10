#!/usr/bin/env python3
"""Single-GPU power calibration driving the *real* serving kernels.

Usage: calibrate_kernels.py SEGMENTS_JSON [--seg-s 25] [--only NAME,NAME]
"""
from __future__ import annotations

import argparse
import inspect
import json
import time
import traceback

import torch

DEV = "cuda:0"
K, N = 7168, 4096
M_DENSE, M_SKINNY = 8192, 64
GROUP = 128

segments: list[dict] = []
skipped: list[dict] = []


def call_by_signature(fn, available: dict):
    """Invoke fn binding only the parameters it declares."""
    sig = inspect.signature(fn)
    kwargs = {}
    for name, p in sig.parameters.items():
        if name in available:
            kwargs[name] = available[name]
        elif p.default is inspect.Parameter.empty:
            raise TypeError(f"no value for required parameter '{name}'")
    return fn(**kwargs)


def timed_loop(step, seconds, per_sync=1):
    end = time.time() + seconds
    while time.time() < end:
        for _ in range(per_sync):
            step()
        torch.cuda.synchronize()


def record(name, fn, settle=3.0):
    torch.cuda.synchronize()
    t0 = time.time()
    print(f"segment {name} start", flush=True)
    fn()
    torch.cuda.synchronize()
    t1 = time.time()
    segments.append({"name": name, "t_start": t0, "t_stop": t1})
    print(f"segment {name} done ({t1 - t0:.1f}s)", flush=True)
    time.sleep(settle)


def skip(name, exc):
    skipped.append({"name": name, "error": f"{type(exc).__name__}: {exc}"[:300],
                    "trace": traceback.format_exc()[-700:]})
    print(f"[SKIP] {name}: {type(exc).__name__}: {exc}"[:220], flush=True)


def build_workloads():
    """Return {name: step_fn}; anything that cannot be built is skipped."""
    w = {}

    a_bf = torch.randn(M_DENSE, K, device=DEV, dtype=torch.bfloat16)
    m_bf = torch.randn(M_SKINNY, K, device=DEV, dtype=torch.bfloat16)
    b_bf = torch.randn(K, N, device=DEV, dtype=torch.bfloat16)
    w["torch_gemm_dense"] = lambda: a_bf @ b_bf
    w["torch_gemm_skinny"] = lambda: m_bf @ b_bf

    # ---- fp8 block quantisation: the scale_1x128 / per_token_group kernels
    try:
        from vllm.model_executor.layers.quantization.utils import fp8_utils as F
        w["fp8_quant_dense"] = lambda: F.per_token_group_quant_fp8(a_bf, GROUP)
        w["fp8_quant_skinny"] = lambda: F.per_token_group_quant_fp8(m_bf, GROUP)
    except Exception as e:
        skip("fp8_quant", e)
        F = None

    # ---- DeepGEMM fp8 GEMM
    try:
        from vllm.utils import deep_gemm as DG
        packer = getattr(F, "per_token_group_quant_fp8_packed_for_deepgemm", None)
        if packer is not None:
            aq, asc = packer(a_bf, GROUP)
            mq, msc = packer(m_bf, GROUP)
            bq, bsc = packer(b_bf.t().contiguous(), GROUP)
        else:
            aq, asc = F.per_token_group_quant_fp8(
                a_bf, GROUP, column_major_scales=True, tma_aligned_scales=True)
            mq, msc = F.per_token_group_quant_fp8(
                m_bf, GROUP, column_major_scales=True, tma_aligned_scales=True)
            bq, bsc = F.per_token_group_quant_fp8(
                b_bf.t().contiguous(), GROUP,
                column_major_scales=True, tma_aligned_scales=True)
        o_d = torch.empty(M_DENSE, N, device=DEV, dtype=torch.bfloat16)
        o_s = torch.empty(M_SKINNY, N, device=DEV, dtype=torch.bfloat16)
        DG.fp8_gemm_nt((aq, asc), (bq, bsc), o_d)      # probe the call once
        torch.cuda.synchronize()
        w["deepgemm_fp8_dense"] = lambda: DG.fp8_gemm_nt((aq, asc), (bq, bsc), o_d)
        w["deepgemm_fp8_skinny"] = lambda: DG.fp8_gemm_nt((mq, msc), (bq, bsc), o_s)
    except Exception as e:
        skip("deepgemm_fp8", e)

    # ---- Triton block-scaled matmul (the "triton" activity class)
    try:
        aq2, asc2 = F.per_token_group_quant_fp8(a_bf, GROUP)
        bq2, bsc2 = F.per_token_group_quant_fp8(b_bf.t().contiguous(), GROUP)
        F.w8a8_triton_block_scaled_mm(aq2, bq2, asc2, bsc2, [GROUP, GROUP],
                                      output_dtype=torch.bfloat16)
        torch.cuda.synchronize()
        w["triton_block_mm"] = lambda: F.w8a8_triton_block_scaled_mm(
            aq2, bq2, asc2, bsc2, [GROUP, GROUP], output_dtype=torch.bfloat16)
    except Exception as e:
        skip("triton_block_mm", e)

    # ---- Marlin: 36 % of steady-serving activity, and currently mispriced
    try:
        from vllm import _custom_ops as ops
        from vllm.model_executor.layers.quantization.utils import marlin_utils_test as MT
        from vllm.model_executor.layers.quantization.utils import marlin_utils as MU
        from vllm.scalar_type import scalar_types

        qtype = scalar_types.uint4b8
        wt = torch.randn(K, N, device=DEV, dtype=torch.float16)
        packed = MT.marlin_quantize(wt, qtype, GROUP, act_order=False)
        q_w, scales, g_idx, sort_idx = packed[1], packed[2], packed[3], packed[4]
        if hasattr(MU, "marlin_make_workspace_new"):
            workspace = MU.marlin_make_workspace_new(wt.device)
        else:
            workspace = MT.MarlinWorkspace(
                N, MU.GPTQ_MARLIN_MIN_THREAD_N, MU.GPTQ_MARLIN_MAX_PARALLEL).scratch

        for tag, mm in (("dense", M_DENSE), ("skinny", M_SKINNY)):
            act = torch.randn(mm, K, device=DEV, dtype=torch.float16)
            out = torch.empty(mm, N, device=DEV, dtype=torch.float16)
            avail = {
                "a": act, "c": out, "b_q_weight": q_w, "b_bias": None,
                "b_scales": scales, "a_scales": None, "global_scale": None,
                "b_zeros": None, "g_idx": g_idx, "perm": sort_idx,
                "workspace": workspace, "b_q_type": qtype,
                "size_m": mm, "size_n": N, "size_k": K,
                "is_k_full": True, "use_atomic_add": False,
                "use_fp32_reduce": True, "is_zp_float": False,
            }
            call_by_signature(ops.marlin_gemm, avail)   # probe once
            torch.cuda.synchronize()
            w[f"marlin_{tag}"] = (
                lambda av=avail: call_by_signature(ops.marlin_gemm, av))
    except Exception as e:
        skip("marlin", e)

    # ---- DeepSeek router GEMMs
    try:
        from vllm import _custom_ops as ops
        hid = torch.randn(4096, K, device=DEV, dtype=torch.bfloat16)
        rw = torch.randn(256, K, device=DEV, dtype=torch.bfloat16)
        ops.dsv3_router_gemm(hid, rw, torch.float32)
        torch.cuda.synchronize()
        w["dsv3_router_gemm"] = lambda: ops.dsv3_router_gemm(hid, rw, torch.float32)
    except Exception as e:
        skip("dsv3_router_gemm", e)

    # ---- reference attention, ties this run to the synthetic calibration
    try:
        q = torch.randn(8, 32, 4096, 128, device=DEV, dtype=torch.bfloat16)
        w["sdpa"] = lambda: torch.nn.functional.scaled_dot_product_attention(
            q, q, q, is_causal=True)
    except Exception as e:
        skip("sdpa", e)

    return w


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("segments_json")
    ap.add_argument("--seg-s", type=float, default=25.0)
    ap.add_argument("--burst-total-s", type=float, default=30.0)
    ap.add_argument("--only", default=None)
    args = ap.parse_args()

    print(f"device {torch.cuda.get_device_name(0)}", flush=True)
    workloads = build_workloads()
    if args.only:
        keep = set(args.only.split(","))
        workloads = {k: v for k, v in workloads.items() if k in keep}
    print(f"{len(workloads)} workloads available: {', '.join(workloads)}",
          flush=True)

    # idle floor first, and again at the end to catch any thermal drift
    record("idle", lambda: time.sleep(args.seg_s))

    for name, step in workloads.items():
        try:
            record(name, lambda s=step: timed_loop(s, args.seg_s, per_sync=4))
        except Exception as e:
            skip(f"run:{name}", e)

    for burst_target in ("marlin_dense", "deepgemm_fp8_dense", "torch_gemm_dense"):
        if burst_target not in workloads:
            continue
        step = workloads[burst_target]
        for on_s, off_s in ((2.0, 2.0), (0.5, 0.5), (0.1, 0.1)):
            def burst(s=step, on=on_s, off=off_s):
                end = time.time() + args.burst_total_s
                while time.time() < end:
                    t_on = time.time() + on
                    while time.time() < t_on:
                        s()
                        torch.cuda.synchronize()
                    time.sleep(off)
            try:
                record(f"burst_{burst_target}_{int((on_s + off_s) * 1000)}ms", burst)
            except Exception as e:
                skip(f"burst:{burst_target}", e)
        break

    record("idle_end", lambda: time.sleep(args.seg_s))

    meta = {"device_name": torch.cuda.get_device_name(0),
            "shapes": {"K": K, "N": N, "M_dense": M_DENSE, "M_skinny": M_SKINNY,
                       "group": GROUP},
            "workloads": sorted(workloads),
            "skipped": skipped,
            "segments": segments}
    with open(args.segments_json, "w") as f:
        json.dump(meta, f, indent=1)
    print(f"wrote {args.segments_json}: {len(segments)} segments, "
          f"{len(skipped)} skipped", flush=True)


if __name__ == "__main__":
    main()
