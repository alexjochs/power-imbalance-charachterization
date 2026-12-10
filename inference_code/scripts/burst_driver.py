#!/usr/bin/env python3
"""Drive a vLLM server in controlled on/off bursts and record the boundaries.

Usage:
  burst_driver.py SEGMENTS_JSON --port 8431 --model NAME
                  --pattern idle:40
                  --pattern pf_steady:60
                  --pattern pf_burst:4:4:8      (on_s:off_s:cycles)
                  --pattern dec_burst:1:1:30
                  --pattern pf_len:1024:25      (input_len:seconds)
                  --pattern dec_bs:8:25         (batch:seconds)
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import requests

PREFILL_TOKENS_PER_S = 5900.0
DECODE_S_PER_TOKEN = 0.15
VOCAB_LO, VOCAB_HI = 1000, 60000   # avoid special/control ids at the bottom

segments: list[dict] = []


def random_prompt(n_tokens: int) -> list[int]:
    """Random token ids, so no request can be served from the prefix cache."""
    return [random.randint(VOCAB_LO, VOCAB_HI) for _ in range(n_tokens)]


def post_completion(url: str, model: str, prompt: list[int], max_tokens: int,
                    timeout: float):
    body = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": False,
    }
    try:
        r = requests.post(url, json=body, timeout=timeout)
        return r.status_code
    except Exception as e:                       # a burst must never abort the run
        return f"{type(e).__name__}"


class Driver:
    def __init__(self, host: str, port: int, model: str, max_workers: int):
        self.url = f"http://{host}:{port}/v1/completions"
        self.model = model
        self.pool = ThreadPoolExecutor(max_workers=max_workers)
        self.pending: list = []     # requests still running past their deadline
        self.codes: Counter = Counter()

    def _collect(self, futs, deadline: float) -> int:
        """Resolve what finishes before `deadline`; tally the response codes."""
        done = 0
        for f in futs:
            try:
                code = f.result(timeout=max(deadline - time.time(), 0.01))
            except Exception:
                self.pending.append(f)
                continue
            done += 1
            self.codes[str(code)] += 1
        return done

    def fire(self, n: int, in_len: int, out_len: int, deadline_s: float):
        """Launch n requests, wait for them or for the deadline, return count."""
        futs = [self.pool.submit(post_completion, self.url, self.model,
                                 random_prompt(in_len), out_len,
                                 max(deadline_s * 3, 60.0))
                for _ in range(n)]
        return self._collect(futs, time.time() + deadline_s), len(futs)

    def drain(self, timeout_s: float = 180.0):
        """Wait for requests still in flight from the segment just ended."""
        if not self.pending:
            return 0.0, 0, 0
        futs, self.pending = self.pending, []
        t0 = time.time()
        done = self._collect(futs, t0 + timeout_s)
        return time.time() - t0, len(self.pending), done

    # ---- patterns ----

    def idle(self, seconds: float):
        record("idle", lambda: time.sleep(seconds), self)

    def steady(self, name: str, seconds: float, in_len: int, out_len: int,
               concurrency: int):
        record(name, lambda: self.sustain(seconds, in_len, out_len, concurrency),
               self)

    def sustain(self, seconds: float, in_len: int, out_len: int,
                concurrency: int):
        end = time.time() + seconds
        issued = done = rounds = 0
        round_s = 0.0
        while True:
            remaining = end - time.time()
            if remaining <= 0:
                break
            if rounds and remaining < round_s:
                break
            t0 = time.time()
            d, n = self.fire(concurrency, in_len, out_len, max(remaining, 0.05))
            round_s = max(round_s, time.time() - t0)
            done += d
            issued += n
            rounds += 1
        done += self.drain()[2]
        return done, issued

    def bursts(self, name: str, on_s: float, off_s: float, cycles: int,
               in_len: int, out_len: int, concurrency: int):
        """Each on-phase and each off-phase is recorded as its own segment."""
        for i in range(cycles):
            record(f"{name}_on_{i}",
                   lambda: self.sustain(on_s, in_len, out_len, concurrency),
                   self)
            record(f"{name}_off_{i}", lambda: time.sleep(off_s), self)


def record(name: str, fn, drv: "Driver | None" = None):
    drain_s, left, _ = drv.drain() if drv is not None else (0.0, 0, 0)
    if drain_s > 0.5:
        print(f"drained {drain_s:.2f}s before {name} ({left} still in flight)",
              flush=True)
    before = Counter(drv.codes) if drv is not None else Counter()
    t0 = time.time()
    print(f"segment {name} start", flush=True)
    result = fn()
    t1 = time.time()
    seg = {"name": name, "t_start": t0, "t_stop": t1,
           "drain_before_s": round(drain_s, 3)}
    if isinstance(result, tuple):
        seg["completed"], seg["issued"] = result
    if drv is not None:
        seg["codes"] = dict(drv.codes - before)
    segments.append(seg)
    print(f"segment {name} done ({t1 - t0:.2f}s) {result if result else ''}",
          flush=True)


def prefill_count(on_s: float, in_len: int) -> int:
    """Requests needed to fill roughly one on-phase with prefill work."""
    return max(1, round(PREFILL_TOKENS_PER_S * on_s / in_len))


def decode_tokens(on_s: float) -> int:
    return max(2, round(on_s / DECODE_S_PER_TOKEN))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("segments_json")
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--pattern", action="append", default=[],
                    help="idle:S | pf_steady:S | dec_steady:S | "
                         "pf_burst:ON:OFF:CYCLES | dec_burst:ON:OFF:CYCLES | "
                         "pf_len:INPUT_LEN:S | dec_bs:BATCH:S")
    ap.add_argument("--prefill-in", type=int, default=8192)
    ap.add_argument("--decode-in", type=int, default=128)
    ap.add_argument("--decode-concurrency", type=int, default=128)
    ap.add_argument("--prefill-steady-concurrency", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=2,
                    help="warmup rounds before any segment is recorded, so "
                         "JIT/compile does not land inside a measured burst")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    conc = [args.decode_concurrency, args.prefill_steady_concurrency]
    for spec in args.pattern:
        parts = spec.split(":")
        if parts[0] == "dec_bs" and len(parts) > 1 and parts[1].isdigit():
            conc.append(int(parts[1]))
    d = Driver(args.host, args.port, args.model,
               max_workers=max(max(conc) + 16, 64))

    for i in range(args.warmup):
        print(f"warmup {i + 1}/{args.warmup}", flush=True)
        d.fire(2, args.prefill_in, 1, 300.0)
        d.fire(8, args.decode_in, 32, 300.0)
    print("warmup done", flush=True)
    d.drain()

    probe = post_completion(d.url, args.model, random_prompt(args.decode_in),
                            4, 120.0)
    print(f"probe status={probe}", flush=True)
    if probe != 200:
        print(f"PROBE_FAILED status={probe}", file=sys.stderr, flush=True)
        with open(args.segments_json, "w") as f:
            json.dump({"error": f"probe status {probe}", "segments": []}, f)
        sys.exit(3)
    time.sleep(5)

    for spec in args.pattern:
        parts = spec.split(":")
        kind = parts[0]
        try:
            if kind == "idle":
                d.idle(float(parts[1]))
            elif kind == "pf_steady":
                d.steady("pf_steady", float(parts[1]), args.prefill_in, 1,
                         args.prefill_steady_concurrency)
            elif kind == "dec_steady":
                d.steady("dec_steady", float(parts[1]), args.decode_in,
                         decode_tokens(float(parts[1])),
                         args.decode_concurrency)
            elif kind == "pf_burst":
                on_s, off_s, cyc = float(parts[1]), float(parts[2]), int(parts[3])
                d.bursts(f"pf_burst{parts[1]}", on_s, off_s, cyc,
                         args.prefill_in, 1, prefill_count(on_s, args.prefill_in))
            elif kind == "dec_burst":
                on_s, off_s, cyc = float(parts[1]), float(parts[2]), int(parts[3])
                d.bursts(f"dec_burst{parts[1]}", on_s, off_s, cyc,
                         args.decode_in, decode_tokens(on_s),
                         args.decode_concurrency)
            elif kind == "pf_len":
                ln, secs = int(parts[1]), float(parts[2])
                d.steady(f"pf_len{ln}", secs, ln, 1,
                         args.prefill_steady_concurrency)
            elif kind == "dec_bs":
                bs, secs = int(parts[1]), float(parts[2])
                d.steady(f"dec_bs{bs}", secs, args.decode_in,
                         decode_tokens(secs), bs)
            else:
                print(f"unknown pattern {spec}", file=sys.stderr)
        except Exception as e:
            print(f"pattern {spec} failed: {type(e).__name__}: {e}",
                  file=sys.stderr, flush=True)

    d.drain()
    meta = {"patterns": args.pattern, "model": args.model,
            "prefill_in": args.prefill_in, "decode_in": args.decode_in,
            "decode_concurrency": args.decode_concurrency,
            "response_codes": dict(d.codes),
            "segments": segments}
    with open(args.segments_json, "w") as f:
        json.dump(meta, f, indent=1)
    print(f"wrote {args.segments_json} ({len(segments)} segments) "
          f"codes={dict(d.codes)}", flush=True)


if __name__ == "__main__":
    main()
