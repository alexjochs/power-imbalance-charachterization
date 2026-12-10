#!/usr/bin/env python3
"""Extract nsys GPU-metrics samples from an exported sqlite into a wide csv.gz.

Usage: extract_gpu_metrics.py TRACE.sqlite OUT.csv.gz [SIDECAR.json]
"""
import csv
import gzip
import json
import re
import sqlite3
import sys

db_path, out_path = sys.argv[1], sys.argv[2]
sidecar_path = sys.argv[3] if len(sys.argv) > 3 else out_path.replace(".csv.gz", ".meta.json")

con = sqlite3.connect(db_path)
con.row_factory = sqlite3.Row
tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
if "GPU_METRICS" not in tables:
    sys.exit(f"no GPU_METRICS table; tables present: {sorted(tables)}")

# metric names: (typeId, metricId) -> name
info_cols = {r[1] for r in con.execute("PRAGMA table_info(TARGET_INFO_GPU_METRICS)")}
name_by = {}
info_rows = []
for r in con.execute("SELECT * FROM TARGET_INFO_GPU_METRICS"):
    d = dict(r)
    info_rows.append(d)
    name_by[(d["typeId"], d["metricId"])] = d["metricName"]


def col_name(s):
    s = re.sub(r"\[.*?\]", "", s)
    s = re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")
    return s.lower()


gpus = sorted({r[0] for r in con.execute("SELECT DISTINCT typeId FROM GPU_METRICS")})
metric_ids = sorted({r[0] for r in con.execute("SELECT DISTINCT metricId FROM GPU_METRICS")})
names = []
for g in gpus:
    for m in metric_ids:
        n = name_by.get((g, m))
        if n and col_name(n) not in names:
            names.append(col_name(n))
cidx = {n: i for i, n in enumerate(names)}
route = {(g, m): cidx[col_name(n)] for (g, m), n in name_by.items() if g in gpus}

n_rows = 0
per_gpu = {}
with gzip.open(out_path, "wt", newline="") as gz:
    w = csv.writer(gz)
    w.writerow(["t_ns", "gpu"] + names)
    cur = con.execute("SELECT timestamp, typeId, metricId, value FROM GPU_METRICS "
                      "ORDER BY typeId, timestamp, metricId")
    key = None
    row = None
    for ts, tid, mid, val in cur:
        k = (tid, ts)
        if k != key:
            if row is not None:
                w.writerow(row)
                n_rows += 1
            key = k
            gpu = tid & 0xFF
            row = [ts, gpu] + [""] * len(names)
            pg = per_gpu.setdefault(gpu, {"typeId": tid, "n": 0, "t_first": ts, "t_last": ts})
            pg["n"] += 1
            pg["t_last"] = ts
        c = route.get((tid, mid))
        if c is not None:
            row[2 + c] = val
    if row is not None:
        w.writerow(row)
        n_rows += 1

for g, pg in per_gpu.items():
    span = (pg["t_last"] - pg["t_first"]) / 1e9
    pg["span_s"] = span
    pg["rate_hz"] = (pg["n"] - 1) / span if span > 0 else None

columns_by_gpu = {}
for (g, m), c in route.items():
    columns_by_gpu.setdefault(g & 0xFF, {})[names[c]] = 2 + c
meta = {"rows": n_rows, "metric_ids": metric_ids, "metric_columns": names,
        "columns_keyed_by_name": True, "columns_by_gpu": columns_by_gpu,
        "metric_info": info_rows, "per_gpu": per_gpu, "tables": sorted(tables)}
for t in ("TARGET_INFO_GPU", "TARGET_INFO_CUDA_DEVICE", "TARGET_INFO_SESSION_START_TIME",
          "ANALYSIS_DETAILS", "TARGET_INFO_SYSTEM_ENV"):
    if t in tables:
        try:
            meta[t] = [dict(r) for r in con.execute(f"SELECT * FROM {t} LIMIT 40")]
        except Exception as e:
            meta[t] = f"err: {e}"
json.dump(meta, open(sidecar_path, "w"), indent=1, default=str)
print(f"wrote {n_rows} sample rows ({len(metric_ids)} metrics, {len(per_gpu)} GPUs) -> {out_path}")
for g, pg in sorted(per_gpu.items()):
    print(f"  gpu {g}: {pg['n']} samples over {pg['span_s']:.1f} s = {pg['rate_hz'] or 0:.0f} Hz")
