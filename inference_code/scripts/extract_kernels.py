#!/usr/bin/env python3
"""Extract per-kernel-launch records from an nsys-exported sqlite into csv.gz.

Usage: extract_kernels.py TRACE.sqlite OUT.csv.gz [SIDECAR.json]
"""
import sqlite3, sys, csv, gzip, json

db_path, out_path = sys.argv[1], sys.argv[2]
sidecar_path = sys.argv[3] if len(sys.argv) > 3 else out_path.replace(".csv.gz", ".meta.json")

con = sqlite3.connect(db_path)
con.row_factory = sqlite3.Row
tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}

KT = "CUPTI_ACTIVITY_KIND_KERNEL"
if KT not in tables:
    sys.exit(f"no kernel table; tables present: {sorted(tables)}")

cols = {r[1] for r in con.execute(f"PRAGMA table_info({KT})")}
def has(c): return c in cols

name_col = "shortName" if has("shortName") else "demangledName"
graph_col = "graphNodeId" if has("graphNodeId") else None

sel = f"""SELECT k.start AS start, k.end AS end, k.deviceId AS dev, k.streamId AS stream,
 k.gridX AS gx, k.gridY AS gy, k.gridZ AS gz, k.blockX AS bx, k.blockY AS by, k.blockZ AS bz,
 {'k.registersPerThread' if has('registersPerThread') else 'NULL'} AS regs,
 {'k.staticSharedMemory' if has('staticSharedMemory') else 'NULL'} AS ssmem,
 {'k.dynamicSharedMemory' if has('dynamicSharedMemory') else 'NULL'} AS dsmem,
 {f'k.{graph_col}' if graph_col else 'NULL'} AS gnode,
 s.value AS name
 FROM {KT} k LEFT JOIN StringIds s ON k.{name_col} = s.id"""

n = 0
with gzip.open(out_path, "wt", newline="") as gz:
    w = csv.writer(gz)
    w.writerow(["start_ns","dur_ns","device","stream","grid_x","grid_y","grid_z",
                "block_x","block_y","block_z","regs","smem_static","smem_dyn","graph_node","name"])
    for r in con.execute(sel):
        w.writerow([r["start"], r["end"]-r["start"], r["dev"], r["stream"],
                    r["gx"], r["gy"], r["gz"], r["bx"], r["by"], r["bz"],
                    r["regs"], r["ssmem"], r["dsmem"], r["gnode"] or 0, r["name"]])
        n += 1

meta = {"kernel_rows": n, "tables": sorted(tables)}
for t in ("TARGET_INFO_GPU", "TARGET_INFO_CUDA_DEVICE", "TARGET_INFO_SESSION_START_TIME",
          "ANALYSIS_DETAILS", "TARGET_INFO_SYSTEM_ENV"):
    if t in tables:
        try:
            meta[t] = [dict(r) for r in con.execute(f"SELECT * FROM {t} LIMIT 40")]
        except Exception as e:
            meta[t] = f"err: {e}"
json.dump(meta, open(sidecar_path, "w"), indent=1, default=str)
print(f"wrote {n} kernel rows -> {out_path}; meta -> {sidecar_path}")
