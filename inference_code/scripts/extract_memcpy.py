#!/usr/bin/env python3
"""Extract per-copy memcpy/memset records from an nsys-exported sqlite into csv.gz.

Usage: extract_memcpy.py TRACE.sqlite OUT.csv.gz [SIDECAR.json]
"""
import sqlite3, sys, csv, gzip, json

db_path, out_path = sys.argv[1], sys.argv[2]
sidecar_path = sys.argv[3] if len(sys.argv) > 3 else out_path.replace(".csv.gz", ".meta.json")

KIND_LABEL = {
    0: "UNKNOWN", 1: "H2D", 2: "D2H", 3: "H2A", 4: "A2H", 5: "A2A", 6: "A2D",
    7: "D2A", 8: "D2D", 9: "H2H", 10: "P2P", 11: "UVM_H2D", 12: "UVM_D2H",
    13: "UVM_D2D",
}
MEM_KIND_LABEL = {
    0: "pageable", 1: "pinned", 2: "device", 3: "array", 4: "managed",
    5: "device_static", 6: "managed_static", 7: "unknown",
}

con = sqlite3.connect(db_path)
con.row_factory = sqlite3.Row
tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}

# The export's own enum tables win over the hardcoded fallbacks above.
if "ENUM_CUDA_MEMCPY_OPER" in tables:
    KIND_LABEL.update({r["id"]: r["name"].replace("CUDA_MEMCPY_KIND_", "")
                       for r in con.execute("SELECT id, name FROM ENUM_CUDA_MEMCPY_OPER")})
if "ENUM_CUDA_MEM_KIND" in tables:
    MEM_KIND_LABEL.update({r["id"]: r["name"].replace("CUDA_MEMOPR_MEMORY_KIND_", "").lower()
                           for r in con.execute("SELECT id, name FROM ENUM_CUDA_MEM_KIND")})

HDR = ["start_ns", "dur_ns", "device", "stream", "op", "kind", "bytes",
       "src_dev", "dst_dev", "src_kind", "dst_kind", "graph_node"]


def cols_of(t):
    return {r[1] for r in con.execute(f"PRAGMA table_info({t})")}


def col(cs, name, alt="NULL"):
    return name if name in cs else alt


counts = {}
present = [t for t in ("CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMCPY2",
                       "CUPTI_ACTIVITY_KIND_MEMSET") if t in tables]
if not present:
    sys.exit(f"no memcpy/memset tables; tables present: {sorted(tables)}")

with gzip.open(out_path, "wt", newline="") as gz:
    w = csv.writer(gz)
    w.writerow(HDR)

    for t in present:
        cs = cols_of(t)
        n = 0
        if t.endswith("MEMSET"):
            sel = (f"SELECT start, end, deviceId AS dev, streamId AS stream, bytes,"
                   f" {col(cs, 'memKind')} AS mkind, {col(cs, 'graphNodeId')} AS gnode"
                   f" FROM {t}")
            for r in con.execute(sel):
                w.writerow([r["start"], r["end"] - r["start"], r["dev"], r["stream"],
                            "memset", "", r["bytes"], "", "",
                            MEM_KIND_LABEL.get(r["mkind"], ""),
                            MEM_KIND_LABEL.get(r["mkind"], ""), r["gnode"] or 0])
                n += 1
        else:
            sel = (f"SELECT start, end, deviceId AS dev, streamId AS stream, bytes,"
                   f" copyKind, {col(cs, 'srcKind')} AS srck, {col(cs, 'dstKind')} AS dstk,"
                   f" {col(cs, 'srcDeviceId')} AS srcdev, {col(cs, 'dstDeviceId')} AS dstdev,"
                   f" {col(cs, 'graphNodeId')} AS gnode"
                   f" FROM {t}")
            for r in con.execute(sel):
                w.writerow([r["start"], r["end"] - r["start"], r["dev"], r["stream"],
                            "memcpy", KIND_LABEL.get(r["copyKind"], str(r["copyKind"])),
                            r["bytes"],
                            "" if r["srcdev"] is None else r["srcdev"],
                            "" if r["dstdev"] is None else r["dstdev"],
                            MEM_KIND_LABEL.get(r["srck"], ""),
                            MEM_KIND_LABEL.get(r["dstk"], ""), r["gnode"] or 0])
                n += 1
        counts[t] = n

meta = {"rows": counts, "tables": sorted(tables)}

if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
    meta["memcpy_summary"] = [
        {"kind": KIND_LABEL.get(r["copyKind"], str(r["copyKind"])), "device": r["deviceId"],
         "src_dev": r["srcDeviceId"], "dst_dev": r["dstDeviceId"],
         "n": r["n"], "bytes": r["b"], "dur_ns": r["d"]}
        for r in con.execute(
            "SELECT copyKind, deviceId, srcDeviceId, dstDeviceId, count(*) n,"
            " sum(bytes) b, sum(end-start) d FROM CUPTI_ACTIVITY_KIND_MEMCPY"
            " GROUP BY copyKind, deviceId, srcDeviceId, dstDeviceId")]
if "CUPTI_ACTIVITY_KIND_KERNEL" in tables:
    r = con.execute("SELECT count(*) n, min(start) t0, max(end) t1"
                    " FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()
    meta["kernel_span"] = {"rows": r["n"], "start_ns": r["t0"], "end_ns": r["t1"]}

for t in ("TARGET_INFO_GPU", "TARGET_INFO_CUDA_DEVICE", "TARGET_INFO_SESSION_START_TIME",
          "ANALYSIS_DETAILS", "TARGET_INFO_SYSTEM_ENV"):
    if t in tables:
        try:
            meta[t] = [dict(r) for r in con.execute(f"SELECT * FROM {t} LIMIT 40")]
        except Exception as e:
            meta[t] = f"err: {e}"
json.dump(meta, open(sidecar_path, "w"), indent=1, default=str)
print(f"wrote {sum(counts.values())} rows {counts} -> {out_path}; meta -> {sidecar_path}")
