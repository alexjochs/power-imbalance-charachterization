#!/usr/bin/env python3
"""Split a burst run's single kernel log into per-window logs.

Usage: split_burst_windows.py RUN_DIR [OUT_DIR] [--min-seconds 2.0]
"""
from __future__ import annotations

import argparse
import bisect
import csv
import gzip
import json
import re
import shutil
from pathlib import Path

BURST_SUFFIX = re.compile(r"_(on|off)_\d+$")


def tag_of(segment_name: str) -> str:
    """Window tag for a segment: the burst on/off phases fold into one tag."""
    return BURST_SUFFIX.sub("", segment_name)


def windows(segments: list[dict], epoch_s: float, min_seconds: float):
    """tag -> (list of (start_ns, stop_ns) relative to the capture start)."""
    out: dict[str, list[tuple[int, int]]] = {}
    for s in segments:
        a = int((s["t_start"] - epoch_s) * 1e9)
        b = int((s["t_stop"] - epoch_s) * 1e9)
        if b <= a:
            continue
        out.setdefault(tag_of(s["name"]), []).append((a, b))
    return {t: sp for t, sp in out.items()
            if sum(b - a for a, b in sp) >= min_seconds * 1e9}


def split(src: Path, out_dir: Path, label: str, kind: str, spans_by_tag,
          meta: dict):
    """Stream the one log once, writing a row into every window it falls in."""
    writers, files, counts = {}, {}, {}
    for tag in spans_by_tag:
        p = out_dir / f"{kind}_{label}_{tag}.csv.gz"
        files[tag] = gzip.open(p, "wt", newline="", compresslevel=1)
        counts[tag] = 0
    flat = sorted((a, b, tag) for tag, sp in spans_by_tag.items() for a, b in sp)
    starts = [a for a, _, _ in flat]
    try:
        with gzip.open(src, "rt") as f:
            r = csv.reader(f)
            hdr = next(r)
            i_start = hdr.index("start_ns")
            for tag in spans_by_tag:
                writers[tag] = csv.writer(files[tag])
                writers[tag].writerow(hdr)
            for row in r:
                j = bisect.bisect_right(starts, int(row[i_start])) - 1
                if j < 0 or int(row[i_start]) >= flat[j][1]:
                    continue
                tag = flat[j][2]
                writers[tag].writerow(row)
                counts[tag] += 1
    finally:
        for f in files.values():
            f.close()
    row_key = "kernel_rows" if kind == "kernels" else "window_rows"
    for tag, n in counts.items():
        m = dict(meta)
        m[row_key] = n
        m["burst_window"] = {"tag": tag,
                             "spans_ns": spans_by_tag[tag],
                             "source": src.name}
        (out_dir / f"{kind}_{label}_{tag}.meta.json").write_text(
            json.dumps(m, indent=1, default=str))
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("out_dir", nargs="?", default=None)
    ap.add_argument("--min-seconds", type=float, default=2.0,
                    help="drop tags covering less wall time than this")
    args = ap.parse_args()

    run = Path(args.run_dir)
    out = Path(args.out_dir) if args.out_dir else run
    out.mkdir(parents=True, exist_ok=True)

    src = sorted(run.glob("kernels_*_all.csv.gz"))
    if not src:
        raise SystemExit(f"no kernels_*_all.csv.gz in {run}")
    src = src[0]
    label = src.name[len("kernels_"):-len("_all.csv.gz")]
    meta = json.loads(src.with_suffix("").with_suffix(".meta.json").read_text())
    epoch = meta["TARGET_INFO_SESSION_START_TIME"][0]["utcEpochNs"] / 1e9

    segs_path = run / "segments_all.json"
    if not segs_path.exists():
        segs_path = run / "segments.json"
    segs = json.loads(segs_path.read_text())["segments"]
    spans = windows(segs, epoch, args.min_seconds)
    if not spans:
        raise SystemExit(f"no segments overlap the capture in {segs_path}")

    print(f"{src.name}: {meta.get('kernel_rows', '?')} rows, "
          f"{len(segs)} segments -> {len(spans)} windows")
    counts = split(src, out, label, "kernels", spans, meta)

    mc = sorted(run.glob("memcpy_*_all.csv.gz"))
    mc_counts = {}
    if mc:
        mc_meta = json.loads(
            mc[0].with_suffix("").with_suffix(".meta.json").read_text())
        mc_counts = split(mc[0], out, label, "memcpy", spans, mc_meta)

    print(f"{'window':<16} {'span (s)':>9} {'kernel rows':>12} "
          f"{'memcpy rows':>12}")
    for tag, sp in sorted(spans.items(), key=lambda kv: kv[1][0][0]):
        secs = sum(b - a for a, b in sp) / 1e9
        print(f"{tag:<16} {secs:9.1f} {counts[tag]:12d} "
              f"{mc_counts.get(tag, 0):12d}")

    if out != run:
        for name in ("power.csv", "segments_all.json", "segments.json"):
            if (run / name).exists():
                shutil.copy2(run / name, out / name)
    print(f"\nwrote {len(spans)} windows to {out}")


if __name__ == "__main__":
    main()
