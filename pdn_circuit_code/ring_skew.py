"""Per-collective skew vs collective duration vs layer period, within and across windows."""
import sys, json, pathlib, numpy as np, pandas as pd
ROOT = pathlib.Path(__file__).resolve().parent.parent
from arrival_skew import align_collectives

def load_ar(p):
    parts=[]
    for ch in pd.read_csv(p, usecols=["start_ns","dur_ns","device","name"],
                          dtype={"start_ns":np.int64,"dur_ns":np.int64,"device":np.int16,"name":"category"},
                          chunksize=4_000_000):
        parts.append(ch[ch.name.astype(str).str.startswith("ncclDevKernel_AllReduce")])
    return pd.concat(parts)

def analyse(p, label):
    df=load_ar(p); devs=sorted(df.device.unique())
    starts={d:np.sort(df[df.device==d].start_ns.values) for d in devs}
    durs={}
    for d in devs:
        sub=df[df.device==d].sort_values("start_ns"); durs[d]=sub.dur_ns.values
    S,D,frac=align_collectives(starts,durs,devs)
    E=S+D
    spread=(S.max(0)-S.min(0))/1e3; espread=(E.max(0)-E.min(0))/1e3
    dur=D.mean(0)/1e3
    ref=np.argmin([len(starts[d]) for d in devs])
    period=np.diff(S[ref])/1e3                     # start-to-start, us
    gap=(S[ref][1:]-E[ref][:-1])/1e3               # compute between consecutive ARs on ref
    early=(S.max(0)[None,:]-S)/1e3                 # per-rank early wait
    late_rank=S.argmax(0); first_rank=S.argmin(0); lastend=E.argmax(0)
    out={"label":label,"n":int(S.shape[1]),"aligned":round(frac,4),
         "AR_dur_us_p50":float(np.median(dur)),
         "period_us_p50":float(np.median(period)),
         "compute_gap_us_p50":float(np.median(gap)),
         "spread_us_p50":float(np.median(spread)),"spread_us_p90":float(np.percentile(spread,90)),
         "end_spread_us_p50":float(np.median(espread)),
         "spread/AR_dur p50":float(np.median(spread/dur)),
         "spread/period p50":float(np.median(spread[1:]/period)),
         "spread/compute_gap p50":float(np.median(spread[1:]/np.maximum(gap,1))),
         "corr(spread,AR_dur)":float(np.corrcoef(spread,dur)[0,1]),
         "corr(spread,compute_gap)":float(np.corrcoef(spread[1:],gap)[0,1]),
         "corr(spread,period)":float(np.corrcoef(spread[1:],period)[0,1]),
         "last_arriver==last_ender frac":float((late_rank==lastend).mean()),
         "same last as previous frac":float((late_rank[1:]==late_rank[:-1]).mean()),
         "same first as previous frac":float((first_rank[1:]==first_rank[:-1]).mean()),
         }
    r=[float(np.corrcoef(early[i],D[i]/1e3)[0,1]) if early[i].std()>0 else np.nan for i in range(len(devs))]
    out["corr(early_wait, own AR dur) per rank"]=[round(x,2) for x in r]
    slope=[float(np.polyfit(early[i],D[i]/1e3,1)[0]) if early[i].std()>0 else np.nan for i in range(len(devs))]
    out["slope d(AR dur)/d(early wait) per rank"]=[round(x,2) for x in slope]
    # binned: spread vs AR dur within window
    q=np.quantile(dur,[0,.2,.4,.6,.8,1.0]); rows=[]
    for a,b in zip(q[:-1],q[1:]):
        m=(dur>=a)&(dur<=b)
        rows.append((round(float(np.median(dur[m])),1), round(float(np.median(spread[m])),1), round(float(np.median(spread[m]/dur[m])),3)))
    out["binned (AR_dur, spread, ratio)"]=rows
    # binned: spread vs compute gap
    q=np.quantile(gap,[0,.2,.4,.6,.8,1.0]); rows=[]
    for a,b in zip(q[:-1],q[1:]):
        m=(gap>=a)&(gap<=b)
        rows.append((round(float(np.median(gap[m])),1), round(float(np.median(spread[1:][m])),1)))
    out["binned (compute_gap, spread)"]=rows
    # order statistics: mean early wait per rank
    out["mean_early_wait_us_per_rank"]=[round(float(x),1) for x in early.mean(1)]
    out["mean_end_offset_us_per_rank"]=[round(float(x),1) for x in ((E-E.min(0)[None,:])/1e3).mean(1)]
    return out

runs={
 "gpm_q90":"artifacts/dsv4pro_gpm/kernels_dsv4pro_gpm_q90.csv.gz",
 "perm76543210_q90":"artifacts/dsv4pro_perm76543210/kernels_dsv4pro_perm76543210_q90.csv.gz",
 "tp8_q90":"artifacts/dsv4pro_tp8/kernels_dsv4pro_tp8_q90.csv.gz",
 "gpm_decode":"artifacts/dsv4pro_gpm/kernels_dsv4pro_gpm_decode.csv.gz",
 "tp8_decode":"artifacts/dsv4pro_tp8/kernels_dsv4pro_tp8_decode.csv.gz",
 "heavy3_decode":"artifacts/dsv4pro_heavy3/kernels_dsv4pro_heavy3_decode.csv.gz",
 "tp8_prefill":"artifacts/dsv4pro_tp8/kernels_dsv4pro_tp8_prefill.csv.gz",
 "heavy2_prefill":"artifacts/dsv4pro_heavy2/kernels_dsv4pro_heavy2_prefill.csv.gz",
 "heavy_q150":"artifacts/dsv4pro_heavy/kernels_dsv4pro_heavy_q150.csv.gz",
}
if __name__ == "__main__":
    sel=sys.argv[1:] or list(runs)
    res=[]
    for k in sel:
        try:
            o=analyse(ROOT/runs[k],k); res.append(o); print(json.dumps(o,indent=1),flush=True)
        except Exception as e: print(k,"ERR",e,flush=True)
    out=ROOT/"results/power_analysis/ring_skew"; out.mkdir(parents=True, exist_ok=True)
    json.dump(res,open(out/"production_windows.json","w"),indent=1)
