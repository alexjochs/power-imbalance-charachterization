"""Arrival/end skew per tp_emul segment of the four-GPU control run (phase_cal4b).

Usage: ring_skew_cal.py > ../results/power_analysis/ring_skew/phase_cal4b_segments.log
"""
import json, pathlib, numpy as np, pandas as pd
ROOT = pathlib.Path(__file__).resolve().parent.parent
from arrival_skew import align_collectives
run=str(ROOT/"artifacts/phase_cal4b")
seg=json.load(open(run+"/segments.json"))["segments"]
wall0=json.load(open(run+"/kernels_phase_cal4b.meta.json"))["TARGET_INFO_SESSION_START_TIME"][0]["utcEpochNs"]/1e9
df=pd.read_csv(run+"/kernels_phase_cal4b.csv.gz",usecols=["start_ns","dur_ns","device","name"])
k_first=df.start_ns.min()
print("first kernel start s", k_first/1e9)
for s in seg:
    if not s["name"].startswith("tp_emul"): continue
    k0=int((s["t_start"]+2-wall0)*1e9); k1=int((s["t_stop"]-0.5-wall0)*1e9)
    w=df[(df.start_ns>=k0)&(df.start_ns<k1)]
    ar=w[w.name.str.startswith("ncclDevKernel_AllReduce")]
    devs=sorted(ar.device.unique())
    starts={d:np.sort(ar[ar.device==d].start_ns.values) for d in devs}
    durs={d:ar[ar.device==d].sort_values("start_ns").dur_ns.values for d in devs}
    S,D,frac=align_collectives(starts,durs,devs); E=S+D
    spread=(S.max(0)-S.min(0))/1e3; esp=(E.max(0)-E.min(0))/1e3; dur=D.mean(0)/1e3
    early=(S.max(0)[None,:]-S)/1e3; endoff=(E-E.min(0)[None,:])/1e3
    ref=0; period=np.diff(S[ref])/1e3
    print(json.dumps({"seg":s["name"],"n":int(S.shape[1]),"aligned":round(frac,3),
      "AR_dur_us_p50":float(np.median(dur)),"period_us_p50":float(np.median(period)),
      "arrival_spread_us p50/p90":[float(np.median(spread)),float(np.percentile(spread,90))],
      "end_spread_us p50/p90":[float(np.median(esp)),float(np.percentile(esp,90))],
      "spread/AR_dur":float(np.median(spread/dur)),
      "mean early wait per rank":[round(float(x),1) for x in early.mean(1)],
      "mean end offset per rank":[round(float(x),1) for x in endoff.mean(1)],
      "mean AR dur per rank":[round(float(x),1) for x in (D/1e3).mean(1)],
      "corr(early, own dur) per rank":[round(float(np.corrcoef(early[i],D[i])[0,1]),2) if early[i].std()>0 else None for i in range(len(devs))],
      "slope dDur/dEarly per rank":[round(float(np.polyfit(early[i],D[i]/1e3,1)[0]),2) if early[i].std()>0 else None for i in range(len(devs))],
      "last arriver == last ender":float((S.argmax(0)==E.argmax(0)).mean()),
      "first arriver == first ender":float((S.argmin(0)==E.argmin(0)).mean()),
      },indent=1))
