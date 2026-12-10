"""Persistence of per-rank arrival offsets across consecutive all-reduces (prints one line per window)."""
import numpy as np
from arrival_skew import align_collectives
from ring_skew import load_ar, ROOT
runs={"gpm_q90":"artifacts/dsv4pro_gpm/kernels_dsv4pro_gpm_q90.csv.gz","gpm_decode":"artifacts/dsv4pro_gpm/kernels_dsv4pro_gpm_decode.csv.gz",
"heavy2_prefill":"artifacts/dsv4pro_heavy2/kernels_dsv4pro_heavy2_prefill.csv.gz","tp8_decode":"artifacts/dsv4pro_tp8/kernels_dsv4pro_tp8_decode.csv.gz","heavy_q150":"artifacts/dsv4pro_heavy/kernels_dsv4pro_heavy_q150.csv.gz","tp8_prefill":"artifacts/dsv4pro_tp8/kernels_dsv4pro_tp8_prefill.csv.gz"}
for k,p in runs.items():
    df=load_ar(ROOT/p); devs=sorted(df.device.unique())
    starts={d:np.sort(df[df.device==d].start_ns.values) for d in devs}
    durs={d:df[df.device==d].sort_values("start_ns").dur_ns.values for d in devs}
    S,D,_=align_collectives(starts,durs,devs); E=S+D
    spread=(S.max(0)-S.min(0))/1e3
    ar_true=D.min(0)/1e3
    ar_last=np.take_along_axis(D,S.argmax(0)[None,:],0)[0]/1e3
    dev=(S-S.mean(0)[None,:])/1e3
    devc=dev-dev.mean(1)[:,None]
    ac1=np.mean([np.corrcoef(devc[i,:-1],devc[i,1:])[0,1] for i in range(len(devs))])
    ac10=np.mean([np.corrcoef(devc[i,:-10],devc[i,10:])[0,1] for i in range(len(devs))])
    standing=dev.mean(1); pert=devc.std(1)
    print(k, "spread/AR_last p50=%.3f"%np.median(spread/ar_last), "spread/AR_min p50=%.3f"%np.median(spread/ar_true),
          "standing offset rms=%.1f us"%standing.std(), "perturbation rms=%.1f us"%pert.mean(),
          "lag1 autocorr=%.2f lag10=%.2f"%(ac1,ac10), "AR_min p50=%.0f"%np.median(ar_true))
