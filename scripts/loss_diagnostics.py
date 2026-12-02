"""Descriptive decomposition of observed accuracy/log-loss divergence; no sample changes."""
import numpy as np
import pandas as pd
from scipy.special import logsumexp

from quantlang import ROOT
from quantlang.analysis import table
from quantlang.statistics import cluster_summary

path=ROOT/"results/processed/main-Qwen2.5-3B-Instruct-nf4-pairs.parquet"
frame=pd.read_parquet(path)
gold=frame.answer_fp16.map(dict(zip("ABCD",range(4)))).to_numpy()
for precision in ["fp16","quant"]:
    z=frame[["score_"+a+"_"+precision for a in "abcd"]].to_numpy(dtype=np.float32)
    lp=z-logsumexp(z,axis=1,keepdims=True)
    frame["gold_NLL_"+precision]=-lp[np.arange(len(z)),gold]
    frame["max_label_probability_"+precision]=np.exp(lp.max(1))
assert np.allclose(frame.gold_NLL_quant-frame.gold_NLL_fp16,frame.D,atol=1e-6)
frame["transition"]=np.select([frame.CC.eq(1),frame.CW.eq(1),frame.WC.eq(1),frame.WW.eq(1)],["CC","CW","WC","WW"],default="invalid")
rows=[]
for (lang,transition),part in frame.groupby(["language","transition"]):
    for metric in ["D","gold_NLL_fp16","gold_NLL_quant","max_label_probability_fp16","max_label_probability_quant"]:
        rows.append({"language":lang,"transition":transition,"metric":metric,**cluster_summary(part,metric),
                     "status":"descriptive post-outcome transition conditioning; not causal or confirmatory"})
table(pd.DataFrame(rows),"main-Qwen2.5-3B-Instruct-nf4-transition-loss-diagnostics")
print(pd.DataFrame(rows).query("metric == 'D'").to_string(index=False))
