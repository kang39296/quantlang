"""Descriptive matched-ID model comparison; no new inference or sample selection."""
from quantlang import ROOT
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from quantlang import plots
from quantlang.analysis import table
from quantlang.io import load_json
from quantlang.statistics import bootstrap_mean,cluster_summary,paired_fe_slope_bootstrap

names=["Qwen2.5-3B-Instruct","gemma-3-1b-it"]
frames=[pd.read_parquet(ROOT/f"results/processed/{split}-{name}-nf4-pairs.parquet") for name,split in zip(names,["main","second"])]
ids=set(load_json(ROOT/"manifests/splits.json")["second"])
frames=[f[f.sample_id.isin(ids)].copy() for f in frames]
if any(len(f)!=500*5 for f in frames):
    raise ValueError("Incomplete frozen 500-ID cross-model comparison")
rows=[]
for name,f in zip(names,frames):
    for lang,p in f.groupby("language"):
        for metric in ["correct_fp16","correct_quant","accuracy_drop_pp","jsd","D","centered_drift"]:
            rows.append({"model":name,"language":lang,"metric":metric,**cluster_summary(p,metric)})
summary=pd.DataFrame(rows)
table(summary,"cross-model-matched-summary")
points,ci,samples,N=paired_fe_slope_bootstrap(frames)
coefs=[{"model":name,"estimate_per_doubling":points[j],"ci_low":ci[0,j],"ci_high":ci[1,j],"N_ids":N,
        "status":"secondary descriptive matched-ID bootstrap; model size/training/coverage also differ"} for j,name in enumerate(names)]
diff=samples[:,1]-samples[:,0]
low,high=np.quantile(diff,[.025,.975])
coefs.append({"model":"Gemma minus Qwen","estimate_per_doubling":points[1]-points[0],"ci_low":low,"ci_high":high,"N_ids":N,
              "status":"paired question-ID slope-difference CI; not a pure tokenizer effect"})
table(pd.DataFrame(coefs),"cross-model-matched-length-slopes")
for metric,ylabel in [("jsd","JSD (nats)"),("accuracy_drop_pp","Accuracy drop (percentage points)"),("D","Gold log-probability penalty (nats)")]:
    fig,ax=plt.subplots(figsize=(7,4))
    langs=["en","ko","vi","zh","es"]
    for offset,name in [(-.1,names[0]),(.1,names[1])]:
        p=summary[summary.model.eq(name)&summary.metric.eq(metric)].set_index("language").loc[langs]
        y=p.estimate.to_numpy()
        ax.errorbar(np.arange(5)+offset,y,yerr=np.vstack([y-p.ci_low,p.ci_high-y]),fmt="o",capsize=3,label=name)
    ax.axhline(0,color="gray",linewidth=.7)
    ax.set(xticks=range(5),xticklabels=langs,xlabel="Language",ylabel=ylabel)
    ax.legend(fontsize=8)
    plots.save(fig,"cross-model-matched-"+metric)
print(pd.DataFrame(coefs).to_string(index=False))

# The second-context IDs are a subset of Qwen's 300 context IDs, permitting
# a paired comparison without confusing checkpoint effects with ID composition.
context_files=[ROOT/f"results/processed/context-{name}-nf4-pairs.parquet" for name in names]
if all(p.exists() for p in context_files):
    context_ids=sorted(load_json(ROOT/"manifests/splits.json")["second_context"])
    context_frames=[pd.read_parquet(p) for p in context_files]
    context_frames=[f[f.sample_id.isin(context_ids)].copy() for f in context_frames]
    if any(len(f)!=100*3*10 for f in context_frames):
        raise ValueError("Incomplete frozen 100-ID matched context comparison")
    contrasts=[]
    for metric in ["jsd","D","centered_drift","accuracy_drop_pp"]:
        values=[]
        for f in context_frames:
            base=f[f.condition.eq("original")].set_index(["sample_id","language"])[metric]
            long=f[f.condition.eq("context_128")].set_index(["sample_id","language"])
            work=long.reset_index()[["sample_id"]].copy()
            work["delta"]=long[metric].to_numpy()-base.reindex(long.index).to_numpy()
            values.append(work.groupby("sample_id").delta.mean().reindex(context_ids).to_numpy())
        matrix=np.column_stack([values[0],values[1],values[1]-values[0]])
        point,interval,_=bootstrap_mean(matrix)
        for j,label in enumerate(names+["Gemma minus Qwen"]):
            contrasts.append({"model":label,"metric":metric,"estimate":point[j],
                              "ci_low":interval[0,j],"ci_high":interval[1,j],"N_ids":len(context_ids),
                              "contrast":"longest minus original; templates/languages averaged within ID",
                              "status":"secondary descriptive matched-ID validation; not a tokenizer-only contrast"})
    table(pd.DataFrame(contrasts),"cross-model-matched-context-contrasts")
    print(pd.DataFrame(contrasts).to_string(index=False))
