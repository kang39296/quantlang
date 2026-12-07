"""Render revision-ready forecasting figures from archived numerical tables."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from parallel_forecast import OUT


def save(fig, folder, name):
    fig.savefig(folder/(name+".pdf"), bbox_inches="tight")
    fig.savefig(folder/(name+".png"), dpi=180,bbox_inches="tight")
    plt.close(fig)


def draw(directory):
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42,
                         "font.size":9,"axes.labelsize":9})
    colors=["#0072B2","#D55E00","#009E73"]
    d=pd.read_csv(directory/"A1_metrics.csv").query("metric=='AUROC' and method in ['P1','P4','rank']")
    d=d.assign(pair=d.source+" → "+d.target)
    fig,ax=plt.subplots(figsize=(7.0,3.2),layout="constrained")
    for i,(name,label) in enumerate([("P1","Length + covariates"),("P4","Confidence + covariates"),("rank","Raw margin ranking")]):
        part=d[d.method.eq(name)]
        yy=np.arange(len(part))+(i-1)*.16
        ax.errorbar(part.estimate, yy, xerr=[part.estimate-part.ci_low,part.ci_high-part.estimate],
                    color=colors[i],fmt=["o","s","^"][i],ms=4,capsize=2,label=label)
    ax.set(yticks=np.arange(len(part)),yticklabels=part.pair,xlabel="AUROC on held-out questions")
    ax.invert_yaxis()
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.20),ncol=3,fontsize=8)
    save(fig,directory,"A1_discrimination")
    d=pd.read_csv(directory/"A4_reliability.csv")
    for scope in ["pooled","languages"]:
        langs=["pooled"] if scope=="pooled" else ["en","es","ko","vi","zh"]
        fig,axes=plt.subplots(len(langs),2,figsize=(6.9,2.9*len(langs)),layout="constrained",squeeze=False,
                              sharex=True,sharey=True)
        for j,(source,target) in enumerate([("Qwen NF4","Gemma NF4"),("Gemma NF4","Qwen NF4")]):
            for i,lang in enumerate(langs):
                ax=axes[i,j]
                ax.plot([0,1],[0,1],"--",color=".65",lw=1)
                for k,(name,label) in enumerate([("raw","Source probabilities"),("target_platt","Target calibrated")]):
                    rows=d[(d.language==lang)&(d.source==source)&(d.target==target)&(d.method==name)]
                    ax.plot(rows.mean_probability,rows.observed,color=colors[k],lw=.8)
                    ax.vlines(rows.mean_probability,rows.ci_low,rows.ci_high,color=colors[k],lw=.7)
                    ax.scatter(rows.mean_probability,rows.observed,s=np.minimum(58,8+np.sqrt(rows.n)*1.5),
                               marker=["o","s"][k],color=colors[k],label=label)
                ax.set(xlim=(-.03,1.03),ylim=(-.03,1.03),aspect="equal")
                ax.set_title(f"{source} → {target} · {lang}",fontsize=9)
                if j==0: ax.set_ylabel("Observed failure rate")
                if i==len(langs)-1: ax.set_xlabel("Mean predicted probability")
        axes[0,0].legend(fontsize=6,loc="upper left")
        save(fig,directory,"A4_reliability_"+scope)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=OUT)
    draw(parser.parse_args().source)
