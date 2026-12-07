"""Final CPU-only readout using archived original-order scores and held-out predictions."""
import argparse
import hashlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from extension_analysis import paired
from parallel_policy import selections, BUDGETS
from research_sprint import PRIMARY
from parallel_forecast import FILES
from quantlang import ROOT
from quantlang.consistency import prepare, interval
from quantlang.sprint_forecast import score_draws

OUT = ROOT / "research/course_final"
POLICY = ROOT / "research/parallel_sprint/policy"
EXTERNAL = ROOT / "research/extension/belebele"
LANG = {"en":"English","ko":"Korean","vi":"Vietnamese","zh":"Chinese","es":"Spanish"}
METHODS = {"random":"Random","length":"Token length","margin":"Raw margin",
           "entropy":"Entropy","learned":"Learned"}
KEY = ["sample_id","language"]
REPS = 2000


def transition(frame):
    changed = frame.pred_fp.ne(frame.pred_q)
    rc, qc = frame.eligible, frame.pred_q.eq(frame.answer)
    return pd.DataFrame({"any_change":changed, "harmful":rc & ~qc,
                         "beneficial":~rc & qc, "other_change":changed & ~rc & ~qc})


def scores_from_archive():
    policy = pd.read_parquet(POLICY / "heldout_scores.parquet")
    for label, *_ in PRIMARY:
        f = pd.read_parquet(ROOT / f"results/processed/{FILES[label]}-pairs.parquet")
        f = f[[*KEY,"answer_fp16","prediction_fp16","prediction_quant","input_tokens",
               *[f"score_{x}_fp16" for x in "abcd"]]].rename(columns={
            "answer_fp16":"answer","prediction_fp16":"pred_fp","prediction_quant":"pred_q",
            **{f"score_{x}_fp16":f"z_{x}" for x in "abcd"}})
        f = prepare(f.assign(cluster=f.sample_id))
        for task in ("audit_correct","audit_all"):
            p = policy.query("comparison == @label and task == @task")
            rows = f[f.eligible] if task=="audit_correct" else f
            out = rows.merge(p[KEY+["learned","fold","CW"]],on=KEY,validate="one_to_one")
            if len(out)!=len(rows) or not out.fail.eq(out.CW).all():
                raise ValueError("Held-out predictions do not match measured Global-MMLU rows")
            yield "Global-MMLU", label, task, out
    for name,label in [("qwen7b","Qwen 7B NF4"),("gemma4b","Gemma 4B NF4")]:
        f, _ = paired(EXTERNAL / "raw",name)
        f = f[f.split.eq("external")]
        f = prepare(f.assign(cluster=f.passage_group))
        p = pd.read_csv(EXTERNAL / name / "forecast/predictions.csv").rename(columns={"source_P4":"learned"})
        out = f.merge(p[KEY+["learned","fold","CW","correct","negative_gap","passage_group"]],
                      on=KEY,validate="one_to_one",suffixes=("","_forecast"))
        if (len(out)!=len(f) or len(p)!=len(f) or not out.eligible.eq(out.correct).all() or
                not out.fail.eq(out.CW).all() or not out.top_gap.eq(-out.negative_gap).all() or
                not out.cluster.eq(out.passage_group_forecast).all()):
            raise ValueError("Frozen predictions do not match measured Belebele rows")
        yield "Belebele", label, "audit_all", out
        yield "Belebele", label, "audit_correct", out[out.eligible].reset_index(drop=True)


def multiplicities(frame):
    clusters, ix = np.unique(frame.cluster,return_inverse=True)
    n = len(clusters)
    rng = np.random.default_rng(42)
    return ix, np.vstack([np.ones(n,dtype=np.int32),
                         rng.multinomial(n,np.full(n,1/n),size=REPS).astype(np.int32)])


def ranking(frame):
    return pd.DataFrame({"length":frame.log_tokens,"margin":-frame.top_gap,"entropy":frame.entropy,
                         "learned":frame.learned})


def metrics(frame, label, ix, weights):
    outputs, draws = [], {}
    labels = {lang:frame.language.eq(lang).to_numpy() for lang in LANG}
    labels["Pooled"] = np.ones(len(frame),dtype=bool)
    for method, risk in ranking(frame).items():
        if not np.isfinite(risk).all():
            raise ValueError(f"Invalid {method} scores")
        for group, mask in labels.items():
            rank = risk[mask].rank(pct=True).to_numpy()
            y = label[mask]
            stats = score_draws(y,rank,ix[mask],weights)[:,:2]
            if y.sum()==0:
                stats[:] = np.nan
            draws[method,group] = stats
        stats = np.stack([draws[method,lang] for lang in LANG])
        draws[method,"Macro"] = np.mean(stats,axis=0)
    for method in [*ranking(frame).columns, "learned_minus_margin"]:
        for group in [*labels,"Macro"]:
            y = label[labels.get(group,labels["Pooled"])]
            stats = (draws["learned",group]-draws["margin",group] if method=="learned_minus_margin"
                     else draws[method,group])
            prevalence = (np.mean([label[labels[lang]].mean() for lang in LANG])
                          if group=="Macro" else y.mean())
            for index, metric in enumerate(["AUROC","AUPRC"]):
                s = stats[:,index]
                valid = int(np.isfinite(s[1:]).sum())
                bounds = interval(s) if valid else dict(estimate=s[0],ci_low=np.nan,ci_high=np.nan)
                outputs.append(dict(language=group,method=method,metric=metric,
                                    rows=len(y),events=y.sum(),prevalence=prevalence,valid_draws=valid,**bounds))
    return outputs


def screening(frame, ix, weights):
    frame = frame.copy()
    frame["tie"] = [hashlib.sha256(f"42|{q}|{l}".encode()).hexdigest()
                    for q,l in zip(frame.sample_id,frame.language,strict=True)]
    ranks = ranking(frame).drop(columns="entropy").assign(random=frame.tie)
    selected = selections(frame,ranks,BUDGETS)
    y = frame.fail.to_numpy()
    eligible = (weights*np.bincount(ix,weights=y,minlength=weights.shape[1])).sum(axis=1)
    result = []
    for (method,budget), mask in selected.items():
        found = (weights*np.bincount(ix,weights=y & mask,minlength=weights.shape[1])).sum(axis=1)
        result.append(dict(policy=method,budget=budget,budget_fraction=mask.mean(),N=len(frame),
                           events=int(y.sum()),found=int(found[0]),selected=int(mask.sum()),
                           **{"recall"+("" if k=="estimate" else "_"+k.removeprefix("ci_")):v
                              for k,v in interval(found/eligible).items()}))
    return result


def figures(metrics_table, screen_table, path):
    colors = dict(zip(METHODS,["#777777","#D55E00","#0072B2","#CC79A7","#009E73"]))
    features = list(METHODS)[1:]
    m = metrics_table.query("endpoint == 'any_change' and language == 'Pooled' and method in @features").copy()
    m.to_csv(path/"figure_discrimination.csv",index=False)
    models = m.model.unique()
    fig, axes = plt.subplots(1,2,figsize=(10,4),sharey=True,layout="constrained")
    for ax, metric in zip(axes,["AUROC","AUPRC"]):
        for i,method in enumerate(features):
            sub = m.query("metric == @metric and method == @method").set_index("model").loc[models]
            ax.errorbar(sub.estimate,np.arange(len(models))+(i-1.5)*.17,fmt="o",ms=4,capsize=2,
                        xerr=[sub.estimate-sub.ci_low,sub.ci_high-sub.estimate],
                        label=METHODS[method],color=colors[method])
        ax.set(xlabel=metric,yticks=range(len(models)),yticklabels=models,xlim=(0,1))
        ax.grid(axis="x",alpha=.22)
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncol=4,frameon=False)
    export(fig,path/"figure_discrimination")
    screen_table.to_csv(path/"figure_screening.csv",index=False)
    fig,axes = plt.subplots(2,len(models),figsize=(13,5.2),sharex=True,sharey=True,layout="constrained")
    for j,model in enumerate(models):
        for i,task in enumerate(["audit_correct","audit_all"]):
            ax = axes[i,j]
            for method in ["random","length","margin","learned"]:
                sub = screen_table.query("model == @model and population == @task and policy == @method").sort_values("budget")
                ax.plot(sub.budget_fraction*100,sub.recall*100,"o-",ms=3,color=colors[method],label=METHODS[method])
                ax.fill_between(sub.budget_fraction*100,sub.recall_low*100,sub.recall_high*100,
                                color=colors[method],alpha=.09,lw=0)
            if i==0:
                ax.set_title(model)
            if i==1:
                ax.set_xlabel("Inspected (%)")
    axes[0,0].set_ylabel("Failure recall (%)\nReference-correct pool")
    axes[1,0].set_ylabel("Failure recall (%)\nAll-input pool")
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="outside lower center",ncol=4,frameon=False)
    export(fig,path/"figure_screening")


def export(fig,path):
    for ext in [".pdf",".png"]:
        fig.savefig(path.with_suffix(ext),dpi=210)
    plt.close(fig)


def main(path):
    path.mkdir(parents=True,exist_ok=True)
    results, events, audit = [],[],[]
    local = pd.read_csv(POLICY/"policy_results.csv")
    for dataset,model,task,f in scores_from_archive():
        ix, weight = multiplicities(f)
        endpoint = "any_change" if task=="audit_all" else "harmful_given_reference_correct"
        transitions = transition(f)
        results.extend(dict(dataset=dataset,model=model,endpoint=endpoint,**r)
                       for r in metrics(f,transitions["any_change" if task=="audit_all" else "harmful"].to_numpy(int),
                                        ix,weight))
        if task=="audit_all":
            for language, group in [("Pooled",f),*f.groupby("language")]:
                sub = transition(group)
                sx,sw = multiplicities(group)
                total = (sw*np.bincount(sx)).sum(axis=1)
                for event,y in sub.items():
                    n = (sw*np.bincount(sx,weights=y,minlength=sw.shape[1])).sum(axis=1)
                    events.append(dict(dataset=dataset,model=model,language=language,event=event,
                                       rows=len(y),events=int(y.sum()),**interval(n/total)))
        if dataset=="Global-MMLU":
            sub = local.query("comparison == @model and task == @task and language == 'all' and policy in ['random','length','margin','learned']")
            rows = sub[["policy","budget","budget_fraction","N","events","found","selected","recall","recall_low","recall_high"]].to_dict("records")
        else:
            rows = screening(f,ix,weight)
        audit.extend(dict(dataset=dataset,model=model,population=task,**r) for r in rows)
    m, e, a = map(pd.DataFrame,[results,events,audit])
    m.to_csv(path/"forecast_metrics.csv",index=False)
    e.to_csv(path/"transitions.csv",index=False)
    a.to_csv(path/"screening.csv",index=False)
    figures(m,a,path)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output",type=Path,default=OUT)
    main(cli.parse_args().output)
