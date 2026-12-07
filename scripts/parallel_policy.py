"""Evaluate retrospective audit selection and prospective-feature precision routing."""
import argparse
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import resource
import sys
import time

import numpy as np
import pandas as pd
from scipy.special import softmax, xlogy
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from quantlang import ROOT
from quantlang.io import load_json, atomic_json
from quantlang.metrics import SCORES
from quantlang.sprint import REPS, SEED
from handover_artifacts import verified_bundles, sha256
from research_sprint import PRIMARY, read_pairs

OUT = ROOT / "research/parallel_sprint/policy"
FOLDS = ROOT / "research/sprint_outputs/tables/question_folds.csv"
BUDGETS = [5, 10, 20, 30, 50]
ROUTE_FEATURES = ["nf_gap", "nf_entropy", "nf_max", "log_tokens"]


def add_features(pairs, assignments):
    data = pairs[["sample_id", "language", "subject", "input_tokens", "CW", "WC", "correct_fp16", "correct_quant"]].copy()
    for precision, prefix in [("fp16", "fp"), ("quant", "nf")]:
        z = pairs[[f"{c}_{precision}" for c in SCORES]].to_numpy(float)
        p = softmax(z, axis=1)
        sorted_z = np.sort(z, axis=1)
        data[prefix + "_gap"] = sorted_z[:, -1] - sorted_z[:, -2]
        data[prefix + "_entropy"] = -xlogy(p, p).sum(axis=1)
        data[prefix + "_max"] = p.max(axis=1)
    data["log_tokens"] = np.log(data.input_tokens)
    data["fold"] = data.sample_id.map(assignments)
    if data.fold.isna().any() or data.duplicated(["sample_id", "language"]).any():
        raise ValueError("Missing fold or duplicate question/language")
    data["tie"] = [hashlib.sha256(f"42|{i}|{lang}".encode()).hexdigest() for i, lang in zip(data.sample_id, data.language)]
    return data.reset_index(drop=True)


def crossfit(frame, numeric, categorical, target):
    features = numeric + categorical
    scores = np.empty(len(frame))
    for fold in sorted(frame.fold.unique()):
        test = frame.fold.eq(fold)
        train = ~test
        if set(frame.loc[train, "sample_id"]) & set(frame.loc[test, "sample_id"]):
            raise ValueError("Question leaks across training and ranking batches")
        preprocess = ColumnTransformer([
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ])
        model = make_pipeline(preprocess, LogisticRegression(C=1, max_iter=1000))
        # Accelerate can leave floating-point status flags set after finite BLAS calls.
        # Verify the fitted parameters and every probability explicitly.
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            model.fit(frame.loc[train, features], frame.loc[train, target])
            predicted = model.predict_proba(frame.loc[test, features])[:, 1]
        fitted = model.steps[-1][1]
        if (not np.isfinite(fitted.coef_).all() or not np.isfinite(fitted.intercept_).all()
                or not np.isfinite(predicted).all() or (predicted < 0).any() or (predicted > 1).any()):
            raise ValueError("Nonfinite fitted model or invalid held-out probability")
        scores[test] = predicted
    return scores


def rank_scores(data, task):
    routing = task == "routing"
    prefix = "nf" if routing else "fp"
    scores = pd.DataFrame({
        "random": data.tie, "length": data.log_tokens, "margin": -data[prefix + "_gap"],
        "entropy": data[prefix + "_entropy"],
    })
    if routing:
        for policy, cats in [("learned_global", []), ("learned_language", ["language"])]:
            good = crossfit(data, ROUTE_FEATURES, cats, "CW")
            harm = crossfit(data, ROUTE_FEATURES, cats, "WC")
            scores[policy] = good - harm
        scores["language_quota"] = scores.learned_global
        scores["oracle"] = data.CW - data.WC
    else:
        scores["learned"] = crossfit(data, ["fp_gap", "fp_entropy"], ["language", "subject"], "CW")
    return scores


def selections(data, scores, budgets):
    """Select capacity using scores only; ties and language remainders are deterministic."""
    selections = {}
    for policy in scores:
        ranking = data[["fold", "language", "tie"]].assign(score=scores[policy]).sort_values(
            ["fold", "score", "tie"], ascending=[True, False, True])
        for budget in budgets:
            mask = np.zeros(len(data), dtype=bool)
            for _, batch in ranking.groupby("fold"):
                k = len(batch) * budget // 100
                if policy == "language_quota":
                    counts = batch.language.value_counts().sort_index()
                    quota = (k * counts // len(batch)).astype(int)
                    remainder = (k * counts % len(batch)).sort_values(ascending=False, kind="stable")
                    quota.loc[remainder.index[:k - quota.sum()]] += 1
                    for lang, group in batch.groupby("language"):
                        mask[group.index[:quota[lang]]] = True
                else:
                    mask[batch.index[:k]] = True
            selections[policy, budget] = mask
    return selections


def ratio(a, b):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(b != 0, a / b, np.nan)


def summaries(data, scores, task, comparison, reps=REPS):
    masks = selections(data, scores, BUDGETS)
    policies = list(masks)
    ids, inverse = np.unique(data.sample_id, return_inverse=True)
    weights = np.ones((reps + 1, len(ids)), dtype=float)
    rng = np.random.default_rng(SEED)
    for i in range(reps):
        weights[i + 1] = np.bincount(rng.integers(len(ids), size=len(ids)), minlength=len(ids))
    selected = np.column_stack(list(masks.values())).astype(float)
    lang_counts = []
    languages = sorted(data.language.unique())
    for lang in languages:
        take = np.flatnonzero(data.language.eq(lang))
        cw = data.CW.to_numpy()[take, None]
        wc = data.WC.to_numpy()[take, None]
        sel = selected[take]
        matrix = np.column_stack([np.ones(len(take)), cw, wc, data.correct_quant.iloc[take], sel, sel*cw, sel*wc])
        lang_counts.append(np.einsum("ij,jk->ik", weights[:, inverse[take]], matrix, optimize=False))
    counts = np.stack(lang_counts, axis=0)
    counts = np.concatenate([counts.sum(axis=0, keepdims=True), counts], axis=0)
    n, events, reverse, base = [counts[:, :, i:i+1] for i in range(4)]
    used, found, harmed = np.split(counts[:, :, 4:], 3, axis=2)
    metrics = dict(selected=used, found=found, budget_fraction=ratio(used,n), recall=ratio(found,events),
                   precision=ratio(found,used), lift=ratio(ratio(found,used),ratio(events,n)))
    summaries = []
    deltas = []
    primary = {}
    routing = task == "routing"
    if routing:
        net = 100*ratio(found-harmed,n)
        accuracy = 100*ratio(base+found-harmed,n)
        fraction = 100*ratio(found-harmed,events-reverse)
        metrics.update(harmed=harmed, net_pp=net, accuracy_pct=accuracy,
                       remaining_gap_pp=100*ratio(events-reverse-found+harmed,n), gap_recovery_pct=fraction)
        primary["worst_accuracy_pct"] = accuracy[1:].min(axis=0)
        primary["disparity_pp"] = accuracy[1:].max(axis=0) - accuracy[1:].min(axis=0)
    else:
        primary["worst_recall"] = metrics["recall"][1:].min(axis=0)
    for j, (policy, budget) in enumerate(policies):
        for l, lang in enumerate(["all", *languages]):
            row = dict(comparison=comparison, task=task, policy=policy, budget=budget, language=lang,
                       N=int(n[l,0,0]), events=int(events[l,0,0]), event_prevalence=ratio(events[l,0,0],n[l,0,0]),
                       baseline_accuracy_pct=100*ratio(base[l,0,0],n[l,0,0]),
                       fp16_accuracy_pct=100*ratio(base[l,0,0]+events[l,0,0]-reverse[l,0,0],n[l,0,0]))
            for metric, all_draws in metrics.items():
                draws = all_draws[l,:,j]
                row[metric] = draws[0]
                if metric in ("selected","found","harmed"):
                    continue
                valid = draws[1:][np.isfinite(draws[1:])]
                ci = np.quantile(valid, [.025,.975]) if len(valid) else np.full(2, np.nan)
                if metric == "gap_recovery_pct":
                    lo, hi = np.quantile((events-reverse)[l,1:,0],[.025,.975])
                    if lo <= 0 <= hi:
                        ci[:] = np.nan
                row[metric+"_low"], row[metric+"_high"] = ci
            if l == 0:
                for metric, draws in primary.items():
                    row[metric] = draws[0,j]
                    row[metric+"_low"], row[metric+"_high"] = np.quantile(draws[1:,j],[.025,.975])
            summaries.append(row)
        comparisons = ["random","margin"] + (["learned_global"] if routing else [])
        for other in comparisons:
            if other == policy:
                continue
            k = policies.index((other,budget))
            displayed = ({"net_pp":metrics["net_pp"][0], **primary} if routing else
                         {"recall":metrics["recall"][0], **primary})
            for metric, draws in displayed.items():
                difference = draws[:,j] - draws[:,k]
                lo, hi = np.quantile(difference[1:],[.025,.975])
                deltas.append(dict(comparison=comparison, task=task, policy=policy, reference=other,
                                   budget=budget, metric=metric, estimate=difference[0], ci_low=lo, ci_high=hi))
    return pd.DataFrame(summaries), pd.DataFrame(deltas)


def plots(results, out):
    import matplotlib.pyplot as plt
    palette = ["#7b7b7b","#896400","#0072B2","#009E73","#D55E00","#A64D79","#626aa3","#222222"]
    for name, metric, ylabel in [("audit_all","recall","C→W failures discovered (%)"),
                                  ("routing","net_pp","Net accuracy gain (pp)")]:
        df = results.query("task == @name and language == 'all'")
        models = list(df.comparison.unique())
        fig, axes = plt.subplots(1,len(models),figsize=(4.1*len(models),3.4),layout="constrained",sharey=True)
        for model, ax in zip(models,axes):
            part = df[df.comparison.eq(model)]
            for (policy, group), color in zip(part.groupby("policy",sort=False),palette):
                y = group[metric] * (100 if metric=="recall" else 1)
                ax.plot(group.budget,y,marker="o",ms=3,label=policy.replace("_"," "),color=color,
                        ls="--" if policy in ("random","oracle") else "-")
                if policy in ("margin","learned","learned_global"):
                    ax.fill_between(group.budget, group[metric+"_low"] * (100 if name=="audit_all" else 1),
                                    group[metric+"_high"] * (100 if name=="audit_all" else 1), color=color,alpha=.09)
            ax.set(title=model, xlabel="Selection budget (%)",xticks=BUDGETS)
            ax.grid(alpha=.2)
        axes[0].set_ylabel(ylabel)
        fig.legend(*axes[0].get_legend_handles_labels(),
                   loc="outside lower center", ncol=4)
        fig.savefig(out/f"{name}.pdf",bbox_inches="tight")
        fig.savefig(out/f"{name}.png",dpi=220,bbox_inches="tight")
        plt.close(fig)
        df.to_csv(out/f"{name}_figure.csv",index=False)


def stamp():
    return datetime.now(timezone.utc).isoformat()


def main(out):
    out.mkdir(parents=True,exist_ok=True)
    started, wall, cpu = stamp(), time.perf_counter(), time.process_time()
    bundles = {(e["model_directory"],e["precision"]): a.to_pandas() for e,a in verified_bundles(ROOT)}
    splits = load_json(ROOT/"manifests/splits.json")
    assignments = pd.read_csv(FOLDS).set_index("sample_id").fold
    samples = {label:add_features(read_pairs(bundles,splits,model,split,quant,"original"),assignments)
               for label,model,split,quant in PRIMARY}
    del bundles
    times, tables, deltas, score_rows = [], [], [], []
    for task in ["audit_correct","audit_all","routing"]:
        start, task_wall, task_cpu = stamp(), time.perf_counter(), time.process_time()
        for model, raw in samples.items():
            if task == "routing" and model.endswith("FP4"):
                continue
            d = raw[raw.correct_fp16].reset_index(drop=True) if task=="audit_correct" else raw
            scores = rank_scores(d,task)
            summaries_df, changes = summaries(d,scores,task,model)
            tables.append(summaries_df)
            deltas.append(changes)
            score_rows.append(d[["sample_id","language","fold","CW","WC","correct_fp16","correct_quant"]]
                              .join(scores).assign(task=task,comparison=model))
        times.append(dict(task=task,start=start,end=stamp(),elapsed_s=time.perf_counter()-task_wall,
                          cpu_s=time.process_time()-task_cpu))
    results = pd.concat(tables,ignore_index=True)
    results.to_csv(out/"policy_results.csv",index=False)
    pd.concat(deltas,ignore_index=True).to_csv(out/"policy_contrasts.csv",index=False)
    pd.concat(score_rows,ignore_index=True).to_parquet(out/"heldout_scores.parquet",index=False)
    plots(results,out)
    atomic_json(out/"run.json",dict(start=started,end=stamp(),elapsed_s=time.perf_counter()-wall,
        cpu_s=time.process_time()-cpu,peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * (1 if sys.platform=="darwin" else 1024),tasks=times,bootstrap_reps=REPS,seed=SEED,
        fold_sha256=sha256(FOLDS),protocol_sha256=sha256(OUT/"PROTOCOL.md"),
        artifacts={p.name:sha256(p) for p in sorted(out.iterdir()) if p.suffix in (".csv",".parquet",".png",".pdf")}))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUT)
    main(parser.parse_args().output)
