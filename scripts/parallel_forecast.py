"""Offline grouped ablation, unseen-language tests and independent calibration."""
import argparse
import hashlib
import json
import platform
import resource
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from quantlang import ROOT
from quantlang.sprint import decision_features
from quantlang.sprint_forecast import METRICS, score_draws

OUT = ROOT / "research/parallel_sprint/forecast"
FOLDS = ROOT / "research/sprint_outputs/tables/question_folds.csv"
FILES = {
    "Qwen NF4": "main-Qwen2.5-3B-Instruct-nf4",
    "Qwen FP4": "main-Qwen2.5-3B-Instruct-fp4",
    "Gemma NF4": "second-gemma-3-1b-it-nf4",
}
NUMERIC = {
    "P0": [], "P1": ["log_tokens"], "P2": ["top_gap"], "P3": ["entropy"],
    "P4": ["top_gap", "entropy"], "P5": ["top_gap", "entropy", "log_tokens"],
}
KEYS = ["sample_id", "language", "fold", "CW"]
REPS = 500


def load_frames():
    folds = pd.read_csv(FOLDS).set_index("sample_id", verify_integrity=True).fold
    frames = {}
    for name, stem in FILES.items():
        path = ROOT / f"results/processed/{stem}-pairs.parquet"
        f = decision_features(pd.read_parquet(path))
        if f.duplicated(["sample_id", "language"]).any() or not f.condition.eq("original").all():
            raise ValueError("Expected unique original-prompt pairs")
        f = f.loc[f.correct_fp16, ["sample_id", "language", "subject", "CW", *NUMERIC["P5"]]].copy()
        f["fold"] = f.sample_id.map(folds)
        if f.isna().any().any():
            raise ValueError("Missing features or question folds")
        frames[name] = f.sort_values(["sample_id", "language"])
    return frames


def fit_model(train, name, aware=True):
    cats = ["language", "subject"] if aware else ["subject"]
    prep = ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore"), cats),
        ("numeric", StandardScaler(), NUMERIC[name]),
    ])
    model = make_pipeline(prep, LogisticRegression(C=1, max_iter=1000, solver="lbfgs"))
    model.fit(train, train.CW)
    return model


def disjoint(*frames):
    ids = [set(f.sample_id) for f in frames]
    if any(a & b for i, a in enumerate(ids) for b in ids[i+1:]):
        raise ValueError("Question IDs shared across train, calibration or test")


def ablate(train_source, target, leave_language=False):
    result = []
    for fold, evaluated in target.groupby("fold"):
        other = train_source[train_source.fold.ne(fold)]
        groups = evaluated.groupby("language") if leave_language else [("all", evaluated)]
        for lang, test in groups:
            train = other[other.language.ne(lang)] if leave_language else other
            disjoint(train, test)
            rows = test[KEYS].copy()
            rows["rank"] = 1 / (1 + test.top_gap)
            for aware in ([False, True] if leave_language else [True]):
                for label in (["P1", "P2", "P4"] if leave_language else NUMERIC):
                    name = ("aware_" if aware else "blind_") + label if leave_language else label
                    rows[name] = fit_model(train, label, aware).predict_proba(test)[:, 1]
            result.append(rows)
    return pd.concat(result, ignore_index=True)


def probability_logits(p):
    return logit(np.clip(p, 1e-12, 1 - 1e-12))


def platt(cal, test, raw="raw"):
    y = cal.CW.to_numpy()
    if not len(cal):
        raise ValueError("Empty calibration fold")
    if np.unique(y).size < 2:
        return np.full(len(test), (y.sum() + .5) / (len(y) + 1))
    model = LogisticRegression(C=100, max_iter=1000)
    model.fit(probability_logits(cal[raw].to_numpy())[:, None], y)
    return model.predict_proba(probability_logits(test[raw].to_numpy())[:, None])[:, 1]


def small_ids(part):
    return sorted(part.sample_id.unique(), key=lambda s: hashlib.sha256(s.encode()).digest())[:50]


def calibrate(frames, source, target):
    s, t = frames[source], frames[target]
    results = []
    for fold, test in t.groupby("fold"):
        calibration_fold = (int(fold) + 1) % 5
        train = s[~s.fold.isin([calibration_fold, fold])]
        fitted = fit_model(train, "P4")

        def score(frame):
            out = frame[KEYS].copy()
            out["raw"] = fitted.predict_proba(frame)[:, 1]
            return out

        scored = score(test)
        checkpoint_cal = {}
        for name in set(["Qwen NF4", "Gemma NF4", source, target]):
            part = frames[name][frames[name].fold.eq(calibration_fold)]
            disjoint(train, part, test)
            checkpoint_cal[name] = score(part)
        target_cal = checkpoint_cal[target]
        global_cal = pd.concat([checkpoint_cal[n] for n in ["Qwen NF4", "Gemma NF4"]])
        subset = target_cal[target_cal.sample_id.isin(small_ids(target_cal))]
        for label, cal in [("source_platt", checkpoint_cal[source]), ("target_platt", target_cal),
                           ("small_target_50", subset), ("pooled_nf4", global_cal)]:
            scored[label] = platt(cal, scored)
            scored[label + "_cal_ids"] = cal.sample_id.nunique()
        for language, rows in scored.groupby("language"):
            selected = target_cal[target_cal.language.eq(language)]
            scored.loc[rows.index, "language_platt"] = platt(selected, rows)
            scored.loc[rows.index, "language_platt_cal_ids"] = selected.sample_id.nunique()
        results.append(scored)
    return pd.concat(results, ignore_index=True)


def calibration_diagnostic(y, p, clusters):
    """Joint slope/intercept, with per-question contributions for paired sandwich intervals."""
    ids = clusters.max() + 1
    x = np.column_stack([np.ones(len(p)), probability_logits(p)])
    missing = (np.full(2, np.nan), np.full((ids, 2), np.nan))
    if np.unique(y).size < 2 or np.linalg.matrix_rank(x) < 2:
        return missing
    a, b = x[y == 0, 1], x[y == 1, 1]
    if max(a) <= min(b) or max(b) <= min(a):
        return missing

    def loss(beta):
        z = x[:, 1] * beta[1] + beta[0]
        return np.logaddexp(0, z).sum() - np.dot(y, z), np.einsum("ni,n->i", x, expit(z) - y)

    fit = minimize(loss, [0., 1.], jac=True, method="BFGS", options={"gtol": 1e-8})
    if np.max(np.abs(fit.jac)) > 1e-4:
        return missing
    mu = expit(fit.x[0] + x[:, 1] * fit.x[1])
    information = np.einsum("ni,nj,n->ij", x, x, mu * (1 - mu))
    if np.linalg.cond(information) > 1e12:
        return missing
    influences = np.zeros((ids, 2))
    np.add.at(influences, clusters, (y - mu)[:, None] * x)
    return fit.x, np.einsum("ni,ij->nj", influences, np.linalg.inv(information))


def ece_and_bins(y, p, ids, weights):
    bins = np.minimum((p * 10).astype(int), 9)
    n = weights.shape[1]
    totals = np.zeros((n, 10), dtype=int)
    events = np.zeros_like(totals)
    prob = np.zeros_like(totals, dtype=float)
    np.add.at(totals, (ids, bins), 1)
    np.add.at(events, (ids, bins), y)
    np.add.at(prob, (ids, bins), p)
    counts, cases, sums = (np.einsum("rg,gb->rb", weights, a) for a in (totals, events, prob))
    ece = np.abs(cases - sums).sum(axis=1) / counts.sum(axis=1)
    rows = []
    for b in range(10):
        if counts[0, b]:
            ok = counts[1:, b] > 0
            freq = cases[1:, b][ok] / counts[1:, b][ok]
            rows.append(dict(bin=b, n=counts[0,b], events=cases[0,b],
                             mean_probability=sums[0,b]/counts[0,b], observed=cases[0,b]/counts[0,b],
                             ci_low=np.quantile(freq,.025), ci_high=np.quantile(freq,.975)))
    return ece, rows


def evaluate(scored, experiments, contrasts, reliability=False):
    y = scored.CW.to_numpy()
    _, ids = np.unique(scored.sample_id, return_inverse=True)
    n = ids.max() + 1
    rng = np.random.default_rng(42)
    weights = np.ones((REPS + 1, n), np.int32)
    for i in range(1, len(weights)):
        weights[i] = np.bincount(rng.integers(0,n,n), minlength=n)
    stats, delta, bins = [], [], []
    draws, sandwich = {}, {}
    meta = dict(n_ids=n, n_rows=len(y), events=y.sum(), prevalence=y.mean())

    def percentiles(arrays, name):
        return [dict(**meta, method=name, metric=key, estimate=d[0], ci_low=np.nanquantile(d[1:], .025),
                     ci_high=np.nanquantile(d[1:], .975)) for key, d in arrays.items()]

    def joint(beta, infl, name):
        se = np.sqrt((infl**2).sum(axis=0) * n/(n-1))
        return [dict(**meta, method=name, metric=label, estimate=beta[j],
                     ci_low=beta[j]-1.96*se[j], ci_high=beta[j]+1.96*se[j])
                for j,label in enumerate(["cal_intercept","cal_slope"])]

    for method in experiments:
        p = scored[method].to_numpy()
        arr = score_draws(y,p,ids,weights)
        keys = METRICS[:2] if method == "rank" else METRICS
        draws[method] = dict(zip(keys,arr.T))
        if method != "rank":
            ece, records = ece_and_bins(y,p,ids,weights)
            draws[method]["ECE"] = ece
            if reliability:
                bins.extend(dict(method=method, **r) for r in records)
            beta,infl = calibration_diagnostic(y,p,ids)
            sandwich[method] = beta,infl
            stats.extend(joint(beta,infl,method))
        stats.extend(percentiles(draws[method],method))
    for a,b in contrasts:
        label = a+" minus "+b
        delta.extend(percentiles({key:draws[a][key]-draws[b][key] for key in draws[a] if key in draws[b]},label))
        if a in sandwich and b in sandwich:
            beta, infl = sandwich[a]
            beta2, infl2 = sandwich[b]
            delta.extend(joint(beta-beta2,infl-infl2,label))
    return stats, delta, bins


def run(experiment, output):
    output.mkdir(parents=True, exist_ok=True)
    start = datetime.now(timezone.utc)
    wall, cpu = time.perf_counter(), time.process_time()
    frames = load_frames()
    pairs = [(n,n) for n in FILES] + [("Qwen NF4","Gemma NF4"),("Gemma NF4","Qwen NF4")]
    if experiment == "A3":
        pairs = [(n,n) for n in ["Qwen NF4","Gemma NF4"]]
    if experiment == "A4":
        pairs = [pair for pair in pairs if "Qwen FP4" not in pair]
    totals = {"metrics": [], "contrasts": [], "reliability": []}
    predictions = []
    for source,target in pairs:
        if experiment == "A4":
            scored = calibrate(frames,source,target)
            models = ["raw", "source_platt", "target_platt", "small_target_50", "pooled_nf4", "language_platt"]
            comparisons = [(m,"raw") for m in models[1:]] + [("language_platt","target_platt"),("target_platt","source_platt")]
        else:
            scored = ablate(frames[source],frames[target], experiment=="A3")
            models = [k for k in scored if k not in KEYS]
            comparisons = ([("P4","P2"),("P5","P4"),("P4","P1"),("P3","P2"),("P4","rank")]
                           if experiment == "A1" else [(a+"_P4",a+"_"+b) for a in ("aware","blind") for b in ("P1","P2")]
                           + [("aware_P4","blind_P4"),("aware_P4","rank"),("blind_P4","rank")])
        groups = [("pooled",scored)]
        if experiment != "A1":
            groups += list(scored.groupby("language"))
        for lang,part in groups:
            results = evaluate(part, models, comparisons, experiment=="A4")
            for key, records in zip(totals, results):
                totals[key].extend(dict(source=source,target=target,language=lang,**r) for r in records)
        predictions.append(scored.assign(source=source,target=target))
    for key,records in totals.items():
        if records:
            pd.DataFrame(records).to_csv(output/f"{experiment}_{key}.csv",index=False)
    pd.concat(predictions,ignore_index=True).to_parquet(output/f"{experiment}_predictions.parquet",index=False)
    elapsed = time.perf_counter()-wall
    usage = resource.getrusage(resource.RUSAGE_SELF)
    meta = dict(experiment=experiment,start=start.isoformat(),end=datetime.now(timezone.utc).isoformat(),
                runtime_seconds=elapsed,cpu_seconds=time.process_time()-cpu,
                peak_process_rss_mib=usage.ru_maxrss/(1024**2 if platform.system()=="Darwin" else 1024),
                machine=platform.machine(), gpu_hours=0, bytes=sum(p.stat().st_size for p in output.glob(experiment+"_*") if p.suffix != ".json"),
                sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [
                    Path(__file__).resolve(), FOLDS, OUT/"PROTOCOL.md",
                    *(ROOT/f"results/processed/{stem}-pairs.parquet" for stem in FILES.values())]})
    (output/f"{experiment}_run.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(experiment,elapsed,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment",choices=["A1","A3","A4"])
    parser.add_argument("--output",type=Path,default=OUT)
    args=parser.parse_args()
    run(args.experiment,args.output)
