import json
import hashlib
import math
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from . import ROOT, PROTOCOL
from .inference import prompt_path
from .io import atomic_json, atomic_parquet, digest, freeze_json, load_json, read_shards
from .metrics import paired_metrics
from .statistics import bootstrap_mean, cluster_summary, fixed_effects, holm, paired_bootstrap_p, paired_fe_slope_bootstrap, ratio_ci
from . import plots

MODEL = "Qwen/Qwen2.5-3B-Instruct"


def table(frame, stem):
    path = ROOT / "results/tables" / stem
    frame.to_csv(path.with_name(path.name+".csv"), index=False)
    path.with_name(path.name+".tex").write_text(frame.to_latex(index=False, float_format="%.6g",escape=True))


@lru_cache(maxsize=8)
def raw(model, precision):
    frame = read_shards(ROOT / "results/raw" / model.split("/")[-1] / precision)
    if not frame.empty and set(frame.protocol_version) != {PROTOCOL}:
        raise ValueError("Mixed protocol versions in raw results")
    return frame


def expected(model, split):
    frame = pd.read_parquet(prompt_path(model, "paraphrase" if split == "paraphrase" else split in ["context", "second_context"]))
    return frame[frame.sample_id.isin(load_json(ROOT / "manifests/splits.json")[split])]


def coverage(model, split, precision, require=False):
    prompts = expected(model, split)
    frame = raw(model, precision)
    keys = ["sample_id", "language", "condition", "template_id", "prompt_hash", "token_hash", "model_revision", "dataset_revision", "protocol_version"]
    check = prompts[keys].merge(frame[keys] if not frame.empty else pd.DataFrame(columns=keys),
                               on=keys, how="left", indicator=True, validate="one_to_one")
    missing = check[check._merge.eq("left_only")]
    result = {"model": model, "precision": precision, "split": split, "expected": len(prompts),
              "complete": len(prompts)-len(missing), "missing": len(missing)}
    if require and len(missing):
        raise RuntimeError(f"Incomplete experiment; refusing full-study analysis: {result}")
    return result


def pairs(model, split, quantizer, require=True):
    for precision in ["fp16", quantizer]:
        coverage(model, split, precision, require)
    prompts = expected(model, split)
    ref, quant = raw(model, "fp16"), raw(model, quantizer)
    keycols = ["sample_id", "language", "condition", "template_id", "prompt_hash"]
    ref = ref.merge(prompts[keycols], on=keycols, validate="one_to_one")
    quant = quant.merge(prompts[keycols], on=keycols, validate="one_to_one")
    result = paired_metrics(ref, quant)
    if require and len(result) != len(prompts):
        raise ValueError("Paired metrics incomplete")
    return result


def summarize(frame):
    rows, tests, transitions = [], [], []
    metrics = ["input_tokens", "correct_fp16", "correct_quant", "accuracy_drop_pp", "D", "jsd", "centered_drift", "flip", "CC", "CW", "WC", "WW"]
    for lang, part in frame.groupby("language"):
        for metric in metrics:
            rows.append({"language": lang, "metric": metric, **cluster_summary(part, metric)})
        b, c = int(part.CW.sum()), int(part.WC.sum())
        tests.append({"language": lang, "test": "exact_McNemar", "CW": b, "WC": c,
                      "p_raw": stats.binomtest(b, b+c, .5).pvalue if b+c else 1.,
                      "family": "within_language_accuracy"})
        failure = ratio_ci(part.CW, part.correct_fp16)
        recovery = ratio_ci(part.WC, ~part.correct_fp16)
        transitions.append({"language": lang, "N": len(part), "FP16_correct": int(part.correct_fp16.sum()),
                            "FP16_wrong": int((~part.correct_fp16).sum()),
                            "conditional_failure": failure[0], "failure_ci_low": failure[1], "failure_ci_high": failure[2],
                            "conditional_recovery": recovery[0], "recovery_ci_low": recovery[1], "recovery_ci_high": recovery[2],
                            "token_mean": part.input_tokens.mean(), "token_median": part.input_tokens.median(),
                            "token_q25": part.input_tokens.quantile(.25), "token_q75": part.input_tokens.quantile(.75)})
    return pd.DataFrame(rows), holm(pd.DataFrame(tests)), pd.DataFrame(transitions)


def english_contrasts(frame):
    rows, correlations, matched = [], [], []
    en = frame[frame.language.eq("en")].set_index("sample_id")
    points = []
    for lang, group in frame[~frame.language.eq("en")].groupby("language"):
        part = group.set_index("sample_id").join(en[["input_tokens", "jsd", "D", "accuracy_drop_pp", "centered_drift", "margin", "subject"]], rsuffix="_en")
        part["ratio"] = part.input_tokens/part.input_tokens_en
        part["log_length_difference"] = np.log(part.ratio)
        for metric in ["jsd", "D", "accuracy_drop_pp", "centered_drift"]:
            values = part[metric]-part[metric+"_en"]
            mean, ci, _ = bootstrap_mean(values)
            rows.append({"language": lang, "metric": metric, "estimate": mean[0],
                         "ci_low": ci[0,0], "ci_high": ci[1,0], "N_ids": len(values),
                         "p_raw": paired_bootstrap_p(values), "family": "vs_English_"+metric})
            for kind, function in [("spearman", stats.spearmanr), ("pearson", stats.pearsonr)]:
                coef, p = function(part.ratio, values)
                rng = np.random.default_rng(42)
                samples = []
                x, y = part.ratio.to_numpy(), values.to_numpy()
                for _ in range(2000):
                    idx = rng.integers(0, len(part), len(part))
                    if np.std(x[idx]) and np.std(y[idx]):
                        samples.append(function(x[idx], y[idx]).statistic)
                low, high = np.quantile(samples, [.025,.975]) if samples else (np.nan,np.nan)
                correlations.append({"language": lang, "metric": metric, "correlation": kind,
                                     "coefficient": coef, "ci_low": low, "ci_high": high,
                                     "p_raw_descriptive": p, "N_ids": len(part)})
            near = part[part.ratio.between(.9,1.1)]
            values_near = near[metric]-near[metric+"_en"]
            record = {"language": lang, "metric": metric, "N_matched": len(near), "N_total": len(part),
                      "support_status": "sparse_descriptive_only" if len(near)<30 else "descriptive",
                      "matched_margin_mean": near.margin.mean(), "all_margin_mean": part.margin.mean(),
                      "matched_token_mean": near.input_tokens.mean(), "all_token_mean": part.input_tokens.mean()}
            if len(near):
                mean_near, ci_near, _ = bootstrap_mean(values_near)
                record.update(estimate=mean_near[0],ci_low=ci_near[0,0],ci_high=ci_near[1,0])
            matched.append(record)
        part["excess_jsd"] = part.jsd-part.jsd_en
        part["excess_D"] = part.D-part.D_en
        points.append(part.reset_index()[["sample_id","language","subject","input_tokens","input_tokens_en","ratio","log_length_difference","excess_jsd","excess_D"]])
    # Pooled correlation remains descriptive; bootstrap IDs jointly, never rows.
    pooled = pd.concat(points, ignore_index=True)
    for outcome in ["excess_jsd", "excess_D"]:
        pivotx = pooled.pivot(index="sample_id",columns="language",values="ratio").to_numpy()
        pivoty = pooled.pivot(index="sample_id",columns="language",values=outcome).to_numpy()
        for kind, function in [("spearman",stats.spearmanr),("pearson",stats.pearsonr)]:
            rng = np.random.default_rng(42)
            estimate = function(pivotx.ravel(),pivoty.ravel()).statistic
            samples = []
            for _ in range(2000):
                idx = rng.integers(0,len(pivotx),len(pivotx))
                samples.append(function(pivotx[idx].ravel(),pivoty[idx].ravel()).statistic)
            low, high = np.quantile(samples,[.025,.975])
            correlations.append({"language":"pooled_non_English", "metric":outcome,"correlation":kind,
                                 "coefficient":estimate,"ci_low":low,"ci_high":high,"N_ids":len(pivotx),
                                 "pooling_caveat":"Between-language composition; descriptive, not within-language causal effect"})
    return holm(pd.DataFrame(rows)), pd.DataFrame(correlations), pd.DataFrame(matched), pooled


def margin_analysis(frame):
    edges = [-np.inf,-2,-1,-.5,0,.5,1,2,np.inf]
    work = frame.copy()
    work["bin_index"] = pd.cut(work.margin, edges, labels=False, include_lowest=True)
    rows = []
    for (lang, b), part in work.groupby(["language", "bin_index"], observed=True):
        flip = cluster_summary(part,"flip")
        failure = ratio_ci(part.CW,part.correct_fp16)
        drift = cluster_summary(part,"centered_drift")
        rows.append({"language":lang,"bin_index":int(b),"left":edges[int(b)],"right":edges[int(b)+1],
                     "N":len(part),"flip_rate":flip["estimate"],"flip_ci_low":flip["ci_low"],"flip_ci_high":flip["ci_high"],
                     "FP16_correct":int(part.correct_fp16.sum()),"failure":failure[0],"failure_ci_low":failure[1],"failure_ci_high":failure[2],
                     "drift":drift["estimate"],"drift_ci_low":drift["ci_low"],"drift_ci_high":drift["ci_high"]})
    return pd.DataFrame(rows)


def pilot_report(model=MODEL):
    frame = pairs(model,"pilot","nf4")
    atomic_parquet(ROOT / "results/processed/pilot-pairs.parquet",frame)
    summary, tests, transitions = summarize(frame)
    table(summary,"pilot-summary")
    table(tests,"pilot-mcnemar")
    table(transitions,"pilot-transitions-and-lengths")
    regressions, fits = fixed_effects(frame)
    table(regressions,"pilot-feasibility-regressions")
    plots.originals(frame,summary,regressions,"pilot")
    n_main=len(load_json(ROOT/"manifests/splits.json")["main"])
    runtimes={}
    for precision in ["fp16","nf4"]:
        r=raw(model,precision)
        r=r[r.split_at_execution.eq("pilot")]
        runtimes[precision]={"N":len(r),"forward_seconds":float(r.batch_runtime_seconds.sum()),
                              "prompts_per_second_forward":float(len(r)/r.batch_runtime_seconds.sum()),
                              "peak_allocated_bytes":int(r.peak_allocated_bytes.max()),
                              "peak_reserved_bytes":int(r.peak_reserved_bytes.max()),
                              "estimated_main_forward_minutes":float(n_main*5*r.runtime_seconds_per_prompt_amortized.mean()/60)}
    variability=[]
    for lang, part in frame.groupby("language"):
        for outcome in ["accuracy_drop_pp","D","jsd"]:
            variability.append({"language":lang,"outcome":outcome,"pilot_N_ids":len(part),
                                "pilot_SD_paired":float(part[outcome].std()),
                                "approx_80pct_MDE_main_mean":float((stats.norm.ppf(.975)+stats.norm.ppf(.8))*part[outcome].std()/np.sqrt(n_main)),
                                "interpretation":"Normal approximation for paired language-specific mean, not a context contrast or equivalence bound"})
    table(pd.DataFrame(variability),"pilot-detectable-mean-effects")
    length_effect=regressions[(regressions.term.eq("log_tokens")) & regressions.specification.eq("D")].copy()
    length_effect["approx_main_80pct_MDE_per_doubling"]=(stats.norm.ppf(.975)+stats.norm.ppf(.8))*length_effect.se_cluster*np.sqrt(100/n_main)*np.log(2)
    table(length_effect,"pilot-detectable-length-slopes")
    report={"status":"complete", "N_ids":frame.sample_id.nunique(),"N_pairs":len(frame),
            "runtime":runtimes,"length_summary":frame.groupby("language").input_tokens.describe().to_dict(),
            "note":"Pilot held out from main. Feasibility and approximate power; no significance-based settings or stopping."}
    atomic_json(ROOT/"results/processed/pilot-report.json",report)
    (ROOT/"results/pilot_report.md").write_text("# Measured pilot\n\n"+transitions.to_markdown(index=False)+"\n\n"+
        summary[summary.metric.isin(["correct_fp16","correct_quant","accuracy_drop_pp","jsd","D"])].to_markdown(index=False)+
        "\n\nRuntime and memory (actual forward measurements; IO/model loading additional):\n\n```json\n"+json.dumps(runtimes,indent=2)+"\n```\n\nPilot results are not main-study evidence.\n")
    print(json.dumps(report,indent=2),flush=True)


def freeze_main(model=MODEL):
    pilot=load_json(ROOT/"results/processed/pilot-report.json")
    if pilot["status"]!="complete":
        raise RuntimeError("Complete pilot report required")
    access=load_json(ROOT/"manifests/access.json")
    if not prompt_path(model,True).exists():
        raise RuntimeError("Context text calibration must be frozen before main")
    for p in ["fp16","nf4"]:
        if load_json(ROOT/f"manifests/smoke-{model.split('/')[-1]}-{p}.json")["status"]!="passed_single_item_path":
            raise RuntimeError("Smoke incomplete")
    conf={"protocol_version":PROTOCOL,"seed":42,"model":model,
          "model_revision":access["models"][model]["revision"],"dataset_revision":access["dataset"]["revision"],
          "split_hash":digest(load_json(ROOT/"manifests/splits.json")),"batch_size":1,
          "precision":["fp16","nf4"],"validation_quantizer":"fp4","double_quant":False,"compute_dtype":"float16",
          "attention":"sdpa","use_cache":False,"candidate_scoring":"single_token_A_B_C_D_no_leading_space",
          "context_targets":[32,64,128],"context_families":3,"context_languages":["en","ko","vi"],
          "context_text_hash":digest(load_json(ROOT/f"manifests/context-texts-{model.split('/')[-1]}.json")),
          "bootstrap_replicates":2000,"bootstrap_seed":42,
          "primary_outcome":"jsd","secondary_signed_outcomes":["D","accuracy_drop_pp"],
          "robustness_outcome":"centered_drift",
          "FE_specifications":{"A":"ID + language","B":"A + log(tokens)","C":"A + signed FP16 margin","D":"A + log(tokens) + signed FP16 margin"},
          "main_tests":["NF4 FE-D JSD length coefficient","NF4 context+128 minus original JSD averaged over 3 languages and 3 families","paraphrase long minus short JSD (pending human review)"],
          "holm_policy":"Primary NF4 family size 3, pending human-review test represented by p=1, no inference for pending test. FP4 slope validation separate family. Language-vs-English family four contrasts per outcome/quantizer.",
          "secondary_tests":"D, accuracy and centered drift; descriptive CIs; exact McNemar with Holm within language family",
          "margin_bin_edges":["-inf",-2,-1,-.5,0,.5,1,2,"inf"],
          "matching_ratio":[.9,1.1],"paraphrase_status":"draft creation and human approval pending; en/ko only",
          "second_family_status":"Gemma 4B/1B inaccessible HTTP401; Qwen FP4 substitute robustness, not cross-family evidence",
          "stopping":"complete manifest, never outcome/significance based; interrupted runs remain incomplete"}
    freeze_json(ROOT/"configs/main.frozen.json",conf)
    (ROOT/"configs/main.yaml").write_text(__import__("yaml").safe_dump(conf,sort_keys=False,allow_unicode=True))
    print("Main protocol frozen:",digest(conf),flush=True)


def analyze_originals(model,split,quantizer):
    frame=pairs(model,split,quantizer)
    stem=f"{split}-{model.split('/')[-1]}-{quantizer}"
    atomic_parquet(ROOT/f"results/processed/{stem}-pairs.parquet",frame)
    summary, tests, transitions=summarize(frame)
    regressions,fits=fixed_effects(frame)
    contrasts,correlations,matched,points=english_contrasts(frame)
    bins=margin_analysis(frame)
    for data,name in [(summary,"summary"),(tests,"mcnemar"),(transitions,"transitions"),
                      (regressions,"regressions"),(fits,"regression-fit"),(contrasts,"english-contrasts"),
                      (correlations,"correlations"),(matched,"length-matched"),(bins,"margin-bins"),(points,"length-ratio-points")]:
        table(data,stem+"-"+name)
    plots.originals(frame,summary,regressions,stem)
    plots.margin_bins(bins,stem)
    qc=ROOT/"manifests/duplicate-option-audit-v2.json"
    if split in ["main","second"] and qc.exists():
        flagged=set(load_json(qc)["flagged_ids"])
        filtered=frame[~frame.sample_id.isin(flagged)]
        clean_reg,clean_fit=fixed_effects(filtered)
        clean_reg["analysis_status"]="secondary post-freeze outcome-blind text QC; frozen primary retained"
        table(clean_reg,stem+"-duplicate-option-sensitivity")
        clean_summary,_,_=summarize(filtered)
        table(clean_summary,stem+"-duplicate-option-sensitivity-summary")
    return frame


def analyze_context(model,quantizer="nf4",split="context"):
    frame=pairs(model,split,quantizer)
    stem=f"context-{model.split('/')[-1]}-{quantizer}"
    atomic_parquet(ROOT/f"results/processed/{stem}-pairs.parquet",frame)
    frame["dose"]=frame.condition.map({"original":0,"context_32":32,"context_64":64,"context_128":128})
    base=frame[frame.dose.eq(0)].set_index(["sample_id","language"])
    rows=[]
    conditions=frame.groupby(["language","dose"])
    for (lang,dose),part in conditions:
        actual=part.input_tokens.to_numpy()-part.set_index(["sample_id","language"]).index.map(base.input_tokens).to_numpy()
        for metric in ["jsd","D","centered_drift","accuracy_drop_pp","correct_fp16","correct_quant"]:
            rows.append({"language":lang,"dose":dose,"metric":metric,
                         "actual_added_mean":float(actual.mean()),**cluster_summary(part,metric)})
    summary=pd.DataFrame(rows)
    contrasts=[]
    for (lang,dose,template),part in frame[frame.dose.gt(0)].groupby(["language","dose","template_id"]):
        p=part.set_index(["sample_id","language"])
        for metric in ["jsd","D","centered_drift","accuracy_drop_pp"]:
            delta=p[metric]-base[metric].reindex(p.index)
            z=pd.DataFrame({"sample_id":p.index.get_level_values(0),"delta":delta.to_numpy()})
            contrasts.append({"language":lang,"dose":dose,"template_id":template,"metric":metric,
                              **cluster_summary(z,"delta"),"p_raw":paired_bootstrap_p(delta),
                              "family":"context_secondary_"+metric})
    contrast=pd.DataFrame(contrasts)
    # Primary effect first averages families and languages within each question ID.
    longest=frame[frame.dose.eq(128)].set_index(["sample_id","language"])
    primary=[]
    for metric in ["jsd","D","centered_drift","accuracy_drop_pp"]:
        z=longest.reset_index()[["sample_id","language",metric]].copy()
        z["delta"]=longest[metric].to_numpy()-base[metric].reindex(longest.index).to_numpy()
        values=z.groupby("sample_id").delta.mean()
        primary.append({"metric":metric,**cluster_summary(z,"delta"),"p_raw":paired_bootstrap_p(values),
                        "contrast":"longest_minus_original; mean families and en/ko/vi within ID"})
    table(summary,stem+"-summary")
    table(contrast,stem+"-template-contrasts")
    table(pd.DataFrame(primary),stem+"-primary-contrast")
    slopes=[]
    for (sid,lang),original in base.iterrows():
        for template in ["0","1","2"]:
            subset=frame[frame.sample_id.eq(sid)&frame.language.eq(lang)&(frame.template_id.eq(template)|frame.dose.eq(0))].sort_values("dose")
            x=subset.input_tokens.to_numpy(dtype=float)-original.input_tokens
            for metric in ["jsd","D","centered_drift","accuracy_drop_pp"]:
                slope=float(np.polyfit(x,subset[metric].to_numpy(dtype=float),1)[0])*100
                slopes.append({"sample_id":sid,"language":lang,"template_id":template,"metric":metric,"slope_per_100_actual_added_tokens":slope})
    trend=[]
    slopeframe=pd.DataFrame(slopes)
    for (lang,metric),part in slopeframe.groupby(["language","metric"]):
        trend.append({"language":lang,"metric":metric,**cluster_summary(part,"slope_per_100_actual_added_tokens"),
                      "units":"mean within-ID/template linear outcome slope per 100 actual added tokens; secondary descriptive"})
    table(pd.DataFrame(trend),stem+"-secondary-dose-trend")
    plots.context(summary,contrast,stem)
    return frame


def analyze_paraphrase(model,quantizer="nf4"):
    from .interventions import validate_frozen_paraphrase
    approval = validate_frozen_paraphrase(model)
    frame=pairs(model,"paraphrase",quantizer)
    stem=f"paraphrase-{model.split('/')[-1]}-{quantizer}"
    atomic_parquet(ROOT/f"results/processed/{stem}-pairs.parquet",frame)
    contrasts = paraphrase_contrasts(frame)
    primary = contrasts[contrasts.language.eq("pooled") & contrasts.contrast.eq("long_minus_short")].copy()
    primary["p_raw"] = [paired_bootstrap_p(
        paraphrase_delta(frame, "paraphrase_long", "paraphrase_short", metric).groupby("sample_id").delta.mean())
        for metric in primary.metric]
    primary["analysis_role"] = np.where(primary.metric.eq("jsd"),
        "declared JSD contrast; revised exploratory protocol; final human review" if approval.get('revision') else
        "declared JSD contrast; exploratory AI-reviewed amendment" if approval.get("review_type")=="ai_cross_review" else "declared JSD contrast",
        "secondary signed degradation / drift contrast")
    table(primary,stem+"-primary-contrast")
    table(contrasts,stem+"-all-contrasts")
    rows=[]
    for (language,condition), part in frame.groupby(["language","condition"]):
        for metric in ["input_tokens","correct_fp16","correct_quant","jsd","D","centered_drift","accuracy_drop_pp","flip"]:
            rows.append({"language":language,"condition":condition,"metric":metric,**cluster_summary(part,metric)})
    summary=pd.DataFrame(rows)
    table(summary,stem+"-summary")
    lengths=frame.pivot(index=["sample_id","language"],columns="condition",values="input_tokens").reset_index()
    lengths["long_minus_short_tokens"]=lengths.paraphrase_long-lengths.paraphrase_short
    lengths["strict_short_original_long"]=(lengths.paraphrase_short<lengths.original)&(lengths.original<lengths.paraphrase_long)
    table(lengths,stem+"-actual-length-ordering")
    length_summary=lengths.groupby("language").agg(N_ids=("sample_id","size"),
        mean_long_minus_short_tokens=("long_minus_short_tokens","mean"),
        min_long_minus_short_tokens=("long_minus_short_tokens","min"),
        max_long_minus_short_tokens=("long_minus_short_tokens","max"),
        strict_order_fraction=("strict_short_original_long","mean"))
    length_summary["long_greater_short_fraction"]=lengths.assign(ordered=lengths.long_minus_short_tokens.gt(0)).groupby("language").ordered.mean()
    table(length_summary.reset_index(),stem+"-length-order-summary")
    plots.paraphrase(summary,contrasts,stem)
    atomic_json(ROOT/f"results/processed/{stem}-analysis-provenance.json", {
        "review_type":approval.get("review_type","human"),"human_validated":approval.get("human_validated",True),
        "evidence_class":approval.get("evidence_class","human-reviewed intervention"),
        "N_ids":int(frame.sample_id.nunique()),"N_language_pairs":len(frame)//3,
        "review_evidence_sha256":approval.get("review_evidence_sha256"),
        "approval_manifest_sha256":hashlib.sha256((ROOT/'manifests/paraphrase-approved.json').read_bytes()).hexdigest(),
        "source_corrections_sha256":approval.get('source_corrections_sha256'),
        "human_review_receipt_sha256":approval.get('human_review_receipt_sha256'),
        "revision_policy_sha256":approval.get('revision_policy_sha256'),
        "artifact_sha256":{f"results/tables/{stem}-{suffix}.csv":hashlib.sha256((ROOT/f"results/tables/{stem}-{suffix}.csv").read_bytes()).hexdigest()
                           for suffix in ["primary-contrast","all-contrasts","summary","actual-length-ordering","length-order-summary"]},
        "bootstrap":"2000 question-ID clusters, seed42; equal en/ko mean per ID for pooled contrasts",
        "secondary_contrasts":"language-specific long-short; long-original and short-original; descriptive95% CIs, no extra confirmatory tests"})
    return frame


def paraphrase_delta(frame,first,second,metric):
    key=["sample_id","language"]
    if frame.duplicated(key+["condition"]).any():
        raise ValueError("Duplicate paraphrase condition")
    a=frame[frame.condition.eq(first)].set_index(key).sort_index()
    b=frame[frame.condition.eq(second)].set_index(key).sort_index()
    if a.empty or not a.index.equals(b.index):
        raise ValueError("Paraphrase conditions must have identical ID/language pairs")
    return (a[metric]-b[metric]).rename("delta").reset_index()


def paraphrase_contrasts(frame):
    """Fixed long-short and original contrasts on complete paired en/ko IDs."""
    expected_conditions={"original","paraphrase_short","paraphrase_long"}
    if set(frame.condition)!=expected_conditions:
        raise ValueError("Paraphrase analysis requires all three conditions")
    blocks=frame.groupby(["sample_id","condition"]).language.agg(lambda values: tuple(sorted(values)))
    if not all(languages==("en","ko") for languages in blocks):
        raise ValueError("Paraphrase analysis requires complete paired en/ko IDs")
    rows=[]
    for first,second,label in [("paraphrase_long","paraphrase_short","long_minus_short"),
                              ("paraphrase_long","original","long_minus_original"),
                              ("paraphrase_short","original","short_minus_original")]:
        for metric in ["jsd","D","centered_drift","accuracy_drop_pp"]:
            delta=paraphrase_delta(frame,first,second,metric)
            for language,part in [("pooled",delta),*list(delta.groupby("language"))]:
                rows.append({"language":language,"contrast":label,"metric":metric,**cluster_summary(part,"delta"),
                             "inference":"marginal paired ID-bootstrap CI; original/language contrasts descriptive"})
    return pd.DataFrame(rows)


def classify_paraphrase_test(approval):
    if approval.get("revision"):
        return ("paraphrase_exploratory",
                "complete; revised exploratory experiment; explicit human review; protocol amended after earlier outcomes")
    if approval.get("review_type") == "ai_cross_review":
        return "paraphrase_exploratory", "complete; exploratory AI-reviewed amendment"
    return "primary_NF4", "complete"


def confirmatory(model=MODEL):
    name=model.split("/")[-1]
    original_split="main" if model==MODEL else "second"
    family="primary_NF4" if model==MODEL else "second_model_NF4_validation"
    rows=[]
    for quant in ["nf4","fp4"]:
        path=ROOT/f"results/tables/{original_split}-{name}-{quant}-regressions.csv"
        if path.exists():
            r=pd.read_csv(path)
            r=r[r.outcome.eq("jsd")&r.specification.eq("D")&r.term.eq("log_tokens")].iloc[0]
            rows.append({"test":quant+"_length_slope","family":family if quant=="nf4" else "FP4_validation", "p_raw":r.p_raw,"effect":r.effect_per_doubling,"ci_low":r.doubling_ci_low,"ci_high":r.doubling_ci_high,"status":"complete"})
    context=ROOT/f"results/tables/context-{name}-nf4-primary-contrast.csv"
    if context.exists():
        r=pd.read_csv(context).query("metric == 'jsd'").iloc[0]
        rows.append({"test":"nf4_context_longest_original","family":family,"p_raw":r.p_raw,"effect":r.estimate,"ci_low":r.ci_low,"ci_high":r.ci_high,"status":"complete"})
    paraphrase=ROOT/f"results/tables/paraphrase-{name}-nf4-primary-contrast.csv"
    if paraphrase.exists():
        from .interventions import validate_frozen_paraphrase
        approval=validate_frozen_paraphrase(model)
        for precision in ["fp16","nf4"]:
            coverage(model,"paraphrase",precision,require=True)
        provenance=load_json(ROOT/f"results/processed/paraphrase-{name}-nf4-analysis-provenance.json")
        if provenance.get("review_evidence_sha256")!=approval.get("review_evidence_sha256"):
            raise ValueError("Paraphrase test provenance differs from frozen review")
        if approval.get('revision'):
            if (provenance.get('approval_manifest_sha256')!=hashlib.sha256((ROOT/'manifests/paraphrase-approved.json').read_bytes()).hexdigest()
                    or any(provenance.get(field)!=approval.get(field) for field in
                           ['source_corrections_sha256','human_review_receipt_sha256','revision_policy_sha256'])):
                raise ValueError('Paraphrase analysis differs from final human-reviewed source corrections')
        relative=f"results/tables/paraphrase-{name}-nf4-primary-contrast.csv"
        if provenance.get("artifact_sha256",{}).get(relative)!=hashlib.sha256(paraphrase.read_bytes()).hexdigest():
            raise ValueError("Paraphrase test table differs from measured analysis provenance")
        r=pd.read_csv(paraphrase).query("metric == 'jsd'").iloc[0]
        if r.N_ids!=len({d["sample_id"] for d in approval["decisions"]}):
            raise ValueError("Paraphrase test sample differs from reviewed IDs")
        para_family, status = classify_paraphrase_test(approval)
        rows.append({"test":"paraphrase_long_short","family":para_family,"p_raw":r.p_raw,
                     "effect":r.estimate,"ci_low":r.ci_low,"ci_high":r.ci_high,"status":status})
    tests = ["nf4_length_slope", "nf4_context_longest_original"]
    if model == MODEL:
        tests.append("paraphrase_long_short")
    for test in tests:
        if not any(row["test"] == test and row["family"] == family for row in rows):
            reserved = any(row["test"] == test for row in rows)
            rows.append({"test": test + ("_reserved" if reserved else ""), "family": family,
                         "p_raw": np.nan, "status": "unobserved frozen slot; p=1 for multiplicity only"})
    tests = pd.DataFrame(rows)
    tests["p_for_holm"] = tests.p_raw.fillna(1.).mask(tests.family.eq("paraphrase_exploratory"))
    corrected = holm(tests.assign(p_raw=tests.p_for_holm)).assign(p_raw=tests.p_raw)
    corrected.loc[corrected.p_raw.isna(), "p_holm"] = np.nan
    table(corrected, "confirmatory-tests-separated" if model==MODEL else f"confirmatory-tests-separated-{name}")
    return corrected


def compare_quantizers(model=MODEL):
    name=model.split("/")[-1]
    files=[ROOT/f"results/tables/main-{name}-{q}-summary.csv" for q in ["nf4","fp4"]]
    if not all(p.exists() for p in files):
        return
    summary=pd.concat([pd.read_csv(p).assign(quantizer=q) for p,q in zip(files,["nf4","fp4"])],ignore_index=True)
    table(summary,"quantizer-comparison")
    plots.quantizers(summary,"quantizer-comparison")
    frames=[pd.read_parquet(ROOT/f"results/processed/main-{name}-{q}-pairs.parquet") for q in ["nf4","fp4"]]
    metrics=["jsd","D","centered_drift","accuracy_drop_pp"]
    aligned=[f.set_index(["sample_id","language"])[metrics].sort_index() for f in frames]
    if not aligned[0].index.equals(aligned[1].index):
        raise ValueError("Quantizer comparison requires exactly paired ID/language blocks")
    differences=(aligned[1]-aligned[0]).reset_index()
    contrasts=[]
    for language,part in differences.groupby("language"):
        for metric in metrics:
            contrasts.append({"language":language,"metric":metric,**cluster_summary(part,metric),
                              "contrast":"FP4 minus NF4 sensitivity; shared FP16 reference",
                              "status":"secondary descriptive paired quantizer comparison"})
    table(pd.DataFrame(contrasts),"quantizer-paired-contrasts")
    points,ci,samples,N=paired_fe_slope_bootstrap(frames)
    low,high=np.quantile(samples[:,1]-samples[:,0],[.025,.975])
    table(pd.DataFrame([{"contrast":"FP4 minus NF4 adjusted JSD length slope per doubling",
                         "estimate":points[1]-points[0],"ci_low":low,"ci_high":high,"N_ids":N,
                         "status":"secondary descriptive joint-ID bootstrap"}]),"quantizer-paired-length-slope-difference")


def audit(model=MODEL):
    rows=[]
    splits=["pilot","main","context"] if model==MODEL else ["second","second_context"]
    if model==MODEL and prompt_path(model,"paraphrase").exists():
        from .interventions import validate_frozen_paraphrase
        validate_frozen_paraphrase(model)
        splits.append("paraphrase")
    for split in splits:
        for precision in ["fp16","nf4"]+(["fp4"] if split=="main" else []):
            if prompt_path(model,"paraphrase" if split=="paraphrase" else split in ["context","second_context"]).exists():
                rows.append(coverage(model,split,precision))
    atomic_json(ROOT/("results/completeness.json" if model==MODEL else f"results/completeness-{model.split('/')[-1]}.json"),rows)
    table(pd.DataFrame(rows),"completeness" if model==MODEL else "completeness-"+model.split("/")[-1])
    print(pd.DataFrame(rows).to_string(index=False),flush=True)
    return rows


def dispatch(args):
    if args.stage=="pilot-report":
        pilot_report(args.model)
    elif args.stage=="freeze":
        freeze_main(args.model)
    elif args.stage=="analyze":
        if args.scope in ["main","all"]:
            analyze_originals(args.model,"second" if args.split=="second" else "main",args.precision if args.precision!="fp16" else "nf4")
        if args.scope in ["context","all"]:
            analyze_context(args.model,split="second_context" if args.split=="second_context" else "context")
        if args.scope=="paraphrase":
            analyze_paraphrase(args.model)
        if args.scope=="pilot":
            pilot_report(args.model)
        confirmatory(args.model)
        if args.scope in ['main','all']:
            compare_quantizers(args.model)
    elif args.stage=="audit":
        audit(args.model)
    elif args.stage=="paper":
        from .paper import write_paper
        write_paper(args.model)
