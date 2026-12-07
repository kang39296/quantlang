"""Build the sprint's publication tables and manuscript from verified CSVs."""
import argparse
from pathlib import Path

import pandas as pd

from quantlang import ROOT
from quantlang.io import load_json
from handover_artifacts import sha256

LANG = {"en": "English", "ko": "Korean", "vi": "Vietnamese", "zh": "Chinese", "es": "Spanish"}
MODELS = ["Qwen NF4", "Qwen FP4", "Gemma NF4"]
TESTS = {
    "nf4_length_slope": "Adjusted length per doubling",
    "fp4_length_slope": "Adjusted length per doubling",
    "nf4_context_longest_original": "Context +128 vs. original",
    "paraphrase_long_short": "Long vs. short rewrite",
}
FIGURES = [
    ("fig1-framework", "Original hypothesis and decision-fragility framework. Dashed arrows represent hypotheses. Solid paths in the right panel describe how the recorded logit gaps and score changes determine the final decision."),
    ("fig2-margin-flips", "Prediction flip rates and conditional correct-to-wrong rates across shared FP16 top-two margin bins. Points are offset within bins for legibility. Bars show marginal 95% question-ID bootstrap intervals."),
    ("fig3-perturbation-accuracy", "Left panel shows model × language means and marginal 95% intervals for centered RMS and accuracy penalty. Right panel shows paired RMS differences vs. English for same-question rows in the same FP16 top-gap bin. The dashed line is the prespecified +0.25 RMS gate."),
    ("fig4-forecasting", "Paired held-out gains and 95% question-ID bootstrap intervals. The first three rows evaluate within-checkpoint models. Arrows indicate source-to-target transfer. The dashed lines show the decision thresholds for AUROC and log loss."),
    ("fig5-context-doses", "Changes from original prompts at the three nominal doses, plotted against mean actual input-token additions. Points average languages and templates within each question. Bars show marginal paired 95% intervals."),
]


def table(rows):
    return pd.DataFrame(rows).to_markdown(index=False, disable_numparse=True)


def ci(row, digits=3, scale=1):
    return f"{scale * row.estimate:.{digits}f} [{scale * row.ci_low:.{digits}f}, {scale * row.ci_high:.{digits}f}]"


def fetch_scores(data, extra_column, metrics):
    rows = []
    for (source, target, label), subset in data.groupby(["source", "target", extra_column], sort=False):
        part = subset.set_index("metric")
        row = dict(Evaluation=target if source == target else f"{source} → {target}")
        row[extra_column.capitalize()] = label
        if extra_column == "model":
            row["FP16-correct rows"] = int(part.N_rows.iloc[0])
            row["C→W events (%)"] = f"{int(part.events.iloc[0])} ({part.prevalence.iloc[0]:.1%})"
        row.update({metric: ci(part.loc[metric], 4) for metric in metrics})
        rows.append(row)
    return rows


def overview(read):
    sensitivity = read("sensitivity")
    baseline = read("baseline")
    multilang, confidence, drift = [], [], []
    for model in MODELS:
        for lang, name in LANG.items():
            r = sensitivity.query("comparison == @model and language == @lang").set_index("metric")
            b = baseline.query("comparison == @model and language == @lang").set_index("metric")
            multilang.append({
                "Comparison": model, "Language": name, "IDs": int(r.loc["jsd", "N_ids"]),
                "FP16 → 4-bit accuracy (%)": f"{100*r.loc['correct_fp16','estimate']:.2f} → {100*r.loc['correct_quant','estimate']:.2f}",
                "Penalty (pp)": ci(r.loc["accuracy_drop_pp"], 2), "JSD (nats)": ci(r.loc["jsd"], 4),
                "C→W / FP16 correct (%)": ci(r.loc["cw_given_correct"], 1, 100),
                "W→C / FP16 wrong (%)": ci(r.loc["wc_given_wrong"], 1, 100),
            })
            if model != "Qwen FP4":
                confidence.append({
                    "Checkpoint": model.split()[0], "Language": name, "IDs": int(b.loc["top_gap", "N_ids"]),
                    **{label: f"{x['median']:.{digits}f} [{x.p10:.{digits}f}, {x.p90:.{digits}f}]"
                       for metric, label, digits in [("top_gap", "Top-two gap", 2), ("margin", "Gold gap", 2),
                                                      ("entropy", "Entropy (nats)", 4),
                                                      ("max_probability", "Max. probability", 4),
                                                      ("input_tokens", "Input tokens", 0)]
                       for x in [b.loc[metric]]},
                })
            drift.append({
                "Comparison": model, "Language": name,
                "RMS": ci(r.loc["centered_drift"], 2), "L2": ci(r.loc["drift_l2"], 2),
                "L∞": ci(r.loc["drift_linf"], 2), "Δ gold centered": ci(r.loc["gold_centered_change"], 2),
                "Δ gold vs. FP16 distractor": ci(r.loc["gold_pair_change"], 2),
                "Δ gold margin": ci(r.loc["gold_margin_change"], 2),
                "Δ FP16 winner vs. runner-up": ci(r.loc["top_pair_change"], 2),
            })
    return table(multilang), table(confidence), table(drift)


def margins(read):
    data = read("margin_strata")
    sections = []
    for model in MODELS:
        rows = []
        present = data[data.comparison.eq(model)]
        for label in present.gap_bin.unique():
            for metric, outcome in [("flip", "Flip"), ("cw_given_correct", "C→W")]:
                subset = present.query("gap_bin == @label and metric == @metric").set_index("language")
                rows.append({"FP16 gap": label, "Outcome": outcome,
                             **{name: f"{ci(subset.loc[lang], 1, 100)} · n={int(subset.loc[lang, 'N_ids'])}"
                                for lang, name in LANG.items()}})
        sections.append(f"### {model}\n\n{table(rows)}")
    return "\n\n".join(sections)


def same_support(read):
    data = read("language_contrasts").query("cohort == 'full' and support == 'same_bin'")
    rows = []
    for (comparison, lang), values in data.groupby(["comparison", "language"], sort=False):
        r = values.set_index("metric")
        drift = r.loc["centered_drift"]
        cw = r.loc["cw_given_both_correct"]
        rows.append({
            "Comparison": comparison, "Language": LANG[lang], "Same-bin IDs (%)": f"{int(drift.N_ids)} ({drift.N_ids/drift.N_aligned:.1%})",
            "RMS difference": ci(drift, 2), "RMS Holm p": f"{drift.p_holm:.3f}",
            "Both-correct IDs": int(cw.N_ids), "C→W difference (pp)": ci(cw, 2, 100),
            "Gold direction difference": ci(r.loc["gold_direction"], 3),
        })
    return table(rows)


def context(read):
    data = read("context_contrasts")
    rows = []
    for (model, dose), values in data.query("contrast == 'original' and language == 'all' and template_id == 'all'").groupby(
        ["comparison", "dose"], sort=False
    ):
        r = values.set_index("metric")
        length = r.loc["actual_tokens"]
        rows.append({
            "Comparison": model, "Target": f"+{dose}", "IDs": int(length.N_ids),
            "Mean actual [min, max]": f"{length.estimate:.1f} [{int(length.actual_min)}, {int(length.actual_max)}]",
            "ΔJSD (nats)": ci(r.loc["jsd"], 4), "ΔPenalty (pp)": ci(r.loc["accuracy_drop_pp"], 2),
            "ΔCentered RMS": ci(r.loc["centered_drift"], 2), "ΔGold log-loss penalty (nats)": ci(r.loc["D"], 3)
        })
    heterogeneity = []
    source = data.query("contrast == 'original' and dose == 128 and metric == 'jsd'").copy()
    for model in ["Qwen NF4", "Gemma NF4"]:
        r = source.query("comparison == @model")
        for row in r[(r.language.eq("all")) ^ (r.template_id.eq("all"))].itertuples():
            group = LANG[row.language] if row.language != "all" else f"Template {row.template_id}"
            heterogeneity.append({"Checkpoint": model, "Subgroup": group, "ΔJSD (nats)": ci(row, 4)})
    return table(rows), table(heterogeneity)


def precision(read):
    data = read("precision").dropna(subset=["N_ids"])
    bounds = read("equivalence").query("contained").groupby(["comparison", "test"]).bound.min()
    projections = read("projected_ids").pivot(index=["comparison", "test"], columns="target_halfwidth", values="projected_ids")
    rows, sizes = [], []
    for row in data.itertuples():
        key = (row.comparison, row.test)
        gate = f"±{bounds.loc[key]:.3f}" if key in bounds else "None tested"
        rows.append({
            "Comparison": row.comparison, "Contrast": TESTS[row.test], "IDs": int(row.N_ids),
            "JSD (nats) and 95% CI": ci(row, 4),
            "Raw p": f"{row.p_raw:.3f}",
            "Frozen-family Holm p": f"{row.p_holm:.3f}" if pd.notna(row.p_holm) else "Exploratory",
            "90% CI": f"[{row.ci90_low:.4f}, {row.ci90_high:.4f}]",
            "Smallest tested containing bound": gate,
        })
        sizes.append({
            "Comparison": row.comparison, "Contrast": TESTS[row.test], "Observed IDs": int(row.N_ids),
            **{f"±{w:.3f} nats": f"{int(projections.loc[key, w]):,}" for w in [.005, .010, .020]},
        })
    return table(rows), table(sizes)


def render_results(read):
    sensitivity, baseline, drift = overview(read)
    context_table, heterogeneity = context(read)
    precision_table, sample_sizes = precision(read)
    metrics = ["AUROC", "AUPRC", "Brier", "log_loss"]
    models = table(fetch_scores(read("forecast_metrics"), "model", metrics))
    gains = table(fetch_scores(read("forecast_contrasts"), "contrast", metrics))
    return f"""# QuantLang final results

All bracketed intervals are marginal 95% intervals unless labeled otherwise. Resampling clusters are question IDs. Positive accuracy penalty indicates lower accuracy under quantization. JSD applies to softmax probabilities renormalized over A–D. The scope and decision thresholds were fixed in the [sprint plan](SPRINT_PLAN.md).

## Table 1. Multilingual weight-quantization sensitivity

C→W and W→C use the FP16-correct and FP16-wrong denominators, respectively. The overall penalty combines both transitions over all IDs. Intervals for both accuracy levels, unconditional transitions and paired English contrasts are in the source tables. [Sensitivity CSV](sprint_outputs/tables/sensitivity.csv) · [Paired contrasts](sprint_outputs/tables/language_contrasts.csv)

{sensitivity}

## Table 2. FP16 margins and confidence

Cells show median [10th, 90th percentile]. Gap units are logits. The gold gap compares the gold score to the highest score among incorrect candidates and can be negative. Qwen uses the same FP16 baseline for NF4 and FP4. The source includes means and intervals. [Baseline CSV](sprint_outputs/tables/baseline.csv)

{baseline}

## Table 3. Shared-margin strata and flips

Cells show percentage [95% CI] and contributing IDs. Flip uses all items in each shared FP16 top-two gap bin. C→W uses only the FP16-correct items in each bin. Lower endpoints are inclusive. Small cells can produce wide or discrete bootstrap intervals. [Strata CSV](sprint_outputs/tables/margin_strata.csv)

{margins(read)}

## Table 4A. Paired numerical perturbations

Centered magnitude and relative change are measured in four-candidate logit units. Gold centered change subtracts the mean of the four quantized-minus-FP16 logit changes. Δ gold margin lets the strongest incorrect candidate change under quantization. Pairwise changes hold the baseline candidate pair fixed. [Sensitivity CSV](sprint_outputs/tables/sensitivity.csv) · [All six fixed A–D pair changes](sprint_outputs/tables/fixed_pair_changes.csv)

{drift}

## Table 4B. Language contrasts on same-question, same-margin-bin support

Differences subtract English within question ID. C→W uses the subset where both FP16 answers were correct. Gold direction is the signed gold–FP16-distractor change divided by √2 times centered L2, with zero direction assigned at zero drift. Holm adjustment covers the four language contrasts within each comparison and metric. Unrestricted contrasts, their direction metrics and the 500-ID Qwen sensitivity are in the source. [Paired contrasts CSV](sprint_outputs/tables/language_contrasts.csv)

{same_support(read)}

## Table 5A. Grouped held-out forecasting

Models M0–M3 share identical folds and targets within each evaluation. M0 uses language and subject. M1 adds log input tokens to M0. M2 adds FP16 top-two margin and four-candidate entropy to M0. M3 adds length to M2. AUPRC is average precision. Transfer retrains on the source after excluding every held-out target question ID. [Metrics CSV](sprint_outputs/tables/forecast_metrics.csv) · [Fold assignments](sprint_outputs/tables/question_folds.csv) · [Held-out predictions](sprint_outputs/tables/forecast_predictions.csv)

{models}

## Table 5B. Paired changes in predictive performance

Differences subtract the latter model. Positive AUROC/AUPRC and negative Brier/log-loss differences favor the former model. Intervals resample question IDs with fixed out-of-fold predictions. [Paired performance CSV](sprint_outputs/tables/forecast_contrasts.csv)

{gains}

## Table 6A. Context-extension dose–response

Effects subtract original-prompt quantization outcomes and average languages and templates within question ID. Actual additions are nonpadding tokens. Qwen averages 300 IDs and Gemma 100. [Full dose, adjacent-dose and subgroup data](sprint_outputs/tables/context_contrasts.csv) · [Slopes per 100 actual tokens](sprint_outputs/tables/context_trends.csv)

{context_table}

## Table 6B. Longest context by language and template

Language rows average templates and template rows average languages. These are descriptive cuts of the same paired data. [All language × template cells](sprint_outputs/tables/context_contrasts.csv) · [Matched 100-ID comparison](sprint_outputs/tables/paired_context.csv)

{heterogeneity}

## Table 7A. Original length evidence and practical-bound sensitivity

Frozen adjusted associations are per doubling of input tokens, conditional on question, language and FP16 gold margin. The context and rewrite contrasts are prompt interventions with their own effect scales. The Qwen NF4 adjustment retains the unexecuted original rewriting slot with multiplicity input p=1. The revised human-reviewed contrast has an exploratory raw p-value. The 90% CI sensitivity checks ±0.005, ±0.010, ±0.020, ±0.050 and ±0.100 nats. None is adopted as a smallest effect of scientific interest. [Verified estimates and family inputs](sprint_outputs/tables/precision.csv) · [Bound grid](sprint_outputs/tables/equivalence.csv) · [Paired slope differences](sprint_outputs/tables/paired_length_slopes.csv) · [Duplicate-option sensitivity](sprint_outputs/tables/length_robustness.csv)

{precision_table}

## Table 7B. Planning precision by independent question ID

Projected total IDs use observed marginal 95% CI half-width times the inverse square-root scaling expected under the same sampling, dependence and design. Values are approximate planning scenarios. Observational designs may have different within-ID length variation on a larger corpus. [Precision projections CSV](sprint_outputs/tables/projected_ids.csv)

{sample_sizes}

## Figures and numerical sources

""" + "\n\n".join(
        f"**Figure {i}.** {caption}\n\n![Figure {i}](sprint_outputs/figures/{stem}.png)\n\n"
        f"[Vector PDF](sprint_outputs/figures/{stem}.pdf)"
        + (f" · [Plot data](sprint_outputs/figures/{stem}.csv)" if i > 1 else "")
        + (" · [Same-bin contrast data](sprint_outputs/figures/fig3-matched-rms.csv)" if i == 3 else "")
        for i, (stem, caption) in enumerate(FIGURES, start=1)
    ) + "\n"


def manuscript_values(read):
    """Render compact empirical tables for the prose manuscript template."""
    data = read("forecast_contrasts").query("contrast == 'M2−M1'")
    forecasting = table(fetch_scores(data, "contrast", ["AUROC", "AUPRC", "Brier", "log_loss"]))
    design, _ = context(read)
    verified, _ = precision(read)
    return {"FORECAST_TABLE": forecasting, "CONTEXT_TABLE": design, "PRECISION_TABLE": verified}


def main(source, destination):
    checksums = load_json(source / "provenance.json")["tables"]

    def read(name):
        filename = f"{name}.csv"
        path = source / "tables" / filename
        if sha256(path) != checksums[filename]:
            raise ValueError(f"Generated table does not match analysis provenance: {filename}")
        return pd.read_csv(path)

    destination.mkdir(parents=True, exist_ok=True)
    (destination / "FINAL_RESULTS.md").write_text(render_results(read))
    manuscript = (ROOT / "research/manuscript_template.md").read_text()
    for token, value in manuscript_values(read).items():
        manuscript = manuscript.replace("{{" + token + "}}", value)
    (destination / "MANUSCRIPT.md").write_text(manuscript)
    print(f"Wrote results tables and manuscript to {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "research/sprint_outputs")
    parser.add_argument("--destination", type=Path, default=ROOT / "research")
    args = parser.parse_args()
    main(args.source, args.destination)
