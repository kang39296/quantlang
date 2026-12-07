#!/usr/bin/env python3
"""Reproduce QuantLang's sprint analyses from checked-in artifacts, on CPU."""
import argparse
from collections import defaultdict
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd

from handover_artifacts import sha256, verified_bundles
from quantlang import ROOT
from quantlang.io import atomic_json, digest, load_json
from quantlang.paraphrase_sources import effective_sources
from quantlang.sprint import (
    REPS, SEED, baseline_and_strata, context_deltas, context_summaries, contrast_evidence,
    decision_features, exact_pairs, language_contrasts, slope_evidence,
)
from quantlang.sprint_forecast import forecast, forecast_metrics, question_folds
from quantlang.statistics import holm, paired_fe_slope_bootstrap

QWEN = "Qwen2.5-3B-Instruct"
GEMMA = "gemma-3-1b-it"
PRIMARY = [("Qwen NF4", QWEN, "main", "nf4"), ("Qwen FP4", QWEN, "main", "fp4"),
           ("Gemma NF4", GEMMA, "second", "nf4")]
CONTEXT = [("Qwen NF4", QWEN, "context"), ("Gemma NF4", GEMMA, "second_context")]
BOUNDS = [.005, .010, .020, .050, .100]
WIDTHS = [.005, .010, .020]


def read_pairs(bundles, splits, model, split, quantizer, scope):
    path = ROOT / f"manifests/prompts-{model}-{scope}.parquet"
    prompts = pd.read_parquet(path)
    subset = prompts[prompts.sample_id.isin(splits[split])]
    if not len(subset):
        raise ValueError(f"No frozen prompts for {model} {split}")
    return exact_pairs(subset, bundles[model, "fp16"], bundles[model, quantizer])


def paraphrase_check(frame, frozen_ids):
    approval = load_json(ROOT / "manifests/paraphrase-approved.json")
    provenance = load_json(ROOT / f"results/processed/paraphrase-{QWEN}-nf4-analysis-provenance.json")
    receipt = load_json(ROOT / "manifests/paraphrase-human-review-status.json")
    for filename, key in [
        ("manifests/paraphrase-approved.json", "approval_manifest_sha256"),
        ("manifests/paraphrase-human-review-status.json", "human_review_receipt_sha256"),
        ("manifests/paraphrase-source-corrections.json", "source_corrections_sha256"),
        ("configs/paraphrase-revision.frozen.json", "revision_policy_sha256"),
    ]:
        if sha256(ROOT / filename) != provenance[key]:
            raise ValueError(f"Paraphrase provenance checksum mismatch for {filename}")
        if key in approval and approval[key] != provenance[key]:
            raise ValueError(f"Paraphrase approval checksum mismatch for {filename}")
    if approval["review_type"] != "human" or not approval["human_validated"]:
        raise ValueError("Expected the final human-reviewed experiment")
    for file, expected in provenance["artifact_sha256"].items():
        if sha256(ROOT / file) != expected:
            raise ValueError(f"Historical paraphrase result changed: {file}")
    approved_rows = {(row["sample_id"], row["language"]) for row in approval["decisions"]}
    excluded_rows = {(row["sample_id"], row["language"]) for row in approval["exclusions"]}
    approved_ids = {sample_id for sample_id, _ in approved_rows}
    excluded_ids = {sample_id for sample_id, _ in excluded_rows}
    expected_rows = {(sample_id, lang) for sample_id in frozen_ids for lang in ("en", "ko")}
    if approved_rows | excluded_rows != expected_rows or approved_ids & excluded_ids:
        raise ValueError("Paraphrase approval does not cover the paired frozen worklist")
    if approved_rows != set(zip(frame.sample_id, frame.language)) or len(frame) != 3 * len(approved_rows):
        raise ValueError("Measured paraphrases differ from the approved bilingual worklist")
    keys = ["sample_id", "language"]
    length = frame.pivot(index=keys, columns="condition", values="input_tokens")
    tokens = frame.pivot(index=keys, columns="condition", values="question_tokens_fp16")
    targets = tokens[["paraphrase_short", "paraphrase_long"]].div(tokens.original, axis=0)
    if not (targets.paraphrase_short.between(.70, .85) & targets.paraphrase_long.between(1.30, 1.60)).all():
        raise ValueError("Retained paraphrases violate hard question-token targets")
    if not ((length.paraphrase_short < length.original) & (length.original < length.paraphrase_long)).all():
        raise ValueError("Retained paraphrases violate serialized length ordering")
    if not frame.groupby(keys).answer_fp16.nunique().eq(1).all():
        raise ValueError("A paraphrase changed the gold label across variants")
    canonical = effective_sources(ROOT)
    matched = frame.merge(canonical, on=keys, validate="many_to_one")
    if len(matched) != len(frame) or not matched.answer.eq(matched.answer_fp16).all():
        raise ValueError("A paraphrase gold label differs from the aligned benchmark")
    indices = sorted(approved_rows)
    review = pd.read_csv(ROOT / "manifests/paraphrase_review.csv", keep_default_na=False)
    review = review.set_index(keys, verify_integrity=True)
    approved_csv = review.approved.astype(str).str.lower()
    if set(review.index) != expected_rows or set(review.index[approved_csv.eq("true")]) != approved_rows:
        raise ValueError("Human review decisions and approved rows differ")
    judged = review.loc[indices]
    if (not judged.reviewer.astype(str).str.strip().ne("").all()
            or not judged.semantic_equivalence.astype(str).str.lower().eq("true").all()
            or not judged.answer_preserved.astype(str).str.lower().eq("true").all()
            or not judged.hint_added.astype(str).str.lower().eq("false").all()):
        raise ValueError("Final approvals conflict with recorded human review fields")
    prompts = pd.read_parquet(ROOT / f"manifests/prompts-{QWEN}-paraphrase.parquet")
    reviewed = pd.DataFrame(approval["decisions"]).set_index(keys)
    canonical = canonical.set_index(keys)
    text_fields = ["original", "options_json", "gold_answer", "short_variant", "long_variant"]
    pd.testing.assert_frame_equal(judged[text_fields], reviewed.loc[indices, text_fields])
    condition = {"original": "original", "paraphrase_short": "short_variant", "paraphrase_long": "long_variant"}
    for row in prompts.itertuples():
        key = (row.sample_id, row.language)
        review_row, source = reviewed.loc[key], canonical.loc[key]
        options = [source[f"option_{label.lower()}"] for label in "ABCD"]
        expected_body = "\n".join([review_row[condition[row.condition]],
                                   *(f"{label}. {option}" for label, option in zip("ABCD", options)), "Answer:"])
        if (review_row.original != source.question or json.loads(review_row.options_json) != options
                or row.answer != review_row.gold_answer or expected_body not in row.prompt_text
                or row.source_correction_hash != source.source_correction_hash
                or hashlib.sha256(row.prompt_text.encode()).hexdigest() != row.prompt_hash
                or digest(row.input_ids.tolist()) != row.token_hash
                or len(row.input_ids) != row.input_tokens or len(set(row.candidate_ids)) != 4):
            raise ValueError("Final reviewed text, corrected sources or stored prompt identity differs")
    summary = length.assign(long_minus_short=length.paraphrase_long - length.paraphrase_short)
    summary = summary.groupby("language").long_minus_short.agg(["size", "mean", "min", "max"]).reset_index()
    audit = dict(approved_ids=len(approved_ids), excluded_ids=len(excluded_ids),
                 approved_language_rows=len(approved_rows), retained_variants=2 * len(approved_rows),
                 all_hard_targets_pass=True, all_serialized_ordering_pass=True, all_gold_labels_agree=True,
                 approved_text_and_options_match=True, stored_prompt_and_token_hashes_match=True,
                 human_review_receipt_status=receipt.get("status"),
                 receipt_sha256=provenance["human_review_receipt_sha256"])
    return summary, audit


def compare_original_archive(precision):
    """Keep historically published adjusted p-values visible alongside corrected families."""
    historical = pd.concat([
        pd.read_csv(ROOT / "results/tables/confirmatory-tests.csv").assign(archive_model="Qwen"),
        pd.read_csv(ROOT / f"results/tables/confirmatory-tests-{GEMMA}.csv").assign(archive_model="Gemma"),
    ]).set_index(["archive_model", "test"])
    archive_keys = []
    for row in precision.itertuples():
        arch = ("Gemma" if row.comparison.startswith("Gemma") else "Qwen", row.test)
        archive_keys.append(arch)
        source = historical.loc[arch]
        np.testing.assert_allclose([row.estimate, row.ci_low, row.ci_high, row.p_raw],
                                   source[["effect", "ci_low", "ci_high", "p_raw"]].astype(float),
                                   rtol=0, atol=2e-6, err_msg=str(arch))
    precision["historical_p_holm"] = historical.loc[archive_keys, "p_holm"].to_numpy()
    return precision


def precision_tables(primary):
    precision = compare_original_archive(pd.DataFrame(primary))
    slot = dict(comparison="Qwen NF4", test="original_paraphrase_reserved", family="Qwen NF4 frozen",
                p_raw=np.nan, evidence_class="Unexecuted frozen slot")
    correction = pd.concat([precision, pd.DataFrame([slot])], ignore_index=True)
    exploratory = correction.family.eq("Revised paraphrase exploratory")
    correction["p_for_holm"] = correction.p_raw.fillna(1).mask(exploratory)
    correction = holm(correction.assign(p_raw=correction.p_for_holm)).assign(p_raw=correction.p_raw)
    correction.loc[correction.p_raw.isna(), "p_holm"] = np.nan
    bounds, requirements = [], []
    for row in precision.itertuples():
        info = dict(comparison=row.comparison, test=row.test)
        for bound in BOUNDS:
            bounds.append(dict(**info, bound=bound,
                               lower_inside=row.ci90_low > -bound, upper_inside=row.ci90_high < bound,
                               contained=row.ci90_low > -bound and row.ci90_high < bound))
        half_width = (row.ci_high - row.ci_low) / 2
        for width in WIDTHS:
            requirements.append(dict(**info, target_halfwidth=width, measured_ids=row.N_ids,
                                     observed_halfwidth=half_width,
                                     projected_ids=int(np.ceil(row.N_ids * (half_width / width) ** 2))))
    return {"precision": correction, "equivalence": pd.DataFrame(bounds), "projected_ids": pd.DataFrame(requirements)}


def main(output):
    output = output.resolve()
    if output == ROOT / "research" or output == ROOT / "results" or (ROOT / "results") in output.parents:
        raise ValueError("Choose a new sprint-only output directory outside historical results")
    tables_path = output / "tables"
    tables_path.mkdir(parents=True, exist_ok=True)
    splits = load_json(ROOT / "manifests/splits.json")
    bundles = {(entry["model_directory"], entry["precision"]): arrow.to_pandas()
               for entry, arrow in verified_bundles(ROOT)}
    grouped = defaultdict(list)
    original = {}
    primary = []
    for comparison, model, split, quantizer in PRIMARY:
        print(f"Analyzing original prompts: {comparison}", flush=True)
        raw = read_pairs(bundles, splits, model, split, quantizer, "original")
        if raw[["sample_id", "language"]].duplicated().any() or len(raw) != 5 * len(splits[split]):
            raise ValueError("Incomplete aligned original benchmark")
        frame = decision_features(raw)
        original[comparison] = frame
        for table, records in baseline_and_strata(frame).items():
            grouped[table].append(records.assign(comparison=comparison))
        group = language_contrasts(frame)
        grouped["language_contrasts"].append(group.assign(comparison=comparison, cohort="full"))
        pairs = [c for c in frame if c.startswith("pair_") and c.endswith("_change")]
        fixed_pairs = frame.groupby("language")[pairs].agg(["mean", "std"]).stack(0, future_stack=True)
        grouped["fixed_pair_changes"].append(fixed_pairs.rename_axis(["language", "pair"]).reset_index()
                                             .assign(comparison=comparison))
        rows = slope_evidence(frame)
        row = rows.query("outcome == 'jsd'").iloc[0]
        family = {"Qwen NF4": "Qwen NF4 frozen", "Qwen FP4": "Qwen FP4 validation",
                  "Gemma NF4": "Gemma NF4 validation"}[comparison]
        primary.append(dict(row[["estimate", "ci_low", "ci_high", "ci90_low", "ci90_high", "N_ids", "p_raw"]],
                            comparison=comparison, test=f"{quantizer}_length_slope", family=family,
                            evidence_class="Frozen original association"))
        for cohort in ("full", "duplicate-option QC"):
            clean = frame
            if cohort != "full":
                flagged = load_json(ROOT / "manifests/duplicate-option-audit-v2.json")["flagged_ids"]
                clean = frame[~frame.sample_id.isin(flagged)]
            grouped["length_robustness"].append(slope_evidence(clean).assign(comparison=comparison, cohort=cohort))
    matched_ids = set(original["Gemma NF4"].sample_id) & set(original["Qwen NF4"].sample_id)
    q_matched = original["Qwen NF4"][lambda x: x.sample_id.isin(matched_ids)]
    grouped["language_contrasts"].append(
        language_contrasts(q_matched).assign(comparison="Qwen NF4", cohort="Gemma-matched IDs")
    )
    # Preserve the dependence in both checkpoint and quantizer differences.
    for left, right in [("Qwen NF4", "Gemma NF4"), ("Qwen NF4", "Qwen FP4")]:
        points, _, draws, n_ids = paired_fe_slope_bootstrap([original[left], original[right]])
        values = np.c_[draws, draws[:, 1] - draws[:, 0]]
        estimates = [*points, points[1] - points[0]]
        lo, hi = np.quantile(values, [.025, .975], axis=0)
        grouped["paired_length_slopes"].append(pd.DataFrame(
            {"pair": f"{left} / {right}", "contrast": [left, right, f"{right} − {left}"],
             "estimate": estimates, "ci_low": lo, "ci_high": hi, "N_ids": n_ids}
        ))
    ctx_by_model = {}
    for comparison, model, split in CONTEXT:
        print(f"Analyzing context doses: {comparison}", flush=True)
        raw = read_pairs(bundles, splits, model, split, "nf4", "context")
        deltas = context_deltas(raw)
        contrasts, trend = context_summaries(deltas)
        grouped["context_contrasts"].append(contrasts.assign(comparison=comparison))
        grouped["context_trends"].append(trend.assign(comparison=comparison))
        ctx_by_model[comparison] = deltas.query("dose == 128").groupby("sample_id").jsd.mean()
        result = contrast_evidence(ctx_by_model[comparison])
        family = "Qwen NF4 frozen" if comparison == "Qwen NF4" else "Gemma NF4 validation"
        primary.append(dict(**result, comparison=comparison, test="nf4_context_longest_original",
                            family=family, evidence_class="Frozen context contrast"))
    paired = pd.DataFrame(ctx_by_model).dropna()
    grouped["paired_context"].append(pd.DataFrame([
        dict(comparison=col, **contrast_evidence(paired[col])) for col in paired
    ] + [dict(comparison="Gemma NF4 − Qwen NF4", **contrast_evidence(paired["Gemma NF4"] - paired["Qwen NF4"]))]))
    print("Verifying final human-reviewed paraphrases", flush=True)
    paraphrase = read_pairs(bundles, splits, QWEN, "paraphrase", "nf4", "paraphrase")
    summary, audit = paraphrase_check(paraphrase, splits["paraphrase"])
    grouped["paraphrase_length_audit"].append(summary)
    atomic_json(output / "paraphrase_audit.json", audit)
    for metric in ("jsd", "accuracy_drop_pp", "D", "centered_drift"):
        wide = paraphrase.pivot(index=["sample_id", "language"], columns="condition", values=metric)
        delta = (wide.paraphrase_long - wide.paraphrase_short).groupby("sample_id").mean()
        result = contrast_evidence(delta)
        grouped["paraphrase_contrasts"].append(pd.DataFrame([dict(metric=metric, **result)]))
        if metric == "jsd":
            primary.append(dict(**result, comparison="Qwen NF4", test="paraphrase_long_short",
                                family="Revised paraphrase exploratory", evidence_class="Post-outcome protocol revision"))
    for table, records in precision_tables(primary).items():
        grouped[table].append(records)
    assignments = question_folds(list(original.values()))
    assignments.rename_axis("sample_id").to_csv(tables_path / "question_folds.csv")
    prediction_pairs = [(label, label) for label in original] + [
        ("Qwen NF4", "Gemma NF4"), ("Gemma NF4", "Qwen NF4")
    ]
    for source, target in prediction_pairs:
        print(f"Grouped forecasting: {source} -> {target}", flush=True)
        scored = forecast(original[source], original[target], assignments)
        metrics, changes = forecast_metrics(scored)
        for table, data in [("forecast_metrics", metrics), ("forecast_contrasts", changes),
                            ("forecast_predictions", scored)]:
            grouped[table].append(data.assign(source=source, target=target))
    for table, frames in grouped.items():
        pd.concat(frames, ignore_index=True).to_csv(tables_path / f"{table}.csv", index=False)
    build_provenance(output, splits, matched_ids)
    print(f"Wrote sprint results to {output}", flush=True)


def build_provenance(output, splits, matched_ids):
    paths = [p for p in (ROOT / "manifests").glob("prompts-*.parquet")]
    paths += [ROOT / p for p in [
        "manifests/splits.json", "manifests/duplicate-option-audit-v2.json",
        "results/handover/manifest.json", "results/handover/verification.json",
        "results/tables/confirmatory-tests.csv", f"results/tables/confirmatory-tests-{GEMMA}.csv",
        "results/processed/paraphrase-Qwen2.5-3B-Instruct-nf4-analysis-provenance.json",
        "manifests/paraphrase_review.csv", "manifests/paraphrase-approved.json",
        "manifests/paraphrase-source-corrections.json", "manifests/paraphrase-human-review-status.json",
        "configs/main.frozen.json", "configs/gemma-validation.frozen.json", "configs/paraphrase-revision.frozen.json",
        "data/aligned.parquet", "research/SPRINT_PLAN.md",
        "scripts/handover_artifacts.py", "scripts/research_sprint.py", "src/quantlang/metrics.py",
        "src/quantlang/sprint.py", "src/quantlang/sprint_forecast.py", "src/quantlang/statistics.py",
        "src/quantlang/paraphrase_sources.py",
    ]]
    packages = ["numpy", "pandas", "pyarrow", "scipy", "statsmodels", "scikit-learn", "matplotlib", "tabulate"]
    atomic_json(output / "provenance.json", dict(
        bootstrap_seed=SEED, bootstrap_replicates=REPS, matched_original_ids=len(matched_ids),
        frozen_split_counts={key: len(splits[key]) for key in
                             ["main", "second", "context", "second_context", "paraphrase"]},
        python=platform.python_version(),
        packages={pkg: importlib.metadata.version(pkg) for pkg in packages},
        inputs_and_code={str(p.relative_to(ROOT)): sha256(p) for p in sorted(paths)},
        tables={p.name: sha256(p) for p in sorted((output / "tables").glob("*.csv"))},
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "research/sprint_outputs")
    main(parser.parse_args().output)
