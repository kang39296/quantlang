import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from quantlang import ROOT, analysis, environment
from quantlang.io import load_json
from quantlang.metrics import SCORES, paired_metrics
from quantlang.paper_paraphrase import paraphrase_sections
from quantlang.sprint import context_deltas, decision_features, exact_pairs, language_contrasts
from quantlang.sprint_forecast import forecast, question_folds, score_draws


def score_row(precision, logits, **changes):
    labels = np.asarray(list("ABCD"))
    prediction = labels[np.argmax(logits)]
    row = dict(sample_id="q1", language="en", subject="math", answer="A",
               dataset_revision="dataset", model="unit-model", model_revision="weights",
               protocol_version="test", condition="original", template_id="none",
               prompt_hash="prompt", token_hash="tokens", input_tokens=22,
               precision=precision, prediction=prediction, correct=prediction == "A")
    return dict(row, **dict(zip(SCORES, logits))) | changes


def test_exact_score_pairing_refuses_wrong_tokens_and_predictions():
    ref = pd.DataFrame([score_row("fp16", [2, 1, 0, 0])])
    quant = pd.DataFrame([score_row("nf4", [0, 2, 1, 0], token_hash="wrong")])
    with pytest.raises(ValueError, match="frozen prompt"):
        exact_pairs(ref, ref, quant)
    with pytest.raises(ValueError, match="Token identity"):
        paired_metrics(ref, quant)
    quant["token_hash"] = "tokens"
    quant["prediction"] = "D"
    with pytest.raises(ValueError, match="Stored decisions"):
        exact_pairs(ref, ref, quant)


def test_candidate_drift_and_direction_remove_common_shift():
    ref = pd.DataFrame([score_row("fp16", [2, 1, 0, 0])])
    quant = pd.DataFrame([score_row("nf4", [11, 10, 15, 10])])
    result = decision_features(exact_pairs(ref, ref, quant)).iloc[0]
    delta = np.asarray([9, 9, 15, 10])
    centered = delta - delta.mean()
    assert result.drift_l2 == pytest.approx(np.linalg.norm(centered))
    assert result.drift_linf == pytest.approx(np.abs(centered).max())
    assert result.gold_centered_change == pytest.approx(centered[0])
    assert result.top_pair_change == result.gold_pair_change == 0
    assert result.gold_margin_change == -5
    assert result.CW == 1 and result.WC == 0
    assert result.pair_ac_change == -6


def test_context_effect_references_actual_original_length():
    rows = []
    for condition, template, tokens, jsd in [("original", "none", 70, .02)] + [
        (f"context_{dose}", template, 70 + dose + 2, .04)
        for dose in (32, 64, 128) for template in ("0", "1", "2")
    ]:
        rows.append(dict(sample_id="q", language="vi", condition=condition,
                         template_id=template, input_tokens=tokens, answer_fp16="A",
                         jsd=jsd, accuracy_drop_pp=0, centered_drift=1, D=0))
    frame = pd.DataFrame(rows)
    delta = context_deltas(frame)
    assert set(delta.actual_tokens) == {34, 66, 130}
    assert delta.jsd.eq(.02).all()
    with pytest.raises(ValueError, match="Incomplete"):
        context_deltas(frame.iloc[:-1])


def test_same_bin_contrasts_restrict_whole_paired_ids_and_correct_denominator():
    pairs = []
    cases = [
        ("shared-correct", [3, 1.5, 0, 0], [3, 1.5, 0, 0]),
        ("shared-wrong", [3, 1.5, 0, 0], [1.5, 3, 0, 0]),
        ("different-bins", [3, 1.5, 0, 0], [4, 1.5, 0, 0]),
    ]
    for sample_id, english, korean in cases:
        for language, logits in [("en", english), ("ko", korean)]:
            fields = dict(sample_id=sample_id, language=language)
            reference = pd.DataFrame([score_row("fp16", logits, **fields)])
            quant = pd.DataFrame([score_row("nf4", [2, 1, 0, 0] if language == "en" else [1, 2, 0, 0], **fields)])
            pairs.append(exact_pairs(reference, reference, quant))
    features = decision_features(pd.concat(pairs, ignore_index=True))
    results = language_contrasts(features, reps=20).query("support == 'same_bin'").set_index("metric")
    assert results.loc["centered_drift", "N_ids"] == 2
    assert results.loc["cw_given_both_correct", "N_ids"] == 1
    assert results.loc["cw_given_both_correct", "estimate"] == 1


def test_shared_folds_exclude_all_target_question_translations_from_source():
    frame = pd.DataFrame([
        dict(sample_id=f"id-{i}", language=language, subject="subject", CW=i % 2,
             correct_fp16=True, log_tokens=4 + i / 100, top_gap=i / 10, entropy=.2)
        for i in range(30) for language in ("en", "ko")
    ])
    target = frame[frame.sample_id.isin(frame.sample_id.unique()[::2])]
    assignment = question_folds([frame, target])
    output = forecast(frame, target, assignment)
    assert output.groupby("sample_id").fold.nunique().eq(1).all()
    assert output.sample_id.map(assignment).eq(output.fold).all()
    for fold, part in output.groupby("fold"):
        assert part.source_train_ids.eq(assignment.ne(fold).sum()).all()
    assert output[["M0", "M1", "M2", "M3"]].notna().all().all()


def test_forecast_rank_metrics_match_sklearn_with_ties_and_cluster_multiplicities():
    y = np.array([0, 1, 1, 0, 1, 0])
    p = np.array([.2, .8, .5, .5, .5, .1])
    ids = np.array([0, 0, 1, 1, 2, 2])
    weights = np.asarray([[1, 1, 1], [0, 2, 1], [2, 0, 1]])
    actual = score_draws(y, p, ids, weights)
    metrics = [roc_auc_score, average_precision_score, brier_score_loss, log_loss]
    expected = [[fn(y, p, sample_weight=w[ids]) for fn in metrics] for w in weights]
    np.testing.assert_allclose(actual, expected, atol=1e-15)


def test_preflight_preserves_existing_lock_and_records_current_environment(tmp_path, monkeypatch):
    monkeypatch.setattr(environment, "ROOT", tmp_path)
    monkeypatch.setattr(environment, "snapshot", lambda: {"packages": {"current": "2"}})
    lock = tmp_path / "requirements.lock.txt"
    lock.write_text("historical==1\n")
    monkeypatch.setattr(environment, "command", lambda _: pytest.fail("Existing lock should skip freeze"))
    environment.preflight()
    assert lock.read_text() == "historical==1\n"
    assert (tmp_path / "manifests/environment.json").exists()


def test_preflight_failed_freeze_does_not_create_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(environment, "ROOT", tmp_path)
    monkeypatch.setattr(environment, "snapshot", lambda: {})
    monkeypatch.setattr(environment, "command", lambda _: {"returncode": 1, "stdout": "partial"})
    environment.preflight()
    assert not (tmp_path / "requirements.lock.txt").exists()


@pytest.mark.parametrize("approval", [{"review_type": "ai_cross_review"},
                                      {"review_type": "human", "revision": "v4"}])
def test_report_keeps_revised_paraphrase_out_of_frozen_family(tmp_path, monkeypatch, approval):
    tables = tmp_path / "results/tables"
    tables.mkdir(parents=True)
    (tmp_path / "results/processed").mkdir()
    (tmp_path / "manifests").mkdir()
    model = analysis.MODEL
    name = model.split("/")[-1]
    pd.DataFrame([dict(outcome="jsd", specification="D", term="log_tokens", p_raw=.03,
                       effect_per_doubling=.05, doubling_ci_low=-.02, doubling_ci_high=.1)]).to_csv(
        tables / f"main-{name}-nf4-regressions.csv", index=False)
    pd.DataFrame([dict(metric="jsd", p_raw=.02, estimate=.04, ci_low=-.01, ci_high=.08)]).to_csv(
        tables / f"context-{name}-nf4-primary-contrast.csv", index=False)
    file = tables / f"paraphrase-{name}-nf4-primary-contrast.csv"
    pd.DataFrame([dict(metric="jsd", p_raw=.001, estimate=.01, ci_low=.005, ci_high=.02, N_ids=1)]).to_csv(
        file, index=False)
    approval_file = tmp_path / "manifests/paraphrase-approved.json"
    approval["decisions"] = [{"sample_id": "q"}]
    analysis.atomic_json(approval_file, approval)
    sha = lambda path: analysis.hashlib.sha256(path.read_bytes()).hexdigest()
    analysis.atomic_json(tmp_path / f"results/processed/paraphrase-{name}-nf4-analysis-provenance.json",
                         dict(approval_manifest_sha256=sha(approval_file),
                              artifact_sha256={str(file.relative_to(tmp_path)): sha(file)}))
    monkeypatch.setattr(analysis, "ROOT", tmp_path)
    monkeypatch.setattr(analysis, "coverage", lambda *_, **__: {})
    monkeypatch.setattr("quantlang.interventions.validate_frozen_paraphrase", lambda _: approval)
    result = analysis.confirmatory()
    results = result.set_index("test")
    assert results.loc["paraphrase_long_short", "family"] == "paraphrase_exploratory"
    assert results.loc["nf4_length_slope", "p_holm"] == pytest.approx(.06)
    assert results.loc["nf4_context_longest_original", "p_holm"] == pytest.approx(.06)
    slot = results.loc["paraphrase_long_short_reserved"]
    assert pd.isna(slot.p_raw) and slot.p_for_holm == 1
    assert pd.isna(results.loc["paraphrase_long_short", "p_holm"])
    assert (tables / "confirmatory-tests-separated.csv").exists()
    assert not (tables / "confirmatory-tests.csv").exists()


def test_final_paraphrase_report_uses_archived_human_review_provenance():
    coverage = load_json(ROOT / "results/research-status.json")["coverage"]
    rendered = paraphrase_sections(analysis.MODEL, coverage)
    assert rendered["complete"]
    assert rendered["review_type"] == "human"
    assert "194 paired IDs" in rendered["results"]
    assert "776 retained variants met" in rendered["results"]
    assert "AI-only" not in rendered["methods"]
