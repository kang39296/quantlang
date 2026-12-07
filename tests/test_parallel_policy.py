import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from parallel_policy import ROUTE_FEATURES, crossfit, rank_scores, selections, summaries


def sample():
    rng = np.random.default_rng(12)
    n = 160
    data = pd.DataFrame({
        "sample_id": np.repeat(np.arange(n//2), 2), "language": np.tile(["en", "es"], n//2),
        "fold": np.repeat(np.arange(n//2) % 5, 2), "subject": "science",
        "tie": [f"{i:03}" for i in range(n)],
    })
    for field in ROUTE_FEATURES:
        data[field] = rng.normal(size=n)
    data["correct_fp16"] = rng.uniform(size=n) > .4
    data["correct_quant"] = rng.uniform(size=n) > .45
    data["CW"] = (data.correct_fp16 & ~data.correct_quant).astype(int)
    data["WC"] = (~data.correct_fp16 & data.correct_quant).astype(int)
    return data


def test_fold_local_budget_and_language_quota():
    d = sample()
    scores = pd.DataFrame({"global": np.arange(len(d)), "language_quota": np.arange(len(d))})
    masks = selections(d,scores,[5,20,50])
    for (policy, b), mask in masks.items():
        for _, batch in d.groupby("fold"):
            assert mask[batch.index].sum() == len(batch) * b // 100
            if policy == "language_quota":
                nums = batch.groupby("language").apply(lambda x: mask[x.index].sum(), include_groups=False)
                assert nums.max() - nums.min() <= 1


def test_routing_scores_independent_of_heldout_outcomes():
    data = sample()
    original = rank_scores(data, "routing")
    changed = data.copy()
    held = data.fold.eq(0)
    changed.loc[held, ["CW","WC"]] = 0
    changed.loc[held, ["correct_fp16","correct_quant"]] = False
    for name in ["fp_gap","fp_entropy","gold"]:
        changed[name] = 999
    scores = rank_scores(changed, "routing")
    for name in scores.columns.difference(["oracle"]):
        np.testing.assert_array_equal(original.loc[held, name], scores.loc[held, name])


def test_net_gain_counts_and_oracle_bound():
    data = sample()
    scores = pd.DataFrame({"random": data.tie, "margin": -data.nf_gap, "learned_global": -data.nf_gap,
                           "oracle": data.CW-data.WC})
    results, _ = summaries(data,scores,"routing","test",reps=25)
    for (_,b), part in results.query("language=='all'").groupby(["comparison","budget"]):
        np.testing.assert_allclose(part.net_pp,100*(part.found-part.harmed)/len(data))
        assert part.query("policy=='oracle'").net_pp.iloc[0] == part.net_pp.max()
        assert part.selected.nunique() == 1
        for r in part.itertuples():
            by_lang = results.query("policy==@r.policy and budget==@b and language!='all'")
            assert r.worst_accuracy_pct == by_lang.accuracy_pct.min()
            assert r.disparity_pp == by_lang.accuracy_pct.max()-by_lang.accuracy_pct.min()


def test_crossfit_rejects_split_translation():
    data=sample()
    data.loc[0,"fold"] = 3
    import pytest
    with pytest.raises(ValueError, match="Question leaks"):
        crossfit(data, ROUTE_FEATURES, [], "CW")
