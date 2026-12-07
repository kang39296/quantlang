from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ordering_analysis import estimate, item_stats, remap


def test_semantic_remapping_uses_original_option_identity():
    assert remap(["A", "D", "B"], ["BCDA", "BCDA", "DCBA"]) == ["B", "A", "C"]
    with pytest.raises(ValueError, match="Invalid option permutation"):
        remap(["A"], ["ABCA"])


def test_agreement_interaction_counts_all_pairs_and_semantic_predictions():
    keys = pd.MultiIndex.from_product([["item"], ["en","es","ko","vi","zh"]],
                                      names=["sample_id","language"])
    ref = pd.DataFrame({"answer":"A","prediction":"A"}, index=keys)
    q = ref.assign(prediction=["B","B","A","A","A"])
    raw = item_stats(ref,q).to_numpy()
    np.testing.assert_allclose(raw[0,:10], [1,.6,1,.4,1,0,2,0,6,0])
    totals = estimate(raw, np.array([1]))
    assert totals.loss_agreement.iloc[0] == pytest.approx(.6)
    assert totals.cofailure_joint_eligible_rate.iloc[0] == pytest.approx(.1)
    still_agree = item_stats(ref,ref.assign(prediction="B")).to_numpy()
    alt = estimate(still_agree,np.array([1]))
    assert alt.loss_agreement.iloc[0] - totals.loss_agreement.iloc[0] == pytest.approx(-.6)
