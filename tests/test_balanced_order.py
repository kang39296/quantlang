import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from balanced_order_analysis import ORDERS, agreement, cofailure, question_metrics  # noqa: E402


def test_cyclic_orders_place_every_option_in_every_position():
    pytest.importorskip("torch")
    from ext_gpu_worker import CYCLES, reorder

    assert [o.upper() for o in CYCLES] == ORDERS
    for position in range(4):
        assert sorted(o[position] for o in CYCLES) == list("abcd")
    fields = {"option_" + c: "text-" + c for c in "abcd"}
    for order in CYCLES:
        row, moved = reorder(dict(answer="C"), fields, order)
        assert moved["option_" + row["answer"].lower()] == "text-c"
        assert row["option_order"] == order.upper()


def test_position_bias_inflates_shared_agreement_only():
    # Every language always picks position A, so the semantic answer follows the order.
    p = np.tile(np.arange(4)[None, :, None], (1, 1, 5))
    shared, independent = agreement(p)
    assert shared.mean() == 1
    assert independent[0] == pytest.approx(.25)


def test_order_invariant_model_has_no_interaction():
    rng = np.random.default_rng(0)
    ref, quant = [np.repeat(rng.integers(4, size=(30, 1, 5)), 4, axis=1) for _ in range(2)]
    out = question_metrics(ref, quant, np.zeros(30, int))
    assert np.allclose(out.interaction, 0)
    assert np.allclose(out.order_sensitivity_ref, 0)
    assert np.allclose(out.inflation_nf4, 0)
    assert np.allclose(out.loss_agree_shared,
                       out.new_disagreement_shared - out.resolved_disagreement_shared)


def test_net_transitions_and_cofailure_couplings():
    rng = np.random.default_rng(1)
    ref, quant = [rng.integers(4, size=(50, 4, 5)) for _ in range(2)]
    out = question_metrics(ref, quant, np.zeros(50, int))
    for name in ["shared", "independent"]:
        assert np.allclose(out[f"loss_agree_{name}"],
                           out[f"new_disagreement_{name}"] - out[f"resolved_disagreement_{name}"])
    fail = np.zeros((1, 4, 5), bool)
    fail[0, 0, :2] = True
    result = cofailure(fail, fail.astype(float))
    assert result["shared"][0][0] == pytest.approx(.25)
    assert result["independent"][0][0] == pytest.approx(1 / 16)
