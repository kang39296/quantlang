import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantlang.consistency import (LANGUAGES, cluster_weights, consistency, overlap, prepare,
                                   same_wrong_answer, wide)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def frame(pred_fp, pred_q):
    rows = []
    for q, (a, b) in enumerate(zip(pred_fp, pred_q)):
        for i, lang in enumerate(LANGUAGES):
            rows.append(dict(sample_id=f"q{q}", cluster=f"q{q}", language=lang, subject="s", answer="A",
                             input_tokens=10 + i, pred_fp=a[i], pred_q=b[i], z_a=3.0, z_b=1.0, z_c=0.0, z_d=0.0))
    return prepare(pd.DataFrame(rows).sample(frac=1, random_state=0))


def test_agreement_is_separate_from_correctness():
    f = frame(["AAAAA", "AAAAA"], ["BBBBB", "AAAAB"])
    out = consistency(f, cluster_weights(wide(f, "cluster")[:, 0], reps=20)).set_index("metric")
    assert out.loc["all_agreement", "quantized"] == .5
    assert out.loc["all_correct", "quantized"] == 0
    assert out.loc["pairwise_agreement", "estimate"] == pytest.approx(-.2)
    assert out.loc["agree_wrong", "quantized"] == .5
    assert out.loc["new_disagreement", "estimate"] == pytest.approx(.2)
    assert out.loc["resolved_disagreement", "estimate"] == 0


def test_failures_require_fp16_correctness_and_nulls_preserve_eligibility():
    f = frame(["AAAAB"] * 4, ["BBAAB"] * 2 + ["AAAAA"] * 2)
    assert f.fail.sum() == 4
    assert not f[f.language.eq("zh")].fail.any()
    summary, pairs, counts = overlap(f, draws=200)
    assert summary.observed.eq(2).all()
    pair = pairs[(pairs.null == "language") & (pairs.a == "en") & (pairs.b == "es")].iloc[0]
    assert pair.observed == 2 and pair.jaccard == 1
    assert pair.expected == pytest.approx(1, abs=.25)
    assert same_wrong_answer(f).same_wrong.iloc[0] == 1


def test_misaligned_translations_are_rejected():
    f = frame(["AAAAA"], ["AAAAA"])
    with pytest.raises(ValueError):
        prepare(f.iloc[:4])
    f.loc[0, "answer"] = "B"
    with pytest.raises(ValueError):
        prepare(f)


def test_split_tokenization_keeps_text_and_boundaries():
    pytest.importorskip("torch")
    from ext_gpu_worker import split_tokens

    class Chars:
        def encode(self, text, add_special_tokens=False):
            return [text] if text else []

        def decode(self, ids):
            return "".join(ids)

    content = "alpha beta\nAnswer:"
    ids = split_tokens(Chars(), "<s>" + content + "</s>", content)
    assert "".join(ids) == "<s>alpha beta\nAnswer:</s>"
    assert ids[0] == "<s>" and ids[-1] == "Answer:</s>"
    assert np.all([len(x) > 0 for x in ids]) and len(ids) > 3


def test_shuffled_options_round_trip_to_original_identity():
    pytest.importorskip("torch")
    from ext_gpu_worker import shuffle_options
    from extension_analysis import unshuffle

    fields = {"option_" + c: "text-" + c for c in "abcd"}
    row, moved = shuffle_options(dict(sample_id="q", language="ko", answer="C"), fields)
    assert moved["option_" + row["answer"].lower()] == "text-c"
    scores = [float("abcd".index(moved["option_" + c][-1])) for c in "abcd"]
    out = unshuffle(pd.DataFrame([dict(row, pred_fp=row["answer"], pred_q="A", z_a=scores[0], z_b=scores[1],
                                       z_c=scores[2], z_d=scores[3])])).iloc[0]
    assert out.answer == out.pred_fp == "C"
    assert out.pred_q == row["option_order"][0]
    assert [out.z_a, out.z_b, out.z_c, out.z_d] == [0, 1, 2, 3]
