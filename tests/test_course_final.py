import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from course_final import metrics, multiplicities, screening, transition


def sample_frame():
    return pd.DataFrame([
        dict(sample_id=str(i), language=lang, cluster=i//2, fold=i%2,
             pred_fp=a, pred_q=b, eligible=a=="A", answer="A", log_tokens=2+i/50,
             top_gap=i/5, entropy=1/(i+1), learned=1/(i+1))
        for i,(a,b) in enumerate([("A","B"),("B","A"),("C","D"),("B","B")]*5)
        for lang in ["en","ko","vi","zh","es"]
    ])


def test_answer_changes_are_partitioned_and_rankable():
    f = sample_frame()
    events = transition(f)
    assert events.any_change.sum() == 75
    assert events.harmful.sum() == events.beneficial.sum() == events.other_change.sum() == 25
    ix, w = multiplicities(f)
    table = pd.DataFrame(metrics(f,events.any_change.to_numpy(int),ix,w[:21]))
    t = table.query("method=='margin' and metric=='AUROC'").set_index("language")
    assert t.loc["Pooled","estimate"] == pytest.approx(t.loc["Macro","estimate"])
    assert t.loc["Pooled","events"] == 75


def test_screening_uses_fixed_pool_budgets_and_nested_rankings():
    f = sample_frame()
    f["fail"] = transition(f).harmful
    ix,w = multiplicities(f)
    table = pd.DataFrame(screening(f,ix,w[:21])).query("policy=='margin'").sort_values("budget")
    assert table.selected.tolist() == [4,10,20,30,50]
    assert table.found.is_monotonic_increasing
    assert table.events.eq(25).all()
