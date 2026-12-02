import pandas as pd
import pytest

from quantlang import analysis


def test_context_contrast_preserves_baseline_pairing_and_id_clusters(tmp_path, monkeypatch):
    # Synthetic fixture exclusively for the statistic; written only to pytest tmp_path.
    records=[]
    for i in range(4):
        for lang in ["en","ko","vi"]:
            def row(dose,template,added):
                return {"sample_id":str(i),"language":lang,"condition":"original" if dose==0 else f"context_{dose}",
                        "template_id":template,"input_tokens":100+i+added,"jsd":i*.01+added*.001,
                        "D":i*.1+added*.002,"centered_drift":.1+added*.003,
                        "accuracy_drop_pp":0.,"correct_fp16":True,"correct_quant":True}
            records.append(row(0,"none",0))
            for dose in [32,64,128]:
                for family in range(3):
                    records.append(row(dose,str(family),dose+family))
    frame=pd.DataFrame(records)
    captured={}
    monkeypatch.setattr(analysis,"ROOT",tmp_path)
    monkeypatch.setattr(analysis,"pairs",lambda *args,**kwargs:frame.copy())
    monkeypatch.setattr(analysis,"table",lambda df,stem:captured.update({stem:df.copy()}))
    monkeypatch.setattr(analysis.plots,"context",lambda *args:None)
    analysis.analyze_context("test/checkpoint")
    primary=captured["context-checkpoint-nf4-primary-contrast"].set_index("metric")
    assert primary.loc["jsd","estimate"]==pytest.approx(.129)
    assert primary.loc["jsd","N_ids"]==4
    assert primary.loc["jsd","N_rows"]==36  # 3 languages × 3 templates, not 36 independent IDs.
    summary=captured["context-checkpoint-nf4-summary"]
    assert set(summary[summary.dose.eq(128)].actual_added_mean)=={129.}
    trend=captured["context-checkpoint-nf4-secondary-dose-trend"]
    assert (trend[trend.metric.eq("jsd")].estimate-.1).abs().max()<1e-10


def test_table_names_preserve_dots_in_model_ids(tmp_path,monkeypatch):
    monkeypatch.setattr(analysis,"ROOT",tmp_path)
    (tmp_path/"results/tables").mkdir(parents=True)
    analysis.table(pd.DataFrame({"a_label":[1]}),"main-Qwen2.5-3B-nf4-summary")
    analysis.table(pd.DataFrame({"b":[2]}),"main-Qwen2.5-3B-nf4-regressions")
    assert (tmp_path/"results/tables/main-Qwen2.5-3B-nf4-summary.csv").exists()
    assert (tmp_path/"results/tables/main-Qwen2.5-3B-nf4-regressions.csv").exists()
    assert "a\\_label" in (tmp_path/"results/tables/main-Qwen2.5-3B-nf4-summary.tex").read_text()
