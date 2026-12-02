"""Artificial fixtures only: paired intervention estimands and token integrity."""
import json

import pandas as pd
import pytest

from quantlang.analysis import paraphrase_contrasts, paraphrase_delta
from quantlang import interventions
from quantlang.prompts import prompt_record


def intervention_fixture():
    rows=[]
    for sid in range(4):
        for lang,offset in [("en",0.),("ko",.2)]:
            for condition,value in [("original",.1),("paraphrase_short",.05),("paraphrase_long",.15)]:
                rows.append({"sample_id":str(sid),"language":lang,"condition":condition,
                             **{m:value+offset+sid*.01 for m in ["jsd","D","centered_drift","accuracy_drop_pp"]}})
    return pd.DataFrame(rows)


def test_paraphrase_contrasts_pair_by_id_language_and_condition():
    frame=intervention_fixture().sample(frac=1,random_state=2)
    contrasts=paraphrase_contrasts(frame)
    assert len(contrasts)==36
    for contrast,effect in [("long_minus_short",.1),("long_minus_original",.05),("short_minus_original",-.05)]:
        part=contrasts[contrasts.contrast.eq(contrast)]
        assert part.estimate.tolist()==pytest.approx([effect]*len(part))
        assert set(part.N_ids)=={4}
        assert set(part[part.language.eq("pooled")].N_rows)=={8}


@pytest.mark.parametrize("corruption",["duplicate","missing_language","missing_condition"])
def test_paraphrase_contrasts_reject_unpaired_support(corruption):
    frame=intervention_fixture()
    if corruption=="duplicate":
        frame=pd.concat([frame,frame.iloc[[0]]])
    elif corruption=="missing_language":
        frame=frame[~(frame.sample_id.eq("0")&frame.language.eq("ko"))]
    else:
        frame=frame.drop(index=0)
    with pytest.raises(ValueError):
        paraphrase_contrasts(frame)


class FakeTokenizer:
    def encode(self,text,add_special_tokens=False):
        return list(text.encode())
    def apply_chat_template(self,messages,tokenize=False,add_generation_prompt=True):
        return messages[0]["content"]+"[assistant]"


@pytest.fixture
def frozen_inputs(tmp_path,monkeypatch):
    for folder in ["manifests","data"]:
        (tmp_path/folder).mkdir()
    original={"sample_id":"synthetic/1","language":"en","subject":"unit-test-only","question":"Which value?",
              "option_a":"one","option_b":"two","option_c":"three","option_d":"four","answer":"A","dataset_revision":"unit-data"}
    originals=[{**original,"language":lang} for lang in ["en","ko"]]
    pd.DataFrame(originals).to_parquet(tmp_path/"data/aligned.parquet")
    decision={"sample_id":original["sample_id"],"language":"en","original":original["question"],
              "options_json":json.dumps([original["option_"+a] for a in "abcd"]),"gold_answer":"A",
              "short_variant":"Which?","long_variant":"Which of the listed values?",
              "reviewer":"synthetic-human-fixture","approved":True,"semantic_equivalence":True,
              "answer_preserved":True,"hint_added":False,"reason":"Synthetic unit-test decision only"}
    decisions=[{**decision,"language":lang} for lang in ["en","ko"]]
    pd.DataFrame(decisions).to_csv(tmp_path/"manifests/paraphrase_review.csv",index=False)
    (tmp_path/"manifests/splits.json").write_text(json.dumps({"paraphrase":[original["sample_id"]]}))
    approval={"status":"human-approved complete worklist","model_revision":"unit-revision","decisions":decisions}
    (tmp_path/"manifests/paraphrase-approved.json").write_text(json.dumps(approval))
    records=[prompt_record(FakeTokenizer(),o,"unit-revision","unit-model",condition=c,question=q)
        for o in originals
        for c,q in [("original",None),("paraphrase_short",decision["short_variant"]),("paraphrase_long",decision["long_variant"])]]
    path=tmp_path/"manifests/prompts-unit-model-paraphrase.parquet"
    pd.DataFrame(records).to_parquet(path)
    monkeypatch.setattr(interventions,"ROOT",tmp_path)
    monkeypatch.setattr(interventions,"tokenizer_for",lambda model:(FakeTokenizer(),"unit-revision"))
    return path


def test_frozen_paraphrase_identity_is_reconstructible(frozen_inputs):
    assert interventions.validate_frozen_paraphrase("unit-model")["model_revision"]=="unit-revision"


@pytest.mark.parametrize("field",["input_ids","candidate_ids","input_tokens","prompt_text"])
def test_frozen_paraphrase_rejects_token_or_metadata_tampering(frozen_inputs,field):
    frame=pd.read_parquet(frozen_inputs)
    if field in ["input_ids","candidate_ids"]:
        frame.at[0,field]=[999]
    elif field=="input_tokens":
        frame.at[0,field]=999
    else:
        frame.at[0,field]="different text"
    frame.to_parquet(frozen_inputs)
    with pytest.raises(ValueError):
        interventions.validate_frozen_paraphrase("unit-model")


def test_fake_human_status_cannot_bypass_blank_decisions(frozen_inputs):
    source=frozen_inputs.parent/"paraphrase_review.csv"
    frame=pd.read_csv(source)
    frame["approved"]=""
    frame.to_csv(source,index=False)
    with pytest.raises(ValueError,match="decision incomplete"):
        interventions.validate_frozen_paraphrase("unit-model")


def test_stale_paraphrase_table_cannot_enter_holm_family(tmp_path,monkeypatch):
    from quantlang import analysis
    tables=tmp_path/"results/tables";tables.mkdir(parents=True)
    pd.DataFrame([{"metric":"jsd","p_raw":.001,"estimate":.1,"ci_low":.05,"ci_high":.15,"N_ids":1}]).to_csv(tables/"paraphrase-unit-model-nf4-primary-contrast.csv",index=False)
    monkeypatch.setattr(analysis,"ROOT",tmp_path)
    def incomplete(model):
        raise ValueError("Incomplete review evidence")
    monkeypatch.setattr(interventions,"validate_frozen_paraphrase",incomplete)
    with pytest.raises(ValueError,match="Incomplete review evidence"):
        analysis.confirmatory("unit-model")
    assert not (tables/"confirmatory-tests-unit-model.csv").exists()


def test_paraphrase_analysis_does_not_repeat_unrelated_quantizer_comparison(monkeypatch):
    from types import SimpleNamespace
    from quantlang import analysis
    calls=[]
    monkeypatch.setattr(analysis,'analyze_paraphrase',lambda model:calls.append('paraphrase'))
    monkeypatch.setattr(analysis,'confirmatory',lambda model:calls.append('family'))
    def unrelated(model):
        raise AssertionError('Unchanged main-experiment quantizer comparison was repeated')
    monkeypatch.setattr(analysis,'compare_quantizers',unrelated)
    analysis.dispatch(SimpleNamespace(stage='analyze',scope='paraphrase',model='unit-model'))
    assert calls==['paraphrase','family']
