import numpy as np
import pandas as pd
import pytest
from scipy.special import logsumexp

from quantlang.data import align, stratified_ids, normalize_option
from quantlang.io import ShardStore, freeze_json, read_shards, record_key
from quantlang.metrics import paired_metrics
from quantlang.prompts import candidate_ids, user_text
from quantlang.statistics import bootstrap_mean, fixed_effects, paired_fe_slope_bootstrap
from quantlang.interventions import boolean_review,validate_review_original


def row(sid="s", language="en", scores=(3.,1.,0.,-1.), precision="fp16"):
    return {"sample_id":sid,"language":language,"subject":"test","answer":"A", "model":"unit-test-only",
            "model_revision":"modelsha","tokenizer_revision":"modelsha","dataset_revision":"datasha",
            "precision":precision,"condition":"original","template_id":"none","prompt_hash":"hash"+sid+language,
            "protocol_version":"unit-test","input_tokens":10,
            **dict(zip(["score_a","score_b","score_c","score_d"],scores)),
            "prediction":"ABCD"[int(np.argmax(scores))],"correct":np.argmax(scores)==0}


def test_metrics_identity_shift_sign_bounds():
    ref=pd.DataFrame([row()])
    same=pd.DataFrame([row(scores=(13,11,10,9),precision="nf4")])
    p=paired_metrics(ref,same).iloc[0]
    assert p.jsd==pytest.approx(0,abs=1e-6)
    assert p.centered_drift==pytest.approx(0)
    assert p.D==pytest.approx(0,abs=1e-6)
    degraded=pd.DataFrame([row(scores=(0,4,0,-1),precision="nf4")])
    p=paired_metrics(ref,degraded).iloc[0]
    assert p.D>0 and p.accuracy_drop_pp==100 and p.CW==1 and p.WC==0
    assert 0<=p.jsd<=np.log(2)
    p2=paired_metrics(degraded,ref).iloc[0]
    assert p2.D==pytest.approx(-p.D) and p2.accuracy_drop_pp==-100
    assert p2.jsd==pytest.approx(p.jsd)


def test_metrics_pair_by_id_not_row_order():
    ref=pd.DataFrame([row("a"),row("b",scores=(0,3,0,0))])
    q=ref.copy().iloc[::-1]
    q["precision"]="nf4"
    p=paired_metrics(ref,q)
    assert len(p)==2 and np.allclose(p.jsd,0,atol=1e-6)
    with pytest.raises(ValueError):
        paired_metrics(pd.concat([ref,ref]),q)


def data_row(sid, answer="A", option="one"):
    return {"sample_id":sid,"subject":"s","question":"q","option_a":option,
            "option_b":"two","option_c":"three","option_d":"four","answer":answer,
            "is_annotated":True,"cultural_sensitivity_label":"CA"}


def test_alignment_excludes_symmetrically_and_ignores_row_order():
    en=pd.DataFrame([data_row("a"),data_row("b"),data_row("c"),data_row("d")])
    ko=pd.DataFrame([data_row("d",option=""),data_row("c",answer="B"),data_row("a"),data_row("b")])
    frame,audit=align({"en":en,"ko":ko})
    assert set(frame.sample_id)=={"a","b"} and len(frame)==4
    assert len(audit["exclusions"])==2
    with pytest.raises(ValueError):
        align({"en":pd.concat([en,en]),"ko":ko})


def test_stratification_is_exact_reproducible_and_order_invariant():
    items=[(str(i),str(i%3)) for i in range(101)]
    a=stratified_ids(items,20)
    assert len(a)==20 and len(set(a))==20
    assert a==stratified_ids(items[::-1],20)
    assert a!=stratified_ids(items,20,seed=43)


def test_resume_only_exact_identity_and_ignore_partial_shards(tmp_path):
    s=ShardStore(tmp_path)
    r=row()
    s.write([r])
    (tmp_path/"partial.parquet.tmp").write_text("interrupted write")
    reloaded=ShardStore(tmp_path)
    assert record_key(r) in reloaded.keys
    assert record_key(dict(r,prompt_hash="changed")) not in reloaded.keys
    assert record_key(dict(r,protocol_version="v2")) not in reloaded.keys
    assert len(read_shards(tmp_path))==1
    with pytest.raises(ValueError):
        reloaded.write([r])


def test_reuse_requires_token_hash_with_same_existing_record_key(tmp_path):
    store=ShardStore(tmp_path,validate_tokens=True)
    original={**row(),"token_hash":"synthetic-token-hash"}
    store.write([original])
    loaded=ShardStore(tmp_path,validate_tokens=True)
    assert loaded.already_complete(original)
    assert not loaded.already_complete({**original,"prompt_hash":"different-input"})
    with pytest.raises(ValueError,match="token hash differs"):
        loaded.already_complete({**original,"token_hash":"different-tokens"})


def test_frozen_manifest_refuses_mutation(tmp_path):
    p=tmp_path/"frozen.json"
    freeze_json(p,{"a":1})
    freeze_json(p,{"a":1})
    with pytest.raises(RuntimeError):
        freeze_json(p,{"a":2})


def test_bootstrap_resamples_paired_clusters():
    x=np.arange(20,dtype=float)
    mean,ci,samples=bootstrap_mean(np.column_stack([x,x+7]),reps=200)
    assert np.allclose(samples[:,1]-samples[:,0],7)
    assert np.allclose(ci[:,1]-ci[:,0],7)


def test_within_fe_matches_explicit_question_dummies():
    # Synthetic unit-test data only, never used in experimental result tables.
    import statsmodels.api as sm
    rng=np.random.default_rng(42)
    records=[]
    for i in range(30):
        for language in ["en","ko","vi"]:
            n=rng.uniform(80,300)
            m=rng.normal()
            value=i+(.5 if language=="ko" else 0)+2*np.log(n)+3*m+rng.normal(scale=.01)
            records.append(dict(sample_id=str(i),language=language,input_tokens=n,margin=m,jsd=value))
    df=pd.DataFrame(records)
    fe,_=fixed_effects(df,outcomes=["jsd"])
    explicit=pd.get_dummies(df[["sample_id","language"]],drop_first=True,dtype=float)
    explicit["log_tokens"]=np.log(df.input_tokens)
    explicit["margin"]=df.margin
    fit=sm.OLS(df.jsd,sm.add_constant(explicit)).fit()
    coeff=fe[(fe.specification=="D")&(fe.term=="log_tokens")].coefficient.iloc[0]
    assert coeff==pytest.approx(fit.params["log_tokens"],abs=1e-10)


def test_no_answer_in_prompt_and_fixed_option_order():
    r=data_row("a",answer="D")
    a=user_text(r)
    b=user_text(dict(r,answer="A"))
    assert a==b and a.endswith("Answer:")
    assert a.index("A. one")<a.index("B. two")<a.index("C. three")<a.index("D. four")


def test_multitoken_candidate_fails_closed():
    class FakeTokenizer:
        def encode(self,text,add_special_tokens=False):
            return list(text.encode())+([0] if text.endswith("D") else [])
    with pytest.raises(ValueError):
        candidate_ids(FakeTokenizer(),"prompt:")


def test_blank_review_is_never_approval():
    for value in ["", "pending", "maybe", None, float("nan")]:
        with pytest.raises(ValueError):
            boolean_review(value)
    assert boolean_review("true") and not boolean_review("false")


@pytest.mark.parametrize("changed",["original","options_json","gold_answer"])
def test_review_cannot_change_source_question_choices_or_gold(changed):
    original=data_row("a")
    review={"original":"q","options_json":'["one","two","three","four"]',"gold_answer":"A"}
    validate_review_original(review,original)
    review[changed]={'original':'changed question','options_json':'["two","one","three","four"]','gold_answer':'B'}[changed]
    with pytest.raises(ValueError):
        validate_review_original(review,original)


def test_duplicate_option_audit_preserves_scientific_symbols():
    assert normalize_option("Bb × Bb") != normalize_option("bb × bb")
    assert normalize_option("x²") != normalize_option("x2")
    assert normalize_option("  I와  IV\n") == normalize_option("I와 IV")


def test_cross_model_slope_bootstrap_resamples_same_ids():
    rng=np.random.default_rng(4)
    rows=[]
    for i in range(20):
        for lang in ["en","ko","vi"]:
            n=rng.integers(50,300); m=rng.normal()
            rows.append(dict(sample_id=str(i),language=lang,input_tokens=n,margin=m,jsd=i+.2*np.log(n)+m+rng.normal(scale=.05)))
    f=pd.DataFrame(rows)
    point,ci,samples,N=paired_fe_slope_bootstrap([f,f.iloc[::-1]],reps=100)
    assert N==20 and np.allclose(samples[:,0],samples[:,1])
    r,_=fixed_effects(f,outcomes=["jsd"])
    beta=r[r.specification.eq("D")&r.term.eq("log_tokens")].effect_per_doubling.iloc[0]
    assert point[0]==pytest.approx(beta,abs=1e-10)
