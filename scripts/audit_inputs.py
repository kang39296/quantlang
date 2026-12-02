import hashlib
import numpy as np
import pandas as pd

from quantlang import ROOT
from quantlang.inference import prompt_path
from quantlang.io import atomic_json, digest, load_json

model="Qwen/Qwen2.5-3B-Instruct"
splits=load_json(ROOT/"manifests/splits.json")
a=pd.read_parquet(prompt_path(model))
c=pd.read_parquet(prompt_path(model,True))
assert not set(splits["pilot"]) & set(splits["main"])
assert set(splits["context"]) <= set(splits["main"])
assert set(splits["paraphrase"]) <= set(splits["main"])
assert set(splits["second_context"]) <= set(splits["context"])
assert not a.duplicated(["sample_id","language"]).any()
assert not c.duplicated(["sample_id","language","condition","template_id"]).any()
for frame in [a,c]:
    for r in frame.to_dict("records"):
        assert r["input_tokens"] == len(r["input_ids"])
        assert r["token_hash"] == digest(list(map(int,r["input_ids"])))
        assert r["prompt_hash"] == hashlib.sha256(r["prompt_text"].encode()).hexdigest()
baseline=c[c.condition.eq("original")].merge(a,on=["sample_id","language"],suffixes=("_context","_main"),validate="one_to_one")
assert (baseline.token_hash_context==baseline.token_hash_main).all()
assert (baseline.prompt_hash_context==baseline.prompt_hash_main).all()
groups=c.groupby(["sample_id","language"]).size()
assert set(groups)=={10}
atomic_json(ROOT/"manifests/input-integrity.json",{
    "status":"passed","original_prompts":len(a),"context_prompts":len(c),
    "exact_reusable_originals":len(baseline),"pilot_main_ID_overlap":0,
    "hashes_and_token_counts":"all recomputed and verified", "context_conditions_per_ID_language":10})
print("Input integrity passed:",len(a),"originals,",len(c),"context inputs,",len(baseline),"exact reusable baselines")
