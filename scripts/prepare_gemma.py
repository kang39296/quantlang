"""Access/memory-only selection following explicitly authorized existing HF auth."""
from pathlib import Path

import quantlang  # Set project cache BEFORE importing huggingface/transformers.
import torch
from accelerate import init_empty_weights
from transformers import AutoConfig, AutoModelForCausalLM
from huggingface_hub import snapshot_download

from quantlang import ROOT
from quantlang.io import load_json,freeze_json

access=load_json(ROOT/"manifests/gemma-authenticated-access.json")
baseline=load_json(ROOT/"manifests/environment-initial.json")["torch"]["free"]
estimates=[]
selected=None
for model_id in ["google/gemma-3-4b-it","google/gemma-3-1b-it"]:
    entry=access["models"][model_id]
    if not entry["accessible"]:
        continue
    config=AutoConfig.from_pretrained(model_id,revision=entry["revision"],local_files_only=True)
    text_config=getattr(config,"text_config",config)
    with init_empty_weights():
        model=AutoModelForCausalLM.from_config(text_config,torch_dtype=torch.float16)
    model.tie_weights()
    count=sum(p.numel() for p in model.parameters())
    required=count*2+512*2**20
    estimates.append({"model":model_id,"text_parameters":count,"FP16_weight_bytes":count*2,
                      "activation_safety_bytes":512*2**20,"required_bytes":required,
                      "initial_unloaded_free_bytes":baseline,"fits_rule":required<baseline})
    print(estimates[-1],flush=True)
    del model
    if required<baseline:
        selected=model_id
        break
decision={"rule_file":"configs/validation-selection-rule.json","estimates":estimates,
          "selected_model":selected,"selection_source":"Authenticated access and meta-device parameter count; no task outcomes used",
          "scope":"500 subject-stratified original IDs and 100 context IDs as already frozen",
          "caveat":"1B vs Qwen3B confounds size, training and architecture; tokenizer effect not isolated"}
if selected:
    decision["revision"]=access["models"][selected]["revision"]
freeze_json(ROOT/"configs/gemma-validation.frozen.json",decision)
if not selected:
    print("No GPU-only FP16 target fits safety rule",flush=True)
else:
    token=(Path.home()/".cache/huggingface/token").read_text().strip()
    path=snapshot_download(selected,revision=decision["revision"],token=token,
        allow_patterns=["*.json","*.safetensors","*.txt","*.model","*.jinja","LICENSE","README.md"],max_workers=2)
    freeze_json(ROOT/f"manifests/downloaded-{selected.split('/')[-1]}.json",{
        "model":selected,"revision":decision["revision"],"path":path,"credential_policy":"Explicit user-approved read-only existing token; never persisted or printed"})
    print("Downloaded",selected,flush=True)
