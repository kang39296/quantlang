"""Hardware-budgeted public local generator, separate from evaluated checkpoints."""
from datetime import datetime,timezone
import gc
import shutil

from quantlang import ROOT
from quantlang.io import atomic_json,freeze_json,load_json

import torch
from accelerate import init_empty_weights
from huggingface_hub import HfApi,hf_hub_download,snapshot_download
from transformers import AutoConfig,AutoModelForCausalLM

model_id="Qwen/Qwen2.5-7B-Instruct"
def register_revision(revision):
    access=load_json(ROOT/"manifests/access.json")
    access["models"][model_id]={"revision":revision,"accessible":True,"role":"draft generation only, not evaluated model family"}
    atomic_json(ROOT/"manifests/access.json",access)

selection_file=ROOT/"configs/paraphrase-generator.frozen.json"
if selection_file.exists():
    prior=load_json(selection_file)
    snapshot_download(model_id,revision=prior["revision"],token=False,
        allow_patterns=["*.json","*.safetensors","tokenizer*","vocab*","merges*","LICENSE*","README.md"])
    register_revision(prior["revision"])
    print("Reused frozen draft generator:",prior["model"],prior["revision"])
    raise SystemExit(0)
api=HfApi()
info=api.model_info(model_id,token=False,files_metadata=True)
revision=info.sha
config_path=hf_hub_download(model_id,"config.json",revision=revision,token=False)
config=AutoConfig.from_pretrained(model_id,revision=revision,local_files_only=True)
with init_empty_weights():
    model=AutoModelForCausalLM.from_config(config,torch_dtype=torch.float16)
    model.tie_weights()
    total=sum(p.numel() for p in model.parameters())
    quantized=sum(m.weight.numel() for name,m in model.named_modules() if isinstance(m,torch.nn.Linear) and name!="lm_head")
# NF4 weight storage plus one FP32 absmax per64 weights, no double quantization;
# embeddings/head, biases and norms remain half. One GiB covers KV/workspace.
weight_estimate=int(quantized*(.5+4/64)+(total-quantized)*2)
safety=1024*2**20
free=load_json(ROOT/"manifests/environment-initial.json")["torch"]["free"]
disk_free=shutil.disk_usage(ROOT).free
download_bytes=sum(s.size or 0 for s in info.siblings if s.rfilename.endswith(".safetensors"))
record={"prepared_utc":datetime.now(timezone.utc).isoformat(),"model":model_id,"revision":revision,
    "task":"Unreviewed paraphrase authoring only; never core outcome evaluation",
    "reason":"3B draft spot checks returned answers or added numbered statements despite editing instructions",
    "total_parameters":total,"NF4_linear_weight_parameters":quantized,
    "estimated_weight_bytes":weight_estimate,"activation_KV_safety_bytes":safety,
    "required_budget_bytes":weight_estimate+safety,"initial_GPU_free_bytes":free,
    "estimated_checkpoint_download_bytes":download_bytes,"disk_free_bytes_before_download":disk_free,
    "precision":"nf4","compute_dtype":"float16","double_quant":False,
    "access":"Public official repository, token=False; existing credential not used",
    "license":"Apache-2.0 (official card)","human_review_still_required":True}
atomic_json(ROOT/"manifests/paraphrase-generator-7b-budget.json",record)
if weight_estimate+safety>free or disk_free<download_bytes+20*2**30:
    raise RuntimeError("Draft generator exceeds predeclared GPU/disk safety budget; no blind load")
del model
gc.collect()
snapshot_download(model_id,revision=revision,token=False,
    allow_patterns=["*.json","*.safetensors","tokenizer*","vocab*","merges*","LICENSE*","README.md"])
register_revision(revision)
freeze_json(selection_file,record)
print(record)
