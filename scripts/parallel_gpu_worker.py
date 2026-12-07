"""GPU-only paired Belebele evaluation, with bounded pilot and precision restoration."""
import csv
import gc
import gzip
import hashlib
import json
import math
import os
import platform
import random
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from quantlang.prompts import serialize, candidate_ids
from parallel_gpu_prepare import LANG, MODEL, REV, DATA_REV


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(x):
    return hashlib.sha256(x.encode()).hexdigest()


def record(name, value):
    p = Path(name)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True))
    tmp.replace(p)


def append(name, row):
    with open(name, "a") as f:
        f.write(json.dumps(row) + "\n")


def items(tok):
    data = {}
    for lang, dialect in LANG.items():
        values = [json.loads(s) for s in Path("data",dialect+".jsonl").read_text().splitlines()]
        data[lang] = {(r["link"],int(r["question_number"])):r for r in values}
        if len(data[lang]) != len(values):
            raise ValueError("Nonunique Belebele identity")
    if any(d.keys() != data["en"].keys() for d in data.values()):
        raise ValueError("Translation ID mismatch")
    blocks = defaultdict(list)
    excluded = []
    source = set(Path("source_question_hashes.txt").read_text().split())
    overlap = []
    for key, english in sorted(data["en"].items()):
        if len({d[key]["correct_answer_num"] for d in data.values()}) != 1:
            excluded.append(key)
            continue
        if digest(" ".join(english["question"].lower().split())) in source:
            overlap.append(key)
            continue
        passage = digest(key[0])
        for lang in LANG:
            r = data[lang][key]
            answer = "ABCD"[int(r["correct_answer_num"])-1]
            fields = {"question":r["question"],**{"option_"+letter:r[f"mc_answer{i+1}"] for i,letter in enumerate("abcd")}}
            text = serialize(tok, fields, context=r["flores_passage"])
            tokens = tok.encode(text, add_special_tokens=False)
            row = dict(sample_id=f"{passage}/{key[1]}",passage_group=passage,language=lang,
                       subject="reading comprehension",input_tokens=len(tokens),answer=answer,
                       prompt_hash=digest(text),token_hash=digest(json.dumps(tokens,separators=(",",":"))),
                       model=MODEL,model_revision=REV,dataset_revision=DATA_REV)
            blocks[passage].append((row,tokens,candidate_ids(tok,text)))
    record("alignment.json",dict(input_ids=len(data["en"]),passages=len(blocks),inconsistent_gold=excluded,
                                normalized_question_overlaps=overlap))
    return [blocks[k] for k in sorted(blocks)]


def init(precision):
    kw = dict(torch_dtype=torch.float16,device_map={"":"cuda:0"},attn_implementation="sdpa",
              local_files_only=True,trust_remote_code=False)
    if precision == "nf4":
        kw["quantization_config"]=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",
                                         bnb_4bit_compute_dtype=torch.float16,bnb_4bit_use_double_quant=False)
    return AutoModelForCausalLM.from_pretrained("model",**kw).eval()


def activations(model):
    result, handles = {}, []
    for i,layer in enumerate(model.model.layers):
        for kind, module in [("residual",layer),("attention",layer.self_attn),("mlp",layer.mlp)]:
            def capture(mod, args, out, key=(i,kind)):
                value = out[0] if isinstance(out,tuple) else out
                result[key]=value[0,-1].detach().float()
            handles.append(module.register_forward_hook(capture))
    return result, handles


def divergence(a,b):
    la,lb=a.log_softmax(-1),b.log_softmax(-1)
    mix=torch.logaddexp(la,lb)-math.log(2)
    return ((la.exp()*(la-mix)).sum()+(lb.exp()*(lb-mix)).sum()).item()/2


def score(model, inp):
    return model(input_ids=inp,use_cache=False,logits_to_keep=1).logits[0,-1].float()


def values(row,prec,scores,ids):
    logits=scores[ids].tolist()
    pred="ABCD"[int(np.argmax(logits))]
    return dict(**row,precision=prec,prediction=pred,correct=pred==row["answer"],
                **dict(zip(["score_a","score_b","score_c","score_d"],logits)))


def paired(models, samples, split, probe=False):
    path = Path(split+".jsonl")
    seen = set()
    if path.exists():
        for line in path.read_text().splitlines():
            pair=json.loads(line)
            seen.add((pair["fp16"]["sample_id"],pair["fp16"]["language"]))
    states = [activations(m) for m in models] if probe else []
    started=time.monotonic()
    for fields, tokens, ids in samples:
        if (fields["sample_id"],fields["language"]) in seen:
            continue
        row=dict(fields,split=split)
        inp=torch.tensor([tokens],device="cuda")
        a,b=[score(m,inp) for m in models]
        out={"fp16":values(row,"fp16",a,ids),"nf4":values(row,"nf4",b,ids)}
        if probe:
            identity={k:row[k] for k in ["sample_id","passage_group","language","input_tokens"]}
            gap=a[ids].topk(2).values
            identity.update(top_gap=(gap[0]-gap[1]).item(),flip=out["fp16"]["prediction"]!=out["nf4"]["prediction"])
            delta=b[ids]-a[ids]
            out["vocabulary"]=dict(**identity,jsd_full=divergence(a,b),jsd_candidates=divergence(a[ids],b[ids]),
                mass_fp16=a.softmax(-1)[ids].sum().item(),mass_nf4=b.softmax(-1)[ids].sum().item(),
                top10_overlap=len(set(a.topk(10).indices.tolist()) & set(b.topk(10).indices.tolist()))/10,
                centered_rms=(delta-delta.mean()).square().mean().sqrt().item())
            # Vectorize all 108 module outputs to keep instrumentation overhead bounded.
            keys=list(states[0][0])
            x=torch.stack([states[0][0][k] for k in keys])
            y=torch.stack([states[1][0][k] for k in keys])
            norm=x.norm(dim=1)
            stats=torch.stack([(y-x).norm(dim=1)/norm.clamp_min(1e-12),
                     1-torch.nn.functional.cosine_similarity(x,y,dim=1),norm,
                     (x.abs()>6*x.square().mean(1,keepdim=True).sqrt()).float().mean(1)],1).tolist()
            out["layers"]=[dict(layer=k[0],module=k[1],relative_l2=v[0],cosine_distance=v[1],
                               reference_norm=v[2],outlier_fraction=v[3]) for k,v in zip(keys,stats)]
        append(path,out)
    for _,handles in states:
        for handle in handles:
            handle.remove()
    torch.cuda.synchronize()
    return time.monotonic()-started


def restoration(models,samples):
    dense,quant=models
    layers=dense.model.layers
    values_by_lang=defaultdict(lambda: defaultdict(list))
    for line in Path("pilot.jsonl").read_text().splitlines():
        r=json.loads(line)
        for v in r["layers"]:
            if v["module"]=="residual":
                for lang in ("all",r["fp16"]["language"]):
                    values_by_lang[lang][v["layer"]].append(v["relative_l2"])
    picks={k:max(cols,key=lambda i:np.mean(cols[i])) for k,cols in values_by_lang.items()}
    random_layer=random.Random(42).randrange(len(layers))
    policies=["first","last","random","global","language","attention","mlp"]
    record("restoration-design.json",dict(global_and_language=picks,random_layer=random_layer))
    for name in policies:
        path=Path(f"restoration-{name}.jsonl")
        done={(r["sample_id"],r["language"]) for line in (path.read_text().splitlines() if path.exists() else [])
              for r in [json.loads(line)]}
        for row,tokens,ids in samples:
            if (row["sample_id"],row["language"]) in done:
                continue
            i={"first":0,"last":len(layers)-1,"random":random_layer,"language":picks[row["language"]]}.get(name,picks["all"])
            rescue={"attention":"self_attn","mlp":"mlp"}.get(name)
            qlayers=quant.model.layers
            original=getattr(qlayers[i],rescue) if rescue else qlayers[i]
            replacement=getattr(layers[i],rescue) if rescue else layers[i]
            if rescue:
                setattr(qlayers[i],rescue,replacement)
            else:
                qlayers[i]=replacement
            inp=torch.tensor([tokens],device="cuda")
            torch.cuda.synchronize()
            start=time.monotonic()
            try:
                logits=score(quant,inp)
                torch.cuda.synchronize()
                elapsed=time.monotonic()-start
                out=values(row,"restored",logits,ids)
                append(path,dict(**out,policy=name,layer=i,forward_seconds=elapsed,
                                 block_parameters=sum(p.numel() for p in replacement.parameters())))
            finally:
                if rescue:
                    setattr(qlayers[i],rescue,original)
                else:
                    qlayers[i]=original


@torch.inference_mode()
def main():
    if not Path("assets.json").is_file():
        raise ValueError("Asset checksum verification incomplete")
    start=now()
    torch.manual_seed(42)
    assert "A5000" in torch.cuda.get_device_name(0)
    tok=AutoTokenizer.from_pretrained("model",local_files_only=True)
    blocks=items(tok)
    models=[init(p) for p in ("fp16","nf4")]
    total_params=sum(p.numel() for p in models[0].parameters())
    pilot=[s for block in blocks[:10] for s in block]
    external_blocks=blocks[10:]
    t=paired(models,pilot,"pilot",probe=True)
    pilot_rows=[json.loads(s) for s in Path("pilot.jsonl").read_text().splitlines()]
    throughput=len(pilot)/max(t,.01)
    budget=int(5400*throughput/1.5)
    selected=[]
    for block in external_blocks:
        if len(selected)+len(block)>budget:
            break
        selected.extend(block)
    metadata=dict(start=start,preflight_finished=now(),gpu=torch.cuda.get_device_name(0),torch=torch.__version__,
                  cuda=torch.version.cuda,total_parameters=total_params,python=platform.python_version(),
                  pilot_seconds=t,pilot_rows=len(pilot),pilot_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                  pilot_fp16_correct=sum(r["fp16"]["correct"] for r in pilot_rows),
                  pilot_nf4_correct=sum(r["nf4"]["correct"] for r in pilot_rows),
                  pilot_cw=sum(r["fp16"]["correct"] and not r["nf4"]["correct"] for r in pilot_rows),
                  external_selected_rows=len(selected),projected_seconds=1.5*len(selected)/throughput)
    record("runtime.json",metadata)
    if len(selected)<1500:
        raise RuntimeError("Insufficient projected target size")
    metadata["external_start"]=now()
    metadata["external_seconds"]=paired(models,selected,"external")
    metadata["external_end"]=now()
    metadata["peak_allocated_bytes"]=torch.cuda.max_memory_allocated()
    record("runtime.json",metadata)
    t=time.monotonic()
    metadata["restoration_start"]=now()
    restoration(models,[s for block in external_blocks[:20] for s in block])
    metadata.update(restoration_seconds=time.monotonic()-t,end=now(),peak_allocated_bytes=torch.cuda.max_memory_allocated())
    record("runtime.json",metadata)

if __name__=="__main__":
    main()
