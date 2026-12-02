"""Regenerate only malformed authoring outputs with XML-like delimiters.

This is text-authoring recovery, never semantic approval or outcome selection.
Original malformed outputs remain untouched. Every recovered variant is unreviewed.
"""
import argparse
import json
import re
import time
import uuid

from quantlang import ROOT
from quantlang.io import atomic_json,digest,event,load_json
from quantlang.inference import gpu_lock,load_model,Monitor
from quantlang.interventions import SYSTEM_REVIEW_REASONS
from quantlang.prompts import tokenizer_for
from draft_paraphrases import draft_messages,structure_flags,LENGTH_MODEL

import pandas as pd
import torch

version="draft-v3-format-repair-xml"
parser=argparse.ArgumentParser()
parser.add_argument("--retry-errors",action="store_true")
parser.add_argument("--native-single",action="store_true",help="One plain-text request per variant, in the original language")
args=parser.parse_args()
if args.native_single:
    version="draft-v3-format-repair-native-single"
config=load_json(ROOT/"configs/paraphrase-generator.frozen.json")
path=ROOT/"manifests/paraphrase_review.csv"
review=pd.read_csv(path,keep_default_na=False)
out=ROOT/"results/paraphrase_drafts/v3/format_repairs"
columns=["short_variant","long_variant","short_actual_tokens","long_actual_tokens","draft_protocol","draft_generator","draft_structure_flags"]
reconciled=False
failed_before=set()
artifacts=[]
for artifact in out.glob("*.json"):
    if artifact.name.endswith("-metadata.json"):
        continue
    data=load_json(artifact)
    if artifact.name.endswith("-error.json"):
        if data.get("draft_protocol","draft-v3-format-repair-xml")==version:
            failed_before.add((data["sample_id"],data["language"]))
    elif data.get("status")=="unreviewed_local_draft":
        artifacts.append(data)
for data in sorted(artifacts,key=lambda d:d["run_id"]):
    index=review.index[review.sample_id.eq(data["sample_id"])&review.language.eq(data["language"])][0]
    if not any(str(review.loc[index,c]).strip() for c in ["approved","short_variant","long_variant"]):
        for c in columns:
            review.loc[index,c]=data[c]
        reconciled=True
if reconciled:
    temp=path.with_suffix(".csv.tmp")
    review.to_csv(temp,index=False)
    temp.replace(path)
pending=[]
for source in sorted((ROOT/"results/paraphrase_drafts/v3").glob("*-error.json")):
    d=load_json(source)
    matches=review[review.sample_id.eq(d["sample_id"])&review.language.eq(d["language"])]
    if len(matches)!=1:
        raise ValueError("Draft repair source does not match frozen worklist")
    r=matches.iloc[0]
    if any(str(r[c]).strip() for c in ["approved","short_variant","long_variant"]):
        continue
    if (r.sample_id,r.language) in failed_before and not args.retry_errors:
        continue
    pending.append((r.to_dict(),source))
if not pending:
    print("No malformed empty draft rows require regeneration")
    raise SystemExit(0)
out.mkdir(parents=True,exist_ok=True)
run_id=time.strftime("%Y%m%dT%H%M%SZ",time.gmtime())+"-draft-format-repair-"+uuid.uuid4().hex[:6]
log=ROOT/f"results/logs/{run_id}.jsonl"
with gpu_lock(),Monitor(log):
    free,_=torch.cuda.mem_get_info()
    if free<config["required_budget_bytes"]:
        raise RuntimeError("Insufficient GPU free memory for frozen authoring safety budget")
    model,metadata=load_model(config["model"],config["precision"])
    tok,_=tokenizer_for(config["model"])
    length_tok,length_revision=tokenizer_for(LENGTH_MODEL)
    atomic_json(out/(run_id+"-metadata.json"),{**metadata,"run_id":run_id,"draft_protocol":version,
        "pending_rows":len(pending),"task":"Malformed text-authoring regeneration only",
        "selection":"Every malformed output with empty human/draft fields; no task outcomes used",
        "do_sample":False,"use_cache":True,"max_new_tokens":2048,
        "length_tokenizer_model":LENGTH_MODEL,"length_tokenizer_revision":length_revision})
    start=time.perf_counter()
    succeeded=failed=total_tokens=0
    for count,(r,source) in enumerate(pending,1):
        row_started=time.perf_counter()
        language={"en":"English","ko":"Korean"}[r["language"]]
        messages=draft_messages(r,language)
        messages[0]["content"]=re.sub(r"Return one valid JSON object.*", "Return exactly two blocks: <short_question>rewritten question text</short_question> and <long_question>rewritten question text</long_question>. No JSON, no code fences, no alternatives. Keep the original language; Korean must not be translated to Chinese.",messages[0]["content"])
        for m in messages:
            if m["role"]=="assistant":
                example=json.loads(m["content"])
                m["content"]="<short_question>"+example["short"]+"</short_question>\n<long_question>"+example["long"]+"</long_question>"
        messages[-1]["content"]=messages[-1]["content"].replace('Return {"short":"rewritten question text", "long":"rewritten question text"}.',
            "Return only the two short_question and long_question blocks. Preserve the original language.")
        prompt=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        inputs=tok(prompt,return_tensors="pt",add_special_tokens=False).to("cuda")
        text=""
        try:
            parsed={}
            if args.native_single:
                prompts,raw_parts={},{}
                for variant in ["short","long"]:
                    low,high=r[variant+"_target_min"],r[variant+"_target_max"]
                    if r["language"]=="ko":
                        system="당신은 한국어 문장 편집자입니다. 인용된 질문의 뜻과 조건을 유지하면서 표현만 바꾸세요. 정답이나 해설, 새로운 사실을 쓰지 마세요. 선택지를 고르지 마세요. 수정한 한국어 질문만 출력하세요."
                        request=("다음 질문을 원문보다 "+("짧게" if variant=="short" else "길게")+
                            f" 다시 표현하세요. 목표 길이는 약 {low}~{high} 토큰이지만, 의미 보존이 더 중요합니다. 질문 하나만 쓰세요.\n\n원문 질문:\n"+r["original"])
                    else:
                        system="You are an English copyeditor. Reword the quoted question without changing its meaning or conditions. Do not answer, explain, add facts or select an option. Output only the rewritten English question."
                        request=f"Rewrite this question {'more briefly' if variant=='short' else 'with expanded wording'}. Target about {low}–{high} tokens; preserving meaning takes priority.\n\n"+r["original"]
                    prompts[variant]=tok.apply_chat_template([{"role":"system","content":system},{"role":"user","content":request}],tokenize=False,add_generation_prompt=True)
                    prompt=json.dumps(prompts,ensure_ascii=False)
                    inputs=tok(prompts[variant],return_tensors="pt",add_special_tokens=False).to("cuda")
                    with torch.inference_mode():
                        output=model.generate(**inputs,do_sample=False,max_new_tokens=2048,use_cache=True,
                            temperature=None,top_p=None,top_k=None,pad_token_id=tok.pad_token_id)
                    total_tokens+=int(output.shape[1]-inputs.input_ids.shape[1])
                    raw_parts[variant]=tok.decode(output[0,inputs.input_ids.shape[1]:],skip_special_tokens=True)
                    text=json.dumps(raw_parts,ensure_ascii=False)
                    if not raw_parts[variant].strip():
                        raise ValueError("Empty native-language draft")
                    parsed[variant]=raw_parts[variant].strip()
            else:
                with torch.inference_mode():
                    output=model.generate(**inputs,do_sample=False,max_new_tokens=2048,use_cache=True,
                        temperature=None,top_p=None,top_k=None,pad_token_id=tok.pad_token_id)
                total_tokens+=int(output.shape[1]-inputs.input_ids.shape[1])
                text=tok.decode(output[0,inputs.input_ids.shape[1]:],skip_special_tokens=True)
                for variant in ["short","long"]:
                    matches=re.findall("<"+variant+"_question>(.*?)</"+variant+"_question>",text,flags=re.S)
                    if len(matches)!=1 or not matches[0].strip():
                        raise ValueError("Expected exactly one nonempty "+variant+" block")
                    parsed[variant]=matches[0].strip()
            data={"sample_id":r["sample_id"],"language":r["language"],"original":r["original"],
                "prompt":prompt,"prompt_hash":digest(prompt),"raw_generation":text,"source_error_artifact":str(source.relative_to(ROOT)),
                "short_variant":parsed["short"],"long_variant":parsed["long"],
                "short_actual_tokens":len(length_tok.encode(parsed["short"],add_special_tokens=False)),
                "long_actual_tokens":len(length_tok.encode(parsed["long"],add_special_tokens=False)),
                "status":"unreviewed_local_draft","approved":False,"run_id":run_id,
                "runtime_seconds":time.perf_counter()-row_started,
                "draft_protocol":version,"draft_generator":config["model"]+"@"+metadata["revision"]+"/"+config["precision"],
                "draft_structure_flags":structure_flags(r["original"],parsed),"options_and_gold_shown":False,
                "model_revision":metadata["revision"],"precision":config["precision"]}
            atomic_json(out/(digest([r["sample_id"],r["language"],version,run_id])+".json"),data)
            current=pd.read_csv(path,keep_default_na=False)
            index=current.index[current.sample_id.eq(r["sample_id"])&current.language.eq(r["language"])][0]
            if not any(str(current.loc[index,c]).strip() for c in ["approved","short_variant","long_variant"]):
                for c in ["short_variant","long_variant","short_actual_tokens","long_actual_tokens","draft_protocol","draft_generator","draft_structure_flags"]:
                    current.loc[index,c]=data[c]
                if not str(current.loc[index,"reason"]).strip() or str(current.loc[index,"reason"]).strip() in SYSTEM_REVIEW_REASONS:
                    current.loc[index,"reason"]="Unreviewed local Qwen NF4 draft; human review expected 2026-11-30; do not approve automatically"
                temp=path.with_suffix(".csv.tmp")
                current.to_csv(temp,index=False)
                temp.replace(path)
            succeeded+=1
        except Exception as error:
            failed+=1
            atomic_json(out/(digest([r["sample_id"],r["language"],version,run_id])+"-error.json"),{
                "sample_id":r["sample_id"],"language":r["language"],"error":str(error),"run_id":run_id,
                "draft_protocol":version,
                "prompt":prompt,"raw_generation":text,"source_error_artifact":str(source.relative_to(ROOT))})
            event(log,kind="draft_error",sample_id=r["sample_id"],language=r["language"],error=str(error))
            if isinstance(error,torch.cuda.OutOfMemoryError):
                raise
        print(f"Unreviewed format recovery: {count}/{len(pending)}; succeeded={succeeded}; failed={failed}",flush=True)
    event(log,kind="draft_finish",attempted=len(pending),succeeded=succeeded,failed=failed,
        elapsed_seconds=time.perf_counter()-start,generated_tokens=total_tokens,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
