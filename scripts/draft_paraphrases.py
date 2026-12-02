"""Local generation of BLINDED DRAFTS ONLY. Never approves/evaluates paraphrases.

Run after core GPU work: .venv/bin/python scripts/draft_paraphrases.py
Resume by stable ID/language; completed drafts and human-edited fields are preserved.
"""
import argparse
import json
import re
import time
from pathlib import Path

import pandas as pd
import torch

from quantlang import ROOT
from quantlang.inference import gpu_lock, load_model, Monitor
from quantlang.io import atomic_json, digest, event, load_json
from quantlang.prompts import tokenizer_for

DRAFT_VERSION="draft-v3-7b-editor-question-only"
LENGTH_MODEL="Qwen/Qwen2.5-3B-Instruct"


def draft_messages(r,language):
    system=("You are a text copyeditor, not a question-answering assistant. Your only task is to rewrite quoted question text. "
        "Keep questions as questions and fill-in-the-blank statements as blanks. Never solve, answer, explain, define a term, "
        "select an option, or supply a missing word. Preserve every fact, number, unit, negation, symbol and necessary condition. "
        "Do not add new information or answer clues. Return one valid JSON object with exactly two string keys: short and long. "
        "Both strings must be rewritten question text in the original language, not answers. Escape quotes and backslashes for JSON.")
    if r["language"]=="ko":
        examples=[
            ("나열된 물건 중 정오 전에 탁자 위에 놓인 것은 무엇인가?",
             {"short":"나열된 물건 중 정오 전 탁자에 놓인 것은?",
              "long":"나열된 물건들을 살펴볼 때, 정오 이전에 탁자 위에 놓였던 물건은 무엇인가?"}),
            ("빈칸을 채워 문장을 완성하시오. 책상 위에 있는 물건은 ______이다.",
             {"short":"책상 위의 물건은 ______이다.",
              "long":"다음 문장의 빈칸에 들어갈 내용을 선택하여 문장을 완성하시오. 책상 위에 놓여 있는 물건은 ______이다."})]
    else:
        examples=[
            ("Which of the listed items was placed on the table before noon?",
             {"short":"Which listed item was put on the table before noon?",
              "long":"Among the items listed, which one was put on the table at a time before noon?"}),
            ("Complete the statement: The object on the desk is ______.",
             {"short":"The object on the desk is ______.",
              "long":"Complete this statement by filling in the blank: The object on the desk is ______."})]
    messages=[{"role":"system","content":system}]
    for original,edited in examples:
        messages.extend([{"role":"user","content":"Copyedit this quoted question, preserving its meaning:\n<question_text>"+original+"</question_text>"},
                         {"role":"assistant","content":json.dumps(edited,ensure_ascii=False)}])
    if r["language"]=="ko":
        example="명제 1 | 상자 X의 모든 물건은 빨갛다. 명제 2 | 상자 Y에는 파란 물건이 없다."
        edits={"short":"명제 1 | 상자 X 물건은 모두 빨갛다. 명제 2 | 상자 Y에 파란 물건은 없다.",
               "long":"명제 1 | 상자 X 안에 들어 있는 물건은 하나하나 모두 빨간색이다. 명제 2 | 상자 Y 안에는 파란색인 물건이 하나도 존재하지 않는다."}
    else:
        example="Statement 1 | Every item in box X is red. Statement 2 | No item in box Y is blue."
        edits={"short":"Statement 1 | All box X items are red. Statement 2 | Box Y has no blue items.",
               "long":"Statement 1 | Each of the items that are in box X is red in color. Statement 2 | There is no item in box Y that is blue in color."}
    messages.extend([{"role":"user","content":"Copyedit this quoted text, keeping exactly the same two statements:\n<question_text>"+example+"</question_text>"},
                     {"role":"assistant","content":json.dumps(edits,ensure_ascii=False)}])
    labels=sorted(set(re.findall(r"(?:Statement|명제)\s*\d+",r["original"],flags=re.I)))
    structural=(" Keep exactly the original statement labels "+json.dumps(labels,ensure_ascii=False)+
                ". Do not add a third statement, conclusion, explanation, or a question evaluating just one statement.") if labels else ""
    instruction=(f"Copyedit the quoted text in {language}. Do not answer it. "
        f"Short target: {r['short_target_min']}–{r['short_target_max']} question tokens. "
        f"Long target: {r['long_target_min']}–{r['long_target_max']} question tokens. "
        "Preserving meaning takes priority over hitting these approximate lengths. "
        "Keep blanks, lists of statements and mathematical expressions. Do not fill any blank. "
        "Lengthen through wording only, without explanations or new facts. "+structural+
        'Return {"short":"rewritten question text", "long":"rewritten question text"}.\n\n'
        "<question_text>\n"+r["original"]+"\n</question_text>")
    messages.append({"role":"user","content":instruction})
    return messages


def structure_flags(original,variants):
    flags=[]
    labels=set(re.findall(r"(?:Statement|명제)\s*\d+",original,flags=re.I))
    original_han=set(re.findall(r"[\u3400-\u4dbf\u4e00-\u9fff]",original))
    for name,text in variants.items():
        new=set(re.findall(r"(?:Statement|명제)\s*\d+",text,flags=re.I))
        if labels and new!=labels:
            flags.append(name+":statement_labels_changed")
        if re.search(r"_{2,}",original) and not re.search(r"_{2,}",text):
            flags.append(name+":blank_removed")
        if "?" in original and "?" not in text:
            flags.append(name+":question_mark_removed")
        if set(re.findall(r"[\u3400-\u4dbf\u4e00-\u9fff]",text))-original_han:
            flags.append(name+":new_Han_ideographs_check_language")
    return ";".join(flags)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--limit",type=int)
    parser.add_argument("--retry-errors",action="store_true",help="Explicitly retry previously failed draft generations")
    args=parser.parse_args()
    generator=load_json(ROOT/"configs/paraphrase-generator.frozen.json")
    model_id=generator["model"]
    args.precision=generator["precision"]
    model_revision=load_json(ROOT/"manifests/access.json")["models"][model_id]["revision"]
    path=ROOT/"manifests/paraphrase_review.csv"
    review=pd.read_csv(path,keep_default_na=False)
    out=ROOT/"results/paraphrase_drafts/v3"
    out.mkdir(parents=True,exist_ok=True)
    pending=[]
    reconciled=False
    for i,r in review.iterrows():
        key=digest([r.sample_id,r.language,r.original,DRAFT_VERSION,model_id,model_revision,args.precision])
        artifact=out/(key+".json")
        if artifact.exists():
            data=load_json(artifact)
            if not str(r.approved).strip() and not str(r.short_variant).strip() and not str(r.long_variant).strip():
                for col in ["short_variant","long_variant","short_actual_tokens","long_actual_tokens","draft_generator","draft_protocol","draft_structure_flags"]:
                    review.loc[i,col]=data[col]
                if str(review.loc[i,"reason"]).strip() in ["","Draft creation and human review pending"]:
                    review.loc[i,"reason"]="Unreviewed local draft recovered from durable artifact; human review pending"
                reconciled=True
            continue
        if (out/(key+"-error.json")).exists() and not args.retry_errors:
            continue
        if str(r.approved).strip() or str(r.short_variant).strip() or str(r.long_variant).strip():
            continue
        pending.append((i,r.to_dict(),artifact))
    pending.sort(key=lambda x:(x[1]["sample_id"],x[1]["language"]))
    if args.limit:
        pending=pending[:args.limit]
    if reconciled:
        tmp=path.with_suffix(".csv.tmp")
        review.to_csv(tmp,index=False)
        tmp.replace(path)
    if not pending:
        print("No new draft generation required; existing artifacts/human fields preserved",flush=True)
        return
    run_id=time.strftime("%Y%m%dT%H%M%SZ",time.gmtime())+"-paraphrase-draft"
    log=ROOT/f"results/logs/{run_id}.jsonl"
    with gpu_lock(),Monitor(log):
        free,_=torch.cuda.mem_get_info()
        if free<generator["required_budget_bytes"]:
            raise RuntimeError("Current free GPU memory is below the frozen authoring safety budget; no blind load")
        model,metadata=load_model(model_id,args.precision)
        tok,_=tokenizer_for(model_id)
        length_tok,length_revision=tokenizer_for(LENGTH_MODEL)
        atomic_json(out/(run_id+"-metadata.json"),{**metadata,
            "run_id":run_id,"pending_rows":len(pending),
            "draft_protocol":DRAFT_VERSION,"options_and_gold_shown":False,
            "length_tokenizer_model":LENGTH_MODEL,"length_tokenizer_revision":length_revision,
            "task":"Draft generation only, not core forced-choice inference", "seed":42,
            "do_sample":False,"use_cache":True,"max_new_tokens":1024,
            "review_expected_date":"2026-11-30","approval_policy":"No automatic human approval; model-generated drafts may be invalid"})
        run_started=time.perf_counter()
        generated_tokens=0
        succeeded=failed=0
        for count,(i,r,artifact) in enumerate(pending,1):
            language={"en":"English","ko":"Korean"}[r["language"]]
            prompt=tok.apply_chat_template(draft_messages(r,language),tokenize=False,add_generation_prompt=True)
            tokens=tok(prompt,return_tensors="pt",add_special_tokens=False).to("cuda")
            start=time.perf_counter()
            text=""
            try:
                with torch.inference_mode():
                    result=model.generate(**tokens,do_sample=False,max_new_tokens=1024,use_cache=True,
                                          temperature=None,top_p=None,top_k=None,pad_token_id=tok.pad_token_id)
                generated_tokens+=int(result.shape[1]-tokens.input_ids.shape[1])
                text=tok.decode(result[0,tokens.input_ids.shape[1]:],skip_special_tokens=True)
                match=re.search(r"\{.*\}",text,flags=re.S)
                parsed=json.loads(match.group(0) if match else text)
                if not all(isinstance(parsed.get(k),str) and parsed[k].strip() for k in ["short","long"]):
                    raise ValueError("Missing/invalid draft fields")
                data={"sample_id":r["sample_id"],"language":r["language"],"original":r["original"],
                      "prompt":prompt,"prompt_hash":digest(prompt),"raw_generation":text,
                      "short_variant":parsed["short"],"long_variant":parsed["long"],
                      "short_actual_tokens":len(length_tok.encode(parsed["short"],add_special_tokens=False)),
                      "long_actual_tokens":len(length_tok.encode(parsed["long"],add_special_tokens=False)),
                      "runtime_seconds":time.perf_counter()-start,"status":"unreviewed_local_draft", "approved":False,
                      "model_revision":metadata["revision"],"precision":args.precision,"run_id":run_id,
                      "draft_protocol":DRAFT_VERSION,"options_and_gold_shown":False,
                      "draft_generator":model_id+"@"+metadata["revision"]+"/"+args.precision,
                      "draft_structure_flags":structure_flags(r["original"],{"short":parsed["short"],"long":parsed["long"]})}
                atomic_json(artifact,data)
                succeeded+=1
                # Reload before merging, so a human's intervening edits are never overwritten.
                current=pd.read_csv(path,keep_default_na=False)
                mask=current.sample_id.eq(r["sample_id"])&current.language.eq(r["language"])
                j=current.index[mask][0]
                if (not str(current.loc[j,"approved"]).strip() and not str(current.loc[j,"short_variant"]).strip()
                        and not str(current.loc[j,"long_variant"]).strip()):
                    for col in ["short_variant","long_variant","short_actual_tokens","long_actual_tokens","draft_generator","draft_protocol","draft_structure_flags"]:
                        current.loc[j,col]=data[col]
                    if str(current.loc[j,"reason"]).strip() in ["","Draft creation and human review pending"]:
                        current.loc[j,"reason"]=f"Unreviewed local Qwen {args.precision.upper()} draft; human review expected 2026-11-30; do not approve automatically"
                    tmp=path.with_suffix(".csv.tmp")
                    current.to_csv(tmp,index=False)
                    tmp.replace(path)
            except Exception as e:
                failed+=1
                event(log,kind="draft_error",sample_id=r["sample_id"],language=r["language"],error_type=type(e).__name__,error=str(e))
                # Explicit error artifact, without inserting missing text or claiming review.
                atomic_json(out/(artifact.stem+"-error.json"),{"sample_id":r["sample_id"],"language":r["language"],"error":str(e),"run_id":run_id,"prompt":prompt,"raw_generation":text})
                if isinstance(e,torch.cuda.OutOfMemoryError):
                    raise RuntimeError("Draft generation OOM; saved drafts preserved. Explicitly inspect before retrying.") from e
            if count%10==0 or count==len(pending):
                elapsed=time.perf_counter()-run_started
                print(f"Unreviewed draft generation: {count}/{len(pending)}; {elapsed:.1f}s; {generated_tokens/elapsed:.2f} generated tokens/s",flush=True)
                event(log,kind="draft_progress",attempted=count,total=len(pending),elapsed_seconds=elapsed,
                      generated_tokens=generated_tokens,precision=args.precision,
                      peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved())
        event(log,kind="draft_finish",attempted=len(pending),succeeded=succeeded,failed=failed,
              elapsed_seconds=time.perf_counter()-run_started,generated_tokens=generated_tokens,
              peak_allocated_bytes=torch.cuda.max_memory_allocated(),
              peak_reserved_bytes=torch.cuda.max_memory_reserved())


if __name__=="__main__":
    main()
