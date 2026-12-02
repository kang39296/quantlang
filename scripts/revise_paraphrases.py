"""Create the current human-review worklist with hard tokenizer constraints.

Reuses eligible committed text in memory, never restores obsolete inference.
Each candidate has a bounded, resumable generation state; no automatic approval.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import subprocess
import time
from pathlib import Path

import pandas as pd
import torch

from quantlang import ROOT
from quantlang.inference import Monitor, gpu_lock, load_model
from quantlang.io import atomic_json, digest, event, freeze_json, load_json
from quantlang.paraphrase_constraints import REVISION, assess_variant, token_bounds
from quantlang.prompts import tokenizer_for

MODEL = "Qwen/Qwen2.5-3B-Instruct"
WORKLIST = ROOT / "manifests/paraphrase_review.next.csv"
STATE = ROOT / "results/paraphrase_drafts/current"
MAX_ATTEMPTS = 6


def source_rows():
    selected = set(load_json(ROOT / "manifests/splits.json")["paraphrase"])
    frame = pd.read_parquet(ROOT / "data/aligned.parquet")
    frame = frame[frame.sample_id.isin(selected) & frame.language.isin(["en", "ko"])]
    assert len(frame) == len(selected) * 2 and not frame.duplicated(["sample_id", "language"]).any()
    return frame.sort_values(["sample_id", "language"]).to_dict("records")


def row_key(source):
    return digest([REVISION, source["sample_id"], source["language"], source["question"],
                   *[source["option_" + a] for a in "abcd"], source["answer"]])


def seed_candidates():
    result = subprocess.run(["git", "show", "HEAD:manifests/paraphrase_review.csv"],
                            cwd=ROOT, capture_output=True, text=True)
    if result.returncode:
        return {}
    return {(r["sample_id"], r["language"]): r for r in csv.DictReader(io.StringIO(result.stdout))}


def initialize(tok, sources, reuse_git):
    STATE.mkdir(parents=True, exist_ok=True)
    generator = load_json(ROOT / "configs/paraphrase-generator.frozen.json")
    freeze_json(ROOT / "configs/paraphrase-revision.frozen.json", {
        "revision": REVISION, "length_model": MODEL,
        "length_model_revision": load_json(ROOT / "manifests/access.json")["models"][MODEL]["revision"],
        "source_rows_hash": digest(sources), "selected_ids": len(sources) // 2,
        "languages": ["en", "ko"], "short_ratio": [.70, .85], "long_ratio": [1.30, 1.60],
        "integer_bounds": "ceil(lower*n) through floor(upper*n)",
        "serialized_order": "short < original < long", "max_generation_attempts_per_variant": MAX_ATTEMPTS,
        "generation_batch_size": 2, "generator": generator["model"], "generator_revision": generator["revision"],
        "generation_precision": generator["precision"], "sampling": False, "seed": 42,
        "selection": "same frozen 200 IDs, no replacements, no outcome access or performance filtering",
        "review": "explicit human review required; no automatic semantic approval",
        "study_status": "revised protocol established after earlier outcomes; report as a revised exploratory experiment",
        "failure_policy": "bounded failures remain unresolved and block inference; no silent exclusion",
        "retention": "one current candidate state per source row; superseded candidate text overwritten",
    })
    seeds = seed_candidates() if reuse_git else {}
    for source in sources:
        path = STATE / (row_key(source) + ".json")
        if path.exists():
            data = load_json(path)
            if data["source_hash"] != digest(source) or data["revision"] != REVISION:
                raise ValueError("Current candidate state source/protocol mismatch")
            for variant, state in data["variants"].items():
                state["checks"] = assess_variant(tok, source, state["text"], variant)
            atomic_json(path, data)
            continue
        old = seeds.get((source["sample_id"], source["language"]), {})
        expected_options = [source["option_" + a] for a in "abcd"]
        if old and (old["original"] != source["question"] or json.loads(old["options_json"]) != expected_options
                    or old["gold_answer"] != source["answer"]):
            raise ValueError("Committed candidate source differs from canonical dataset")
        data = {"revision": REVISION, "source_hash": digest(source), "sample_id": source["sample_id"],
                "language": source["language"], "variants": {}}
        for variant in ["short", "long"]:
            text = old.get(variant + "_variant", "")
            check = assess_variant(tok, source, text, variant)
            data["variants"][variant] = {"text": text if check["eligible"] else "", "attempts": 0,
                "origin": "reused_committed_candidate" if check["eligible"] else "pending_generation",
                "checks": check if check["eligible"] else assess_variant(tok, source, "", variant)}
        atomic_json(path, data)


def export(tok, sources):
    existing = {}
    flag_path=ROOT/'manifests/paraphrase-source-flags.json'
    human_notes=load_json(flag_path)['notes_by_id'] if flag_path.exists() else {}
    if WORKLIST.exists():
        existing = {(r["sample_id"], r["language"]): r
                    for r in pd.read_csv(WORKLIST, keep_default_na=False).to_dict("records")}
    rows = []
    ready = exhausted = 0
    for source in sources:
        state = load_json(STATE / (row_key(source) + ".json"))
        n = len(tok.encode(source["question"], add_special_tokens=False))
        old = existing.get((source["sample_id"], source["language"]), {})
        row = {"sample_id": source["sample_id"], "language": source["language"], "original": source["question"],
               "options_json": json.dumps([source["option_" + a] for a in "abcd"], ensure_ascii=False),
               "gold_answer": source["answer"], "original_question_tokens": n}
        eligible = True
        for variant in ["short", "long"]:
            v = state["variants"][variant]
            text = old.get(variant + "_variant", v["text"]) if str(old.get("reviewer", "")).strip() else v["text"]
            check = assess_variant(tok, source, text, variant)
            low, high = token_bounds(n, variant)
            row.update({variant + "_target_min": low, variant + "_target_max": high,
                        variant + "_variant": text, variant + "_actual_tokens": check["question_tokens"],
                        variant + "_input_tokens": check["input_tokens"],
                        variant + "_checks": ";".join(check["issues"]), variant + "_attempts": v["attempts"]})
            eligible &= check["eligible"]
            exhausted += int(not check["eligible"] and v["attempts"] >= MAX_ATTEMPTS)
        row["original_input_tokens"] = state["variants"]["short"]["checks"]["original_input_tokens"]
        row["machine_status"] = "ready_for_human_review" if eligible else "generation_or_edit_required"
        row["draft_protocol"] = REVISION
        row["ai_precheck_status"] = state.get("editor_precheck", {}).get("semantic_status", "pending")
        row["ai_precheck_reason"] = state.get("editor_precheck", {}).get("reason", "")
        row["human_review_note_ko"] = human_notes.get(source['sample_id'], '') if row['ai_precheck_status']=='uncertain' else ''
        row["ai_peer_reviewed"] = state.get("editor_precheck", {}).get("peer_reviewed", False)
        for field in ["reviewer", "reviewer_2", "semantic_equivalence", "answer_preserved", "hint_added", "approved", "reason"]:
            row[field] = old.get(field, "")
        options = json.loads(row["options_json"])
        row["source_duplicate_option_flag"] = len({s.strip() for s in options}) < 4
        rows.append(row)
        ready += int(eligible)
    tmp = WORKLIST.with_suffix('.csv.tmp')
    pd.DataFrame(rows).to_csv(tmp, index=False)
    tmp.replace(WORKLIST)
    status = {"revision": REVISION, "expected_rows": len(rows), "mechanically_ready_rows": ready,
              "status": "ready_for_human_review" if ready==len(rows) else "preparation_in_progress",
              "unresolved_rows": len(rows) - ready, "exhausted_variants": exhausted,
              "source_ambiguous_rows":sum(r['ai_precheck_status']=='uncertain' for r in rows),
              "source_ambiguous_ids":len({r['sample_id'] for r in rows if r['ai_precheck_status']=='uncertain'}),
              "human_approved_rows": sum(str(r["approved"]).lower() == "true" for r in rows),
              "inference_permitted": False}
    atomic_json(ROOT / "results/paraphrase-draft-status.json", status)
    return status


def promote(tok, sources):
    """Replace active text only after complete, independently checked staging."""
    if not WORKLIST.exists():
        raise ValueError('No staged replacement exists')
    frame=pd.read_csv(WORKLIST,keep_default_na=False)
    expected={(s['sample_id'],s['language']):s for s in sources}
    if frame.duplicated(['sample_id','language']).any() or set(zip(frame.sample_id,frame.language))!=set(expected):
        raise ValueError('Staged source coverage differs')
    from quantlang.interventions import validate_review_original
    from quantlang.paraphrase_constraints import require_pair
    measured=[]
    for row in frame.to_dict('records'):
        source=expected[(row['sample_id'],row['language'])]
        validate_review_original(row,source)
        checks=require_pair(tok,source,row['short_variant'],row['long_variant'])
        measured.append({'language':row['language'],'sample_id':row['sample_id'],
                         'short_target_met':checks['short']['eligible'],'long_target_met':checks['long']['eligible'],
                         'short_question_tokens':checks['short']['question_tokens'],
                         'long_question_tokens':checks['long']['question_tokens'],
                         'original_question_tokens':checks['short']['original_question_tokens'],
                         'short_input_tokens':checks['short']['input_tokens'],
                         'original_input_tokens':checks['short']['original_input_tokens'],
                         'long_input_tokens':checks['long']['input_tokens'],
                         'long_minus_short_input_tokens':checks['long']['input_tokens']-checks['short']['input_tokens']})
        if row.get('ai_precheck_status') not in ['prechecked','uncertain']:
            raise ValueError('Staged row still lacks editorial precheck')
        if str(row.get('ai_peer_reviewed','')).lower()!='true':
            raise ValueError('Staged row still lacks independent peer precheck')
        if any(str(row[field]).strip() for field in ['reviewer','approved','semantic_equivalence','answer_preserved','hint_added']):
            raise ValueError('Do not overwrite human decisions during promotion')
    target=ROOT/'manifests/paraphrase_review.csv'
    if target.exists():
        active=pd.read_csv(target,keep_default_na=False)
        if any(active[field].astype(str).str.strip().ne('').any() for field in ['reviewer','approved'] if field in active):
            raise ValueError('Existing human work must be preserved before replacing active text')
    WORKLIST.replace(target)
    from quantlang.human_review import reviewed_hash
    atomic_json(ROOT/'manifests/paraphrase-revision-ready.json',{
        'revision':REVISION,'rows':len(frame),'mechanically_ready_rows':len(frame),
        'prepared_worklist_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),
        'prepared_text_hash':digest([reviewed_hash(row) for row in frame.to_dict('records')]),
        'editor_precheck_counts':frame.ai_precheck_status.value_counts().to_dict(),
        'human_validated':False,'inference_permitted':False,
    })
    measured=pd.DataFrame(measured)
    summary=measured.groupby('language').agg(
        N_rows=('sample_id','size'),short_target_met_rate=('short_target_met','mean'),
        long_target_met_rate=('long_target_met','mean'),
        short_question_tokens_mean=('short_question_tokens','mean'),
        original_question_tokens_mean=('original_question_tokens','mean'),
        long_question_tokens_mean=('long_question_tokens','mean'),
        short_input_tokens_mean=('short_input_tokens','mean'),
        original_input_tokens_mean=('original_input_tokens','mean'),
        long_input_tokens_mean=('long_input_tokens','mean'),
        long_minus_short_input_tokens_mean=('long_minus_short_input_tokens','mean'),
        long_minus_short_input_tokens_min=('long_minus_short_input_tokens','min'))
    table_path=ROOT/'results/tables/paraphrase-input-validation.csv'
    table_path.parent.mkdir(parents=True,exist_ok=True)
    summary.to_csv(table_path)
    print('Validated replacement promoted atomically; explicit human review is pending.',flush=True)


def collect_editor(tok, sources):
    directory=STATE/'editor-review'
    by_key={(s['sample_id'],s['language']):s for s in sources}
    updates={}
    for part in range(3):
        inputs=[json.loads(line) for line in (directory/f'input-{part}.jsonl').read_text().splitlines() if line.strip()]
        outputs=[json.loads(line) for line in (directory/f'output-{part}.jsonl').read_text().splitlines() if line.strip()]
        expected={(r['source']['sample_id'],r['source']['language']):r for r in inputs}
        actual={(r['sample_id'],r['language']):r for r in outputs}
        if len(expected)!=len(inputs) or len(actual)!=len(outputs) or set(actual)!=set(expected) or set(actual)&set(updates):
            raise ValueError(f'Editor partition {part} coverage differs')
        for key,output in actual.items():
            source=by_key[key];original=expected[key]
            if source!=original['source'] or output['source_text_hash']!=original['text_hash']:
                raise ValueError('Editor input identity differs from canonical source')
            if output['semantic_status'] not in ['prechecked','uncertain']:
                raise ValueError('Unsupported editorial precheck status')
            if output['semantic_status']=='uncertain' and not str(output.get('reason','')).strip():
                raise ValueError('Uncertainty needs an explicit reason')
            checks={v:assess_variant(tok,source,output[v],v) for v in ['short','long']}
            attempts=output.get('editorial_attempts',{})
            if any(not isinstance(attempts.get(v),int) or not 0<=attempts[v]<=6 for v in ['short','long']):
                raise ValueError('Bounded editorial proposal counts missing')
            updates[key]=(output,checks,part)
    if set(updates)!=set(by_key):
        raise ValueError('Editorial precheck lacks complete frozen selection')
    peer_actors={0:'revise_precheck_c',1:'revise_precheck_c',2:'revise_precheck_b'}
    for part in range(3):
        peer_input=[json.loads(line) for line in (directory/f'peer-input-{part}.jsonl').read_text().splitlines() if line.strip()]
        peer=load_json(directory/f'peer-review-{part}.json')
        if peer.get('reviewed_rows')!=len(peer_input) or not isinstance(peer.get('issues'),list):
            raise ValueError('Incomplete peer review')
        peer_by_key={(r['source']['sample_id'],r['source']['language']):r for r in peer_input}
        partition_keys={key for key,(_,_,editor_part) in updates.items() if editor_part==part}
        if len(peer_by_key)!=len(peer_input) or set(peer_by_key)!=partition_keys:
            raise ValueError('Peer input does not cover the exact editorial partition')
        for key,original in peer_by_key.items():
            output,checks,_=updates[key]
            expected_hash=digest({k:original[k] for k in ['source','short','long']})
            if (original['source']!=by_key[key] or original['candidate_hash']!=expected_hash
                    or any(output[v]!=original[v] for v in ['short','long'])):
                raise ValueError('Peer-reviewed candidate identity changed')
            output['peer_reviewer']=peer_actors[part]
        for issue in peer['issues']:
            key=(issue['sample_id'],issue['language'])
            if key not in peer_by_key or issue['candidate_hash']!=peer_by_key[key]['candidate_hash']:
                raise ValueError('Peer issue refers to a different candidate')
            output,checks,_=updates[key]
            suggestion=issue.get('suggested_text')
            has_repair=isinstance(suggestion,str) and bool(suggestion.strip()) and issue.get('variant') in ['short','long']
            if has_repair:
                variant=issue['variant'];check=assess_variant(tok,by_key[key],suggestion,variant)
                if not check['eligible']:
                    raise ValueError('Peer correction fails hard input constraints')
                output[variant]=suggestion;checks[variant]=check
                output.setdefault('peer_corrections',[]).append({'variant':variant,'reason':issue['reason'],
                                                               'suggestion_author':issue.get('suggestion_author',peer_actors[part]),
                                                               'replacement_hash':digest(suggestion)})
            if not has_repair or issue.get('severity')=='uncertain':
                output['semantic_status']='uncertain'
                output['reason']='; '.join(filter(None,[output.get('reason',''),issue['reason']]))
    for key,(output,checks,part) in updates.items():
        path=STATE/(row_key(by_key[key])+'.json');state=load_json(path)
        for variant in ['short','long']:
            state['variants'][variant]={
                'text':output[variant], 'attempts':state['variants'][variant]['attempts'],
                'editorial_attempts':output['editorial_attempts'][variant], 'checks':checks[variant],
                'origin':'Codex editorial precheck', 'editor_partition':part,
                'editor_input_text_hash':output['source_text_hash']}
        state['editor_precheck']={'semantic_status':output['semantic_status'],'reason':output.get('reason',''),
                                 'partition':part,'human_validated':False,'peer_reviewed':True,
                                 'peer_reviewer':output['peer_reviewer'],
                                 'peer_corrections':output.get('peer_corrections',[])}
        atomic_json(path,state)
    status=export(tok,sources)
    print(json.dumps(status),flush=True)


def messages(source, variant, prior):
    n = prior["checks"]["original_question_tokens"]
    low, high = token_bounds(n, variant)
    attempt = prior["attempts"]
    goals = [(low + high) // 2, low, high, min(high, low + 1), max(low, high - 1), (low + high) // 2]
    language = {"en": "English", "ko": "Korean"}[source["language"]]
    system = ("You are a careful question copyeditor. Rewrite only the quoted question, in its original language. "
              "Never answer or solve it. Preserve ALL facts, conditions, quantifiers, negations, numbers, units, "
              "formulas, blanks and numbered statements. Do not add examples, explanations, hints, conclusions or facts. "
              "An unfinished sentence must remain unfinished, so its original multiple-choice options can complete it. "
              "Preserve a final colon. Output only the rewritten question text, without JSON, quotes, headings or commentary.")
    request = (f"Write a {variant} version in {language}. The ORIGINAL has {n} Qwen tokens. "
               f"The revised question MUST contain {low} to {high} Qwen tokens. Aim for {goals[attempt]} tokens. "
               + ("Compress wording while retaining every condition. " if variant == "short" else
                  "Expand wording through equivalent phrasing; do not introduce new information. ")
               + "Keep every numeric literal and any question mark.\n<original_question>\n"
               + source["question"] + "\n</original_question>")
    if prior["text"]:
        request += ("\nYour previous attempt had " + str(prior["checks"]["question_tokens"]) + " tokens; issues: "
                    + ", ".join(prior["checks"]["issues"]) + ". Revise it to satisfy the requested range "
                    "while preserving ALL original information.\n<previous_attempt>\n" + prior["text"] + "\n</previous_attempt>")
    if source["language"] == "ko":
        examples = [
            ("인용된 질문만 짧게 고쳐 쓰시오. 답하지 마시오.\n<original_question>정오 전에 탁자 위에 놓인 물건은 무엇인가?</original_question>",
             "정오 전 탁자에 놓인 물건은?"),
            ("다음 미완성 문장만 길게 고쳐 쓰시오. 선택지를 대신 쓰지 마시오.\n<original_question>책상 위에 놓인 물건은:</original_question>",
             "책상 위에 놓여 있는 물건이 무엇인지를 나타내는 것은:"),
            ("인용된 문장의 빈칸을 유지하여 길게 고쳐 쓰시오.\n<original_question>그 상자의 색은 ____이다.</original_question>",
             "그 상자가 어떤 색인지를 나타내는 말은 ____이다."),
        ]
    else:
        examples = [
            ("Shorten only the quoted question. Never answer it.\n<original_question>Which of the listed objects was placed on the table before noon?</original_question>",
             "Which listed object was put on the table before noon?"),
            ("Lengthen only the unfinished stem. Never complete it with an answer.\n<original_question>The object on the desk is:</original_question>",
             "The object that is situated on the desk can be described as:"),
            ("Lengthen the quoted sentence while leaving its blank empty.\n<original_question>The color of the box is ____.</original_question>",
             "The word that indicates what color the box has is ____."),
        ]
    result = [{"role": "system", "content": system}]
    for user, assistant in examples:
        result.extend([{"role": "user", "content": user}, {"role": "assistant", "content": assistant}])
    return result + [{"role": "user", "content": request}]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--reuse-git-seeds', action='store_true')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--promote', action='store_true')
    parser.add_argument('--collect-editor', action='store_true')
    parser.add_argument('--max-jobs', type=int)
    args = parser.parse_args()
    tok, _ = tokenizer_for(MODEL)
    sources = source_rows()
    if not WORKLIST.exists() and (ROOT/'manifests/paraphrase_review.csv').exists():
        active=pd.read_csv(ROOT/'manifests/paraphrase_review.csv',keep_default_na=False)
        if 'draft_protocol' in active and set(active.draft_protocol)=={REVISION}:
            print('Current replacement already promoted; existing human work preserved.',flush=True)
            return
    if args.collect_editor:
        collect_editor(tok,sources)
        return
    if args.promote:
        promote(tok,sources)
        return
    initialize(tok, sources, args.reuse_git_seeds)
    status = export(tok, sources)
    print(json.dumps(status), flush=True)
    if args.prepare_only:
        return
    generator = load_json(ROOT / 'configs/paraphrase-generator.frozen.json')
    run_id = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()) + '-paraphrase-revision'
    log = ROOT / f'results/logs/{run_id}.jsonl'
    processed = 0
    started = time.perf_counter()
    with gpu_lock(), Monitor(log):
        if torch.cuda.mem_get_info()[0] < generator['required_budget_bytes']:
            raise RuntimeError('Insufficient free memory for the existing isolated authoring model')
        model, meta = load_model(generator['model'], generator['precision'])
        author_tok, _ = tokenizer_for(generator['model'])
        atomic_json(STATE / 'generator-metadata.json', {**meta, 'protocol_revision': REVISION, 'run_id': run_id,
                    'options_and_gold_shown': False, 'max_attempts': MAX_ATTEMPTS, 'batch_size': 2,
                    'generation_use_cache':True,
                    'script_sha256': __import__('hashlib').sha256(Path(__file__).read_bytes()).hexdigest()})
        while True:
            jobs = []
            for source in sources:
                path = STATE / (row_key(source) + '.json')
                state = load_json(path)
                for variant in ['short', 'long']:
                    v = state['variants'][variant]
                    if not v['checks']['eligible'] and v['attempts'] < MAX_ATTEMPTS:
                        jobs.append((source, variant, path, v))
            jobs.sort(key=lambda j: (j[3]['attempts'], j[3]['checks']['original_question_tokens'], j[0]['sample_id'], j[0]['language'], j[1]))
            if args.max_jobs is not None:
                jobs = jobs[:max(0, args.max_jobs - processed)]
            if not jobs:
                break
            batch = jobs[:2]
            prompts = [author_tok.apply_chat_template(messages(s, v, old), tokenize=False, add_generation_prompt=True)
                       for s, v, _, old in batch]
            inputs = author_tok(prompts, return_tensors='pt', padding=True, add_special_tokens=False).to('cuda')
            maximum = max(token_bounds(old['checks']['original_question_tokens'], v)[1] for _, v, _, old in batch)
            maximum = min(1200, max(64, maximum + 64))
            with torch.inference_mode():
                output = model.generate(**inputs, do_sample=False, max_new_tokens=maximum, use_cache=True,
                    temperature=None, top_p=None, top_k=None, pad_token_id=author_tok.pad_token_id)
            texts = author_tok.batch_decode(output[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
            for batch_index, ((source, variant, path, prior), text) in enumerate(zip(batch, texts)):
                text = text.strip()
                state = load_json(path)
                check = assess_variant(tok, source, text, variant)
                state['variants'][variant] = {'text': text, 'attempts': prior['attempts'] + 1,
                    'checks': check, 'origin': 'local_revised_generation', 'run_id': run_id,
                    'authoring_prompt': prompts[batch_index], 'prompt_hash': digest(prompts[batch_index])}
                atomic_json(path, state)
                event(log, kind='revision_candidate', sample_id=source['sample_id'], language=source['language'],
                      variant=variant, attempt=prior['attempts'] + 1, eligible=check['eligible'],
                      actual_tokens=check['question_tokens'], issues=check['issues'])
            processed += len(batch)
            status = export(tok, sources)
            print(json.dumps({'processed': processed, 'elapsed_seconds': round(time.perf_counter()-started, 1),
                'peak_allocated_GiB': round(torch.cuda.max_memory_allocated()/2**30, 3), **status}), flush=True)
        event(log, kind='revision_finish', processed=processed, elapsed_seconds=time.perf_counter()-started, **status)


if __name__ == '__main__':
    main()
