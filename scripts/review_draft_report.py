"""Describe draft coverage and token-target misses; never approve or filter text."""
import argparse
import pandas as pd

from quantlang import ROOT
from quantlang.analysis import table
from quantlang.io import atomic_json,digest,load_json
from draft_paraphrases import structure_flags

parser=argparse.ArgumentParser()
parser.add_argument("--refresh-flags",action="store_true",help="After generation, refresh only automatic structural/language flags")
args=parser.parse_args()
path=ROOT/"manifests/paraphrase_review.csv"
review=pd.read_csv(path,keep_default_na=False)
ai_evidence_path=ROOT/"manifests/paraphrase-ai-review.json"
if args.refresh_flags and ai_evidence_path.exists():
    raise ValueError("AI evidence is frozen: do not rewrite its source CSV metadata; run the read-only report without --refresh-flags")
if ai_evidence_path.exists():
    # CSV token columns retain authoring-stage provenance; recalculate current
    # text counts for this report without changing frozen source metadata.
    from quantlang.prompts import tokenizer_for
    tok,_=tokenizer_for("Qwen/Qwen2.5-3B-Instruct")
    for variant in ["short","long"]:
        review[variant+"_actual_tokens"]=[len(tok.encode(s,add_special_tokens=False)) for s in review[variant+"_variant"]]
has_pair=review.short_variant.str.strip().ne("")&review.long_variant.str.strip().ne("")
known_failed=set()
failure_path=ROOT/"manifests/paraphrase-known-authoring-failures.json"
if failure_path.exists():
    for item in load_json(failure_path)["rows"]:
        indices=review.index[review.sample_id.eq(item["sample_id"])&review.language.eq(item["language"])]
        for i in indices:
            if any(digest(review.loc[i,v+"_variant"])==h for v,h in item["bad_variant_hashes"].items()):
                known_failed.add(i)
if args.refresh_flags:
    for i,r in review[has_pair].iterrows():
        review.loc[i,"draft_structure_flags"]=structure_flags(r.original,{"short":r.short_variant,"long":r.long_variant})
        review.loc[i,"automatic_flag_version"]="structure-and-new-Han-v1"
        review.loc[i,"draft_machine_status"]="known_authoring_failure_manual_rewrite_required" if i in known_failed else "unreviewed_human_check_required"
    temporary=path.with_suffix(".csv.tmp")
    review.to_csv(temporary,index=False)
    temporary.replace(path)
decisions=review.approved.astype(str).str.strip().str.lower()
decided=decisions.isin(["true","false","yes","no","1","0"])
approved=decisions.isin(["true","yes","1"])
rows=[]
for language,part in review.groupby("language"):
    for variant in ["short","long"]:
        has_text=part[variant+"_variant"].str.strip().ne("")
        actual=pd.to_numeric(part.loc[has_text,variant+"_actual_tokens"],errors="raise")
        original=pd.to_numeric(part.loc[has_text,"original_question_tokens"],errors="raise")
        minimum=pd.to_numeric(part.loc[has_text,variant+"_target_min"],errors="raise")
        maximum=pd.to_numeric(part.loc[has_text,variant+"_target_max"],errors="raise")
        misses=(actual.lt(minimum)|actual.gt(maximum))
        rows.append({"language":language,"variant":variant,"expected_rows":len(part),
                     "drafted_rows":int(has_text.sum()),"target_miss_count":int(misses.sum()),
                     "mean_question_token_ratio":float((actual/original).mean()) if len(actual) else None,
                     "review_status":"Unreviewed authoring artifacts; target misses are retained, not automatic exclusions"})
table(pd.DataFrame(rows),"paraphrase-draft-token-targets")
review_protocol=load_json(ROOT/"manifests/paraphrase-review-status.json")
status={"expected_question_language_rows":len(review),"rows_with_both_drafts":int(has_pair.sum()),
        "human_decisions":int(decided.sum()),"human_approved_rows":int(approved.sum()),
        "human_review_expected_date":review_protocol.get("human_review_expected_date"),
        "human_review_available":review_protocol.get("human_review_available",True),
        "review_mode":review_protocol.get("review_mode","human"),
        "rows_still_missing_draft_pairs":int((~has_pair).sum()),
        "known_failed_authoring_rows":len(known_failed),
        "candidate_rows_excluding_known_failed_authoring":int(has_pair.sum())-len(known_failed),
        "rows_using_format_regeneration":int(review.draft_protocol.str.startswith("draft-v3-format-repair-").sum()) if "draft_protocol" in review else 0,
        "all_rows_have_explicit_human_decisions":bool(decided.all()),
        "rows_flagged_by_incomplete_structure_heuristic":int(review.draft_structure_flags.str.strip().ne("").sum()) if "draft_structure_flags" in review else None,
        "note":"This coverage report does not validate semantic equivalence or substitute for guarded paraphrase-prompts."}
repair_pointer=ROOT/"results/adversarial_repair/latest-run.txt"
if repair_pointer.exists():
    repair_run=ROOT/repair_pointer.read_text().strip()
    if (repair_run/"summary.json").exists():
        repair=load_json(repair_run/"summary.json")
        status["additional_AI_repair"]={"run":str(repair_run.relative_to(ROOT)),
            "changed_rows":repair["changed_rows_total_since_snapshot"],
            "changed_variants":repair["changed_variants_total_since_snapshot"],
            "current_priorities":repair["current_AI_row_status"],
            "human_approval":False}
if ai_evidence_path.exists():
    evidence=load_json(ai_evidence_path)
    status["ai_cross_review"]={"run":evidence["run_path"],"human_validated":False,**evidence["verification"]}
atomic_json(ROOT/"results/paraphrase-draft-status.json",status)
print(status)
print(pd.DataFrame(rows).to_string(index=False))
