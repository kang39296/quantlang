"""Apply recorded C edits and stage a bounded, blinded A/B re-review round.

No semantic decisions are generated here. C must have authored exact edits or
evidence-based adjudications at the requested round. Human/source fields stay
unchanged. Replaying the same completed staging operation is idempotent.
"""
import argparse
import csv
import hashlib
import io
import json
import os
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from quantlang import ROOT
from quantlang.ai_review import TEXT_FIELDS,text_hash


def jsonl(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def key(row):
    return row["sample_id"],row["language"]


def immutable(path,content):
    if path.exists():
        if path.read_text()!=content:
            raise ValueError(f"Refusing changed round input: {path}")
    else:
        with path.open("x") as stream:
            stream.write(content)


def prepare(run,round_number,root=ROOT):
    run=Path(run).resolve();root=Path(root).resolve()
    if not run.is_relative_to(root) or round_number not in [1,2]:
        raise ValueError("Invalid run/round")
    previous={key(r):r for r in jsonl(run/f"input-a-round{round_number-1}.jsonl")}
    baseline=list(csv.DictReader((run/"worklist-before.csv").open()))
    source={key(r):r for r in baseline}
    if len(source)!=400 or len(baseline)!=400:
        raise ValueError("Invalid source coverage")
    config=json.loads((run/"run-manifest.json").read_text())
    reviewers={config["roles"][r]["agent_id"] for r in ["a","b"]}
    registered={r["agent_id"] for r in config["roles"].values()}
    edits=[r for r in jsonl(run/"edits.jsonl") if r["round"]==round_number]
    by_key={key(r):r for r in edits}
    if len(edits)!=len(by_key):
        raise ValueError("Duplicate edit at this round")
    decisions=[r for r in jsonl(run/"adjudication.jsonl") if r["round"]==round_number]
    targets=set(by_key)|{key(r) for r in decisions}
    if not targets or not targets.issubset(previous):
        raise ValueError("Empty target set or skipped previous round")
    current_path=root/"manifests/paraphrase_review.csv"
    before_bytes=current_path.read_bytes()
    rows=list(csv.DictReader(io.StringIO(before_bytes.decode())))
    current={key(r):r for r in rows}
    if len(current)!=len(rows) or set(current)!=set(source):
        raise ValueError("Current worklist coverage changed")
    for k,r in current.items():
        if set(r)!=set(source[k]) or any(r[f]!=source[k][f] for f in r if f not in {"short_variant","long_variant"}):
            raise ValueError("Protected source/human/metadata field changed")
    changed=0
    for k,edit in by_key.items():
        old=previous[k]
        fields={"short_variant","long_variant"}
        if (edit.get("author_id") not in registered-reviewers or edit.get("editor_id") not in registered-reviewers
                or edit.get("before")!={f:old[f] for f in fields} or edit.get("before_text_sha256")!=text_hash(old)):
            raise ValueError("Edit provenance/before identity mismatch")
        after=edit.get("after")
        if not isinstance(after,dict) or set(after)!=fields or not all(isinstance(v,str) and v.strip() for v in after.values()):
            raise ValueError("Edit has invalid variant text")
        new={**old,**after}
        if text_hash(new)!=edit.get("after_text_sha256") or text_hash(new)==text_hash(old):
            raise ValueError("Edit after identity mismatch")
        actual={f:current[k][f] for f in fields}
        if actual not in [edit["before"],after]:
            raise ValueError("Concurrent or unexpected variant edit; preserve it")
        if actual!=after:
            current[k].update(after);changed+=1
    staged=[]
    for k in sorted(targets):
        row={f:current[k][f] for f in TEXT_FIELDS}
        row["text_sha256"]=text_hash(row)
        if k not in by_key and row["text_sha256"]!=previous[k]["text_sha256"]:
            raise ValueError("Unrecorded text change in reassessment")
        staged.append(row)
    content="".join(json.dumps(r,ensure_ascii=False)+"\n" for r in staged)
    # Validate existing output identity before mutating the CSV.
    for label in ["a","b"]:
        p=run/f"input-{label}-round{round_number}.jsonl"
        if p.exists() and p.read_text()!=content:
            raise ValueError("Existing immutable re-review input differs")
    if changed:
        buffer=io.StringIO(newline="")
        writer=csv.DictWriter(buffer,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
        if current_path.read_bytes()!=before_bytes:
            raise ValueError("Concurrent worklist change; no overwrite")
        temporary=current_path.with_suffix(".csv.ai-round.tmp")
        with temporary.open("w",newline="") as stream:
            stream.write(buffer.getvalue());stream.flush();os.fsync(stream.fileno())
        temporary.replace(current_path)
    for label in ["a","b"]:
        immutable(run/f"input-{label}-round{round_number}.jsonl",content)
    return {"round":round_number,"recheck_rows":len(staged),"changed_rows_this_apply":changed,
            "current_worklist_sha256":hashlib.sha256(current_path.read_bytes()).hexdigest()}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--round",type=int,choices=[1,2],required=True)
    args=p.parse_args()
    print(json.dumps(prepare(args.run,args.round),ensure_ascii=False,indent=2))
