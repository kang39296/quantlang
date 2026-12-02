import hashlib
import json

import pandas as pd
from transformers import AutoTokenizer

from . import ROOT, PROTOCOL
from .io import atomic_parquet, digest, freeze_json, load_json

INSTRUCTION = "Choose the correct answer. Respond with A, B, C, or D."


def tokenizer_for(model):
    revision = load_json(ROOT / "manifests/access.json")["models"][model]["revision"]
    tok = AutoTokenizer.from_pretrained(model, revision=revision, trust_remote_code=False,
                                       local_files_only=model.startswith("google/"))
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok, revision


def user_text(row, context="", question=None):
    q = row["question"] if question is None else question
    body = (context + "\n\n" if context else "") + q
    options = "\n".join(f"{label}. {row['option_' + label.lower()]}" for label in "ABCD")
    return f"{INSTRUCTION}\n\n{body}\n{options}\nAnswer:"


def serialize(tok, row, context="", question=None):
    return tok.apply_chat_template([{"role": "user", "content": user_text(row, context, question)}],
                                   tokenize=False, add_generation_prompt=True)


def candidate_ids(tok, text):
    prefix = tok.encode(text, add_special_tokens=False)
    result = []
    for label in "ABCD":
        extended = tok.encode(text + label, add_special_tokens=False)
        if extended[:len(prefix)] != prefix or len(extended) != len(prefix) + 1:
            raise ValueError(f"Candidate {label} is not a single prefix-stable continuation")
        result.append(extended[-1])
    if len(set(result)) != 4:
        raise ValueError("Candidate tokens not distinct")
    return result


def prompt_record(tok, row, revision, model, context="", condition="original", template="none", question=None):
    text = serialize(tok, row, context, question)
    ids = tok.encode(text, add_special_tokens=False)
    labels = candidate_ids(tok, text)
    q = row["question"] if question is None else question
    qo = q + "\n" + "\n".join(f"{a}. {row['option_'+a.lower()]}" for a in "ABCD")
    provenance={"source_correction_hash":row['source_correction_hash']} if 'source_correction_hash' in row else {}
    return {**provenance,"sample_id": row["sample_id"], "subject": row["subject"], "language": row["language"],
            "answer": row["answer"], "dataset_revision": row["dataset_revision"],
            "model": model, "model_revision": revision, "tokenizer_revision": revision,
            "protocol_version": PROTOCOL, "condition": condition, "template_id": template,
            "prompt_text": text, "prompt_hash": hashlib.sha256(text.encode()).hexdigest(),
            "token_hash": digest(ids), "input_tokens": len(ids), "input_ids": ids,
            "candidate_ids": labels, "question_tokens": len(tok.encode(q, add_special_tokens=False)),
            "question_options_tokens": len(tok.encode(qo, add_special_tokens=False)),
            "template_overhead_tokens": len(ids) - len(tok.encode(qo, add_special_tokens=False)),
            "context_text": context}


def build_original(model="Qwen/Qwen2.5-3B-Instruct"):
    tok, revision = tokenizer_for(model)
    frame = pd.read_parquet(ROOT / "data/aligned.parquet")
    records = [prompt_record(tok, row, revision, model) for row in frame.to_dict("records")]
    name = model.split("/")[-1]
    out = ROOT / f"manifests/prompts-{name}-original.parquet"
    new = pd.DataFrame(records)
    if out.exists():
        old = pd.read_parquet(out)
        if old.prompt_hash.tolist() != new.prompt_hash.tolist() or old.token_hash.tolist() != new.token_hash.tolist():
            raise RuntimeError("Frozen prompt identity changed")
    else:
        atomic_parquet(out, new)
    freeze_json(ROOT / f"manifests/template-{name}.json", {
        "model": model, "revision": revision, "chat_template": tok.chat_template,
        "instruction": INSTRUCTION, "add_generation_prompt": True,
        "answer_continuations": list("ABCD"), "add_special_tokens_after_template": False,
        "candidate_ids": records[0]["candidate_ids"], "pad_token_id": tok.pad_token_id,
        "overhead_definition": "serialized total minus standalone question+marked-options token count; boundary-dependent, not additive components"})
    print("Original prompts:", len(records), "max tokens:", new.input_tokens.max(), flush=True)
    return out
