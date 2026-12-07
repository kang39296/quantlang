"""Belebele FP16/NF4 scoring on cached checkpoints, plus the tokenization pilot.

Run inside a job directory holding data/*.jsonl and source_question_hashes.txt:
    python ext_gpu_worker.py MODEL_DIR NAME [--tokenization] [--bf16] [--shuffle] [--cyclic]

With --bf16 the "fp16" label means the unquantized bfloat16 reference.
"""
import gc
import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from quantlang.prompts import candidate_ids, serialize, user_text

LANG = dict(en="eng_Latn", ko="kor_Hang", vi="vie_Latn", zh="zho_Hans", es="spa_Latn")


def digest(x):
    return hashlib.sha256(x.encode()).hexdigest()


def questions():
    """Aligned questions in passage-hash order as (split, [(row, fields, passage), ...])."""
    data = {}
    for lang, code in LANG.items():
        rows = [json.loads(s) for s in Path("data", code + ".jsonl").read_text().splitlines()]
        data[lang] = {(r["link"], int(r["question_number"])): r for r in rows}
        assert len(data[lang]) == len(rows), "nonunique identity"
    assert all(d.keys() == data["en"].keys() for d in data.values()), "translation ID mismatch"
    source = set(Path("source_question_hashes.txt").read_text().split())
    kept, dropped = [], []
    for key in sorted(data["en"], key=lambda k: (digest(k[0]), k[1])):
        gold = {d[key]["correct_answer_num"] for d in data.values()}
        english = data["en"][key]["question"]
        if len(gold) != 1 or digest(" ".join(english.lower().split())) in source:
            dropped.append(key)
            continue
        group = []
        for lang in LANG:
            r = data[lang][key]
            fields = {"question": r["question"],
                      **{"option_" + c: r[f"mc_answer{i + 1}"] for i, c in enumerate("abcd")}}
            row = dict(sample_id=f"{digest(key[0])}/{key[1]}", passage_group=digest(key[0]), language=lang,
                       subject="reading comprehension", answer="ABCD"[int(r["correct_answer_num"]) - 1])
            group.append((row, fields, r["flores_passage"]))
        kept.append(group)
    pilot = set(list(dict.fromkeys(g[0][0]["passage_group"] for g in kept))[:10])
    print(f"questions kept={len(kept)} dropped={len(dropped)}", flush=True)
    return [("pilot" if g[0][0]["passage_group"] in pilot else "external", g) for g in kept]


def split_tokens(tok, text, content):
    """Same string, different segmentation: halve long words inside the user message."""
    start = text.index(content)
    end = start + content.rindex("Answer:")
    body = text[start:end]
    cuts = [m.start() + len(m.group()) // 2 for m in re.finditer(r"\S+", body) if len(m.group()) >= 4]
    pieces = [body[a:b] for a, b in zip([0, *cuts], [*cuts, len(body)])]
    ids = []
    for piece in [text[:start], *pieces, text[end:]]:
        ids += tok.encode(piece, add_special_tokens=False)
    assert tok.decode(ids) == tok.decode(tok.encode(text, add_special_tokens=False)), "decode mismatch"
    return ids


def shuffle_options(row, fields):
    """Independent option order per question and language; order[new position] = original letter."""
    order = list("abcd")
    random.Random(digest(row["sample_id"] + "/" + row["language"])).shuffle(order)
    moved = {"option_" + new: fields["option_" + old] for new, old in zip("abcd", order)}
    gold = "ABCD"[order.index(row["answer"].lower())]
    return dict(row, answer=gold, option_order="".join(order).upper()), dict(fields, **moved)


CYCLES = ["abcd", "bcda", "cdab", "dabc"]


def reorder(row, fields, order):
    """Show original option order[i] at position i and move the gold letter with it."""
    moved = {"option_" + new: fields["option_" + old] for new, old in zip("abcd", order)}
    gold = "ABCD"[order.index(row["answer"].lower())]
    return dict(row, answer=gold, option_order="".join(order).upper()), dict(fields, **moved)


def build_cyclic(tok, minimum=300):
    """Four cyclic orders for whole external passages until `minimum` questions."""
    chosen, passages = [], set()
    for split, group in questions():
        passage = group[0][0]["passage_group"]
        if split != "external" or (len(chosen) >= minimum and passage not in passages):
            continue
        chosen.append(group)
        passages.add(passage)
    prompts = []
    for k, order in enumerate(CYCLES):
        for group in chosen:
            for row, fields, passage in group:
                row, fields = reorder(row, fields, order)
                text = serialize(tok, fields, context=passage)
                ids = tok.encode(text, add_special_tokens=False)
                base = dict(row, split="external", permutation=k, prompt_hash=digest(text), input_tokens=len(ids))
                prompts.append((base, ids, candidate_ids(tok, text)))
    print(f"cyclic questions={len(chosen)} passages={len(passages)} prompts={len(prompts)}", flush=True)
    return prompts


def build(tok, tokenization, shuffle=False):
    prompts, external = [], 0
    for split, group in questions():
        external += split == "external"
        for row, fields, passage in group:
            if shuffle:
                row, fields = shuffle_options(row, fields)
            text = serialize(tok, fields, context=passage)
            ids = tok.encode(text, add_special_tokens=False)
            base = dict(row, split=split, prompt_hash=digest(text), input_tokens=len(ids))
            labels = candidate_ids(tok, text)
            prompts.append((base, ids, labels))
            if tokenization and split == "external" and external <= 100 and row["language"] in ("en", "ko", "vi"):
                alt = split_tokens(tok, text, user_text(fields, context=passage))
                prompts.append((dict(base, split="tokenization", input_tokens=len(alt)), alt, labels))
    return prompts


def load(path, precision):
    dtype = torch.bfloat16 if "--bf16" in sys.argv else torch.float16
    arch = AutoConfig.from_pretrained(path, local_files_only=True).architectures[0]
    cls = AutoModelForCausalLM
    if "ConditionalGeneration" in arch:
        import transformers
        cls = getattr(transformers, arch)
    kw = dict(torch_dtype=dtype, device_map={"": "cuda:0"}, attn_implementation="sdpa",
              local_files_only=True)
    if precision == "nf4":
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=False)
    return cls.from_pretrained(path, **kw).eval()


@torch.inference_mode()
def main():
    path, name = sys.argv[1], sys.argv[2]
    torch.manual_seed(42)
    assert "A5000" in torch.cuda.get_device_name(0)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    prompts = (build_cyclic(tok) if "--cyclic" in sys.argv
               else build(tok, "--tokenization" in sys.argv, "--shuffle" in sys.argv))
    for precision in ("fp16", "nf4"):
        model = load(path, precision)
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        out = Path(f"{name}-{precision}.jsonl")
        with out.with_suffix(".partial").open("w") as stream:
            for n, (row, ids, labels) in enumerate(prompts):
                inp = torch.tensor([ids], device="cuda")
                z = model(input_ids=inp, use_cache=False, logits_to_keep=1).logits[0, -1].float()[labels]
                assert torch.isfinite(z).all(), f"nonfinite logits at {n}"
                z = z.tolist()
                pred = "ABCD"[z.index(max(z))]
                stream.write(json.dumps(dict(
                    row, model=name, precision=precision, prediction=pred, correct=pred == row["answer"],
                    token_hash=digest(json.dumps(ids)),
                    **dict(zip(["score_a", "score_b", "score_c", "score_d"], z)))) + "\n")
                if n % 250 == 0:
                    print(f"{name} {precision} {n}/{len(prompts)} {time.monotonic() - started:.0f}s", flush=True)
        out.with_suffix(".partial").replace(out)
        Path(f"{name}-{precision}.runtime.json").write_text(json.dumps(dict(
            rows=len(prompts), seconds=time.monotonic() - started,
            peak_bytes=torch.cuda.max_memory_allocated(), gpu=torch.cuda.get_device_name(0),
            torch=torch.__version__, bf16="--bf16" in sys.argv)))
        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
