"""Run E1-E3 on archived scores (`mmlu`) or on Belebele GPU outputs (`belebele`)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from quantlang import ROOT
from quantlang.consistency import analyse
from quantlang.sprint_forecast import score_draws

OUT = ROOT / "research/extension"
ARCHIVE = {"qwen3b-nf4": "main-Qwen2.5-3B-Instruct-nf4-pairs",
           "qwen3b-fp4": "main-Qwen2.5-3B-Instruct-fp4-pairs",
           "gemma1b-nf4": "second-gemma-3-1b-it-nf4-pairs"}
SCORES = ["score_a", "score_b", "score_c", "score_d"]
Z = ["z_a", "z_b", "z_c", "z_d"]


def mmlu():
    for name, stem in ARCHIVE.items():
        p = pd.read_parquet(ROOT / f"results/processed/{stem}.parquet")
        p = p.rename(columns={"answer_fp16": "answer", "prediction_fp16": "pred_fp", "prediction_quant": "pred_q",
                              **{s + "_fp16": z for s, z in zip(SCORES, Z)}})
        analyse(p.assign(cluster=p.sample_id), OUT / "mmlu" / name)
        print("done", name, flush=True)


def paired(directory, name):
    raw = [pd.read_json(directory / f"{name}-{q}.jsonl", lines=True) for q in ("fp16", "nf4")]
    key = ["split", "sample_id", "language"]
    fp, q = [r.set_index(key).sort_index() for r in raw]
    if not (fp.index.equals(q.index) and fp.token_hash.equals(q.token_hash)):
        raise ValueError("Precision runs are not token-identical")
    fp = fp.rename(columns=dict(zip(SCORES, Z))).rename(columns={"prediction": "pred_fp"})
    fp["pred_q"] = q.prediction
    for s, z in zip(SCORES, Z):
        fp["q" + z] = q[s]
    return fp.reset_index(), pd.concat(raw, ignore_index=True)


def jsd(a, b):
    def logp(z):
        z = z - z.max(1, keepdims=True)
        return z - np.log(np.exp(z).sum(1, keepdims=True))
    la, lb = logp(a), logp(b)
    mix = np.logaddexp(la, lb) - np.log(2)
    return .5 * ((np.exp(la) * (la - mix)).sum(1) + (np.exp(lb) * (lb - mix)).sum(1))


def tokenization(f, out):
    """E5: precision x segmentation interaction, passage bootstrap."""
    key = ["sample_id", "language"]
    alt = f[f.split.eq("tokenization")].set_index(key).sort_index()
    base = f[f.split.eq("external")].set_index(key).loc[alt.index]
    cells = {}
    for name, g in [("canonical", base), ("split", alt)]:
        cells[name] = pd.DataFrame(dict(
            acc_fp16=g.pred_fp.eq(g.answer).astype(float), acc_nf4=g.pred_q.eq(g.answer).astype(float),
            flip=g.pred_fp.ne(g.pred_q).astype(float),
            jsd=jsd(g[Z].to_numpy(float), g[["q" + z for z in Z]].to_numpy(float)),
            tokens=g.input_tokens.astype(float)), index=g.index)
    for c in cells.values():
        c["precision_effect"] = c.acc_nf4 - c.acc_fp16
    _, idx = np.unique(base.passage_group, return_inverse=True)
    rng = np.random.default_rng(42)
    n = idx.max() + 1
    w = np.vstack([np.ones(n)] + [np.bincount(rng.integers(n, size=n), minlength=n) for _ in range(2000)])[:, idx]
    rows = []
    for metric in cells["canonical"]:
        d = (cells["split"][metric] - cells["canonical"][metric]).to_numpy()
        draws = w @ d / w.sum(1)
        low, high = np.quantile(draws[1:], [.025, .975])
        rows.append(dict(metric=metric, canonical=cells["canonical"][metric].mean(),
                         split=cells["split"][metric].mean(), difference=draws[0], ci_low=low, ci_high=high,
                         rows=len(d), questions=base.index.get_level_values(0).nunique()))
    pd.DataFrame(rows).to_csv(out, index=False)


def unshuffle(f):
    """Map letters of independently shuffled prompts back to the original option identity."""
    f = f.copy()
    z = f[Z].to_numpy(float)
    index = np.array([[o.index(c) for c in "ABCD"] for o in f.option_order])
    f[Z] = np.take_along_axis(z, index, axis=1)
    for column in ["answer", "pred_fp", "pred_q"]:
        f[column] = [o["ABCD".index(x)] for o, x in zip(f.option_order, f[column])]
    return f


def belebele(directory):
    for name in ["qwen7b", "gemma4b", "qwen7b-shuffle", "gemma4b-shuffle"]:
        if not (directory / f"{name}-nf4.jsonl").exists():
            print("missing", name)
            continue
        out = OUT / "belebele" / name
        out.mkdir(parents=True, exist_ok=True)
        f, raw = paired(directory, name)
        external = f[f.split.eq("external")]
        if name.endswith("shuffle"):
            external = unshuffle(external)
        analyse(external.assign(cluster=external.passage_group), out)
        raw[raw.split.ne("tokenization")].to_csv(out / "scores.csv.gz", index=False)
        if f.split.eq("tokenization").any():
            tokenization(f, out / "tokenization.csv")
        print("done", name, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "mmlu":
        mmlu()
    else:
        belebele(Path(sys.argv[2]))
