"""E2: shared versus independent option order from one set of four cyclic permutations."""
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from quantlang import ROOT
from quantlang.consistency import LANGUAGES, failure_probabilities, prepare

OUT = ROOT / "research/ordering/balanced"
RAW = ROOT / "research/extension/belebele/raw"
MODELS = {"qwen7b": "Qwen2.5-7B (FP16 ref.)", "gemma4b": "Gemma-3-4B (BF16 ref.)"}
PAIRS = list(combinations(range(5), 2))
ORDERS = ["ABCD", "BCDA", "CDAB", "DABC"]
SCORES = ["score_a", "score_b", "score_c", "score_d"]


def agreement(p):
    """p: (question, order, language) semantic answers -> shared (question, order) and independent (question,)."""
    shared = np.mean([p[:, :, a] == p[:, :, b] for a, b in PAIRS], axis=0)
    independent = np.mean([p[:, :, None, a] == p[:, None, :, b] for a, b in PAIRS], axis=(0, 2, 3))
    return shared, independent


def transitions(ref, quant):
    """New and resolved pair disagreement per question for both couplings."""
    out = {}
    for name, same in [("shared", lambda p, a, b: p[:, :, a] == p[:, :, b]),
                       ("independent", lambda p, a, b: p[:, :, None, a] == p[:, None, :, b])]:
        new, resolved = [], []
        for a, b in PAIRS:
            r, q = same(ref, a, b), same(quant, a, b)
            axes = tuple(range(1, r.ndim))
            new.append((r & ~q).mean(axes))
            resolved.append((~r & q).mean(axes))
        out[name] = (np.mean(new, axis=0), np.mean(resolved, axis=0))
    return out


def sensitivity(p):
    return np.mean([p[:, i] != p[:, j] for i, j in combinations(range(4), 2)], axis=0).mean(1)


def question_metrics(ref, quant, gold):
    """Per-question values; every name is a proportion that is averaged over questions."""
    out = {}
    for label, p in [("ref", ref), ("nf4", quant)]:
        shared, independent = agreement(p)
        correct = p == gold[:, None, None]
        out.update({f"agree_shared_{label}": shared.mean(1), f"agree_independent_{label}": independent,
                    f"accuracy_{label}": correct.mean((1, 2)),
                    f"all_correct_shared_{label}": correct.all(2).mean(1),
                    f"all_correct_independent_{label}": correct.mean(1).prod(1),
                    f"order_sensitivity_{label}": sensitivity(p),
                    f"inflation_{label}": shared.mean(1) - independent})
        for k in range(4):
            out[f"agree_order{k}_{label}"] = shared[:, k]
    for name in ["agree_shared", "agree_independent", "accuracy", "all_correct_shared", "all_correct_independent",
                 "order_sensitivity", "inflation", "agree_order0", "agree_order1", "agree_order2", "agree_order3"]:
        out[f"loss_{name}"] = out[f"{name}_ref"] - out[f"{name}_nf4"]
    out["interaction"] = out["loss_agree_independent"] - out["loss_agree_shared"]
    for k in range(4):
        out[f"interaction_order{k}"] = out["loss_agree_independent"] - out[f"loss_agree_order{k}"]
    out["interaction_all_correct"] = out["loss_all_correct_independent"] - out["loss_all_correct_shared"]
    for name, (new, resolved) in transitions(ref, quant).items():
        out[f"new_disagreement_{name}"], out[f"resolved_disagreement_{name}"] = new, resolved
    return pd.DataFrame(out)


def cofailure(fail, p):
    """Observed and expected co-failing pairs per question for both couplings; inputs (question, order, language)."""
    def pairs(x, coupling):
        if coupling == "shared":
            return sum((x[:, :, a] * x[:, :, b]).mean(1) for a, b in PAIRS)
        return sum(x[:, :, a].mean(1) * x[:, :, b].mean(1) for a, b in PAIRS)
    return {c: (pairs(fail.astype(float), c), pairs(p, c)) for c in ["shared", "independent"]}


def load(name):
    raw = {}
    for precision in ["fp16", "nf4"]:
        d = pd.read_json(RAW / f"{name}-cyclic-{precision}.jsonl", lines=True)
        raw[precision] = d.sort_values(["sample_id", "permutation", "language"]).reset_index(drop=True)
    ref, quant = raw["fp16"], raw["nf4"]
    keys = ["sample_id", "permutation", "language", "token_hash", "answer", "option_order", "passage_group"]
    if not ref[keys].equals(quant[keys]):
        raise ValueError("Precision runs are not token-identical")
    n = ref.sample_id.nunique()
    if len(ref) != 20 * n or ref.language.tolist() != LANGUAGES * (4 * n):
        raise ValueError("Incomplete question x order x language grid")
    if ref.option_order.tolist() != [o for o in ORDERS for _ in range(5)] * n:
        raise ValueError("Unexpected option order")
    return ref, quant


def semantic(frame):
    """Original option identity (0-3) of each prediction and of the gold label."""
    def original(column):
        return np.array([ "ABCD".index(o["ABCD".index(x)]) for o, x in zip(frame.option_order, frame[column])])
    return original("prediction").reshape(-1, 4, 5), original("answer").reshape(-1, 4, 5)


def reproduces_fixed_order(name, frames):
    """Order ABCD must reproduce the archived fixed-order run."""
    worst, changed, rows = 0.0, 0, 0
    for precision, frame in zip(["fp16", "nf4"], frames):
        old = pd.read_json(RAW / f"{name}-{precision}.jsonl", lines=True)
        old = old[old.split.eq("external")].set_index(["sample_id", "language"])
        new = frame[frame.permutation.eq(0)].set_index(["sample_id", "language"])
        old = old.loc[new.index]
        if not old.token_hash.equals(new.token_hash):
            raise ValueError("Order ABCD prompts differ from the archived run")
        worst = max(worst, np.abs(old[SCORES].to_numpy() - new[SCORES].to_numpy()).max())
        changed += int(old.prediction.ne(new.prediction).sum())
        rows += len(new)
    return dict(model=name, rows=rows, max_score_difference=worst, changed_predictions=changed)


def bootstrap(passages, draws=10000):
    _, idx = np.unique(passages, return_inverse=True)
    n = idx.max() + 1
    rng = np.random.default_rng(42)
    weights = np.vstack([np.ones(n)] + [np.bincount(rng.integers(n, size=n), minlength=n) for _ in range(draws)])
    return idx, n, weights


def estimate(values, idx, n, weights, denominator=None):
    num = np.bincount(idx, values, minlength=n)
    den = np.bincount(idx, np.ones(len(values)) if denominator is None else denominator, minlength=n)
    with np.errstate(all="ignore"):
        d = np.einsum("ij,j->i", weights, num) / np.einsum("ij,j->i", weights, den)
    return dict(estimate=d[0], ci_low=np.nanquantile(d[1:], .025), ci_high=np.nanquantile(d[1:], .975))


def analyse(name):
    ref, quant = load(name)
    p_ref, gold = semantic(ref)
    p_nf4, _ = semantic(quant)
    if not (gold == gold[:, :1, :1]).all():
        raise ValueError("Gold identity changes across orders or languages")
    gold = gold[:, 0, 0]
    per = question_metrics(p_ref, p_nf4, gold)
    passages = ref.passage_group.to_numpy()[::20]
    idx, n, w = bootstrap(passages)
    rows = [dict(model=name, metric=m, questions=len(gold), passages=n, **estimate(per[m].to_numpy(), idx, n, w))
            for m in per]
    # Co-failure against own-confidence probabilities, one pseudo-question per (question, order).
    f = ref.assign(cluster=ref.passage_group, sample_id=ref.sample_id + "#" + ref.permutation.astype(str),
                   pred_fp=ref.prediction, pred_q=quant.prediction,
                   **{f"z_{c}": ref[f"score_{c}"] for c in "abcd"})
    f = prepare(f)
    probability = failure_probabilities(f, False).reshape(-1, 4, 5)
    fail = f.fail.to_numpy().reshape(-1, 4, 5)
    for coupling, (observed, expected) in cofailure(fail, probability).items():
        rows.append(dict(model=name, metric=f"cofailure_oe_{coupling}", questions=len(gold), passages=n,
                         observed=4 * observed.sum(), expected=4 * expected.sum(),
                         **estimate(observed, idx, n, w, expected)))
    check = reproduces_fixed_order(name, [ref, quant])
    check.update(correct_to_wrong=int(fail.sum()), prompts_per_precision=len(ref))
    return rows, check


def figure(table):
    series = [("loss_agree_shared", "shared order", "#2a78d6", "o"),
              ("loss_agree_independent", "independent orders", "#eb6834", "s"),
              ("interaction", "interaction (independent − shared)", "#1baf7a", "D")]
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    for i, (metric, label, color, marker) in enumerate(series):
        g = table[table.metric.eq(metric)].set_index("model").loc[list(MODELS)]
        y = np.arange(len(MODELS)) + (i - 1) * .2
        ax.errorbar(100 * g.estimate, y, xerr=100 * np.array([g.estimate - g.ci_low, g.ci_high - g.estimate]),
                    fmt=marker, ms=6, lw=2, color=color, label=label)
    ax.axvline(0, color="#898781", lw=1)
    ax.axvline(1, color="#898781", lw=1, ls=":")
    ax.set_yticks(range(len(MODELS)), list(MODELS.values()))
    ax.invert_yaxis()
    ax.set_xlabel("NF4 loss in cross-language agreement (pp, 95% CI); dotted: 1 pp")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(left=False)
    ax.legend(loc="lower center", bbox_to_anchor=(.4, 1), ncol=3, frameon=False, fontsize=8)
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(OUT / f"interaction.{ext}", dpi=200)
    plt.close(fig)


def main():
    rows, checks = [], []
    for name in MODELS:
        r, c = analyse(name)
        rows += r
        checks.append(c)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "estimates.csv", index=False)
    pd.DataFrame(checks).to_csv(OUT / "checks.csv", index=False)
    figure(table)


if __name__ == "__main__":
    main()
