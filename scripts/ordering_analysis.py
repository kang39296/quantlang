"""Passage-paired evaluation of the archived option-order intervention."""
import argparse
import hashlib
from itertools import combinations
import random

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from quantlang import ROOT

RAW = ROOT / "research/extension/belebele/raw"
OUT = ROOT / "research/ordering"
KEY = ["sample_id","language"]
LETTERS = "ABCD"
MODELS = ["qwen7b","gemma4b"]
METRICS = ["accuracy","agreement","all_correct"]
PAIR_COLS = ["eligible","left","right","both"]


def load(name, precision, shuffled):
    suffix = "-shuffle" if shuffled else ""
    frame = pd.read_json(RAW / f"{name}{suffix}-{precision}.jsonl", lines=True)
    frame = frame.loc[frame.split.eq("external")].set_index(KEY, verify_integrity=True).sort_index().copy()
    values = frame[["score_a","score_b","score_c","score_d"]].to_numpy()
    if (not np.isfinite(values).all() or not frame.precision.eq(precision).all()
        or not np.array_equal(np.array(list(LETTERS))[values.argmax(axis=1)], frame.prediction)
        or not frame.correct.eq(frame.prediction.eq(frame.answer)).all()):
        raise ValueError("Recorded score decisions differ")
    if shuffled:
        expected = []
        for question, language in frame.index:
            order = list(LETTERS)
            random.Random(hashlib.sha256(f"{question}/{language}".encode()).hexdigest()).shuffle(order)
            expected.append("".join(order))
        if not np.array_equal(frame.option_order, expected):
            raise ValueError("Archived option order differs from deterministic permutation")
        for col in ("prediction","answer"):
            frame[col] = remap(frame[col], frame.option_order)
    return frame


def remap(letters, orders):
    if any(sorted(order) != list(LETTERS) for order in orders):
        raise ValueError("Invalid option permutation")
    return [order[LETTERS.index(letter)] for letter,order in zip(letters,orders,strict=True)]


def item_stats(ref, quant):
    a = ref.unstack("language")
    b = quant.unstack("language")
    gold = a["answer"].to_numpy()
    if a["answer"].nunique(axis=1).ne(1).any() or a["answer"].isna().any().any():
        raise ValueError("Aligned items must have common gold and all five translations")
    r, q = a["prediction"].to_numpy(),b["prediction"].to_numpy()
    rc,qc = r==gold,q==gold
    left,right = np.array(list(combinations(range(5), 2))).T
    ra,qa = r[:,left]==r[:,right],q[:,left]==q[:,right]
    cw = rc & ~qc
    wr = ~rc & qc
    eligible = rc[:,left] & rc[:,right]
    lf,rf = cw[:,left] & eligible,cw[:,right] & eligible
    per_item = np.column_stack([rc.mean(1),qc.mean(1),ra.mean(1),qa.mean(1),
                                rc.all(1),qc.all(1),cw.sum(1),wr.sum(1),
                                (ra&~qa).sum(1),(~ra&qa).sum(1)])
    pairs = np.stack([eligible,lf,rf,lf&rf],axis=-1).reshape(len(r),-1).astype(float)
    return pd.DataFrame(np.column_stack([per_item,pairs]),index=a.index)


def estimate(totals, n):
    columns = {}
    for i, metric in enumerate(METRICS):
        columns["reference_"+metric] = totals[:,2*i]/n
        columns["nf4_"+metric] = totals[:,2*i+1]/n
        columns["loss_"+metric] = (totals[:,2*i]-totals[:,2*i+1])/n
    for i, (event, denominator) in enumerate(zip(
        ["correct_to_wrong","wrong_to_correct","new_disagreement","resolved_disagreement"],[5,5,10,10]
    ),6):
        columns[event] = totals[:,i]/(denominator*n)
    pair = totals[:,10:].reshape(-1,10,4)
    elig,lft,rgt,obs = np.moveaxis(pair,-1,0)
    expected = np.divide(lft*rgt,elig,out=np.zeros_like(elig),where=elig>0).sum(1)
    columns["cofailure_joint_eligible_rate"] = obs.sum(1)/elig.sum(1)
    columns["cofailure_all_pair_rate"] = obs.sum(1)/(10*n)
    columns["cofailure_observed_expected"] = obs.sum(1)/expected
    return pd.DataFrame(columns)


def main(out):
    out.mkdir(parents=True,exist_ok=True)
    results, counts, interactions = [],[],[]
    common_index = None
    for model in MODELS:
        conditions = []
        for shuffled in [False, True]:
            ref, quant = [load(model,p,shuffled) for p in ["fp16","nf4"]]
            for field in ["token_hash","prompt_hash","answer","passage_group"] + (["option_order"] if shuffled else []):
                pd.testing.assert_series_equal(ref[field],quant[field])
            if common_index is None:
                common_index = ref[["answer","passage_group"]]
            pd.testing.assert_frame_equal(common_index,ref[["answer","passage_group"]])
            if len(ref)!=881*5 or ref.index.get_level_values("language").nunique()!=5:
                raise ValueError("Unexpected evaluation population")
            data = item_stats(ref, quant)
            groups = ref.groupby("sample_id").passage_group.first().reindex(data.index)
            if ref.groupby("sample_id").passage_group.nunique().ne(1).any():
                raise ValueError("Passage mismatch")
            cluster = data.groupby(groups).sum()
            size = groups.value_counts().reindex(cluster.index).to_numpy()
            rng = np.random.default_rng(42)
            k = len(size)
            draws = rng.multinomial(k,np.full(k,1/k),size=10000)
            w = np.vstack([np.ones(k,dtype=int),draws])
            est = estimate(np.einsum("rc,cm->rm", w, cluster.to_numpy()), w @ size)
            conditions.append(est)
            total = cluster.sum().to_numpy()
            n = int(size.sum())
            elig,left,right,both = total[10:].reshape(-1,4).T
            label = "shuffled" if shuffled else "shared"
            counts.append(dict(model=model,order=label,questions=n,passages=k,prompts=n*5,pairs=n*10,
                               ref_correct=int(total[0]*5+.5),nf4_correct=int(total[1]*5+.5),
                               ref_all_correct=int(total[4]),nf4_all_correct=int(total[5]),
                               ref_agree=int(total[2]*10+.5),nf4_agree=int(total[3]*10+.5),
                               correct_to_wrong=int(total[6]),wrong_to_correct=int(total[7]),
                               new_disagreement=int(total[8]),resolved_disagreement=int(total[9]),
                               joint_eligible=int(elig.sum()),cofailures=int(both.sum()),
                               expected_cofailures=(left*right/elig).sum()))
            append_ci(results,est,model,label)
        diff = conditions[1] - conditions[0]
        interactions.append(diff)
        append_ci(results,diff,model,"shuffled_minus_shared")
    append_ci(results,interactions[1]-interactions[0],"gemma4b_minus_qwen7b","shuffled_minus_shared")
    pd.DataFrame(counts).to_csv(out/"counts.csv",index=False)
    data = pd.DataFrame(results)
    data.to_csv(out/"estimates.csv",index=False)
    plot(data,out)


def append_ci(rows, est, model, order):
    for metric in est:
        low, high = est[metric].iloc[1:].quantile([.025,.975])
        rows.append(dict(model=model,order=order,metric=metric,estimate=est[metric].iloc[0],low=low,high=high))


def plot(data,out):
    selected = data.query("metric=='loss_agreement' and model in @MODELS").copy()
    selected[["estimate","low","high"]] *= 100
    selected.to_csv(out/"figure_data.csv",index=False)
    fig, ax = plt.subplots(figsize=(7.2,3.6),layout="constrained")
    colors=["#0072B2","#D55E00"]
    labels=["Qwen2.5-7B (FP16)","Gemma-3-4B (BF16)"]
    levels=["shared","shuffled","shuffled_minus_shared"]
    for i,(model,label,color,mark) in enumerate(zip(MODELS,labels,colors,["o","s"])):
        d=selected[selected.model.eq(model)].set_index("order").loc[levels]
        ax.errorbar(d.estimate,np.arange(3)+(i-.5)*.22,xerr=[d.estimate-d.low,d.high-d.estimate],
                    fmt=mark,capsize=3,color=color,label=label)
    ax.axvline(0,color=".4",lw=1)
    ax.axvline(1,color=".60",ls="--",lw=1)
    ax.set(yticks=range(3),yticklabels=["Shared order","Shuffled order","Interaction"],
           xlabel="Agreement loss or interaction (percentage points)")
    ax.invert_yaxis()
    ax.legend(loc="upper right",frameon=False)
    ax.spines[["top","right"]].set_visible(False)
    for ext in ["pdf","png"]:
        fig.savefig(out/f"interaction.{ext}",dpi=220)
    plt.close(fig)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=type(OUT),default=OUT)
    main(parser.parse_args().output)
