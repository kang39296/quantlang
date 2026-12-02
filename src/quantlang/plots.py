import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import ROOT

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})


def save(fig, stem):
    directory = ROOT / "results/figures"
    directory.mkdir(exist_ok=True, parents=True)
    for suffix in ["png", "pdf", "svg"]:
        fig.savefig(directory / f"{stem}.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def originals(frame, summary, regressions, stem):
    langs = [l for l in ["en", "ko", "vi", "zh", "es"] if l in set(frame.language)]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.boxplot([frame.loc[frame.language.eq(l), "input_tokens"] for l in langs], tick_labels=langs, showfliers=False)
    ax.set(ylabel="Serialized input length (tokens)", xlabel="Language")
    save(fig, stem+"-token-lengths")
    for metric, ylabel in [("accuracy_drop_pp", "Accuracy drop (percentage points)"),
                            ("jsd", "Jensen–Shannon divergence (nats)"),
                            ("centered_drift", "Centered candidate-logit drift (RMS)")]:
        part = summary[summary.metric.eq(metric)].set_index("language").loc[langs]
        fig, ax = plt.subplots(figsize=(7, 4))
        y = part.estimate.to_numpy()
        ax.errorbar(langs, y, yerr=np.vstack([y-part.ci_low, part.ci_high-y]), fmt="o", capsize=4)
        ax.axhline(0, color="gray", linewidth=.7)
        ax.set(xlabel="Language", ylabel=ylabel)
        save(fig, stem+"-"+metric)
    english = frame[frame.language.eq("en")].set_index("sample_id")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for lang in [l for l in langs if l != "en"]:
        part = frame[frame.language.eq(lang)].set_index("sample_id").join(english[["input_tokens", "jsd"]], rsuffix="_en")
        axes[0].scatter(part.input_tokens/part.input_tokens_en, part.jsd-part.jsd_en, s=7, alpha=.25, label=lang)
    axes[0].set(xlabel="Input token ratio to English", ylabel="JSD − English JSD (nats)")
    axes[0].legend(fontsize=8)
    axes[1].scatter(frame.margin, frame.jsd, s=6, alpha=.2)
    axes[1].set(xlabel="FP16 correct-answer signed margin", ylabel="JSD (nats)")
    save(fig, stem+"-length-ratio-and-margin")
    part = regressions[(regressions.specification.eq("D")) & regressions.term.eq("log_tokens")]
    fig, axes = plt.subplots(1, len(part), figsize=(10, 4))
    for ax, (_, r) in zip(np.atleast_1d(axes), part.iterrows()):
        ax.errorbar([0], [r.effect_per_doubling], yerr=[[r.effect_per_doubling-r.doubling_ci_low], [r.doubling_ci_high-r.effect_per_doubling]], fmt="o", capsize=4)
        ax.axhline(0, color="gray", linewidth=.7)
        label={"jsd":"JSD", "D":"D", "centered_drift":"Centered logit drift"}[r.outcome]
        ax.set(xticks=[0], xticklabels=[label], ylabel="Change per length doubling"+ (" (RMS units)" if r.outcome=="centered_drift" else " (nats)"))
    fig.tight_layout()
    save(fig, stem+"-length-coefficients")


def margin_bins(table, stem):
    labels=["≤−2","(−2,−1]","(−1,−0.5]","(−0.5,0]","(0,0.5]","(0.5,1]","(1,2]",">2"]
    fig, axes = plt.subplots(1,2,figsize=(12,4))
    for j,lang in enumerate(["en","ko","vi","zh","es"]):
        p=table[table.language.eq(lang)].sort_values("bin_index")
        for ax,metric,low,high in [(axes[0],"flip_rate","flip_ci_low","flip_ci_high"),
                                    (axes[1],"failure","failure_ci_low","failure_ci_high")]:
            valid=p[[metric,low,high]].notna().all(axis=1)
            part=p[valid]
            y=part[metric].to_numpy()
            ax.errorbar(part.bin_index+(j-2)*.06,y,
                        yerr=np.vstack([y-part[low],part[high]-y]),fmt="o-",capsize=2,label=lang,markersize=3)
    for ax in axes:
        ax.set(xlabel="FP16 gold-answer margin bin (logit units)",ylim=(-.02,1.02))
        ax.tick_params(axis="x",labelrotation=30)
    axes[0].set(xticks=range(8),xticklabels=labels,ylabel="Prediction flip rate")
    axes[1].set(xticks=range(3,8),xticklabels=labels[3:],xlim=(2.6,7.4),ylabel="Failure among FP16-correct items")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    save(fig, stem+"-margin-flips")


def context(summary, contrasts, stem):
    for metric, label in [("jsd", "JSD (nats)"), ("D", "Correct-answer log-probability penalty (nats)"),
                          ("accuracy_drop_pp", "Accuracy penalty (percentage points)"),
                          ("centered_drift", "Centered logit drift (RMS)")]:
        fig, ax = plt.subplots(figsize=(7, 4))
        for lang, group in summary[summary.metric.eq(metric)].groupby("language"):
            group = group.sort_values("dose")
            y = group.estimate.to_numpy()
            ax.errorbar(group.actual_added_mean, y, yerr=np.vstack([y-group.ci_low, group.ci_high-y]),
                        fmt="o-", capsize=3, label=lang)
        ax.set(xlabel="Actual added serialized input tokens", ylabel=label)
        ax.legend()
        save(fig, stem+"-dose-"+metric)
    fig, ax = plt.subplots(figsize=(7, 4))
    for (lang, precision), g in summary[summary.metric.isin(["correct_fp16", "correct_quant"])].groupby(["language", "metric"]):
        g = g.sort_values("dose")
        y = g.estimate.to_numpy()
        ax.errorbar(g.actual_added_mean, y, yerr=np.vstack([y-g.ci_low, g.ci_high-y]),
                    fmt="o-", capsize=3, label=f"{lang} {'FP16' if precision=='correct_fp16' else 'NF4'}")
    ax.set(xlabel="Actual added serialized input tokens", ylabel="Accuracy")
    ax.legend(fontsize=8, ncol=2)
    save(fig, stem+"-dose-accuracies")


def quantizers(summary, stem):
    for metric, ylabel in [("jsd","JSD (nats)"),("accuracy_drop_pp","Accuracy drop (percentage points)"),("centered_drift","Centered logit drift (RMS)")]:
        fig,ax=plt.subplots(figsize=(7,4))
        langs=["en","ko","vi","zh","es"]
        for offset,quantizer in [(-.1,"nf4"),(.1,"fp4")]:
            part=summary[summary.metric.eq(metric)&summary.quantizer.eq(quantizer)].set_index("language").loc[langs]
            y=part.estimate.to_numpy()
            ax.errorbar(np.arange(len(langs))+offset,y,yerr=np.vstack([y-part.ci_low,part.ci_high-y]),fmt="o",capsize=3,label=quantizer.upper())
        ax.set(xticks=range(len(langs)),xticklabels=langs,xlabel="Language",ylabel=ylabel)
        ax.legend()
        save(fig,stem+"-"+metric)


def paraphrase(summary,contrasts,stem):
    conditions=["paraphrase_short","original","paraphrase_long"]
    metrics=[("jsd","JSD (nats)"),("D","Gold log-probability penalty (nats)"),
             ("centered_drift","Centered logit drift (RMS)"),("accuracy_drop_pp","Accuracy penalty (pp)")]
    for metric,label in metrics:
        fig,ax=plt.subplots(figsize=(7,4))
        for offset,language in [(-.04,"en"),(.04,"ko")]:
            part=summary[summary.metric.eq(metric)&summary.language.eq(language)].set_index("condition").loc[conditions]
            y=part.estimate.to_numpy()
            ax.errorbar(np.arange(3)+offset,y,yerr=np.vstack([y-part.ci_low,part.ci_high-y]),fmt="o-",capsize=3,label=language)
        ax.axhline(0,color="gray",linewidth=.7)
        ax.set(xticks=range(3),xticklabels=["Short","Original","Long"],xlabel="Question wording",ylabel=label)
        ax.legend()
        save(fig,stem+"-conditions-"+metric)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,(metric,label) in zip(axes,[("jsd","Long − short JSD (nats)"),("accuracy_drop_pp","Long − short accuracy penalty (pp)")]):
        part=contrasts[contrasts.contrast.eq("long_minus_short")&contrasts.metric.eq(metric)].set_index("language").loc[["pooled","en","ko"]]
        y=part.estimate.to_numpy()
        ax.errorbar(range(3),y,yerr=np.vstack([y-part.ci_low,part.ci_high-y]),fmt="o",capsize=4)
        ax.axhline(0,color="gray",linewidth=.7)
        ax.set(xticks=range(3),xticklabels=["Paired en/ko","en","ko"],ylabel=label)
    fig.tight_layout()
    save(fig,stem+"-paired-contrasts")
    fig,ax=plt.subplots(figsize=(7,4))
    for language in ["en","ko"]:
        for metric,style in [("correct_fp16","o-"),("correct_quant","s--")]:
            part=summary[summary.metric.eq(metric)&summary.language.eq(language)].set_index("condition").loc[conditions]
            y=part.estimate.to_numpy()
            ax.errorbar(range(3),y,yerr=np.vstack([y-part.ci_low,part.ci_high-y]),fmt=style,capsize=3,label=language+" "+("FP16" if metric=="correct_fp16" else "NF4"))
    ax.set(xticks=range(3),xticklabels=["Short","Original","Long"],ylabel="Accuracy",xlabel="Question wording")
    ax.legend(fontsize=8)
    save(fig,stem+"-accuracies")
