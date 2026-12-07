"""Render the paper's five figures and their plot-ready numerical data."""
import argparse
from pathlib import Path

from quantlang import ROOT
from quantlang.sprint import GAP_LABELS

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

LANG = {"en": "English", "ko": "Korean", "vi": "Vietnamese", "zh": "Chinese", "es": "Spanish"}
COLORS = ["#0072B2", "#D55E00", "#009E73", "#A64D79", "#896400"]
MARKERS = ["o", "s", "^", "D", "P"]
LANG_STYLE = dict(zip(LANG, zip(COLORS, MARKERS)))
MODELS = ["Qwen NF4", "Qwen FP4", "Gemma NF4"]
MODEL_STYLE = dict(zip(MODELS, zip(["#0072B2", "#A64D79", "#D55E00"], ["o", "s", "^"])))
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 11,
    "axes.labelsize": 10, "axes.spines.right": False, "axes.spines.top": False,
    "axes.edgecolor": "#4b5563", "grid.color": "#dde3eb", "axes.axisbelow": True,
    "legend.frameon": False, "pdf.fonttype": 42, "svg.fonttype": "none",
})


def limits(point, low, high):
    return np.maximum(0, np.vstack([point - low, high - point]))


def write_figure(fig, plot_data, output, name):
    if plot_data is not None:
        plot_data.to_csv(output / f"{name}.csv", index=False)
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"{name}.{suffix}", dpi=240, bbox_inches="tight")
    plt.close(fig)


def framework(output):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.6), layout="constrained")
    for ax in axes:
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.axis("off")

    def node(ax, x, y, title, color="#e9f1f8"):
        ax.text(x, y, title, ha="center", va="center", fontsize=10, linespacing=1.4,
                bbox=dict(boxstyle="round,pad=.65", facecolor=color, edgecolor="#8498ad", lw=.8))

    def arrow(ax, x1, y1, x2, y2, *, hypothesis=False):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops={
            "arrowstyle": "-|>", "lw": 1.3, "color": "#526579",
            "linestyle": "dashed" if hypothesis else "solid",
        })

    a, b = axes
    a.set_title("A   Original length hypothesis", loc="left", fontweight="bold")
    node(a, .27, .82, "Translations")
    node(a, .27, .50, "Serialized input\ntokens")
    node(a, .72, .50, "Candidate-distribution\nchange (JSD)")
    node(a, .72, .19, "Accuracy penalty")
    arrow(a, .27, .74, .27, .62)
    arrow(a, .41, .50, .53, .50, hypothesis=True)
    arrow(a, .72, .39, .72, .28, hypothesis=True)
    a.text(.47, .40, "tested", ha="center", color="#526579", fontsize=8)

    b.set_title("B   Decision fragility and perturbation", loc="left", fontweight="bold")
    node(b, .26, .80, "FP16 decision gaps\nand candidate entropy")
    node(b, .74, .80, "Four-logit perturbation\nmagnitude and direction", "#f9eee5")
    node(b, .50, .48, "Decision boundary\ncrossing")
    node(b, .50, .15, "Correct → wrong\nWrong → correct", "#edf4ef")
    arrow(b, .27, .68, .41, .59)
    arrow(b, .73, .68, .59, .59)
    arrow(b, .50, .36, .50, .27)
    write_figure(fig, None, output, "fig1-framework")


def margin_plot(read, output):
    data = read("margin_strata")
    data["x"] = data.gap_bin.map(dict(zip(GAP_LABELS, range(len(GAP_LABELS)))))
    data["x"] += data.language.map(dict(zip(LANG, np.linspace(-.23, .23, len(LANG)))))
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), sharex=True, sharey=True, layout="constrained")
    for row, metric in enumerate(["flip", "cw_given_correct"]):
        for col, model in enumerate(MODELS):
            ax = axes[row, col]
            for lang, (color, marker) in LANG_STYLE.items():
                d = data.loc[data.comparison.eq(model) & data.metric.eq(metric) & data.language.eq(lang)]
                d = d.sort_values("x")
                ax.errorbar(d.x, 100 * d.estimate, yerr=100 * limits(d.estimate, d.ci_low, d.ci_high),
                            marker=marker, color=color, lw=.9, markersize=3.8, capsize=2, alpha=.88)
            ax.set(ylim=(-2, 102), xticks=range(len(GAP_LABELS)), xticklabels=GAP_LABELS)
            ax.set_yticks(np.arange(0, 101, 20))
            ax.grid(axis="y", lw=.65)
            if row == 0:
                ax.set_title(model, loc="left", fontweight="bold")
            if row == 1:
                ax.set_xlabel("FP16 top-two margin bin (logit units)")
        axes[row, 0].set_ylabel(["Prediction flips (%)", "Correct → wrong (%)\namong FP16-correct items"][row])
    fig.legend([Line2D([], [], color=c, marker=m) for c, m in LANG_STYLE.values()],
               list(LANG.values()), ncol=5, loc="outside lower center")
    write_figure(fig, data, output, "fig2-margin-flips")


def perturbation_plot(read, output):
    d = read("sensitivity").query("metric in ['centered_drift', 'accuracy_drop_pp']")
    points = d.pivot(index=["comparison", "language", "N_ids"], columns="metric",
                     values=["estimate", "ci_low", "ci_high"])
    points.columns = [f"{metric}_{stat}" for stat, metric in points.columns]
    points = points.reset_index()
    contrasts = read("language_contrasts").query("cohort == 'full' and support == 'same_bin' and metric == 'centered_drift'")
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.2, 4.5), layout="constrained")
    for model, (color, _) in MODEL_STYLE.items():
        for row in points[points.comparison.eq(model)].itertuples():
            x, y = row.centered_drift_estimate, row.accuracy_drop_pp_estimate
            left.errorbar(x, y, xerr=[[x - row.centered_drift_ci_low], [row.centered_drift_ci_high - x]],
                          yerr=[[y - row.accuracy_drop_pp_ci_low], [row.accuracy_drop_pp_ci_high - y]],
                          marker=LANG_STYLE[row.language][1], color=color, mfc=color, mec="white",
                          ecolor=color, elinewidth=.85, ms=6.5, capsize=1.5, alpha=.78)
    left.axhline(0, color="#757d86", lw=.7)
    left.set(xlabel="Mean centered perturbation (RMS logit units)", ylabel="Mean accuracy penalty (pp)")
    left.set_title("A   Perturbation and signed degradation", loc="left", fontweight="bold")
    left.grid(axis="both", lw=.65)
    handles = [Line2D([], [], color="#556070", marker=mark, linestyle="None") for _, mark in LANG_STYLE.values()]
    left.legend(handles, list(LANG.values()), ncol=2, loc="upper left", fontsize=8)
    for offset, (model, (color, marker)) in zip([.22, 0, -.22], MODEL_STYLE.items()):
        data = contrasts[contrasts.comparison.eq(model)].set_index("language").loc[["ko", "vi", "zh", "es"]]
        y = np.arange(4) + offset
        right.errorbar(data.estimate, y, xerr=limits(data.estimate, data.ci_low, data.ci_high),
                       color=color, marker=marker, linestyle="none", capsize=2, ms=5)
    right.axvline(0, color="#757d86", lw=.7)
    right.axvline(.25, color="#757d86", lw=.8, ls="--")
    right.set(yticks=np.arange(4), yticklabels=[LANG[k] for k in ("ko", "vi", "zh", "es")],
              xlabel="Centered RMS difference from English (logit units)")
    right.invert_yaxis()
    right.set_title("B   Same question and FP16 margin bin", loc="left", fontweight="bold")
    right.grid(axis="x", lw=.65)
    fig.legend([Line2D([], [], color=c, marker=m, linestyle="None") for c, m in MODEL_STYLE.values()],
               MODELS, ncol=3, loc="outside lower center")
    write_figure(fig, points, output, "fig3-perturbation-accuracy")
    contrasts.to_csv(output / "fig3-matched-rms.csv", index=False)


def forecast_plot(read, output):
    data = read("forecast_contrasts").query("metric in ['AUROC', 'log_loss']").copy()
    data["evaluation"] = np.where(data.source.eq(data.target), data.target, data.source + " → " + data.target)
    names = data.evaluation.unique()
    data[["gain", "gain_low", "gain_high"]] = data[["estimate", "ci_low", "ci_high"]]
    loss = data.metric.eq("log_loss")
    data.loc[loss, ["gain", "gain_low", "gain_high"]] = -data.loc[loss, ["estimate", "ci_high", "ci_low"]].to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(11.3, 4.7), sharey=True, layout="constrained")
    styles = [("#0072B2", "o"), ("#D55E00", "s"), ("#009E73", "^")]
    contrasts = ["M2−M1", "M3−M2", "M2−M0"]
    for ax, metric, title, criterion in zip(axes, ["AUROC", "log_loss"],
            ["A   AUROC increase", "B   Log-loss reduction"], [.02, .005]):
        for offset, contrast, (color, marker) in zip([-.24, 0, .24], contrasts, styles):
            d = data.loc[data.metric.eq(metric) & data.contrast.eq(contrast)].set_index("evaluation").loc[names]
            ax.errorbar(d.gain, np.arange(len(names)) + offset, xerr=limits(d.gain, d.gain_low, d.gain_high),
                        marker=marker, color=color, ls="none", ms=5, capsize=2)
        ax.axvline(0, color="#757d86", lw=.8)
        ax.axvline(criterion, color="#757d86", lw=.8, ls="--")
        ax.axhline(2.5, color="#bdc7d1", lw=.7)
        ax.set(title=title, xlabel="Held-out gain (higher is better)", yticks=np.arange(len(names)), yticklabels=names)
        ax.grid(axis="x", lw=.65)
    axes[0].invert_yaxis()
    fig.legend([Line2D([], [], color=c, marker=m, ls="none") for c, m in styles],
               ["FP16 confidence vs. length", "Length added to FP16 confidence", "FP16 confidence vs. baseline"],
               loc="outside lower center", ncol=3)
    write_figure(fig, data, output, "fig4-forecasting")


def context_plot(read, output):
    data = read("context_contrasts").query("contrast == 'original' and language == 'all' and template_id == 'all'").copy()
    lengths = data.query("metric == 'actual_tokens'").set_index(["comparison", "dose"]).estimate
    data["mean_added"] = pd.MultiIndex.from_frame(data[["comparison", "dose"]]).map(lengths)
    data = data[data.metric.isin(["jsd", "accuracy_drop_pp"])]
    fig, axes = plt.subplots(1, 2, figsize=(10.7, 4.0), layout="constrained")
    for ax, metric, title, ylabel in zip(axes, ["jsd", "accuracy_drop_pp"],
            ["A   Candidate-distribution perturbation", "B   Accuracy penalty"], ["ΔJSD (nats)", "ΔAccuracy penalty (pp)"]):
        for model in ["Qwen NF4", "Gemma NF4"]:
            color, marker = MODEL_STYLE[model]
            d = data.query("comparison == @model and metric == @metric").sort_values("dose")
            ax.plot(np.r_[0, d.mean_added], np.r_[0, d.estimate], color=color, lw=1, label=model)
            ax.errorbar(d.mean_added, d.estimate, yerr=limits(d.estimate, d.ci_low, d.ci_high),
                        color=color, linestyle="none", marker=marker, capsize=3, ms=5)
        ax.axhline(0, color="#757d86", lw=.8, ls="--")
        ax.set(xlabel="Mean actual input tokens added", ylabel=ylabel)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.grid(axis="y", lw=.65)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2)
    write_figure(fig, data, output, "fig5-context-doses")


def main(source):
    out = source / "figures"
    out.mkdir(exist_ok=True)

    def read(name):
        return pd.read_csv(source / "tables" / f"{name}.csv")

    framework(out)
    for make in [margin_plot, perturbation_plot, forecast_plot, context_plot]:
        make(read, out)
    print(f"Wrote figures and numerical sources to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "research/sprint_outputs")
    main(parser.parse_args().source)
