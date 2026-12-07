"""Three figures and their numeric source tables from research/extension CSVs."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from quantlang import ROOT
from quantlang.consistency import LANGUAGES

OUT = ROOT / "research/extension"
FIG = OUT / "figures"
CONFIGS = [("mmlu/qwen3b-nf4", "MMLU · Qwen-3B NF4"), ("mmlu/qwen3b-fp4", "MMLU · Qwen-3B FP4"),
           ("mmlu/gemma1b-nf4", "MMLU · Gemma-1B NF4"), ("belebele/qwen7b", "Belebele · Qwen-7B NF4 (indep.)"),
           ("belebele/gemma4b", "Belebele · Gemma-4B NF4 (indep.)"),
           ("belebele/qwen7b-shuffle", "Belebele · Qwen-7B, options shuffled"),
           ("belebele/gemma4b-shuffle", "Belebele · Gemma-4B, options shuffled")]
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, MUTED = "#1f1f1e", "#898781"


def available():
    return [(p, label) for p, label in CONFIGS if (OUT / p / "consistency.csv").exists()]


def collect(file):
    return pd.concat([pd.read_csv(OUT / p / file).assign(config=label) for p, label in available()],
                     ignore_index=True)


def forest(data, column, series, reference, xlabel, name):
    labels = [label for _, label in available()]
    fig, ax = plt.subplots(figsize=(7.2, .75 * len(labels) + 1.4))
    for i, (key, text) in enumerate(series):
        g = data[data[column].eq(key)].set_index("config").loc[labels]
        y = np.arange(len(labels)) + (i - (len(series) - 1) / 2) * .19
        ax.errorbar(g.estimate, y, xerr=[g.estimate - g.ci_low, g.ci_high - g.estimate],
                    fmt="osD^"[i], ms=6, lw=2, color=COLORS[i], label=text)
    ax.axvline(reference, color=MUTED, lw=1)
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(left=False)
    ax.legend(loc="lower center", bbox_to_anchor=(.4, 1), ncol=2, frameon=False, fontsize=8)
    save(fig, name)
    data.to_csv(FIG / f"{name}.csv", index=False)


def save(fig, name):
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(FIG / f"{name}.{ext}", dpi=200)
    plt.close(fig)


def heatmap():
    data = collect("overlap_pairs.csv")
    data = data[data.null.eq("language_x_margin_quintile")]
    labels = [label for path, label in available() if not path.endswith("shuffle")]
    data = data[data.config.isin(labels)]
    cmap = LinearSegmentedColormap.from_list("d", ["#2a78d6", "#e8e7e3", "#d03b3b"])
    norm = TwoSlopeNorm(vcenter=1, vmin=.5, vmax=2.5)
    fig, axes = plt.subplots(1, len(labels), figsize=(2.9 * len(labels), 3.3), squeeze=False)
    for ax, label in zip(axes[0], labels):
        grid = np.full((5, 5), np.nan)
        for r in data[data.config.eq(label)].itertuples():
            a, b = LANGUAGES.index(r.a), LANGUAGES.index(r.b)
            grid[b, a] = r.ratio
            ax.text(a, b, f"{r.ratio:.1f}\n{r.observed:.0f}", ha="center", va="center", fontsize=7, color=INK)
        im = ax.imshow(grid, cmap=cmap, norm=norm)
        ax.set_xticks(range(5), LANGUAGES)
        ax.set_yticks(range(5), LANGUAGES)
        ax.set_title(label.replace(" · ", "\n"), fontsize=9)
        ax.spines[:].set_visible(False)
    fig.tight_layout(rect=(0, 0, .93, 1))
    fig.colorbar(im, cax=fig.add_axes([.945, .2, .008, .55]), label="observed / expected")
    for ext in ["pdf", "png"]:
        fig.savefig(FIG / f"fig3_pair_heatmap.{ext}", dpi=200)
    plt.close(fig)
    data.to_csv(FIG / "fig3_pair_heatmap.csv", index=False)


def main():
    FIG.mkdir(exist_ok=True)
    forest(collect("consistency.csv"), "metric",
           [("accuracy", "accuracy"), ("pairwise_agreement", "pairwise agreement"),
            ("all_correct", "all five correct")], 0, "quantized − FP16 (proportion, 95% CI)", "fig1_consistency")
    forest(collect("overlap_adjusted.csv"), "null",
           [("C1_own_confidence", "own confidence (C1)"),
            ("C2_plus_other_language_confidence", "+ other-language confidence (C2)"),
            ("posthoc_C3_plus_other_language_correctness", "+ other-language correctness (post hoc)"),
            ("posthoc_C4_C2_plus_answer_letters", "C2 + answer letters (post hoc)")],
           1, "observed / expected cross-language co-failures (95% CI)", "fig2_cofailure")
    heatmap()


if __name__ == "__main__":
    main()
