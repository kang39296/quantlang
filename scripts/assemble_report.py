"""Assemble the measured sections as a course/graduation research report."""
import json
from datetime import datetime,timezone

import pandas as pd

from quantlang import ROOT
from quantlang.io import atomic_json,load_json

paper=ROOT/"paper"
provenance=load_json(paper/"draft_provenance.json")
coverage=provenance["coverage"]
qwen="Qwen/Qwen2.5-3B-Instruct"
gemma="google/gemma-3-1b-it"
def complete(model,split,precision):
    return any(r["model"]==model and r["split"]==split and r["precision"]==precision and r["missing"]==0 for r in coverage)

if not all(complete(qwen,s,p) for s in ["main","context"] for p in ["fp16","nf4"]):
    raise RuntimeError("Complete Qwen core coverage required for the assembled report")

summary=pd.read_csv(ROOT/"results/tables/main-Qwen2.5-3B-Instruct-nf4-summary.csv")
reg=pd.read_csv(ROOT/"results/tables/main-Qwen2.5-3B-Instruct-nf4-regressions.csv")
slope=reg.query("specification == 'D' and outcome == 'jsd' and term == 'log_tokens'").iloc[0]
context=pd.read_csv(ROOT/"results/tables/context-Qwen2.5-3B-Instruct-nf4-primary-contrast.csv").query("metric == 'jsd'").iloc[0]
penalties=summary[summary.metric.eq("accuracy_drop_pp")]
N=int(slope.N_ids)
def interval(effect,low,high,digits=4):
    return f"{effect:.{digits}f} (95% CI [{low:.{digits}f}, {high:.{digits}f}])"

abstract=(f"We examine whether input token length explains language-dependent weight-quantization sensitivity using aligned English, Korean, Vietnamese, Chinese and Spanish Global-MMLU questions. "
    f"After a held-out 100-question pilot, {N} main question IDs per language were evaluated with Qwen2.5-3B-Instruct FP16 and NF4. "
    f"Language-specific paired accuracy penalties ranged from {penalties.estimate.min():.2f} to {penalties.estimate.max():.2f} percentage points. "
    f"The adjusted JSD association per input-length doubling was {interval(slope.effect_per_doubling,slope.doubling_ci_low,slope.doubling_ci_high)} nats. "
    f"A 300-ID neutral-context intervention gave a longest-minus-original JSD contrast of {interval(context.estimate,context.ci_low,context.ci_high)} nats. ")
if complete(qwen,"main","fp4"):
    fp4reg=pd.read_csv(ROOT/"results/tables/main-Qwen2.5-3B-Instruct-fp4-regressions.csv")
    r=fp4reg.query("specification == 'D' and outcome == 'jsd' and term == 'log_tokens'").iloc[0]
    abstract+=f"The same-checkpoint FP4 length association was {interval(r.effect_per_doubling,r.doubling_ci_low,r.doubling_ci_high)} nats per doubling. "
    d=fp4reg.query("specification == 'D' and outcome == 'centered_drift' and term == 'log_tokens'").iloc[0]
    abstract+=f"The secondary FP4 centered-drift association was {interval(d.effect_per_doubling,d.doubling_ci_low,d.doubling_ci_high)} RMS logit units per doubling. "
if complete(gemma,"second","nf4") and complete(gemma,"second","fp16"):
    r=pd.read_csv(ROOT/"results/tables/second-gemma-3-1b-it-nf4-regressions.csv").query("specification == 'D' and outcome == 'jsd' and term == 'log_tokens'").iloc[0]
    abstract+=f"A 500-ID Gemma-3-1B-IT validation estimated {interval(r.effect_per_doubling,r.doubling_ci_low,r.doubling_ci_high)} nats per doubling. "
para_complete=all(complete(qwen,"paraphrase",p) for p in ["fp16","nf4"])
if para_complete:
    r=pd.read_csv(ROOT/"results/tables/paraphrase-Qwen2.5-3B-Instruct-nf4-primary-contrast.csv").query("metric == 'jsd'").iloc[0]
    abstract+=f"An amended exploratory AI-reviewed bilingual paraphrase experiment on{int(r.N_ids)} IDs estimated a long-minus-short JSD difference of{interval(r.estimate,r.ci_low,r.ci_high)} nats; human semantic validation was unavailable. "
abstract+=("Distribution perturbation, average gold-label log loss and forced-choice accuracy need separate interpretation. "
    "The evidence constrains a length-based account but does not identify a pure causal effect of token count. ")
if not para_complete:
    abstract+="The amended AI-only paraphrase intervention remains incomplete and contributes no measured outcome."

intro="""## Research questions and motivation

Weight quantization reduces model memory, but its effects may differ across languages. Tokenizers also represent translations with different sequence lengths. These observations motivate an empirical question: does serialized input length predict the change caused by quantization after accounting for question identity, language and baseline decision margin? A longer sequence is not a deeper Transformer, so error accumulation across tokens is not assumed.

1. **RQ1:** How do task accuracy and four-label answer distributions change across aligned languages?
2. **RQ2:** Does token length retain an association with quantization sensitivity after question, language and margin adjustment?
3. **RQ3:** How does sensitivity change under neutral-context extensions and short/long question rewording? The amended AI-only paraphrase intervention provides exploratory evidence without human semantic validation.
4. **RQ4:** Do findings persist across a second checkpoint family and an alternative 4-bit weight format?

This course/graduation study contributes a resumable local empirical pipeline, paired language evaluations, a controlled text-extension study and robustness checks. The hypothesis is tested without performance-based sample selection or significance-based stopping. Conclusions are bounded by the tested checkpoints, benchmark, scoring rule and input ranges.

## Related work and scope

[Marchisio et al. (2024)](https://aclanthology.org/2024.findings-emnlp.935/) studies multilingual quantization effects, while [Petrov et al. (2023)](https://proceedings.neurips.cc/paper_files/paper/2023/hash/74bb24dca8334adce292883b4b651eda-Abstract-Conference.html) motivates measuring cross-language tokenization differences. [Dettmers et al. (2023)](https://arxiv.org/abs/2305.14314) introduces NF4 in QLoRA; this study uses its weight datatype for inference and performs no fine-tuning. [Singh et al. (2025)](https://aclanthology.org/2025.acl-long.919/) supplies the Global-MMLU benchmark and cultural annotations.

[Mekala et al. (2025)](https://aclanthology.org/2025.emnlp-main.479/) examines much longer-context quantization settings; the present short forced-choice prompts and modest extensions test a narrower range. [Chimoto et al. (2026)](https://aclanthology.org/2026.eacl-long.223/) and [Waskito et al. (2026)](https://aclanthology.org/2026.findings-aacl.9/) provide calibration-language and multilingual-quantization context. Our NF4/FP4 conditions use no calibration data. The literature review is targeted and does not establish exhaustive novelty. Official source links and verified BibTeX are retained in [sources.md](sources.md) and [references.bib](references.bib).
"""
def section(path):
    return "\n".join("#"+line if line.startswith("#") else line for line in path.read_text().splitlines())

figures=[]
for prefix,title in [("main-Qwen2.5-3B-Instruct-nf4","Qwen NF4"),("main-Qwen2.5-3B-Instruct-fp4","Qwen FP4"),("second-gemma-3-1b-it-nf4","Gemma NF4")]:
    for suffix,caption in [("token-lengths","serialized input lengths"),("accuracy_drop_pp","paired accuracy penalty"),("jsd","answer-distribution drift"),("length-coefficients","adjusted length associations"),("margin-flips","baseline margin, flips and conditional failure")]:
        p=ROOT/f"results/figures/{prefix}-{suffix}.png"
        if p.exists():
            figures.append(f"### {title}: {caption}\n\n![{title}: {caption}](../results/figures/{p.name})\n")
for stem,title in [("context-Qwen2.5-3B-Instruct-nf4-dose-jsd","Qwen context dose response"),("context-gemma-3-1b-it-nf4-dose-jsd","Gemma context dose response"),("cross-model-matched-jsd","Matched 500-ID model comparison")]:
    if (ROOT/f"results/figures/{stem}.png").exists():
        figures.append(f"### {title}\n\n![{title}](../results/figures/{stem}.png)\n")
if para_complete:
    for suffix,title in [("conditions-jsd","AI-reviewed paraphrase JSD"),("paired-contrasts","Paired paraphrase contrasts"),("accuracies","Paraphrase FP16/NF4 accuracy")]:
        name="paraphrase-Qwen2.5-3B-Instruct-nf4-"+suffix+".png"
        figures.append(f"### {title}\n\n![{title}](../results/figures/{name})\n")

paraphrase_conclusion=("The amended AI-reviewed paraphrase results are exploratory and lack human semantic validation; shared-model review errors, wording/difficulty changes and semantic-quality exclusions limit causal interpretation. " if para_complete else
    "The amended AI-reviewed paraphrase intervention remains incomplete and must not be assigned invented outcomes. ")

text=("# Does Token Length Explain Language-Dependent Quantization Sensitivity in Large Language Models?\n\n"
    "*Disentangling Sequence Length, Language, and Baseline Confidence*\n\n"
    "Course / Graduation Research Report — measured empirical draft. No external submission has occurred.\n\n"
    "## Abstract\n\n"+abstract+"\n\n"+intro+"\n\n"+
    "\n\n".join(section(paper/name) for name in ["methods.md","results.md","discussion.md"])+
    "\n\n## Conclusion and remaining work\n\n"
    "The completed experiments distinguish language-dependent distribution perturbation from signed task degradation. "
    "Adjusted associations and context interventions require their confidence intervals and model-specific interpretation; they do not isolate a tokenizer mechanism. "
    +paraphrase_conclusion+
    "The study supports a course/graduation research report with explicit uncertainty and reproducibility evidence; it does not claim unrestricted generalization.\n\n"
    "## Reproducibility and references\n\n"
    "[Project instructions](../README.md), [protocol decisions](../DECISIONS.md), [execution record](../RUNS.md), "
    "[limitations](../LIMITATIONS.md), [primary configuration](../configs/main.frozen.json), "
    "[verified primary sources](sources.md) and [BibTeX references](references.bib). "
    "All figure captions, uncertainty definitions and subgroup caveats are in [figure_captions.md](figure_captions.md).\n\n"
    "## Selected measured figures\n\n"+"\n".join(figures))
(paper/"report.md").write_text(text)
atomic_json(paper/"report_provenance.json",{"generated_utc":datetime.now(timezone.utc).isoformat(),
    "format":load_json(ROOT/"configs/report.json"),"section_provenance":provenance,
    "source":"completed saved measured tables and section drafts; no imputed outcomes"})
print("Assembled paper/report.md from measured sections and figures")
