from pathlib import Path

import numpy as np
import pandas as pd

from . import ROOT
from .io import atomic_json, digest, load_json
from .analysis import audit, confirmatory


def fmt(value, digits=3):
    return f"{float(value):.{digits}f}"


def write_paper(model):
    directory=ROOT/"paper"
    directory.mkdir(exist_ok=True)
    name=model.split("/")[-1]
    coverage=audit(model)
    cfg=load_json(ROOT/"configs/main.frozen.json")
    pilot=load_json(ROOT/"results/processed/pilot-report.json")
    splits=load_json(ROOT/"manifests/splits.json")
    access=load_json(ROOT/"manifests/access.json")
    review=pd.read_csv(ROOT/"manifests/paraphrase_review.csv",keep_default_na=False)
    repair=None
    repair_pointer=ROOT/"results/adversarial_repair/latest-run.txt"
    if repair_pointer.exists():
        repair_path=ROOT/repair_pointer.read_text().strip()/"summary.json"
        if repair_path.exists():
            repair=load_json(repair_path)
    drafted=int((review.short_variant.astype(str).str.strip().ne("") & review.long_variant.astype(str).str.strip().ne("")).sum())
    known_failed=0
    failure_path=ROOT/"manifests/paraphrase-known-authoring-failures.json"
    if failure_path.exists():
        for item in load_json(failure_path)["rows"]:
            part=review[review.sample_id.eq(item["sample_id"])&review.language.eq(item["language"])]
            if len(part) and any(digest(part.iloc[0][v+"_variant"])==h for v,h in item["bad_variant_hashes"].items()):
                known_failed+=1
    complete=lambda split,prec: any(r["split"]==split and r["precision"]==prec and r["missing"]==0 for r in coverage)
    methods=f"""# Methods

## Study design and preregistration within the project

We evaluated whether input length is associated with weight-quantization sensitivity across aligned translations, and whether a neutral-context extension changes that sensitivity. We did not assume that longer Transformer sequences constitute deeper networks or that quantization errors necessarily accumulate over tokens. We separated distribution perturbation from signed task degradation. The protocol, ID samples, context passages, metrics, and primary tests were frozen in `configs/main.frozen.json` (SHA256 `{digest(cfg)}`) after a held-out feasibility pilot and before main inference. This is a local protocol freeze, not an externally registered study.

## Data and pairing

We used the Global-MMLU test split [Singh et al., 2025](https://aclanthology.org/2025.acl-long.919/) at repository revision `{cfg['dataset_revision']}`, selecting en, ko, vi, zh and es. We required explicit CA cultural-agnostic annotation and `is_annotated=true` in every language, joined by stable sample ID rather than row index. Each language supplied 2,058 CA records. Twelve IDs with inconsistent gold labels and seven with empty options were excluded symmetrically, leaving {len(splits['pilot'])+len(splits['main'])} common IDs. Subject and gold-label equality, uniqueness, nonempty question/options and fixed option positions were validated. Publisher-aligned option order was retained; semantic equivalence of every translated option was not independently established. Five deterministic ID examples were exported for inspection. All exclusions and subject counts are retained.

Using seed 42 and subject-proportional largest-remainder allocation with deterministic SHA256 ranking, we held out {len(splits['pilot'])} pilot IDs from all main analyses. The main sample contains {len(splits['main'])} IDs per language. Context ({len(splits['context'])}), paraphrase ({len(splits['paraphrase'])}), and second-family validation ({len(splits['second'])}) ID manifests were selected before any outcomes. No selection used FP16 correctness or quantization sensitivity.

## Models, numerical conditions and hardware

The primary checkpoint was `{model}` at revision `{cfg['model_revision']}`, shared by all precisions and its tokenizer. The stored checkpoint is BF16; the unquantized reference was explicitly loaded in FP16. NF4 and FP4 were weight-only bitsandbytes formats with FP16 compute, no double quantization, calibration, activation/KV-cache quantization, training or fine-tuning. NF4 follows the datatype introduced by [Dettmers et al., 2023](https://arxiv.org/abs/2305.14314); we did not perform QLoRA training. Nonquantized parameters remained FP16; actual modules/dtypes/device placement are logged. The tied embedding/output head remained unquantized. Quantized and dense linear kernels inevitably differ.

Execution used local Ubuntu 22.04.5, NVIDIA RTX 4060 Laptop GPU (8188 MiB as reported by NVIDIA-SMI), driver 535.309.01, Python 3.10.12, torch 2.5.1+cu121, transformers 4.51.3 and bitsandbytes 0.45.5. All installations/caches were project-local. No system driver or unrelated environment was modified. Precision conditions ran in separate processes, one GPU model at a time, in eval/inference mode, with SDPA and `use_cache=false`. Batch size was fixed to one after an initial NF4 batched-vs-single difference of 0.078125 candidate-logit units exceeded the pre-set 0.0625 tolerance. We retained this failed diagnostic and did not widen its tolerance. Final-position logits matched ordinary full-forward candidate logits on seven pilot smoke prompts for FP16 and NF4. GPU allocation/reservation and sampled physical GPU use, throughput, warnings and errors are retained with run IDs.

Gemma-3-4B-IT and the predeclared 1B fallback both returned HTTP401 gated access for the pinned configuration files before main inference. Thus no cross-family result is claimed; FP4 is an alternative-quantizer check in the same family. Second-family memory feasibility was not measured because access failed.

## Prompt and forced-choice scores

Every input used the fixed English instruction `Choose the correct answer. Respond with A, B, C, or D.`, followed by the target-language question and options in fixed A–D order and `Answer:`. We applied the checkpoint's official chat template with `add_generation_prompt=true` and no additional special-token insertion. Labels A/B/C/D without leading spaces were verified as distinct single-token, prefix-stable continuations at the actual assistant generation boundary. We scored only that final position, without answer generation. Complete serialized text, token IDs/hashes, template and reconstruction data are saved. No experimental prompt was truncated.

Primary length is the nonpadding token count of the full serialized input. Standalone question and question-plus-marked-options counts are also saved. The stored template-overhead field is total minus standalone question-plus-options count; in context conditions this residual also includes the added passage. Boundary effects mean components need not be additive. Actual context additions are measured against the exact original serialized input. Four-candidate logits were transferred as FP32 to CPU, and subsequent log-softmax/metrics used FP32. These probabilities are conditional on A–D, not calibrated true confidence or vocabulary-wide probabilities.

## Outcomes and statistics

Jensen–Shannon divergence (JSD, natural-log units, range 0 to ln 2) was the primary perturbation outcome. Signed degradation was assessed as D=log p_FP16(gold)−log p_quantized(gold), and accuracy penalty=100(accuracy_FP16−accuracy_quantized) percentage points. Centered logit drift was the RMS of the between-precision four-logit difference after subtracting its common shift. We reported flips, C→C/C→W/W→C/W→W, conditional failure among FP16-correct items, recovery among FP16-wrong items, signed correct-answer margin and top-two margin. Accuracy penalty equals C→W minus W→C with corresponding scaling; this identity was tested.

We fit question and language fixed effects with within-ID demeaning: A includes those effects; B adds log serialized token length; C adds signed FP16 margin; D includes both. All specifications use the same observations. Standard errors cluster by question ID, count absorbed question intercepts in the small-sample correction, and use t(G−1) intervals. Length effects per doubling equal the coefficient multiplied by ln 2. Within-R², rank and standardized condition number are reported. No fitted ID effects are transferred across train/test, and we make no out-of-sample prediction claim. Adjustment for margin is descriptive rather than causal mediation and can be mathematically coupled to D.

We used 2,000 paired question-ID bootstrap replicates, seed 42, for marginal 95% CIs, preserving languages/conditions jointly. Language-gap contrasts subtract English within ID. Within-language and pooled length-ratio correlations include question-cluster CIs; pooled correlations have a composition caveat. Fixed 0.9–1.1 token-ratio matching is descriptive with counts/support reported. Exact McNemar tests assess paired accuracy; Holm correction applies within declared families. The primary NF4 family contains the FE-D JSD length slope, longest-context-minus-original JSD contrast and human-reviewed long-minus-short paraphrase contrast; the pending test reserves family size through an explicitly labeled p=1 placeholder. FP4 slope validation is separate. We do not infer equivalence from nonsignificance. Pilot detectable-effect calculations are approximations using measured paired variability, not stopping thresholds.

## Controlled context and paraphrase status

For {len(splits['context'])} preselected main IDs in en/ko/vi, we held the question/options/answer suffix fixed and prepended neutral, language-matched passages from three authored scene families. Whole-sentence prefixes targeted +32/+64/+128 tokens using tokenization on a pilot ID. Actual additions are recorded separately and differ from targets. Together with the original, there are ten conditions per question/language. Original inference is reused only for exactly identical serialized prompt/token hashes. The primary contrast averages longest-minus-original JSD over templates and languages within each ID before bootstrapping; template-specific contrasts describe consistency. Text content, absolute positions and attention also change, so this is not a pure token-count intervention.

English/Korean paraphrase review worklists cover {len(splits['paraphrase'])} preselected IDs, with target short/original length ratios 0.70–0.85 and long/original 1.30–1.60. Draft creation and human approval remain pending. Vietnamese paraphrasing was restricted because no human reviewer was available. No paraphrase was evaluated, no equivalence approval was fabricated, and no semantic-intervention contrast is reported.

## Reproducibility

Every saved observation includes its stable key, model/dataset revisions, precision, prompt hash, condition/template, logits, correctness, token counts, elapsed time, memory and run ID. Atomic Parquet shards support interruption and exact resumption; duplicates or incomplete full-study coverage fail checks. Full versions, errors, decisions and excluded IDs are retained. Pure-logic tests use synthetic unit-test fixtures that never enter research results. Figures are exported as PDF/SVG/300-dpi PNG and tables as CSV/Markdown/LaTeX.
"""
    validation_path=ROOT/"configs/gemma-validation.frozen.json"
    validation=load_json(validation_path) if validation_path.exists() else None
    validation_coverage=[]
    if validation and validation.get("selected_model"):
        validation_coverage=audit(validation["selected_model"])
        original="Gemma-3-4B-IT and the predeclared 1B fallback both returned HTTP401 gated access for the pinned configuration files before main inference. Thus no cross-family result is claimed; FP4 is an alternative-quantizer check in the same family. Second-family memory feasibility was not measured because access failed."
        replacement=("Anonymous requests initially returned HTTP401 for both Gemma checkpoints because the isolated cache did not contain the user's existing credential. After explicit user authorization for read-only credential use, both became accessible. Before inspecting paired Qwen main outcomes, we froze an access/memory-only selection rule. "
            "The 4B text model has 3,880,263,168 parameters: FP16 weights plus a 512MiB safety margin require 8,297,397,248 bytes, exceeding the initially free 8,215,527,424 bytes; the vision tower was not included in this lower-bound budget. This was a conservative feasibility rule, not a measured 4B OOM. "
            f"We selected the predeclared fallback `{validation['selected_model']}` at revision `{validation['revision']}` (999,885,952 parameters), using the already frozen subject-stratified 500 original IDs and 100 context IDs. The context texts are identical to Qwen's; actual lengths are remeasured using Gemma's tokenizer. "
            "Each precision requires independent scoring/memory smoke validation before main inference. [HF launch documentation](https://huggingface.co/blog/gemma3) labels the 1B variant English-oriented; we retain all five predeclared languages and report this coverage limitation. The 1B/3B comparison confounds size, training, advertised language coverage and architecture and does not isolate a tokenizer effect. Complete and pending validation states are distinguished in Results.")
        methods=methods.replace(original,replacement)
    if drafted:
        methods=methods.replace("Draft creation and human approval remain pending.",
            f"Local Qwen generation supplied {drafted}/{len(review)} unreviewed question/language draft pairs, with model revision, generation precision, raw outputs, token counts and errors preserved. Draft generation is separate from forced-choice scoring, uses greedy decoding and KV cache, and never sees the gold label. Human semantic-equivalence, answer-preservation and hint review remain pending; token-target misses must be reported rather than filtered using model outcomes.")
    generator_path=ROOT/"configs/paraphrase-generator.frozen.json"
    if generator_path.exists():
        g=load_json(generator_path)
        methods+=(f"\n## Paraphrase authoring protocol correction\n\nInitial Qwen-3B authoring attempts produced answers or extra numbered statements, so authoring was stopped before any semantic-intervention outcome inference. All versions and CSV archives are retained. We selected `{g['model']}` at revision `{g['revision']}` for authoring only, with {g['precision'].upper()} weights, FP16 compute and no double quantization. A conservative weight-plus-KV/workspace budget preceded download and a deterministic bilingual 12-row functional check. This generator is not an additional evaluated model family. Editing-only system instructions and authored few-shot examples omit options and gold labels, preserve original statement labels, and prioritize facts over length targets. Experimental forced-choice evaluation remains zero-shot. Length targets/counts continue to use the evaluation Qwen-3B tokenizer. Structural flags are incomplete screening aids, never semantic approvals; spot checks still found potentially incorrect technical definitions or added hints. Every row therefore requires human review, possible repair, and an explicit decision before Experiment3B.\n")
        repaired=int(review.draft_protocol.str.startswith("draft-v3-format-repair-").sum()) if "draft_protocol" in review else 0
        if repaired:
            methods+=f"\nMalformed JSON authoring outputs were preserved. We regenerated only failed rows with empty draft fields using tagged text blocks and, where that failed, one request per variant in the original language; {repaired} current rows use these recovery protocols. Recovery allowed up to2048 generated tokens because legitimate paired targets can exceed the original1024 cap. These authoring changes preceded human review and any semantic-intervention outcome. Repaired text remains unreviewed.\n"
    if repair:
        methods+=(f"\n## Adversarial AI editing before human review\n\nAt the user's request, three Codex conversation agents screened the complete worklist and edited flagged drafts before any Experiment3B outcome inference; the coordinating agent made additional corrections after cross-review. Editors received original questions, draft text, critiques and token targets, with options/gold labels omitted from delegated editing inputs. A different agent compared each affected row's final variants with the original and unchanged options. We changed {repair['changed_variants_total_since_snapshot']} variants across {repair['changed_rows_total_since_snapshot']} rows; all source IDs, original questions, options and gold labels were retained. Machine judgments are not human approvals. Exact before/after text, edit reasons, agent identifiers, review quotes and hashes are archived under `results/adversarial_repair/`. These edits used assistant-service agents rather than the local7B generator; exact service checkpoint identifiers and remote compute were not exposed, limiting regeneration of the authoring process. Final approved experimental text must still be frozen separately before evaluation.\n")
    from .paper_paraphrase import paraphrase_sections
    para=paraphrase_sections(model,coverage)
    start=methods.index("English/Korean paraphrase review worklists")
    end=methods.index("## Reproducibility",start)
    methods=methods[:start]+"## Amended exploratory semantic-paraphrase intervention\n\n"+para["methods"]+"\n\n"+methods[end:]
    methods=methods.replace("human-reviewed long-minus-short paraphrase contrast","declared long-minus-short paraphrase contrast")
    methods=methods.replace("the pending test reserves family size through an explicitly labeled p=1 placeholder",
                            "an incomplete test reserves family size through an explicitly labeled unobserved p=1 placeholder until measured")
    methods=methods.replace("Every row therefore requires human review, possible repair, and an explicit decision before Experiment3B.",
                            "Final evaluation requires explicit review under the amended AI-only protocol described above.")
    methods=methods.replace("These authoring changes preceded human review and any semantic-intervention outcome. Repaired text remains unreviewed.",
                            "These authoring changes preceded final input review and any semantic-intervention outcome. Authoring repair itself is not semantic validation.")
    methods=methods.replace("## Adversarial AI editing before human review","## Earlier adversarial AI editing")
    (directory/"methods.md").write_text(methods)
    qc_path=ROOT/"manifests/duplicate-option-audit-v2.json"
    if qc_path.exists():
        qc=load_json(qc_path)
        with open(directory/"methods.md","a") as f:
            f.write(f"\n## Post-freeze translation-quality audit\n\nAfter the primary freeze and FP16 main completion, but before inspecting main paired outcomes, deterministic sample inspection identified duplicated Korean choices in `college_medicine/test/61`. A text-only audit flagged {qc['N_flagged']} IDs ({qc['N_main_flagged']} main, {qc['N_pilot_flagged']} pilot) with any duplicate options after Unicode NFC normalization and whitespace collapse/stripping in any selected language. Case and compatibility forms were preserved: an initial casefold/NFKC rule falsely conflated allele symbols such as Bb and bb and was revised before examining paired main outcomes. Both audit versions are retained. All frozen primary IDs and inputs were retained. A separately labeled secondary original-input analysis excludes every flagged ID symmetrically across languages/precisions. This audit and sensitivity were added after the primary freeze and must not be represented as original preregistered exclusions. No model outcome entered the flagging rule.\n")
    results=["# Results\n\nAll numerical results below are read from saved measured tables. Pending experiments have no imputed outcomes.\n"]
    results.append(f"The held-out pilot comprised {pilot['N_ids']} IDs and {pilot['N_pairs']} paired language instances (1,000 prompt evaluations). Peak pilot allocation was {pilot['runtime']['fp16']['peak_allocated_bytes']/2**30:.2f} GiB for FP16 and {pilot['runtime']['nf4']['peak_allocated_bytes']/2**30:.2f} GiB for NF4. The pilot was excluded from the main study.\n")
    findings=[]
    for quant in ["nf4","fp4"]:
        stem=f"main-{name}-{quant}"
        file=ROOT/f"results/tables/{stem}-summary.csv"
        if complete("main","fp16") and complete("main",quant) and file.exists():
            summary=pd.read_csv(file)
            transitions=pd.read_csv(ROOT/f"results/tables/{stem}-transitions.csv")
            reg=pd.read_csv(ROOT/f"results/tables/{stem}-regressions.csv")
            rows=[]
            for lang in ["en","ko","vi","zh","es"]:
                p=summary[summary.language.eq(lang)].set_index("metric")
                rows.append({"Language":lang,"N":int(p.loc["jsd","N_ids"]),
                             "FP16 accuracy % [95% CI]":f"{fmt(100*p.loc['correct_fp16','estimate'],2)} [{fmt(100*p.loc['correct_fp16','ci_low'],2)}, {fmt(100*p.loc['correct_fp16','ci_high'],2)}]",
                             f"{quant.upper()} accuracy % [95% CI]":f"{fmt(100*p.loc['correct_quant','estimate'],2)} [{fmt(100*p.loc['correct_quant','ci_low'],2)}, {fmt(100*p.loc['correct_quant','ci_high'],2)}]",
                             "Accuracy penalty pp [95% CI]":f"{fmt(p.loc['accuracy_drop_pp','estimate'],2)} [{fmt(p.loc['accuracy_drop_pp','ci_low'],2)}, {fmt(p.loc['accuracy_drop_pp','ci_high'],2)}]",
                             "JSD nats [95% CI]":f"{fmt(p.loc['jsd','estimate'],4)} [{fmt(p.loc['jsd','ci_low'],4)}, {fmt(p.loc['jsd','ci_high'],4)}]",
                             "D nats [95% CI]":f"{fmt(p.loc['D','estimate'])} [{fmt(p.loc['D','ci_low'])}, {fmt(p.loc['D','ci_high'])}]"})
            compact=pd.DataFrame(rows)
            compact.to_csv(ROOT/f"results/tables/paper-{quant}-language-summary.csv",index=False)
            (ROOT/f"results/tables/paper-{quant}-language-summary.tex").write_text(compact.to_latex(index=False,escape=True))
            results.append(f"## {quant.upper()} aligned benchmark\n\nEach language contributed {len(splits['main'])} complete paired IDs.\n\n"+compact.to_markdown(index=False)+"\n")
            mc=pd.read_csv(ROOT/f"results/tables/{stem}-mcnemar.csv")
            results.append("Exact paired accuracy tests (Holm within the five-language family; discordant transition counts shown):\n\n"+
                mc[["language","CW","WC","p_raw","p_holm"]].to_markdown(index=False,floatfmt=".6g")+"\n")
            if quant=="nf4":
                results.append("Actual serialized input lengths in the frozen main sample (nonpadding tokens; descriptive quartiles):\n\n"+
                    transitions[["language","N","token_mean","token_median","token_q25","token_q75"]].to_markdown(index=False,floatfmt=".3f")+"\n")
            slope=reg[reg.outcome.eq("jsd")&reg.specification.eq("D")&reg.term.eq("log_tokens")].iloc[0]
            results.append(f"With question/language effects and baseline signed margin, the JSD effect per input-length doubling was {fmt(slope.effect_per_doubling,5)} nats (95% CI [{fmt(slope.doubling_ci_low,5)}, {fmt(slope.doubling_ci_high,5)}]; raw p={slope.p_raw:.4g}; {int(slope.N_ids)} ID clusters). This is an adjusted association, not a token-count causal effect. Holm-adjusted tests are reported in `confirmatory-tests.csv`. All nested fits, language coefficients, D and centered-drift slopes are available in the regression tables.\n")
            adjusted=reg[reg.specification.eq("D")&reg.term.eq("log_tokens")].copy()
            adjusted["units_per_doubling"]=adjusted.outcome.map({"jsd":"nats","D":"gold log-probability penalty nats","centered_drift":"centered logit RMS units"})
            results.append("Adjusted length associations for every declared continuous outcome (D and centered drift are secondary, with marginal cluster-t intervals):\n\n"+
                adjusted[["outcome","effect_per_doubling","doubling_ci_low","doubling_ci_high","units_per_doubling","p_raw","N_ids"]].to_markdown(index=False,floatfmt=".6g")+"\n")
            language_gaps=pd.read_csv(ROOT/f"results/tables/{stem}-english-contrasts.csv")
            results.append("Paired differences from the English quantization penalty (marginal 95% CIs; Holm within each outcome family):\n\n"+
                language_gaps[language_gaps.metric.isin(["jsd","accuracy_drop_pp"])][["language","metric","estimate","ci_low","ci_high","N_ids","p_raw","p_holm"]].to_markdown(index=False,floatfmt=".6g")+"\n")
            d=summary[summary.metric.eq("D")]
            a=summary[summary.metric.eq("accuracy_drop_pp")]
            if d.ci_high.lt(0).all() and a.ci_low.gt(0).all():
                results.append("Across all five languages, mean D was negative while accuracy penalties were positive, with the respective marginal 95% intervals excluding zero. Thus average gold-label conditional log loss improved even as forced-choice accuracy worsened. These are different outcomes; negative D does not negate the measured accuracy loss. Transition-conditioned diagnostics are descriptive follow-up only.\n")
            drift=adjusted[adjusted.outcome.eq("centered_drift")].iloc[0]
            findings.append({"quantizer":quant,"slope":float(slope.effect_per_doubling),"low":float(slope.doubling_ci_low),"high":float(slope.doubling_ci_high),
                             "drift_slope":float(drift.effect_per_doubling),"drift_low":float(drift.doubling_ci_low),"drift_high":float(drift.doubling_ci_high)})
            qc_reg=ROOT/f"results/tables/{stem}-duplicate-option-sensitivity.csv"
            if qc_reg.exists():
                q=pd.read_csv(qc_reg)
                q=q[q.outcome.eq("jsd")&q.specification.eq("D")&q.term.eq("log_tokens")].iloc[0]
                results.append(f"The post-freeze text-quality sensitivity retained {int(q.N_ids)} IDs. Its adjusted JSD length effect per doubling was {q.effect_per_doubling:.5f} nats (95% CI [{q.doubling_ci_low:.5f}, {q.doubling_ci_high:.5f}]). The frozen primary estimate above remains the primary analysis.\n")
        else:
            results.append(f"## {quant.upper()} main status\n\nInference and/or complete analysis pending. No main estimates are reported for this condition.\n")
    quantizer_contrasts=ROOT/"results/tables/quantizer-paired-contrasts.csv"
    quantizer_slope=ROOT/"results/tables/quantizer-paired-length-slope-difference.csv"
    if complete("main","nf4") and complete("main","fp4") and quantizer_contrasts.exists():
        q=pd.read_csv(quantizer_contrasts)
        results.append("## Paired quantizer validation\n\nThe following secondary contrasts subtract NF4 sensitivity from FP4 sensitivity on the same IDs, prompts and FP16 reference. CIs are marginal paired-ID bootstrap intervals; these do not add confirmatory tests. The complete CSV also contains D and centered drift.\n\n"+
            q[q.metric.isin(["jsd","accuracy_drop_pp"])][["language","metric","estimate","ci_low","ci_high","N_ids"]].to_markdown(index=False,floatfmt=".6g")+"\n")
        if quantizer_slope.exists():
            results.append("The paired difference in adjusted JSD length associations uses shared ID bootstrap draws:\n\n"+pd.read_csv(quantizer_slope).to_markdown(index=False,floatfmt=".6g")+"\n")
    contextfile=ROOT/f"results/tables/context-{name}-nf4-primary-contrast.csv"
    if complete("context","fp16") and complete("context","nf4") and contextfile.exists():
        c=pd.read_csv(contextfile)
        results.append("## Neutral-context extension\n\nLongest-minus-original contrasts averaged over three languages and three template families within question ID:\n\n"+c[["metric","estimate","ci_low","ci_high","N_ids","N_rows","p_raw"]].to_markdown(index=False,floatfmt=".6g")+"\n\nTemplate-specific contrasts and actual input increments are reported separately. Positive JSD change denotes more distribution drift; positive D/accuracy penalty denotes incremental degradation.\n")
        templates=pd.read_csv(ROOT/f"results/tables/context-{name}-nf4-template-contrasts.csv")
        longest=templates[templates.dose.eq(128)&templates.metric.eq("jsd")]
        results.append("For the primary outcome at the longest dose, every predeclared language/template contrast is shown below. These subgroup CIs are marginal and descriptive, without a new multiplicity-adjusted subgroup claim:\n\n"+longest[["language","template_id","estimate","ci_low","ci_high","N_ids"]].to_markdown(index=False,floatfmt=".6g")+"\n")
    else:
        results.append("## Neutral-context status\n\nComplete paired inference and/or analysis pending; no intervention result is inferred from the original-input benchmark.\n")
    confirmatory(model)
    gemma_name=validation['selected_model'].split('/')[-1] if validation and validation.get('selected_model') else None
    gemma_complete=lambda split: all(any(r["split"]==split and r["precision"]==p and r["missing"]==0 for r in validation_coverage) for p in ["fp16","nf4"])
    if gemma_name and gemma_complete("second") and (ROOT/f"results/tables/second-{gemma_name}-nf4-summary.csv").exists():
        gs=pd.read_csv(ROOT/f"results/tables/second-{gemma_name}-nf4-summary.csv")
        gr=pd.read_csv(ROOT/f"results/tables/second-{gemma_name}-nf4-regressions.csv")
        results.append("## Second-family validation\n\nGemma-3-1B-IT used 500 preselected IDs per language. Complete measured outcomes:\n\n"+
            gs[gs.metric.isin(["correct_fp16","correct_quant","accuracy_drop_pp","jsd","D"])].to_markdown(index=False,floatfmt=".6g")+"\n\nAdjusted per-doubling slopes:\n\n"+
            gr[gr.specification.eq("D")&gr.term.eq("log_tokens")][["outcome","effect_per_doubling","doubling_ci_low","doubling_ci_high","N_ids","p_raw"]].to_markdown(index=False,floatfmt=".6g")+"\n")
        gm=pd.read_csv(ROOT/f"results/tables/second-{gemma_name}-nf4-mcnemar.csv")
        results.append("Gemma exact McNemar accuracy tests:\n\n"+gm[["language","CW","WC","p_raw","p_holm"]].to_markdown(index=False,floatfmt=".6g")+
            "\n\nPercentile-bootstrap confidence intervals do not invert exact McNemar tests. Borderline discrete cases can differ between these procedures; exact-test p-values and marginal intervals are reported separately.\n")
        gc=ROOT/f"results/tables/context-{gemma_name}-nf4-primary-contrast.csv"
        if gc.exists() and gemma_complete("second_context"):
            results.append("Gemma context validation (100 IDs; identical text interventions with separately measured token increments):\n\n"+pd.read_csv(gc).to_markdown(index=False,floatfmt=".6g")+"\n")
        matched=ROOT/"results/tables/cross-model-matched-length-slopes.csv"
        if matched.exists():
            results.append("A secondary comparison restricts both checkpoints to the same 500 frozen IDs and jointly resamples IDs across models. Model-specific adjusted JSD slopes and their paired difference:\n\n"+pd.read_csv(matched).to_markdown(index=False,floatfmt=".6g")+"\n\nThese are model comparisons, not isolated tokenizer effects.\n")
        matched_context=ROOT/"results/tables/cross-model-matched-context-contrasts.csv"
        if matched_context.exists() and gemma_complete("second_context"):
            mc=pd.read_csv(matched_context)
            results.append("Restricting both context experiments to the same 100 IDs gives the following descriptive JSD longest-minus-original contrasts and their paired model difference (the full table also contains D, accuracy and centered drift):\n\n"+
                mc[mc.metric.eq("jsd")][["model","estimate","ci_low","ci_high","N_ids"]].to_markdown(index=False,floatfmt=".6g")+"\n")
    elif gemma_name:
        results.append("## Second-family status\n\nAuthenticated access is available and Gemma-3-1B-IT was selected by the frozen memory rule; complete paired results remain pending. No outcome is imputed.\n")
    results.append("## Completion and unavailable conditions\n\n"+pd.DataFrame(coverage+validation_coverage)[["model","split","precision","expected","complete","missing"]].to_markdown(index=False)+
        f"\n\nParaphrase authoring worklist: {drafted}/{len(review)} question/language rows contain both text variants. Authoring coverage alone is not approval; the amended review and measured3B status follows.\n")
    if known_failed:
        results.append(f"Of the populated text rows, {known_failed} are known wrong-language authoring failures requiring manual rewriting. The other {drafted-known_failed} rows are unvalidated candidates, not established meaning-preserving paraphrases. All source rows and failed outputs remain available; no semantic-intervention outcome is reported for them.\n")
    if repair:
        results.append(f"The earlier2026-11-30 AI editing stage changed {repair['changed_variants_total_since_snapshot']} variants in {repair['changed_rows_total_since_snapshot']} rows. Its historical row-level screening states were `{repair['current_AI_row_status']}`. These authoring judgments are distinct from the final independent review, and neither establish equivalence nor add experimental outcomes.\n")
    results.append("## Experiment3B: amended AI-reviewed paraphrases\n\n"+para["results"]+"\n")
    targets=ROOT/"results/tables/paraphrase-draft-token-targets.csv"
    if targets.exists():
        results.append("Draft token-target attainment is an authoring-quality report, not an experimental outcome or semantic approval. Target misses are retained:\n\n"+
            pd.read_csv(targets)[["language","variant","expected_rows","drafted_rows","target_miss_count","mean_question_token_ratio"]].to_markdown(index=False,floatfmt=".6g")+"\n")
    (directory/"results.md").write_text("\n".join(results))
    discussion=["# Discussion\n\nInterpretations below are limited to completed paired experiments.\n"]
    for f in findings:
        direction="positive" if f["slope"]>0 else "negative"
        crossing=f["low"]<=0<=f["high"]
        discussion.append(f"For {f['quantizer'].upper()}, the estimated adjusted length–JSD association was {direction}. "+
                          ("Its 95% interval included zero, leaving meaningful uncertainty; this does not establish equivalence or absence of an effect. " if crossing else "Its marginal 95% interval excluded zero; inference must also consider the declared Holm family. ")+
                          "The estimate is conditional on this checkpoint, forced-choice task, CA subset, prompt and observed length support. It cannot isolate tokenization from language, semantic difficulty, training coverage or baseline behavior.\n")
        discussion.append(f"For the same {f['quantizer'].upper()} specification, centered logit drift changed by {f['drift_slope']:.5f} RMS logit units per length doubling (95% CI [{f['drift_low']:.5f}, {f['drift_high']:.5f}]). This robustness outcome is secondary and outside the primary JSD Holm family.\n")
        if crossing and (f["drift_low"]>0 or f["drift_high"]<0):
            discussion.append("The primary probability-space metric and secondary score-space metric therefore yield different uncertainty statements. A blanket claim of no length association would miss this pattern. JSD is bounded and depends on the probability transformation, while centered drift retains score magnitudes; this distinction alone does not prove JSD saturation as the explanation.\n")
    if not findings:
        discussion.append("The completed pilot establishes local feasibility only. It is not evidence sufficient to answer the main hypotheses. Main estimates remain pending.\n")
    if complete("main","fp4") and quantizer_slope.exists():
        r=pd.read_csv(quantizer_slope).iloc[0]
        discussion.append(f"The FP4-minus-NF4 difference in adjusted JSD change per length doubling was {r.estimate:.5f} nats (paired ID-bootstrap 95% CI [{r.ci_low:.5f}, {r.ci_high:.5f}]). This within-checkpoint comparison holds the reference, prompt and covariates fixed. It is a secondary descriptive format comparison, and its interval must be distinguished from the individual cluster-t slope intervals and the declared confirmatory tests.\n")
    if contextfile.exists() and complete("context","nf4") and complete("context","fp16"):
        r=pd.read_csv(contextfile).query("metric == 'jsd'").iloc[0]
        discussion.append(f"The neutral-context longest-minus-original JSD contrast was {r.estimate:.5f} nats (95% CI [{r.ci_low:.5f}, {r.ci_high:.5f}]). This intervention introduces lexical content and shifts positions/attention, so even a nonzero contrast does not identify a pure effect of token count. Consistency and heterogeneity across three templates and languages must be considered alongside this aggregate.\n")
        t=pd.read_csv(ROOT/f"results/tables/context-{name}-nf4-template-contrasts.csv")
        t=t[t.dose.eq(128)&t.metric.eq("jsd")]
        directions=[]
        for lang,p in t.groupby("language"):
            sign="positive in all three families" if p.estimate.gt(0).all() else ("negative in all three families" if p.estimate.lt(0).all() else "mixed across the three families")
            directions.append(f"{lang}: {sign}")
        discussion.append("The longest-context point estimates were "+"; ".join(directions)+". This is a descriptive heterogeneity pattern; individual marginal subgroup intervals do not supersede the predeclared aggregate test.\n")
    nf4_gaps=ROOT/f"results/tables/main-{name}-nf4-english-contrasts.csv"
    if nf4_gaps.exists() and complete("main","nf4"):
        gaps=pd.read_csv(nf4_gaps)
        accuracy=gaps[gaps.metric.eq("accuracy_drop_pp")]
        if accuracy.ci_low.le(0).all() and accuracy.ci_high.ge(0).all():
            discussion.append("Every non-English-minus-English NF4 accuracy-penalty interval included zero. Thus the measured language differences in JSD do not establish a larger non-English accuracy penalty. Explaining distribution drift and explaining a task-performance gap are separate questions; the present data do not establish the latter gap relative to English.\n")
    if gemma_name and gemma_complete("second"):
        gr_path=ROOT/f"results/tables/second-{gemma_name}-nf4-regressions.csv"
        if gr_path.exists():
            r=pd.read_csv(gr_path).query("outcome == 'jsd' and specification == 'D' and term == 'log_tokens'").iloc[0]
            discussion.append(f"The Gemma-3-1B validation estimated an adjusted JSD change per length doubling of {r.effect_per_doubling:.5f} nats (95% CI [{r.doubling_ci_low:.5f}, {r.doubling_ci_high:.5f}]; 500 ID clusters). The matched-ID comparison avoids changing question composition between checkpoints. It still changes model size, architecture, training and language coverage, so neither agreement nor disagreement identifies tokenization as the mechanism.\n")
    matched_context=ROOT/"results/tables/cross-model-matched-context-contrasts.csv"
    if matched_context.exists() and gemma_complete("second_context"):
        mc=pd.read_csv(matched_context)
        r=mc[mc.model.eq("Gemma minus Qwen")&mc.metric.eq("jsd")].iloc[0]
        discussion.append(f"On the same 100 context IDs, the Gemma-minus-Qwen difference in longest-minus-original JSD change was {r.estimate:.5f} nats (paired bootstrap 95% CI [{r.ci_low:.5f}, {r.ci_high:.5f}]). This secondary comparison retains substantial uncertainty. Qwen's 300-ID contrast remains the primary intervention estimate; a different estimate or interval on the preselected 100-ID subset does not supersede it. Inconclusive tests do not establish equivalence.\n")
    discussion.append("JSD and centered logit drift quantify distribution/score perturbations, whereas accuracy depends on crossing decision boundaries. Signed D can improve even when accuracy decreases, especially with sharply peaked incorrect predictions; therefore these outcomes must be examined separately. Margin adjustment may capture baseline vulnerability but is not proven mediation and is mathematically coupled to D. Longer sequences are not deeper computation graphs.\n")
    discussion.append("[Marchisio et al. (2024)](https://aclanthology.org/2024.findings-emnlp.935/) motivates language-specific evaluation; [Petrov et al. (2023)](https://proceedings.neurips.cc/paper_files/paper/2023/hash/74bb24dca8334adce292883b4b651eda-Abstract-Conference.html) motivates measuring tokenizer length differences. Neither entails the present hypothesis. [Mekala et al. (2025)](https://aclanthology.org/2025.emnlp-main.479/) studies much longer contexts and several quantizers/models; our short forced-choice inputs and modest context extensions cannot be generalized to ≥64K contexts. Recent calibration-language work is relevant background, but NF4/FP4 here uses no calibration data, so its calibration recommendations are not directly tested. These comparisons do not establish exhaustive novelty.\n")
    discussion.append("## Amended semantic intervention\n\n"+para["discussion"]+"\n")
    discussion.append("Generalization is restricted to completed tested model/quantizer conditions, one CA benchmark, five translated languages, one instruction language, one forced-choice boundary and weight-only quantization. The stored BF16 checkpoints were cast to the explicitly required FP16 references; conclusions concern those references. A 1B/3B family comparison also changes size, training and architecture. Publisher alignment and automated validation do not replace exhaustive bilingual human verification. Fixed context texts may introduce domain overlaps despite neutral intent. Human semantic validation of paraphrases is unavailable and is not claimed. This course/graduation report retains outstanding author checks of the narrative, references and limitations before academic submission. It has not been externally submitted.\n")
    (directory/"discussion.md").write_text("\n".join(discussion))
    atomic_json(directory/"draft_provenance.json",{"model":model,"main_config_hash":digest(cfg),"coverage":coverage+validation_coverage,
                                                   "source":"saved measured CSV tables only; completeness-gated", "submitted":False,
                                                   "paraphrase_evidence_class":"exploratory supporting evidence; no human validation",
                                                   "paraphrase_review_evidence_sha256":load_json(ROOT/"manifests/paraphrase-approved.json").get("review_evidence_sha256") if (ROOT/"manifests/paraphrase-approved.json").exists() else None})
    print("Wrote measured Methods/Results/Discussion drafts",flush=True)
