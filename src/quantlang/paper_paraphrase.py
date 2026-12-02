"""Measured Experiment 3B narrative; unavailable results remain unavailable."""
from collections import Counter
import hashlib

import pandas as pd

from . import ROOT
from .io import load_json


def paraphrase_sections(model,coverage):
    approval_path=ROOT/"manifests/paraphrase-approved.json"
    if not approval_path.exists():
        return {"complete":False,"methods":"The user reported on 2026-12-02 that human reviewers were unavailable. An independent AI-only cross-review protocol was therefore adopted prospectively for Experiment 3B, after main/context outcomes were known. Review and evidence freezing remain incomplete; no amended Experiment 3B outcome is reported.",
                "results":"Experiment 3B remains pending independent AI cross-review and frozen inputs. Human validation is unavailable; no result is imputed.",
                "discussion":"No semantic-paraphrase result is available yet. Any amended AI-only intervention must be treated as exploratory supporting evidence without human semantic validation."}
    approval=load_json(approval_path)
    ai=approval.get("review_type")=="ai_cross_review"
    n=len({r["sample_id"] for r in approval["decisions"]})
    n_selected=len(load_json(ROOT/"manifests/splits.json")["paraphrase"])
    complete=all(any(r["split"]=="paraphrase" and r["precision"]==p and r["missing"]==0 for r in coverage) for p in ["fp16","nf4"])
    methods=(f"The original worklist contained {n_selected} preselected IDs in English and Korean. The final intervention retained {n} complete bilingual IDs and excluded {n_selected-n} without replacement. Only question wording changed; options/order/gold labels were retained. Short and long targets were 70–85% and 130–160% of original question tokens; misses were retained and reported. Both precisions used identical frozen text. Original scores were reused only for identical serialized inputs. Contrasts average languages within question ID and use 2,000 paired ID-bootstrap replicates with seed 42. The declared perturbation contrast is long-minus-short JSD; signed D, accuracy penalty and centered drift, language-specific contrasts and comparisons with original wording are reported separately. ")
    if ai:
        methods+=("On 2026-12-02, because human reviewers could not be recruited, the user authorized replacing the original human-approval requirement with AI-only cross-review. This amendment was made before any Experiment 3B inference but after main/context results were known. Two new Codex agents, started without inherited conversation history, independently reviewed every one of 400 language rows and 800 variants each. They saw source questions, fixed options/gold labels and current variants, but not the hypothesis, length targets, old critiques, each other's judgments or model outcomes. A separate adjudicator investigated discrepancies and authored repairs; both original reviewers reassessed final text, with at most two follow-up rounds per row even without text changes. Issues required recorded closure evidence; unresolved cases were excluded symmetrically across languages. AI findings were stored separately from blank human fields. Exact source/text/evidence hashes and agent identities are retained. The agents may share a base model; exact service checkpoint identifiers and transport/compute details were not exposed. Raw artifacts retain agent-authored judgment JSON, not hidden reasoning or full service envelopes. This supports exploratory evidence, not established semantic equivalence. The existing three-test Holm family is retained, with the measured amended Experiment 3B contrast replacing its previous unobserved placeholder only after completion. ")
    results=f"Final input freeze: {n} paired IDs / {2*n} language rows; {n_selected-n} IDs excluded. Human semantic validation: {'none' if ai else 'recorded human approvals'}. "
    if not complete:
        return {"complete":False,"methods":methods,"results":results+"Inference/analysis is incomplete; no Experiment 3B effect is reported.",
                "discussion":"The intervention is not yet complete. No effect is inferred from approved inputs alone."}
    stem=f"paraphrase-{model.split('/')[-1]}-nf4"
    contrast=pd.read_csv(ROOT/f"results/tables/{stem}-primary-contrast.csv")
    expected={"jsd","D","centered_drift","accuracy_drop_pp"}
    if set(contrast.metric)!=expected or len(contrast)!=4 or set(contrast.N_ids)!={n}:
        raise RuntimeError("Paraphrase report requires complete measured contrasts on approved IDs")
    provenance=load_json(ROOT/f"results/processed/{stem}-analysis-provenance.json")
    if provenance.get("review_evidence_sha256")!=approval.get("review_evidence_sha256"):
        raise ValueError("Paraphrase analysis provenance does not match frozen review")
    for relative,expected_hash in provenance["artifact_sha256"].items():
        if hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()!=expected_hash:
            raise ValueError("Paraphrase report table differs from measured analysis")
    results+="Measured long-minus-short quantization-penalty contrasts (positive values indicate larger perturbation/penalty for long wording):\n\n"+contrast[["metric","estimate","ci_low","ci_high","N_ids","N_rows","p_raw"]].to_markdown(index=False,floatfmt=".6g")+"\n\n"
    corrected=pd.read_csv(ROOT/"results/tables/confirmatory-tests.csv")
    corrected=corrected[corrected.test.eq("paraphrase_long_short")]
    if len(corrected)!=1:
        raise RuntimeError("Paraphrase Holm-family result missing")
    c=corrected.iloc[0]
    results+=f"The amended JSD test has raw p={c.p_raw:.6g} and Holm-adjusted p={c.p_holm:.6g} within the unchanged three-test NF4 family. Its exploratory design status remains explicit.\n\n"
    targets=ROOT/"results/tables/paraphrase-target-attainment.csv"
    length_limit=""
    if targets.exists():
        target_frame=pd.read_csv(targets)
        variants=target_frame[target_frame.condition.ne("original")]
        total=int(variants.N.sum())
        misses=int((variants.N*(1-variants.target_met_rate)).sum().round())
        length_limit=f"Among retained variants, {misses}/{total} ({100*misses/total:.1f}%) missed their nominal question-token interval and were retained. "
        results+="Actual question-token ratios and target attainment among retained inputs:\n\n"+target_frame.to_markdown(index=False,floatfmt=".6g")+"\n\n"+length_limit+"\n\n"
    composition=ROOT/"results/tables/paraphrase-review-subject-counts.csv"
    if composition.exists():
        results+="Selection by subject is recorded in `paraphrase-review-subject-counts.csv`; language-specific exclusion reasons are in `paraphrase-review-language-decisions.csv`. These text-only review exclusions do not change the original main/context samples.\n\n"
    ordering=ROOT/f"results/tables/{stem}-length-order-summary.csv"
    if ordering.exists():
        ordering_frame=pd.read_csv(ordering)
        results+="Actual serialized-token separation and ordering (all retained pairs, with no length-based exclusions):\n\n"+ordering_frame.to_markdown(index=False,floatfmt=".6g")+"\n\n"
        length_limit+=("Strict short<original<long serialized-length ordering held for "+
            "; ".join(f"{100*r.strict_order_fraction:.1f}% of {r.language} rows" for r in ordering_frame.itertuples())+". "+
            "Mean long-minus-short separation was "+"; ".join(f"{r.mean_long_minus_short_tokens:.2f} tokens ({r.language})" for r in ordering_frame.itertuples())+". ")
    language_contrasts=pd.read_csv(ROOT/f"results/tables/{stem}-all-contrasts.csv")
    language_contrasts=language_contrasts[language_contrasts.contrast.eq("long_minus_short")&language_contrasts.language.ne("pooled")&language_contrasts.metric.isin(["jsd","accuracy_drop_pp"])]
    results+=("Descriptive language-specific long-minus-short contrasts (marginal95% intervals; no new confirmatory language-difference test):\n\n"+
              language_contrasts[["language","metric","estimate","ci_low","ci_high","N_ids"]].to_markdown(index=False,floatfmt=".6g")+"\n\n")
    results+=(f"Language-specific and original-wording comparisons are in `{stem}-all-contrasts.csv`; per-condition token lengths, FP16/NF4 accuracies and all declared metrics are in `{stem}-summary.csv`. These secondary comparisons are descriptive marginal 95% intervals.\n")
    if ai:
        evidence=load_json(ROOT/"manifests/paraphrase-ai-review.json")
        run=ROOT/approval["review_provenance"].get("run",evidence.get("run",""))
        if (run/"reviewer-a/review-round0.jsonl").exists():
            import json
            counts={}
            row_agreement=[]
            reviews=[]
            for role in ["a","b"]:
                rows=[json.loads(line) for line in (run/f"reviewer-{role}/review-round0.jsonl").read_text().splitlines() if line.strip()]
                counts[role]=dict(Counter(r[v]["verdict"] for r in rows for v in ["short","long"]))
                reviews.append({(r["sample_id"],r["language"]):r for r in rows})
            for key,a in reviews[0].items():
                b=reviews[1][key]
                row_agreement.append(all(a[v]["verdict"]==b[v]["verdict"] for v in ["short","long"]))
            results+=f"Initial independent variant judgments: A={counts['a']}, B={counts['b']}. Both variant verdict labels agreed exactly for {sum(row_agreement)}/{len(row_agreement)} rows; agreement does not measure semantic truth.\n"
            edits=run/"edits.jsonl"
            if edits.exists():
                events=[json.loads(s) for s in edits.read_text().splitlines() if s.strip()]
                changed={(e['sample_id'],e['language']) for e in events}
                results+=f"The final review stage recorded {len(events)} edit events across {len(changed)} rows. All rounds and unresolved exclusions remain archived.\n"
    j=contrast.set_index("metric").loc["jsd"]
    interval="includes zero" if j.ci_low<=0<=j.ci_high else "excludes zero"
    discussion=(f"The amended Experiment 3B long-minus-short JSD estimate was {j.estimate:.6f} nats (95% CI [{j.ci_low:.6f},{j.ci_high:.6f}]); this interval {interval}. The estimate concerns these exact retained wording changes, not a pure causal effect of token count. Lexical choice, information presentation and question difficulty may change despite AI screening. AI agreement cannot establish semantic equivalence; shared-model errors and gold-visible judgments remain possible. Symmetric semantic-quality exclusions preserve paired support but can change subject/difficulty composition, and fewer retained IDs reduce precision. Compare3B with the 300-ID context intervention without substituting samples or treating unequal interventions as the same causal manipulation. Nonsignificance does not establish no effect or equivalence. Recorded accuracy measures agreement with publisher gold labels; AI source flags alone do not establish that those labels are erroneous. Human review of the final report remains an author's responsibility before academic submission; it is not represented as completed bilingual item validation.")
    discussion+="\n\n"+length_limit+"The achieved length manipulation was weaker and less uniform than planned; categorical wording labels cannot be treated as a fixed token dose. No target-based exclusions or replacement IDs were introduced. "
    jsd_languages=language_contrasts[language_contrasts.metric.eq("jsd")]
    discussion+=("Descriptive language-specific JSD estimates were "+
        "; ".join(f"{r.estimate:+.5f} [{r.ci_low:+.5f},{r.ci_high:+.5f}] ({r.language})" for r in jsd_languages.itertuples())+
        ". These estimates do not constitute a corrected test of between-language heterogeneity. A language-specific marginal interval cannot replace the declared pooled result or establish a universal length mechanism.")
    return {"complete":True,"methods":methods,"results":results,"discussion":discussion}
