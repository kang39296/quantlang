# Reproduce the QuantLang sprint

Run from the repository root. The sprint reads the five checked-in measured-score bundles directly. CPU execution requires neither raw-shard restoration nor a tokenizer cache. Python 3.11.18 and the pinned CPU analysis packages below were used locally. Historical inference ran on the environment recorded in the original manifest. [Historical environment](../manifests/environment-initial.json) · [Sprint package versions and checksums](sprint_outputs/provenance.json)

## Set up a CPU environment

In a fresh checkout with Python 3.11:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r research/requirements.txt
```

The package install fetches Python software only. For the full test suite, also install the test imports of the legacy inference and authoring modules. The sprint itself uses the smaller analysis environment.

```bash
.venv/bin/python -m pip install pytest==8.3.5 PyYAML==6.0.2 torch==2.5.1 \
  transformers==4.51.3 datasets==3.5.1 huggingface_hub==0.30.2 \
  accelerate==1.6.0 sentencepiece==0.2.0
```

On Linux with a CPU-only PyTorch environment, install the same torch version from the CPU wheel index first. The source imports are resolved through `PYTHONPATH=src` or the configured pytest Python path.

## Verify and regenerate

```bash
shasum -a 256 -c research/SPRINT_PLAN.sha256
.venv/bin/python scripts/handover_artifacts.py verify
env PYTHONPATH=src HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
  OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  .venv/bin/python scripts/research_sprint.py
env PYTHONPATH=src MPLBACKEND=Agg .venv/bin/python scripts/sprint_figures.py
env PYTHONPATH=src .venv/bin/python scripts/sprint_report.py
env HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  MPLBACKEND=Agg .venv/bin/python -m pytest -q
git diff --exit-code -- requirements.lock.txt manifests/environment-initial.json results/handover results/processed results/tables results/figures
```

The commands regenerate the numerical tables, the five figures and their plot data, [FINAL_RESULTS.md](FINAL_RESULTS.md), and [MANUSCRIPT.md](MANUSCRIPT.md). The prose template is [manuscript_template.md](manuscript_template.md). [FINAL_REVIEW.md](FINAL_REVIEW.md) and [PRESENTATION.md](PRESENTATION.md) are curated interpretations of the same outputs. The archival report entry points still use their original tokenizer-based validation path. The sprint regenerates the manuscript independently using verified archived scores and recorded prompt identities.

For an independent run, pass `--output /tmp/quantlang-sprint-recheck` to `research_sprint.py` and `--source /tmp/quantlang-sprint-recheck` to `sprint_figures.py`. For the report build, use that same `--source` with a separate `--destination`. Report links assume the repository's default layout. CSV row ordering is deterministic. Small floating-point differences can occur across BLAS/platform versions. PDF creation timestamps may differ.

## Provenance and verification

- Bundle SHA-256 values and measured row counts come from [results/handover/manifest.json](../results/handover/manifest.json). The runner verifies all 58,719 scores before analysis. It selects exact split, language, condition, template, dataset/checkpoint revision, prompt hash, token hash, answer, subject and input length. Stored prediction and correctness are checked against the four measured scores.
- [Sprint provenance](sprint_outputs/provenance.json) records input and code hashes, the bootstrap seed (42), replicate count (2,000) and output-table hashes. The report renderer verifies source-table hashes. [Question folds](sprint_outputs/tables/question_folds.csv) and [held-out predictions](sprint_outputs/tables/forecast_predictions.csv) are retained for transfer and leakage checks.
- The rewriting check verifies final approval/source/review hashes, the bilingual worklist, hard targets, same options and gold labels, and serialized ordering. It checks stored IDs and approved text against the prompt manifest using hashes and the measured prompts. It uses recorded tokenization without retokenizing. [Rewriting audit](sprint_outputs/paraphrase_audit.json)
- The plots use Matplotlib and ship in PNG and vector PDF. Empirical figures have numerical source CSVs beside them. Historical tables and output figures are preserved. The original mixed testing table is retained for provenance, and the separated testing families are in the new [precision output](sprint_outputs/tables/precision.csv).
- The full suite passed 167 tests with 14 Matplotlib/pyparsing deprecation warnings. A second CPU run produced byte-identical versions of all 19 analysis CSVs. The 80 pooled forecasting scores agreed with scikit-learn's reference metrics, and all 18,025 held-out prediction rows agreed with the recorded fold map.
