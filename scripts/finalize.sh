#!/usr/bin/env bash
# Run after run_validation.sh exits successfully. No model inference is repeated.
set -euo pipefail
cd "$(dirname "$0")/.."
stamp=$(date -u +%Y%m%dT%H%M%SZ)
logdir="results/logs/final-${stamp}"
mkdir -p "$logdir"
qpython() { env -u PYTHONPATH PYTHONNOUSERSITE=1 .venv/bin/python "$@"; }
qpython -c 'from quantlang import ROOT; from quantlang.io import load_json; c=load_json(ROOT/"paper/draft_provenance.json")["coverage"]; assert c and all(r["missing"]==0 for r in c), "Complete saved coverage required before finalization"'
qpython -m compileall -q src scripts
qpython -m pytest -q > "$logdir/tests.log" 2>&1
scripts/quantlang preflight > "$logdir/preflight.log" 2>&1
# This representative end-to-end resume must return before checkpoint loading.
scripts/quantlang infer --split main --precision nf4 > "$logdir/resume-main-nf4.log" 2>&1
qpython -c 'from pathlib import Path; import sys; p=Path(sys.argv[1]); assert p.read_text().strip()=="All matching inference already complete: 9695", p.read_text()' "$logdir/resume-main-nf4.log"
if [ -f manifests/paraphrase-ai-review.json ]; then
    qpython scripts/review_draft_report.py > "$logdir/review-drafts.log" 2>&1
else
    qpython scripts/review_draft_report.py --refresh-flags > "$logdir/review-drafts.log" 2>&1
fi
qpython scripts/resource_report.py > "$logdir/resources.log" 2>&1
qpython scripts/draft_resource_report.py > "$logdir/draft-resources.log" 2>&1
qpython scripts/refresh_margin_figures.py > "$logdir/margin-figures.log" 2>&1
qpython scripts/refresh_latex.py > "$logdir/latex-tables.log" 2>&1
qpython scripts/assemble_report.py > "$logdir/report.log" 2>&1
qpython scripts/write_run_summary.py > "$logdir/run-summary.log" 2>&1
qpython scripts/summary_ko.py > "$logdir/summary-ko.log" 2>&1
qpython scripts/snapshot_source.py > "$logdir/source-hashes.log" 2>&1
printf 'Final verification logs: %s\n' "$logdir"
