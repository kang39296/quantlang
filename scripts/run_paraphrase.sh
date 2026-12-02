#!/usr/bin/env bash
# Foreground, resumable continuation after complete independent AI review.
set -euo pipefail
cd "$(dirname "$0")/.."
unset PYTHONPATH
export PYTHONNOUSERSITE=1
export HF_HOME="$PWD/.cache/huggingface"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
run_path=${1:-$(cat results/paraphrase_ai_cross_review/latest-run.txt)}
stamp=$(date -u +%Y%m%dT%H%M%SZ)
logdir="results/logs/paraphrase-${stamp}"
mkdir -p "$logdir"
qpython() { .venv/bin/python "$@"; }
stage() {
    local label=$1
    shift
    printf '%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$label"
    "$@" > "$logdir/$label.log" 2>&1
}
trap 'code=$?; if [ "$code" -ne 0 ]; then printf "Stopped with status %s; logs: %s\n" "$code" "$logdir"; fi' EXIT
stage review-freeze qpython scripts/paraphrase_ai_review.py collect --run "$run_path"
stage prompt-freeze scripts/quantlang paraphrase-prompts --review-mode ai
stage infer-fp16 scripts/quantlang infer --split paraphrase --precision fp16 --review-mode ai
stage infer-nf4 scripts/quantlang infer --split paraphrase --precision nf4 --review-mode ai
stage analysis scripts/quantlang analyze --scope paraphrase --review-mode ai
stage draft-status qpython scripts/review_draft_report.py
stage paper scripts/quantlang paper
stage resources qpython scripts/resource_report.py
stage report qpython scripts/assemble_report.py
stage run-summary qpython scripts/write_run_summary.py
stage summary-ko qpython scripts/summary_ko.py
stage source-hashes qpython scripts/snapshot_source.py
printf 'Completed measured paraphrase continuation; logs: %s\n' "$logdir"
