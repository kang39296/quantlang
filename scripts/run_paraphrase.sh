#!/usr/bin/env bash
# Foreground, resumable continuation after explicit human review.
set -euo pipefail
cd "$(dirname "$0")/.."
unset PYTHONPATH
export PYTHONNOUSERSITE=1
export HF_HOME="$PWD/.cache/huggingface"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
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
stage prompt-freeze scripts/quantlang paraphrase-prompts --review-mode human
stage infer-fp16 scripts/quantlang infer --split paraphrase --precision fp16 --review-mode human
stage infer-nf4 scripts/quantlang infer --split paraphrase --precision nf4 --review-mode human
stage analysis scripts/quantlang analyze --scope paraphrase --review-mode human
stage resources qpython scripts/resource_report.py
stage status qpython scripts/update_research_status.py
stage source-hashes qpython scripts/snapshot_source.py
printf 'Completed measured paraphrase continuation; logs: %s\n' "$logdir"
