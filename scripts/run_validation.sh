#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
stamp=$(date -u +%Y%m%dT%H%M%SZ)
logdir="results/logs/validation-${stamp}"
mkdir -p "$logdir"
model="google/gemma-3-1b-it"
test -f configs/gemma-validation.frozen.json
for precision in fp16 nf4; do
  scripts/quantlang smoke --model "$model" --precision "$precision" > "$logdir/gemma-smoke-${precision}.log" 2>&1
done
for precision in fp16 nf4; do
  scripts/quantlang infer --model "$model" --split second --precision "$precision" > "$logdir/gemma-second-${precision}.log" 2>&1
done
scripts/quantlang analyze --model "$model" --split second --scope main --precision nf4 > "$logdir/analyze-gemma-second.log" 2>&1
for precision in fp16 nf4; do
  scripts/quantlang infer --model "$model" --split second_context --precision "$precision" > "$logdir/gemma-context-${precision}.log" 2>&1
done
scripts/quantlang analyze --model "$model" --split second_context --scope context > "$logdir/analyze-gemma-context.log" 2>&1
scripts/quantlang audit --model "$model" > "$logdir/audit-gemma.log" 2>&1
env -u PYTHONPATH PYTHONNOUSERSITE=1 .venv/bin/python scripts/cross_model_report.py > "$logdir/cross-model-report.log" 2>&1
scripts/quantlang smoke --precision fp4 > "$logdir/smoke-fp4.log" 2>&1
scripts/quantlang infer --split main --precision fp4 > "$logdir/main-fp4.log" 2>&1
scripts/quantlang analyze --scope main --precision fp4 > "$logdir/analyze-main-fp4.log" 2>&1
scripts/quantlang audit > "$logdir/audit.log" 2>&1
env -u PYTHONPATH PYTHONNOUSERSITE=1 .venv/bin/python scripts/prepare_draft_model.py > "$logdir/prepare-draft-model.log" 2>&1
env -u PYTHONPATH PYTHONNOUSERSITE=1 .venv/bin/python scripts/draft_paraphrases.py > "$logdir/paraphrase-drafts.log" 2>&1
env -u PYTHONPATH PYTHONNOUSERSITE=1 .venv/bin/python scripts/repair_draft_format.py > "$logdir/draft-format-recovery.log" 2>&1
env -u PYTHONPATH PYTHONNOUSERSITE=1 .venv/bin/python scripts/repair_draft_format.py --native-single > "$logdir/draft-native-recovery.log" 2>&1
env -u PYTHONPATH PYTHONNOUSERSITE=1 .venv/bin/python scripts/review_draft_report.py --refresh-flags > "$logdir/draft-review-status.log" 2>&1
scripts/quantlang paper > "$logdir/paper.log" 2>&1
