#!/usr/bin/env bash
# Safe to rerun. Each GPU condition is a distinct process; matching records are reused.
set -euo pipefail
cd "$(dirname "$0")/.."
stamp=$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p results/logs
test -f configs/main.frozen.json
for precision in fp16 nf4; do
  scripts/quantlang infer --split main --precision "$precision" > "results/logs/resume-${stamp}-main-${precision}.log" 2>&1
done
scripts/quantlang analyze --scope main --precision nf4 > "results/logs/resume-${stamp}-analyze-main.log" 2>&1
for precision in fp16 nf4; do
  scripts/quantlang infer --split context --precision "$precision" > "results/logs/resume-${stamp}-context-${precision}.log" 2>&1
done
scripts/quantlang analyze --scope context --precision nf4 > "results/logs/resume-${stamp}-analyze-context.log" 2>&1
if test -f configs/gemma-validation.frozen.json; then
  bash scripts/run_validation.sh
  exit 0
fi
# Access-blocked fallback: retain within-family validation without assuming auth.
scripts/quantlang smoke --precision fp4 > "results/logs/resume-${stamp}-smoke-fp4.log" 2>&1
scripts/quantlang infer --split main --precision fp4 > "results/logs/resume-${stamp}-main-fp4.log" 2>&1
scripts/quantlang analyze --scope main --precision fp4 > "results/logs/resume-${stamp}-analyze-fp4.log" 2>&1
scripts/quantlang audit > "results/logs/resume-${stamp}-audit.log" 2>&1
scripts/quantlang paper > "results/logs/resume-${stamp}-paper.log" 2>&1
