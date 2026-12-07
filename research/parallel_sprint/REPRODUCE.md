# Reproduce the parallel sprint

Use the CPU environment from [the preceding sprint](../REPRODUCE.md). Run commands from the repository root. Archive reads use the original frozen splits, revisions and fixed four-candidate scoring. Use the recorded source snapshot for independent validation. Running the format script regenerates it with the installed sklearn version. Verify the freeze before using the regenerated version.

```bash
export PYTHONPATH=src HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
shasum -a 256 -c research/parallel_sprint/FROZEN_PROTOCOL.sha256
.venv/bin/python scripts/handover_artifacts.py verify
.venv/bin/python scripts/parallel_format.py
.venv/bin/python scripts/parallel_forecast.py A1
.venv/bin/python scripts/parallel_forecast.py A3
.venv/bin/python scripts/parallel_forecast.py A4
.venv/bin/python scripts/parallel_policy.py
.venv/bin/python scripts/parallel_tables.py
.venv/bin/python scripts/sprint_report.py
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q
```

Read [the protocol](FROZEN_PROTOCOL.md) and the linked stream-specific plans for model features, held-out selection mechanics, confidence intervals, gates, and seed settings. [Forecast and calibration files](forecast/) · [Audit and routing data and figures](policy/) · [Format comparison](severity/) · [External validation inputs and model freeze](external/)
