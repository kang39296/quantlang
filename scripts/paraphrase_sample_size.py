"""Planning sensitivity, not observed power or a change to frozen sample size."""
import csv
import json
import math
from datetime import datetime, timezone

from statsmodels import __version__ as statsmodels_version
from statsmodels.stats.power import TTestPower

from quantlang import ROOT
from quantlang.io import atomic_json


def main():
    with (ROOT / "manifests/paraphrase_review.csv").open() as file:
        review = list(csv.DictReader(file))
    ids = {row["sample_id"] for row in review}
    alpha = .05 / 3  # Conservative first Holm threshold; planning only.
    solver = TTestPower()
    rows = [{"independent_question_ids": n, "target_power": .8,
             "planning_alpha_two_sided": alpha,
             "minimum_standardized_paired_difference": float(solver.solve_power(
                 nobs=n, alpha=alpha, power=.8, alternative="two-sided"))}
            for n in [100, 150, 200, 400, 500, 1000]]
    required = [{"standardized_paired_difference": effect,
                 "required_question_ids_rounded_up": math.ceil(solver.solve_power(
                     effect_size=effect, alpha=alpha, power=.8, alternative="two-sided"))}
                for effect in [.1, .15, .2, .25]]
    assumptions = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "statsmodels_version": statsmodels_version,
        "review_rows": len(review), "preselected_unique_question_ids": len(ids),
        "model_outcomes_read": False, "protocol_or_sample_changed": False,
        "test": "two-sided paired t approximation to a within-question mean contrast",
        "effect_definition": "mean ID-level long-minus-short JSD contrast / SD across IDs; English/Korean repeated measures remain within question ID, with language pairing preserved in any declared aggregate",
        "alpha": alpha, "target_power": .8,
        "multiple_testing": "0.05/3 is a conservative planning threshold for the existing three-test Holm family; actual Holm thresholds depend on rank",
        "limitations": [
            "not an empirical power estimate for Experiment 3B",
            "no approved paraphrase-outcome pilot supplies the contrast SD in JSD units",
            "actual planned test is question-ID bootstrap; t approximation may differ",
            "approval exclusions, language pairing and achieved length separation affect interpretation",
            "repeated conditions, precisions and translations do not create new question IDs",
            "no significance-based stopping or post-result sample-size change is authorized"],
        "method_reference": "https://www.statsmodels.org/v0.14.4/generated/statsmodels.stats.power.TTestPower.solve_power.html",
        "sensitivity": rows, "required_sample_sizes": required,
    }
    path = ROOT / "results/tables/paraphrase-sample-size-planning.csv"
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    atomic_json(ROOT / "results/paraphrase-sample-size-planning.json", assumptions)
    print(json.dumps(assumptions, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
