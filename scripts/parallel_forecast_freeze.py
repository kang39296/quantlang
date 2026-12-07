"""Freeze full-source Qwen NF4 probabilities in portable JSON."""
import json

import numpy as np
from scipy.special import expit

from parallel_forecast import NUMERIC, OUT, fit_model, load_frames


def apply_record(record, frame):
    linear = np.full(len(frame), record["intercept"])
    for col, mapping in record["categorical"].items():
        linear += frame[col].map(mapping).fillna(0).to_numpy()
    for col, term in record["numeric"].items():
        linear += (frame[col].to_numpy() - term["mean"]) / term["scale"] * term["coefficient"]
    return expit(linear)


def main():
    train = load_frames()["Qwen NF4"]
    records = {}
    for name, numeric in NUMERIC.items():
        fitted = fit_model(train, name)
        prep, model = fitted.steps[0][1], fitted.steps[1][1]
        coefficients = model.coef_[0]
        record = dict(intercept=float(model.intercept_[0]), categorical={}, numeric={})
        offset = 0
        for col, cats in zip(["language", "subject"], prep.named_transformers_["categorical"].categories_):
            record["categorical"][col] = dict(zip(cats, coefficients[offset:offset+len(cats)]))
            offset += len(cats)
        scaler = prep.named_transformers_["numeric"]
        for i,col in enumerate(numeric):
            record["numeric"][col] = dict(mean=scaler.mean_[i], scale=scaler.scale_[i], coefficient=coefficients[offset+i])
        np.testing.assert_allclose(apply_record(record,train), fitted.predict_proba(train)[:,1], rtol=0, atol=1e-7)
        records[name] = record
    payload = dict(source="Qwen NF4", train_rows=len(train), train_events=int(train.CW.sum()),
                   target_subject="reading comprehension", unknown_category_coefficient=0, models=records)
    (OUT / "frozen_source_models.json").write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    main()
