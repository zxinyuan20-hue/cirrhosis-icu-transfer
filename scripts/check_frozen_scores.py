"""Compare synthetic raw-input scores directly with locally held original ridge estimators."""
import argparse
import json
import math
from pathlib import Path

import joblib
import numpy as np
from export_parameters import export
from transfer_ridge_inference import ROOT, FULL, predict_transfer

# Independent raw-to-analysis expectations for synthetic cases. Missing features remain NaN.
CASES = [
    ({"age_years": 60, "icu_hours": 48}, {"patient_age": 60, "icu_hours": math.log1p(48)}),
    ({"age_years": 99, "icu_hours": 0, "hr": 250, "alb": None},
     {"patient_age": 90, "icu_hours": 0, "hr": 250}),
    ({"age_years": 70, "icu_hours": 96, "bili": -1, "na": 99, "spo2": 49},
     {"patient_age": 70, "icu_hours": math.log1p(96), "na": 99}),
    ({"age_years": 18, "icu_hours": 2, "hr": 82, "map": 75, "rr": 20, "spo2": 96, "alb": 3,
      "bili": 2, "inr": 1.4, "cr": 1.1, "na": 137, "bun": 24, "plt": 150, "wbc": 7, "hb": 11},
     dict(zip(FULL, [18, math.log1p(2), 82, 75, 20, 96, 3, math.log(2), math.log(1.4),
                     math.log(1.1), 137, math.log(24), math.log(150), math.log(7), 11]))),
    ({"age_years": 60, "icu_hours": 240, "rr": 86, "wbc": .05, "bili": 100},
     {"patient_age": 60, "icu_hours": math.log1p(240), "log_wbc": math.log(.05), "log_bili": math.log(100)}),
]


def check(lock_path, model_dir, parameters):
    specs = json.loads(lock_path.read_text(encoding="utf8"))["models"]
    reference = export(lock_path, model_dir)  # checks each model file against its lock
    if parameters != reference:
        raise ValueError("Supplied scoring parameters differ from the original locked estimators.")
    errors = {}
    for model, key in [("full","B15"), ("compact","C"), ("bedside","B6")]:
        entry = specs[key]
        estimator = joblib.load(model_dir / entry["model_file"])
        matrix = [[features.get(k, np.nan) for k in entry["features"]] for _, features in CASES]
        expected = estimator.predict_proba(np.asarray(matrix, dtype=float))[:, 1]
        actual = [predict_transfer(raw, model, parameters) for raw, _ in CASES]
        np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0)
        errors[model] = float(np.max(np.abs(np.asarray(actual)-expected)))
    return errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, default=ROOT / "outputs/analysis/development_v2/development_lock.json")
    parser.add_argument("--models", type=Path, default=ROOT / "data/internal/v2_development")
    parser.add_argument("--parameters", type=Path, default=ROOT / "data/internal/transfer_ridge_parameters.json")
    args = parser.parse_args()
    print(json.dumps(check(args.lock, args.models, json.loads(args.parameters.read_text(encoding="utf8"))), indent=2))

