"""Export full-precision parameters from verified, locally generated fitted ridge pipelines."""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
from transfer_ridge_inference import ROOT, validate_model


def export(lock_file, model_dir):
    lock = json.loads(lock_file.read_text(encoding="utf8"))
    rules = json.loads((ROOT / "specifications/measurement_rules.json").read_text(encoding="utf8"))
    parameters = {"variables": rules, "models": {}}
    for name, key in [("full", "B15"), ("compact", "C"), ("bedside", "B6")]:
        entry = lock["models"][key]
        file = model_dir / entry["model_file"]
        if hashlib.sha256(file.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"The stored model differs from its development lock: {key}.")
        pipeline = joblib.load(file)
        imputer, scaler, ridge = [step for _, step in pipeline.steps]
        if list(ridge.classes_) != [0, 1]:
            raise ValueError("Expected binary hospital mortality with death coded as 1.")
        parameters["models"][name] = dict(inputs=entry["features"], median=imputer.statistics_.tolist(),
                                         center=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
                                         coefficient=ridge.coef_[0].tolist(), intercept=float(ridge.intercept_[0]))
        validate_model(parameters, name)
    return parameters


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, default=ROOT / "outputs/analysis/development_v2/development_lock.json")
    parser.add_argument("--models", type=Path, default=ROOT / "data/internal/v2_development")
    parser.add_argument("--output", type=Path, default=ROOT / "data/internal/transfer_ridge_parameters.json")
    a = parser.parse_args()
    output = export(a.lock, a.models)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf8")

