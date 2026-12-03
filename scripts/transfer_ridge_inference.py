"""Score one live adult ICU transfer using raw preselected measurements and explicit model parameters."""
import argparse
import json
import math
from collections.abc import Mapping
from numbers import Real
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FULL = ["patient_age", "icu_hours", "hr", "map", "rr", "spo2", "alb", "log_bili",
        "log_inr", "log_cr", "na", "log_bun", "log_plt", "log_wbc", "hb"]
COMPACT = ["log_bili", "log_wbc", "log_bun", "hr", "icu_hours", "map", "na", "log_inr"]
ORDER = {"full": FULL, "compact": COMPACT, "bedside": FULL[:6]}


def finite_number(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def validate_model(parameters, model):
    if model not in ORDER:
        raise ValueError("Model must be full, compact or bedside.")
    if not isinstance(parameters, Mapping) or not isinstance(parameters.get("models"), Mapping):
        raise ValueError("The parameter file must contain a models object.")
    spec = parameters["models"].get(model)
    if not isinstance(spec, Mapping) or spec.get("inputs") != ORDER[model]:
        raise ValueError(f"Missing or incorrect ordered inputs for the {model} study model.")
    names = spec["inputs"]
    for key in ("coefficient", "median", "center", "scale"):
        a = spec.get(key)
        if not isinstance(a, list) or len(a) != len(names) or not all(map(finite_number, a)):
            raise ValueError(f"Invalid {key} array for {model}.")
    if not finite_number(spec.get("intercept")) or min(spec["scale"]) <= 0:
        raise ValueError("A finite intercept and strictly positive scales are required.")
    rules = parameters.get("variables")
    if not isinstance(rules, Mapping):
        raise ValueError("The parameter file must contain measurement rules.")
    for name in names:
        raw = {"patient_age": "age_years"}.get(name, name.removeprefix("log_"))
        rule = rules.get(name)
        if not isinstance(rule, Mapping) or rule.get("field") != raw:
            raise ValueError(f"Invalid input mapping for {name}.")
        if name not in ("patient_age", "icu_hours"):
            bounds = rule.get("range")
            if (not isinstance(bounds, list) or len(bounds) != 2 or not all(map(finite_number, bounds))
                    or bounds[0] >= bounds[1] or rule.get("log") is not name.startswith("log_")
                    or (rule["log"] and bounds[0] <= 0)):
                raise ValueError(f"Invalid measurement rule for {name}.")
    return spec


def predict_transfer(values, model="full", parameters=None):
    if model not in ORDER:
        raise ValueError("Model must be full, compact or bedside.")
    if parameters is None:
        file = ROOT / "data/internal/transfer_ridge_parameters.json"
        if not file.exists():
            raise FileNotFoundError("Supply parameters explicitly or run scripts/export_parameters.py after development. For an artificial example run scripts/demo.py.")
        parameters = json.loads(file.read_text(encoding="utf8"))
    if not isinstance(values, Mapping):
        raise ValueError("Input must be an object containing age_years and icu_hours.")
    age, duration = values.get("age_years"), values.get("icu_hours")
    if not finite_number(age) or age < 18 or not finite_number(duration) or duration < 0:
        raise ValueError("A finite adult age (18 years or older) and nonnegative ICU hours are required.")
    spec = validate_model(parameters, model)
    score = spec["intercept"]
    for j, name in enumerate(spec["inputs"]):
        rule = parameters["variables"][name]
        value = values.get(rule["field"])
        if name == "patient_age":
            x = min(90, age)
        elif name == "icu_hours":
            x = math.log1p(duration)
        elif value is not None and (not isinstance(value, Real) or isinstance(value, bool)):
            raise ValueError(f"Use a numeric value or null for {rule['field']}.")
        elif value is None or not math.isfinite(value) or not rule["range"][0] <= value <= rule["range"][1]:
            x = spec["median"][j]
        else:
            x = math.log(value) if rule["log"] else value
        score += spec["coefficient"][j] * (x - spec["center"][j]) / spec["scale"][j]
    if score >= 0:
        return 1 / (1 + math.exp(-score))
    odds = math.exp(score)
    return odds / (1 + odds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=ORDER, default="full")
    parser.add_argument("--input", type=Path, required=True, help="JSON object of raw measurements.")
    parser.add_argument("--parameters", type=Path, required=True)
    args = parser.parse_args()
    print(predict_transfer(json.loads(args.input.read_text(encoding="utf-8-sig")), args.model,
                           json.loads(args.parameters.read_text(encoding="utf-8-sig"))))

