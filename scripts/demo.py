"""Exercise scoring with artificial parameters chosen for demonstration."""
import json
from transfer_ridge_inference import ROOT, ORDER, predict_transfer


def artificial_parameters():
    rules = json.loads((ROOT / "specifications/measurement_rules.json").read_text(encoding="utf8"))
    models = {}
    for name, inputs in ORDER.items():
        n = len(inputs)
        models[name] = dict(inputs=list(inputs), coefficient=[0.01] * n, center=[0.0] * n,
                            median=[0.0] * n, scale=[1.0] * n, intercept=-2.0)
    return {"variables": rules, "models": models}


if __name__ == "__main__":
    toy = artificial_parameters()
    for model in ORDER:
        p = predict_transfer({"age_years": 60, "icu_hours": 48, "bili": 3}, model, toy)
        print(f"Artificial {model} example: {p:.9f}")

