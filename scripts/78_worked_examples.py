"""Reproduce three synthetic risks from the published rounded Table S8."""

import argparse
import math
from pathlib import Path

from score_table_s8 import load_table, predict_transfer


def examples(supplement):
    parameters = load_table(supplement)
    common = dict(
        age_years=60,
        icu_hours=48,
        hr=84,
        map=72,
        rr=18,
        spo2=96,
        alb=3,
        inr=1.4,
        cr=1.1,
        na=137,
        plt=150,
        wbc=7,
        hb=11,
    )
    for label, bilirubin, bun in [("A", 3, 24), ("B", 8, 55), ("C", 8, None)]:
        risk = predict_transfer(
            dict(common, bili=bilirubin, bun=bun), "full", parameters
        )
        yield label, bilirubin, bun, math.log(risk / (1 - risk)), risk


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--supplement", type=Path, required=True)
    for label, bilirubin, bun, log_odds, risk in examples(
        parser.parse_args().supplement
    ):
        print(
            f"{label}: bilirubin={bilirubin}, BUN={bun}, log odds={log_odds:.4f}, risk={risk:.3%}"
        )
