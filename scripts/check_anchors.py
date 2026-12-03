"""Compare regenerated aggregate results with the precision reported in the manuscript."""
from pathlib import Path

import pandas as pd

analysis = Path(__file__).resolve().parents[1] / "outputs/analysis"
val = analysis / "validation_v2"
ext = analysis / "optimization_v9"
performance = pd.read_csv(val / "performance.csv").set_index(["db", "model", "metric"])
for db, n, deaths in [("mimiciv", 2269, 206), ("eicu", 3198, 196)]:
    row = performance.loc[(db, "B15", "auc")]
    assert (row.n, row.events) == (n, deaths)
assert round(performance.loc[("eicu", "B15", "auc"), "point"], 3) == 0.818
gain = pd.read_csv(val / "paired.csv").set_index(["db","comparison","metric"]).loc[("eicu","B15 minus B6","auc")]
conditional = pd.read_csv(ext / "missingness_and_compact.csv").set_index(["db","model","metric"]).loc[("eicu","D minus B","auc")]
for row, expected in [(gain, [0.101,0.071,0.129]), (conditional,[0.106,0.077,0.134])]:
    assert row[["point","lo","hi"]].round(3).tolist() == expected
quota = pd.read_csv(ext / "capacity.csv").query("subset=='All' and q==0.20").set_index("model")
for model, hits in [("B15",115),("C",107),("B6",84)]:
    assert tuple(quota.loc[model,["sites","slots","hits"]]) == (170,570,hits)
print("Cohort, discrimination, incremental value and hospital-quota anchors match.")

