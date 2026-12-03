"""Draw final Figures 1, 2, 4 and S1–S5 with the publication's cohort and legend conventions."""
from importlib import import_module
import pandas as pd

figures = import_module("45_simd_legends")
g = figures.g
s = figures.s


def main():
    g.save = figures.plate
    s.save = figures.plate
    directory = g.ROOT / "outputs/analysis/publication_v4"
    directory.mkdir(parents=True, exist_ok=True)
    for db in g.dbs:
        f = g.features[db]
        grid, roc, pr = g.envelopes(f.event.to_numpy(), g.scores[db].M15.to_numpy(), f["person" if db=="mimiciv" else "site"])
        pd.DataFrame(dict(grid=grid, roc_lo=roc[0], roc_hi=roc[1], pr_lo=pr[0], pr_hi=pr[1])).to_csv(directory / (db+"_curve_intervals.csv"), index=False)
    for render in [g.flow, g.screen, figures.validated_curves, s.external, s.compression, s.contributions, s.decision, s.subgroups]:
        render()


if __name__ == "__main__":
    main()

