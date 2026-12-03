"""Post hoc analyses from the frozen transfer cohort. Writes aggregate results only."""

import json, re
from importlib import import_module
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import chi2
from sklearn.metrics import roc_auc_score, brier_score_loss
import v2_models as m

OUT = m.ROOT / "outputs/analysis/extension_v16"
OUT.mkdir(parents=True, exist_ok=True)


def group_label(v):
    s = str(v or "").upper().strip()
    for starts, label in [
        (("WHITE", "CAUCASIAN"), "White"),
        (("BLACK", "AFRICAN AMERICAN"), "Black"),
        (("HISPANIC", "SOUTH AMERICAN"), "Hispanic/Latino"),
        (("ASIAN",), "Asian"),
        (("AMERICAN INDIAN", "NATIVE AMERICAN"), "American Indian/Alaska Native"),
        (("UNKNOWN", "UNABLE", "PATIENT DECLINED", "NAN", "NONE"), "Unknown"),
    ]:
        if s.startswith(starts):
            return label
    if not s:
        return "Unknown"
    if s == "OTHER/UNKNOWN":
        return "Other/unknown (source combined)"
    return "Other recorded category"


def scores(y, p, w, allmetrics):
    # Weighted Mann–Whitney statistic with half credit for ties.
    order = np.argsort(p, kind="stable")
    probs = p[order]
    labels = y[order]
    weights = w[order]
    start = np.r_[0, np.where(np.diff(probs) != 0)[0] + 1]
    pos = np.add.reduceat(weights * labels, start)
    neg = np.add.reduceat(weights * (1 - labels), start)
    if min(pos.sum(), neg.sum()) == 0:
        oe = pos.sum() / np.dot(w, p)
        return [np.nan, oe, np.nan, np.nan] if allmetrics else [np.nan, oe]
    auc = (pos * (neg.cumsum() - neg / 2)).sum() / (pos.sum() * neg.sum())
    oe = pos.sum() / np.dot(w, p)
    if not allmetrics:
        return [auc, oe]
    z = logit(p)
    off = 0.0
    a = 0.0
    b = 1.0
    for _ in range(35):
        pr = expit(off + z)
        step = np.dot(w, y - pr) / np.dot(w, pr * (1 - pr))
        off += step
        if abs(step) < 1e-8:
            break
    for _ in range(35):
        pr = expit(a + b * z)
        v = w * pr * (1 - pr)
        g = w * (y - pr)
        da, db = np.linalg.solve(
            [[v.sum(), v @ z], [v @ z, v @ (z * z)]], [g.sum(), g @ z]
        )
        a += da
        b += db
        if abs(da) + abs(db) < 1e-8:
            break
    return [auc, oe, off, b]


def evaluate(f, p, group, full=False):
    y = f.event.to_numpy(float)
    p = np.asarray(p)
    codes, units = pd.factorize(f[group])
    k = len(units)
    rng = np.random.default_rng(16012026)
    vals = scores(y, p, np.ones(len(y)), full)
    boot = []
    for _ in range(1000):
        w = np.bincount(rng.integers(k, size=k), minlength=k)[codes]
        boot.append(scores(y, p, w, full))
    lo, hi = np.nanquantile(boot, [0.025, 0.975], axis=0)
    out = dict(n=len(f), deaths=int(y.sum()), clusters=k)
    for name, v, l, h in zip(["auc", "oe", "offset", "slope"], vals, lo, hi):
        out.update({name: v, name + "_lo": l, name + "_hi": h})
    return out


def main():
    fetch = import_module("01_audit").fetch
    f, e = [
        pd.read_pickle(m.D / (db + "_features_v1.pkl")) for db in ["mimiciv", "eicu"]
    ]
    dev, ext = [
        pd.read_pickle(m.I / (x + "_scores.pkl")) for x in ["development", "external"]
    ]
    assert f.index.equals(dev.index) and e.index.equals(ext.index)
    meta = fetch(
        "mimiciv",
        "SELECT DISTINCT a.hadm_id AS adm,a.subject_id AS person,a.race,p.anchor_year,p.anchor_year_group FROM mimiciv_hosp.admissions a JOIN mimiciv_hosp.patients p USING(subject_id) WHERE a.hadm_id=ANY(%s)",
        (f.adm.tolist(),),
    )
    assert meta.adm.is_unique and len(meta) == len(f)
    f = f.join(
        meta.set_index(["adm", "person"]), on=["adm", "person"], validate="one_to_one"
    )
    assert f.anchor_year.notna().all()
    meta = fetch(
        "eicu",
        "SELECT DISTINCT patientunitstayid AS id,ethnicity FROM eicu.patient WHERE patientunitstayid=ANY(%s)",
        (e.index.tolist(),),
    )
    assert meta.id.is_unique and len(meta) == len(e)
    e = e.join(meta.set_index("id"), validate="one_to_one")
    years = f.anchor_year_group.str.extract(r"(\d{4})\s*-\s*(\d{4})").astype(int)
    lower = years[0] + pd.to_datetime(f.stop).dt.year - f.anchor_year
    upper = years[1] + pd.to_datetime(f.dischtime).dt.year - f.anchor_year
    early = upper <= 2013
    late = lower >= 2014
    overlap = late & f.person.isin(f.loc[early, "person"])
    flow = pd.DataFrame(
        {
            "source_anchor": f.anchor_year_group,
            "era": np.select(
                [early, overlap, late],
                ["Early training", "Later, patient overlap", "Later evaluation"],
                default="Cutoff uncertain",
            ),
            "death": f.event.astype(int),
        }
    )
    flow.groupby(["source_anchor", "era"]).death.agg(["size", "sum"]).to_csv(
        OUT / "era_flow.csv"
    )
    train = f[early]
    test = f[late & ~overlap]
    assert set(train.person).isdisjoint(test.person)
    x = train[m.F].to_numpy()
    y = train.event.to_numpy(int)
    folds = m.splits(y, train.person.to_numpy(), 4, m.SEED)
    # Re-select the ridge penalty within early data, independent of the original full-period tuning.
    trials = []
    for c in m.CS:
        p = np.zeros(len(y))
        for t, v in folds:
            p[v] = (
                m.pipeline("Ridge", {"C": c}, m.SEED)
                .fit(x[t], y[t])
                .predict_proba(x[v])[:, 1]
            )
        trials.append((-roc_auc_score(y, p), brier_score_loss(y, p), c))
    best = min(trials)[2]
    period = []
    for c in [best]:
        fit = m.pipeline("Ridge", {"C": c}, m.SEED).fit(x, y)
        for name, data, cluster in [
            ("Later MIMIC-IV", test, "person"),
            ("eICU", e, "site"),
        ]:
            p = fit.predict_proba(data[m.F].to_numpy())[:, 1]
            period.append(
                dict(
                    training="Early only",
                    C=c,
                    evaluation=name,
                    **evaluate(data, p, cluster, True),
                )
            )
    period.append(
        dict(
            training="All development years",
            C=0.02,
            evaluation="eICU",
            **evaluate(e, ext.B15, "site", True),
        )
    )
    pd.DataFrame(period).to_csv(OUT / "temporal.csv", index=False)
    (OUT / "design.json").write_text(
        json.dumps(
            dict(
                early_n=len(train),
                early_deaths=int(train.event.sum()),
                late_n=len(test),
                late_deaths=int(test.event.sum()),
                removed_overlap=int(overlap.sum()),
                uncertain=int((~early & ~late).sum()),
                early_selected_C=best,
            ),
            indent=2,
        )
    )
    demographics = []
    for db, frame, raw, pr, grp in [
        ("MIMIC-IV", f, "race", dev.B15, "person"),
        ("eICU", e, "ethnicity", ext.B15, "site"),
    ]:
        for category, sub in frame.groupby(frame[raw].map(group_label)):
            n = len(sub)
            events = int(sub.event.sum())
            if db == "eICU" and category == "American Indian/Alaska Native":
                category = "Native American"
            row = dict(db=db, category=category, n=n, deaths=events)
            if min(events, n - events) >= 10:
                row.update(evaluate(sub, pr.loc[sub.index], grp))
            demographics.append(row)
    pd.DataFrame(demographics).to_csv(OUT / "demographics.csv", index=False)
    # Exact ranking breakpoints for the nominal quota, with study ID only as a local tie breaker.
    from fractions import Fraction
    from collections import defaultdict

    result = []
    for model in ["B15", "C", "B6"]:
        for name, groups in [
            ("Pooled", [e]),
            ("Within hospital", [sub for _, sub in e.groupby("site")]),
        ]:
            steps = defaultdict(lambda: np.zeros(2, int))
            steps[Fraction(0, 1)]
            for sub in groups:
                order = (
                    ext.loc[sub.index, model]
                    .sort_index()
                    .sort_values(ascending=False, kind="stable")
                    .index
                )
                for k, hit in enumerate(
                    sub.event.loc[order[: 3 * len(order) // 10]], 1
                ):
                    steps[Fraction(k, len(order))] += [1, int(hit)]
            totals = np.zeros(2, int)
            for q in sorted(
                set(steps) | {Fraction(1, 10), Fraction(1, 5), Fraction(3, 10)}
            ):
                totals += steps[q]
                result.append(
                    dict(
                        model=model,
                        rule=name,
                        quota=float(q),
                        reviewed=totals[0],
                        deaths=totals[1],
                    )
                )
    pd.DataFrame(result).to_csv(OUT / "yield.csv", index=False)
    hospitals = (
        e.assign(expected=ext.B15)
        .groupby("site")
        .agg(
            n=("event", "size"), observed=("event", "sum"), expected=("expected", "sum")
        )
    )
    # Small sites share one descriptive row; do not expose individual risks from singleton sites.
    h = hospitals[hospitals.n >= 10].sort_values(["n", "expected"]).copy()
    h["kind"] = "Hospital"
    small = hospitals[hospitals.n < 10]
    for label, df in [
        ("Smaller hospitals pooled", small),
        ("All hospitals", hospitals),
    ]:
        h.loc[label] = [df.n.sum(), df.observed.sum(), df.expected.sum(), label]
    h["oe"] = h.observed / h.expected
    h["lo"] = np.where(
        h.observed > 0, chi2.ppf(0.025, 2 * h.observed) / 2 / h.expected, 0
    )
    h["hi"] = chi2.ppf(0.975, 2 * (h.observed + 1)) / 2 / h.expected
    h.reset_index(drop=True).to_csv(OUT / "hospitals.csv", index=False)
    print("Aggregates complete", len(hospitals), len(small), best)


if __name__ == "__main__":
    main()
