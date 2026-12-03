# Cirrhosis ICU transfer mortality prediction

Reproducibility code for *Predicting in-hospital mortality at ICU transfer in adults with cirrhosis: model development and external validation in two retrospective cohorts*.

The prediction time is live transfer from the first ICU stay of a hospitalization to a ward or intermediate-care unit. The outcome is death during the remainder of that hospitalization, including after an ICU readmission. MIMIC-IV provided development data. eICU provided external validation. The comparison of 6 bedside inputs with 15 bedside and laboratory inputs holds the ridge regression family fixed.

## Start without clinical data

Use Python 3.11. The demonstration, tests and rounded published equation require only the Python standard library.

```sh
python -m unittest discover -s tests -v
python scripts/demo.py
python run.py all --list
```

The demo uses explicitly artificial coefficients and a synthetic transfer. To score the **published full model approximately**, supply your own copy of the paper's editable Word supplement containing Table S8. The reader checks the 15 row labels, column order and intercept before calculating a probability.

```sh
python scripts/score_table_s8.py --supplement "Additional file 2.docx" --input example_input.json
```

## Run the study with credentialed data

Use a clean working copy in an approved private environment. Obtain [MIMIC-IV v2.2](https://physionet.org/content/mimiciv/2.2/), [MIMIC-IV-Note v2.2](https://physionet.org/content/mimic-iv-note/2.2/) and [eICU-CRD v2.0](https://physionet.org/content/eicu-crd/2.0/) through PhysioNet. Import them into PostgreSQL, including the derived relations described below. Install the analysis environment:

```sh
python -m venv .venv
# Activate the environment, then install the analysis dependencies.
python -m pip install -r requirements.txt
python scripts/check_database.py
```

Use libpq's standard host, port, user and password-file configuration. The database names default to `mimiciv` and `eicu`. Set `CIRRHOSIS_MIMIC_DB` and `CIRRHOSIS_EICU_DB` when your database names differ. Source queries use read-only sessions. The schema preflight checks access to the required relations and to the eICU timing and measurement columns.

**eICU prerequisite.** The original analysis queried `eicu.pivoted_vital` with stay identifier, chart and entry offsets, heart rate, respiratory rate, oxygen saturation, and invasive/noninvasive mean arterial pressure. The SQL used to build this upstream relation was unavailable. A standard raw eICU installation alone cannot reproduce its contents. The provided extraction and timing audits begin at this relation. A locally rebuilt equivalent requires independent comparison of measurement coverage, timing and selected values. MIMIC-IV additionally requires `mimiciv_derived.icustay_detail`, `mimiciv_derived.first_day_sofa` and the linked radiology notes.

Run the stages in order, or use `python run.py all`. On Windows, activate the virtual environment with `.venv\Scripts\Activate.ps1`; on macOS/Linux use `source .venv/bin/activate`.

| Command | Work performed | Principal local outputs |
| --- | --- | --- |
| `python run.py extract` | Screen and extend the cohorts, establish timing and eligibility, apply transplant exclusions, select measurements and derive predictor matrices | `data/internal/*_features_v1.pkl`, cohort flow, stratified baseline |
| `python run.py develop` | Check grouped folds, screen nine algorithm families, tune shortlisted candidates, rank and compress inputs, fit and lock MIMIC-IV models | `outputs/analysis/development_v2/development_lock.json`, private fitted pipelines, out-of-fold predictions and scoring parameters |
| `python run.py evaluate` | Apply the lock to eICU, compute paired cluster intervals, compare availability and laboratory values, examine calibration, review quotas and care goals | `outputs/analysis/validation_v2`, `publication_v3` and `optimization_v9` under `outputs/analysis` |
| `python run.py supplement` | Reconcile clinical history and organ support, evaluate the sex/history extension, audit measurement and transplant timing, and construct calibration curves | `outputs/analysis/table1_v6`, `history_extension_v7`, `optimization_v9` and `final_v10` |
| `python run.py figures` | Generate the six main figures and Figures S1–S8, including SHAP contributions on the log-odds scale | `outputs/publication/final_v10` |

The original development used five outer and four inner patient-grouped folds and parallel workers. Keep the recorded package versions, query semantics and row order when comparing numerical results. The preflight compares fold sizes and event counts with the study's aggregate fold summary. Fresh inputs or a different row order can change stochastic fits or bootstrap estimates. Individual extraction scripts cache intermediates. Use a new private checkout for a new database snapshot.

## Scoring with full-precision fitted parameters

The full, compact and bedside models use 15, 8 and 6 inputs respectively. Their machine-readable fitted parameters and patient-level records remain in credentialed environments. No public accession for the fitted models is asserted here. [PhysioNet guidance for MIMIC-derived models](https://physionet.org/news/post/mimic-derived-datasets-models/)

After local model development, the export step reads the imputation medians, scaler parameters, intercepts and coefficients from the fitted pipelines and verifies model-file hashes against the lock. It writes the original precision without rounding. With authorized access to an existing trusted lock and its fitted objects, the same utility can be run separately with `--lock` and `--models`. Only load fitted objects from a trusted source.

```sh
python scripts/export_parameters.py
python scripts/check_frozen_scores.py
python scripts/transfer_ridge_inference.py --parameters data/internal/transfer_ridge_parameters.json --model full --input example_input.json
```

Pass raw measurements in the units listed in [the predictor dictionary](specifications/Predictor_dictionary.csv). Use age in years and index ICU duration in hours. Both are required. Select the last eligible pretransfer measurements within the windows before calling the scorer (24 hours for vitals, 48 hours for laboratories, within the index ICU stay). Use JSON null or omit an unavailable measurement. The scorer applies ranges, age capping, transformations, training medians and scaling. Its output is the original-calibration probability of subsequent hospital death. The parameter checks verify feature order, array dimensions, finite coefficients and positive scales. The five independent synthetic cases in `check_frozen_scores.py` compare each model with its native estimator at absolute tolerance 1e-10.

## Check the main results

| Published comparison | Value to recover |
| --- | --- |
| Development and external samples | 2,269 admissions / 206 deaths and 3,198 admissions / 196 deaths, respectively |
| External full-model AUROC | 0.818 |
| External paired AUROC gain from laboratory values | 0.101 (95% CI 0.071–0.129) |
| External paired gain with availability indicators in both models | 0.106 (0.077–0.134) |
| Retrospective 20% within-hospital quota | 570 slots across 170 hospitals; full, compact and bedside rankings identified 115, 107 and 84 subsequent deaths |

`scripts/check_anchors.py` checks these values at manuscript precision. For model compression, the primary MIMIC-IV comparison uses compact minus **fixed full ridge**. Table S5 uses compact minus the **algorithm-selection procedure** in development. In eICU the selected and fixed full models give identical scores.

## Directory guide

- `sql/` contains the original SQL starting queries. The Python extraction modules extend them with timing, prior records, imaging, eligibility and measurement rules. Executing the SQL files alone yields feasibility screens.
- `scripts/` contains the executable extraction, development, validation, supplementary-analysis, scoring and figure routines. `run.py` records the dependency order.
- `specifications/` contains the source mapping for each database, measurement rules, original model-development settings and aggregate fold checks.
- `docs/` contains the study's development and clinical-background extension design notes.
- `tests/` exercises scoring with synthetic inputs and artificial parameters. Fitted estimators and protected sources are needed for the independent study-model checks.
- `data/` and `outputs/` are local run directories excluded from version control. They can contain patient-level records, site-level records, intermediate predictions and fitted model files.

## Release verification

For version 1.0 we ran the extraction pipeline against the study databases and compared the resulting pretransfer feature files with the frozen analysis inputs. The 2,269 MIMIC-IV admissions matched on all 49 fields and the 3,198 eICU admissions matched on all 47 fields, with the same row order. Using the saved study predictions, we reproduced the external full-model AUROC (0.8182). Using the frozen study inputs and saved analysis outputs, we regenerated six main and eight supplementary figures. The scoring implementation matched the native fitted estimators for all 15 synthetic case/model combinations (maximum absolute probability difference 2.23e-16 or less). The release checks did not repeat the full nested model search.

## Version 1.1 supplementary analyses

After running the extraction, development and evaluation stages, run `python run.py extension`. The two stages reuse the frozen transfer admissions and primary predictions. The first refits the 15-input ridge equation using early MIMIC-IV admissions, estimates performance in later independent MIMIC-IV patients and in eICU, and derives descriptive race/ethnicity, hospital and review-quota summaries. The second draws updated Figure 5 and Figures S9 and S10. If running the complete pipeline, the extension figures are in their own directory, `outputs/publication/extension_v16_figures/`.

For the temporal analysis, MIMIC-IV patient anchor groups supply bounds on calendar year. Training requires an upper discharge-year bound through 2013. Later evaluation requires a lower transfer-year bound from 2014 and excludes patients seen in early training. Uncertain admissions stay out of both sets. All tuning and preprocessing for the refit use early data. The analysis does not require exact calendar years or another algorithm search.

To reproduce the synthetic examples from a local copy of the published supplement, run `python scripts/78_worked_examples.py --supplement "Additional file 2.docx"`. Risks use the rounded Table S8 coefficients. No patient records or hospital-specific predictions are distributed.
