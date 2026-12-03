# Development design and reported comparisons

This technical summary describes the design implemented in the numbered scripts. The original development-specification fingerprints and package versions are recorded in `specifications/Development_specification.json`. A new run computes its own lock hashes.

## Data and prediction time

Use the first ICU stay of each hospitalization. Evidence supporting cirrhosis must be available by departure. The target group consists of live same-hospital ward or intermediate-care transfers with a known hospital outcome, after the timing, care-goal, destination and transplant checks in scripts 01–06. The prediction horizon extends to live hospital discharge or death, including death following ICU readmission. Multiple admissions from one patient remain together in development folds.

## Inputs

The bedside model uses age, elapsed ICU hours, heart rate, mean arterial pressure, respiratory rate and oxygen saturation. The full model adds albumin, bilirubin, INR, creatinine, sodium, blood urea nitrogen, platelets, white blood cells and hemoglobin. The database-specific dictionary gives the ranges, units and timestamp checks. Median imputation and required scaling are fitted within training partitions. Use the last eligible values within the ICU stay. Use the specified median and measurement-source priority if values tie.

## Development and locking

Five outer folds assess the development procedure. Four inner folds screen nine candidate families on 15 common inputs. Ridge and two alternatives are shortlisted by inner AUROC; average probability error is measured using the Brier score. The tuning procedure and tie rules are in script 21. Script 22 ranks variables with training-only patient-cluster bootstraps, fits candidate model sizes in inner folds and applies the one-standard-error selection rule. Script 23 fixes the chosen families, parameters, feature order and thresholds before eICU scoring.

Internal evaluation of the selected algorithm procedure uses the corresponding outer-fold holdouts. At the full-data refit, the selected model was ridge. The separate six-versus-fifteen-input comparison is within ridge. The primary compression contrast uses fixed full ridge as reference, while the development subgroup table also reports comparisons against the algorithm-selection procedure. The two references give identical external scores in the original study.

## Evaluation and additional analyses

Evaluate locked predictions on eICU. Percentile intervals resample patients in MIMIC-IV and hospitals in eICU, conditional on the recorded scores. Calibration-in-the-large fixes the slope at one. For capacity analyses, rank either all admissions together or admissions within each hospital, as implemented in scripts 24, 30 and 62. The retrospective allocation identifies subsequent events among flagged transfers. It does not estimate the effect of clinical intervention. Supplementary analyses address test availability, conditional mortality at 24 hours, care goals, the historical MELD-Na benchmark, hospital-held-out recalibration and predictor contributions. See the manuscript for the distinction between the original design and later supplementary analyses.

