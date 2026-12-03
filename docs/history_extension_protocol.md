# Sex and documented liver disease history at handoff

This supplementary comparison adds recorded female sex, an ascites record, a varices record and an indicator for an unavailable history source to the full 15-predictor ridge model. It uses the same eligible transfers and grouped folds. Scripts 50 and 53 specify when a history source is assessable, the positive-record rules, and the transfer-time cutoff in each database. Unknown sex follows training-fold median imputation. A negative indicator describes the absence of a qualifying record and depends on the opportunity to observe that source.

Script 54 fits the expanded model and checks the reference model on MIMIC-IV. Development outputs are locked before external scoring. Paired cluster resampling compares the models on the same observations using AUROC, average precision, Brier score and calibration. This extension does not replace the main locked model.

