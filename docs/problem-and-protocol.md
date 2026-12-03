# Transaction-time decision and evaluation protocol

The original protocol was written before fitting any candidates. This copy preserves its decision rules after workspace recovery. The original validation-only freeze and its code/protocol hashes are retained in the evidence archive.

| Item | Definition |
|---|---|
| Prediction instant | Authorization of the current transaction, represented by elapsed source seconds. |
| Target and prediction horizon | Estimate whether this same transaction will receive Class 1 (fraud). Class 0 is genuine. Forecast horizon is zero. |
| Observation window | The current transaction only. No subsequent events or retrospective account information. |
| Available features | Amount and V1–V28. Availability of the anonymized upstream PCA values at authorization is assumed. Their fit window is unknown. |
| Exclusions | Time orders transactions. The synthetic row identifier supports joins. Neither enters the model. Reject unexpected and investigation fields. |
| Label window | Eventual published label. Real adjudication times are unknown. A monitoring replay introduces labels at Time + 86,400 seconds and accepts an external ID-keyed ledger. Historical model development assumes earlier labels are mature. |
| Costs and routing | Missed positive costs 25 illustrative units, flagged genuine transaction costs 1. Correct decisions cost zero. Approve normally, ordinary analyst review or expedited analyst review. Neither review tier automatically declines a transaction. |

Order chronologically, preserve equal-second groups, and partition approximately 60/20/20. All four candidates use class weighting. Within each training window fit the model on the earliest 80% and sigmoid-calibrate on the remaining 20%. Linear models use median imputation and scaling; trees use median imputation. XGBoost uses the final 15% of the base-fitting segment for inner validation with early stopping, then refits to the selected round count on its full base-fitting segment. Compute the class ratio on each actual training prefix.

Run two expanding folds wholly within the training region (50% → next 25%, then 75% → final 25%). Compare candidates on the separate middle 20% using unrounded average precision, then validation cost and model name for ties. Use the native LinearSVC margin for ranking, and sigmoid-calibrated probabilities for operational decisions. Evaluate every distinct calibrated validation cutoff plus a no-alert option, grouping equal scores. Find both the F1 maximum and cost minimum. Ties favor fewer alerts. Deploy the minimum-cost cutoff. For expedited review, use the most inclusive strictly higher cutoff achieving at least 90% observed validation precision on at least 10 alerts. Disable that tier if none qualifies.

Freeze the model, thresholds, data identity, split and preprocessing before evaluating the latest period. Reuse cached held-out scores for monitoring. Benchmark 15 warm in-memory 512-row scoring calls after warm-up.

Monitor reference-quantile PSI for Amount, V1, V4, V12, V14, V17 and risk score; use an explicit missing bin and 0.5 smoothing. Investigate PSI ≥0.20, absolute alert-rate change ≥0.001, mature AP decline ≥0.05, recall decline ≥0.10 or cost/10k increase ≥25%. Performance triggers require fully matured cohorts. Evaluate a challenger on a fresh future period and obtain approval before retraining.
