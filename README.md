# Chicago Food Inspections

[Final notebook](data_analysis_final_version.ipynb) is the main entry point. It follows the fixed snapshot through data quality, EDA, feature engineering, model training, temporal validation, model selection, and optional prediction export.

- [Chinese working notebook](data_analysis_final_中文版.ipynb) retains the team's earlier discussion and modelling plan.
- [Data snapshot](data/food_inspections_snapshot.zip) and [metadata](data/snapshot_metadata.json) identify the fixed input used to reproduce the analysis.

## Data and Definitions

The source is [Chicago Food Inspections](https://data.cityofchicago.org/Health-Human-Services/Food-Inspections/4ijn-s7e5), downloaded on October 12, 2026. The requested range was January 1, 2016–October 30, 2026; the actual snapshot contains **197,882 records and 17 columns, from January 4, 2016 to October 9, 2026**. The filename's end date does not imply data coverage through that date.

- Each row represents an inspection. Failure rate is `Fail / (Fail + Pass + Pass w/ Conditions)`; other outcomes are not treated as passes.
- Identity-based EDA uses valid license, normalized address, DBA, and AKA as an establishment proxy. This is not a verified business identity.
- Historical EDA uses dates strictly before each current inspection; same-day records do not borrow outcomes from one another. Current `Violations` and its derived features are excluded from predictors.
- EDA includes 2026. These explored records cannot be described as a completely unseen final test. Associations are not evidence of causality or validated predictive gains.
- The team's Modeling Plan proposes valid `License #` as the primary history key, whereas the EDA uses the more conservative composite proxy. The main models match history by valid license. M9 tests a license-and-address match.

## Notebook Sections

| Section | Purpose |
|---|---|
| 1. Data Source and Overview | Read the snapshot and verify dimensions, actual date coverage, and key fields. |
| 2. Data Quality Analysis | Examine missing Facility Type, Risk, and AKA separately; review category formatting, identity ambiguity, geography, target outcomes, leakage, and brand-name variants. Summarize problem, evidence, possible reason, and effect on modelling. |
| 3.1 Group Differences | Compare Facility Type, Inspection Type, and Risk failure rates and their relevance as candidate features. |
| 3.2 Repeated Inspections | Count distinct observed dates per establishment proxy and assess history coverage. |
| 3.3 Brand Candidates | Compare within-brand proxy distributions and weighting choices for six name-matched brands, with coverage limitations. |
| 3.4 Temporal Change | Present annual counts and monthly volume/rates, discuss the 2018 reform and pandemic context, and motivate temporal validation. |
| 3.5 Inspection History | Examine historical failure rates, previous outcomes alongside current inspection processes, and inspection intervals. |
| 3.6 Spatial Distribution | Compare establishment coverage, inspection-weighted rates, and equal-proxy rates; propose testing coordinates beyond ZIP. |
| 4. Model Inputs | Connect EDA findings to the target, eligibility rules, and feature groups. |
| 5. Train and Compare Models | Fit 25 configurations using calendar-year folds and earlier out-of-time predictions for threshold selection. |
| 6. Validation Results | Compare Macro-F1, Fail precision and recall, confusion counts, and history subgroups. |
| 7–8. Short-Window Backtests and Bootstrap | Compare nine 28-day windows and quantify the paired differences from M4. |
| 9–10. Optimization and Feature Evidence | Evaluate recent history, process thresholds, class imbalance, decay weights, tuning, ablations, permutation, and TreeSHAP. |
| 11–12. Holdout and Prediction Export | Review the 2026 holdout and score the course-provided unlabeled CSV with the frozen configuration. |

## Figure Register

Numbering matches the notebook. Figure 11 contains three panels.

| Figure | Meaning and interpretation |
|---|---|
| 1. Facility Type | Failure rates for the eight largest facility categories. Differences motivate candidate features but do not establish predictive contribution. |
| 2. Inspection Type | Failure rates for the eight largest inspection categories. Inspection reasons and processes are associated with outcomes. |
| 3. Risk | Failure rates for three regulatory classifications. Risk is not a historical hygiene-performance score. |
| 4. Repeated Inspection Dates | Distribution of distinct inspection dates per proxy, showing repeated observation and potential history coverage. |
| 5. Within-Brand Variation | Blue dots are proxy failure rates; orange diamonds are inspection-weighted means; hollow circles are equal-proxy means. Requires at least 15 labelled records per proxy and eight eligible proxies per brand. Brand averages do not represent every branch. |
| 6. Monthly Inspection Volume | All inspection records by month, marking the 2018 reform and 2020–2021. Temporal coincidence does not establish causality. |
| 7. Monthly Failure Rate | Monthly failure rates and the inspection-weighted reference for the plotted period. Figures 6–7 end in September 2026, excluding incomplete October. |
| 8 (History A). Historical Failure Rate | Current rates by prior failure-rate group, requiring at least five prior labelled inspections. More history does not automatically establish stronger statistical significance. |
| 9 (History B). Previous Outcome and Current Process | Failure rates by previous Fail/non-Fail and current reinspection/non-reinspection, separating historical associations from process composition. |
| 10 (History C). Inspection Interval | Current failure rates across time gaps, with a non-reinspection comparison. The association is not strictly monotonic and does not demonstrate diligence or complacency. |
| 11A. Establishment Coverage | Distinct observed proxies per approximately 2 km cell, on a logarithmic scale; not inspection volume or the density of all operating establishments. |
| 11B. Inspection-Weighted Failure Rate | Failures divided by labelled inspections, giving each inspection equal weight and matching an inspection-level prediction task. |
| 11C. Equal-Proxy Failure Rate | Average of individual proxy rates, assessing sensitivity to frequent inspections; not a corrected true-risk estimate. |

Maps 11B/C use identical cells, records, and colour scales. Each displayed cell requires at least 100 labelled inspections and 30 proxies. Grey means insufficient support; white means no observations. Neither means zero risk. The notebook retains the 2 km three-panel comparison.

## Reproduce the Analysis

Use Python 3.12 and run these commands from the repository root:

```bash
python -m pip install -r requirements.txt
jupyter lab
```

Open `data_analysis_final_version.ipynb`, select a Python kernel, and run all cells
from the repository root. Both EDA and training read the tracked ZIP directly.
Model training verifies the original CSV SHA-256. `RETRAIN = True` runs the complete
sweep and can take several minutes. Use `RETRAIN = False` to read the committed
results in `lab8_results.json.gz` and rerun the result tables and figures.

The final notebook retains the 11 EDA figures and presents the model evidence alongside them.
The other notebooks record earlier experiment rounds and can be read independently.

## Workbench experiment plan

`experiment_plan.ipynb` opens the recorded results. Recompute the three historical
folds with `python experiment_plan.py` after installing `requirements.txt`. The
command verifies the repository snapshot, fits the 20 configurations, and writes
`experiment_plan_results.json.gz`. It evaluates 2023–2025 only. The default 2023
threshold is 0.50, while 2024–2025 use only earlier validation folds for thresholds
and blend weights. Evidence covers the planned D0/M0–M12 configurations and six
controlled follow-up configurations (A0–A5). These IDs refer to the workbench plan;
the earlier notebook used M0–M2 as feature-set labels.

The comparison uses batch-like feature availability. The first day of each
window freezes the labeled history, and per-date training features can reference
only earlier dates. M9 requires both a valid license and a normalized address to
match history. The displayed subgroups use the same license-level definition
throughout, and M9 separately reports its composite-key coverage.

## Threshold selection and class imbalance

Run `python lab8_validation.py` to rebuild `lab8_results.json.gz` and open
`lab8_validation.ipynb` for the threshold curves and model comparisons.
The 2022 out-of-time predictions calibrate the 2023 fold. Subsequent folds pool
all earlier calibration predictions. Every fitted configuration uses the same
0.02–0.98 grid with 0.01 steps and maximizes calibration Macro-F1. The D0
majority-class reference stays constant. Its replay at 0.50 is descriptive,
as are the fixed-0.50 comparisons for the other models.

B1, B2 and B3 keep the M4 feature set and change class weights, random
undersampling or SMOTENC. The latter preserves nominal categories, while
interpolated counts and other numeric fields are synthetic. Resampling occurs
after train-only preprocessing and historical feature construction, and never
affects the calibration or evaluation sample distributions. R0 and R1 compare
ordinary and balanced-subsample Random Forest on the same features. Historical
folds follow full-day calendar boundaries.

When the course provides the unlabeled test CSV, generate the submission locally
with `python predict_official.py TEST.csv --model MODEL --threshold THRESHOLD`.
Supply the already locked model ID and threshold from validation. The script
checks the official date window and unique IDs, rejects a Results column, and
writes `Inspection ID,pred_fail` in input order. The bundled permitted snapshot
ends on October 9, 2026.


## Final evidence and frozen predictions

- [Commissioner Analysis Brief](ANALYSIS_BRIEF.md) summarizes the decision, evidence, and limits.
- `final_model.json` records the model and threshold frozen before opening the local 2026 holdout.
- `final_evidence_public.json` contains aggregate validation metrics, tuning results,
  weights, Bootstrap intervals, and binned attributions for offline review. Detailed row-level
  evidence is available in the evidence bundle or through a local rerun.
- `python final_optimization.py --output final_run` recomputes the final evidence offline
  and writes the row-level annual, 28-day, and holdout predictions, Bootstrap samples,
  and full TreeSHAP plotting data. `python lab8_validation.py --oof original_oof.csv.gz --output original_results.json.gz`
  reproduces and exports the original 25 configurations. The default original output remains unchanged
  when an explicit new output path is supplied.

Generate official output with the teacher's unlabeled input and the frozen configuration:

```bash
python predict_official.py TEST.csv --lock final_model.json --output predictions.csv
```

The snapshot spans inspections through October 9. The October 31–November 27
official inputs and predictions are handled separately. The local July 1–October 9
holdout was excluded from model fitting and selection until the final model was frozen.
The earlier full-snapshot EDA included descriptive aggregates from 2026.
