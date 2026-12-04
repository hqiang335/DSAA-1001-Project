# Group 09 final notebook revision

## Baseline audit

The parent commit is `d8a0d0b3c51731161095ce3395eadfecd35acd12`. It checked in a 152-cell submission notebook, the course's 654-row unlabeled input and the original prediction CSV. The historical snapshot contains 197,882 rows from 4 January 2016 through 9 October 2026, downloaded on 12 October. The original EDA described 2026 outcomes. Annual development selected the model from 2023–2025 with 2022 as the first out-of-time threshold source. The July–October 2026 evaluation followed the original freeze and has already been observed.

| Original notebook | Revision | Implementation and evidence |
| --- | --- | --- |
| Phase 1 §§2–3, eleven EDA figures | §§1–3, one compact quality audit and five grouped figures | `inspection_eda.py` uses the same snapshot, descriptive establishment proxy and spatial support definitions. |
| §§4–6 task, inputs, estimators and temporal joins | §§4–6 Data Preparation, Feature Engineering, Temporal Validation Strategy | `temporal_modeling.py`, `final_features.py`, `rolling_revision.py`. The notebook's duplicate history join, estimator construction, threshold search and metric code have been removed from the main notebook. |
| §7 direct annual fits and §8.1 thresholds | §7 Baseline and Threshold Selection | Earlier-only 97-point threshold grid; the original annual curves remain in `lab8_results.json.gz`. |
| §§8.3–9 feature progression | §8 Model Development | Same feature ladder on quarterly folds. Latest-quarter replay refits the five estimators and verifies confusion entries. |
| §8.2 imbalance and §10 follow-ups | §9 Model Optimization | Common quarterly evidence for class weights, resampling, Random Forest, process thresholds, targeted history, recency, and earlier-year tuned recipes. |
| §§10–11 short backtests and explanation | §10 Model Selection and Interpretation | Eleven 28-day windows for the finalists, paired establishment bootstrap, group ablations, permutation and TreeSHAP. |
| §§12 and 15 evaluation/export | §§11 and 12 Final Evaluation and Official Prediction | Both historical local freezes can be refit. The official batch is processed only after locking and contains no labels. |
| §§13–14 findings and commissioner brief | §13 Conclusion and Commissioner Brief | Decision, false-positive workload, missed failures and use limits. |

The original notebook fit seven configurations directly and read the 25 annual and 28 follow-up configurations from saved evidence unless the respective rerun switches were enabled. The duplicate notebook Random Forest encoding differed from the archived team variant. The revision uses the team Random Forest and LightGBM implementations through imports. The original M4 had annual Macro-F1 **0.5844** and the original combined feature model had **0.5750**. The original class-balance comparison was **0.5840** weighted, **0.5835** undersampled and **0.5746** SMOTENC. The 2025 process-threshold diagnostic with an earlier recall floor reached **12.9%** Fail recall on reinspections and **0.5829** overall Macro-F1, compared with **1.1%** and **0.5872** for the global rule.

The frozen M4 threshold was **0.29**. Its local 2026 Macro-F1 was **0.6200**, with Fail precision **42.8%**, recall **39.8%**, and `TN=2020, FP=396, FN=447, TP=296`. It missed 114 of 114 observed reinspection failures. The archived predictions contained 126 Fail flags out of 654 and have SHA-256 `00c3bb3eb7b6e5777541bc676b1044231e4ae57d80425a3508499b22680fe71d`. The legacy notebook and model hashes and the immutable evidence files are recorded in the archived manifest.

## Revised time protocol

- **2022 warm-up.** Out-of-time predictions from training through 2021 establish the first threshold.
- **Fourteen development quarters.** January 2023–June 2026. Use every labelled row before each start for training. Each training feature uses strictly earlier dates. Each validation feature uses the batch's frozen pre-start history.
- **Eleven 28-day windows.** February 1, June 1 and October 31 in 2023–2025, plus February 1 and June 1 in 2026. Shortlisted models use identical windows. Cutoffs are selected from the 2022 warm-up and completed quarters ending before each short-window start, with each calibration inspection counted once.
- **Thresholds.** 0.02 to 0.98 in 0.01 steps, maximizing earlier-only Macro-F1. The earlier numerical thresholds changed with calibration scope. The revised freeze searches all development OOF predictions through June 2026.
- **Observed retrospective comparison.** Freeze first, then score 1 July–9 October 2026 again. All legal rows through October 9 can then train the fitted model for official export. The official input is unlabeled and adds no history, thresholds, weights or feature decisions.
- **Promotion.** Require at least +0.002 mean Macro-F1 on both horizons, positive paired lower 95% bounds, no more than 0.002 worst-window loss and no more than a one-point drop in non-reinspection Fail recall. Recall-floor policies are sensitivity checks. The bootstrap pairs establishment clusters across models and dates.

## Recorded results and freeze

Thirty-one model configurations share the 14 quarterly windows and the 2022 threshold warm-up. Five additional decision variants reuse their probabilities. The quarterly windows contain **55,025** labelled inspections. The short-window shortlist has seven probability models and ten decision variants. Detailed fold-level precision, recall, F1, FP, FN, subgroup support, candidate settings and negative results are in [rolling_results.json](rolling_results.json).

| Configuration | Mean quarter Macro-F1 | Worst quarter | Mean 28-day Macro-F1 | Reinspection Fail recall, quarters |
| --- | ---: | ---: | ---: | ---: |
| Full-history LightGBM, global threshold | 0.5850 | 0.5685 | 0.5828 | 1.1% |
| Fail training weight 3× | 0.5864 | 0.5703 | 0.5867 | 0.9% |
| Fail training weight 4× | 0.5861 | 0.5677 | 0.5867 | 0.9% |
| Two process thresholds, Macro-F1 objective | 0.5857 | 0.5695 | 0.5853 | 0.6% |
| Reinspection Fail training weight 2× | 0.5818 | 0.5685 | 0.5814 | 12.1% |
| Targeted reinspection history | 0.5783 | 0.5616 | 0.5815 | 2.3% |
| Two thresholds, 20% earlier reinspection recall floor | 0.5775 | 0.5617 | 0.5691 | 22.2% |

The reference scores **0.151** reinspection AP at an **11.3%** subgroup prevalence. Median scores are **0.071** for Fail and **0.062** for non-Fail, and the positive 90th percentile is **0.177**. The cutoff therefore misses most failures, and the class distributions overlap. The two-threshold rule optimized for overall Macro-F1 flagged **9/1,407** reinspection failures, versus **16/1,407** for the global procedure. Reinspection weighting at 2× detected **170/1,407** and added **559** reinspection false positives. Its overall Macro-F1 fell **0.0032**, with paired quarterly interval **[−0.0056, −0.0009]**. The 20% floor detected **312/1,407** and added **1,365** reinspection false positives. These operating points illustrate the workload and accuracy costs of recovering more failures.

The 3× Fail weight led in quarterly Macro-F1, improving by **+0.0014** with a paired 95% interval of **[−0.0007, +0.0035]**. It gained **+0.0039** over 28 days, with a **[−0.0005, +0.0086]** interval and a **0.0043** worse minimum. The 4× configuration had the highest 28-day mean by about **0.00007** among the tried configurations, while its quarterly gain was only **+0.0011**. No challenger passed promotion. The original thirteen-feature LightGBM stays in place. A fresh search across **69,311** earlier predictions independently returned **0.29**. Ablations and 2026 Q2 permutation/TreeSHAP describe reliance on inspection type and process interaction, cumulative history and elapsed time.

The revised retrospective evaluation matches the archived **0.6200** Macro-F1, **296** true positives and **447** false negatives, including the **114** missed failing reinspections. Fitting the freeze on the permitted full snapshot generates **654** official decisions, with **126** Fail flags. The revised CSV has **zero** label changes and is byte-identical to the archived file.

## Remaining limits

The original July–October 2026 outcomes were already observed. The revised local score is a retrospective replay. The 28-day windows also overlap earlier development quarters. Inspection event dates stand in for historical availability inside the pre-deadline snapshot, as the source lacks row-level result publication timestamps. Historical violation features were excluded for this reason. The M11 separate classifier remains a historical comparison. The revision tests shared-model features and training weights, with fewer models to maintain. Neither brand membership nor permanent business identity can be established with these records.

## Verification

A freshly initialized in-process Jupyter kernel ran all 41 cells with dependencies installed from local wheels. All nine figures were inspected. The core ladder replay matched the saved Q2 confusion entries. An independent replay checked ID alignment, threshold decisions and all group confusion counts over 504 quarterly and 110 short-window result records. The notebook and command-line exports each reproduced the archived official CSV byte-for-byte.
