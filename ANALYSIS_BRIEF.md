# Commissioner Analysis Brief

**Chicago Food Inspections | Predicting failure risk before a visit**

## Decision

The selected development model is **M4**. On the July 1–October 9, 2026 local holdout it scored **0.6200 Macro-F1**, with **39.8% Fail recall** and **42.8% Fail precision**. It flagged 692 of 3,159 scored inspections. Of the 743 inspections that failed, it flagged 296 and missed 447.

## What the data revealed

The type of inspection and the establishment's previous history carried useful signals. Complaint and reinspection records had different observed failure rates. Previous failures need the context of why the follow-up is taking place. We used current inspection context, earlier disclosed outcomes, and time since earlier inspections. We included both establishments with a matched license history and those without one. Current inspection violations and outcomes were withheld from the model.

## Why this configuration

We trained only on inspections before each evaluation period. The nine historical 28-day batches were designed to match the course's test horizon. M4 scored 0.5844 across three annual folds and 0.5848 across those nine windows. F123 differed from M4 by +0.0014 in the short-window mean. Its paired 95% establishment-bootstrap interval was -0.0069 to +0.0099. The worst window scored 0.5562 for F123 and 0.5678 for M4. These results supported keeping the simpler M4 configuration.

The strongest recent-feature configuration on annual validation was F2 at 0.5824. The strongest training-decay configuration was T1095 at 0.5796. Changing only the M4 decision threshold by inspection process moved 2025 reinspection recall from 1.1% to 0.0%, with a change of -24 in overall false positives. A separate policy recheck calibrated to a 20% minimum on earlier data reached 12.9% reinspection recall in 2025 with 0.5829 overall Macro-F1. TreeSHAP highlighted process_x_previous, days_since_visit, smoothed_rate in the explained model. These features describe how the model scores inspections.

## Operational implications

The holdout confusion matrix shows the workload implications of the frozen threshold.

| Observed | Predicted non-Fail | Predicted Fail |
| --- | ---: | ---: |
| non-Fail | 2,020 | 396 |
| Fail | 447 | 296 |

Recall on reinspection was 0.0%, compared with 47.1% for other inspections. A prospective pilot could report the additional failures identified at a fixed review capacity, alongside results by inspection reason and history availability. This retrospective project estimates predictive performance on observed inspections. Effects on scheduling and public-health outcomes would require a prospective evaluation.

The final evaluation window was reserved for scoring after model and threshold selection. Earlier EDA described some 2026 outcomes. The fixed training snapshot ends October 9, and the official unlabeled test period is separate.

[Reproducible notebook](data_analysis_final_version.ipynb) · [Frozen configuration](final_model.json)
