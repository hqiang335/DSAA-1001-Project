# Reinspection ranking follow-up

This supplement evaluates a reinspection watchlist at a fixed review budget. It is independent of the notebook's submitted predictions, overall Macro-F1 and classification threshold. The experiment uses the existing development data through June 2026.

## Protocol

- Allocate 10% of reinspection records in each validation batch, rounded up. Break tied scores by a deterministic hash of the inspection identifier. Index recall and precision against the same flagged capacity.
- Train before each batch begins. Restrict validation history to earlier dates and the state available at batch start. Nominate models on 2023–2024 quarters. Each subsequent batch is scored with the same nominated recipe and estimation procedure.
- Compare on six later quarters and five original 28-day windows covering 2025 and the first half of 2026. These horizons overlap. Report the positive-count-weighted average of within-batch Average Precision (AP).
- Estimate paired recall differences using 2,000 venue-cluster bootstrap draws, applying the same resampled venues to each compared model, and recomputing the capacity in each resampled batch.
- The watchlist gate required a recall gain of at least two percentage points at both original horizons, no AP reduction, and a positive lower paired quarterly bound. The official classifier was outside this study.

## History-only ranking

The early quarters nominated an equal rank blend of the existing LightGBM and a regularized logistic model trained on reinspections. The specialist uses the original features plus an inferred inspection episode. It joins earlier visits by licence and inspection-type family. An unambiguous recent primary Fail or Pass w/ Conditions can start an episode, which expires after 90 days or after an observed full Pass in the same reinspection family. Features include inferred episode age, previous same-family checks and family-specific historical outcomes. This inference approximates a relationship between visits. The dataset has no explicit link to the triggering inspection.

| Later validation | Method | Cases flagged | Fail found | Fail recall | Precision | AP |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 6 quarters | Original LightGBM | 502 | 76 / 512 | 14.84% | 15.14% | 0.1430 |
| 6 quarters | History-only reinspection blend | 502 | 99 / 512 | 19.34% | 19.72% | 0.1555 |
| 5 predefined 28-day windows | Original LightGBM | 133 | 25 / 112 | 22.32% | 18.80% | 0.1578 |
| 5 predefined 28-day windows | History-only reinspection blend | 133 | 25 / 112 | 22.32% | 18.80% | 0.1690 |

The quarterly recall difference was **+4.49 percentage points** (paired 95% interval **+1.59 to +7.27**). The specialist blend found at least as many failures as the original in all six later quarters, with gains in five. The original 28-day windows had a **0.00 percentage-point** difference (paired 95% interval **−5.04 to +4.76**), so the watchlist promotion gate was unmet.

A matched ablation kept the logistic learner and blend weights fixed. Adding episode features increased captures **87 → 99** over quarters, with a paired 95% difference of **+0.21 to +4.59 percentage points**. The original short windows moved **26 → 25**, with an interval of **−3.64 to +2.65**. This ablation was diagnostic after the primary evaluation.

## Consecutive 28-day sensitivity

After evaluating the five original short windows, the same fixed history-only model was tested on consecutive complete 28-day batches, starting 1 January 2025. This check spreads the same 28-day setup over most of the later period. It overlaps the other evaluations and did not affect nomination or the original gate.

In 19 complete batches through 16 June 2026, both schemes flagged **498** cases. The original model detected **94/500 (18.8%)** and the history-only blend detected **91/500 (18.2%)**. The paired difference was **−0.60 percentage points** (95% interval **−2.64 to +2.27**). AP was **0.1712** and **0.1725**, respectively. The gain in the quarterly watchlist did not hold at the same review capacity across consecutive batches matching the 28-day horizon.

## Prior violation text sensitivity

The text variants use counts of distinct numbered headings and coarse issue topics from eligible earlier visits. Free-text comments and the target inspection's violation information are excluded. They assume 7-day or 30-day availability delays, applied at batch start. The source has no per-record publication timestamps. The delay assumptions do not certify historical availability.

Compared to the same history-only blend, the 7-day variant captured **103 vs 99** quarterly Fail cases, with a paired 95% recall difference of **−1.62 to +2.10 percentage points**. The 30-day variant captured **102 vs 99**, with an interval of **−0.65 to +1.68**. Both tied history-only at **25** captures in the five original 28-day windows. The 7-day text features were present in **5.2%** of later-quarter rows and **12.1%** of original short-window rows. The 30-day rates were **1.0%** and **2.4%**. Episode matches without the text requirement were available for **9.2%** and **33.7%**, respectively. History-only gains can also come from the model and features about prior family visits on rows without an active episode.

## Reproduce

Run from the repository root in the offline environment described in the main README. The runner refits the original model when an archived OOF directory is absent. Only aggregate results are tracked here.

```bash
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python reinspection_exploration/run_reinspection.py --output ../reinspection_run --jobs 3
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python reinspection_exploration/run_reinspection.py --output ../reinspection_run --jobs 3 --dense-only
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python reinspection_exploration/assess_reinspection.py ../reinspection_run
```

An independent refit matched the cached original model and selected variant probabilities in the final historical quarter. Synthetic checks covered same-day exclusion, family matching, episode closure, text-availability cutoffs, and identical paired rankings. [Aggregate results](assessment.json)
