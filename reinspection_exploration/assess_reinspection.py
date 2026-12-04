"""Compare preselected reinspection rankers at a common review budget."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_reinspection import BASELINE, BUDGET, DENSE_SHORT, DEV_END, HOLDOUT_START, score_keys

DRAWS = 2000
MARGIN = .02


def ordered(frame, model):
    return frame.sort_values([model, "tie_break"], ascending=[False, True])


def summary(frame, model, budget=BUDGET):
    positives = true_positive = flagged = 0
    weighted_ap = 0.
    for _, fold in frame.groupby("window", sort=False):
        ordered_rows = ordered(fold, model)
        labels = ordered_rows["y"].to_numpy(dtype=int)
        scores = ordered_rows[model].to_numpy()
        n = len(labels)
        review_n = int(np.ceil(n * budget))
        fail_n = int(labels.sum())
        positives += fail_n
        flagged += review_n
        true_positive += int(labels[:review_n].sum())
        # Average precision is computed at distinct score cutoffs within each window.
        endpoints = np.flatnonzero(np.r_[scores[:-1] != scores[1:], True])
        cumulative = labels.cumsum()[endpoints]
        weighted_ap += float(np.dot(np.diff(np.r_[0, cumulative]), cumulative / (endpoints + 1)))
    return {"windows": int(frame["window"].nunique()), "n": len(frame), "fail": positives,
            "flagged": flagged, "tp": true_positive, "fp": flagged - true_positive,
            "recall": true_positive / positives, "precision": true_positive / flagged,
            "ap_positive_weighted": weighted_ap / positives}


def paired_bootstrap(frame, candidates, draws=DRAWS, *, reference=BASELINE):
    keys = [reference, *candidates]
    clusters, IDs = pd.factorize(frame["cluster"], sort=True)
    # A venue is resampled once and receives the same multiplicity in every window and model.
    work = frame.assign(cluster_id=clusters)
    by_window = []
    for _, fold in work.groupby("window", sort=False):
        by_window.append((fold["cluster_id"].to_numpy(),
                          fold.loc[fold["y"].eq(1), "cluster_id"].to_numpy(),
                          [(ordered(fold, key)["cluster_id"].to_numpy(),
                            ordered(fold, key)["y"].to_numpy(dtype=int)) for key in keys]))
    rng = np.random.default_rng(1909)
    all_results = []
    for begin in range(0, draws, 50):
        samples = rng.multinomial(len(IDs), np.full(len(IDs), 1. / len(IDs)), size=min(50, draws - begin))
        fails = np.zeros(len(samples), dtype=int)
        captures = np.zeros((len(samples), len(keys)), dtype=int)
        for cluster, positives, rankings in by_window:
            fails += samples[:, positives].sum(axis=1)
            capacity = np.ceil(samples[:, cluster].sum(axis=1) * BUDGET).astype(int)
            for col, (sorted_clusters, sorted_failures) in enumerate(rankings):
                copies = samples[:, sorted_clusters]
                remaining = capacity[:, None] - (copies.cumsum(axis=1) - copies)
                accepted = np.minimum(copies, np.maximum(remaining, 0))
                captures[:, col] += accepted @ sorted_failures
        valid = fails > 0
        recall = captures[valid] / fails[valid, None]
        all_results.append(recall[:, 1:] - recall[:, :1])
    samples = np.concatenate(all_results)
    return {code: {"lower": float(np.quantile(samples[:, i], .025)),
                   "upper": float(np.quantile(samples[:, i], .975)),
                   "draws": len(samples)}
            for i, code in enumerate(candidates)}


def read_verified(path, models):
    frame = pd.read_csv(path, dtype={"inspection_id": "string", "cluster": "string"})
    if frame.duplicated(subset=["inspection_id", "window"]).any() or frame["date"].max() >= HOLDOUT_START:
        raise ValueError("Duplicate or out-of-scope development observations")
    if frame[models].isna().any().any():
        raise ValueError("An eligible historical inspection is missing a score")
    return frame.assign(tie_break=pd.util.hash_pandas_object(frame["inspection_id"], index=False))


def assess(directory):
    keys = score_keys()
    quarters = read_verified(directory / "quarter_scores.csv.gz", keys)
    short = read_verified(directory / "short_scores.csv.gz", keys)
    dev = {name: summary(quarters.loc[quarters["window"].lt(DEV_END)], name) for name in score_keys()}
    groups = {
        "history": [key for key in score_keys() if key != BASELINE and "text" not in key],
        "lagged_text_7d": [key for key in score_keys() if "text7" in key],
        "lagged_text_30d": [key for key in score_keys() if "text30" in key],
    }
    nominees = {group: max(options, key=lambda key: (dev[key]["recall"], dev[key]["ap_positive_weighted"]))
                for group, options in groups.items()}
    candidates = ["type_prior", *dict.fromkeys(code for code in nominees.values() if code != "type_prior")]
    results = {}
    for horizon, frame in (("quarters", quarters), ("28_days", short)):
        late = frame.loc[frame["window"].ge(DEV_END)]
        primary = {name: summary(late, name) for name in [BASELINE, *candidates]}
        for scores in primary.values():
            scores["delta_recall"] = scores["recall"] - primary[BASELINE]["recall"]
        comparisons = {
            "episode_history_vs_matching_specialist_blend": ("blend_specialist_lr", "blend_episode_lr"),
            "text_7d_vs_episode_history": ("blend_episode_lr", "blend_text7_lr"),
            "text_30d_vs_episode_history": ("blend_episode_lr", "blend_text30_lr"),
        }
        ablations = {}
        for label, (reference, model) in comparisons.items():
            left, right = summary(late, reference), summary(late, model)
            ablations[label] = {"reference": left, "candidate": right,
                                "delta_recall": right["recall"] - left["recall"],
                                "paired_95_interval": paired_bootstrap(late, [model], reference=reference)[model]}
        results[horizon] = {
            "matched_ablations": ablations,
            "top10": primary,
            "paired_95_interval": paired_bootstrap(late, candidates),
            "coverage": {key: float(late[key].mean())
                         for key in ["has_episode", "has_text_7", "has_text_30"]},
            "secondary": {str(budget): {name: summary(late, name, budget) for name in [BASELINE, *candidates]}
                          for budget in (.05, .20)},
            "folds": {str(start): {name: summary(fold, name) for name in [BASELINE, *candidates]}
                      for start, fold in late.groupby("window") if fold["y"].sum() > 0},
        }
    history = nominees["history"]
    # This promotion gate concerns the watchlist only. It does not change the
    # submitted classifier or certify availability of historical text.
    supports_next_trial = (
        all(result["top10"][history]["delta_recall"] >= MARGIN and
            result["top10"][history]["ap_positive_weighted"] >= result["top10"][BASELINE]["ap_positive_weighted"]
            for result in results.values()) and results["quarters"]["paired_95_interval"][history]["lower"] > 0
    )
    dense = {}
    dense_file = directory / "dense_scores.csv.gz"
    if dense_file.is_file():
        models = [BASELINE, "blend_specialist_lr", "blend_episode_lr"]
        consecutive = read_verified(dense_file, models)
        if set(consecutive["window"]) != {start for start, _ in DENSE_SHORT}:
            raise ValueError("Unexpected consecutive 28-day windows")
        dense = {
            "first_start": DENSE_SHORT[0][0],
            "last_end_exclusive": DENSE_SHORT[-1][1],
            "top10": {name: summary(consecutive, name) for name in models},
            "paired_95_interval": paired_bootstrap(consecutive, models[1:]),
            "matched_episode_interval": paired_bootstrap(
                consecutive, [models[-1]], reference=models[1])[models[-1]],
        }
    return {"primary": "reinspection Fail recall with top 10% per prediction batch",
            "nomination_period": "2023-01-01 to 2024-12-31",
            "later_period": "2025-01-01 to 2026-06-30",
            "tie_break": "deterministic hash of inspection identifier",
            "roles": nominees, "development": dev, "later": results,
            "history_passed_watchlist_gate": supports_next_trial, "watchlist_min_gain": MARGIN,
            "consecutive_28_day_sensitivity": dense}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    result = assess(args.directory)
    path = args.directory / "assessment.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"roles": result["roles"], "later": {
        name: {"top10": rows["top10"], "interval": rows["paired_95_interval"], "coverage": rows["coverage"]}
        for name, rows in result["later"].items()}, "gate": result["history_passed_watchlist_gate"],
        "consecutive_28_day_sensitivity": result["consecutive_28_day_sensitivity"]}, indent=2))


if __name__ == "__main__":
    main()
