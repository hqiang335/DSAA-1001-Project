"""Group 09 expanding-window experiments and locked inference on local inputs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import config_context
from threadpoolctl import threadpool_limits

from experiment_plan import RAW, model_probabilities, subset_metrics
from final_features import RECHECK_HISTORY, inputs, normalize_identity
from final_optimization import (
    Config, ENGINEERING_MARGIN, ENHANCED, F1, F2, F3, HOLDOUT_END, HOLDOUT_START,
    MAIN, collect_row, decision_counts, f1_from_counts, fit, metadata,
    process_thresholds, score_fit, select_threshold,
)
from lab8_validation import GRID, fit_variant
from predict_official import TEST_START, read_test
from temporal_modeling import CONTEXT, read_snapshot

HERE = Path(__file__).resolve().parent
PROTOCOL = "rolling-quarter-2026h1-v1"
REFERENCE = "full_history"
LEGACY = HERE / "archive" / "group09_initial"
REPORT = HERE / "rolling_results.json"
TARGETED = tuple(dict.fromkeys(MAIN + F2 + F3 + tuple(RECHECK_HISTORY)))
QUARTERS = tuple(zip(pd.date_range("2023-01-01", "2026-04-01", freq="QS").strftime("%Y-%m-%d"),
                     pd.date_range("2023-04-01", "2026-07-01", freq="QS").strftime("%Y-%m-%d")))
SEED_WINDOW = ("2022-01-01", "2023-01-01")
SHORT_STARTS = tuple(f"{year}-{date}" for year in range(2023, 2027)
                     for date in ("02-01", "06-01", "10-31")
                     if year < 2026 or date != "10-31")
SHORT_WINDOWS = tuple((start, (pd.Timestamp(start) + pd.Timedelta(days=28)).date().isoformat())
                      for start in SHORT_STARTS)
CONTEXT_FEATURES = tuple(CONTEXT)
PROGRESSION = ("logistic", "context", "raw_history", "smoothed_history", REFERENCE)
GROUP_DROP = {
    "drop_inspection_type": ("Inspection Type", "process_x_previous"),
    "drop_history": tuple(RAW) + ("smoothed_rate",),
    "drop_process_timing": ("previous_result", "process_x_previous", "days_since_visit", "days_since_fail"),
}


@dataclass(frozen=True)
class Candidate:
    label: str
    family: str
    features: tuple = MAIN
    estimator: str = "LightGBM"
    variant: str | None = None
    fail_weight: float = 1.0
    reinspection_weight: float = 1.0
    weighting: str = "uniform"
    tau: int | None = None
    params: dict | None = None

    def booster(self):
        return Config(tuple(self.features), tau=self.tau, weighting=self.weighting,
                      params=self.params or {})

    def payload(self):
        return asdict(self) | {"lightgbm_configuration": self.booster().payload()
                               if self.estimator == "LightGBM" else None}


def candidate_registry():
    specs = {
        "dummy": Candidate("Majority class", "Baseline", CONTEXT_FEATURES, "Dummy", "D0"),
        "logistic": Candidate("Logistic regression · context", "Baseline", CONTEXT_FEATURES,
                              "Logistic regression", "M0"),
        "context": Candidate("LightGBM · context", "Feature development", CONTEXT_FEATURES),
        "raw_history": Candidate("Add raw history", "Feature development", CONTEXT_FEATURES + tuple(RAW)),
        "smoothed_history": Candidate("Add smoothed history", "Feature development",
                                      CONTEXT_FEATURES + tuple(RAW) + ("smoothed_rate",)),
        REFERENCE: Candidate("Add process and timing (reference)", "Feature development"),
        "balanced": Candidate("Balanced class weights", "Class imbalance", weighting="class-balanced"),
        "undersampling": Candidate("Random undersampling", "Class imbalance", variant="B2"),
        "smotenc": Candidate("SMOTENC", "Class imbalance", variant="B3"),
        "forest": Candidate("Random forest · full history", "Algorithm control", estimator="Random Forest", variant="R0"),
        "recent": Candidate("Recent general history", "Feature optimization", MAIN + F1),
        "transition": Candidate("Prior inspection type and transition", "Feature optimization", MAIN + F2),
        "process_history": Candidate("Process-specific history", "Feature optimization", MAIN + F3),
        "combined_history": Candidate("Combined recent and process history", "Feature optimization", ENHANCED),
        "reinspection_history": Candidate("Targeted reinspection history", "Reinspection detection", TARGETED),
        "reinspection_history_weighted": Candidate("Targeted history + 2× reinspection Fail",
                                                   "Reinspection detection", TARGETED,
                                                   reinspection_weight=2),
    }
    for weight in (1.5, 2, 3, 4):
        specs[f"fail_weight_{weight:g}"] = Candidate(f"Fail weight {weight:g}×", "Class imbalance",
                                                     fail_weight=weight)
    for weight in (1.5, 2, 3):
        specs[f"recheck_weight_{weight:g}"] = Candidate(f"Reinspection Fail weight {weight:g}×",
                                                        "Reinspection detection", reinspection_weight=weight)
    for tau in (365, 730, 1095):
        specs[f"recency_{tau}"] = Candidate(f"Training recency · {tau} days", "Recency weighting",
                                          weighting="sample-time-decay", tau=tau)
    for name, excluded in GROUP_DROP.items():
        specs[name] = Candidate("Remove " + name.removeprefix("drop_").replace("_", " "),
                                "Reference ablation", tuple(x for x in MAIN if x not in excluded))
    prior = json.loads((HERE / "final_evidence_public.json").read_text())["tuning"]
    for family, key, features in (("HP_M4", "full", MAIN), ("HP_F123", "combined", ENHANCED)):
        trials = [row for row in prior if row["family"] == family]
        best = max(trials, key=lambda row: (row["average_precision"], -row["params"]["n_estimators"]))
        specs[f"tuned_{key}"] = Candidate(f"Earlier-year tuned · {key} history", "Hyperparameters",
                                         features, params=best["params"])
    return specs


def load_history(*, end=HOLDOUT_END):
    return normalize_identity(read_snapshot(end=end))


def build_features(source, targets, *, extended=True):
    if targets.empty:
        raise ValueError("No eligible rows in the requested period")
    return inputs(source, targets, extended=extended, recheck_history=extended)


def training_features(frame):
    return build_features(frame, frame.loc[frame["y"].notna()])


def partition(frame, training, window):
    start, end = window
    source = frame.loc[frame["date"].lt(start)]
    targets = frame.loc[frame["date"].ge(start) & frame["date"].lt(end) & frame["y"].notna()]
    train = training.loc[training["date"].lt(start)]
    valid = build_features(source, targets)
    if train.empty or train["date"].max() >= valid["date"].min():
        raise ValueError(f"Invalid chronological partition for {window}")
    return train, valid


def fit_booster(candidate, train, cutoff):
    weights = None
    if candidate.fail_weight != 1 or candidate.reinspection_weight != 1:
        fail = train["y"].eq(1).to_numpy(dtype=bool)
        reinspection = train["reinspection"].to_numpy(dtype=bool)
        weights = np.where(fail, candidate.fail_weight, 1.0)
        weights[fail & reinspection] *= candidate.reinspection_weight
        weights /= weights.mean()
    return fit(candidate.booster(), train, cutoff, sample_weight=weights)


def predict(candidate, train, valid, cutoff):
    if candidate.variant in ("D0", "M0"):
        return model_probabilities(candidate.variant, train, valid, cutoff)
    if candidate.variant is not None:
        # SMOTENC searches sparse neighbors. Bound its distance chunks when
        # several independent windows are fitting concurrently.
        with config_context(working_memory=96):
            return fit_variant(candidate.variant, train, valid)
    return score_fit(fit_booster(candidate, train, cutoff), candidate.booster(), valid)


def policy_threshold(scores, policy):
    if policy == "global":
        return select_threshold(scores)
    if policy == "process":
        return process_thresholds(scores)
    return process_thresholds(scores, min_reinspection_recall=float(policy.removeprefix("floor_")))


def scored_decisions(base, probabilities, earlier, policy):
    threshold = policy_threshold(earlier, policy)
    rows = collect_row(base, probabilities, threshold)
    return rows, threshold


def window_record(code, window, rows, threshold, training_n):
    groups = subset_metrics(rows, rows["threshold"])
    return {"candidate": code, "start": window[0], "end_exclusive": window[1],
            "train_n": training_n, "threshold": threshold, "groups": groups}


def summarize(oof, records):
    windows = pd.DataFrame([{"candidate": row["candidate"], **row["groups"]["all"]}
                            for row in records])
    scores = windows.groupby("candidate")["macro_f1"].agg(["mean", "min", "std"])
    result = {}
    for key, windows_by_code in oof.items():
        rows = pd.concat(windows_by_code.values(), ignore_index=True)
        groups = subset_metrics(rows, rows["threshold"])
        result[key] = {"mean_macro_f1": scores.at[key, "mean"], "worst_macro_f1": scores.at[key, "min"],
                       "std_macro_f1": scores.at[key, "std"], "windows": len(windows_by_code),
                       "groups": groups}
    return dict(sorted(result.items(), key=lambda row: (-row[1]["mean_macro_f1"], row[0])))


def _init_pool(frame, training, specs):
    global _FRAME, _TRAINING, _SPECS
    _FRAME, _TRAINING, _SPECS = frame, training, specs


def _score_window(job):
    window, codes = job
    with threadpool_limits(limits=1):
        train, valid = partition(_FRAME, _TRAINING, window)
        data = metadata(valid).reset_index(drop=True)
        for code in codes:
            data[code] = predict(_SPECS[code], train, valid, window[0])
    print(f"{window[0]} → {window[1]}: {len(codes)} fits, {len(data):,} validation rows", flush=True)
    return window, len(train), data


def score_windows(frame, training, specs, windows, codes, jobs):
    work = [(window, tuple(codes)) for window in windows]
    if jobs == 1:
        _init_pool(frame, training, specs)
        return list(map(_score_window, work))
    with ProcessPoolExecutor(max_workers=jobs, initializer=_init_pool,
                             initargs=(frame, training, specs)) as pool:
        return list(pool.map(_score_window, work))


def calibrate_windows(uncalibrated, calibration_windows, policies):
    predictions = {label: {} for label in policies}
    records = []
    for window, n_train, data in uncalibrated:
        eligible = [prior_data for prior, _, prior_data in calibration_windows if prior[1] <= window[0]]
        if not eligible:
            raise ValueError(f"No prior out-of-time predictions for {window}")
        previous = pd.concat(eligible, ignore_index=True)
        if previous["inspection_id"].duplicated().any():
            raise ValueError("Calibration windows must not double-count inspections")
        assert previous["date"].max() < pd.Timestamp(window[0])
        for label, (code, policy) in policies.items():
            rows, threshold = scored_decisions(
                data.loc[:, ["inspection_id", "date", "establishment", "y", "has_history",
                             "visits", "invalid_license", "reinspection", "inspection_type"]],
                data[code], previous.assign(probability=previous[code]), policy,
            )
            predictions[label][window[0]] = rows
            records.append(window_record(label, window, rows, threshold, n_train))
    return predictions, records


def calibration_curve(previous, code):
    y = previous["y"].to_numpy(dtype=int)
    p = previous[code].to_numpy(dtype=float)
    count = decision_counts(y, p)
    _, fp, fn, tp = count.T
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp, dtype=float), where=tp + fp > 0)
    recall = tp / (tp + fn)
    selected = select_threshold(previous.assign(probability=previous[code]))
    return {"threshold": GRID.tolist(), "macro_f1": f1_from_counts(count).tolist(),
            "precision": precision.tolist(), "recall": recall.tolist(), "selected": selected}


def locked_evaluation(frame, candidate, decision, window):
    start, end = window
    source = frame.loc[frame["date"].lt(start)]
    target = frame.loc[frame["date"].ge(start) & frame["date"].lt(end) & frame["y"].notna()]
    extended = bool(set(candidate.features) - set(MAIN))
    train = build_features(source, source.loc[source["y"].notna()], extended=extended)
    valid = build_features(source, target, extended=extended)
    with threadpool_limits(limits=2):
        rows = collect_row(metadata(valid), predict(candidate, train, valid, start), decision)
    return window_record("locked", window, rows, decision, len(train))


def replay_progression(frame, report):
    window = QUARTERS[-1]
    source = frame.loc[frame["date"].lt(window[0])]
    targets = frame.loc[frame["date"].ge(window[0]) & frame["date"].lt(window[1]) & frame["y"].notna()]
    train = build_features(source, source.loc[source["y"].notna()], extended=False)
    valid = build_features(source, targets, extended=False)
    base = metadata(valid)
    specs = candidate_registry()
    records = {row["candidate"]: row for row in report["quarterly_folds"] if row["start"] == window[0]}
    output = []
    with threadpool_limits(limits=2):
        for code in PROGRESSION:
            saved = records[code]["groups"]["all"]
            decision = records[code]["threshold"]
            result = collect_row(base, predict(specs[code], train, valid, window[0]), decision)
            scored = subset_metrics(result, result["threshold"])["all"]
            if any(saved[key] != scored[key] for key in ("tn", "fp", "fn", "tp")):
                raise ValueError(f"Latest-window replay differs from the recorded metrics for {code}")
            output.append({"Model": specs[code].label, "Threshold": decision, "Macro-F1": scored["macro_f1"]})
    return pd.DataFrame(output).set_index("Model")


def candidate_from_lock(lock):
    if lock["protocol"] != PROTOCOL:
        raise ValueError("Unrecognized rolling-model protocol")
    params = {key: value for key, value in lock["configuration"].items() if key != "lightgbm_configuration"}
    candidate = Candidate(**(params | {"features": tuple(params["features"])}))
    decision = tuple(lock["threshold"]) if isinstance(lock["threshold"], list) else lock["threshold"]
    if lock["policy"] == "global":
        valid = isinstance(decision, (int, float)) and decision in GRID
    else:
        valid = isinstance(decision, tuple) and len(decision) == 2 and all(x in GRID for x in decision)
    if not valid:
        raise ValueError("Locked threshold is outside the declared grid or policy")
    return candidate, decision


def reproduce_reference(frame):
    frozen = json.loads((LEGACY / "final_model.json").read_text())
    observed = locked_evaluation(frame, candidate_registry()[REFERENCE], frozen["threshold"],
                                 (HOLDOUT_START, HOLDOUT_END))
    expected = json.loads((HERE / "final_evidence_public.json").read_text())["holdout"]["groups"]["all"]
    assert all(observed["groups"]["all"][key] == expected[key] for key in ("tn", "fp", "fn", "tp"))
    return observed


def export_predictions(frame, candidate, decision, test_path, output):
    raw_columns = pd.read_csv(test_path, nrows=0).columns.str.strip().str.casefold()
    if set(raw_columns) & {"results", "violations", "pred_fail"}:
        raise ValueError("Export accepts only the course's unlabeled input")
    test = normalize_identity(read_test(test_path))
    source = frame.loc[frame["date"].lt(TEST_START)]
    if test["Inspection ID"].isin(source["Inspection ID"]).any():
        raise ValueError("Official input IDs overlap the historical snapshot")
    extended = bool(set(candidate.features) - set(MAIN))
    train = build_features(source, source.loc[source["y"].notna()], extended=extended)
    rows = build_features(source, test, extended=extended)
    with threadpool_limits(limits=2):
        probabilities = predict(candidate, train, rows, TEST_START)
    decisions = collect_row(rows, probabilities, decision)
    predictions = pd.DataFrame({"Inspection ID": test["Inspection ID"],
                                "pred_fail": decisions["prediction"]})
    if not predictions["Inspection ID"].equals(test["Inspection ID"]) or not predictions["pred_fail"].isin([0, 1]).all():
        raise ValueError("Prediction output violates the course format")
    output = Path(output)
    if output.resolve() in {Path(test_path).resolve(), (LEGACY / "predictions.csv").resolve()}:
        raise ValueError("Output must differ from the input and archived predictions")
    temp = output.with_suffix(".tmp")
    predictions.to_csv(temp, index=False)
    temp.replace(output)
    return predictions


def to_json(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, np.bool_)):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value)}")


def main():
    from rolling_analysis import run_study

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPORT)
    parser.add_argument("--oof-dir", type=Path)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    run_study(args.output, args.oof_dir, args.jobs)


if __name__ == "__main__":
    main()
