"""Report paired comparisons, predefine the promotion rule, and diagnose score quality."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve
from threadpoolctl import threadpool_limits

from final_optimization import ABLATIONS, bootstrap, collect_row, encode
from rolling_revision import (
    ENGINEERING_MARGIN, HERE, HOLDOUT_START, PROTOCOL, QUARTERS, REFERENCE, SEED_WINDOW,
    SHORT_WINDOWS, calibrate_windows, calibration_curve, candidate_registry, fit_booster,
    load_history, partition, policy_threshold, score_windows, summarize, to_json, training_features,
)
from temporal_modeling import metrics
from snapshot_io import metadata_path

DECISION_RULE = (
    "Promote only a model gaining ≥0.002 mean Macro-F1 in quarterly and 28-day validation, "
    "with paired 95% lower bounds above zero in both, with neither worst window down by more "
    "than 0.002 and non-reinspection Fail recall down by at most 1 percentage point in quarterly "
    "validation. Among eligible models, use short-window then quarterly mean, then fewer features. "
    "Recall-constrained thresholds are sensitivity checks."
)
POLICY_SUFFIX = {
    "process": " · two thresholds", "floor_0.20": " · 20% recall floor",
    "floor_0.35": " · 35% recall floor",
}


def study_policies(specs):
    policies = {code: (code, "global") for code in specs}
    for code in (REFERENCE, "reinspection_history", "reinspection_history_weighted"):
        policies[f"{code}_process"] = (code, "process")
    for policy in ("floor_0.20", "floor_0.35"):
        policies[f"{REFERENCE}_{policy}"] = (REFERENCE, policy)
    return policies


def shortlist(quarterly, policies):
    eligible = [key for key in quarterly if not key.startswith("drop_") and
                not policies[key][1].startswith("floor_")]
    reference = quarterly[REFERENCE]["mean_macro_f1"]
    near = [key for key in eligible if quarterly[key]["mean_macro_f1"] >= reference - .004]
    best_recheck = max(near, key=lambda key: quarterly[key]["groups"]["reinspection"]["fail_f1"])
    return list(dict.fromkeys([REFERENCE, *eligible[:3], best_recheck, "combined_history",
                               "reinspection_history", f"{REFERENCE}_process",
                               f"{REFERENCE}_floor_0.20", f"{REFERENCE}_floor_0.35"]))


def paired(oof, codes, label, output):
    # Existing paired establishment bootstrap: the same clusters are redrawn
    # for all models and all windows. Unknown licenses remain separate rows.
    windows = {window: {code: oof[code][window] for code in codes}
               for window in oof[codes[0]]}
    return bootstrap(windows, codes, label, output)


def selection(quarter, short, quarter_boot, short_boot, policies, specs):
    q_interval = {row["model"]: row["delta_ci"] for row in quarter_boot["models"]}
    s_interval = {row["model"]: row["delta_ci"] for row in short_boot["models"]}
    checks = {}
    for key, secondary in short.items():
        if key == REFERENCE or policies[key][1].startswith("floor_"):
            continue
        primary = quarter[key]
        q_base, s_base = quarter[REFERENCE], short[REFERENCE]
        q_gain = primary["mean_macro_f1"] - q_base["mean_macro_f1"]
        s_gain = secondary["mean_macro_f1"] - s_base["mean_macro_f1"]
        q_worst = primary["worst_macro_f1"] - q_base["worst_macro_f1"]
        s_worst = secondary["worst_macro_f1"] - s_base["worst_macro_f1"]
        recall_delta = (primary["groups"]["non_reinspection"]["fail_recall"] -
                        q_base["groups"]["non_reinspection"]["fail_recall"])
        checks[key] = {
            "quarter_gain": q_gain, "short_gain": s_gain,
            "quarter_ci": q_interval[key], "short_ci": s_interval[key],
            "quarter_worst_delta": q_worst, "short_worst_delta": s_worst,
            "non_reinspection_recall_delta": recall_delta,
            "eligible": bool(q_gain >= ENGINEERING_MARGIN and s_gain >= ENGINEERING_MARGIN and
                             min(q_interval[key][0], s_interval[key][0]) > 0 and
                             min(q_worst, s_worst) >= -ENGINEERING_MARGIN and recall_delta >= -.01),
        }
    qualified = [code for code, row in checks.items() if row["eligible"]]
    chosen = min(qualified, key=lambda key: (-short[key]["mean_macro_f1"],
                                             -quarter[key]["mean_macro_f1"],
                                             len(specs[policies[key][0]].features), key),
                 default=REFERENCE)
    return chosen, checks


def score_diagnostics(oof):
    rows = pd.concat(oof.values(), ignore_index=True)
    groups = {"all": rows, "reinspection": rows.loc[rows["reinspection"]],
              "non_reinspection": rows.loc[~rows["reinspection"]]}
    edges = np.linspace(0, 1, 51)
    report = {}
    for key, frame in groups.items():
        y, p = frame["y"], frame["probability"]
        precision, recall, _ = precision_recall_curve(y, p)
        # Retain a bounded rendering sample while computing AP on every OOF score.
        indices = np.unique(np.linspace(0, len(recall) - 1, min(350, len(recall))).astype(int))
        report[key] = {"n": len(frame), "prevalence": y.mean(),
                       "average_precision": average_precision_score(y, p),
                       "precision": precision[indices].tolist(), "recall": recall[indices].tolist(),
                       "edges": edges.tolist(), "scores": {
                           name: {"histogram": np.histogram(p[y.eq(label)], bins=edges)[0].tolist(),
                                  "quantiles": p[y.eq(label)].quantile([.1, .5, .9, .99]).tolist()}
                           for name, label in (("Fail", 1), ("non-Fail", 0))}}
    return report


def explain_selected(frame, training, specs, choices, oof, selected):
    reference = oof[selected][QUARTERS[-1][0]]
    candidate = specs[choices[selected][0]]
    if candidate.variant or candidate.estimator != "LightGBM":
        return {"window": QUARTERS[-1], "note": "TreeSHAP requires a LightGBM finalist."}
    train, valid = partition(frame, training, QUARTERS[-1])
    start, _ = QUARTERS[-1]
    with threadpool_limits(limits=2):
        model, encoder, category = fit_booster(candidate, train, start)
        matrix = encode(valid, candidate.features, category, encoder)
        threshold = reference["threshold"]
        probabilities = model.predict_proba(matrix)[:, 1]
        if not np.allclose(probabilities, reference["probability"], rtol=0, atol=1e-10):
            raise ValueError("Interpretation fit does not reproduce the scored validation window")
        baseline = metrics(reference, threshold)["macro_f1"]
        rng = np.random.default_rng(42)
        group_keys = {
            "Inspection type and current-process interactions": ("Inspection Type", "process_x_previous", "type_transition"),
            "Facility type": ("Facility Type",),
            "Risk": ("Risk",),
            "Cumulative history and smoothing": ABLATIONS["cumulative_history"] + ABLATIONS["smoothing"],
            "Previous result, transition and elapsed time": ABLATIONS["process"] + ABLATIONS["timing"],
            "Recent and process history": ABLATIONS["recent"] + ABLATIONS["recent_by_process"],
        }
        drops = {}
        for name, fields in group_keys.items():
            columns = [field for field in dict.fromkeys(fields) if field in matrix]
            if not columns:
                continue
            values = []
            for _ in range(3):
                shuffled = matrix.copy()
                shuffled[columns] = matrix[columns].to_numpy()[rng.permutation(len(matrix))]
                alternative = reference.assign(probability=model.predict_proba(shuffled)[:, 1])
                values.append(baseline - metrics(alternative, threshold)["macro_f1"])
            drops[name] = {"mean": np.mean(values), "sd": np.std(values)}
        sample = matrix.iloc[np.sort(rng.choice(len(matrix), min(1000, len(matrix)), replace=False))]
        shap = model.booster_.predict(sample, pred_contrib=True, num_threads=2)
        if not np.allclose(shap.sum(axis=1), model.predict(sample, raw_score=True), atol=1e-10, rtol=0):
            raise ValueError("TreeSHAP contributions do not sum to the raw scores")
    return {"window": QUARTERS[-1], "group_permutation": drops, "tree_shap_rows": len(sample),
            "tree_shap": dict(zip(matrix.columns, np.abs(shap[:, :-1]).mean(axis=0)))}


def review_fingerprint():
    names = ["rolling_revision.py", "rolling_analysis.py", "temporal_modeling.py",
             "final_features.py", "final_optimization.py", "experiment_plan.py", "lab8_validation.py",
             "snapshot_io.py", "final_evidence_public.json"]
    inputs = {name: HERE / name for name in names}
    inputs["data/snapshot_metadata.json"] = metadata_path(HERE / "data")
    return {name: sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()
            for name, path in inputs.items()}


def load_report(path):
    report = json.loads(Path(path).read_text())
    if report["protocol"] != PROTOCOL or report["input_hashes"] != review_fingerprint():
        raise ValueError("Cached results differ from this protocol or its input files; rerun the study")
    return report


def quarter_results(raw, specs):
    if tuple(window for window, _, _ in raw) != (SEED_WINDOW, *QUARTERS):
        raise ValueError("The OOF checkpoint has unexpected development windows")
    if any(set(specs) - set(data) for _, _, data in raw):
        raise ValueError("The OOF checkpoint is missing candidate scores")
    policies = study_policies(specs)
    oof, folds = calibrate_windows(raw[1:], raw, policies)
    summary = summarize(oof, folds)
    return policies, oof, folds, summary


def finish_study(frame, training, specs, raw, output, oof_dir, jobs, *, short_raw=None):
    policies, oof, folds, summary = quarter_results(raw, specs)
    short_codes = shortlist(summary, policies)
    short_policies = {code: policies[code] for code in short_codes}
    if short_raw is None:
        short_specs = tuple(dict.fromkeys(code for code, _ in short_policies.values()))
        short_raw = score_windows(frame, training, specs, SHORT_WINDOWS, short_specs, jobs)
    if tuple(window for window, _, _ in short_raw) != SHORT_WINDOWS:
        raise ValueError("The short-window checkpoint does not match the protocol")
    short_oof, short_folds = calibrate_windows(short_raw, raw, short_policies)
    short = summarize(short_oof, short_folds)
    with TemporaryDirectory() as temporary, threadpool_limits(limits=2):
        bootstrap_dir = Path(temporary) if oof_dir is None else oof_dir
        bootstrap_dir.mkdir(parents=True, exist_ok=True)
        q_boot = paired(oof, short_codes, "quarterly", bootstrap_dir)
        s_boot = paired(short_oof, short_codes, "28day", bootstrap_dir)
    selected, checks = selection(summary, short, q_boot, s_boot, policies, specs)
    model, policy = policies[selected]
    calibration = pd.concat([data for _, _, data in raw], ignore_index=True)
    decision = policy_threshold(calibration.assign(probability=calibration[model]), policy)
    lock = {"protocol": PROTOCOL, "decision": selected, "candidate": model, "policy": policy,
            "threshold": decision, "configuration": specs[model].payload(),
            "calibration_start": SEED_WINDOW[0], "calibration_end_exclusive": HOLDOUT_START,
            "calibration_rows": len(calibration), "selection_rule": DECISION_RULE}
    latest = folds[[row["candidate"] for row in folds].index(REFERENCE)]
    neutral_scored = []
    for window, n_train, data in raw[1:]:
        fixed = collect_row(data, data[REFERENCE], .50)
        neutral_scored.append({"start": window[0], "train_n": n_train, **metrics(fixed, .50)})
    tuning = json.loads((HERE / "final_evidence_public.json").read_text())["tuning"]
    report = {"protocol": PROTOCOL, "input_hashes": review_fingerprint(), "lock": lock,
              "candidates": {code: spec.payload() for code, spec in specs.items()},
              "labels": {key: specs[code].label + POLICY_SUFFIX.get(policy, "")
                         for key, (code, policy) in policies.items()},
              "seed_window": SEED_WINDOW, "quarter_windows": QUARTERS, "short_windows": SHORT_WINDOWS,
              "quarterly": summary, "quarterly_folds": folds, "short": short, "short_folds": short_folds,
              "bootstrap_quarterly": q_boot, "bootstrap_short": s_boot, "selection_checks": checks,
              "reference_fixed_050": neutral_scored, "first_reference_window": latest,
              "reference_calibration_curve": calibration_curve(calibration, REFERENCE),
              "diagnostics": {key: score_diagnostics(oof[key])
                              for key in dict.fromkeys([REFERENCE, "reinspection_history", selected])},
              "explanation": explain_selected(frame, training, specs, policies, oof, selected),
              "historic_tuning_trials": tuning}
    output = Path(output)
    output.write_text(json.dumps(report, default=to_json, allow_nan=False, indent=2) + "\n")
    if oof_dir is not None:
        for label, predictions in (("quarterly", oof), ("28day", short_oof)):
            pd.concat([rows.assign(candidate=key, window=window)
                       for key, windows in predictions.items() for window, rows in windows.items()],
                      ignore_index=True).to_csv(oof_dir / f"{label}_oof.csv.gz", index=False)
    print(f"Locked {selected}: {decision}; evidence written to {output}", flush=True)
    return report


def run_study(output, oof_dir, jobs):
    if jobs < 1:
        raise ValueError("Use at least one worker")
    frame = load_history(end=HOLDOUT_START)
    training = training_features(frame)
    specs = candidate_registry()
    raw = score_windows(frame, training, specs, (SEED_WINDOW, *QUARTERS), specs, jobs)
    return finish_study(frame, training, specs, raw, output, oof_dir, jobs)
