"""Run the preregistered final evaluation, then freeze and score the 2026 holdout."""
import argparse
from dataclasses import asdict, dataclass, field, replace
import gzip
import json
from pathlib import Path
from time import perf_counter

from lightgbm import LGBMClassifier, early_stopping
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.preprocessing import OrdinalEncoder
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

from experiment_plan import (
    BASE_CATEGORICAL, BASE_NUMERIC, LIGHTGBM, RAW, PROCESS, TIMING, CATBOOST,
    choose_blend, model_probabilities, subset_metrics,
)
from final_features import (
    PROCESS_RECENT, RECENT, TAUS, TRANSITION, TRANSITION_CATS,
    base_features, inputs, normalize_identity,
)
from lab8_validation import GRID, select_threshold
from temporal_modeling import metrics, read_snapshot

SEED = 42
BOOTSTRAP_SEED = 1701
DRAWS = 2000
ENGINEERING_MARGIN = 0.002
HOLDOUT_START = "2026-07-01"
HOLDOUT_END = "2026-10-10"
MAIN = tuple(BASE_CATEGORICAL + BASE_NUMERIC)
F1 = tuple(RECENT)
F2 = tuple(TRANSITION_CATS + TRANSITION)
F3 = tuple(PROCESS_RECENT)
ENHANCED = MAIN + F1 + F2 + F3
CATEGORICAL = set(BASE_CATEGORICAL + TRANSITION_CATS)


@dataclass(frozen=True)
class Config:
    features: tuple = MAIN
    tau: int | None = None
    weighting: str = "uniform"
    identity: str = "license"
    params: dict = field(default_factory=dict)
    algorithm: str = "LightGBM"

    def payload(self):
        return {**asdict(self), "params": {**LIGHTGBM, **self.params}
                if self.algorithm == "LightGBM" else CATBOOST if self.algorithm == "CatBoost"
                else {"parents": ["M4", "M8"]}, "seed": SEED}


CONFIGS = {
    "M4": Config(), "M8": Config(algorithm="CatBoost"), "M9": Config(identity="address_license"),
    "M12": Config(algorithm="blend"), "B1": Config(weighting="class-balanced"),
    "F1": Config(MAIN + F1), "F2": Config(MAIN + F2), "F3": Config(MAIN + F3),
    **{f"F4_{t}": Config(MAIN + (f"decay_rate_{t}",)) for t in TAUS},
    "F123": Config(ENHANCED),
    **{f"T{t}": Config(tau=t, weighting="sample-time-decay") for t in (365, 730, 1095)},
}
ABLATIONS = {
    "inspection_type": ("Inspection Type", "process_x_previous", "type_transition"),
    "facility_type": ("Facility Type",), "risk": ("Risk",),
    "cumulative_history": tuple(RAW),
    "smoothing": ("smoothed_rate",),
    "process": tuple(PROCESS + TRANSITION_CATS + TRANSITION),
    "timing": tuple(TIMING + TRANSITION),
    "recent": F1,
    "recent_by_process": F3,
}
WEIGHT_MODELS = ("M4", "T365", "T730", "T1095")


def weights_for(config, train, cutoff):
    if config.weighting == "class-balanced":
        return compute_sample_weight("balanced", train["y"].astype(int))
    if config.tau is None:
        return None
    weights = np.exp(-(pd.Timestamp(cutoff) - train["date"]).dt.days.to_numpy() / config.tau)
    return weights / weights.mean()


def weight_audit(config, train, cutoff):
    weights = weights_for(config, train, cutoff)
    if weights is None:
        weights = np.ones(len(train))
    mass = pd.Series(weights).groupby(train["date"].dt.year.to_numpy()).sum()
    return {"n": len(train), "ess": float(weights.sum() ** 2 / np.square(weights).sum()),
            "yearly_mass": {int(year): value / weights.sum() for year, value in mass.items()}}


def encode(frame, names, categorical, encoder):
    numeric = [key for key in names if key not in categorical]
    columns = {key: value for key, value in zip(categorical, encoder.transform(frame[categorical]).T)}
    columns.update({key: frame[key].to_numpy(dtype=float, na_value=np.nan) for key in numeric})
    return pd.DataFrame(columns, index=frame.index)[list(names)]


def fit(config, train, cutoff, validation=None, *, sample_weight=None):
    category = [key for key in config.features if key in CATEGORICAL]
    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                             min_frequency=30, max_categories=64).fit(train[category])
    x_train = encode(train, config.features, category, encoder)
    model = LGBMClassifier(**(LIGHTGBM | config.params))
    options = {}
    if validation is not None:
        x_val = encode(validation, config.features, category, encoder)
        options = {"eval_set": [(x_val, validation["y"].astype(int))],
                   "eval_metric": "binary_logloss", "callbacks": [early_stopping(30, verbose=False)]}
    if sample_weight is None:
        sample_weight = weights_for(config, train, cutoff)
    model.fit(x_train, train["y"].astype(int), sample_weight=sample_weight,
              categorical_feature=category, **options)
    return model, encoder, category


def score_fit(fitted, config, frame):
    model, encoder, category = fitted
    matrix = encode(frame, config.features, category, encoder)
    return model.predict_proba(matrix)[:, 1]


def prepare(frame, train_all, identity_train, start, end):
    source = frame.loc[frame["date"].lt(start)]
    target = frame.loc[frame["date"].ge(start) & frame["date"].lt(end) & frame["y"].notna()]
    train = train_all.loc[train_all["date"].lt(start)]
    val = inputs(source, target)
    composite_train = identity_train.loc[identity_train["date"].lt(start)]
    return train, val, composite_train, base_features(source, target, identity="address_license")


def metadata(val):
    return pd.DataFrame({
        "inspection_id": val["Inspection ID"], "date": val["date"],
        "establishment": val["license"].astype("string").fillna("missing:" + val["Inspection ID"]),
        "y": val["y"].astype(int), "has_history": val["has_history"], "visits": val["visits"],
        "invalid_license": val["license"].isna(), "reinspection": val["reinspection"],
        "inspection_type": val["Inspection Type"],
    })


def probabilities(code, config, train, val, start, composite_train, composite_val):
    if code == "M8":
        return model_probabilities("M8", train, val, start)
    if config.identity == "address_license":
        train, val = composite_train, composite_val
    return score_fit(fit(config, train, start), config, val)


def decision_counts(y, probabilities):
    order = probabilities.argsort()
    excluded = np.searchsorted(probabilities[order], GRID, side="left")
    fn = np.r_[0, y[order].cumsum()][excluded]
    tn = excluded - fn
    tp = y.sum() - fn
    return np.array([tn, len(y) - excluded - tp, fn, tp]).T


def f1_from_counts(count):
    tn, fp, fn, tp = np.moveaxis(count, -1, 0)
    error = fp + fn
    return (np.divide(2 * tn, 2 * tn + error, out=np.zeros_like(tn, dtype=float), where=2 * tn + error > 0)
            + np.divide(2 * tp, 2 * tp + error, out=np.zeros_like(tp, dtype=float), where=2 * tp + error > 0)) / 2


def process_thresholds(previous, min_reinspection_recall=0):
    y = previous["y"].to_numpy(dtype=int)
    probability = previous["probability"].to_numpy()
    recheck = previous["reinspection"].to_numpy(dtype=bool)
    local_counts = decision_counts(y[recheck], probability[recheck])
    counts = local_counts[:, None, :] + decision_counts(y[~recheck], probability[~recheck])[None, :, :]
    score = f1_from_counts(counts)
    if min_reinspection_recall:
        eligible = local_counts[:, 3] >= min_reinspection_recall * y[recheck].sum()
        score[~eligible] = -np.inf
        if not eligible.any():
            raise ValueError("The threshold grid cannot achieve the calibration recall floor")
    neutral = select_threshold(previous)
    distance = np.abs(GRID[:, None] - neutral) + np.abs(GRID[None, :] - neutral)
    winner = np.lexsort((distance.ravel(), -score.ravel()))[0]
    recheck_threshold, other_threshold = np.unravel_index(winner, score.shape)
    return float(GRID[recheck_threshold]), float(GRID[other_threshold])



def reinspection_sensitivity(previous, scores):
    """Development diagnostic of operating points; excluded from model locking."""
    results = []
    for target in (.10, .20, .35):
        decision = process_thresholds(previous, target)
        rows = collect_row(scores, scores["probability"], decision)
        results.append({"calibration_recall_floor": target,
                        "thresholds": decision, "groups": subset_metrics(rows, rows["threshold"])})
    return results

def collect_row(base, probability, thresholds):
    threshold = (np.where(base["reinspection"], *thresholds) if isinstance(thresholds, tuple)
                 else thresholds)
    return base.assign(probability=probability, threshold=threshold,
                       prediction=(probability >= threshold).astype(int))


def evaluation_row(code, row, fold, start, end, elapsed, **extra):
    return {"model": code, "fold": fold, "start": start, "end_exclusive": end,
            "seconds": elapsed, "thresholds": {str(int(k)): sorted(v.unique().tolist())
               for k, v in row.groupby("reinspection")["threshold"]},
            "groups": subset_metrics(row, row["threshold"]), **extra}


def tune(frame, train_all):
    # All choices are made in 2021. The 2022 labels first enter threshold calibration.
    start = "2021-01-01"
    training = train_all.loc[train_all["date"].lt(start)]
    source = frame.loc[frame["date"].lt(start)]
    targets = frame.loc[frame["date"].ge(start) & frame["date"].lt("2022-01-01") & frame["y"].notna()]
    val = inputs(source, targets)
    stop = val.loc[val["date"].lt("2021-07-01")]
    rank = val.loc[val["date"].ge("2021-07-01")]
    configs = [
        (15, -1, 40, .05, 0, 1), (15, 5, 60, .035, .1, 3), (23, 6, 60, .04, .3, 3),
        (31, 6, 100, .035, .5, 5), (11, 4, 100, .05, .1, 5), (15, 4, 150, .04, 1, 5),
        (31, 7, 160, .04, .1, 8), (23, 5, 120, .06, 0, 7), (19, 5, 60, .06, .1, 2),
        (11, 5, 40, .035, .5, 4),
    ]
    winners, rows = {}, []
    for code, features in (("HP_M4", MAIN), ("HP_F123", ENHANCED)):
        trial_rows = []
        for i, (leaves, depth, child, rate, l1, l2) in enumerate(configs, 1):
            config = Config(features, params=dict(
                n_estimators=450, num_leaves=leaves, max_depth=depth, min_child_samples=child,
                learning_rate=rate, reg_alpha=l1, reg_lambda=l2,
            ))
            fitted = fit(config, training, start, stop)
            chosen = config.params | {"n_estimators": fitted[0].best_iteration_}
            ap = average_precision_score(rank["y"].astype(int), score_fit(fitted, config, rank))
            trial_rows.append({"family": code, "trial": i, "average_precision": float(ap), "params": chosen})
        best = max(trial_rows, key=lambda row: (row["average_precision"], -row["params"]["n_estimators"]))
        winners[code] = Config(features, params=best["params"])
        rows.extend(trial_rows)
    return winners, rows


def analyze_windows(frame, train_all, identity_train, configs, periods, previous, *, annual):
    evidence, oof = [], {}
    for label, start, end in periods:
        train, val, comp_train, comp_val = prepare(frame, train_all, identity_train, start, end)
        current = {}
        base = metadata(val)
        cohort_prior = {code: pd.concat([v for year, v in previous[code].items() if year < int(start[:4])])
                        if any(year < int(start[:4]) for year in previous[code]) else pd.DataFrame()
                        for code in configs if code != "M12"}
        for code, config in configs.items():
            timer = perf_counter()
            extra = {}
            if code == "M12":
                weight, threshold, unique = choose_blend(cohort_prior["M4"], cohort_prior["M8"], select_threshold)
                probability = weight * current["M4"]["probability"] + (1 - weight) * current["M8"]["probability"]
                extra = {"lightgbm_weight": weight, "earlier_unique_correct": unique}
            elif code.endswith("_P"):
                parent = code[:-2]
                probability = current[parent]["probability"]
                prior = cohort_prior[parent]
                threshold = process_thresholds(prior) if len(prior) else .5
            else:
                probability = probabilities(code, config, train, val, start, comp_train, comp_val)
                prior = cohort_prior[code]
                threshold = select_threshold(prior) if len(prior) else .5
            row = collect_row(base, probability, threshold)
            current[code] = row
            if annual and code != "M12":
                previous[code][int(start[:4])] = row
            if code in WEIGHT_MODELS:
                extra["weights"] = weight_audit(config, train, start)
            evidence.append(evaluation_row(code, row, label, start, end, perf_counter() - timer,
                                           n_train=len(train), **extra))
        oof[label] = current
        print(f"{label}: {len(configs)} models, {len(base):,} validation rows", flush=True)
    return evidence, oof


def ranking(evaluations):
    result = {}
    for code in dict.fromkeys(row["model"] for row in evaluations):
        scores = np.array([row["groups"]["all"]["macro_f1"] for row in evaluations if row["model"] == code])
        result[code] = {"mean": scores.mean(), "median": np.median(scores), "worst": scores.min(),
                        "std": scores.std(), "windows": len(scores)}
    return dict(sorted(result.items(), key=lambda item: (-item[1]["mean"], item[0])))


def bootstrap(oof, codes, label, output):
    windows = list(oof)
    clusters = pd.Index(pd.concat([oof[w][codes[0]]["establishment"] for w in windows]).unique())
    confusion = np.zeros((len(clusters), len(windows), len(codes), 4), dtype=np.float32)
    for j, window in enumerate(windows):
        reference = oof[window][codes[0]]
        cluster_idx = clusters.get_indexer(reference["establishment"])
        for k, model in enumerate(codes):
            rows = oof[window][model]
            if not rows[["inspection_id", "y"]].equals(reference[["inspection_id", "y"]]):
                raise ValueError("Bootstrap requires the same instances in all models")
            np.add.at(confusion[:, j, k, :], (cluster_idx, 2 * rows["y"] + rows["prediction"]), 1)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    probabilities = np.full(len(clusters), 1 / len(clusters))
    flat = confusion.reshape(len(clusters), -1)
    samples = []
    for start in range(0, DRAWS, 32):
        weights = rng.multinomial(len(clusters), probabilities, size=min(32, DRAWS - start)).astype(np.float32)
        totals = (weights @ flat).reshape(-1, len(windows), len(codes), 4)
        samples.append(f1_from_counts(totals).mean(axis=1))
    values = np.concatenate(samples)
    point = f1_from_counts(confusion.sum(axis=0)).mean(axis=0)
    draws = {code: values[:, index] for index, code in enumerate(codes)}
    np.savez_compressed(output / f"{label}_bootstrap_draws.npz", **draws)
    best = np.isclose(values, values.max(axis=1, keepdims=True), rtol=0, atol=1e-12)
    share = (best / best.sum(axis=1, keepdims=True)).mean(axis=0)
    result = []
    for i, code in enumerate(codes):
        delta = values[:, i] - values[:, 0]
        result.append({"model": code, "score": point[i], "score_ci": np.quantile(values[:, i], [.025, .975]).tolist(),
                       "delta": point[i] - point[0], "delta_ci": np.quantile(delta, [.025, .975]).tolist(),
                       "above_m4_share": (delta > 1e-12).mean(), "tied_for_best_fractional_share": share[i]})
    return {"clusters": len(clusters), "seed": BOOTSTRAP_SEED, "draws": DRAWS, "models": result}


def save_oof(oof, path):
    with gzip.open(path, "wt", encoding="utf-8", newline="") as file:
        first = True
        for fold, rows in oof.items():
            for code, row in rows.items():
                row.assign(fold=fold, model=code).to_csv(file, index=False, header=first, float_format="%.17g")
                first = False


def diagnostics(oof):
    rows = oof["2025"]["M4"]
    summary = {}
    for key, frame in rows.groupby("reinspection"):
        y, p = frame["y"], frame["probability"]
        precision, recall, cut = precision_recall_curve(y, p)
        support = np.unique(np.linspace(0, len(cut) - 1, min(60, len(cut)), dtype=int))
        summary["reinspection" if key else "non_reinspection"] = {
            "n": len(frame), "fail_rate": y.mean(), "average_precision": average_precision_score(y, p),
            "score_quantiles": {str(k): group["probability"].quantile([.10, .50, .90]).to_list()
                                for k, group in frame.groupby("y")},
            "pr": [[precision[i], recall[i], cut[i]] for i in support],
            "types": [
                {"type": name, "n": len(group), "fail_rate": group["y"].mean(),
                 "median_score": group["probability"].median(),
                 "tp": int((group["y"].eq(1) & group["prediction"].eq(1)).sum()),
                 "fn": int((group["y"].eq(1) & group["prediction"].eq(0)).sum()),
                 "fp": int((group["y"].eq(0) & group["prediction"].eq(1)).sum())}
                for name, group in sorted(frame.groupby("inspection_type"), key=lambda v: -len(v[1]))[:8]
            ],
        }
    return summary


def explain(frame, train_all, code, config, annual, output):
    # Explanation uses the unchanged 2025 model, only on its out-of-time data.
    start, end = "2025-01-01", "2026-01-01"
    source = frame.loc[frame["date"].lt(start)]
    targets = frame.loc[frame["date"].ge(start) & frame["y"].notna()]
    training = train_all.loc[train_all["date"].lt(start)]
    val = inputs(source, targets)
    fitted = fit(config, training, start)
    model, encoder, category = fitted
    x = encode(val, config.features, category, encoder)
    frozen = annual["2025"][code]
    threshold = frozen["threshold"]
    original = model.predict_proba(x)[:, 1]
    assert np.allclose(original, frozen["probability"], rtol=0, atol=1e-12)
    baseline = metrics(frozen, threshold)["macro_f1"]
    rng = np.random.default_rng(SEED)
    groups = {name: tuple(key for key in keys if key in x) for name, keys in ABLATIONS.items()}
    groups.update({f"field:{key}": (key,) for key in x})
    decrements = {}
    for name, cols in groups.items():
        if not cols:
            continue
        delta = []
        for _ in range(5):
            permutation = rng.permutation(len(x))
            changed = x.copy()
            changed[list(cols)] = x[list(cols)].to_numpy()[permutation]
            delta.append(baseline - metrics(frozen.assign(probability=model.predict_proba(changed)[:, 1]),
                                            threshold)["macro_f1"])
        decrements[name] = {"mean": np.mean(delta), "std": np.std(delta), "columns": cols}
    index = np.sort(rng.choice(len(x), min(900, len(x)), replace=False))
    contribution = model.booster_.predict(x.iloc[index], pred_contrib=True, num_threads=2)
    raw = model.predict(x.iloc[index], raw_score=True)
    assert np.allclose(contribution.sum(axis=1), raw, rtol=0, atol=1e-10)
    importance = dict(sorted(zip(x.columns, np.abs(contribution[:, :-1]).mean(axis=0)), key=lambda kv: -kv[1]))
    leading = list(importance)[:8]
    points = {key: {"value": x.iloc[index][key].replace({np.nan: None}).tolist(),
                    "shap": contribution[:, x.columns.get_loc(key)].tolist()} for key in leading}
    for key in ("smoothed_rate", "days_since_visit", "previous_result", "Inspection Type", "year_smoothed_rate"):
        if key in x and key not in points:
            points[key] = {"value": x.iloc[index][key].replace({np.nan: None}).tolist(),
                           "shap": contribution[:, x.columns.get_loc(key)].tolist()}
    cases = []
    for kind, mask in (("false_positive", frozen["y"].eq(0) & frozen["prediction"].eq(1)),
                       ("false_negative", frozen["y"].eq(1) & frozen["prediction"].eq(0) & frozen["reinspection"])):
        eligible = np.flatnonzero(mask.to_numpy())
        if not eligible.size:
            continue
        order = original[eligible].argsort()
        at = eligible[order[-1] if kind == "false_positive" else order[0]]
        shap = model.booster_.predict(x.iloc[[at]], pred_contrib=True, num_threads=2)[0]
        record = frozen.iloc[at]
        terms = sorted(zip(x.columns, shap[:-1]), key=lambda item: -abs(item[1]))[:5]
        cases.append({"kind": kind, "inspection_id": str(record["inspection_id"]),
                      "score": original[at], "threshold": threshold.iloc[at], "contributions": dict(terms),
                      "inspection_type": record["inspection_type"], "prior_visits": int(record["visits"]),
                      "previous_result": val.iloc[at]["previous_result"]})
    with gzip.open(output / "shap_points.json.gz", "wt", encoding="utf-8") as file:
        json.dump(points, file, ensure_ascii=False, allow_nan=False)
    return {"model": code, "period": "2025", "permutation": decrements, "tree_shap": importance,
            "shap_sample": len(index), "cases": cases}


def summarize_attributions(points, features):
    """Build public plotting bins with at least five attributions per bin."""
    bins = {}
    for name in list(features)[:8]:
        counts, edges = np.histogram(points[name]["shap"], bins=np.arange(-5, 5.1, .20))
        centers = (edges[1:] + edges[:-1]) / 2
        bins[name] = [[round(float(x), 3), int(n)] for x, n in zip(centers, counts) if n >= 5]
    rate = points["smoothed_rate"]
    x = np.asarray(rate["value"], dtype=float)
    y = np.asarray(rate["shap"], dtype=float)
    dependence = []
    for lower in np.arange(0, 1, .1):
        group = y[(x >= lower) & (x < lower + .1)]
        if len(group) >= 10:
            dependence.append([round(float(lower + .05), 2), len(group),
                               *np.round(np.quantile(group, [.25, .5, .75]), 4).tolist()])
    return {"attribution_bins": bins, "dependence_bins": dependence}


def write_json(path, payload):
    path.write_text(json.dumps(payload, default=np.generic.item, allow_nan=False,
                               separators=(",", ":"), ensure_ascii=False) + "\n")


def run(output):
    (output / "selected").mkdir(parents=True, exist_ok=True)
    frame = normalize_identity(read_snapshot(extra_columns=["Address"], end="2026-01-01"))
    targets = frame.dropna(subset=["y"])
    training = inputs(frame, targets)
    identity = base_features(frame, targets, identity="address_license")
    tuned, trials = tune(frame, training)
    print(f"Earlier-data tuning finished: {len(trials)} trials", flush=True)
    config = CONFIGS | tuned | {
        "M4_P": CONFIGS["M4"], "F123_P": CONFIGS["F123"],
    }
    for key, drop in ABLATIONS.items():
        config[f"drop_{key}"] = Config(tuple(feature for feature in ENHANCED if feature not in drop))
    years = [(str(y), f"{y}-01-01", f"{y+1}-01-01") for y in range(2022, 2026)]
    previous = {code: {} for code in config}
    annual, annual_oof = analyze_windows(frame, training, identity, config, years, previous, annual=True)
    save_oof(annual_oof, output / "final_annual_oof.csv.gz")
    annual = [row for row in annual if row["fold"] != "2022"]
    annual_oof.pop("2022")
    archive = json.loads(gzip.decompress(Path("lab8_results.json.gz").read_bytes()))
    old = {(row["code"],row["fold"]):row for row in archive["folds"]}
    for row in annual:
        key = row["model"],row["fold"]
        if key[0] in ("M4", "M12", "M9", "B1", "M8"):
            assert abs(old[key]["subgroups"]["all"]["macro_f1"] - row["groups"]["all"]["macro_f1"]) < 1e-12, key
    yearly_ranking = ranking(annual)
    extra = next(code for code in yearly_ranking if code.startswith(("F", "HP", "T")) or code == "M4_P")
    # M8 is fit for the blend, with its standalone result available for audit.
    short_ids = list(dict.fromkeys(["M4", "M8", "M12", "B1", "M9", extra, "F123", "M4_P", "F123_P"]))
    short_configs = {key: value for key, value in config.items() if key in short_ids}
    for code in short_ids[:]:
        if code.endswith("_P") and code[:-2] not in short_configs:
            raise ValueError("Process threshold requires its parent")
    calendar = []
    for y in range(2023, 2026):
        for md in ("02-01", "06-01", "10-31"):
            start = f"{y}-{md}"
            end = str((pd.Timestamp(start) + pd.Timedelta(days=28)).date())
            calendar.append((start, start, end))
    short, short_oof = analyze_windows(frame, training, identity, short_configs, calendar,
                                      previous, annual=False)
    save_oof(short_oof, output / "final_28day_oof.csv.gz")
    candidates = list(dict.fromkeys(["M4", "M12", "B1", extra, "F123"]))
    yearly_boot = bootstrap(annual_oof, candidates, "annual", output)
    short_boot = bootstrap(short_oof, candidates, "28day", output)
    short_ranking = ranking(short)
    decision_rows = {v["model"]: v for v in short_boot["models"]}
    # Pre-set rule: a candidate displaces M4 only with a positive interval, material
    # point gain and no material deterioration of its worst short window.
    credible = [
        code for code in candidates[1:]
        if config[code].algorithm == "LightGBM" and code != "M12"
        and decision_rows[code]["delta"] >= ENGINEERING_MARGIN
        and decision_rows[code]["delta_ci"][0] > 0
        and short_ranking[code]["worst"] >= short_ranking["M4"]["worst"] - ENGINEERING_MARGIN
    ]
    winner = max(credible, key=lambda code: short_ranking[code]["mean"], default="M4")
    parent = winner.removesuffix("_P")
    past = pd.concat(list(previous[parent].values()))
    threshold = process_thresholds(past) if winner.endswith("_P") else select_threshold(past)
    lock = {"model": winner, "fit_model": parent, "configuration": config[parent].payload(),
            "threshold": threshold, "calibration_years": [2022, 2023, 2024, 2025],
            "margin": ENGINEERING_MARGIN, "holdout_start": HOLDOUT_START,
            "holdout_end_inclusive": "2026-10-09", "seed": SEED,
            "selection_rule": "Require +0.002 on the nine windows, a positive paired 95% lower bound, and no >0.002 worst-window loss; retain M4 if no eligible single model passes."}
    write_json(output / "final_model.json", lock)
    print(f"Frozen before holdout: {winner}, threshold {threshold}", flush=True)

    holdout_frame = normalize_identity(read_snapshot(extra_columns=["Address"], end=HOLDOUT_END))
    holdout_source = holdout_frame.loc[holdout_frame["date"].lt(HOLDOUT_START)]
    holdout_targets = holdout_frame.loc[holdout_frame["date"].ge(HOLDOUT_START) & holdout_frame["y"].notna()]
    holdout_train = inputs(holdout_source, holdout_source.dropna(subset=["y"]))
    holdout_val = inputs(holdout_source, holdout_targets)
    timer = perf_counter()
    model_config = config[parent]
    p = score_fit(fit(model_config, holdout_train, HOLDOUT_START), model_config, holdout_val)
    out = collect_row(metadata(holdout_val), p, threshold)
    holdout = evaluation_row(winner, out, "2026_holdout", HOLDOUT_START, HOLDOUT_END, perf_counter()-timer,
                             n_train=len(holdout_train),
                             caveat="Excluded from modeling selection; aggregate 2026 evidence had appeared in the earlier EDA.")
    save_oof({"2026_holdout": {winner: out}}, output / "final_holdout_oof.csv.gz")
    explanation = explain(frame, training, "F123", config["F123"], annual_oof, output)
    if parent != "F123":
        explanation["selected_model"] = explain(frame, training, parent, model_config, annual_oof, output / "selected")
    report = {"protocol": "final-temporal-window-v1", "seed": SEED,
              "annual": annual, "28day": short, "annual_ranking": yearly_ranking, "28day_ranking": short_ranking,
              "28day_windows": calendar, "annual_shortlist_addition": extra, "threshold_diagnostics": diagnostics(annual_oof),
              "bootstrap_annual": yearly_boot, "bootstrap_28day": short_boot, "tuning": trials,
              "reinspection_sensitivity": reinspection_sensitivity(
                  pd.concat([row for year, row in previous["M4"].items() if year < 2025]),
                  annual_oof["2025"]["M4"]),
              "model_configs": {key: value.payload() for key, value in config.items()},
              "explanation": explanation, "lock": lock, "holdout": holdout}
    write_json(output / "final_evidence.json", report)
    print(f"Holdout Macro-F1: {holdout['groups']['all']['macro_f1']:.4f}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("final_run"))
    args = parser.parse_args()
    (args.output / "selected").mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=2):
        run(args.output)


if __name__ == "__main__":
    main()
