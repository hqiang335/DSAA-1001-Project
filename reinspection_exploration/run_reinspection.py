"""Explore reinspection ranking on the existing development windows only."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from final_features import RECHECK_RE, base_features, normalize_identity
from final_optimization import MAIN, CATEGORICAL
from rolling_revision import Candidate, HOLDOUT_START, QUARTERS, SHORT_WINDOWS, predict
from temporal_modeling import read_snapshot

DEV_END = "2025-01-01"
BUDGET = 0.10
ANCHOR_LIMIT = 90
BASELINE = "full_history"
DENSE_STARTS = pd.date_range(DEV_END, HOLDOUT_START, freq="28D")
DENSE_SHORT = tuple(zip(DENSE_STARTS[:-1].strftime("%Y-%m-%d"), DENSE_STARTS[1:].strftime("%Y-%m-%d")))
DENSE_VARIANTS = ("specialist_lr", "episode_lr")
KEYS = ["license", "family"]
EPISODE = (
    "prior_family_visit_age", "prior_family_ended", "episode_age", "episode_from_fail",
    "episode_from_conditional", "episode_recheck_count", "episode_last_recheck_fail",
    "episode_last_recheck_conditional", "episode_recheck_gap", "family_recheck_rate",
    "family_conditional_rate",
)
HEADERS = re.compile(r"(?:^|\s*\|\s*)(\d{1,3})\.\s+([^|]*?)(?=\s*\||$)", re.I)
TOPICS = {
    "pests": re.compile(r"rodent|insect|vermin|pest", re.I),
    "temperature": re.compile(r"temperature|hot holding|cold holding|time.as.a.public.health", re.I),
    "sanitation": re.compile(r"sanitiz|hand.?wash|sewage|backflow|potable", re.I),
    "food_handling": re.compile(r"food.contact|cross.contamin|food.protect|food.source", re.I),
}
TEXT_BASE = ("code_count", "pests", "temperature", "sanitation", "food_handling")
TEXT_FIELDS = tuple(f"{group}_{field}" for group in ("anchor", "previous_recheck")
                    for field in TEXT_BASE)


@dataclass(frozen=True)
class Variant:
    features: tuple
    learner: str
    lag: int = 0
    train_years: int | None = None


VARIANTS = {
    "specialist_lr": Variant(MAIN, "logistic"),
    "specialist_tree": Variant(MAIN, "tree"),
    "episode_lr": Variant(MAIN + EPISODE, "logistic"),
    "episode_tree": Variant(MAIN + EPISODE, "tree"),
    "episode_recent_tree": Variant(MAIN + EPISODE, "tree", train_years=4),
    "text7_lr": Variant(MAIN + EPISODE + TEXT_FIELDS, "logistic", 7),
    "text7_tree": Variant(MAIN + EPISODE + TEXT_FIELDS, "tree", 7),
    "text30_lr": Variant(MAIN + EPISODE + TEXT_FIELDS, "logistic", 30),
    "text30_tree": Variant(MAIN + EPISODE + TEXT_FIELDS, "tree", 30),
}


def parse_violations(value):
    if pd.isna(value):
        return (np.nan,) * len(TEXT_BASE)
    titles = {code: re.split(r"\s*-\s*comments\s*:", text, maxsplit=1, flags=re.I)[0]
              for code, text in HEADERS.findall(str(value))}
    if not titles:
        return (np.nan,) * len(TEXT_BASE)
    return (len(titles), *(int(any(rx.search(title) for title in titles.values()))
                           for rx in TOPICS.values()))


def snapshot():
    frame = normalize_identity(read_snapshot(extra_columns=["Violations"], end=HOLDOUT_START))
    frame["family"] = frame["Inspection Type"].str.replace(RECHECK_RE, "", regex=True).str.strip()
    frame["fail"] = frame["y"].eq(1).astype(int)
    frame["conditional"] = frame["Results"].str.strip().str.casefold().eq("pass w/ conditions").astype(int)
    frame["judged"] = frame["y"].notna().astype(int)
    values = pd.DataFrame.from_records(frame.pop("Violations").map(parse_violations),
                                       index=frame.index, columns=TEXT_BASE).astype(float)
    return frame.join(values)


def asof(target, history, date_col, fields):
    known = target.loc[target["license"].notna(), [*KEYS, "date"]].sort_values("date")
    left = known.reset_index(names="target_row")
    available = history[[*KEYS, date_col, *fields]].sort_values(date_col)
    return pd.merge_asof(left, available, left_on="date", right_on=date_col, by=KEYS,
                         allow_exact_matches=False).set_index("target_row").reindex(target.index)


def episode_features(source, targets, *, cutoff=None):
    valid = source.loc[source["license"].notna()]
    check = valid.loc[valid["reinspection"]]
    initial = valid.loc[~valid["reinspection"]]
    aggs = {"rows": ("date", "size"), "fail": ("fail", "max"),
            "conditional": ("conditional", "max"), "judged": ("judged", "sum")}
    aggs.update({key: (key, "first") for key in TEXT_BASE})
    first = initial.groupby([*KEYS, "date"], as_index=False).agg(**aggs)
    checks = check.groupby([*KEYS, "date"], as_index=False).agg(**aggs)
    # Mixed or duplicated license-family-days do not certify a visit or violation source.
    for table in (first, checks):
        table.loc[table["rows"].ne(1), list(TEXT_BASE)] = np.nan
    checks = checks.sort_values("date")
    checks["past_rows"] = checks.groupby(KEYS, sort=False)["rows"].cumsum()
    first["anchor_recheck_count"] = asof(first, checks.rename(columns={"date": "check_day"}),
                                         "check_day", ["past_rows"])["past_rows"].fillna(0)
    same_day = checks.set_index([*KEYS, "date"])["rows"]
    first["anchor_recheck_count"] += same_day.reindex(
        pd.MultiIndex.from_frame(first[[*KEYS, "date"]])).fillna(0).to_numpy()
    anchor = asof(targets, first.rename(columns={"date": "anchor_day"}), "anchor_day",
                  ["rows", "fail", "conditional", "judged", "anchor_recheck_count", *TEXT_BASE])
    prior = asof(targets, checks.rename(columns={"date": "check_day"}), "check_day",
                 ["rows", "fail", "conditional", "judged", *TEXT_BASE])
    # Cumulative rates use daily sums, including multiple recorded visits on a day.
    daily = (check.groupby([*KEYS, "date"], as_index=False)[["judged", "fail", "conditional"]]
             .sum().sort_values("date"))
    daily[["judged", "fail", "conditional"]] = daily.groupby(KEYS)[["judged", "fail", "conditional"]].cumsum()
    rates = asof(targets, daily.rename(columns={"date": "check_day"}), "check_day",
                 ["judged", "fail", "conditional"])[["judged", "fail", "conditional"]].fillna(0)
    counts = asof(targets, checks.rename(columns={"date": "check_day"}), "check_day",
                  ["past_rows"])["past_rows"].fillna(0)
    anchor_age = (targets["date"] - anchor["anchor_day"]).dt.days
    prior_age = (targets["date"] - prior["check_day"]).dt.days
    single = anchor["rows"].eq(1).fillna(False)
    open_episode = single & (anchor["fail"].eq(1) | anchor["conditional"].eq(1)).fillna(False)
    open_episode &= anchor_age.between(1, ANCHOR_LIMIT).fillna(False)
    in_episode = open_episode & prior["check_day"].gt(anchor["anchor_day"])
    clean_pass = checks.loc[checks["rows"].eq(1) & checks["judged"].eq(1)
                            & checks["fail"].eq(0) & checks["conditional"].eq(0)]
    passed_at = asof(targets, clean_pass.rename(columns={"date": "pass_day"}), "pass_day", [])["pass_day"]
    passed = open_episode & passed_at.gt(anchor["anchor_day"])
    active = open_episode & ~passed
    prior_valid = active & in_episode & prior["rows"].eq(1).fillna(False)
    result = pd.DataFrame({
        "prior_family_visit_age": anchor_age,
        "prior_family_ended": passed.astype(int),
        "episode_age": anchor_age.where(active),
        "episode_from_fail": anchor["fail"].where(active),
        "episode_from_conditional": anchor["conditional"].where(active),
        "episode_recheck_count": (counts - anchor["anchor_recheck_count"]).where(active),
        "episode_last_recheck_fail": prior["fail"].where(prior_valid & prior["judged"].eq(1).fillna(False)),
        "episode_last_recheck_conditional": prior["conditional"].where(prior_valid & prior["judged"].eq(1).fillna(False)),
        "episode_recheck_gap": prior_age.where(prior_valid),
        "family_recheck_rate": (rates["fail"] + 2) / (rates["judged"] + 20),
        "family_conditional_rate": (rates["conditional"] + 4) / (rates["judged"] + 20),
    }, index=targets.index)
    # Freeze inferred text availability at the start of validation batches.
    available_at = targets["date"] if cutoff is None else targets["date"].clip(upper=pd.Timestamp(cutoff))
    text_anchor_age = (available_at - anchor["anchor_day"]).dt.days
    text_prior_age = (available_at - prior["check_day"]).dt.days
    for lag in (7, 30):
        for field in TEXT_BASE:
            result[f"anchor_{field}_{lag}"] = anchor[field].where(active & text_anchor_age.ge(lag))
            result[f"previous_recheck_{field}_{lag}"] = prior[field].where(prior_valid & text_prior_age.ge(lag))
    if not (anchor_age.dropna().gt(0).all() and prior_age.dropna().gt(0).all()):
        raise ValueError("Same-day or future history was used")
    return result


def enrich(source, targets, *, cutoff=None):
    return base_features(source, targets).join(episode_features(source, targets, cutoff=cutoff))


def risk_score(variant, train, valid, cutoff):
    if variant.train_years is not None:
        train = train.loc[train["date"].ge(pd.Timestamp(cutoff) - pd.DateOffset(years=variant.train_years))]
    features = list(variant.features)
    if variant.lag:
        rename = {field + f"_{variant.lag}": field for field in TEXT_FIELDS}
        # Rename only the lagged copy for this experiment, never the raw text.
        train = train.rename(columns=rename)
        valid = valid.rename(columns=rename)
    if variant.learner == "tree":
        params = {"n_estimators": 90, "learning_rate": .05, "num_leaves": 9, "max_depth": 4,
                  "min_child_samples": 90, "reg_lambda": 5., "n_jobs": 1}
        return predict(Candidate("specialist", "exploration", tuple(features), params=params), train, valid, cutoff)
    categorical = [field for field in features if field in CATEGORICAL]
    numeric = [field for field in features if field not in CATEGORICAL]
    encoder = ColumnTransformer([
        ("category", OneHotEncoder(min_frequency=30, handle_unknown="infrequent_if_exist"), categorical),
        ("numeric", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                  StandardScaler()), numeric),
    ])
    model = make_pipeline(encoder, LogisticRegression(C=.15, max_iter=500))
    model.fit(train[features], train["y"].astype(int))
    return model.predict_proba(valid[features])[:, 1]


def read_reference(path, reference_file):
    if path is None:
        return None
    use = ["inspection_id", "reinspection", "window", "candidate", "probability"]
    columns = pd.read_csv(path / reference_file, usecols=use, dtype={"inspection_id": "string"})
    selected = columns.loc[columns["reinspection"] & columns["candidate"].eq(BASELINE)]
    return {window: rows.set_index("inspection_id")["probability"]
            for window, rows in selected.groupby("window")}


def init_workers(frame, train, reference):
    global source_frame, training_features, cached_reference
    source_frame, training_features, cached_reference = frame, train, reference


def score_window(window, *, variants=None):
    start, end = window
    specs = VARIANTS if variants is None else {key: VARIANTS[key] for key in variants}
    source = source_frame.loc[source_frame["date"].lt(start)]
    train = training_features.loc[training_features["date"].lt(start)]
    targets = source_frame.loc[source_frame["date"].between(start, end, inclusive="left")
                               & source_frame["reinspection"] & source_frame["y"].notna()]
    with threadpool_limits(limits=1):
        valid = enrich(source, targets, cutoff=start)
        columns = [BASELINE, *specs]
        if cached_reference is None:
            regular = source.loc[source["y"].notna()]
            if regular.empty:
                raise ValueError("No baseline training inspections")
            reference_train = base_features(source, regular)
            base = predict(Candidate("baseline", "reference"), reference_train, valid, start)
        else:
            cached = cached_reference[start]
            if set(cached.index) != set(valid["Inspection ID"]):
                raise ValueError(f"Archived baseline IDs do not match {start}")
            base = cached.reindex(valid["Inspection ID"]).to_numpy()
        pred = pd.DataFrame({BASELINE: base}, index=valid.index)
        for key, variant in specs.items():
            pred[key] = risk_score(variant, train, valid, start)
        for key in specs:
            # Fixed equal-rank blend at a known batch budget, without label-driven weights.
            pred[f"blend_{key}"] = .5 * pred[BASELINE].rank(pct=True) + .5 * pred[key].rank(pct=True)
        pred["type_prior"] = valid["Inspection Type"].map(train.groupby("Inspection Type")["y"].agg(
            lambda y: (y.sum() + 20 * train["y"].mean()) / (len(y) + 20))).fillna(train["y"].mean())
        pred["inspection_id"] = valid["Inspection ID"]
        pred["cluster"] = valid["license"].astype("string").fillna("missing:" + valid["Inspection ID"])
        pred["y"] = valid["y"].astype(int)
        pred["window"] = start
        pred["date"] = valid["date"]
        pred["has_episode"] = valid["episode_age"].notna()
        for lag in (7, 30):
            pred[f"has_text_{lag}"] = valid[[f"anchor_code_count_{lag}", f"previous_recheck_code_count_{lag}"]].notna().any(axis=1)
        if pred[columns].isna().any().any() or pred["date"].max() >= pd.Timestamp(HOLDOUT_START):
            raise ValueError("Missing scores or non-development dates")
    print(f"{start}–{end} {len(pred)} reinspections, {pred['y'].sum()} Fail", flush=True)
    return pred


def score_keys():
    return [BASELINE, "type_prior", *VARIANTS, *(f"blend_{key}" for key in VARIANTS)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prior-oof", type=Path, help="Optional original OOF directory for exact frozen scores")
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--dense-only", action="store_true",
                        help="Run the fixed history-only rankers on consecutive 28-day batches")
    args = parser.parse_args()
    frame = snapshot()
    targets = frame.loc[frame["reinspection"] & frame["y"].notna()]
    training = enrich(frame, targets)
    args.output.mkdir(parents=True, exist_ok=True)
    regimes = (
        ("quarter", QUARTERS, "quarterly_oof.csv.gz"),
        ("short", tuple(window for window in SHORT_WINDOWS if window[0] >= DEV_END), "28day_oof.csv.gz"),
    )
    worker = score_window
    if args.dense_only:
        regimes = (("dense", DENSE_SHORT, None),)
        worker = partial(score_window, variants=DENSE_VARIANTS)
    for name, windows, file in regimes:
        reference = read_reference(args.prior_oof, file) if file else None
        if args.jobs == 1:
            init_workers(frame, training, reference)
            chunks = list(map(worker, windows))
        else:
            with ProcessPoolExecutor(max_workers=args.jobs, initializer=init_workers,
                                     initargs=(frame, training, reference)) as pool:
                chunks = list(pool.map(worker, windows))
        pred = pd.concat(chunks, ignore_index=True)
        pred.to_csv(args.output / f"{name}_scores.csv.gz", index=False)


if __name__ == "__main__":
    main()
