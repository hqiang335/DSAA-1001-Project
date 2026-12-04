"""Inspection history available strictly before the prediction day and batch cutoff."""
import numpy as np
import pandas as pd

from experiment_plan import BASE_CATEGORICAL, BASE_NUMERIC
from temporal_modeling import add_history

RECENT = [f"last{k}_{stat}" for k in (3, 5) for stat in ("support", "fails", "rate")]
RECENT += ["year_visits", "year_judged", "year_fails", "year_smoothed_rate"]
TRANSITION_CATS = ["previous_type", "type_transition"]
TRANSITION = ["days_since_reinspection", "days_since_routine_fail", "fail_to_reinspection_days"]
PROCESS_RECENT = [f"year_{group}_{stat}" for group in ("routine", "reinspection")
                  for stat in ("visits", "judged", "fail_rate")]
TAUS = (180, 365, 730)
RECHECK_RE = r"\bre[\s-]*inspection\b"
RECHECK_HISTORY = ["year_reinspection_fails", "reinspection_failure_streak",
                   "days_since_failed_reinspection"]


def normalize_identity(frame):
    result = frame.copy()
    result["reinspection"] = result["Inspection Type"].str.contains(RECHECK_RE)
    if "Address" in result:
        address = (result["Address"].str.lower().str.replace(r"[^a-z0-9 ]", " ", regex=True)
                   .str.replace(r"\s+", " ", regex=True).str.strip().replace("", pd.NA))
        result["address_license"] = result["license"].astype("string") + "|" + address
    return result


def day_number(dates):
    return dates.to_numpy(dtype="datetime64[D]").astype("int64")


def interval_count(cumulative, lo, hi):
    return cumulative[hi] - cumulative[lo]


def recent_history(source, targets, *, recheck_history=False):
    """Pool same-day results and use a proportional boundary day for last-K counts."""
    fields = RECENT + TRANSITION + PROCESS_RECENT + [f"decay_rate_{t}" for t in TAUS]
    if recheck_history:
        fields += RECHECK_HISTORY
    values = np.full((len(targets), len(fields)), np.nan)
    previous = np.full(len(targets), "no_history", dtype=object)
    field = {name: j for j, name in enumerate(fields)}
    known = source.loc[source["license"].notna()].assign(
        visits=1, judged=lambda d: d["y"].notna().astype(int),
        fails=lambda d: d["y"].eq(1).astype(int),
    )
    for name, recheck in (("routine", False), ("reinspection", True)):
        for key in ("visits", "judged", "fails"):
            known[f"{name}_{key}"] = known[key].where(known["reinspection"].eq(recheck), 0)
    numeric = ["visits", "judged", "fails"] + [
        f"{name}_{key}" for name in ("routine", "reinspection") for key in ("visits", "judged", "fails")
    ]
    days = known.groupby(["license", "date"], sort=True)
    daily = days[numeric].sum()
    distinct = days["Inspection Type"].nunique()
    daily["type"] = days["Inspection Type"].first().where(distinct.eq(1), "mixed")
    groups = daily.groupby(level="license", sort=False).indices
    dates_all = day_number(daily.index.get_level_values("date"))
    counts_all = daily[numeric].to_numpy(dtype=float)
    types_all = daily["type"].to_numpy()
    lookup = targets.groupby("license", sort=False).indices
    target_dates = day_number(targets["date"])
    # M4's per-row smoothing prior uses only past, permitted labels.
    prior = ((targets["smoothed_rate"] * (targets["judged"] + 5) - targets["fails"]) / 5).to_numpy(dtype=float)
    for key, rows in lookup.items():
        if key not in groups:
            continue
        idx = groups[key]
        dates = dates_all[idx]
        n = counts_all[idx]
        current = target_dates[rows]
        hi = np.searchsorted(dates, current, side="left")
        lo = np.searchsorted(dates, current - 365, side="left")
        sums = np.vstack([np.zeros(n.shape[1]), n.cumsum(axis=0)])
        totals = interval_count(sums, lo, hi)
        for stat, data in zip(("visits", "judged", "fails"), totals.T[:3]):
            values[rows, field[f"year_{stat}"]] = data
        bg = prior[rows]
        values[rows, field["year_smoothed_rate"]] = (totals[:, 2] + 5 * bg) / (totals[:, 1] + 5)
        for k in (3, 5):
            cutoff = np.maximum(sums[hi, 1] - k, 0)
            first = np.searchsorted(sums[:, 1], cutoff, side="right") - 1
            safe = np.minimum(first, len(n) - 1)
            share = np.divide(cutoff - sums[first, 1], n[safe, 1],
                              out=np.zeros(len(rows)), where=n[safe, 1] > 0)
            support = sums[hi, 1] - cutoff
            fail = sums[hi, 2] - sums[first, 2] - share * n[safe, 2]
            values[rows, field[f"last{k}_support"]] = support
            values[rows, field[f"last{k}_fails"]] = fail
            values[rows, field[f"last{k}_rate"]] = (fail + 2 * bg) / (support + 2)
        seen = hi > 0
        previous[rows[seen]] = types_all[idx][hi[seen] - 1]
        for name, condition in (("days_since_reinspection", n[:, 6] > 0),
                                 ("days_since_routine_fail", n[:, 5] > 0)):
            selected = dates[condition]
            at = np.searchsorted(selected, current, side="left") - 1
            available = at >= 0
            values[rows[available], field[name]] = current[available] - selected[at[available]]
        for name, start in (("routine", 3), ("reinspection", 6)):
            values[rows, field[f"year_{name}_visits"]] = totals[:, start]
            values[rows, field[f"year_{name}_judged"]] = totals[:, start + 1]
            values[rows, field[f"year_{name}_fail_rate"]] = (
                (totals[:, start + 2] + 5 * bg) / (totals[:, start + 1] + 5)
            )
        if recheck_history:
            values[rows, field["year_reinspection_fails"]] = totals[:, 8]
            judged = n[:, 7] > 0
            judged_dates = dates[judged]
            failed = n[judged, 7] == n[judged, 8]
            positions = np.arange(len(judged_dates))
            last_break = np.maximum.accumulate(np.where(failed, -1, positions))
            streak = np.r_[0, positions - last_break]
            at = np.searchsorted(judged_dates, current, side="left")
            values[rows, field["reinspection_failure_streak"]] = streak[at]
            failed_dates = dates[n[:, 8] > 0]
            last_fail = np.searchsorted(failed_dates, current, side="left") - 1
            has_fail = last_fail >= 0
            values[rows[has_fail], field["days_since_failed_reinspection"]] = (
                current[has_fail] - failed_dates[last_fail[has_fail]])
        for tau in TAUS:
            weights = np.exp((dates - dates[-1]) / tau)
            weighted = np.vstack([np.zeros(2), (n[:, 1:3] * weights[:, None]).cumsum(axis=0)])
            support, fail = (weighted[hi] * np.exp((dates[-1] - current) / tau)[:, None]).T
            values[rows, field[f"decay_rate_{tau}"]] = (fail + 2 * bg) / (support + 2)

    extra = pd.DataFrame(values, index=targets.index, columns=fields)
    no_history = targets["has_history"].eq(0)
    counts = [name for name in fields if name.endswith(("_visits", "_judged", "_support", "_fails"))]
    extra.loc[no_history, counts] = 0
    if recheck_history:
        extra.loc[no_history, "reinspection_failure_streak"] = 0
    extra["previous_type"] = previous
    extra["type_transition"] = extra["previous_type"] + " | " + targets["Inspection Type"]
    extra["fail_to_reinspection_days"] = targets["days_since_visit"].where(
        targets["previous_result"].eq("fail") & targets["reinspection"], np.nan
    )
    return pd.concat([targets, extra], axis=1)


def base_features(source, targets, *, identity="license"):
    if identity != "license":
        source = source.assign(license=source[identity])
        targets = targets.assign(license=targets[identity])
    result = add_history(source, targets)
    result["raw_rate"] = result["fails"].div(result["judged"].replace(0, np.nan)).astype(float)
    return result


def inputs(source, targets, *, extended=True, recheck_history=False):
    base = base_features(source, targets)
    return recent_history(source, base, recheck_history=recheck_history) if extended else base
