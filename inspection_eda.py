"""Compact, reproducible descriptive analysis of the frozen Chicago snapshot."""
import json
from zipfile import ZipFile

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, ListedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from final_features import RECHECK_RE

BLUE, ORANGE = "#3276A5", "#C76C30"
BINARY = {"FAIL": 1, "PASS": 0, "PASS W/ CONDITIONS": 0}
RISK_ORDER = ["RISK 1 (HIGH)", "RISK 2 (MEDIUM)", "RISK 3 (LOW)"]
BRANDS = {"SUBWAY": r"\bSUB\s*WAY\b", "WENDYS": r"\bWENDY.?S\b",
          "CHIPOTLE": r"\bCHIPOTLE\b", "POPEYES": r"\bPOPEYE.?S?\b",
          "POTBELLY": r"\bPOTBELLY\b", "DUNKIN": r"\bDUNKIN(?:\b|DONUTS)"}
MIXED_NAMES = (r"\b(?:BP|SHELL|CITGO|MOBIL|BASKIN|RANGER|SNAPPY|TCBY|JETBOX|JET BOX|"
               r"INDIAN SWAAD|GOLD COAST DOGS|MC\s*DONALDS|MR\.? SUB|M BURGER|BEECHERS|TOGO)\b")


def load_eda(root):
    directory = root / "data"
    info = json.loads((directory / "snapshot_metadata.json").read_text())
    with ZipFile(directory / "food_inspections_snapshot.zip") as archive:
        with archive.open(info["csv_file"]) as source:
            raw = pd.read_csv(source, dtype="string")
    df = raw.copy()
    for column in df:
        df[column] = df[column].str.strip().replace("", pd.NA)
    for column in ("Facility Type", "Risk", "Inspection Type", "Results", "City", "State",
                   "DBA Name", "AKA Name", "Address"):
        df[column] = df[column].str.upper().str.replace(r"\s+", " ", regex=True)
    df["Inspection Date"] = pd.to_datetime(df["Inspection Date"], format="%m/%d/%Y")
    df["Fail"] = df["Results"].map(BINARY)
    if (len(df) != info["row_count"] or
        df["Inspection Date"].max().date().isoformat() != info["actual_last_date"]):
        raise ValueError("The data-quality snapshot differs from its metadata")
    return df, raw.nunique(), info


def valid_license(df):
    license_number = pd.to_numeric(df["License #"], errors="coerce")
    return (license_number.gt(0) & license_number.mod(1).eq(0)).fillna(False)


def brand_hits(df):
    return pd.DataFrame({brand: df["DBA Name"].str.contains(pattern, na=False) |
                         df["AKA Name"].str.contains(pattern, na=False)
                         for brand, pattern in BRANDS.items()})


def quality_tables(df, original_counts):
    valid = valid_license(df)
    addresses = df.loc[valid].groupby("License #")["Address"].nunique()
    risk_missing = df["Risk"].isna()
    facility_missing = df["Facility Type"].isna()
    aka_missing = df["AKA Name"].isna()
    geo = df[["Latitude", "Longitude"]].apply(pd.to_numeric, errors="coerce")
    location = df["Location"].str.extract(r"\(([^,]+),\s*([^\)]+)\)").apply(pd.to_numeric, errors="coerce")
    comparable = geo.notna().all(axis=1) & location.notna().all(axis=1)
    disagreement = (geo["Latitude"] - location[0]).abs().gt(1e-6) | (geo["Longitude"] - location[1]).abs().gt(1e-6)
    missing_geo = df[["Latitude", "Longitude", "Location"]].isna().all(axis=1)
    risk_all = df["Risk"].eq("ALL").sum()
    subway = brand_hits(df)["SUBWAY"]
    quality = pd.DataFrame([
        ("Missing facility", facility_missing.sum(),
         f"{(facility_missing & df['Results'].isin(['OUT OF BUSINESS', 'NOT READY'])).sum():,} Out of Business or Not Ready; "
         f"{(facility_missing & df['Fail'].notna()).sum():,} in binary cohort."),
        ("Missing risk", risk_missing.sum(), f"{(risk_missing & facility_missing).sum():,} also lack facility; {risk_all:,} recorded ALL."),
        ("Missing AKA", aka_missing.sum(), f"DBA available in {df.loc[aka_missing, 'DBA Name'].notna().sum():,}."),
        ("Invalid license", (~valid).sum(), f"{addresses.gt(1).sum():,} of {len(addresses):,} valid licenses span multiple addresses."),
        ("Missing coordinates and location", missing_geo.sum(),
         f"{(comparable & ~disagreement).sum():,} comparable coordinate pairs agree."),
        ("Recorded state outside IL", (df["State"].notna() & df["State"].ne("IL")).sum(),
         "Address-level review is needed to interpret these records."),
        ("Missing violation text", df["Violations"].isna().sum(),
         f"{(df['Violations'].isna() & df['Fail'].eq(1)).sum():,} observed Fail records lack violation text."),
        ("Outside the binary cohort", df["Fail"].isna().sum(), "Retained as prior visits where identifiable."),
        ("SUBWAY name candidates", subway.sum(),
         f"{df.loc[subway, 'DBA Name'].nunique():,} DBA and {df.loc[subway, 'AKA Name'].nunique():,} AKA variants."),
    ], columns=["Issue", "Rows", "Evidence"]).set_index("Issue")
    normalized = pd.DataFrame({"Raw categories": original_counts, "Normalized": df.nunique()})
    return quality, normalized.loc[["Facility Type", "Inspection Type"]]


def context_figure(labelled):
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.6), layout="constrained", sharex=True)
    for ax, key in zip(axes.flat, ("Facility Type", "Inspection Type", "Risk")):
        rates = labelled.groupby(key, dropna=False)["Fail"].agg(n="size", rate="mean")
        subset = rates.reindex(RISK_ORDER) if key == "Risk" else rates.nlargest(8, "n")
        subset = subset.iloc[::-1]
        labels = subset.index.str.title().str.replace("'S", "'s", regex=False)
        bars = ax.barh(labels, subset["rate"], color=BLUE)
        ax.bar_label(bars, labels=[f"{r.rate:.1%} · {r.n:,}" for r in subset.itertuples()],
                     padding=3, fontsize=8)
        ax.axvline(labelled["Fail"].mean(), color="grey", linestyle="--", linewidth=1)
        ax.set(title=key.title(), xlim=(0, .52))
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.tick_params(labelsize=8, labelbottom=True)
    axes[1, 1].axis("off")
    axes[1, 1].text(.05, .75, "Dashed line = overall Fail rate\nBar labels include group size",
                    transform=axes[1, 1].transAxes, color="#404040")
    fig.supxlabel("Failed / labelled inspections")
    return fig


def entity_proxies(df):
    keys = ["License #", "Address", "DBA Name", "AKA Name"]
    placeholder = df[["DBA Name", "AKA Name"]].isin(["TBD", "UNKNOWN", "N/A", "NONE"]).any(axis=1)
    entities = df.loc[valid_license(df) & df[keys].notna().all(axis=1) & ~placeholder].copy()
    entities["entity_proxy"] = entities.groupby(keys).ngroup()
    return entities


def establishment_figure(entities):
    visits = entities.groupby("entity_proxy")["Inspection Date"].nunique()
    bands = pd.cut(visits, [0, 1, 2, 5, 10, 20, np.inf], labels=["1", "2", "3–5", "6–10", "11–20", "21+"])
    counts = bands.value_counts(sort=False)
    hits = brand_hits(entities)
    names = entities["DBA Name"] + " | " + entities["AKA Name"]
    brand = hits.idxmax(axis=1).where(hits.sum(axis=1).eq(1) & ~names.str.contains(MIXED_NAMES, na=False))
    rows = entities.assign(brand=brand).dropna(subset=["brand", "Fail"])
    branches = rows.groupby(["brand", "entity_proxy"])["Fail"].agg(n="size", fails="sum", rate="mean")
    branches = branches.loc[branches["n"].ge(15)].reset_index()
    brands = branches.groupby("brand").agg(n=("n", "sum"), fails=("fails", "sum"),
                                           equal=("rate", "mean"), entities=("rate", "size"))
    brands = brands.loc[brands["entities"].ge(8)].sort_values("n", ascending=False)

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
    bars = left.bar(counts.index.astype(str), counts, color=BLUE)
    left.bar_label(bars, fmt="%d", padding=2, fontsize=8)
    left.set(title="Repeated inspections", xlabel="Distinct dates per proxy", ylabel="Establishment proxies")
    left.margins(y=.16)
    for i, brand_name in enumerate(brands.index):
        group = branches.loc[branches["brand"].eq(brand_name), "rate"]
        right.scatter(group, i + np.linspace(-.14, .14, len(group)), color=BLUE, s=10, alpha=.48)
    right.scatter(brands["fails"] / brands["n"], range(len(brands)), marker="D", color=ORANGE,
                  s=27, label="Inspection-weighted mean")
    right.scatter(brands["equal"], range(len(brands)), facecolors="none", edgecolors="black",
                  s=40, label="Equal-proxy mean")
    right.set(title="Within-brand variation", xlabel="Failure rate per establishment proxy",
              yticks=range(len(brands)), yticklabels=brands.index, xlim=(-.02, .60))
    right.invert_yaxis()
    right.xaxis.set_major_formatter(PercentFormatter(1))
    right.legend(frameon=False, fontsize=7, loc="lower right")
    return fig


def temporal_figure(df):
    month = df["Inspection Date"].dt.to_period("M")
    index = pd.period_range(month.min(), month.max() - 1, freq="M")
    monthly = df.groupby(month)["Fail"].agg(total="size", labelled="count", rate="mean").reindex(index)
    fig, axes = plt.subplots(2, 1, figsize=(11, 4.8), layout="constrained", sharex=True)
    axes[0].plot(index.to_timestamp(), monthly["total"], color=BLUE)
    axes[1].plot(index.to_timestamp(), monthly["rate"], color=ORANGE)
    for ax in axes:
        ax.axvline(pd.Timestamp("2018-07-01"), color="grey", linestyle=":", label="July 2018 code change")
        ax.axvspan(pd.Timestamp("2020-01-01"), pd.Timestamp("2022-01-01"), color=ORANGE, alpha=.08)
        ax.grid(axis="y", alpha=.18)
    axes[0].set(ylabel="All inspections", title="Monthly volume and failure rate")
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].axhline(np.average(monthly["rate"], weights=monthly["labelled"]), color="grey",
                    linestyle="--", linewidth=1)
    axes[1].set(xlabel="Complete months through September 2026", ylabel="Failure rate", ylim=(0, .42))
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    return fig


def process_figure(entities):
    date = "Inspection Date"
    days = (entities.groupby(["entity_proxy", date]).agg(
        n=("Fail", "count"), failures=("Fail", "sum"), states=("Results", "nunique"), state=("Results", "first"))
        .reset_index().sort_values(["entity_proxy", date]))
    group = days.groupby("entity_proxy")
    days["prior_n"] = group["n"].cumsum() - days["n"]
    earlier_fail = group["failures"].cumsum() - days["failures"]
    days["prior_rate"] = earlier_fail / days["prior_n"].replace(0, np.nan)
    days["state"] = days["state"].where(days["states"].eq(1), "MIXED")
    days["previous"] = group["state"].shift().map({"FAIL": "Fail", "PASS": "non-Fail",
                                                    "PASS W/ CONDITIONS": "non-Fail"})
    days["gap"] = (days[date] - group[date].shift()).dt.days
    assert days["gap"].dropna().gt(0).all()
    rows = entities.loc[entities["Fail"].notna()].merge(days, on=["entity_proxy", date], validate="many_to_one")
    rows["process"] = (rows["Inspection Type"].str.lower().str.contains(RECHECK_RE, na=False)
                       .map({False: "Other", True: "Reinspection"}))
    rows.loc[rows["Inspection Type"].isna(), "process"] = "Unknown"
    rows["rate band"] = pd.cut(rows["prior_rate"], [-.001, 0, .2, .4, .6, 1],
                               labels=["0%", "≤20%", "≤40%", "≤60%", ">60%"])
    rates = rows.loc[rows["prior_n"].ge(5)].groupby("rate band", observed=False)["Fail"].agg(n="size", rate="mean")
    process = (rows.groupby(["previous", "process"])["Fail"].mean()
               .unstack().reindex(index=["Fail", "non-Fail"], columns=["Other", "Reinspection"]))
    rows["gap band"] = pd.cut(rows["gap"], [0, 7, 30, 90, 180, 365, np.inf],
                              labels=["1–7", "8–30", "31–90", "91–180", "181–365", "366+"])
    all_gaps = rows.groupby("gap band", observed=False)["Fail"].mean()
    other_gaps = rows.loc[rows["process"].eq("Other")].groupby("gap band", observed=False)["Fail"].mean()

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained", sharey=True)
    bars = axes[0].bar(rates.index.astype(str), rates["rate"], color=BLUE)
    axes[0].bar_label(bars, labels=[f"{v:.0%}" for v in rates["rate"]], padding=3, fontsize=8)
    process.plot.bar(ax=axes[1], color=[BLUE, ORANGE], rot=0)
    for bars in axes[1].containers:
        axes[1].bar_label(bars, labels=[f"{v:.0%}" for v in bars.datavalues], padding=3, fontsize=8)
    axes[1].legend(frameon=False, fontsize=8)
    axes[2].plot(all_gaps.index, all_gaps, "o--", color="grey", label="All")
    axes[2].plot(other_gaps.index, other_gaps, "o-", color=BLUE, label="Other inspections")
    axes[2].legend(frameon=False, fontsize=8)
    axes[0].set(title="Past failure rate", xlabel="At least five earlier labels", ylabel="Current failure rate", ylim=(0, .40))
    axes[1].set(title="Prior result × current process", xlabel="Previous observed result")
    axes[2].set(title="Time since last visit", xlabel="Days between observed dates")
    for ax in axes:
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.tick_params(axis="x", labelsize=8)
    return fig


def spatial_figure(entities):
    lat = pd.to_numeric(entities["Latitude"], errors="coerce")
    lon = pd.to_numeric(entities["Longitude"], errors="coerce")
    select = lat.between(41.6, 42.1) & lon.between(-88, -87.5)
    km_per_lon = 111.32 * np.cos(np.deg2rad(41.85))
    rows = entities.loc[select].assign(
        gx=np.floor((lon[select] + 88) * km_per_lon / 2).astype(int),
        gy=np.floor((lat[select] - 41.6) * 111.32 / 2).astype(int),
    )
    keys = ["gx", "gy"]
    coverage = rows.groupby(keys)["entity_proxy"].nunique()
    judged = rows.dropna(subset=["Fail"])
    support = judged.groupby(keys).agg(n=("Fail", "size"), entities=("entity_proxy", "nunique"),
                                       inspection_rate=("Fail", "mean"))
    support["proxy_rate"] = judged.groupby(keys + ["entity_proxy"])["Fail"].mean().groupby(level=[0, 1]).mean()
    shown = support.loc[support["n"].ge(100) & support["entities"].ge(30)]
    x = range(int(rows["gx"].max()) + 1)
    y = range(int(rows["gy"].max()) + 1)
    longitude = -88 + np.arange(len(x) + 1) * 2 / km_per_lon
    latitude = 41.6 + np.arange(len(y) + 1) * 2 / 111.32
    matrices = [series.unstack("gx").reindex(index=y, columns=x).to_numpy(dtype=float)
                for series in (coverage, shown["inspection_rate"], shown["proxy_rate"])]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained", sharex=True, sharey=True)
    coverage_map = np.ma.masked_invalid(matrices[0])
    image = axes[0].pcolormesh(longitude, latitude, coverage_map, cmap="Blues",
                               norm=LogNorm(vmin=1, vmax=np.nanmax(coverage_map)))
    fig.colorbar(image, ax=axes[0], fraction=.045, label="Proxies (log scale)")
    axes[0].set(title="Observed proxies", ylabel="Latitude")
    for ax, values, title in zip(axes[1:], matrices[1:], ("Inspection weighted", "Equal proxy weight")):
        ax.pcolormesh(longitude, latitude, coverage_map, cmap=ListedColormap(["#D9D9D9"]))
        image = ax.pcolormesh(longitude, latitude, np.ma.masked_invalid(values), cmap="YlOrRd", vmin=0, vmax=.4)
        ax.set_title(title)
    fig.colorbar(image, ax=axes[1:], fraction=.045, format=PercentFormatter(1), label="Failure rate")
    axes[1].legend(handles=[Patch(facecolor="#D9D9D9", label="Insufficient support")],
                   loc="lower left", fontsize=7, frameon=False)
    for ax in axes:
        ax.set(xlabel="Longitude", aspect=1 / np.cos(np.deg2rad(41.85)))
    return fig
