"""Demand-planning pipeline: load + clean -> describe -> discounts -> analyses -> backtest + forecast -> files.

    python main.py my_data.xlsx                     # -> output/
    python main.py my_data.xlsx --out some/folder   # -> that folder (the app does this for each upload)

All settings are in config.py. app.py only reads what this writes.
"""
import argparse
import itertools
import json
import os
import sys
import time
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

import config as C

KEYS = ["week", "region", "product"]
SERIES = ["region", "product"]


def section(title, df):
    print(f"\n=== {title}: {len(df)} ===")
    if len(df):
        print(df.to_string(index=False))


def is_holiday(weeks):
    """True for weeks in the holiday months (Nov-Dec)."""
    return pd.DatetimeIndex(weeks).month.isin(C.HOLIDAY_MONTHS)


# ============================================================ 1. load + clean

def week_format(values):
    """Text format of a Week column: the first of WEEK_FORMATS that parses every value. None for real dates."""
    v = pd.Series(values).dropna()
    if len(v) and all(isinstance(x, str) for x in v):
        for fmt in C.WEEK_FORMATS:
            if pd.to_datetime(v, format=fmt, errors="coerce").notna().all():
                return fmt
    return None


def parse_weeks(values):
    """Week column as datetimes (NaT where unparseable), reading text weeks in the column's own format."""
    fmt = week_format(values)
    return pd.to_datetime(values, format=fmt, errors="coerce") if fmt else pd.to_datetime(values, errors="coerce")


def split_series(name):
    """'North 1' -> ('North', '1'); the region may contain spaces, the product is the last word."""
    parts = str(name).rsplit(" ", 1)
    return parts if len(parts) == 2 else [parts[0], ""]


def read_sheets(src):
    """The two input sheets as DataFrames. src: path or file-like (.xls needs xlrd, .xlsx needs openpyxl)."""
    xl = pd.ExcelFile(src)
    missing = [name for name in C.SHEETS.values() if name not in xl.sheet_names]
    if missing:
        raise ValueError(f"Sheet(s) {missing} not found. The file has: {xl.sheet_names}")
    return pd.read_excel(xl, sheet_name=list(C.SHEETS.values()))


def validate(sheets):
    """[(check, passed, detail)] for the column layout both sheets need."""
    checks = []
    for name, df in sheets.items():
        checks.append((f"'{name}' has a Week column", "Week" in df.columns, ", ".join(map(str, df.columns[:3])) + " ..."))
        series = [c for c in df.columns if c != "Week"]
        bad = [c for c in series if not (split_series(c)[0] and split_series(c)[1].isdigit())]
        checks.append((f"'{name}' series columns look like 'Region Product'", not bad and bool(series),
                       f"{len(series)} series" + (f"; unexpected: {bad}" if bad else "")))
        text = [c for c in series if pd.to_numeric(df[c], errors="coerce").isna().sum() > df[c].isna().sum()]
        checks.append((f"'{name}' values are numbers or empty", not text,
                       f"non-numeric values in {text}" if text else "ok"))
        if "Week" in df.columns:
            weeks = parse_weeks(df["Week"])
            checks.append((f"'{name}' weeks are dates, unique and weekly", weeks.notna().all() and weeks.is_unique
                           and (weeks.sort_values().diff().dropna() == pd.Timedelta(weeks=1)).all(),
                           f"{len(weeks)} weeks, {weeks.min():%Y-%m-%d} .. {weeks.max():%Y-%m-%d}"))
    u, p = (sheets[name] for name in C.SHEETS.values())
    checks.append(("Both sheets have the same series and weeks",
                   set(u.columns) == set(p.columns) and len(u) == len(p), f"units {u.shape}, prices {p.shape}"))
    return checks


def _to_long(df, value_name):
    long = df.assign(Week=parse_weeks(df["Week"])).melt(id_vars="Week", var_name="series", value_name=value_name)
    long[["region", "product"]] = long["series"].map(split_series).tolist()
    long["product"] = long["product"].astype(int)
    long[value_name] = pd.to_numeric(long[value_name])
    return long.rename(columns={"Week": "week"}).drop(columns="series")


def load_merged(sheets):
    """Both sheets as one long table (week, region, product, units, price). Nothing is filled or dropped."""
    failed = [f"{check} ({detail})" for check, ok, detail in validate(sheets) if not ok]
    if failed:
        raise ValueError("Input file failed validation: " + "; ".join(failed))
    units = _to_long(sheets[C.SHEETS["units"]], "units")
    price = _to_long(sheets[C.SHEETS["price"]], "price")
    df = units.merge(price, on=KEYS, how="outer", validate="one_to_one", indicator=True)
    df["week"] = pd.to_datetime(df["week"])
    df = df.sort_values(SERIES + ["week"]).reset_index(drop=True)

    n_weeks, n_series = df["week"].nunique(), df.groupby(SERIES).ngroups
    print(f"Rows: {len(df)}; weeks: {n_weeks}; series: {n_series}")
    if len(df) != n_weeks * n_series:
        print("!! SHAPE MISMATCH: not every series has every week")
    section("Rows present in only one sheet", df.loc[df["_merge"] != "both", KEYS + ["_merge"]])
    df = df.drop(columns="_merge")
    section("Duplicate week/region/product rows", df[df.duplicated(KEYS, keep=False)])
    return df[KEYS + ["units", "price"]]


def forecast_start(df):
    """First week of the trailing block of weeks with no units and no price in any series (the forecast horizon).
    If the file has no such block, the forecast starts the week after the last week."""
    has_data = df.groupby("week")[["units", "price"]].apply(lambda g: g.notna().any().any())
    return has_data[has_data].index.max() + pd.Timedelta(weeks=1)


def version_break(weeks, prices):
    """First week of a new price regime ("v2") in one series, or None.

    Single changepoint on log price: the split that best separates the weeks into two flat price levels (least
    absolute deviation from each side's median), with at least VERSION_MIN_WEEKS on each side. Accepted only if the
    median price changes by VERSION_PRICE_RATIO or more AND the split removes at least VERSION_MIN_GAIN of the
    deviation. ponytail: one break per series; use binary segmentation if a series ever has several regimes.
    """
    split = _split(np.log(np.asarray(prices, float)), C.VERSION_MIN_WEEKS)
    if split is None:
        return None
    t, diff, gain = split
    ratio = np.exp(diff)
    if gain >= C.VERSION_MIN_GAIN and (ratio >= C.VERSION_PRICE_RATIO or ratio <= 1 / C.VERSION_PRICE_RATIO):
        return pd.Timestamp(np.asarray(weeks)[t])
    return None


def _split(x, n_min):
    """Single changepoint: (first index of the later part, later minus earlier median, share of the absolute
    deviation from the medians the split removes), with >= n_min points each side; None if x is too short."""
    x = np.asarray(x, float)
    if len(x) < 2 * n_min:
        return None

    def dev(v):
        return np.abs(v - np.median(v)).sum()

    cost, t = min((dev(x[:t]) + dev(x[t:]), t) for t in range(n_min, len(x) - n_min + 1))
    total = dev(x)
    return t, np.median(x[t:]) - np.median(x[:t]), (1 - cost / total) if total > 0 else 0.0


def clean(df):
    """Forecast period, launches, product versions (all found in the data) and missing prices on weeks with sales.
    Returns the tidy weekly table with its flags."""
    df = df.sort_values(SERIES + ["week"]).reset_index(drop=True)
    rows_before = df.groupby(SERIES).size().rename("rows_before")

    # 1. Forecast period: keep rows, blank values, exclude from analysis.
    df["is_forecast_period"] = df["week"] >= forecast_start(df)
    df.loc[df["is_forecast_period"], ["units", "price"]] = pd.NA

    # 2. Drop pre-launch weeks; flag zero weeks after launch.
    first_sale = df[df["units"] > 0].groupby(SERIES)["week"].min().rename("first_sale")
    df = df.join(first_sale, on=SERIES)
    df = df[df["week"] >= df["first_sale"]].drop(columns="first_sale").reset_index(drop=True)
    df["is_post_launch_gap"] = ~df["is_forecast_period"] & (df["units"] == 0)

    # 3. Product versions: a lasting price-regime break found in each series' observed prices.
    df["product_version"] = "v1"
    breaks = {}
    for key, s in df[~df["is_forecast_period"] & df["price"].notna()].groupby(SERIES):
        b = version_break(s["week"], s["price"])
        if b is not None:
            breaks[key] = b
            df.loc[(df["region"] == key[0]) & (df["product"] == key[1]) & (df["week"] >= b), "product_version"] = "v2"
    hist = df[~df["is_forecast_period"]]
    section("Version breaks found in the data (v2 = new price regime)",
            hist[hist.set_index(SERIES).index.isin(list(breaks))].groupby(["region", "product", "product_version"])
            .agg(weeks=("week", "size"), first_week=("week", "min"), last_week=("week", "max"),
                 median_price=("price", "median"), median_units=("units", "median")).round(2).reset_index())

    # 4. Fill missing prices on weeks with sales, from originally observed prices only:
    #    a) twin_region: same product and week, median price in the other region(s);
    #    b) similar_week: nearest-date week in the same series/version with units within +-SIMILAR_UNITS.
    need = ~df["is_forecast_period"] & df["price"].isna() & (df["units"] > 0)
    observed = df[df["price"].notna()]
    others = df.loc[need, KEYS].reset_index().merge(observed[KEYS + ["price"]], on=["week", "product"],
                                                    suffixes=("", "_other"))
    others = others[others["region"] != others["region_other"]]
    twin_price = others.groupby("index")["price"].median().reindex(df.index)

    def similar_week_price(row):
        pool = observed[(observed["region"] == row.region) & (observed["product"] == row["product"])
                        & (observed["product_version"] == row.product_version)
                        & observed["units"].between((1 - C.SIMILAR_UNITS) * row.units, (1 + C.SIMILAR_UNITS) * row.units)]
        if pool.empty:
            return float("nan")
        return pool.loc[(pool["week"] - row.week).abs().idxmin(), "price"]  # ties -> earlier week

    df["impute_method"] = pd.NA
    use_twin = need & twin_price.notna()
    df.loc[use_twin, ["price", "impute_method"]] = list(zip(twin_price[use_twin], ["twin_region"] * use_twin.sum()))
    rest = need & ~use_twin
    df.loc[rest, "price"] = df[rest].apply(similar_week_price, axis=1)
    df.loc[rest & df["price"].notna(), "impute_method"] = "similar_week"
    df["price_imputed"] = df["impute_method"].notna()
    section("Imputed prices", df.loc[need, ["week", "region", "product", "product_version", "units", "price",
                                            "impute_method"]].round(2))
    section("Could not fill (no other region and no similar-units week)",
            df.loc[need & df["price"].isna(), ["week", "region", "product", "product_version", "units"]])

    df["series"] = df["region"] + " " + df["product"].astype(str)
    summary = rows_before.to_frame().join(df.groupby(SERIES).size().rename("rows_after"))
    summary["dropped"] = summary["rows_before"] - summary["rows_after"]
    print("\n=== Rows per series ===\n" + summary.to_string())
    print(f"\nTotal rows: {rows_before.sum()} -> {len(df)}")
    for col in ["is_forecast_period", "is_post_launch_gap", "price_imputed"]:
        print(f"{col}: {int(df[col].sum())}")
    print("product_version:", df["product_version"].value_counts().to_dict())
    return df


# ============================================================ 2. describe the history

def quality_report(df):
    """Print gaps, zeros, launches, unit spikes, odd prices and a per-series summary of the merged data."""
    blank = df.groupby("week")[["units", "price"]].apply(lambda g: g.isna().all().all())
    blank_weeks = blank[blank].index
    print(f"\n=== Weeks entirely blank in both sheets: {len(blank_weeks)} ===")
    if len(blank_weeks):
        print(f"{blank_weeks.min().date()} .. {blank_weeks.max().date()}")
    active = df[~df["week"].isin(blank_weeks)]  # remaining checks ignore fully blank weeks

    section("Price missing (excluding fully blank weeks)", active.loc[active["price"].isna(), KEYS + ["units"]])
    section("Units missing (excluding fully blank weeks)", active.loc[active["units"].isna(), KEYS + ["price"]])
    section("Units == 0", active.loc[active["units"] == 0, KEYS + ["price"]])
    section("Units > 0 but no price", active.loc[(active["units"] > 0) & active["price"].isna(), KEYS + ["units"]])
    section("Price but no units (NaN or 0)",
            active.loc[active["price"].notna() & ~(active["units"] > 0), KEYS + ["units", "price"]])
    section("Negative units or non-positive price", df.loc[(df["units"] < 0) | (df["price"] <= 0), KEYS + ["units", "price"]])

    first_sale = df[df["units"] > 0].groupby(SERIES)["week"].min().rename("first_week_with_sales").reset_index()
    first_sale["weeks_after_start"] = (first_sale["first_week_with_sales"] - df["week"].min()).dt.days // 7
    section("First week with sales per series (weeks_after_start > 0 => later launch)", first_sale)

    g = df.groupby(SERIES)
    med_units = g["units"].transform(lambda s: s[s > 0].median())
    med_price = g["price"].transform("median")
    spikes = df[df["units"] > C.SPIKE_FACTOR * med_units].assign(series_median_units=med_units)
    section(f"Unit spikes (> {C.SPIKE_FACTOR}x series median non-zero units)",
            spikes[KEYS + ["units", "series_median_units"]])
    lo, hi = C.PRICE_BAND
    odd = df[(df["price"] < lo * med_price) | (df["price"] > hi * med_price)]
    section(f"Odd prices (outside {lo:.0%}-{hi:.0%} of series median)",
            odd.assign(series_median_price=med_price)[KEYS + ["units", "price", "series_median_price"]])

    print("\n=== Per-series summary ===")
    print(g.agg(units_missing=("units", lambda s: s.isna().sum()), units_zero=("units", lambda s: (s == 0).sum()),
                price_missing=("price", lambda s: s.isna().sum()), units_mean=("units", "mean"),
                units_max=("units", "max"), price_min=("price", "min"), price_median=("price", "median"),
                price_max=("price", "max")).round(2).to_string())


def series_profile(clean_df):
    """One row per series: volume, volatility, spikes, zero weeks and launch/withdrawal signs (history only)."""
    hist = clean_df[~clean_df["is_forecast_period"]]
    start = hist["week"].min()
    rows = []
    for (region, product), s in hist.groupby(SERIES):
        u = s.set_index("week")["units"]
        sold = u[u > 0]
        median = sold.median()
        rows.append(dict(series=f"{region} {product}", region=region, product=product, weeks=len(u),
                         total_units=u.sum(), mean_units=u.mean(), median_units=u.median(),
                         cv=u.std() / u.mean(), spike_weeks=int((u > C.SPIKE_FACTOR * median).sum()),
                         zero_weeks=int((u == 0).sum()), first_sale=sold.index.min(), last_sale=sold.index.max(),
                         launched_late=sold.index.min() > start,
                         recent_drop=u.iloc[-4:].mean() < 0.5 * median,  # possible withdrawal or stock-out
                         peak_week=u.idxmax(), versions=s["product_version"].nunique()))
    return pd.DataFrame(rows)


# ============================================================ 3. discounts

def reference_price(prices):
    """Regular price: median of weeks priced at >= DISCOUNT_THRESHOLD x the overall median."""
    p = prices.dropna()
    return p[p >= C.DISCOUNT_THRESHOLD * p.median()].median()


def price_baseline(clean_df):
    """Weekly history with a price: reference (regular) price, discount flag and baseline (expected) units.

    Reference price and baseline are per product version. Baseline = median units of the regular-price weeks within
    +-BASELINE_DAYS, excluding the week itself: what the week would have sold at the regular price.
    """
    keys = ["region", "product", "product_version"]
    df = clean_df[~clean_df["is_forecast_period"] & clean_df["price"].notna()].copy()
    df["reference_price"] = df.groupby(keys)["price"].transform(reference_price)
    # Imputed prices are estimates, so they never count as discount weeks.
    df["is_discount"] = (df["price"] < C.DISCOUNT_THRESHOLD * df["reference_price"]) & ~df["price_imputed"]
    regular = df[~df["is_discount"]]

    def baseline(row):
        pool = regular[(regular["region"] == row.region) & (regular["product"] == row["product"])
                       & (regular["product_version"] == row.product_version) & (regular["week"] != row.week)
                       & ((regular["week"] - row.week).abs().dt.days <= C.BASELINE_DAYS)]
        return pool["units"].median()

    df["baseline_units"] = df.apply(baseline, axis=1)
    df["discount_pct"] = (1 - df["price"] / df["reference_price"]).where(df["is_discount"], 0.0)
    return df


def discount_analysis(weekly):
    """(discount weeks, summary per series and band): uplift vs revenue break-even."""
    d = weekly[weekly["is_discount"]].copy()
    d["band"] = pd.cut(d["discount_pct"], C.DISCOUNT_BANDS, labels=C.DISCOUNT_BAND_LABELS)
    d["uplift"] = d["units"] / d["baseline_units"]
    d["break_even_uplift"] = d["reference_price"] / d["price"]
    d["revenue_actual"] = d["units"] * d["price"]
    d["revenue_baseline"] = d["baseline_units"] * d["reference_price"]
    d["revenue_change_pct"] = (d["revenue_actual"] / d["revenue_baseline"] - 1) * 100
    d["kept_revenue"] = d["revenue_actual"] >= d["revenue_baseline"]
    d["is_nov_dec"] = is_holiday(d["week"])

    counts = d.groupby("series").size().reindex(weekly["series"].unique(), fill_value=0)
    skipped = counts[counts < C.MIN_DISCOUNT_WEEKS]
    for s, n in skipped.items():
        print(f"Skipping {s}: only {n} discount week(s)")
    d = d[~d["series"].isin(skipped.index)]

    cols = ["week", "series", "region", "product", "product_version", "units", "price", "reference_price",
            "discount_pct", "band", "baseline_units", "uplift", "break_even_uplift", "revenue_actual",
            "revenue_baseline", "revenue_change_pct", "kept_revenue", "is_nov_dec"]
    weeks = d[cols].sort_values(["series", "week"])
    summary = (d.groupby(["series", "region", "product", "band"], observed=True)
               .agg(weeks=("week", "size"), avg_discount_pct=("discount_pct", "mean"),
                    avg_uplift=("uplift", "mean"), avg_break_even=("break_even_uplift", "mean"),
                    share_kept_revenue=("kept_revenue", "mean"), share_nov_dec=("is_nov_dec", "mean"))
               .reset_index())
    print("\n=== Discount summary per series and band ===")
    print(summary.drop(columns=["region", "product"]).round(2).to_string(index=False))
    return weeks, summary


# ============================================================ 4. base demand vs events, forecast + backtest

def add_events_and_base(clean_df, weekly):
    """Flag events and build the base series.

    is_promo  = the discount analysis' own discount flag (price < DISCOUNT_THRESHOLD x its reference price)
    is_holiday = week in HOLIDAY_MONTHS; is_event = is_promo or is_holiday; every other history week is a base week.
    base_units = units with event weeks set to missing and time-interpolated within each series and product
    version (edges take the nearest base week): the underlying regular-price, non-holiday demand.
    """
    df = clean_df.merge(weekly[KEYS + ["is_discount"]], on=KEYS, how="left")
    hist = ~df["is_forecast_period"]
    df["is_promo"] = hist & df.pop("is_discount").astype("boolean").fillna(False).astype(bool)
    df["is_holiday"] = is_holiday(df["week"])
    df["is_event"] = hist & (df["is_promo"] | df["is_holiday"])
    df["base_units"] = np.nan
    for _, g in df[hist].groupby(SERIES + ["product_version"]):
        s = g.set_index("week")["units"].where(~g["is_event"].to_numpy())
        if s.notna().any():
            df.loc[g.index, "base_units"] = s.interpolate(method="time", limit_direction="both").to_numpy()
    print(f"\nEvents: {int(df['is_event'].sum())} of {int(hist.sum())} history weeks "
          f"({int((df['is_promo'] & hist).sum())} promo, {int((df['is_holiday'] & hist).sum())} holiday); "
          "base_units interpolated over them")
    return df


def load_series(df, end=None):
    """{(region, product): {"data", "note", "latest_version_weeks"}}. data = weekly frame of the training history
    (units, base, price, imputed, holiday, event). end: only weeks up to this date (the version rule then applies
    to the data as it was)."""
    hist = df[~df["is_forecast_period"] & ((df["week"] <= end) if end is not None else True)]
    out = {}
    for (region, product), s in hist.sort_values("week").groupby(SERIES):
        note, version_weeks = "", None
        if s["product_version"].nunique() > 1:
            latest = s["product_version"].iloc[-1]
            v = s[s["product_version"] == latest]
            version_weeks = len(v)
            if len(v) >= C.MIN_VERSION_WEEKS:
                s, note = v, f"latest version {latest} only ({len(v)} weeks)"
            else:
                # ponytail: falls back to all history; define a "stable period" rule if this ever triggers
                note = f"FLAG: latest version {latest} has only {len(v)} weeks, using all history"
        data = pd.DataFrame({"units": s["units"].astype(float).to_numpy(),
                             "base": s["base_units"].astype(float).to_numpy(),
                             "price": s["price"].ffill().bfill().to_numpy(),  # gap weeks have no price
                             "imputed": s["price_imputed"].astype(bool).to_numpy(),
                             "holiday": s["is_holiday"].astype(bool).to_numpy(),
                             "event": s["is_event"].astype(bool).to_numpy()}, index=pd.DatetimeIndex(s["week"]))
        out[(region, product)] = {"data": data, "note": note, "latest_version_weeks": version_weeks}
    return out


def _level_weeks(data):
    """The base line's last LEVEL_WEEKS weeks (event weeks are interpolated base, not sales)."""
    return data["base"].dropna().iloc[-C.LEVEL_WEEKS:]


def recent_base(data):
    """Current level: median of the base line's last LEVEL_WEEKS weeks."""
    return _level_weeks(data).median()


def base_change(data):
    """Change of the base line over the last HORIZON weeks: LEVEL_WEEKS-week rolling median now vs HORIZON weeks ago."""
    roll = data["base"].rolling(C.LEVEL_WEEKS, min_periods=C.LEVEL_WEEKS).median().dropna()
    return roll.iloc[-1] / roll.iloc[-1 - C.HORIZON] - 1 if len(roll) > C.HORIZON else np.nan


def company_base_index(hist):
    """Company base seasonality index by calendar month: mean weekly total base_units in the month / mean weekly
    total over all weeks (1.0 = average week). hist: history rows, each series on its current product version."""
    w = hist.groupby("week")["base_units"].sum()
    return w.groupby(w.index.month).mean() / w.mean()


def season_factors(df, end=None):
    """Monthly seasonal factors for the seasonal method, from history up to end only (no peeking in backtests):
    1 + SEASONAL_SHRINK x (company base index - 1). A month with no data up to end gets 1.0."""
    h = df[~df["is_forecast_period"]]
    if end is not None:
        h = h[h["week"] <= end]
    h = h[h["product_version"] == h.groupby(SERIES)["product_version"].transform("last")]
    return 1 + C.SEASONAL_SHRINK * (company_base_index(h).reindex(range(1, 13)).fillna(1.0) - 1)


def weekly_factors(data, h, season):
    """Season factor per forecast week, normalised so the weeks the level is taken from average 1.0."""
    future = pd.date_range(data.index[-1] + pd.Timedelta(weeks=1), periods=h, freq="7D")
    return season.reindex(future.month).to_numpy() / season.reindex(_level_weeks(data).index.month).mean()


def future_price(price):
    """FUTURE_PRICE: "reference" = regular price (training data is already the latest version only),
    "last" = last observed price, or a number in EUR."""
    if C.FUTURE_PRICE == "reference":
        return reference_price(price)
    if C.FUTURE_PRICE == "last":
        return price.iloc[-1]
    return float(C.FUTURE_PRICE)


def forecast(method, data, h, season=None):
    """Regular-price, non-holiday h-week forecast from a training frame (see load_series), or None if the method
    can't run on it. naive / ses / holt_damped fit the base series; seasonal = current level x weekly season
    factor (season: monthly factors from season_factors, computed on the same training period); arimax fits the
    full units with log price and a holiday dummy, then forecasts at the regular price with the dummy at 0."""
    y = data["base"].to_numpy(float)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if method == "naive":
                f = np.repeat(y[-1], h)
            elif method == "ses":
                f = ExponentialSmoothing(y, initialization_method="estimated").fit().forecast(h)
            elif method == "holt_damped":
                f = ExponentialSmoothing(y, trend="add", damped_trend=True,
                                         initialization_method="estimated").fit().forecast(h)
            elif method == "seasonal":
                if season is None or _level_weeks(data).empty:
                    return None
                f = recent_base(data) * weekly_factors(data, h, season)
            elif method == "arimax":
                x = pd.DataFrame({"log_price": np.log(data["price"].to_numpy(float)),
                                  "holiday": data["holiday"].astype(float).to_numpy()})
                x = x.loc[:, x.nunique() > 1]  # a constant column is collinear with the intercept
                fx = pd.DataFrame({"log_price": np.log(future_price(data["price"])), "holiday": 0.0},
                                  index=range(h))[x.columns]
                res = SARIMAX(np.log1p(data["units"].to_numpy(float)), exog=x.to_numpy() if x.shape[1] else None,
                              order=C.ARIMAX_ORDER, trend="c").fit(disp=False)
                f = np.expm1(res.forecast(h, exog=fx.to_numpy() if x.shape[1] else None))
            else:
                raise ValueError(method)
    except (np.linalg.LinAlgError, ValueError) as e:
        print(f"  {method} failed on {len(y)} weeks: {e}")
        return None
    return np.clip(np.asarray(f, float), 0, None)


def _metrics(g):
    """Base-week MAPE/bias (primary: what we forecast) and overall MAPE/bias over all weeks (for honesty)."""
    a, f = g["actual"], g["forecast"]
    base = ~g["is_event"]
    nz, bnz = a > 0, base & (a > 0)
    return pd.Series({"base_mape": (abs(f - a) / a)[bnz].mean() * 100,
                      "base_bias_pct": (f - a)[base].mean() / a[base].mean() * 100 if base.any() else np.nan,
                      "mape": (abs(f - a) / a)[nz].mean() * 100,
                      "bias_pct": (f - a).mean() / a.mean() * 100,
                      "rmse": np.sqrt(((f - a) ** 2).mean()),
                      "points": len(g), "base_points": int(base.sum()), "origins": g["origin_week"].nunique()})


def _score(bt):
    return bt.groupby(["series", "region", "product", "method"]).apply(_metrics, include_groups=False).reset_index()


def _backtest_origin(job):
    """All methods' forecasts from one origin of one series, as rows scored against the real sales."""
    region, product, data, o, h, season = job
    train, test = data.iloc[:o], data.iloc[o:o + h]
    rows = []
    for m in C.METHODS:
        f = forecast(m, train, h, season)
        if f is not None:
            rows += [dict(series=f"{region} {product}", region=region, product=product, method=m,
                          origin_week=data.index[o], week=test.index[i], horizon=i + 1, forecast=f[i],
                          actual=test["units"].iloc[i], is_event=bool(test["event"].iloc[i])) for i in range(h)]
    return rows


def _run_jobs(jobs):
    # ARIMAX fits make this the slow part, so origins run in parallel; results are identical to a plain loop.
    # ponytail: capped at 4 workers; hosted containers (Streamlit Cloud) report the host's CPUs, not their own share.
    with ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as pool:
        return pd.DataFrame([r for chunk in pool.map(_backtest_origin, jobs) for r in chunk])


def backtest(series, df):
    """Rolling-origin backtest of every method. Returns (forecasts per point, metrics per series and method).
    The seasonal method's factors come from the history up to each origin only."""
    notes, jobs, seasons = {}, [], {}
    for (region, product), d in series.items():
        n = len(d["data"])
        test = min(C.TEST_WEEKS, n - C.MIN_TRAIN)  # short series keep at least MIN_TRAIN weeks of history
        notes[f"{region} {product}"] = (d["note"] + (f" | test window shortened to {test} weeks"
                                                     if test < C.TEST_WEEKS else "")) or None
        for o in range(n - test, n, C.STEP):
            end = d["data"].index[o - 1]
            if end not in seasons:
                seasons[end] = season_factors(df, end)
            jobs.append((region, product, d["data"], o, min(C.HORIZON, n - o), seasons[end]))
    bt = _run_jobs(jobs)
    # Compare like with like: keep only methods that produced a forecast at every origin of their series.
    origins = bt.groupby(["series", "method"])["origin_week"].nunique()
    complete = origins[origins == origins.groupby("series").transform("max")].index
    bt = bt.set_index(["series", "method"]).loc[complete].reset_index()
    res = _score(bt)
    res["is_lowest_bias"] = res.index.isin(res["base_bias_pct"].abs().groupby(res["series"]).idxmin())
    res["note"] = res["series"].map(notes)
    return bt, res


def spring_folds(df, first_forecast_week):
    """Same-season folds: for each shift in SPRING_FOLD_SHIFTS, train on weeks up to SPRING_FOLD_WEEKS_BACK (+shift)
    weeks before the forecast start and forecast the next HORIZON weeks. Returns point rows with a fold_shift column."""
    out = []
    for shift in C.SPRING_FOLD_SHIFTS:
        train_end = first_forecast_week - pd.Timedelta(weeks=C.SPRING_FOLD_WEEKS_BACK - shift)
        jobs, season = [], season_factors(df, train_end)
        for (region, product), d in load_series(df, train_end + pd.Timedelta(weeks=C.HORIZON)).items():
            o = int((d["data"].index <= train_end).sum())
            if C.MIN_TRAIN <= o < len(d["data"]):
                jobs.append((region, product, d["data"], o, len(d["data"]) - o, season))
        out.append(_run_jobs(jobs).assign(fold_shift=shift))
    return pd.concat(out, ignore_index=True)


def add_spring_scores(results, spring_bt):
    """Add same-season scores (SPRING_SELECT_SHIFTS folds) and the selection score
    = SPRING_WEIGHT x same-season base-week MAPE + (1 - SPRING_WEIGHT) x rolling base-week MAPE.
    Methods without a same-season score can't be chosen; a series with none at all (history too short for the
    folds) is scored on rolling base-week MAPE alone."""
    cols = ["series", "method", "spring_base_mape", "spring_base_bias_pct", "spring_mape", "spring_bias_pct"]
    bt = spring_bt[spring_bt["fold_shift"].isin(C.SPRING_SELECT_SHIFTS)] if len(spring_bt) else spring_bt
    spring = (_score(bt)[["series", "method", "base_mape", "base_bias_pct", "mape", "bias_pct"]].set_axis(cols, axis=1)
              if len(bt) else pd.DataFrame(columns=cols).astype({c: float for c in cols[2:]}))
    res = results.merge(spring, on=["series", "method"], how="left")
    res["score"] = C.SPRING_WEIGHT * res["spring_base_mape"] + (1 - C.SPRING_WEIGHT) * res["base_mape"]
    no_spring = res.groupby("series")["spring_base_mape"].transform(lambda s: s.isna().all())
    res.loc[no_spring, "score"] = res.loc[no_spring, "base_mape"]
    allowed = res.dropna(subset=["score"])
    allowed = allowed[~allowed["method"].isin(C.NOT_FINAL)]
    res["is_best"] = res.index.isin(allowed.groupby("series")["score"].idxmin())
    return res


def last_year(clean_df, series):
    """Actual units of the HORIZON weeks one year before each series' forecast, dated +52 weeks (reference only)."""
    hist = clean_df[~clean_df["is_forecast_period"]]
    out = []
    for (region, product), d in series.items():
        s = hist[(hist["region"] == region) & (hist["product"] == product)].set_index("week")["units"]
        weeks = pd.date_range(d["data"].index[-1] + pd.Timedelta(weeks=1), periods=C.HORIZON, freq="7D")
        out.append(pd.DataFrame({"series": f"{region} {product}", "week": weeks,
                                 "last_year_units": s.reindex(weeks - pd.Timedelta(weeks=C.SEASON)).values}))
    return pd.concat(out, ignore_index=True)


def final_forecast(series, results, last_year_df, season):
    """HORIZON-week regular-price base forecast per series. Returns (forecast, selection table).

    The best-scoring method, except for a series whose latest product version is younger than SHORT_VERSION_WEEKS:
    too short to backtest, so it gets SHORT_VERSION_METHOD and is flagged low confidence.
    Flag off_baseline: total more than BASELINE_TOLERANCE away from HORIZON x the current level.
    """
    best = results[results["is_best"]].set_index("series")["method"]
    scores = results.set_index(["series", "method"])
    ly_total = last_year_df.groupby("series")["last_year_units"].sum()
    out, sel = [], []
    for (region, product), d in series.items():
        name, data = f"{region} {product}", d["data"]
        price = future_price(data["price"])
        level = recent_base(data)
        low_conf = d["latest_version_weeks"] is not None and d["latest_version_weeks"] < C.SHORT_VERSION_WEEKS
        change = base_change(data)
        falling = not low_conf and change < -C.FALL_LIMIT
        method = C.SHORT_VERSION_METHOD if low_conf else C.FALL_METHOD if falling else best[name]
        baseline = C.HORIZON * level

        def run_method(m):
            f = forecast(m, data, C.HORIZON, season)
            if f is None:
                raise RuntimeError(f"{name}: {m} cannot produce a {C.HORIZON}-week forecast")
            return np.round(f).astype(int)

        f = run_method(method)
        # Off-level guard: a total more than BASELINE_TOLERANCE from HORIZON x the current level -> FALL_METHOD.
        off_level = method != C.FALL_METHOD and abs(f.sum() / baseline - 1) > C.BASELINE_TOLERANCE
        if off_level:
            off_level = f"{method} was {f.sum() / baseline:.2f}x 13 x the current level"
            method = C.FALL_METHOD
            f = run_method(method)
        ratio = f.sum() / baseline
        sc = scores.loc[(name, method)] if (name, method) in scores.index else pd.Series(dtype=float)
        sel.append(dict(series=name, method=method, low_confidence=low_conf, best_scoring=best.get(name),
                        base_change_13w_pct=change * 100, falling_guard=falling,
                        off_level_guard=off_level or None,
                        spring_base_mape=sc.get("spring_base_mape"), rolling_base_mape=sc.get("base_mape"),
                        spring_mape=sc.get("spring_mape"), rolling_mape=sc.get("mape"),
                        spring_base_bias_pct=sc.get("spring_base_bias_pct"), spring_bias_pct=sc.get("spring_bias_pct"),
                        rolling_base_bias_pct=sc.get("base_bias_pct"), rolling_bias_pct=sc.get("bias_pct"),
                        total_13w=f.sum(), base_level_weekly=level, baseline_13w=baseline, ratio_to_baseline=ratio,
                        season_factor_avg=weekly_factors(data, C.HORIZON, season).mean(),
                        off_baseline=abs(ratio - 1) > C.BASELINE_TOLERANCE, last_year_total=ly_total[name],
                        event_weeks_pct=data["event"].mean() * 100, note=d["note"] or None))
        weeks = pd.date_range(data.index[-1] + pd.Timedelta(weeks=1), periods=C.HORIZON, freq="7D")
        out.append(pd.DataFrame({"week": weeks, "region": region, "product": product, "series": name,
                                 "forecast_units": f, "method": method, "assumed_price": round(price, 2)}))
    return pd.concat(out, ignore_index=True), pd.DataFrame(sel)


def events_summary(df, selection, disc_summary):
    """Per series: base level, share of event weeks, and the promo uplift by discount depth from the discount
    analysis, i.e. what to add on top of the base forecast if a promotion is planned."""
    hist = df[~df["is_forecast_period"]]
    ev = hist.groupby("series").agg(history_weeks=("week", "size"), event_weeks=("is_event", "sum"),
                                    promo_weeks=("is_promo", "sum"), holiday_weeks=("is_holiday", "sum"))
    ev["event_weeks_pct"] = ev["event_weeks"] / ev["history_weeks"] * 100
    up = disc_summary.pivot(index="series", columns="band", values="avg_uplift")
    up.columns = [f"uplift_{str(c).split(' ')[0]}" for c in up.columns]  # uplift_moderate, uplift_strong, uplift_deep
    kept = disc_summary.pivot(index="series", columns="band", values="share_kept_revenue")
    kept.columns = [f"kept_revenue_{str(c).split(' ')[0]}" for c in kept.columns]
    out = (selection.set_index("series")[["base_level_weekly", "total_13w"]].join(ev).join(up).join(kept)
           .reset_index())
    first = [c for c in out.columns if c.startswith("uplift_")][:1]
    out["promo_note"] = (out[first[0]].map(lambda u: f"add +{(u - 1) * 100:.0f}% to a week with a "
                                                     f"{C.DISCOUNT_BAND_LABELS[0]} promotion"
                                           if pd.notna(u) and u > 1 else "no reliable promo uplift")
                         if first else "no discount analysis")
    return out


def print_summary(selection, results, discount_summary):
    pd.set_option("display.width", 220)
    print("\n=== Accuracy per series and method: base-week MAPE % (same-season / rolling) | overall rolling MAPE % "
          "(overall rolling bias %) ===")
    t = results.assign(cell=lambda d: d["spring_base_mape"].map(lambda v: "–" if pd.isna(v) else f"{v:.0f}")
                       + " / " + d["base_mape"].map("{:.0f}".format) + " | " + d["mape"].map("{:.0f}".format)
                       + " (" + d["bias_pct"].map("{:+.0f}".format) + ")" + np.where(d["is_best"], " *", ""))
    print(t.pivot(index="series", columns="method", values="cell")[[m for m in C.METHODS if m in t["method"].unique()]]
          .fillna("n/a").to_string())
    print(f"* = best: lowest {C.SPRING_WEIGHT:.0%} same-season + {1 - C.SPRING_WEIGHT:.0%} rolling base-week MAPE. "
          "n/a = method can't run on this history.")

    print("\n=== Final 13-week base forecast per series ===")
    cols = ["series", "method", "best_scoring", "spring_base_mape", "rolling_base_mape", "spring_base_bias_pct",
            "rolling_base_bias_pct", "base_level_weekly", "base_change_13w_pct", "season_factor_avg", "total_13w",
            "baseline_13w", "ratio_to_baseline"]
    print(selection[cols].round(2).to_string(index=False))
    for r in selection.itertuples():
        flags = [f for f, on in [(f"low confidence: short new product version, forecast = {r.method}",
                                  r.low_confidence),
                                 (f"base line fell {-r.base_change_13w_pct:.0f}% in {C.HORIZON} weeks, "
                                  f"{C.FALL_METHOD} instead of {r.best_scoring}", r.falling_guard),
                                 (f"{r.off_level_guard}, {C.FALL_METHOD} used instead", pd.notna(r.off_level_guard)),
                                 (f"{r.ratio_to_baseline:.2f}x 13 x the current level", r.off_baseline)] if on]
        if flags:
            print(f"  FLAG {r.series}: {', '.join(flags)}")

    print("\n=== Discount findings per series ===")
    for s, g in discount_summary.groupby("series"):
        parts = [f"{b.band}: {b.weeks} wks, uplift {b.avg_uplift:.2f}x vs break-even {b.avg_break_even:.2f}x, "
                 f"kept revenue {b.share_kept_revenue:.0%}" for b in g.itertuples()]
        print(f"{s}\n  " + "\n  ".join(parts))


def print_below_last_year(selection, growth, growth_rolling):
    """Series whose current base level is below the same weeks a year earlier: level, year-ago level and trend."""
    down = growth[growth["growth_vs_year_ago"] < 1]
    if down.empty:
        return
    print("\n=== Below last year ===")
    sel = selection.set_index("series")
    for r in down.itertuples():
        roll = growth_rolling[growth_rolling["series"] == r.series]["rolling_base_median"].dropna()
        trend = roll.iloc[-1] / roll.iloc[-1 - C.HORIZON] - 1 if len(roll) > C.HORIZON else np.nan
        s = sel.loc[r.series]
        print(f"{r.series}: current level {s.base_level_weekly:,.0f}/week vs {r.year_ago_base:,.0f} a year earlier "
              f"({r.growth_vs_year_ago:.2f}x); trend: {C.GROWTH_WEEKS}-week rolling base median {trend:+.0%} over the "
              f"last {C.HORIZON} weeks; forecast {s.method}, {s.total_13w:,} units "
              f"({s.ratio_to_baseline:.2f}x 13 x level)")


# ============================================================ 4b. demand analyses (descriptive, change nothing)

def demand_analyses(df):
    """Six analyses of the history (forecast weeks excluded) from the cleaned table with its event flags and
    base_units (event = promo, the discount analysis' own flag, or Nov-Dec). Returns {name: table}.

    Only each series' current product version is used: an older version is a different product at another price
    and volume (product 5's v1 sold ~15 a week, so its ratios would swamp every average).
    rel_units / rel_base = units / the series' mean, a scale-free level for month indices and region correlations.
    """
    h = df[~df["is_forecast_period"]].sort_values(SERIES + ["week"]).reset_index(drop=True)
    h = h[h["product_version"] == h.groupby(SERIES)["product_version"].transform("last")].reset_index(drop=True)
    vg = h.groupby(SERIES)
    h["level"] = vg["units"].transform(lambda s: s.rolling(C.LEVEL_WINDOW, center=True, min_periods=1).median())
    h["is_spike"] = h["units"] > C.SPIKE_RATIO * h["level"]
    h["rel_units"] = h["units"] / vg["units"].transform("mean")
    h["rel_base"] = h["base_units"] / vg["base_units"].transform("mean")
    h["vs_level"] = h["units"] / h["level"]  # detrended: units vs the local rolling level
    sid = ["series"] + SERIES
    out = {}

    # 1. base vs spike split
    sp = h[h["is_spike"]].copy()
    sp["cause"] = np.select([sp["is_promo"] & sp["is_holiday"], sp["is_promo"], sp["is_holiday"]],
                            ["promo + holiday", "promo", "holiday"], "neither")
    sp["size"] = sp["units"] / sp["level"]
    t = h.groupby(sid).agg(weeks=("week", "size"), event_weeks=("is_event", "sum"),
                           spike_weeks=("is_spike", "sum")).reset_index()
    t["base_median"] = t["series"].map(h.groupby("series")["base_units"].median())
    t["spike_weeks_pct"] = 100 * t["spike_weeks"] / t["weeks"]
    t["avg_spike_vs_level"] = t["series"].map(sp.groupby("series")["size"].mean())
    causes = pd.crosstab(sp["series"], sp["cause"]).reindex(columns=["promo", "holiday", "promo + holiday",
                                                                     "neither"], fill_value=0)
    share = 100 * causes.div(causes.sum(axis=1), axis=0)
    t["spikes_promo_pct"] = t["series"].map(share["promo"] + share["promo + holiday"])
    t["spikes_holiday_pct"] = t["series"].map(share["holiday"] + share["promo + holiday"])
    t["spikes_both_pct"] = t["series"].map(share["promo + holiday"])
    t["spikes_neither_pct"] = t["series"].map(share["neither"])
    for c in causes.columns:
        t[f"spike_weeks_{c.replace(' + ', '_')}"] = t["series"].map(causes[c]).fillna(0).astype(int)
    out["1_base_vs_spikes"] = t

    # 2. growth (latest product version only)
    rows, rolls = [], []
    for (s, region, product), g in h.groupby(sid):
        b = g.set_index("week")["base_units"]
        roll = b.rolling(C.GROWTH_WEEKS, min_periods=C.GROWTH_WEEKS).median()
        last = b.iloc[-C.GROWTH_WEEKS:]
        recent = last.median()
        year_ago = b.reindex(last.index - pd.Timedelta(weeks=C.SEASON)).median()  # NaN if before this version
        spring = b[(b.index.year == b.index[-1].year - 1) & b.index.month.isin(C.SPRING_MONTHS)].median()
        step_week = step_ratio = None
        split = _split(np.log1p(b.to_numpy()), C.STEP_MIN_WEEKS)
        if split:
            ratio = b.iloc[split[0]:].median() / b.iloc[:split[0]].median()
            if ratio >= C.STEP_RATIO:
                step_week, step_ratio = b.index[split[0]], ratio
        rows.append(dict(series=s, region=region, product=product, version=g["product_version"].iloc[0],
                         recent_base=recent, year_ago_base=year_ago, growth_vs_year_ago=recent / year_ago,
                         spring_base=spring, growth_vs_spring=recent / spring,
                         step_up_week=step_week, step_up_ratio=step_ratio))
        rolls.append(pd.DataFrame({"series": s, "region": region, "product": product, "week": b.index,
                                   "base_units": b.to_numpy(), "rolling_base_median": roll.to_numpy()}))
    out["2_growth"] = pd.DataFrame(rows)
    out["2_growth_rolling"] = pd.concat(rolls, ignore_index=True)

    # 3. seasonality index by calendar month (1.0 = average week)
    h["month"] = h["week"].dt.month
    m = h.groupby(["series", "month"])[["rel_base", "rel_units"]].mean()
    m = m.div(h.groupby("series")[["rel_base", "rel_units"]].mean(), level="series")
    m["years"] = h.groupby(["series", "month"])["week"].agg(lambda w: w.dt.year.nunique())
    w = h.groupby("week")[["base_units", "units"]].sum()
    comp = w.groupby(w.index.month).mean() / w.mean()
    comp = comp.set_axis(["rel_base", "rel_units"], axis=1).rename_axis("month")
    comp["years"] = pd.Series(w.index.year, index=w.index).groupby(w.index.month).nunique()
    out["3_seasonality"] = (pd.concat([m.reset_index(), comp.reset_index().assign(series="Company")])
                            .rename(columns={"rel_base": "base_index", "rel_units": "total_index"})
                            [["series", "month", "base_index", "total_index", "years"]])

    # 4. dip after promotion: the 1-2 non-event weeks after each promo run vs the base weeks before it
    post, runs = [], {}
    for (s, _), g in h.groupby(["series", "product_version"]):
        u, promo, event = (g[c].to_numpy() for c in ["units", "is_promo", "is_event"])
        ends = np.flatnonzero(promo & ~np.r_[promo[1:], False])
        runs[s] = runs.get(s, 0) + len(ends)
        for i in ends:
            start = i
            while start > 0 and promo[start - 1]:
                start -= 1
            pre = u[:start][~event[:start]][-C.PRE_PROMO_WEEKS:]
            if not len(pre) or np.median(pre) <= 0:
                continue
            for k in range(1, C.POST_PROMO_WEEKS + 1):
                if i + k < len(u) and not event[i + k]:
                    post.append(dict(series=s, promo_end=g["week"].iloc[i], weeks_after=k,
                                     change_pct=100 * (u[i + k] / np.median(pre) - 1)))
    pp = pd.DataFrame(post, columns=["series", "promo_end", "weeks_after", "change_pct"])
    t = h.groupby(sid).size().rename("weeks").reset_index()[sid]
    t["promo_runs"] = t["series"].map(runs).fillna(0).astype(int)
    t["runs_measured"] = t["series"].map(pp.groupby("series")["promo_end"].nunique()).fillna(0).astype(int)
    for k in range(1, C.POST_PROMO_WEEKS + 1):
        t[f"change_week{k}_pct"] = t["series"].map(pp[pp["weeks_after"] == k].groupby("series")["change_pct"].mean())
    t["avg_post_promo_change_pct"] = t["series"].map(pp.groupby("series")["change_pct"].mean())
    t["median_post_promo_change_pct"] = t["series"].map(pp.groupby("series")["change_pct"].median())
    out["4_post_promo_dip"] = t

    # 5. switching: other products' units in a promo week of product X (outside Nov-Dec, other product not on
    # an event itself) vs their median in nearby base weeks when X was not on promo (same version, +-BASELINE_DAYS)
    sw = []
    for region, r in h.groupby("region"):
        by = {p: g.set_index("week") for p, g in r.groupby("product")}
        for x, gx in by.items():
            x_promo = gx.index[gx["is_promo"]]
            x_weeks = gx.index[gx["is_promo"] & ~gx["is_holiday"]]
            for y, gy in by.items():
                if y == x:
                    continue
                base = gy[~gy["is_event"]]
                pool = base[~base.index.isin(x_promo)]
                for wk in x_weeks.intersection(base.index):
                    near = pool[(pool["product_version"] == gy.at[wk, "product_version"])
                                & (np.abs((pool.index - wk).days) <= C.BASELINE_DAYS)]["units"]
                    if len(near) and near.median() > 0:
                        sw.append(dict(region=region, promo_product=x, other_product=y, week=wk,
                                       change_pct=100 * (gy.at[wk, "units"] / near.median() - 1)))
    swd = pd.DataFrame(sw, columns=["region", "promo_product", "other_product", "week", "change_pct"])
    agg = dict(weeks=("week", "size"), avg_change_pct=("change_pct", "mean"),
               median_change_pct=("change_pct", "median"))
    keys5 = ["region", "promo_product", "other_product"]
    out["5_switching"] = pd.concat([swd.groupby(keys5).agg(**agg).reset_index(),
                                    swd.assign(region="All").groupby(keys5).agg(**agg).reset_index()])

    # 6. regions: correlation of weekly (scale-free) units on base weeks and on event weeks, and shared spikes
    rows = []
    for product, g in h.groupby("product"):
        rel = g.pivot(index="week", columns="region", values="rel_units")
        det = g.pivot(index="week", columns="region", values="vs_level")
        ev =g.pivot(index="week", columns="region", values="is_event") == True  # noqa: E712 (NaN -> False)
        spk = g.pivot(index="week", columns="region", values="is_spike") == True  # noqa: E712
        for a, b in itertools.combinations(sorted(g["region"].unique()), 2):
            both = rel[[a, b]].dropna().index
            e = ev.loc[both, a] | ev.loc[both, b]
            bw, ew = both[~e.to_numpy()], both[e.to_numpy()]
            sa, sb = set(spk.index[spk[a]]), set(spk.index[spk[b]])
            rows.append(dict(product=product, region_a=a, region_b=b, base_weeks=len(bw),
                             base_corr=rel.loc[bw, a].corr(rel.loc[bw, b]), event_weeks=len(ew),
                             event_corr=rel.loc[ew, a].corr(rel.loc[ew, b]),
                             base_corr_detrended=det.loc[bw, a].corr(det.loc[bw, b]),
                             event_corr_detrended=det.loc[ew, a].corr(det.loc[ew, b]), spike_weeks_a=len(sa),
                             spike_weeks_b=len(sb), shared_spike_weeks=len(sa & sb),
                             spike_overlap_pct=100 * len(sa & sb) / len(sa | sb) if sa | sb else np.nan))
    out["6_regions"] = pd.DataFrame(rows)
    return out


CAT, NEUTRAL, INK, DIVERGING = C.CHART_COLORS, C.CHART_NEUTRAL, C.CHART_INK, C.CHART_DIVERGING
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _fmt(values, f):
    """Numbers as display strings (labels and hovers are pre-formatted, so they read the same in every viewer)."""
    return ["–" if pd.isna(v) else f.format(v) for v in values]


def _save_chart(fig, path, title, subtitle, height=520):
    fig.update_layout(template="plotly_white", height=height,
                      font=dict(family="Inter, Segoe UI, system-ui, sans-serif", size=13, color=INK),
                      title=dict(text=f"<b>{title}</b><br><span style='font-size:13px;color:#6b7280'>{subtitle}</span>",
                                 x=0.01, y=0.97, yanchor="top"),
                      legend=dict(orientation="h", yanchor="top", y=-0.12, x=0, title=None, traceorder="normal"),
                      margin=dict(l=70, r=30, t=95, b=90), bargap=0.3, plot_bgcolor="white", paper_bgcolor="white",
                      hoverlabel=dict(bgcolor="white", font_size=13))
    fig.update_xaxes(showgrid=False, linecolor="#d1d5db")
    fig.update_yaxes(gridcolor="#eceef0", zeroline=False)
    fig.update_annotations(font=dict(size=14, color=INK))  # subplot titles
    if any(tr.type == "heatmap" for tr in fig.data):  # grid lines would show through the gaps between cells
        fig.update_xaxes(showgrid=False, linecolor="rgba(0,0,0,0)")
        fig.update_yaxes(showgrid=False)
    Path(path).write_text(fig.to_json(), encoding="utf-8")


def analysis_charts(t, out_dir):
    """One Plotly chart per analysis, saved as JSON for the app."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    # 1. what the spike weeks are, per series
    t1 = t["1_base_vs_spikes"]
    fig = go.Figure()
    for c, name, colour in [("promo", "promotion", CAT[0]), ("promo_holiday", "promotion in Nov–Dec", CAT[2]),
                            ("holiday", "Nov–Dec, no promotion", CAT[1]), ("neither", "no event", NEUTRAL)]:
        share = 100 * t1[f"spike_weeks_{c}"] / t1["weeks"]
        fig.add_bar(x=t1["series"], y=share, name=name, marker=dict(color=colour, line=dict(color="white", width=1)),
                    text=[f"{s}: {p} of weeks ({n} weeks) are spikes caused by {name}" for s, p, n in
                          zip(t1["series"], _fmt(share, "{:.0f}%"), t1[f"spike_weeks_{c}"])],
                    textposition="none", hovertemplate="%{text}<extra></extra>")
    fig.update_layout(barmode="stack", yaxis_title="% of weeks that are spikes")
    _save_chart(fig, out_dir / "1_base_vs_spikes.json", "How often sales spike, and why",
                f"Spike = a week selling more than {C.SPIKE_RATIO}x its normal level (the median of the "
                f"{C.LEVEL_WINDOW} weeks around it)")

    # 2. base level over time, one panel per region, colour = product
    g2, gr = t["2_growth_rolling"], t["2_growth"]
    regions, products = sorted(g2["region"].unique()), sorted(g2["product"].unique())
    fig = make_subplots(rows=len(regions), cols=1, shared_xaxes=True, subplot_titles=regions,
                        vertical_spacing=0.12)
    for i, region in enumerate(regions, 1):
        for j, p in enumerate(products):
            d = g2[(g2["region"] == region) & (g2["product"] == p)].dropna(subset=["rolling_base_median"])
            colour = CAT[j % len(CAT)]
            fig.add_scatter(x=d["week"], y=d["rolling_base_median"], mode="lines", name=f"Product {p}",
                            legendgroup=str(p), showlegend=i == 1, line=dict(color=colour, width=2.2), row=i, col=1,
                            text=[f"{region} {p}, {w:%d %b %Y}: {v} units/week" for w, v in
                                  zip(d["week"], _fmt(d["rolling_base_median"], "{:,.0f}"))],
                            hovertemplate="%{text}<extra></extra>")
            for wk in gr[(gr["region"] == region) & (gr["product"] == p)]["step_up_week"].dropna():
                y = d.loc[d["week"] == wk, "rolling_base_median"]
                fig.add_scatter(x=[wk], y=y, mode="markers", legendgroup=str(p), showlegend=False, row=i, col=1,
                                marker=dict(symbol="diamond", size=12, color=colour, line=dict(color="white", width=2)),
                                text=[f"{region} {p}: base level stepped up from {pd.Timestamp(wk):%d %b %Y}"],
                                hovertemplate="%{text}<extra></extra>")
        fig.update_yaxes(title_text="units/week", row=i, col=1)
    _save_chart(fig, out_dir / "2_growth.json", "Base demand over time",
                f"Typical weekly sales without promotions and Nov–Dec ({C.GROWTH_WEEKS}-week rolling median); "
                "◆ = where the level stepped up", height=600)

    # 3. month index heatmaps: base and total
    t3 = t["3_seasonality"]
    order = [s for s in t3["series"].unique() if s != "Company"] + ["Company"]
    fig = make_subplots(rows=1, cols=2, subplot_titles=["Base demand (no promotions, no Nov–Dec effect)",
                                                        "Total sales"], horizontal_spacing=0.1)
    for k, col in enumerate(["base_index", "total_index"], 1):
        z = t3.pivot(index="series", columns="month", values=col).reindex(index=order, columns=range(1, 13))
        yrs = t3.pivot(index="series", columns="month", values="years").reindex(index=order, columns=range(1, 13))
        text = [[("" if pd.isna(v) else f"{v:.2f}" + ("*" if n == 1 else "")) for v, n in zip(zr, yr)]
                for zr, yr in zip(z.to_numpy(), yrs.to_numpy())]
        hover = [[(f"{s}, {m}: no data" if pd.isna(v) else f"{s}, {m}: {v:.2f}x an average week"
                   + (" (one year only)" if n == 1 else "")) for m, v, n in zip(MONTHS, zr, yr)]
                 for s, zr, yr in zip(order, z.to_numpy(), yrs.to_numpy())]
        fig.add_heatmap(z=z.to_numpy(), x=MONTHS, y=order, text=text, texttemplate="%{text}", customdata=hover,
                        zmid=1, zmin=0.4, zmax=1.6, colorscale=DIVERGING, showscale=k == 2, xgap=2, ygap=2,
                        colorbar=dict(title="x avg", thickness=12, len=0.8), row=1, col=k,
                        textfont=dict(size=11), hovertemplate="%{customdata}<extra></extra>")
    fig.update_yaxes(autorange="reversed")
    _save_chart(fig, out_dir / "3_seasonality.json", "Busy and quiet months",
                "1.00 = an average week · green = busier, orange = quieter · * = seen in one year only", height=560)

    # 4. change in the weeks after a promotion (series with too few measured promotions left out)
    t4 = t["4_post_promo_dip"]
    t4 = t4[t4["runs_measured"] >= C.MIN_DISCOUNT_WEEKS]
    fig = go.Figure()
    for k in range(1, C.POST_PROMO_WEEKS + 1):
        v = t4[f"change_week{k}_pct"]
        fig.add_bar(x=t4["series"], y=v, name=f"{k} week{'s' if k > 1 else ''} after", marker=dict(color=CAT[k - 1]),
                    text=[f"{s}, {k} week(s) after a promotion: {p} vs the normal level before it ({n} promotions)"
                          for s, p, n in zip(t4["series"], _fmt(v, "{:+.0f}%"), t4["runs_measured"])],
                    textposition="none", hovertemplate="%{text}<extra></extra>")
    fig.add_hline(y=0, line=dict(color="#6b7280", width=1))
    fig.update_layout(barmode="group", yaxis_title="% vs normal level before the promotion")
    _save_chart(fig, out_dir / "4_post_promo_dip.json", "Do sales dip after a promotion?",
                "Below 0 = a dip (customers bought early). Series with fewer than "
                f"{C.MIN_DISCOUNT_WEEKS} measurable promotions are left out")

    # 5. switching matrix, all regions together (per region in the table)
    d = t["5_switching"]
    d = d[d["region"] == "All"]
    z = d.pivot(index="promo_product", columns="other_product", values="median_change_pct").reindex(
        index=products, columns=products)
    n = d.pivot(index="promo_product", columns="other_product", values="weeks").reindex(index=products,
                                                                                       columns=products)
    text = [[("–" if pd.isna(v) else f"{v:+.0f}%") for v in row] for row in z.to_numpy()]
    hover = [[("same product" if a == b else f"Product {a} on promotion: product {b} sells {tx} vs normal "
               f"({0 if pd.isna(w) else int(w)} weeks)") for b, tx, w in zip(products, trow, wrow)]
             for a, trow, wrow in zip(products, text, n.to_numpy())]
    fig = go.Figure(go.Heatmap(z=z.to_numpy(), x=[f"Product {p}" for p in products],
                               y=[f"Product {p} on promotion" for p in products], text=text, texttemplate="%{text}",
                               customdata=hover, hovertemplate="%{customdata}<extra></extra>", zmid=0, zmin=-60,
                               zmax=60, colorscale=DIVERGING, xgap=3, ygap=3, textfont=dict(size=14),
                               colorbar=dict(title="% change", thickness=12, len=0.8)))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(side="top")
    _save_chart(fig, out_dir / "5_switching.json", "What happens to other products during a promotion",
                "Median % change in each column's sales when the row's product is on promotion (all regions, "
                "Nov–Dec excluded) · orange = sells less, green = sells more", height=520)

    # 6. regions: week-to-week correlation (trend removed) and shared spikes, per product
    t6 = t["6_regions"]
    lab = [f"Product {p}" if t6["product"].eq(p).sum() == 1 else f"P{p} {a}–{b}" for p, a, b in
           t6[["product", "region_a", "region_b"]].itertuples(index=False)]
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.12,
                        subplot_titles=["Move together week to week? (1 = identical)",
                                        "Spike weeks in the same week"])
    for j, (col, name) in enumerate([("base_corr_detrended", "normal weeks"), ("event_corr_detrended", "event weeks")]):
        fig.add_bar(x=lab, y=t6[col], name=name, marker=dict(color=CAT[j]), row=1, col=1,
                    text=[f"{l}, {name}: correlation {v}" for l, v in zip(lab, _fmt(t6[col], "{:.2f}"))],
                    textposition="none", hovertemplate="%{text}<extra></extra>")
    fig.add_bar(x=lab, y=t6["spike_overlap_pct"], name="spikes in the same week", marker=dict(color=CAT[2]),
                row=1, col=2, text=[f"{l}: {p} of spike weeks shared ({s} weeks)" for l, p, s in
                                    zip(lab, _fmt(t6["spike_overlap_pct"], "{:.0f}%"), t6["shared_spike_weeks"])],
                textposition="none", hovertemplate="%{text}<extra></extra>")
    fig.update_layout(barmode="group")
    fig.update_yaxes(range=[0, 1], title_text="correlation", row=1, col=1)
    fig.update_yaxes(range=[0, 100], title_text="% of spike weeks", row=1, col=2)
    _save_chart(fig, out_dir / "6_regions.json", "Do North and South move together?",
                f"Trend removed (each week vs its own {C.LEVEL_WINDOW}-week level) · event week = promotion or Nov–Dec")


def _md_table(df):
    rows = [list(map(str, df.columns)), ["---"] * df.shape[1]] + [list(map(str, r)) for r in df.itertuples(index=False)]
    return "\n".join("| " + " | ".join(r) + " |" for r in rows)


def _f(x, fmt="{:.0f}"):
    return "–" if x is None or pd.isna(x) else fmt.format(x)


def analysis_summary(t):
    """Plain-English findings with the key numbers, generated from the tables (so they hold for any upload)."""
    t1, t2, t3, t4, t5, t6 = (t[k] for k in ["1_base_vs_spikes", "2_growth", "3_seasonality", "4_post_promo_dip",
                                            "5_switching", "6_regions"])
    L = ["# Demand analyses", "",
         f"History only (forecast weeks excluded), all series, each on its current product version (product 5: its "
         "new version only, where the data has a version break). Event week = promo (price below "
         f"{C.DISCOUNT_THRESHOLD:.0%} of the reference price, the discount analysis' flag) or Nov–Dec. Tables in "
         "`output/tables/`, charts in `output/analysis/`.", ""]

    sp = t1["spike_weeks"].sum()
    cause = {c: t1[f"spike_weeks_{c}"].sum() / sp * 100 if sp else np.nan
             for c in ["promo", "holiday", "promo_holiday", "neither"]}
    top, low = t1.loc[t1["spike_weeks_pct"].idxmax()], t1.loc[t1["spike_weeks_pct"].idxmin()]
    L += ["## 1. Base vs spikes", "",
          f"{sp} of {t1['weeks'].sum()} history weeks ({sp / t1['weeks'].sum():.0%}) are spikes (units above "
          f"{C.SPIKE_RATIO}x the {C.LEVEL_WINDOW}-week rolling median). Of the spikes, {_f(cause['promo'] + cause['promo_holiday'])}% "
          f"are promo weeks, {_f(cause['holiday'] + cause['promo_holiday'])}% fall in Nov–Dec "
          f"({_f(cause['promo_holiday'])}% both) and {_f(cause['neither'])}% are neither. Most spiky: {top['series']} "
          f"({top['spike_weeks_pct']:.0f}% of weeks, on average {_f(top['avg_spike_vs_level'], '{:.1f}')}x the level); "
          f"least: {low['series']} ({low['spike_weeks_pct']:.0f}%).", "",
          _md_table(pd.DataFrame({"Series": t1["series"], "Base median/week": t1["base_median"].map(_f),
                                  "Spike weeks %": t1["spike_weeks_pct"].map(_f),
                                  "Avg spike vs level": t1["avg_spike_vs_level"].map(lambda v: _f(v, "{:.1f}x")),
                                  "Spikes that are promos %": t1["spikes_promo_pct"].map(_f),
                                  "Spikes in Nov–Dec %": t1["spikes_holiday_pct"].map(_f)})), ""]

    up = t2[t2["growth_vs_year_ago"] >= C.STEP_RATIO]
    down = t2[t2["growth_vs_year_ago"] <= 1 / C.STEP_RATIO]
    steps = t2.dropna(subset=["step_up_week"])
    L += ["## 2. Growth", "",
          f"Base median of the last {C.GROWTH_WEEKS} weeks vs the same weeks a year earlier: "
          + (", ".join(f"{r.series} {r.growth_vs_year_ago:.2f}x" for r in up.itertuples()) or "none")
          + f" grew by {C.STEP_RATIO - 1:.0%} or more; "
          + (", ".join(f"{r.series} {r.growth_vs_year_ago:.2f}x" for r in down.itertuples()) or "none")
          + f" fell to {1 / C.STEP_RATIO:.2f}x or less. "
          + ("A clear step up in the base level: " + ", ".join(
              f"{r.series} from {pd.Timestamp(r.step_up_week):%d %b %Y} ({r.step_up_ratio:.2f}x)" for r in steps.itertuples())
             + "." if len(steps) else "No series shows a clear step up in its base level.")
          + " A year-ago ratio is missing where the current product version is younger than a year.", "",
          _md_table(pd.DataFrame({"Series": t2["series"], "Recent base": t2["recent_base"].map(_f),
                                  "vs year ago": t2["growth_vs_year_ago"].map(lambda v: _f(v, "{:.2f}x")),
                                  "vs spring last year": t2["growth_vs_spring"].map(lambda v: _f(v, "{:.2f}x")),
                                  "Step-up week": t2["step_up_week"].map(lambda v: _f(v, "{:%d %b %Y}"))})), ""]

    c = t3[t3["series"] == "Company"].set_index("month")
    one = [MONTHS[m - 1] for m in c.index[c["years"] == 1]]
    pk, lo = c["total_index"].idxmax(), c["total_index"].idxmin()
    L += ["## 3. Seasonality", "",
          f"Company total: the peak month is {MONTHS[pk - 1]} at {c.at[pk, 'total_index']:.2f}x an average week in "
          f"total sales but {c.at[pk, 'base_index']:.2f}x in base demand, so "
          + ("most of the peak is events (promotions and holiday weeks), not a higher base. "
             if c.at[pk, 'base_index'] - 1 < (c.at[pk, 'total_index'] - 1) / 2 else "the base rises too. ")
          + f"The weakest month is {MONTHS[lo - 1]} ({c.at[lo, 'total_index']:.2f}x). Base index for the forecast "
            f"months: " + ", ".join(f"{MONTHS[m - 1]} {c.at[m, 'base_index']:.2f}" for m in C.SPRING_MONTHS if m in c.index)
          + ". " + (f"Only one year of data for {', '.join(one)}, so those indices are one observation each."
                    if one else "Every month has at least two years of data."), ""]

    wk = [f"change_week{k}_pct" for k in range(1, C.POST_PROMO_WEEKS + 1)]
    dip = t4[(t4[wk] <= -10).any(axis=1) & (t4["runs_measured"] >= C.MIN_DISCOUNT_WEEKS)]
    few = t4[t4["runs_measured"] < C.MIN_DISCOUNT_WEEKS]["series"].tolist()
    L += ["## 4. Dip after promotion", "",
          f"{t4['runs_measured'].sum()} promo runs have a measurable non-event week after them. The typical series "
          f"sells {_f(t4['median_post_promo_change_pct'].median(), '{:+.0f}')}% vs its base before the promotion "
          "(median of the per-series medians). "
          + ("A clear dip (a week 10% or more below base), meaning part of the promo gain was demand pulled "
             "forward: " + ", ".join(f"{r.series} (" + ", ".join(f"week +{k} {_f(getattr(r, c), '{:+.0f}')}%" for k, c in
                                                             enumerate(wk, 1)) + ")" for r in dip.itertuples()) + "."
             if len(dip) else "No series shows a clear dip, so the promo uplift is not just demand pulled forward.")
          + (f" Too few measured promotions to judge: {', '.join(few)}." if few else "")
          + " Weeks after a promotion that are themselves events are not counted, and the base before the promotion "
            "is the reference, so a growing base makes the after-weeks look better than they are.", "",
          _md_table(pd.DataFrame({"Series": t4["series"], "Promo runs": t4["promo_runs"],
                                  "Measured": t4["runs_measured"],
                                  **{f"Week +{k}": t4[f"change_week{k}_pct"].map(lambda v: _f(v, "{:+.0f}%"))
                                     for k in range(1, C.POST_PROMO_WEEKS + 1)}})), ""]

    a = t5[(t5["region"] == "All") & (t5["weeks"] >= 5)]
    neg, pos = a.nsmallest(3, "median_change_pct"), a.nlargest(3, "median_change_pct")

    def pairs(d):
        return ", ".join(f"product {r.promo_product} on promo → product {r.other_product} {r.median_change_pct:+.0f}% "
                         f"(average {r.avg_change_pct:+.0f}%, {r.weeks} weeks)" for r in d.itertuples())
    L += ["## 5. Switching between products", "",
          f"When one product is on promotion (outside Nov–Dec), the other products in the same region sell a median "
          f"{_f(a['median_change_pct'].median(), '{:+.0f}')}% vs their nearby base weeks (median of the pair "
          f"medians). Biggest drops (possible switching): {pairs(neg[neg['median_change_pct'] < 0]) or 'none'}. "
          f"Biggest gains (bought together, or higher traffic in promo weeks): "
          f"{pairs(pos[pos['median_change_pct'] > 0]) or 'none'}. Medians are used because a few weeks with very "
          "high sales pull the averages up. Pairs with fewer than 5 weeks are left out; the full matrix per region "
          "is in the table.", ""]

    L += ["## 6. Regions", "",
          "Correlation of weekly units between regions (scaled per series and version) and share of spike weeks "
          f"that happen in the same week. Average across products: base weeks r = {t6['base_corr'].mean():.2f}, "
          f"event weeks r = {t6['event_corr'].mean():.2f}. After removing the trend (units ÷ the "
          f"{C.LEVEL_WINDOW}-week rolling level) it is r = {t6['base_corr_detrended'].mean():.2f} on base weeks and "
          f"{t6['event_corr_detrended'].mean():.2f} on event weeks, "
          + ("so much of the raw correlation is shared growth. "
             if t6["base_corr"].mean() - t6["base_corr_detrended"].mean() > 0.1 else
             "so it is not just shared growth: the regions move almost in step week to week. ")
          + f"{t6['spike_overlap_pct'].mean():.0f}% of spike weeks are shared. "
          + ("Spikes mostly happen in the same weeks across regions, so promotions and holidays are run "
             "company-wide. " if t6["spike_overlap_pct"].mean() >= 50 else
             "Spikes often happen in different weeks, so promotions differ by region. ")
          + ("Once detrended, base weeks move together less than event weeks: the regions share their events more "
             "than their week-to-week base noise." if t6["base_corr_detrended"].mean() < t6["event_corr_detrended"].mean()
             else "Once detrended, base weeks move together at least as much as event weeks."), "",
          _md_table(pd.DataFrame({"Product": t6["product"], "Regions": t6["region_a"] + "–" + t6["region_b"],
                                  "r base weeks": t6["base_corr"].map(lambda v: _f(v, "{:.2f}")),
                                  "r event weeks": t6["event_corr"].map(lambda v: _f(v, "{:.2f}")),
                                  "r base, detrended": t6["base_corr_detrended"].map(lambda v: _f(v, "{:.2f}")),
                                  "r event, detrended": t6["event_corr_detrended"].map(lambda v: _f(v, "{:.2f}")),
                                  "Spikes shared %": t6["spike_overlap_pct"].map(_f)})), ""]
    return "\n".join(L)


def write_analyses(t, out_dir):
    """Tables -> out_dir/tables, charts -> out_dir/analysis, findings -> out_dir/analysis_summary.md."""
    (out_dir / "tables").mkdir(exist_ok=True)
    (out_dir / "analysis").mkdir(exist_ok=True)
    paths = []
    for name, df in t.items():
        paths.append(out_dir / "tables" / f"{name}.csv")
        df.to_csv(paths[-1], index=False)
    analysis_charts(t, out_dir / "analysis")
    paths += sorted((out_dir / "analysis").glob("*.json"))
    paths.append(out_dir / "analysis_summary.md")
    paths[-1].write_text(analysis_summary(t), encoding="utf-8")
    return paths


# ============================================================ 5. outputs

def run(raw_file):
    """Whole pipeline in memory. Returns every table by name."""
    sheets = read_sheets(raw_file)
    merged = load_merged(sheets)
    quality_report(merged)
    clean_df = clean(merged)

    weekly = price_baseline(clean_df)
    disc_weeks, disc_summary = discount_analysis(weekly)

    df = add_events_and_base(clean_df, weekly)
    with warnings.catch_warnings():  # medians/correlations of empty windows (e.g. no year-ago weeks) are NaN by design
        warnings.simplefilter("ignore", RuntimeWarning)
        analyses = demand_analyses(df)

    series = load_series(df)
    bt, results = backtest(series, df)
    spring_bt = spring_folds(df, forecast_start(merged))
    results = add_spring_scores(results, spring_bt)

    ly = last_year(clean_df, series)
    season = season_factors(df)
    fc, selection = final_forecast(series, results, ly, season)
    results["is_chosen"] = results.set_index(["series", "method"]).index.isin(
        selection.set_index(["series", "method"]).index)
    events = events_summary(df, selection, disc_summary)
    print_summary(selection, results, disc_summary)
    print_below_last_year(selection, analyses["2_growth"], analyses["2_growth_rolling"])
    return dict(sheets=sheets, clean=df, disc_weeks=disc_weeks, disc_summary=disc_summary,
                profile=series_profile(clean_df), bt=bt, spring_bt=spring_bt, results=results, last_year=ly, fc=fc,
                selection=selection, events=events, analyses=analyses, season=season)


def tidy_table(r):
    """The one weekly table the app reads: cleaned data + event flags + base_units, plus each discount week's
    analysis (series with enough discount weeks)."""
    disc = r["disc_weeks"][KEYS + ["reference_price", "discount_pct", "band", "baseline_units", "uplift",
                                   "break_even_uplift", "revenue_change_pct", "kept_revenue"]]
    t = r["clean"].merge(disc, on=KEYS, how="left")
    t["is_discount_week"] = t["band"].notna()
    return t


def submission_table(fc, units_sheet):
    """The forecast laid out like the input 'Sales in unit' sheet: a Week column (same date format) and one column
    per series in the sheet's column order, integer units. A series that never sold gets 0."""
    wide = fc.pivot(index="week", columns="series", values="forecast_units")
    wide = wide.reindex(columns=[c for c in units_sheet.columns if c != "Week"], fill_value=0).astype(int)
    wide.index = wide.index.strftime(week_format(units_sheet["Week"]) or "%Y-%m-%d")
    return wide.rename_axis("Week").reset_index()


def series_summary(r):
    """One row per series: volume, share, steady vs spiky, price, discount record and the chosen forecast."""
    hist = r["clean"][~r["clean"]["is_forecast_period"]]
    s = r["profile"].copy()
    s["share"] = s["total_units"] / s["total_units"].sum()
    s["demand"] = np.where(s["cv"] < C.STEADY_CV, "steady", "spiky")
    rev = hist.assign(rev=hist["units"] * hist["price"]).dropna(subset=["price"]).groupby(SERIES)
    s = s.merge((rev["rev"].sum() / rev["units"].sum()).rename("avg_price").reset_index(), on=SERIES)
    dw = r["disc_weeks"].groupby("series").agg(discount_weeks=("week", "size"),
                                               discount_kept_revenue=("kept_revenue", "mean"))
    sel = r["selection"][["series", "method", "spring_base_mape", "rolling_base_mape", "rolling_mape", "spring_mape",
                          "spring_base_bias_pct", "rolling_base_bias_pct", "low_confidence", "off_baseline",
                          "ratio_to_baseline", "total_13w", "base_level_weekly", "season_factor_avg",
                          "event_weeks_pct"]]
    ev = r["events"][["series", "promo_note"] + [c for c in r["events"].columns if c.startswith("uplift_")]]
    price = r["fc"].groupby("series")["assumed_price"].first()
    return (s.merge(dw, on="series", how="left").merge(sel, on="series").merge(ev, on="series", how="left")
            .assign(assumed_price=lambda d: d["series"].map(price),
                    discount_weeks=lambda d: d["discount_weeks"].fillna(0).astype(int)))


def headline_metrics(r, raw_name):
    """Portfolio-level KPIs, headline facts and the per-series summary for the app."""
    clean_df, dw = r["clean"], r["disc_weeks"]
    hist = clean_df[~clean_df["is_forecast_period"]]
    fut = r["fc"]["week"]
    hol = dw["is_nov_dec"]
    return {
        "raw_file": raw_name, "series": int(hist.groupby(SERIES).ngroups),
        "history_start": hist["week"].min(), "history_end": hist["week"].max(),
        "history_weeks": int(hist["week"].nunique()), "forecast_start": fut.min(), "forecast_end": fut.max(),
        "horizon": C.HORIZON,
        "discount_weeks": len(dw), "discount_kept_revenue": dw["kept_revenue"].mean(),
        "discount_kept_by_band": dw.groupby("band", observed=True)["kept_revenue"].mean().to_dict(),
        "discount_kept_nov_dec": dw.loc[hol, "kept_revenue"].mean(), "discount_kept_rest": dw.loc[~hol, "kept_revenue"].mean(),
        "series_summary": json.loads(series_summary(r).to_json(orient="records", date_format="iso")),
    }


def check_outputs(fc, wide, units_sheet):
    """Fail loudly if the graded files are malformed: wide file mirrors the sales sheet and matches the long one."""
    fails = []
    if list(fc.columns) != ["week", "region", "product", "series", "forecast_units", "method", "assumed_price"]:
        fails.append(f"forecast_long columns {list(fc.columns)}")
    if fc.isna().any().any() or (fc["forecast_units"] < 0).any() or fc.duplicated(["series", "week"]).any():
        fails.append("forecast_long has blanks, negatives or duplicates")
    if list(wide.columns) != list(units_sheet.columns) or len(wide) != C.HORIZON:
        fails.append(f"forecast_submission shape/columns {wide.shape} {list(wide.columns)}")
    blank = units_sheet[units_sheet.drop(columns="Week").isna().all(axis=1)]["Week"].astype(str).tolist()
    if blank and wide["Week"].tolist() != blank[:C.HORIZON]:
        fails.append("forecast_submission weeks don't match the sheet's empty forecast weeks")
    values = wide.drop(columns="Week")
    if not values.sum().reindex(fc.groupby("series")["forecast_units"].sum().index).equals(
            fc.groupby("series")["forecast_units"].sum()):
        fails.append("forecast_submission totals differ from forecast_long")
    if fails:
        raise RuntimeError("Output check failed: " + "; ".join(fails))
    print(f"\nOutput check passed: forecast_submission {wide.shape[0]} weeks x {values.shape[1]} series, "
          f"columns and weeks as in the sales sheet; forecast_long {len(fc)} rows.")


def build(raw_file, out_dir, raw_name=None):
    """Run the pipeline on raw_file and write every file the app reads into out_dir. Returns the paths written."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prev_file = out_dir / "forecast_long.csv"
    prev = pd.read_csv(prev_file).groupby("series")["forecast_units"].sum() if prev_file.exists() else None
    r = run(raw_file)
    if prev is not None:
        s = r["selection"].set_index("series")
        cmp = pd.DataFrame({"method": s["method"], "previous_13w": prev, "new_13w": s["total_13w"]})
        cmp["change_pct"] = (cmp["new_13w"] / cmp["previous_13w"] - 1) * 100
        print("\n=== Change vs the previous forecast in this folder ===")
        print(cmp.round(1).to_string())
        print(f"Total: {prev.sum():,.0f} -> {s['total_13w'].sum():,.0f}")
    units_sheet = r["sheets"][C.SHEETS["units"]]
    wide = submission_table(r["fc"], units_sheet)
    check_outputs(r["fc"], wide, units_sheet)

    tidy = tidy_table(r)
    files = {"clean_data.parquet": tidy, "forecast_submission.csv": wide, "forecast_long.csv": r["fc"],
             "backtest_results.csv": r["results"], "backtest_forecasts.csv": r["bt"],
             "best_method.csv": r["selection"], "events_summary.csv": r["events"],
             "discount_summary.csv": r["disc_summary"]}
    written = []
    for name, df in files.items():
        path = out_dir / name
        df.to_parquet(path, index=False) if name.endswith(".parquet") else df.to_csv(path, index=False)
        written.append(path)
    written += write_analyses(r["analyses"], out_dir)
    metrics = out_dir / "metrics.json"  # last: the app treats its presence as "build complete"
    metrics.write_text(json.dumps(headline_metrics(r, raw_name or Path(raw_file).name), indent=2,
                                  default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    written.append(metrics)
    return written


def main():
    ap = argparse.ArgumentParser(description="Build the demand-planning outputs from an Excel file.")
    ap.add_argument("raw_file", help="Excel file with the sheets named in config.SHEETS")
    ap.add_argument("--out", default=C.OUTPUT, help="output folder (default: output/)")
    ap.add_argument("--name", help="file name to show in the app (default: the file's own name)")
    args = ap.parse_args()
    t0 = time.perf_counter()
    try:
        written = build(args.raw_file, args.out, args.name)
    except Exception as e:  # bad input file (or a bug): full traceback on stderr, one clear line for the app
        traceback.print_exc()
        print(f"ERROR: {e if isinstance(e, ValueError) else f'could not process the file ({type(e).__name__}: {e})'}")
        sys.exit(2)
    print(f"\npipeline done in {time.perf_counter() - t0:.0f}s. Files written:")
    for p in written:
        p = p.resolve()
        print(f"  {p.relative_to(C.ROOT) if p.is_relative_to(C.ROOT) else p}")


if __name__ == "__main__":
    main()
