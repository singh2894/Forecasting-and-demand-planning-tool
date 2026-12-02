"""Planning layer: champion forecast method, bias correction, safety stock and recommended order per series.

    python planning.py my_data.xlsx                          # all series -> output/planning_*.csv + .xlsx
    python planning.py my_data.xlsx --series "North 1" "South 2" --out some/folder

Reuses main.py's loading and cleaning (launch weeks, product versions, filled prices); everything else is its own,
so the existing forecast (forecast_submission.csv) is untouched. All settings: config.py, "planning layer" block.

Per series:
  1. Treatment (training data only): normal price and promo weeks, missing weeks filled, unexplained spikes capped,
     promo weeks replaced by a normal-sales estimate for the level methods. Every change is logged.
  2. Regime: training starts after the last structural break (new product version, long zero-sales gap, level shift).
  3. Rolling-origin backtest of 5 methods, each with and without a monthly seasonal index; champion = lowest error.
  4. Inventory: half bias correction, forecast-error safety stock, order = F x cf + safety stock.
"""
import argparse
import contextlib
import io
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

import config as C
import main as M

H = C.PLAN_HORIZON


# ============================================================ 1. data treatment

def load_history(raw_file):
    """{series: weekly frame (units, price, imputed, holiday)} on each series' latest product version, from main.py's
    cleaning (pre-launch weeks dropped, versions found, missing prices filled). Also returns the first forecast week."""
    with contextlib.redirect_stdout(io.StringIO()):  # main.py prints its own cleaning report
        merged = M.load_merged(M.read_sheets(raw_file))
        df = M.clean(merged)
    hist = df[~df["is_forecast_period"]].sort_values("week")
    out = {}
    for name, s in hist.groupby("series", sort=False):
        s = s[s["product_version"] == s["product_version"].iloc[-1]]
        out[name] = pd.DataFrame({"units": s["units"].astype(float).to_numpy(),
                                  "price": s["price"].astype(float).to_numpy(),
                                  "imputed": s["price_imputed"].astype(bool).to_numpy()},
                                 index=pd.DatetimeIndex(s["week"], name="week"))
        out[name]["holiday"] = M.is_holiday(out[name].index)
    return dict(sorted(out.items())), M.forecast_start(merged)


def _log(log, series, week, what, old, new):
    if log is not None:
        log.append(dict(series=series, week=week, adjustment=what, old=old, new=new))


def fill_missing(d, series=None, log=None):
    """Missing units -> time interpolation; missing prices -> nearest earlier (else later) price."""
    d = d.copy()
    for col, filled in (("units", d["units"].interpolate(method="time", limit_direction="both")),
                        ("price", d["price"].ffill().bfill())):
        for w in d.index[d[col].isna()]:
            _log(log, series, w, f"missing {col} filled", np.nan, round(filled[w], 2))
        d[col] = filled
    return d


def flag_promos(d):
    """Normal price per week = main.py's reference price (median of prices >= PROMO_THRESHOLD x the median) over the
    previous NORMAL_PRICE_WEEKS weeks (the first NORMAL_PRICE_WEEKS weeks while fewer than 4 precede). Promo = price
    below PROMO_THRESHOLD x normal price; imputed prices never count. Returns (promo flags, normal price per week,
    normal price to plan with = the same rule on the last NORMAL_PRICE_WEEKS weeks)."""
    p = d["price"]
    normal = pd.Series([M.reference_price(p.iloc[max(0, i - C.NORMAL_PRICE_WEEKS):i] if i >= 4
                                          else p.iloc[:C.NORMAL_PRICE_WEEKS]) for i in range(len(p))], d.index)
    promo = (p < C.PROMO_THRESHOLD * normal) & ~d["imputed"]
    return promo, normal, M.reference_price(p.iloc[-C.NORMAL_PRICE_WEEKS:])


def cap_spikes(d, promo, series=None, log=None):
    """Cap non-promo, non-holiday weeks above SPIKE_CAP x the centred SMOOTH_WEEKS rolling median of non-promo
    units (promotions and Christmas explain their own spikes)."""
    level = d["units"].where(~promo).rolling(C.SMOOTH_WEEKS, center=True, min_periods=2).median()
    cap = C.SPIKE_CAP * level
    hit = ~promo & ~d["holiday"] & (d["units"] > cap) & cap.notna()
    for w in d.index[hit]:
        _log(log, series, w, "spike capped", d.at[w, "units"], round(cap[w], 1))
    return d["units"].where(~hit, cap)


def season_index(units, promo):
    """Monthly seasonal index from normal-price weeks: month mean of units / centred SEASON_TREND_WEEKS rolling
    median (detrended, so it survives level shifts), months with < 2 weeks -> 1.0, clipped to [0.5, 2].
    ponytail: one prior year at most, so each month rests on ~4 weeks; treat it as a hint, the backtest decides."""
    u = units.where(~promo)
    ratio = (u / u.rolling(C.SEASON_TREND_WEEKS, center=True, min_periods=5).median()).dropna()
    by_month = ratio.groupby(ratio.index.month)
    idx = by_month.mean().where(by_month.size() >= 2)
    return idx.reindex(range(1, 13)).fillna(1.0).clip(0.5, 2.0)


def replace_promos(units, promo, idx, series=None, log=None):
    """Promo weeks -> deseasonalised median of non-promo weeks within +-PROMO_FILL_WEEKS, times the week's index
    (all non-promo weeks if none are that close). The level methods train on this."""
    f = idx.reindex(units.index.month).to_numpy()
    deseason = (units / f).where(~promo)
    out = units.copy()
    for i in np.flatnonzero(promo.to_numpy()):
        near = deseason.iloc[max(0, i - C.PROMO_FILL_WEEKS): i + C.PROMO_FILL_WEEKS + 1].dropna()
        base = near.median() if len(near) else deseason.median()
        if pd.notna(base):
            out.iloc[i] = base * f[i]
            _log(log, series, units.index[i], "promo week -> normal-sales estimate", units.iloc[i], round(out.iloc[i], 1))
    return out


def regime_start(d, promo, series=None, log=None):
    """Index of the first week after the last structural break: end of a long zero-sales gap (GAP_WEEKS+) or a level
    shift (single changepoint in non-promo, non-holiday log units, SHIFT_RATIO+ change). New product versions are
    already cut off by load_history. ponytail: one level shift per series; binary segmentation if several matter."""
    start, why = 0, []
    zero = (d["units"] == 0).to_numpy()
    run = 0
    for i, z in enumerate(zero):
        run = run + 1 if z else 0
        if run >= C.GAP_WEEKS and (i + 1 == len(zero) or not zero[i + 1]):
            start, why = i + 1, [f"gap of {run} zero weeks"]
    normal = (~promo & ~d["holiday"]).to_numpy()
    pos = np.flatnonzero(normal)
    split = M._split(np.log1p(d["units"].to_numpy()[normal]), C.SHIFT_MIN_WEEKS)
    if split is not None:
        t, diff, gain = split
        if gain >= C.SHIFT_MIN_GAIN and abs(diff) >= np.log(C.SHIFT_RATIO) and pos[t] > start:
            start, why = int(pos[t]), [f"level shift x{np.exp(diff):.2f}"]
    if start:
        _log(log, series, d.index[start], "training starts here (" + why[0] + ")", np.nan, np.nan)
    return start


def treat(d, series=None, log=None):
    """All treatment on one training frame. Returns the frame with promo, normal_price, capped units, level units
    (promos replaced), the seasonal index and the normal price to plan with."""
    d = fill_missing(d, series, log)
    promo, normal, planned = flag_promos(d)
    d = d.assign(promo=promo, normal_price=normal)
    d["capped"] = cap_spikes(d, promo, series, log)
    idx = season_index(d["capped"], promo)
    d["level"] = replace_promos(d["capped"], promo, idx, series, log)
    return d, idx, planned


# ============================================================ 2. forecasting methods

def variants():
    """Method labels to run: 'ses' (no seasonal index) and/or 'ses+season'. Seasonal naive is seasonal by itself."""
    out = []
    for m in C.PLAN_METHODS:
        if m == "seasonal_naive":
            out.append(m)
            continue
        if C.SEASONAL_MODE in ("auto", "off"):
            out.append(m)
        if C.SEASONAL_MODE in ("auto", "on"):
            out.append(m + "+season")
    return out


def forecast(label, d, idx, future, planned_price):
    """H-week forecast (non-negative) for future weeks at the planned price, or None if the method can't run.
    Level methods (seasonal naive, SES, damped Holt) use promo-adjusted units; price regression and ARIMAX use capped
    units with log price and a holiday dummy as inputs. '+season' divides by the monthly index before fitting and
    multiplies it back on the forecast."""
    method, seasonal = label.split("+")[0], label.endswith("+season")
    h = len(future)
    s_hist = idx.reindex(d.index.month).to_numpy() if seasonal else np.ones(len(d))
    s_fut = idx.reindex(future.month).to_numpy() if seasonal else np.ones(h)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if method == "seasonal_naive":  # same week last year
                y = d["level"].to_numpy()
                if len(y) < C.PLAN_SEASON or h > C.PLAN_SEASON:
                    return None
                f = y[len(y) - C.PLAN_SEASON + np.arange(h)]
            elif method in ("ses", "holt_damped"):
                y = d["level"].to_numpy() / s_hist
                trend = dict(trend="add", damped_trend=True) if method == "holt_damped" else {}
                if len(y) < (10 if trend else 4):
                    return None
                f = ExponentialSmoothing(y, initialization_method="estimated", **trend).fit().forecast(h) * s_fut
            elif method in ("price_regression", "arimax"):
                y = np.log1p(d["capped"].to_numpy() / s_hist)
                x = pd.DataFrame({"log_price": np.log(d["price"].to_numpy()), "holiday": d["holiday"].astype(float)},
                                 index=d.index)
                x = x.loc[:, x.nunique() > 1]  # a constant column is collinear with the intercept
                fx = pd.DataFrame({"log_price": np.log(planned_price), "holiday": M.is_holiday(future).astype(float)},
                                  index=future)[x.columns]
                if method == "price_regression":  # OLS: log1p(units) ~ 1 + log price + holiday
                    X = np.column_stack([np.ones(len(y)), x.to_numpy()])
                    beta = np.linalg.lstsq(X, y, rcond=None)[0]
                    f = np.expm1(np.column_stack([np.ones(h), fx.to_numpy()]) @ beta) * s_fut
                else:
                    res = SARIMAX(y, exog=x.to_numpy() if x.shape[1] else None, order=C.ARIMAX_ORDER,
                                  trend="c").fit(disp=False)
                    f = np.expm1(res.forecast(h, exog=fx.to_numpy() if x.shape[1] else None)) * s_fut
            else:
                raise ValueError(label)
    except (np.linalg.LinAlgError, ValueError):
        return None
    f = np.clip(np.asarray(f, float), 0, None)
    return f if np.isfinite(f).all() else None


# ============================================================ 3. rolling-origin backtest + champion

def backtest(name, d):
    """Rows (window, method, week, actual, forecast, scored) for up to PLAN_WINDOWS H-week windows, the latest ending
    at the last week, every PLAN_STEP weeks back, each with >= PLAN_MIN_TRAIN post-break weeks before it. Each window
    is treated, fitted and forecast on the weeks before it only. The break date itself comes from the full history
    (like main.py's product versions): it decides which weeks are comparable, it never feeds a forecast value."""
    n = len(d)
    promo_all, _, _ = flag_promos(fill_missing(d))
    r = regime_start(fill_missing(d), promo_all)
    origins = [o for o in range(n - H, -1, -C.PLAN_STEP)[:C.PLAN_WINDOWS] if o - r >= C.PLAN_MIN_TRAIN]
    short = not origins  # e.g. a new product version: shorter windows that end at the last week
    if short:
        origins = list(range(n - C.SHORT_MIN_TEST, r + C.SHORT_MIN_TRAIN - 1, -C.SHORT_STEP))
    rows = []
    for k, o in enumerate(sorted(origins)):
        train, test = d.iloc[:o], d.iloc[o:o + H]
        assert train.index.max() < test.index.min(), f"leakage in {name} window {k}"
        t, idx, planned = treat(train)  # seasonal index and normal price: whole version history before the window
        t = t.iloc[r:]                 # the models: post-break weeks only
        scored = ~(test["price"] < C.PROMO_THRESHOLD * planned) | test["imputed"] | C.SCORE_PROMO_WEEKS
        for label in variants():
            f = forecast(label, t, idx, test.index, planned)
            if f is not None:
                rows += [dict(series=name, window=k, short=short, train_end=train.index.max(),
                              window_start=test.index.min(), method=label, week=w, actual=a, forecast=fc,
                              scored=bool(sc), holiday=bool(hol))
                         for w, a, fc, sc, hol in zip(test.index, test["units"], f, scored, test["holiday"])]
    return pd.DataFrame(rows)


def score(bt):
    """Per series and method: error (mean over windows of MAPE, or WAPE for a window with a zero-sales week; without
    Nov-Dec weeks unless CHAMPION_HOLIDAY_WEEKS),
    bias = (sum forecast - sum actual) / sum actual, windows; eligible = forecast in every window (only those can be
    champion: seasonal naive needs PLAN_SEASON weeks of history, so it misses the early windows)."""
    s = bt[bt["scored"] & bt["actual"].notna()]
    e = s if C.CHAMPION_HOLIDAY_WEEKS else s[~s["holiday"]]

    def window_error(g):
        a, f = g["actual"], g["forecast"]
        if (a == 0).any():
            return pd.Series({"error": (a - f).abs().sum() / a.sum() if a.sum() else np.nan, "metric": "WAPE"})
        return pd.Series({"error": ((a - f).abs() / a).mean(), "metric": "MAPE"})

    w = e.groupby(["series", "method", "window"]).apply(window_error, include_groups=False).reset_index()
    agg = w.groupby(["series", "method"]).agg(error=("error", "mean"), windows=("window", "nunique"),
                                              wape_windows=("metric", lambda m: int((m == "WAPE").sum())))
    sums = s.groupby(["series", "method"])[["forecast", "actual"]].sum()
    agg["bias"] = sums["forecast"] / sums["actual"] - 1
    agg = agg.reset_index()
    agg["eligible"] = agg["windows"] == agg.groupby("series")["windows"].transform("max")  # ran in every window
    return agg


def champion(name, scores):
    """(method, how): manual override, else lowest backtest error, else FALLBACK_METHOD (no usable window)."""
    if name in C.METHOD_OVERRIDE:
        return C.METHOD_OVERRIDE[name], "manual override"
    s = scores[(scores["series"] == name) & scores["eligible"]].dropna(subset=["error"])
    if s.empty:
        return C.FALLBACK_METHOD, "fallback: too short to backtest"
    return s.loc[s["error"].idxmin(), "method"], "lowest backtest error"


# ============================================================ 4. inventory

def inventory(F, bt_chosen, service_level=C.SERVICE_LEVEL, sigma_mode=C.SIGMA_MODE, fallback_sigma=np.nan):
    """Half bias correction, forecast-error safety stock and the recommended order.
    bias = (sum f - sum a) / sum a;  cf_full = 1/(1+bias) capped to CF_CAP;  cf = 1 + (cf_full - 1) / 2
    residuals res = actual - forecast x cf;  sigma_week = sqrt(mean(res^2))
    safety = z x sigma_week x sqrt(H), or ("total") z x std of the per-window H-week total errors
    order = max(0, F x cf + safety) = F + bias_fix_units + safety_stock."""
    z = C.Z_BY_SERVICE[service_level]
    s = bt_chosen[bt_chosen["scored"] & bt_chosen["actual"].notna()] if len(bt_chosen) else bt_chosen
    if len(s) and s["actual"].sum() > 0:
        bias = s["forecast"].sum() / s["actual"].sum() - 1
        cf_full = np.clip(1 / (1 + bias) if bias > -1 else np.inf, *C.CF_CAP)
        cf = 1 + (cf_full - 1) / 2
        res = s["actual"] - s["forecast"] * cf
        sigma_week = float(np.sqrt((res ** 2).mean()))
        totals = res.groupby(s["window"]).sum() * H / s.groupby("window").size()  # scaled to H weeks
        sigma_h = totals.std(ddof=1) if sigma_mode == "total" and len(totals) >= 2 else sigma_week * np.sqrt(H)
    else:  # no backtest: no correction; sigma from the weekly spread of normal weeks (flagged by the caller)
        bias, cf, sigma_week = np.nan, 1.0, fallback_sigma
        sigma_h = fallback_sigma * np.sqrt(H)
    safety = z * sigma_h
    bias_fix = F * cf - F
    return dict(bias=bias, cf=cf, bias_fix_units=bias_fix, sigma_week=sigma_week, service_level=service_level, z=z,
                safety_stock=safety, order=max(0.0, F + bias_fix + safety))


def variability(d, promo):
    """CV = std / mean of weekly units, all weeks and without promo weeks, and its bucket (on all weeks)."""
    cv = d["units"].std() / d["units"].mean()
    ex = d["units"][~promo]
    cv_ex = ex.std() / ex.mean() if len(ex) > 1 else np.nan
    lo, hi = C.CV_BUCKETS
    return dict(cv=cv, cv_ex_promo=cv_ex, variability="steady" if cv < lo else "moderate" if cv <= hi else "spiky")


# ============================================================ 5. run + outputs

def plan_series(job):
    """(result row, backtest rows, adjustment log) for one series. job = (name, weekly frame, future weeks)."""
    name, d, future = job
    log = []
    bt = backtest(name, d)
    sc = score(bt) if len(bt) else pd.DataFrame(columns=["series", "method", "error", "bias", "windows", "eligible"])
    method, how = champion(name, sc)
    t, idx, planned = treat(d, name, log)
    r = regime_start(t, t["promo"], name, log)
    f = forecast(method, t.iloc[r:], idx, future, planned)
    flags = [how] + (["short backtest windows: low confidence"] if len(bt) and bt["short"].iloc[0] else [])
    if f is None:  # champion can't run on the full regime (should not happen; method ran in every window)
        method, f = C.FALLBACK_METHOD, forecast(C.FALLBACK_METHOD, t.iloc[r:], idx, future, planned)
        flags.append(f"champion failed on full history, {method} used")
    normal = t.iloc[r:].loc[~t["promo"].iloc[r:], "units"]
    inv = inventory(float(f.sum()), bt[bt["method"] == method] if len(bt) else bt,
                    fallback_sigma=normal.std() if not len(bt) else np.nan)
    if not len(bt):
        flags.append("sigma from weekly spread of normal weeks (no backtest)")
    m = sc[(sc["series"] == name) & (sc["method"] == method)]
    if len(m) and m["windows"].iloc[0] < 3 and not bt["short"].iloc[0]:
        flags.append(f"only {int(m['windows'].iloc[0])} backtest window(s) after the break: low confidence")
    region, product = M.split_series(name)
    row = dict(region=region, product=int(product), series=name, chosen_method=method, authorized=True,
               backtest_error=m["error"].iloc[0] if len(m) else np.nan,
               error_metric=("WAPE" if len(m) and m["wape_windows"].iloc[0] else "MAPE") if len(m) else "",
               windows=int(m["windows"].iloc[0]) if len(m) else 0, training_from=t.index[r].date(),
               planned_price=round(planned, 2), horizon_forecast_F=float(f.sum()), **inv,
               **variability(t.iloc[r:], t["promo"].iloc[r:]), flags="; ".join(flags))
    return row, bt, log


def plan(raw_file, only=None):
    """(results, method scores, backtest rows, adjustment log). only: list of series names to run.
    Series run in parallel (ARIMAX fits are the slow part); results are identical to a plain loop."""
    hist, start = load_history(raw_file)
    future = pd.date_range(start, periods=H, freq="7D")
    jobs = [(name, d, future) for name, d in hist.items() if not only or name in only]
    with ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as pool:  # same cap as main.py
        out = list(pool.map(plan_series, jobs))
    res = pd.DataFrame([row for row, _, _ in out])
    bt = pd.concat([b for _, b, _ in out if len(b)], ignore_index=True)
    sc_all = score(bt)
    sc_all["chosen"] = sc_all.set_index(["series", "method"]).index.isin(
        res.set_index(["series", "chosen_method"]).index)
    return res, sc_all, bt, pd.DataFrame([e for _, _, log in out for e in log])


def with_totals(res):
    total = {c: res[c].sum() for c in ["horizon_forecast_F", "bias_fix_units", "safety_stock", "order"]}
    return pd.concat([res, pd.DataFrame([dict(series="TOTAL", **total)])], ignore_index=True)


def write(res, scores, bt, log, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    table = with_totals(res)
    files = {"planning_methods.csv": scores, "planning_backtest.csv": bt, "planning_adjustments.csv": log}
    for f, df in files.items():
        df.to_csv(out_dir / f, index=False)
    with pd.ExcelWriter(out_dir / "planning_results.xlsx") as xl:
        for sheet, df in (("results", table), ("methods", scores), ("adjustments", log)):
            df.to_excel(xl, sheet_name=sheet, index=False)
    table.to_csv(out_dir / "planning_results.csv", index=False)  # last: its presence means "planning complete"
    return [*files, "planning_results.xlsx", "planning_results.csv"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("raw_file")
    ap.add_argument("--series", nargs="*", help='only these series, e.g. "North 1" "South 2"')
    ap.add_argument("--out", default=str(C.OUTPUT))
    a = ap.parse_args()
    res, scores, bt, log = plan(a.raw_file, a.series)
    pd.set_option("display.width", 250)
    print("\n=== Backtest per method (error = mean over windows; bias separate) ===")
    print(scores.round(3).to_string(index=False))
    cols = ["series", "chosen_method", "backtest_error", "windows", "horizon_forecast_F", "bias", "cf",
            "bias_fix_units", "sigma_week", "service_level", "safety_stock", "order", "cv", "variability", "flags"]
    print("\n=== Plan ===")
    print(with_totals(res)[cols].round(3).to_string(index=False))
    print(f"\n{len(log)} adjustments logged. Wrote: " + ", ".join(write(res, scores, bt, log, a.out)) + f" -> {a.out}")


if __name__ == "__main__":
    main()
