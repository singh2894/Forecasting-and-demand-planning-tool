"""Acceptance checks for planning.py.  python test_planning.py my_data.xlsx ["North 1" "South 2" ...]"""
import sys

import numpy as np
import pandas as pd

import planning as P


def test_wape_on_zero_weeks():
    """A window with a zero-sales week is scored with WAPE, one without with MAPE."""
    bt = pd.DataFrame(dict(series="s", method="m", window=[0, 0, 1, 1], actual=[0.0, 10, 10, 10],
                           forecast=[2.0, 8, 12, 10], scored=True, holiday=False))
    s = P.score(bt).iloc[0]
    wape, mape = (2 + 2) / 10, (0.2 + 0.0) / 2
    assert s["wape_windows"] == 1 and np.isclose(s["error"], (wape + mape) / 2), s


def test_on_data(raw_file, series):
    res, scores, bt, _ = P.plan(raw_file, series)
    # no leakage: every window trains on weeks strictly before it
    assert (bt["train_end"] < bt["window_start"]).all() and (bt["week"] >= bt["window_start"]).all()
    # non-negative forecasts, backtest and final
    assert (bt["forecast"] >= 0).all() and (res["horizon_forecast_F"] >= 0).all()
    # WAPE exactly where a scored (champion-error) test week has zero sales
    zero = bt[bt["scored"] & ~bt["holiday"]].groupby(["series", "method", "window"])["actual"].apply(lambda a: (a == 0).any())
    assert (zero.groupby(["series", "method"]).sum() == scores.set_index(["series", "method"])["wape_windows"]).all()
    # order = F + bias_fix_units + safety_stock
    assert np.allclose(res["horizon_forecast_F"] + res["bias_fix_units"] + res["safety_stock"], res["order"])
    # service level 90 -> 95 -> 98 raises safety stock
    for _, r in res.iterrows():
        chosen = bt[(bt["series"] == r["series"]) & (bt["method"] == r["chosen_method"])]
        ss = [P.inventory(r["horizon_forecast_F"], chosen, lvl)["safety_stock"] for lvl in (0.90, 0.95, 0.98)]
        assert ss[0] < ss[1] < ss[2], (r["series"], ss)
    return res


if __name__ == "__main__":
    test_wape_on_zero_weeks()
    res = test_on_data(sys.argv[1], sys.argv[2:] or None)
    print(f"All acceptance checks passed on {len(res)} series.")
