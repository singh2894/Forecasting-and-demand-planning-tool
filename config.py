"""All settings for the demand-planning pipeline (main.py) and the app (app.py). One source of truth."""
from pathlib import Path

# ------------------------------------------------------------------ paths
ROOT = Path(__file__).parent
OUTPUT = ROOT / "output"                # default output folder of `python main.py <file>`
UPLOADS = OUTPUT / "uploads"            # the app's results: one folder per uploaded file (content hash)

# Files main.py writes to an output folder. metrics.json is written last: its presence means "build complete".
OUTPUT_FILES = ["clean_data.parquet", "forecast_submission.csv", "forecast_long.csv", "backtest_results.csv",
                "backtest_forecasts.csv", "best_method.csv", "events_summary.csv", "discount_summary.csv",
                "metrics.json"]

# ------------------------------------------------------------------ input format
SHEETS = {"units": "Sales in unit", "price": "Prices in Euro"}   # each: a Week column + one column per "Region Product"
WEEK_FORMATS = ["%Y-%m-%d", "%d.%m.%Y", "%d/%m/%Y", "%m/%d/%Y", "%Y/%m/%d", "%d-%m-%Y"]  # text weeks; first match wins

# ------------------------------------------------------------------ data checks and cleaning
# The forecast weeks are the trailing block of weeks with no data in the file (2022-04-11 .. 2022-07-04 for the
# bundled dataset); they are detected, not set here, so uploaded files with other dates work too.
SPIKE_FACTOR = 3.0              # unit spike: > 3x the series' median non-zero units
PRICE_BAND = (0.5, 1.5)         # odd price: outside 50%-150% of the series' median price
SIMILAR_UNITS = 0.5             # missing price fallback: nearest week with units within +-50%
# Product versions are found in the data: a lasting price-regime break in a series starts "v2" when
VERSION_MIN_WEEKS = 8           # both sides have at least 8 priced weeks,
VERSION_PRICE_RATIO = 1.5       # the median price changes by 1.5x or more (up or down),
VERSION_MIN_GAIN = 0.30         # and the split explains at least 30% of the price variation
STEADY_CV = 0.7                 # CV (std/mean of weekly units) below this = steady, else spiky

# ------------------------------------------------------------------ discounts
DISCOUNT_THRESHOLD = 0.90       # price below 90% of the regular (reference) price = discount week
DISCOUNT_BANDS = [0.10, 0.35, 0.55, 1.0]
DISCOUNT_BAND_LABELS = ["moderate (10-35%)", "strong (35-55%)", "deep (>55%)"]
BASELINE_DAYS = 5 * 7           # baseline units: median of regular weeks within +-5 weeks
MIN_DISCOUNT_WEEKS = 3          # series with fewer discount weeks get no discount analysis
HOLIDAY_MONTHS = [11, 12]       # Nov-Dec: holiday season
PROMO_PLAN_NEAR = 0.10          # promotion planner: uplift from past discount weeks within +-10 points of the planned depth

# ------------------------------------------------------------------ chart colours (main.py charts and app.py)
# Categorical slots in fixed order, checked for colour-blind separation (dataviz validator, light mode).
CHART_COLORS = ["#009688", "#f47230", "#6a4ce2", "#f2a600", "#257de0", "#ee7fac", "#008a17", "#ec4647"]
CHART_NEUTRAL = "#9aa1a9"       # "other" / reference lines
CHART_INK = "#374151"           # actual sales line, text
CHART_DIVERGING = [[0, "#e8590c"], [0.5, "#f3f4f4"], [1, "#00796b"]]  # below normal / normal / above normal

# ------------------------------------------------------------------ demand analyses (descriptive; output/tables,
# output/analysis, output/analysis_summary.md). They read the cleaned data and change nothing in the forecast.
LEVEL_WINDOW = 9                # rolling level: centred 9-week median of units
SPIKE_RATIO = 1.8               # spike week: units above 1.8x the rolling level
GROWTH_WEEKS = 8                # growth: 8-week rolling median of base units; last 8 weeks vs a year earlier
SPRING_MONTHS = [4, 5, 6, 7]    # growth: also vs Apr-Jul of the year before the last history week
STEP_MIN_WEEKS = 8              # step-up: single changepoint in base units with >= 8 weeks each side,
STEP_RATIO = 1.2                # reported when the later base median is >= 1.2x the earlier one
PRE_PROMO_WEEKS = 4             # dip after promo: base level = median of the 4 base weeks before the promo run,
POST_PROMO_WEEKS = 2            # compared with each of the 1-2 (non-event) weeks after it

# ------------------------------------------------------------------ forecasting
METHODS = ["naive", "ses", "holt_damped", "seasonal", "arimax"]   # the five methods the brief names
HORIZON = 13                    # forecast weeks
FUTURE_PRICE = "reference"      # future price: "reference" (regular price, no promotions), "last", or a number in EUR
SEASON = 52                     # weeks per year
LEVEL_WEEKS = 8                 # current level: median of the base line's last 8 weeks (the most recent weeks)
SEASONAL_SHRINK = 0.25          # seasonal method: company base month index shrunk to a quarter of its distance from 1.0
NOT_FINAL = ["naive"]           # never the final method (carries one week forward); the next-best is used instead
FALL_LIMIT = 0.25               # base line (8-week rolling median) fell more than 25% over the last HORIZON weeks:
FALL_METHOD = "seasonal"        # use this method instead of the best-scoring one
ARIMAX_ORDER = (1, 0, 0)        # SARIMAX order; exogenous = log price, target = log1p(units)
MIN_VERSION_WEEKS = 10          # model only the latest product version if it has at least this many weeks

# Backtest and method selection
TEST_WEEKS = 26                 # rolling backtest window: last 26 actual weeks
STEP = 4                        # weeks between backtest forecast origins
MIN_TRAIN = 8                   # short series shrink the test window to keep this much history
SPRING_FOLD_WEEKS_BACK = 53     # same-season fold: train up to 53 weeks before the forecast start
SPRING_FOLD_SHIFTS = [0]        # same-season fold(s): that train end shifted by these weeks (bundled data: train
SPRING_SELECT_SHIFTS = [0]      # to 2021-04-05, forecast 2021-04-12..2021-07-05); folds the method choice uses
SPRING_WEIGHT = 0.70            # selection score = 70% same-season + 30% rolling MAPE, both on base weeks only
# Base vs events: promo weeks (the discount analysis' discount flag) and HOLIDAY_MONTHS weeks are events; the
# models forecast base (regular-price, non-holiday) demand and are scored on base weeks.

# Short new product version and sanity flag
SHORT_VERSION_WEEKS = 26        # latest product version shorter than this: unstable base, low confidence, and
SHORT_VERSION_METHOD = "seasonal"   # forecast = current level x seasonal factor (too short to backtest)
BASELINE_TOLERANCE = 0.30       # flag a 13-week total more than +-30% from 13 x the recent base median

# ------------------------------------------------------------------ planning layer (planning.py): champion + inventory
# A separate layer on the same cleaned data: its own backtest, champion method, bias correction, safety stock and
# recommended order per series. It writes planning_*.csv/.xlsx and never changes forecast_submission.csv.
PLAN_HORIZON = 13               # H: forecast and test-window length in weeks (use 3 for monthly data)
PLAN_SEASON = 52                # periods per year (12 for monthly data)
SERVICE_LEVEL = 0.95            # target service level for safety stock
Z_BY_SERVICE = {0.90: 1.28, 0.95: 1.65, 0.98: 2.05}
SEASONAL_MODE = "auto"          # "auto": each method with and without the seasonal index, keep the better; "on"; "off"
SEASON_TREND_WEEKS = 13         # seasonal index = month mean of units / centred 13-week rolling median (detrended)
SMOOTH_WEEKS = 5                # centred rolling median that spikes are judged against
SPIKE_CAP = 2.5                 # a non-promo, non-holiday week above 2.5x that median is capped to it
PROMO_THRESHOLD = 0.90          # promo week: price below 90% of the normal price
NORMAL_PRICE_WEEKS = 26         # normal price = median price of the previous 26 non-promo weeks
PROMO_FILL_WEEKS = 6            # promo week -> deseasonalised median of non-promo weeks within +-6 weeks, reseasonalised
GAP_WEEKS = 4                   # long gap: >= 4 consecutive zero-sales weeks; training starts after it
SHIFT_MIN_WEEKS = 13            # level shift: single changepoint in non-promo log units, >= 13 weeks each side,
SHIFT_RATIO = 1.5               # accepted if the median changes by 1.5x or more (up or down)
SHIFT_MIN_GAIN = 0.15           # and the split removes >= 15% of the deviation (sales are noisier than prices)
PLAN_METHODS = ["seasonal_naive", "ses", "holt_damped", "price_regression", "arimax"]
PLAN_WINDOWS = 9                # rolling-origin test windows (most recent first), one every PLAN_STEP weeks
PLAN_STEP = 4
PLAN_MIN_TRAIN = 13             # a window needs at least this many post-break weeks before it
SHORT_MIN_TRAIN = 8             # series with no such window (a new product version): short windows instead, >= 8
SHORT_MIN_TEST = 4              # training weeks and >= 4 test weeks, every SHORT_STEP weeks; flagged low confidence
SHORT_STEP = 2
SCORE_PROMO_WEEKS = False       # score only non-promo test weeks (the plan assumes no promotions)
CHAMPION_HOLIDAY_WEEKS = False  # champion error without Nov-Dec weeks (the plan has none; walk-forward: more accurate);
                                # bias and sigma keep them (walk-forward: dropping them made the correction worse)
FALLBACK_METHOD = "ses"         # series too short even for the short windows
METHOD_OVERRIDE = {}            # manual champion per series, e.g. {"North 1": "ses+season"}
CF_CAP = (0.5, 2.0)             # full bias-correction factor is capped to this range; half of it is applied
SIGMA_MODE = "total"            # "total": std of per-window H-week total errors (default: weekly errors are
                                # autocorrelated; walk-forward coverage 50% vs 33%); "weekly": sigma_week x sqrt(H)
CV_BUCKETS = (0.40, 0.80)       # CV < 0.40 steady, 0.40-0.80 moderate, > 0.80 spiky
