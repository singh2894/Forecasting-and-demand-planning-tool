# Forecasting and Demand Planning

Upload a workbook of weekly sales and prices per region and product, and get the data cleaned, described, the discounts analysed, six demand analyses, five forecasting methods backtested, and a 13-week forecast per series. The repository holds code only: no data. Each user brings their own file.

## Run

```
pip install -r requirements.txt
streamlit run app.py               # open the app and upload a workbook
python main.py my_data.xlsx        # or run the pipeline without the app (writes output/)
```

## Structure

```
config.py               all settings: input format, cleaning rules, discount bands, analyses, methods, horizon, chart colours
main.py                 the pipeline as functions: load + clean -> describe -> discounts -> analyses -> backtest + forecast
app.py                  Streamlit app: upload, then view the results (runs main.py on each upload; fits no models itself)
requirements.txt
.streamlit/config.toml  app theme
```

For each workbook the pipeline writes one folder (`output/` from the command line, `output/uploads/<hash>/` from the app, never committed):

```
forecast_submission.csv   the forecast, laid out like the "Sales in unit" sheet: Week + one column per series
forecast_long.csv         the same forecast: week, region, product, series, forecast_units, method, assumed_price
clean_data.parquet        the tidy weekly table with all flags, base_units and each discount week's analysis
backtest_results.csv      base-week and all-weeks MAPE and bias per series and method, score
backtest_forecasts.csv    every past forecast vs actual (backtest chart)
best_method.csv           chosen method, accuracy, current level, guards and flags per series
events_summary.csv        per series: event weeks and the promo uplift by discount depth
discount_summary.csv      uplift vs break-even per series and discount depth
tables/, analysis/        the six demand analyses: one CSV and one chart (JSON) each
analysis_summary.md       plain-English finding per analysis
metrics.json              headline numbers and the per-series summary (written last: "build complete")
```
## The app

The app opens empty: **Upload file** (an Excel file with sheets "Sales in unit" and "Prices in Euro", a Week column and one column per "Region Product"; any number of regions, products and weeks, trailing empty weeks = the forecast horizon). An upload runs the pipeline once per file (stored by content hash); a file in the wrong format shows an error and the current view stays. "Change file" in the top bar switches files. Eight steps in the sidebar:

1. **Upload & overview** (Region / Product filters, each with "All"): units sold, revenue, average selling price, best product by volume; weekly sales trend with the forecast, sales by product, North vs South; three findings for the selection.
2. **Demand explorer:** answers to six questions (change over time, stable and volatile products, seasonal peaks, North vs South, launches and withdrawals); with the same filters: weekly sales, actual vs expected (normal) demand, product comparison, regional comparison, seasonal pattern by month, volatility table.
3. **Data quality:** per series: history, pre-launch weeks dropped, zero weeks, launch gap, filled-in prices, new product version; the rules applied.
4. **Understand demand:** the six analyses, each with its finding, chart and table.
5. **Price & promotion** (per region + product): price history with regular vs discounted weeks, discount %, units vs baseline (expected without the discount), incremental units, revenue break-even (uplift achieved vs needed), regional comparison by discount depth, a promotion planner (discount % and weeks, one series or all: the forecast with vs without the promotion using the uplift of past discounts of similar depth outside Nov–Dec, the measured dip after, extra units and revenue vs break-even), and a table of discount weeks.
6. **Forecast:** company total and product × region table; per series the forecast with event weeks, base line, current level and last year, method, seasonality, the promo uplift to add, and the backtest behind the method choice.
7. **Inventory plan** (filled in the background after an upload, by `planning.py`): recommended order per series = forecast + bias fix + safety stock (stacked bar), service level 90/95/98% and the conservative safety-stock switch, champion method and accuracy per series, low-confidence flags, method comparison and data adjustments.
8. **Download:** forecast (submission and long format), method per series, backtest accuracy, promotions to add, inventory plan (CSV and Excel).

The region + product choice carries across pages.

## Planning layer (champion method + inventory)

```
python planning.py my_data.xlsx                   # -> output/planning_results.csv/.xlsx, planning_methods.csv,
                                                  #    planning_backtest.csv, planning_adjustments.csv
python test_planning.py my_data.xlsx "North 1"    # acceptance checks
```

A separate layer on the same cleaned data; it never changes `forecast_submission.csv`. Settings: the "planning layer" block in `config.py`. Per series: promo weeks against a trailing normal price, spikes capped, promo weeks replaced by a normal-sales estimate for the level methods (every change logged); training starts after the last break (new version, long zero gap, level shift). Five methods (seasonal naive, SES, damped Holt, price regression, ARIMAX), each with and without a monthly seasonal index, are backtested on up to 9 rolling 13-week windows (short windows, flagged, for a new product version); champion = lowest MAPE (WAPE for a window with a zero week) on non-promo, non-holiday weeks, with a manual override. Then: half bias correction, safety stock from backtest errors (std of window-total errors by default), and order = F + bias fix + safety stock.

## Method

**Cleaning.** Weeks with no data at the end of the file are the forecast period. A series starts at its first week with sales; zero weeks after launch are kept and flagged. A new product version ("v2") starts where a series' observed price jumps to a new lasting level (single best split into two flat price levels, accepted if the median price changes by 1.5x or more and the split explains at least 30% of the price variation). Missing prices on weeks with sales are filled from the other region(s) in the same week, else from the nearest week with similar units; imputed prices never count as discounts.

**Discounts.** Reference price = median of a series' regular-price weeks (per version). A week priced below 90% of it is a discount week. Its baseline is the median units of regular weeks within ±5 weeks; uplift = units ÷ baseline, break-even = reference ÷ discount price.

**Forecasting: base demand vs events.** Each series = base demand + events.
- **Events:** promotion weeks (the discount analysis' own discount flag: price below 90% of the reference price) and Nov–Dec weeks.
- **Base line:** event weeks are blanked and time-interpolated, giving `base_units`. The forecast weeks are regular-price and outside the holidays, so the forecast is base demand.
- **Current level:** median of the base line's last 8 weeks.
- **The five methods:** naive, simple exponential smoothing and damped Holt trend fit the base. Seasonal = current level × a weekly seasonal factor: the company base seasonality index by month, shrunk to a quarter of its distance from 1.0 (`SEASONAL_SHRINK` = 0.25), normalised so the level weeks average 1.0. ARIMAX (SARIMAX(1,0,0) on log units) fits the full sales with log price and a Nov–Dec dummy, and forecasts at the regular price with the dummy at 0.
- **Backtests:** rolling 13-week forecasts over the last 26 weeks, and one same-season fold (train up to 53 weeks before the forecast start, i.e. the same season a year earlier). In every test the seasonal factors come from the data before that test's start only. Every forecast is scored against real sales; the primary metric is MAPE on base weeks only, with all-weeks MAPE and bias also reported.
- **Choice:** the method per series with the lowest 70% same-season + 30% rolling base-week MAPE, never naive (`NOT_FINAL`). The seasonal method is used instead if the base line fell more than 25% over the last 13 weeks (`FALL_LIMIT`), or if the chosen method's total is more than ±30% from 13 × the current level. A series whose product version is under 26 weeks old is too short to backtest: it gets the seasonal method and is flagged low confidence.
- **Future price:** each series' regular price, no promotions. `events_summary.csv` gives the promo uplift to add if one is planned.
- **Flags:** low confidence, and every guard that changed the method, are printed and stored in `best_method.csv`. The run also prints series whose base is below the same weeks last year, and the change vs the forecast previously in the output folder.
