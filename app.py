"""Hafen & Home demand planning suite. Build the bundled data with `python main.py`, then: streamlit run app.py

Read-only: loads the files main.py writes to an output folder and renders them. Fits no models and runs no
analysis; it imports only config.py (settings). An uploaded file is processed by running main.py on it in a separate
process, once per file content.
"""
import hashlib
import importlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from plotly.subplots import make_subplots

import config as C  # settings only: paths and file names, no pipeline code

importlib.reload(C)  # a hosted app keeps imported modules across code updates: always use the current settings

ROOT, UPLOADS, FILES = C.ROOT, C.UPLOADS, C.OUTPUT_FILES
DOWNLOADS = {  # file: (title, what it is); the first is the graded deliverable
    "forecast_submission.csv": ("Forecast, submission format",
                                "Same layout as the 'Sales in unit' sheet: Week + one column per series, 13 weeks."),
    "forecast_long.csv": ("Forecast, detailed", "One row per week and series: units, method, assumed price."),
    "best_method.csv": ("Method per series", "Chosen method, accuracy, current level, guards and flags."),
    "backtest_results.csv": ("Backtest accuracy", "Base-week and all-weeks MAPE and bias for every method."),
    "events_summary.csv": ("Promotions to add", "Per series: event weeks and the promo uplift by discount depth."),
}
DATE_COLS = ["week", "origin_week", "first_sale", "last_sale", "peak_week", "step_up_week", "promo_end"]
YEAR = pd.Timedelta(weeks=52)
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
PAGES = [(":material/upload: Upload & overview", "overview"), (":material/bar_chart: Demand explorer", "explore"),
         (":material/verified_user: Data quality", "quality"), (":material/show_chart: Understand demand", "demand"),
         (":material/sell: Price & promotion", "discounts"), (":material/trending_up: Forecast", "forecast"),
         (":material/inventory_2: Inventory plan", "plan"), (":material/download: Download", "download")]
PLAN_DOWNLOADS = {"planning_results.xlsx": ("Inventory plan (Excel)", "Results, method comparison and adjustment log."),
                  "planning_results.csv": ("Inventory plan", "Per series: method, forecast, bias fix, safety stock, "
                                                             "order.")}
ANALYSES = {"1_base_vs_spikes": "Base vs spikes", "2_growth": "Growth", "3_seasonality": "Seasonality",
            "4_post_promo_dip": "Dip after promotion", "5_switching": "Switching", "6_regions": "Regions"}

# UI accent (teal) and the shared, validated chart palette from config (fixed order, never cycled per chart).
TEAL, TEAL_SOFT, TEAL_INK = "#0b6e69", "#dff2f0", "#0b5550"
SLOTS = C.CHART_COLORS
BASE_C, FC_C, EVENT_C, VIOLET = SLOTS[0], SLOTS[1], SLOTS[3], SLOTS[2]  # base line, forecast, event weeks
INK, MUTED, GRID, HIGHLIGHT = C.CHART_INK, C.CHART_NEUTRAL, "#eceef0", f"background-color: {TEAL_SOFT}"
HOW_TO_READ = {
    "1_base_vs_spikes": "Each bar is one series: how many of its weeks are spikes, coloured by what caused them.",
    "2_growth": "Each line is a product's normal weekly sales (promotions and Nov–Dec removed). A ◆ marks where "
                "the level jumped up and stayed there.",
    "3_seasonality": "Each cell compares a month with an average week. Left: normal demand; right: everything "
                     "including promotions. Compare the two to see how much of a peak is promotions.",
    "4_post_promo_dip": "Bars above 0: sales stayed up after the promotion. Below 0: a dip, so customers had bought "
                        "early and the promotion's real gain is smaller.",
    "5_switching": "Read across a row: when that product is on promotion, how do the others sell? Orange means "
                   "customers switch away from them.",
    "6_regions": "Left: 1.0 means North and South rise and fall in exactly the same weeks. Right: how many spike "
                 "weeks happen in both regions at once.",
}

ANCHOR = ('<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="white" stroke-width="2" '
          'stroke-linecap="round" stroke-linejoin="round"><path d="M12 22V8"/><path d="M5 12H2a10 10 0 0 0 20 0h-3"/>'
          '<circle cx="12" cy="5" r="3"/></svg>')
DATABASE = ('<svg viewBox="0 0 24 24" width="30" height="30" fill="none" stroke="currentColor" stroke-width="2" '
            'stroke-linecap="round" stroke-linejoin="round"><ellipse cx="12" cy="5" rx="9" ry="3"/>'
            '<path d="M3 5v14a9 3 0 0 0 18 0V5"/><path d="M3 12a9 3 0 0 0 18 0"/></svg>')

st.set_page_config(page_title="Hafen & Home · Demand Planning", page_icon="⚓", layout="wide")
st.markdown(f"""<style>
.block-container {{ padding-top: 4.5rem; max-width: 1400px; }}
section[data-testid="stSidebar"] {{ border-right: 1px solid #e3eaea; background: #f4f9f9;
                                    width: 320px !important; min-width: 320px !important; }}
section[data-testid="stSidebar"] div[role="radiogroup"] label > div:last-child {{ flex: 1; }}
.brand {{ display: flex; gap: 12px; align-items: center; margin: 4px 0 18px; }}
.brand .logo {{ width: 44px; height: 44px; border-radius: 50%; background: {TEAL}; display: flex;
               align-items: center; justify-content: center; flex: none; }}
.brand .t {{ font-weight: 700; font-size: 1.15rem; color: {INK}; line-height: 1.2; }}
.brand .s {{ font-size: .85rem; color: #6b7280; }}
section[data-testid="stSidebar"] div[role="radiogroup"] {{ counter-reset: step; gap: 4px; width: 100%; }}
section[data-testid="stSidebar"] div[role="radiogroup"] > div {{ width: 100%; }}  /* Streamlit >= 1.52 wraps each option */
section[data-testid="stSidebar"] div[role="radiogroup"] label {{
    counter-increment: step; width: 100%; padding: 10px 14px; border-radius: 12px; margin: 0;
    display: flex; align-items: center; }}
/* hide the radio dot: Streamlit 1.51 (label > dot) and >= 1.52 (label > div > dot) */
section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child,
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div > div:first-child:not([data-testid="stMarkdownContainer"]) {{
    display: none; }}
section[data-testid="stSidebar"] div[role="radiogroup"] label::after {{
    content: counter(step); margin-left: auto; color: #8a8f98; font-size: .85rem; }}
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{ background: #eaf4f3; }}
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {{
    background: {TEAL_SOFT}; }}
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {{
    color: {TEAL_INK}; font-weight: 600; }}
section[data-testid="stSidebar"] div[role="radiogroup"] p {{ font-size: 1rem; }}
.side-note {{ color: #6b7280; font-size: .85rem; margin-top: 28px; line-height: 1.45; }}
.topbar {{ color: #6b7280; padding: 6px 0; }}
.rule {{ border-bottom: 1px solid #e3eaea; margin: 4px 0 18px; }}
.topbar b {{ color: {INK}; font-weight: 600; }}
.empty {{ text-align: center; padding: 70px 0 18px; }}
.empty .icon {{ width: 70px; height: 70px; border-radius: 18px; background: {TEAL_SOFT}; color: {TEAL};
               display: inline-flex; align-items: center; justify-content: center; margin-bottom: 18px; }}
.empty h3 {{ font-weight: 700; margin: 0 0 8px; color: {INK}; }}
.empty p {{ color: #6b7280; font-size: 1.1rem; max-width: 540px; margin: 0 auto; }}
.note {{ background: white; border: 1px solid #e3eaea; border-left: 4px solid {TEAL}; border-radius: 12px;
         padding: 14px 18px; margin: 4px 0 18px; line-height: 1.55; color: {INK}; }}
.note b {{ color: {TEAL_INK}; }}
.howto {{ color: #6b7280; font-size: .9rem; margin: -6px 0 10px; }}
.format {{ color: #6b7280; font-size: .9rem; text-align: center; max-width: 620px; margin: 18px auto 0; }}
.qa-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(320px, 1fr)); gap: 12px; margin: 6px 0 22px; }}
.qa {{ background: white; border: 1px solid #e3eaea; border-radius: 12px; padding: 12px 16px; }}
.qa .q {{ font-weight: 600; color: {TEAL_INK}; margin-bottom: 4px; }}
.qa .a {{ color: {INK}; line-height: 1.5; font-size: .95rem; }}
div[data-testid="stMetric"] {{ background: white; border: 1px solid #e3eaea; border-radius: 14px; padding: 12px 16px; }}
div[data-testid="stMetricValue"] > div {{ font-size: 1.65rem; font-weight: 600; white-space: normal; }}
div[data-testid="stMetricDelta"] svg {{ display: none; }}  /* notes, not changes: no arrow */
div[data-testid="stMetricDelta"] {{ background: none; padding: 0; }}
div[data-testid="stMetricDelta"] div {{ white-space: normal; color: #6b7280; }}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ data
@st.cache_data
def load(folder, stamp):  # stamp = metrics.json mtime, so a new `python main.py` run invalidates the cache
    folder = Path(folder)
    data = {"bytes": {f: (folder / f).read_bytes() for f in DOWNLOADS if (folder / f).exists()}}
    for f in FILES:
        path = folder / f
        if f.endswith(".json"):
            data["metrics"] = json.loads(path.read_text(encoding="utf-8"))
            f, df = "series_summary", pd.DataFrame(data["metrics"]["series_summary"])  # per-series table in metrics
        else:
            df = pd.read_parquet(path) if f.endswith(".parquet") else pd.read_csv(path)
        data[f.split(".")[0]] = _dates(df)
    # The six demand analyses (older output folders may not have them).
    data["tables"] = {p.stem: _dates(pd.read_csv(p)) for p in sorted((folder / "tables").glob("*.csv"))}
    data["charts"] = {p.stem: p.read_text(encoding="utf-8") for p in sorted((folder / "analysis").glob("*.json"))}
    md = folder / "analysis_summary.md"
    data["findings"] = {}
    if md.exists():
        for block in md.read_text(encoding="utf-8").split("\n## ")[1:]:
            title, _, body = block.partition("\n")
            data["findings"][title.split(".")[0].strip()] = body.strip()
    return data


def _dates(df):
    for c in DATE_COLS:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c])
    return df


def missing_files(folder):
    return [f for f in FILES if not (folder / f).exists()]


def build_upload(up):
    """(output folder, None) for an uploaded Excel file, or (None, error message).

    Runs the same pipeline (main.py) on it in a separate process, once per file content: the folder is named by
    the file's hash, so the same file again gets the stored results instantly.
    """
    data = up.getvalue()
    digest = hashlib.sha256(data).hexdigest()[:16]
    failed = st.session_state.setdefault("failed_uploads", {})
    if digest in failed:
        return None, failed[digest]
    folder = UPLOADS / digest
    if not missing_files(folder):
        start_planning(folder)
        return folder, None
    folder.mkdir(parents=True, exist_ok=True)
    src = folder / ("input" + Path(up.name).suffix.lower())
    src.write_bytes(data)
    with st.spinner(f"Running the pipeline on {up.name}: cleaning, discounts, analyses, backtest, forecast "
                    "(about a minute; the same file again opens instantly)..."):
        p = subprocess.run([sys.executable, str(ROOT / "main.py"), str(src), "--out", str(folder), "--name", up.name],
                           capture_output=True, text=True, cwd=ROOT)
    if p.returncode == 0 and not missing_files(folder):
        start_planning(folder)
        return folder, None
    shutil.rmtree(folder, ignore_errors=True)
    errors = [line[len("ERROR: "):] for line in p.stdout.splitlines() if line.startswith("ERROR: ")]
    failed[digest] = errors[-1] if errors else (p.stderr.strip().splitlines() or ["unknown error"])[-1]
    return None, failed[digest]


def start_planning(folder):
    """Run planning.py on the folder's input file in the background, once per folder (planning.log marks it). It
    takes longer than main.py, so the other pages open first and the Inventory plan page waits for it."""
    log, src = folder / "planning.log", next(folder.glob("input.*"), None)
    if log.exists() or src is None:
        return
    with open(log, "w") as fh:
        subprocess.Popen([sys.executable, str(ROOT / "planning.py"), str(src), "--out", str(folder)],
                         stdout=fh, stderr=subprocess.STDOUT, cwd=ROOT)


@st.cache_data
def load_plan(folder, stamp):  # stamp = planning_results.csv mtime
    folder = Path(folder)
    res = pd.read_csv(folder / "planning_results.csv")
    return dict(results=res[res["series"] != "TOTAL"], backtest=pd.read_csv(folder / "planning_backtest.csv"),
                methods=pd.read_csv(folder / "planning_methods.csv"),
                adjustments=pd.read_csv(folder / "planning_adjustments.csv"),
                bytes={f: (folder / f).read_bytes() for f in PLAN_DOWNLOADS if (folder / f).exists()})


@st.fragment(run_every="5s")
def wait_for_plan(done):
    if done.exists():
        st.rerun()
    st.info("Computing the inventory plan: 5 methods are being backtested per series. This page updates by itself "
            "when it is ready (usually within a few minutes); the other pages are ready now.",
            icon=":material/hourglass_top:")


def on_upload(key):
    up = st.session_state.get(key)
    if up is None:
        return
    folder, error = build_upload(up)
    st.session_state["upload_error"] = f"Could not use {up.name}: {error}" if error else None
    if folder:
        st.session_state["folder"] = str(folder)


def upload_control(key, label="Upload file", kind="secondary"):
    with st.popover(label, icon=":material/upload:", type=kind, width="stretch"):
        st.file_uploader("Sales and price workbook (.xls, .xlsx)", type=["xls", "xlsx"], key=key,
                         on_change=on_upload, args=(key,),
                         help="Sheets 'Sales in unit' and 'Prices in Euro', each with a Week column and one column "
                              "per series named 'Region Product' (e.g. 'North 1'). Empty weeks at the end = the "
                              "forecast horizon.")


# ------------------------------------------------------------------ promotion planner
def promo_uplift(name, product, depth):
    """(median uplift, weeks, source) of past discount weeks (current product version, outside Nov–Dec) within
    +-PROMO_PLAN_NEAR of depth: this series, else the same product in all regions, else all series (at least MIN_DISCOUNT_WEEKS weeks)."""
    current = hist["product_version"] == hist.groupby("series")["product_version"].transform("last")
    w = hist[current & hist["is_discount_week"] & ~hist["is_holiday"] & hist["uplift"].notna()
             & ((hist["discount_pct"] - depth).abs() <= C.PROMO_PLAN_NEAR)]
    for pool, source in ((w[w["series"] == name], name), (w[w["product"] == product], f"product {product}, all regions"),
                         (w, "all products")):
        if len(pool) >= C.MIN_DISCOUNT_WEEKS:
            return pool["uplift"].median(), len(pool), source
    return 1.0, 0, "no comparable discounts"


def promo_dip(name):
    """Change in each week after a promotion: the dip-after-promotion analysis' clear dips (10%+ below base, enough
    promotions measured), else 0."""
    t = D["tables"].get("4_post_promo_dip")
    row = t[t["series"] == name] if t is not None else []
    if not len(row) or row["runs_measured"].iloc[0] < C.MIN_DISCOUNT_WEEKS:
        return [0.0] * C.POST_PROMO_WEEKS
    return [v / 100 if pd.notna(v) and v <= -10 else 0.0
            for v in (row[f"change_week{k}_pct"].iloc[0] for k in range(1, C.POST_PROMO_WEEKS + 1))]


def simulate_promo(name, product, depth, start, end):
    """The series' forecast with and without a promotion of `depth` off from start to end: promotion weeks x uplift
    (never below 1.0: a discount is assumed not to lower sales), then the measured dip in the weeks after."""
    f = fc_all[fc_all["series"] == name].set_index("week").sort_index()
    uplift, weeks, source = promo_uplift(name, product, depth)
    used = max(1.0, uplift)
    on = (f.index >= start) & (f.index <= end)
    plan = f["forecast_units"].where(~on, f["forecast_units"] * used)
    dip = promo_dip(name)
    for k, change in enumerate(dip):
        after = f.index[f.index > end]
        if k < len(after):
            plan[after[k]] *= 1 + change
    price = f["assumed_price"]
    return dict(base=f["forecast_units"], plan=plan, price=price, paid=price.where(~on, price * (1 - depth)), on=on,
                uplift=uplift, used=used, weeks=weeks, source=source, dip=dip)


# ------------------------------------------------------------------ chart helpers
def style(fig, title=None, y=None, height=380, hover="x unified"):
    fig.update_layout(template="plotly_white", height=height, title=dict(text=title or ""), hovermode=hover,
                      margin=dict(l=10, r=10, t=50 if title else 10, b=10), font=dict(color=INK, family="Inter"),
                      colorway=SLOTS, legend=dict(orientation="h", y=1.0, yanchor="bottom", x=0, title=None),
                      yaxis_title=y, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def history_and_forecast(actual, forecast, label, base=None, events=None):
    """Weekly actuals with the 13-week forecast appended and shaded, plus last year's same weeks; optionally the
    base-demand line and shaded event weeks."""
    ly = actual.reindex(forecast.index - YEAR).set_axis(forecast.index)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=actual.index, y=actual.values, name="Actual", line=dict(color=INK, width=1.5)))
    if base is not None:
        fig.add_trace(go.Scatter(x=base.index, y=base.values, name="Base demand (events removed)",
                                 line=dict(color=BASE_C, width=2)))
    if events is not None:  # shade runs of consecutive event weeks
        run_id = (events != events.shift()).cumsum()
        for _, wk in events[events].groupby(run_id[events]):
            fig.add_vrect(x0=wk.index.min() - pd.Timedelta(days=3), x1=wk.index.max() + pd.Timedelta(days=3),
                          fillcolor=EVENT_C, opacity=0.13, line_width=0)
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="Event week (promo or Nov–Dec)",
                                 marker=dict(symbol="square", size=12, color=EVENT_C, opacity=0.35)))
    fig.add_trace(go.Scatter(x=forecast.index, y=forecast.values, name=label, mode="lines+markers",
                             line=dict(color=FC_C, width=3)))
    fig.add_trace(go.Scatter(x=ly.index, y=ly.values, name="Last year, same weeks",
                             line=dict(color=MUTED, width=1.5, dash="dash")))
    fig.add_vrect(x0=forecast.index.min() - pd.Timedelta(days=3), x1=forecast.index.max() + pd.Timedelta(days=3),
                  fillcolor=FC_C, opacity=0.07, line_width=0, annotation_text=f"{len(forecast)}-week forecast",
                  annotation_position="top left")
    return fig, ly


def bar(values, title, color):
    fig = go.Figure(go.Bar(x=values.index, y=values.values, marker=dict(color=color, cornerradius=4),
                           hovertemplate="%{x}: %{y:,.0f} units<extra></extra>"))
    return style(fig, title, "Units", height=320, hover="closest")


def note(*lines):
    """Short plain-English explanation box: each line is 'Label: text' or plain text (HTML allowed)."""
    html = "<br>".join(f"<b>{l.split(':', 1)[0]}:</b>{l.split(':', 1)[1]}" if ": " in l[:30] else l for l in lines)
    st.markdown(f'<div class="note">{html}</div>', unsafe_allow_html=True)


def howto(text):
    st.markdown(f'<div class="howto">{text}</div>', unsafe_allow_html=True)


def pct(v):
    return "–" if pd.isna(v) else f"{v:.0%}"




def series_picker(hist):
    """Region + product pickers; their keys are kept across pages (see the top of the script)."""
    regions, products = sorted(hist["region"].unique()), sorted(hist["product"].unique())
    for key, opts in [("sel_region", regions), ("sel_product", products)]:
        if st.session_state.get(key) not in opts:  # e.g. a new file with other regions
            st.session_state.pop(key, None)
    c1, c2, _ = st.columns([1, 1, 2])
    r = c1.selectbox("Region", regions, key="sel_region")
    p = c2.selectbox("Product", products, format_func=lambda v: f"Product {v}", key="sel_product")
    return r, p


def filters(hist):
    """Region and product filters with 'All' (kept across pages). Returns (region, product label, filtered rows)."""
    regions = ["All"] + sorted(hist["region"].unique())
    products = ["All"] + [f"Product {p}" for p in sorted(hist["product"].unique())]
    for key, opts in [("f_region", regions), ("f_product", products)]:
        if st.session_state.get(key) not in opts:
            st.session_state.pop(key, None)
    c1, c2, _ = st.columns([1, 1, 2])
    r = c1.selectbox("Region", regions, key="f_region")
    p = c2.selectbox("Product", products, key="f_product")
    return r, p, select_rows(hist, r, p)


def select_rows(df, r, p):
    """Rows of df in region r and product label p ('All' = no filter)."""
    m = pd.Series(True, index=df.index)
    if r != "All":
        m &= df["region"] == r
    if p != "All":
        m &= df["product_label"] == p
    return df[m]


def fmt_labels(values, f):
    """Pre-formatted hover/label strings (number formats inside Plotly hovers don't always apply)."""
    return ["–" if pd.isna(v) else f.format(v) for v in values]


def line(x, y, name, color, unit="units", width=2.0, dash=None, fmt="{:,.0f}"):
    return go.Scatter(x=x, y=y, name=name, mode="lines", line=dict(color=color, width=width, dash=dash),
                      text=[f"{name}, {pd.Timestamp(w):%d %b %Y}: {v} {unit}" for w, v in zip(x, fmt_labels(y, fmt))],
                      hovertemplate="%{text}<extra></extra>")


def shade_events(fig, events, row=None):
    """Shade runs of consecutive event weeks (events: bool Series indexed by week)."""
    run_id = (events != events.shift()).cumsum()
    for _, wk in events[events].groupby(run_id[events]):
        fig.add_vrect(x0=wk.index.min() - pd.Timedelta(days=3), x1=wk.index.max() + pd.Timedelta(days=3),
                      fillcolor=EVENT_C, opacity=0.13, line_width=0, row=row, col=1 if row else None)


def qa_cards(items):
    cells = "".join(f'<div class="qa"><div class="q">{q}</div><div class="a">{a}</div></div>' for q, a in items)
    st.markdown(f'<div class="qa-grid">{cells}</div>', unsafe_allow_html=True)


# Widget values normally vanish when the widget isn't drawn (another page); re-assigning keeps them.
for _k in ("sel_region", "sel_product", "sel_analysis", "f_region", "f_product"):
    if _k in st.session_state:
        st.session_state[_k] = st.session_state[_k]


# ------------------------------------------------------------------ sidebar
st.sidebar.markdown(f'<div class="brand"><div class="logo">{ANCHOR}</div><div><div class="t">Hafen &amp; Home</div>'
                    '<div class="s">Demand Planning Suite</div></div></div>', unsafe_allow_html=True)
page = dict(PAGES)[st.sidebar.radio("Navigate", [label for label, _ in PAGES], key="page",
                                    label_visibility="collapsed", width="stretch")]
st.sidebar.markdown('<div class="side-note">Uploaded files are processed by this app only and are not shared '
                    'with anyone.</div>', unsafe_allow_html=True)

# ------------------------------------------------------------------ top bar + empty state
folder = Path(st.session_state["folder"]) if st.session_state.get("folder") else None
if folder is not None and missing_files(folder):  # e.g. output/ deleted while the app was open
    folder = None
D = load(str(folder), (folder / "metrics.json").stat().st_mtime) if folder else None

top_l, top_r = st.columns([5, 1.4], vertical_alignment="center")
if D is None:
    top_l.markdown('<div class="topbar">No file loaded</div>', unsafe_allow_html=True)
else:
    M = D["metrics"]
    top_l.markdown(f'<div class="topbar"><b>{M["raw_file"]}</b> · '
                   f'{M["series"]} series · {M["history_start"][:10]} to {M["history_end"][:10]} · forecast '
                   f'{M["forecast_start"][:10]} to {M["forecast_end"][:10]}</div>', unsafe_allow_html=True)
    with top_r:
        upload_control("upload_top", "Change file")
st.markdown('<div class="rule"></div>', unsafe_allow_html=True)
if st.session_state.get("upload_error"):
    st.error(st.session_state["upload_error"])

if D is None:
    st.markdown(f'<div class="empty"><div class="icon">{DATABASE}</div><h3>No data loaded yet</h3>'
                '<p>Upload your sales and price workbook (.xls or .xlsx) to see the analysis and a '
                f'{C.HORIZON}-week forecast.</p></div>', unsafe_allow_html=True)
    _, b, _ = st.columns([2.2, 1, 2.2])
    with b:
        upload_control("upload_empty", kind="primary")
    st.markdown(f'<div class="format"><b>Expected format:</b> two sheets, "{C.SHEETS["units"]}" and '
                f'"{C.SHEETS["price"]}". Each has a <i>Week</i> column and one column per series named '
                '"Region Product" (e.g. "North 1"). Leave the weeks to forecast empty at the end of both sheets.'
                '</div>', unsafe_allow_html=True)
    st.stop()

clean = D["clean_data"]
hist = clean[~clean["is_forecast_period"]].assign(product_label=lambda d: "Product " + d["product"].astype(str))
fc_all = D["forecast_long"].assign(product_label=lambda d: "Product " + d["product"].astype(str))
summary = D["series_summary"].set_index("series")
H = M["horizon"]

# ================================================================== 1. Upload & overview
if page == "overview":
    st.title("Overview")
    r, p, sel = filters(hist)
    scope = " · ".join(v for v in (r, p) if v != "All") or "all regions and products"
    fsel = select_rows(fc_all, r, p)
    weekly = sel.groupby("week")["units"].sum()
    fc_weekly = fsel.groupby("week")["forecast_units"].sum()
    priced = sel.dropna(subset=["price"])
    revenue = (priced["units"] * priced["price"]).sum()
    in_region = select_rows(hist, r, "All")
    by_product = in_region.groupby("product_label")["units"].sum()
    by_region = select_rows(hist, "All", p).groupby("region")["units"].sum()

    # three findings for the current selection
    last = weekly.iloc[-H:]
    year_ago = weekly.reindex(last.index - YEAR)
    month = weekly.groupby(weekly.index.month).mean()
    hi, lo = by_region.idxmax(), by_region.idxmin()
    findings = [
        f"1. Trend: the last {H} weeks sold {last.sum():,.0f} units, "
        + (f"{last.sum() / year_ago.sum() - 1:+.0%} vs the same weeks a year earlier." if year_ago.notna().all()
           else "with no full year earlier to compare."),
        f"2. Peaks: {MONTH_NAMES[month.idxmax() - 1]} is the busiest month ({month.max() / weekly.mean():.1f}x an "
        f"average week). {sel['is_event'].mean():.0%} of weeks are promotions or Nov–Dec, which cause most spikes.",
        f"3. Mix: {by_product.idxmax()} sells the most in {r if r != 'All' else 'the company'} "
        f"({by_product.max() / by_product.sum():.0%} of units)"
        + (f"; {hi} sells {by_region[hi] / by_region[lo] - 1:.0%} more than {lo}." if len(by_region) > 1 else "."),
    ]

    k = st.columns(4)
    k[0].metric("Units sold (history)", f"{weekly.sum():,.0f}", f"{len(weekly)} weeks · {scope}", delta_color="off")
    k[1].metric("Revenue (history)", f"€{revenue:,.0f}", "units × price", delta_color="off")
    k[2].metric("Average selling price", f"€{revenue / priced['units'].sum():,.2f}", "per unit sold",
                delta_color="off")
    k[3].metric("Best product (by units)", by_product.idxmax(),
                f"{by_product.max() / by_product.sum():.0%} of units{'' if r == 'All' else ' in ' + r}",
                delta_color="off")
    note(*findings)

    fig, ly = history_and_forecast(weekly, fc_weekly, f"Forecast, next {H} weeks",
                                   base=sel.groupby("week")["base_units"].sum(min_count=1))
    st.plotly_chart(style(fig, f"Weekly sales trend: {scope}", "Units", height=420), width="stretch")
    howto("Black = actual units, green = normal demand without promotions and Nov–Dec, orange = forecast, dashed = "
          "the same weeks last year.")

    c1, c2 = st.columns(2)
    colors = [SLOTS[0] if p in ("All", lbl) else "#cfe7e4" for lbl in by_product.index]
    fig = go.Figure(go.Bar(x=by_product.index, y=by_product.values, marker=dict(color=colors, cornerradius=4),
                           text=fmt_labels(by_product.values, "{:,.0f}"), textposition="outside",
                           hovertext=[f"{lb}: {v} units ({s} of total)" for lb, v, s in
                                      zip(by_product.index, fmt_labels(by_product.values, "{:,.0f}"),
                                          fmt_labels(by_product.values / by_product.sum(), "{:.0%}"))],
                           hovertemplate="%{hovertext}<extra></extra>"))
    c1.plotly_chart(style(fig, f"Sales by product{'' if r == 'All' else ' (' + r + ')'}", "Units", height=360,
                          hover="closest"), width="stretch")
    reg_weekly = select_rows(hist, "All", p).groupby(["week", "region"])["units"].sum().unstack()
    fig = go.Figure([line(reg_weekly.index, reg_weekly[c], c, SLOTS[i % len(SLOTS)])
                     for i, c in enumerate(reg_weekly.columns)])
    c2.plotly_chart(style(fig, "North vs South" if len(reg_weekly.columns) == 2 else "Regions", "Units",
                          height=360), width="stretch")
    with c2:
        howto(", ".join(f"{reg}: {v:,.0f} units ({v / by_region.sum():.0%})" for reg, v in by_region.items())
              + (f" · {p}" if p != "All" else ""))

# ================================================================== 2. Demand explorer
elif page == "explore":
    st.title("Demand explorer")
    T = D["tables"]
    # Answers to the six questions (company level, from the analyses and the cleaned data)
    answers = []
    weekly_all = hist.groupby("week")["units"].sum()
    last, year_ago = weekly_all.iloc[-H:], weekly_all.reindex(weekly_all.iloc[-H:].index - YEAR)
    g = T.get("2_growth")
    change = (f"Company sales in the last {H} weeks are {last.sum() / year_ago.sum() - 1:+.0%} vs a year earlier. "
              if year_ago.notna().all() else "")
    if g is not None:
        up = g[g["growth_vs_year_ago"] >= 1.2]["series"].tolist()
        down = g[g["growth_vs_year_ago"] <= 1 / 1.2]["series"].tolist()
        change += ((f"Grew: {', '.join(up)}. " if up else "") + (f"Fell: {', '.join(down)}." if down else ""))
    answers.append(("How has demand changed over time?", change or "Not enough history to compare years."))
    steady = summary[summary["demand"] == "steady"].sort_values("cv")
    spiky = summary[summary["demand"] == "spiky"].sort_values("cv", ascending=False)
    answers.append(("Which products have stable demand?",
                    (", ".join(f"{s} (CV {v:.2f})" for s, v in steady["cv"].items()) + ": week-to-week changes "
                     "are small.") if len(steady) else "None: every series swings a lot from week to week."))
    sp_t = T["1_base_vs_spikes"].set_index("series") if "1_base_vs_spikes" in T else None
    relaunched = set(hist.loc[hist["product_version"] != hist.groupby("series")["product_version"].transform("first"),
                              "series"])

    def why(s_):
        if s_ in relaunched:
            return "includes its relaunch at a new price"
        if sp_t is None or s_ not in sp_t.index or pd.isna(sp_t.at[s_, "spikes_promo_pct"]):
            return ""
        return f"{sp_t.at[s_, 'spikes_promo_pct']:.0f}% of its spikes are promotions"
    answers.append(("Which products have volatile demand?",
                    "; ".join(f"{s} (CV {v:.2f}, {why(s)})".replace(", )", ")") for s, v in spiky["cv"].head(4).items())
                    + "." if len(spiky) else "None."))
    sz = T.get("3_seasonality")
    if sz is not None and (sz["series"] == "Company").any():
        cz = sz[sz["series"] == "Company"].set_index("month")
        top = cz["total_index"].nlargest(2)
        answers.append(("When do seasonal peaks occur?",
                        " and ".join(f"{MONTH_NAMES[m - 1]} ({v:.2f}x an average week)" for m, v in top.items())
                        + f". Without promotions the {MONTH_NAMES[top.index[0] - 1]} index is only "
                          f"{cz.at[top.index[0], 'base_index']:.2f}x, so the peak is mostly promotions and holidays. "
                          f"Quietest: {MONTH_NAMES[cz['total_index'].idxmin() - 1]}."))
    rg = T.get("6_regions")
    if rg is not None and len(rg):
        answers.append(("Are North and South following similar patterns?",
                        f"Yes: weekly sales move together (correlation {rg['base_corr_detrended'].mean():.2f} with "
                        f"the trend removed) and {rg['spike_overlap_pct'].mean():.0f}% of spike weeks happen in both "
                        "regions at once, so promotions run company-wide." if rg["base_corr_detrended"].mean() > 0.7
                        else f"Only partly: correlation {rg['base_corr_detrended'].mean():.2f}."))
    start, end = hist["week"].min(), hist["week"].max()
    signs = []
    for name, gs in hist.groupby("series"):
        sold = gs[gs["units"] > 0]["week"]
        if sold.min() > start:
            signs.append(f"{name} launched {sold.min():%d %b %Y}")
        if sold.max() < end - pd.Timedelta(weeks=3):
            signs.append(f"{name} stopped selling after {sold.max():%d %b %Y}")
        v = gs.loc[gs["product_version"] != gs["product_version"].iloc[0], "week"]
        if len(v):
            signs.append(f"{name} relaunched at a new price from {v.min():%d %b %Y}")
    by_prod = {}
    for s_ in signs:  # merge regions with the same event: "North 5 and South 5 launched ..."
        name, rest = s_.split(" ", 2)[:2], s_.split(" ", 2)[2]
        by_prod.setdefault(f"Product {name[1]} {rest}", []).append(name[0])
    answers.append(("Signs of a launch or withdrawal?",
                    ("; ".join(f"{k.split(' ', 2)[0]} {k.split(' ', 2)[1]} ({' and '.join(v)}) {k.split(' ', 2)[2]}"
                               for k, v in by_prod.items()) + "."
                     + ("" if any("stopped" in s_ for s_ in signs) else " No product was withdrawn."))
                    if by_prod else "No launches or withdrawals: every series sells from the first to the last week."))
    qa_cards(answers)

    st.subheader("Explore a selection")
    r, p, sel = filters(hist)
    scope = " · ".join(v for v in (r, p) if v != "All") or "all regions and products"
    weekly = sel.groupby("week")["units"].sum()
    base = sel.groupby("week")["base_units"].sum(min_count=1)
    events = sel.groupby("week")["is_event"].mean() >= 0.5

    by = "product_label" if p == "All" else "region"
    order = sorted(hist[by].unique())
    wk = sel.groupby(["week", by])["units"].sum().unstack()
    fig = go.Figure([line(wk.index, wk[c], c, SLOTS[order.index(c) % len(SLOTS)]) for c in wk.columns])
    st.plotly_chart(style(fig, f"Weekly sales: {scope}", "Units", height=380, hover="closest"), width="stretch")

    fig = go.Figure([line(weekly.index, weekly.values, "Actual", INK, width=1.5),
                     line(base.index, base.values, "Expected (normal demand)", BASE_C, width=2.5)])
    shade_events(fig, events)
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="Promotion or Nov–Dec week",
                             marker=dict(symbol="square", size=12, color=EVENT_C, opacity=0.35)))
    st.plotly_chart(style(fig, "Actual vs expected demand", "Units", height=380), width="stretch")
    gap = (weekly - base)[events]
    howto(f"Expected = what a week sells without a promotion or the Nov–Dec effect. Shaded weeks sold on average "
          f"{gap.mean():,.0f} units above it." if len(gap) else "Expected = normal demand without events.")

    c1, c2 = st.columns(2)
    avg = select_rows(hist, "All", "All").groupby(["product_label", "region"])["units"].mean().unstack()
    fig = go.Figure([go.Bar(x=avg.index, y=avg[c], name=c, marker=dict(color=SLOTS[i % len(SLOTS)], cornerradius=4),
                            hovertext=[f"{c}, {pl}: {v} units/week" for pl, v in
                                       zip(avg.index, fmt_labels(avg[c], "{:,.0f}"))],
                            hovertemplate="%{hovertext}<extra></extra>") for i, c in enumerate(avg.columns)])
    c1.plotly_chart(style(fig, "Product comparison: units per week", "Units/week", height=360, hover="closest")
                    .update_layout(barmode="group"), width="stretch")
    reg = select_rows(hist, "All", p).groupby(["week", "region"])["units"].sum().unstack()
    fig = go.Figure([line(reg.index, reg[c], c, SLOTS[i % len(SLOTS)]) for i, c in enumerate(reg.columns)])
    c2.plotly_chart(style(fig, f"Regional comparison{'' if p == 'All' else ': ' + p}", "Units", height=360),
                    width="stretch")

    m = sel.groupby(sel["week"].dt.month)[["units", "base_units"]].sum() / sel.groupby(
        sel["week"].dt.month)["week"].nunique().to_numpy()[:, None]
    fig = go.Figure([go.Bar(x=[MONTH_NAMES[i - 1] for i in m.index], y=m[c], name=n,
                            marker=dict(color=col, cornerradius=4),
                            hovertext=[f"{MONTH_NAMES[i - 1]}, {n.lower()}: {v} units/week" for i, v in
                                       zip(m.index, fmt_labels(m[c], "{:,.0f}"))],
                            hovertemplate="%{hovertext}<extra></extra>")
                     for c, n, col in [("units", "Actual", SLOTS[0]), ("base_units", "Normal demand", "#9fd3cc")]])
    st.plotly_chart(style(fig, f"Seasonal pattern: average week by month ({scope})", "Units/week", height=340,
                          hover="closest").update_layout(barmode="group"), width="stretch")
    howto("Months where actual is far above normal demand are promotion or holiday peaks; months where both are "
          "high are real seasonal demand.")

    st.subheader("Sales volatility")
    vol = []
    spikes = T.get("1_base_vs_spikes")
    for name, gs in sel.groupby("series"):
        u = gs["units"]
        vol.append({"series": name, "avg_week": u.mean(), "std": u.std(), "cv": u.std() / u.mean(),
                    "demand": "stable" if u.std() / u.mean() < C.STEADY_CV else "volatile",
                    "spike_weeks_pct": spikes.set_index("series")["spike_weeks_pct"].get(name)
                    if spikes is not None else None,
                    "best_week": gs.loc[u.idxmax(), "week"], "best_week_units": u.max(),
                    "zero_weeks": int((u == 0).sum())})
    st.dataframe(pd.DataFrame(vol).sort_values("cv"), hide_index=True, width="stretch", column_config={
        "series": "Series", "avg_week": st.column_config.NumberColumn("Units/week", format="%.0f"),
        "std": st.column_config.NumberColumn("Std dev", format="%.0f"),
        "cv": st.column_config.NumberColumn("Volatility (CV)", format="%.2f",
                                            help=f"Std dev ÷ average. Below {C.STEADY_CV} = stable."),
        "demand": "Stable / volatile",
        "spike_weeks_pct": st.column_config.NumberColumn("Spike weeks %", format="%.0f"),
        "best_week": st.column_config.DateColumn("Best week"),
        "best_week_units": st.column_config.NumberColumn("Best week units", format="%.0f"),
        "zero_weeks": "Zero weeks"})

# ================================================================== 3. Data quality
elif page == "quality":
    st.title("Data quality")
    st.caption("What the pipeline found and fixed. Every rule is derived from the data, not set per product.")
    weeks_in_file = clean["week"].nunique()
    rows = []
    for name, g in clean.sort_values("week").groupby("series"):
        h = g[~g["is_forecast_period"]]
        versions = h["product_version"].unique()
        v2 = h.loc[h["product_version"] != versions[0], "week"]
        rows.append({"series": name, "history_weeks": len(h), "pre_launch_dropped": weeks_in_file - len(g),
                     "first_sale": h["week"].min(), "zero_weeks": int((h["units"] == 0).sum()),
                     "launch_gap_weeks": int(h["is_post_launch_gap"].sum()),
                     "prices_imputed": int(h["price_imputed"].sum()),
                     "new_version_from": v2.min() if len(v2) else pd.NaT,
                     "forecast_weeks": int(g["is_forecast_period"].sum())})
    q = pd.DataFrame(rows)
    imp = hist[hist["price_imputed"]]
    late = q[q["pre_launch_dropped"] > 0]["series"].tolist()
    newv = q[q["new_version_from"].notna()]
    note(f"What we checked: every week of every series ({weeks_in_file * len(q):,} rows). The last "
         f"{int(q['forecast_weeks'].max())} weeks are empty in the file: that is the period we forecast.",
         "What we fixed: "
         + (f"{', '.join(late)} launched later, so the empty weeks before their first sale were dropped. "
            if late else "")
         + (f"{len(imp)} weeks had sales but no price; the price was filled in from the other region or a similar "
            "week. " if len(imp) else "")
         + (f"{', '.join(newv['series'])} changed price level for good from "
            f"{newv['new_version_from'].min():%d %b %Y}, so it is treated as a new product version. "
            if len(newv) else "")
         + "Sales figures were never changed.")
    k = st.columns(4)
    k[0].metric("Rows checked", f"{weeks_in_file * len(q):,}", f"{weeks_in_file} weeks × {len(q)} series",
                delta_color="off")
    k[1].metric("Forecast weeks found", f"{int(q['forecast_weeks'].max())}",
                f"{M['forecast_start'][:10]} to {M['forecast_end'][:10]}", delta_color="off")
    k[2].metric("Prices filled in", f"{len(imp)}", "never counted as discounts", delta_color="off")
    k[3].metric("Product versions", f"{int(q['new_version_from'].notna().sum())} series",
                "with a new version (price break)", delta_color="off")
    st.subheader("Per series")
    st.dataframe(q, hide_index=True, width="stretch", column_config={
        "series": "Series", "history_weeks": "History weeks", "pre_launch_dropped": "Pre-launch weeks dropped",
        "first_sale": st.column_config.DateColumn("First sale"),
        "zero_weeks": "Zero-sales weeks", "launch_gap_weeks": "Gap after launch",
        "prices_imputed": "Prices filled in", "new_version_from": st.column_config.DateColumn("New version from"),
        "forecast_weeks": "Forecast weeks"})
    st.subheader("Filled-in prices")
    if len(imp):
        st.dataframe(imp[["week", "series", "units", "price", "impute_method"]].sort_values(["series", "week"]),
                     hide_index=True, width="stretch",
                     column_config={"week": st.column_config.DateColumn("Week"), "series": "Series",
                                    "units": "Units", "price": st.column_config.NumberColumn("Price", format="€%.2f"),
                                    "impute_method": "Filled from"})
    else:
        st.info("No missing prices on weeks with sales.")
    st.subheader("Rules applied")
    st.markdown(
        "- **Forecast period:** the trailing weeks with no data in either sheet.\n"
        "- **Launch:** a series starts at its first week with sales; zero weeks right after launch are kept and "
        "flagged as a gap.\n"
        "- **New product version:** a lasting price jump of 1.5x or more starts a new version; only the current "
        "version is used to forecast.\n"
        "- **Missing prices:** filled from the other region(s) in the same week, else from the nearest week with "
        "similar sales.\n- Nothing else is dropped or filled; units are never changed.")

# ================================================================== 4. Understand demand
elif page == "demand":
    st.title("Understand demand")
    st.caption("Six checks on the history, done before forecasting. Event week = promotion (price below 90% of "
               "the regular price) or Nov–Dec.")
    if not D["charts"]:
        st.info("This output folder has no demand analyses yet: re-run `python main.py` (or re-upload the file).")
    else:
        labels = {f"{k[0]}. {v}": k for k, v in ANALYSES.items()}
        st.session_state.setdefault("sel_analysis", next(iter(labels)))
        pick = labels[st.segmented_control("Analysis", list(labels), key="sel_analysis",
                                           label_visibility="collapsed") or next(iter(labels))]
        if D["findings"].get(pick[0]):  # the finding text (its table is shown below the chart)
            st.markdown(f'<div class="note"><b>What we found:</b> {D["findings"][pick[0]].split(chr(10) * 2 + "|")[0]}'
                        '</div>', unsafe_allow_html=True)
        if pick in D["charts"]:
            st.plotly_chart(pio.from_json(D["charts"][pick]), width="stretch", theme=None)  # keep the chart's style
        howto(f"How to read: {HOW_TO_READ.get(pick, '')}")
        if pick in D["tables"]:
            with st.expander("Table"):
                st.dataframe(D["tables"][pick], hide_index=True, width="stretch")

# ================================================================== 5. Price & promotion
elif page == "discounts":
    st.title("Price & promotion")
    bands = M["discount_kept_by_band"]
    note(f"Key point: {pct(M['discount_kept_revenue'])} of the {M['discount_weeks']} discount weeks kept revenue, "
         "meaning they sold enough extra to make up for the lower price.",
         f"Timing matters most: {pct(M['discount_kept_nov_dec'])} paid off in Nov–Dec, only "
         f"{pct(M['discount_kept_rest'])} the rest of the year. By depth: "
         + ", ".join(f"{b.split(' (')[0]} {pct(v)}" for b, v in bands.items()) + ".")

    region, product = series_picker(hist)
    name = f"{region} {product}"
    s = hist[(hist["region"] == region) & (hist["product"] == product)].sort_values("week").copy()
    # Regular price per product version: the discount analysis' reference price (fallback: the forecast's price).
    s["regular_price"] = s.groupby("product_version")["reference_price"].transform("max")
    s["regular_price"] = s["regular_price"].fillna(summary.loc[name, "assumed_price"])
    disc = s[s["is_discount_week"]].copy()
    disc["incremental"] = disc["units"] - disc["baseline_units"]
    disc["kept_revenue"] = disc["kept_revenue"].astype(bool)
    promo_only = s[s["is_promo"] & ~s["is_discount_week"]]  # promo weeks of a series with too few for analysis

    k = st.columns(4)
    k[0].metric("Discount weeks", f"{len(disc)}", f"of {len(s)} weeks", delta_color="off")
    k[1].metric("Average discount", f"{disc['discount_pct'].mean():.0%}" if len(disc) else "–",
                "below the regular price", delta_color="off")
    k[2].metric("Extra units from discounts", f"{disc['incremental'].sum():+,.0f}" if len(disc) else "–",
                "actual − baseline, all discount weeks", delta_color="off")
    k[3].metric("Weeks that kept revenue", pct(disc["kept_revenue"].mean()) if len(disc) else "–",
                f"{int(disc['kept_revenue'].sum())} of {len(disc)}" if len(disc) else "too few discounts",
                delta_color="off")
    if len(disc):
        note(f"{name}: discounts averaged {disc['discount_pct'].mean():.0%} off and lifted sales to "
             f"{disc['uplift'].median():.1f}x the baseline (median week). Breaking even needed "
             f"{disc['break_even_uplift'].median():.1f}x, so {pct(disc['kept_revenue'].mean())} of discount weeks "
             "kept revenue.")
    else:
        st.info(f"{name} has fewer than {C.MIN_DISCOUNT_WEEKS} discount weeks, so there is no discount analysis.")

    # Price history, discount %, units vs baseline, incremental units: one shared time axis
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.05, row_heights=[0.27, 0.18, 0.33, 0.22],
                        subplot_titles=["Price: regular vs discounted (€)", "Discount (% below regular price)",
                                        "Units sold vs baseline (expected without the discount)",
                                        "Incremental units (actual − baseline)"])
    fig.add_trace(line(s["week"], s["price"], "Price", INK, unit="€", fmt="{:.2f}"), row=1, col=1)
    fig.add_trace(line(s["week"], s["regular_price"], "Regular price", MUTED, unit="€", dash="dash", fmt="{:.2f}"),
                  row=1, col=1)
    fig.add_trace(go.Scatter(x=disc["week"], y=disc["price"], mode="markers", name="Discount week",
                             marker=dict(color=FC_C, size=8, line=dict(color="white", width=1)),
                             text=[f"{w:%d %b %Y}: €{pr:.2f}, {d:.0%} off" for w, pr, d in
                                   zip(disc["week"], disc["price"], disc["discount_pct"])],
                             hovertemplate="%{text}<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Bar(x=disc["week"], y=disc["discount_pct"] * 100, name="Discount %", showlegend=False,
                         marker=dict(color=FC_C), text=fmt_labels(disc["discount_pct"], "{:.0%} off"),
                         textposition="none", hovertemplate="%{x|%d %b %Y}: %{text}<extra></extra>"), row=2, col=1)
    fig.add_trace(line(s["week"], s["units"], "Units sold", SLOTS[0]), row=3, col=1)
    fig.add_trace(line(s["week"], s["base_units"], "Normal demand", "#9fd3cc", dash="dot"), row=3, col=1)
    fig.add_trace(go.Scatter(x=disc["week"], y=disc["baseline_units"], mode="markers", name="Baseline (discount week)",
                             marker=dict(color=VIOLET, size=7, symbol="diamond"),
                             text=[f"{w:%d %b %Y}: baseline {b:,.0f}, sold {u:,.0f}" for w, b, u in
                                   zip(disc["week"], disc["baseline_units"], disc["units"])],
                             hovertemplate="%{text}<extra></extra>"), row=3, col=1)
    fig.add_trace(go.Bar(x=disc["week"], y=disc["incremental"], name="Incremental units", showlegend=False,
                         marker=dict(color=[BASE_C if v >= 0 else FC_C for v in disc["incremental"]]),
                         text=fmt_labels(disc["incremental"], "{:+,.0f} units"), textposition="none",
                         hovertemplate="%{x|%d %b %Y}: %{text}<extra></extra>"), row=4, col=1)
    if len(promo_only):
        fig.add_trace(go.Scatter(x=promo_only["week"], y=promo_only["price"], mode="markers",
                                 name="Promotion (not analysed)", marker=dict(color=FC_C, size=7, symbol="circle-open")),
                      row=1, col=1)
    st.plotly_chart(style(fig, None, None, height=860, hover="closest")
                    .update_layout(legend=dict(y=-0.04, yanchor="top"), margin=dict(t=30, b=60)), width="stretch")
    howto("Orange dots and bars are discount weeks. Diamonds show the baseline: what that week would have sold at the "
          "regular price (median of nearby regular weeks). Green bars = extra units the discount brought.")

    c1, c2 = st.columns([3, 2])
    if len(disc):
        d_grid = pd.Series(range(5, 81))
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=d_grid, y=1 / (1 - d_grid / 100), mode="lines", name="Break-even uplift",
                                 line=dict(color=MUTED, dash="dash"), hoverinfo="skip"))
        for kept, nm, col in [(True, "Kept revenue", BASE_C), (False, "Lost revenue", FC_C)]:
            g = disc[disc["kept_revenue"] == kept]
            fig.add_trace(go.Scatter(x=g["discount_pct"] * 100, y=g["uplift"], mode="markers", name=nm,
                                     marker=dict(color=col, size=10, line=dict(color="white", width=1)),
                                     text=[f"{w:%d %b %Y}: {d:.0%} off, sold {u:.1f}x baseline (needed {b:.1f}x)"
                                           for w, d, u, b in zip(g["week"], g["discount_pct"], g["uplift"],
                                                                 g["break_even_uplift"])],
                                     hovertemplate="%{text}<extra></extra>"))
        fig.update_xaxes(title="Discount (% off)")
        c1.plotly_chart(style(fig, "Revenue break-even: uplift achieved vs needed", "Uplift (x baseline)",
                              height=380, hover="closest"), width="stretch")
        with c1:
            howto("The dashed line is the uplift needed to keep revenue (regular price ÷ discount price). Dots above "
                  "it made more revenue than a regular week would have.")
    ds = D["discount_summary"][D["discount_summary"]["product"] == product]
    with c2:
        if len(ds):
            fig = go.Figure([go.Bar(x=g["band"].str.split(" (", regex=False).str[0], y=g["share_kept_revenue"] * 100,
                                    name=reg, marker=dict(color=SLOTS[i % len(SLOTS)], cornerradius=4),
                                    text=[f"{reg}, {b}: kept revenue in {k_:.0%} of {w} weeks (uplift {u:.1f}x vs "
                                          f"{be:.1f}x needed)" for b, k_, w, u, be in
                                          zip(g["band"], g["share_kept_revenue"], g["weeks"], g["avg_uplift"],
                                              g["avg_break_even"])],
                                    textposition="none", hovertemplate="%{text}<extra></extra>")
                             for i, (reg, g) in enumerate(ds.groupby("region"))])
            fig.add_hline(y=50, line=dict(color=MUTED, dash="dot", width=1))
            st.plotly_chart(style(fig, f"Regional comparison: Product {product}", "% of weeks that kept revenue",
                                  height=380, hover="closest").update_layout(barmode="group")
                            .update_yaxes(range=[0, 100]), width="stretch")
            howto("Same discount depth, different regions. Similar bars mean the effect repeats across regions.")
        else:
            st.info(f"No discount analysis for Product {product}.")

    st.divider()
    st.subheader("Plan a promotion")
    howto("What if the company runs a discount in the forecast period? Choose the discount and the weeks: the "
          "forecast is raised by the uplift past discounts of similar depth achieved (outside Nov–Dec), and lowered "
          "afterwards where customers were seen to buy early. The submitted forecast does not change.")
    fweeks = [w.date() for w in sorted(fc_all["week"].unique())]
    c = st.columns([1.2, 2.2, 1.6])
    depth = c[0].slider("Discount", 5, 60, 20, 5, format="%d%%", key="promo_depth") / 100
    start, end = c[1].select_slider("Promotion weeks", options=fweeks, value=(fweeks[3], fweeks[4]),
                                    format_func=lambda w: f"{w:%d %b}", key="promo_weeks")
    scope = c[2].radio("Apply to", ["This product & region", "All products and regions"], key="promo_scope")
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    names = [name] if scope.startswith("This") else sorted(fc_all["series"].unique())
    sims = {n: simulate_promo(n, int(n.rsplit(" ", 1)[1]), depth, start, end) for n in names}
    base = sum(r["base"] for r in sims.values())
    plan = sum(r["plan"] for r in sims.values())
    on = next(iter(sims.values()))["on"]
    rev_base = sum((r["base"] * r["price"]).sum() for r in sims.values())
    rev_plan = sum((r["plan"] * r["paid"]).sum() for r in sims.values())
    extra, after_change = (plan - base)[on].sum(), (plan - base)[~on].sum()
    break_even = 1 / (1 - depth)

    k = st.columns(4)
    k[0].metric("Uplift", f"{plan[on].sum() / base[on].sum():.2f}x",
                f"break-even at {depth:.0%} off: {break_even:.2f}x", delta_color="off")
    k[1].metric("Extra units", f"{extra:+,.0f}", f"during the {on.sum()} promotion week(s)", delta_color="off")
    k[2].metric("After the promotion", f"{after_change:+,.0f}", "units (customers who bought early)",
                delta_color="off")
    k[3].metric(f"Revenue, {H} weeks", f"€{rev_plan - rev_base:+,.0f}", f"{rev_plan / rev_base - 1:+.1%} vs no promotion",
                delta_color="off")

    fig = go.Figure()
    fig.add_vrect(x0=start - pd.Timedelta(days=3), x1=end + pd.Timedelta(days=3), fillcolor=FC_C, opacity=0.10,
                  line_width=0, annotation_text=f"{depth:.0%} off", annotation_position="top left")
    fig.add_trace(line(base.index, base.values, "Forecast without promotion", MUTED, dash="dash"))
    fig.add_trace(line(plan.index, plan.values, "With the promotion", FC_C, width=3))
    st.plotly_chart(style(fig, f"Forecast with and without the promotion: {scope if len(names) > 1 else name}",
                          "Units", height=360), width="stretch")

    if len(names) == 1:
        r = sims[name]
        lines = [f"Evidence: {r['weeks']} past discount weeks of {r['source']} at {max(depth - C.PROMO_PLAN_NEAR, 0):.0%}"
                 f"–{depth + C.PROMO_PLAN_NEAR:.0%} off (outside Nov–Dec) sold {r['uplift']:.2f}x normal."
                 if r["weeks"] else f"Evidence: no past discounts near {depth:.0%} off, so no uplift is assumed."]
        if r["uplift"] < 1:
            lines.append(f"Note: past discounts at this depth did not raise sales of {name}, so the planner assumes "
                         "no uplift (1.00x).")
        lines.append(f"Verdict: to keep revenue at {depth:.0%} off, sales must reach {break_even:.2f}x, so this "
                     f"promotion would {'raise' if rev_plan >= rev_base else 'lower'} revenue by "
                     f"€{abs(rev_plan - rev_base):,.0f} over the {H} weeks.")
        if any(r["dip"]):
            lines.append("After: " + ", ".join(f"week +{i} {d:+.0%}" for i, d in enumerate(r["dip"], 1) if d)
                         + " (customers bought early).")
        note(*lines)
    else:
        rows = [dict(series=n, uplift=r["used"], weeks=r["weeks"], source=r["source"],
                     extra=(r["plan"] - r["base"]).sum(),
                     revenue=(r["plan"] * r["paid"]).sum() - (r["base"] * r["price"]).sum()) for n, r in sims.items()]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
            "series": "Series", "uplift": st.column_config.NumberColumn("Uplift used", format="%.2fx"),
            "weeks": st.column_config.NumberColumn("Past weeks", help="Discount weeks the uplift is based on"),
            "source": "Based on", "extra": st.column_config.NumberColumn("Net extra units", format="%+.0f"),
            "revenue": st.column_config.NumberColumn("Revenue change €", format="%+.0f")})
        st.caption("Uplift is never below 1.00x: where past discounts did not raise sales, no uplift is assumed.")

    if len(disc):
        st.subheader("Discount weeks")
        st.dataframe(disc[["week", "price", "regular_price", "discount_pct", "units", "baseline_units", "incremental",
                           "uplift", "break_even_uplift", "kept_revenue", "is_holiday"]],
                     hide_index=True, width="stretch", column_config={
                         "week": st.column_config.DateColumn("Week"),
                         "price": st.column_config.NumberColumn("Price", format="€%.2f"),
                         "regular_price": st.column_config.NumberColumn("Regular", format="€%.2f"),
                         "discount_pct": st.column_config.NumberColumn("Discount", format="percent"),
                         "units": st.column_config.NumberColumn("Units", format="%.0f"),
                         "baseline_units": st.column_config.NumberColumn("Baseline", format="%.0f"),
                         "incremental": st.column_config.NumberColumn("Incremental", format="%+.0f"),
                         "uplift": st.column_config.NumberColumn("Uplift (x)", format="%.2f"),
                         "break_even_uplift": st.column_config.NumberColumn("Break-even (x)", format="%.2f"),
                         "kept_revenue": "Kept revenue", "is_holiday": "Nov–Dec"})

# ================================================================== 6. Forecast
elif page == "forecast":
    st.title("Forecast")
    fc_weekly = fc_all.groupby("week")["forecast_units"].sum()
    weekly = hist.groupby("week")["units"].sum()
    _, ly_all = history_and_forecast(weekly, fc_weekly, "")
    sf = summary["season_factor_avg"].median()
    note(f"What we forecast: {fc_weekly.sum():,.0f} units over the next {H} weeks, at regular prices and without "
         "promotions (add those on top if planned).",
         f"How: each product starts from its recent normal level (last 8 weeks, promotions removed) and eases "
         f"{sf - 1:+.0%} on average for the quieter spring months. Five methods were tested on past data; the most "
         "accurate one is used, never one that just copies last week.")
    c1, c2 = st.columns([3, 2])
    with c1:
        k = st.columns(2)
        k[0].metric(f"Forecast, next {H} weeks (units)", f"{fc_weekly.sum():,.0f}",
                    f"{fc_weekly.sum() / ly_all.sum() - 1:+.0%} vs same weeks last year", delta_color="off")
        flagged = summary[summary["low_confidence"] | summary["off_baseline"]].index.tolist()
        k[1].metric("Flagged series", f"{len(flagged)}", ", ".join(flagged) or "none", delta_color="off")
    with c2:
        table = fc_all.pivot_table(index="product_label", columns="region", values="forecast_units", aggfunc="sum",
                                   margins=True, margins_name="Total")
        table.index.name = None
        st.dataframe(table, width="stretch", column_config={c: st.column_config.NumberColumn(format="localized")
                                                            for c in table.columns})

    st.divider()
    region, product = series_picker(hist)
    name = f"{region} {product}"
    s = hist[(hist["region"] == region) & (hist["product"] == product)].sort_values("week")
    info = summary.loc[name]
    chosen = info.method
    if info.low_confidence:
        st.warning("Low confidence: the current product version has a short history, too short to backtest. "
                   "The forecast is its current level (median of the base line's last 8 weeks) × the company "
                   "spring seasonality.")
    if info.off_baseline:
        st.warning(f"The {H}-week forecast is {info.ratio_to_baseline:.2f}x {H} × the current level. "
                   "Check before using it.")

    f = fc_all[fc_all["series"] == name].set_index("week")["forecast_units"]
    hs = s.set_index("week")
    fig, ly = history_and_forecast(hs["units"], f, f"Base forecast ({chosen})", base=hs["base_units"],
                                   events=hs["is_event"].astype(bool))
    fig.add_trace(go.Scatter(x=f.index, y=[info.base_level_weekly] * len(f), name="Current level", mode="lines",
                             line=dict(color=MUTED, width=1.5, dash="dot"),
                             hovertemplate="Current level: %{y:,.0f}<extra></extra>"))
    note(f"{name}: {f.sum():,.0f} units over {H} weeks (about {f.mean():,.0f} a week), starting from its normal "
         f"level of {info.base_level_weekly:,.0f} a week"
         + (f" and easing {info.season_factor_avg - 1:+.0%} for spring" if chosen == "seasonal" else "") + ". "
         + (f"Last year the same weeks sold {ly.sum():,.0f}, including promotions. " if ly.notna().any() else ""),
         "How to read: black = actual sales, green = normal demand without events, shaded weeks = promotions or "
         "Nov–Dec, orange = the forecast, dashed grey = the same weeks last year.")
    k = st.columns(5)
    k[0].metric(f"Next {H} weeks", f"{f.sum():,.0f}",
                f"units · last year {ly.sum():,.0f}" if ly.notna().any() else "units", delta_color="off")
    k[1].metric("Method", chosen, f"base-week MAPE {info.spring_base_mape:.0f}%" if pd.notna(info.spring_base_mape)
                else "low confidence", delta_color="off",
                help="Same-season test (spring last year), on base weeks: no promotion, outside Nov–Dec.")
    k[2].metric("Current level / week", f"{info.base_level_weekly:,.0f}", "base line, last 8 weeks",
                delta_color="off")
    k[3].metric("Spring seasonality", f"{info.season_factor_avg:.2f}x", "vs the level weeks", delta_color="off")
    k[4].metric("Assumed price", f"€{info.assumed_price:,.2f}", "regular price", delta_color="off")
    st.plotly_chart(style(fig, None, "Units", height=440), width="stretch")
    ups = {c.split("_", 1)[1]: info[c] for c in summary.columns if c.startswith("uplift_") and pd.notna(info[c])}
    st.info(f"**Promotions are not in this forecast.** If one is planned: {info.promo_note}. "
            + ("Average uplift by depth in this series' history: "
               + ", ".join(f"{k} {(v - 1) * 100:+.0f}%" for k, v in ups.items()) + "." if ups else ""))

    with st.expander("How the method was chosen: backtest and accuracy"):
        res = D["backtest_results"]
        res = res[res["series"] == name].sort_values(["score", "mape"], na_position="last")
        bt = D["backtest_forecasts"]
        bt = bt[bt["series"] == name]
        show = st.multiselect("Methods", res["method"].tolist(), default=[chosen] if chosen in res["method"].values
                              else res["method"].tolist()[:1],
                              help=f"Each line is one {H}-week forecast made from an earlier week, using only data "
                                   "available then.")
        fig = go.Figure()
        if len(bt):
            a = s[(s["week"] >= bt["week"].min()) & (s["week"] <= bt["week"].max())]
            fig.add_trace(go.Scatter(x=a["week"], y=a["units"], name="Actual", line=dict(color=INK, width=3)))
        for m in show:
            i = C.METHODS.index(m) if m in C.METHODS else 0
            for j, (o, g) in enumerate(bt[bt["method"] == m].groupby("origin_week")):
                fig.add_trace(go.Scatter(x=g["week"], y=g["forecast"], name=m, legendgroup=m, showlegend=j == 0,
                                         line=dict(color=SLOTS[i % len(SLOTS)], width=2.5 if m == chosen else 1.5),
                                         hovertemplate=f"{m}, from {o:%d %b %Y}: " + "%{y:,.0f}<extra></extra>"))
        st.plotly_chart(style(fig, "Backtest: actual sales vs past forecasts", "Units", hover="closest"),
                        width="stretch")
        tbl = res[["method", "score", "spring_base_mape", "base_mape", "base_bias_pct", "mape", "bias_pct"]].assign(
            method=lambda d: d["method"].where(d["method"] != chosen, d["method"] + "  ★ chosen"))
        st.dataframe(tbl.style.apply(lambda r: [HIGHLIGHT + "; font-weight: 600" if r.method.endswith("chosen")
                                                else ""] * len(r), axis=1),
                     hide_index=True, width="stretch",
                     column_config={"method": "Method",
                                    "score": st.column_config.NumberColumn("Score", format="%.1f",
                                                                           help="Lower is better"),
                                    "spring_base_mape": st.column_config.NumberColumn("Same-season base MAPE %",
                                                                                      format="%.1f"),
                                    "base_mape": st.column_config.NumberColumn("Rolling base MAPE %", format="%.1f"),
                                    "base_bias_pct": st.column_config.NumberColumn("Rolling base bias %",
                                                                                   format="%+.1f",
                                                                                   help="> 0: forecast too high"),
                                    "mape": st.column_config.NumberColumn("Rolling MAPE %, all weeks", format="%.1f"),
                                    "bias_pct": st.column_config.NumberColumn("Bias %, all weeks", format="%+.1f")})
        st.caption("Base weeks = no promotion and outside Nov–Dec: what the regular-price forecast should match. "
                   "In each test, 'seasonal' only uses the seasonality seen before that test's start. Naive is "
                   "never the final method; a falling or off-level series uses 'seasonal'.")

# ================================================================== 7. Inventory plan
elif page == "plan":
    st.title("Inventory plan")
    done = folder / "planning_results.csv"
    if not done.exists():
        start_planning(folder)
        log = folder / "planning.log"
        text = log.read_text(errors="ignore") if log.exists() else ""
        if "Traceback" in text:
            st.error("The inventory plan could not be computed: " + text.strip().splitlines()[-1])
        elif not log.exists():
            st.info("No inventory plan for these results yet: run `python planning.py <file> --out <folder>`.")
        else:
            wait_for_plan(done)
        st.stop()
    import planning as P  # inventory arithmetic only (bias correction, safety stock); no model is fitted here
    importlib.reload(P)  # same reason as config above
    PL = load_plan(str(folder), done.stat().st_mtime)
    note("What this is: how much to order per product and region for the next 13 weeks, so that the forecast is "
         "covered and unexpected demand rarely runs out.",
         "How: for each series 5 forecasting methods (seasonal naive, exponential smoothing, damped trend, price "
         "regression, ARIMAX), each with and without seasonality, were tested on past 13-week periods; the most "
         "accurate is used. Order = forecast + bias fix (half of the method's past over- or under-forecast) + "
         "safety stock (from the method's past forecast errors and the service level).")
    c1, c2 = st.columns([1.4, 2], vertical_alignment="bottom")
    sl = c1.radio("Service level", list(C.Z_BY_SERVICE), index=list(C.Z_BY_SERVICE).index(C.SERVICE_LEVEL),
                  format_func=lambda v: f"{v:.0%}", horizontal=True, key="plan_sl",
                  help="Chance that demand over the 13 weeks stays within the order. Higher = more safety stock.")
    conservative = c2.toggle("Conservative safety stock (errors of whole 13-week periods)",
                             value=C.SIGMA_MODE == "total", key="plan_sigma",
                             help="Uses the spread of past 13-week total errors instead of weekly errors. Use it "
                                  "when forecast errors come in streaks (they do in this data).")
    bt_all = PL["backtest"]
    rows = []
    for _, r in PL["results"].iterrows():
        chosen = bt_all[(bt_all["series"] == r["series"]) & (bt_all["method"] == r["chosen_method"])]
        inv = P.inventory(r["horizon_forecast_F"], chosen, sl, "total" if conservative else "weekly",
                          fallback_sigma=r["sigma_week"])
        rows.append({**r.to_dict(), **inv})
    plan_t = pd.DataFrame(rows)
    tot = plan_t[["horizon_forecast_F", "bias_fix_units", "safety_stock", "order"]].sum()
    k = st.columns(4)
    k[0].metric(f"Forecast, next {H} weeks", f"{tot.horizon_forecast_F:,.0f}", "units, best method per series",
                delta_color="off")
    k[1].metric("Bias fix", f"{tot.bias_fix_units:+,.0f}", "half of past over/under-forecast", delta_color="off")
    k[2].metric("Safety stock", f"{tot.safety_stock:,.0f}", f"at {sl:.0%} service level", delta_color="off")
    k[3].metric("Recommended order", f"{tot.order:,.0f}", "units", delta_color="off")

    fig = go.Figure()
    for col, label, color in (("horizon_forecast_F", "Forecast", SLOTS[0]), ("bias_fix_units", "Bias fix", SLOTS[1]),
                              ("safety_stock", "Safety stock", SLOTS[2])):
        fig.add_trace(go.Bar(x=plan_t["series"], y=plan_t[col], name=label, marker=dict(color=color, cornerradius=4),
                             customdata=fmt_labels(plan_t[col], "{:+,.0f}" if col == "bias_fix_units" else "{:,.0f}"),
                             hovertemplate=f"{label}: " + "%{customdata}<extra></extra>"))
    fig.update_layout(barmode="relative", bargap=0.35)
    st.plotly_chart(style(fig, "Recommended order per series = forecast + bias fix + safety stock", "Units",
                          height=420), width="stretch")
    howto("Each bar is one product in one region. A negative bias fix (below zero) means the method tended to "
          "forecast too high, so the order is reduced.")

    low = plan_t[plan_t["flags"].str.contains("low confidence", na=False)]
    if len(low):
        st.warning("**Low confidence:** " + "; ".join(
            f"{r.series} ({r.flags.split('; ', 1)[-1].replace(': low confidence', '')})" for r in low.itertuples()))
    show = plan_t.assign(backtest_error=plan_t["backtest_error"] * 100, bias=plan_t["bias"] * 100,
                         horizon_forecast_F=plan_t["horizon_forecast_F"].round(), order=plan_t["order"].round())
    st.dataframe(show[["series", "chosen_method", "backtest_error", "error_metric", "windows", "horizon_forecast_F",
                       "bias", "cf", "bias_fix_units", "sigma_week", "safety_stock", "order", "cv", "variability"]],
                 hide_index=True, width="stretch",
                 column_config={"series": "Series", "chosen_method": "Method (authorized)",
                                "backtest_error": st.column_config.NumberColumn("Backtest error %", format="%.1f"),
                                "error_metric": "Metric", "windows": "Test periods",
                                "horizon_forecast_F": st.column_config.NumberColumn("Forecast", format="localized"),
                                "bias": st.column_config.NumberColumn("Bias %", format="%+.1f",
                                                                      help="> 0: forecasts were too high"),
                                "cf": st.column_config.NumberColumn("Correction", format="%.3f"),
                                "bias_fix_units": st.column_config.NumberColumn("Bias fix", format="%+.0f"),
                                "sigma_week": st.column_config.NumberColumn("Error / week", format="%.0f"),
                                "safety_stock": st.column_config.NumberColumn("Safety stock", format="%.0f"),
                                "order": st.column_config.NumberColumn("Order", format="localized"),
                                "cv": st.column_config.NumberColumn("CV", format="%.2f",
                                                                    help="Weekly sales spread: std / mean"),
                                "variability": "Demand"})
    st.caption("Demand: steady (CV < 0.40), moderate (0.40-0.80), spiky (> 0.80). '+season' = the method uses the "
               "monthly seasonal pattern. To force a method for a series, set METHOD_OVERRIDE in config.py.")

    with st.expander("Method comparison and data adjustments per series"):
        region, product = series_picker(hist)
        name = f"{region} {product}"
        m = PL["methods"][PL["methods"]["series"] == name].sort_values("error")
        m = m.assign(error=m["error"] * 100, bias=m["bias"] * 100,
                     method=m["method"].where(~m["chosen"], m["method"] + "  ★ chosen"))
        st.dataframe(m[["method", "error", "bias", "windows", "eligible"]], hide_index=True, width="stretch",
                     column_config={"method": "Method",
                                    "error": st.column_config.NumberColumn("Error %", format="%.1f"),
                                    "bias": st.column_config.NumberColumn("Bias %", format="%+.1f"),
                                    "windows": "Test periods",
                                    "eligible": st.column_config.CheckboxColumn(
                                        "Eligible", help="Ran in every test period (seasonal naive needs a full "
                                                         "year of history)")})
        adj = PL["adjustments"]
        adj = adj[adj["series"] == name] if len(adj) else adj
        st.markdown(f"**Data adjustments for {name}** ({len(adj)}): promo weeks replaced by normal sales for the "
                    "smoothing methods, unexplained spikes capped, and where training starts after a break.")
        st.dataframe(adj, hide_index=True, width="stretch")
    c = st.columns(len(PL["bytes"]))
    for i, (f, b) in enumerate(PL["bytes"].items()):
        c[i].download_button(PLAN_DOWNLOADS[f][0], b, f, icon=":material/download:", key=f"plan_dl_{f}",
                             width="stretch")

# ================================================================== 8. Download
elif page == "download":
    st.title("Download")
    note("Which file: forecast_submission.csv is the forecast to hand in (same layout as the sales sheet). The "
         "others explain how it was made: per-week detail, the method per series, the backtest scores and the "
         "promotion uplift to add if a promotion is planned. All files cover every series.")
    for i, (f, (title, what)) in enumerate(DOWNLOADS.items()):
        if f not in D["bytes"]:
            continue
        with st.container(border=True):
            c1, c2 = st.columns([4, 1.3], vertical_alignment="center")
            c1.markdown(f"**{title}**  \n`{f}` · {what}")
            c2.download_button("Download", D["bytes"][f], f, "text/csv", icon=":material/download:", key=f"dl_{f}",
                               type="primary" if i == 0 else "secondary", width="stretch")
    for f, (title, what) in PLAN_DOWNLOADS.items():
        if (folder / f).exists():
            with st.container(border=True):
                c1, c2 = st.columns([4, 1.3], vertical_alignment="center")
                c1.markdown(f"**{title}**  \n`{f}` · {what}")
                c2.download_button("Download", (folder / f).read_bytes(), f, icon=":material/download:",
                                   key=f"dl_{f}", width="stretch")
    st.subheader("Preview: forecast in submission format")
    st.dataframe(D["forecast_submission"], hide_index=True, width="stretch")
