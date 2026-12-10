import os
import io
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import requests
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from concurrent.futures import ThreadPoolExecutor, as_completed
import statsmodels.api as sm
from statsmodels.tsa.holtwinters import SimpleExpSmoothing, ExponentialSmoothing
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import acf, pacf
from statsmodels.stats.stattools import durbin_watson
import warnings
warnings.filterwarnings("ignore")

S = chr(36)  # Prevents browser copy-paste corruption of the dollar sign

# ---------------------------------------------------------
# 1. PAGE CONFIGURATION, THEME ENGINE & DISPLAY HELPERS
# ---------------------------------------------------------
st.set_page_config(
    page_title="Quantitative Forecasting & Valuation Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

def get_finnhub_api_key() -> str:
    """Safely reads FINNHUB_API_KEY from Streamlit Cloud Secrets or environment variables."""
    try:
        key = st.secrets.get("FINNHUB_API_KEY", "")
        if key:
            return str(key).strip()
    except Exception:
        pass
    return os.environ.get("FINNHUB_API_KEY", "").strip()

def apply_theme_css(night_mode: bool):
    """Enforces crisp Night Mode and Light Mode styling, including visible toggles and prominent diagnostic cards."""
    toggle_and_expander_css = """
            /* Toggle track when OFF */
            label[data-baseweb="checkbox"]:has(input:not(:checked)) > div:not(:has(p)):not(:has([data-testid="stWidgetLabel"])) {
                background-color: #94A3B8 !important;
                border: 1.5px solid #475569 !important;
                opacity: 1 !important;
            }
            /* Toggle track when ON */
            label[data-baseweb="checkbox"]:has(input:checked) > div:not(:has(p)):not(:has([data-testid="stWidgetLabel"])) {
                background-color: #2563EB !important;
                border: 1.5px solid #1D4ED8 !important;
                opacity: 1 !important;
            }
            /* Toggle circular thumb */
            label[data-baseweb="checkbox"] > div:not(:has(p)):not(:has([data-testid="stWidgetLabel"])) > div {
                background-color: #FFFFFF !important;
                box-shadow: 0 1px 3px rgba(0, 0, 0, 0.45) !important;
                opacity: 1 !important;
            }
            /* Prominent dashboard-panel styling for expandable diagnostic sections */
            [data-testid="stExpander"] {
                border-radius: 10px !important;
                margin-bottom: 0.75rem !important;
                overflow: hidden !important;
            }
            [data-testid="stExpander"] summary {
                padding: 0.9rem 1.2rem !important;
            }
            [data-testid="stExpander"] summary p {
                font-size: 1.06rem !important;
                font-weight: 600 !important;
                letter-spacing: 0.01em !important;
            }
    """
    if night_mode:
        st.markdown(
            f"""
            <style>
            :root {{
                color-scheme: dark;
                --background-color: #0B0F17;
                --secondary-background-color: #161E2E;
                --text-color: #F3F4F6;
            }}
            .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
                background-color: #0B0F17 !important;
                color: #F3F4F6 !important;
            }}
            [data-testid="stHeader"] {{
                background-color: rgba(11, 15, 23, 0.92) !important;
            }}
            [data-testid="stSidebar"], [data-testid="stSidebarContent"] {{
                background-color: #131924 !important;
                color: #F3F4F6 !important;
                border-right: 1px solid #263142 !important;
            }}
            [data-testid="stVerticalBlockBorderWrapper"] {{
                background-color: #161E2E !important;
                border-color: #2A3548 !important;
            }}
            h1, h2, h3, h4, h5, h6, p, li, label,
            [data-testid="stMetricValue"], [data-testid="stMetricLabel"] {{
                color: #F3F4F6 !important;
            }}
            [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p, .stCaption {{
                color: #CBD5E1 !important;
            }}
            [data-testid="stExpander"] {{
                background-color: #161E2E !important;
                border: 1.5px solid #2A3548 !important;
                box-shadow: 0 2px 8px rgba(0, 0, 0, 0.28) !important;
            }}
            [data-testid="stExpander"] summary, [data-testid="stExpander"] summary p,
            [data-testid="stExpander"] summary svg {{
                color: #F3F4F6 !important;
                fill: #F3F4F6 !important;
            }}
            .stTabs [data-baseweb="tab-list"] {{
                background-color: transparent !important;
                border-bottom: 1px solid #2A3548 !important;
            }}
            .stTabs [data-baseweb="tab"] {{
                color: #94A3B8 !important;
            }}
            .stTabs [aria-selected="true"] {{
                color: #60A5FA !important;
            }}
            [data-testid="stTable"] table, .stTable table,
            [data-testid="stTable"] th, [data-testid="stTable"] td {{
                background-color: #161E2E !important;
                color: #F3F4F6 !important;
                border-color: #2A3548 !important;
            }}
            input, textarea, [data-baseweb="select"] > div {{
                background-color: #0F172A !important;
                color: #F3F4F6 !important;
                border-color: #334155 !important;
            }}
            [data-testid="stAlert"] {{
                background-color: #1E293B !important;
                color: #F3F4F6 !important;
                border-color: #334155 !important;
            }}
            .stDownloadButton button, button[kind="secondary"] {{
                background-color: #1E293B !important;
                color: #F3F4F6 !important;
                border: 1px solid #334155 !important;
            }}
            .stDownloadButton button:hover, button[kind="secondary"]:hover {{
                background-color: #273549 !important;
                border-color: #60A5FA !important;
            }}
            [data-testid="stTooltipIcon"] svg, [data-testid="stTooltipHoverTarget"] svg {{
                stroke: #94A3B8 !important;
                color: #94A3B8 !important;
            }}
            hr {{ border-color: #2A3548 !important; }}
            code {{ background-color: #1E293B !important; color: #7DD3FC !important; }}
            {toggle_and_expander_css}
            </style>
            """,
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f"""
            <style>
            :root {{
                color-scheme: light;
                --background-color: #FFFFFF;
                --secondary-background-color: #F4F6F9;
                --text-color: #111827;
            }}
            .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
                background-color: #FFFFFF !important;
                color: #111827 !important;
            }}
            [data-testid="stHeader"] {{
                background-color: rgba(255, 255, 255, 0.94) !important;
            }}
            [data-testid="stSidebar"], [data-testid="stSidebarContent"] {{
                background-color: #F3F5F8 !important;
                color: #111827 !important;
                border-right: 1px solid #D1D5DB !important;
            }}
            [data-testid="stVerticalBlockBorderWrapper"] {{
                background-color: #FFFFFF !important;
                border-color: #D1D5DB !important;
            }}
            h1, h2, h3, h4, h5, h6, p, li, label,
            [data-testid="stMetricValue"], [data-testid="stMetricLabel"] {{
                color: #111827 !important;
            }}
            [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p, .stCaption {{
                color: #4B5563 !important;
            }}
            [data-testid="stExpander"] {{
                background-color: #F8FAFC !important;
                border: 1.5px solid #CBD5E1 !important;
                box-shadow: 0 2px 6px rgba(15, 23, 42, 0.06) !important;
            }}
            [data-testid="stExpander"] summary, [data-testid="stExpander"] summary p,
            [data-testid="stExpander"] summary svg {{
                color: #0F172A !important;
                fill: #0F172A !important;
            }}
            .stTabs [data-baseweb="tab-list"] {{
                background-color: transparent !important;
                border-bottom: 1px solid #D1D5DB !important;
            }}
            .stTabs [data-baseweb="tab"] {{
                color: #4B5563 !important;
            }}
            .stTabs [aria-selected="true"] {{
                color: #1D4ED8 !important;
            }}
            [data-testid="stTable"] table, .stTable table,
            [data-testid="stTable"] th, [data-testid="stTable"] td {{
                background-color: #FFFFFF !important;
                color: #111827 !important;
                border-color: #E5E7EB !important;
            }}
            input, textarea, [data-baseweb="select"] > div {{
                background-color: #FFFFFF !important;
                color: #111827 !important;
                border-color: #CBD5E1 !important;
            }}
            [data-testid="stAlert"] {{
                background-color: #EFF6FF !important;
                color: #1E3A8A !important;
                border-color: #BFDBFE !important;
            }}
            .stDownloadButton button, button[kind="secondary"] {{
                background-color: #F8FAFC !important;
                color: #0F172A !important;
                border: 1px solid #CBD5E1 !important;
            }}
            .stDownloadButton button:hover, button[kind="secondary"]:hover {{
                background-color: #EFF6FF !important;
                border-color: #1D4ED8 !important;
            }}
            [data-testid="stTooltipIcon"] svg, [data-testid="stTooltipHoverTarget"] svg {{
                stroke: #475569 !important;
                color: #475569 !important;
            }}
            [data-baseweb="checkbox"]:has(input:not(:checked)) > span:first-of-type {{
                background-color: #FFFFFF !important;
                border: 1.5px solid #475569 !important;
            }}
            [data-baseweb="radio"] > div:first-of-type {{
                border-color: #475569 !important;
            }}
            hr {{ border-color: #E5E7EB !important; }}
            code {{ background-color: #F1F5F9 !important; color: #0F172A !important; }}
            {toggle_and_expander_css}
            </style>
            """,
            unsafe_allow_html=True
        )

def get_plotly_theme(night_mode: bool):
    if night_mode:
        return {
            "template": "plotly_dark",
            "paper_bg": "#161E2E",
            "plot_bg": "#161E2E",
            "font_color": "#F3F4F6",
            "grid_color": "rgba(255,255,255,0.12)",
            "line_primary": "#60A5FA",
            "line_trend": "#F87171",
            "line_seasonal": "#4ADE80",
            "line_resid": "#C084FC",
            "band_color": "rgba(96, 165, 250, 0.20)",
            "pi_fill": "rgba(96, 165, 250, 0.16)",
            "band_line": "#60A5FA"
        }
    return {
        "template": "plotly_white",
        "paper_bg": "#FFFFFF",
        "plot_bg": "#FFFFFF",
        "font_color": "#111827",
        "grid_color": "rgba(17, 24, 39, 0.10)",
        "line_primary": "#1D4ED8",
        "line_trend": "#DC2626",
        "line_seasonal": "#16A34A",
        "line_resid": "#7C3AED",
        "band_color": "rgba(29, 78, 216, 0.14)",
        "pi_fill": "rgba(29, 78, 216, 0.12)",
        "band_line": "#1D4ED8"
    }

def render_page_footer(night_mode: bool):
    """Renders a high-contrast institutional footer synced cleanly to Light and Night Mode."""
    if night_mode:
        bg_col, border_col = "#161E2E", "#2A3548"
        title_col, body_col, muted_col = "#F9FAFB", "#E2E8F0", "#94A3B8"
    else:
        bg_col, border_col = "#F8FAFC", "#CBD5E1"
        title_col, body_col, muted_col = "#0F172A", "#1E293B", "#475569"

    st.markdown(
        f"""
        <div style="
            margin-top: 2.5rem;
            padding: 1.25rem 1.5rem;
            background-color: {bg_col};
            border: 1px solid {border_col};
            border-radius: 10px;
            text-align: center;
            line-height: 1.75;
        ">
            <div style="color: {title_col}; font-size: 0.96rem; font-weight: 700;">
                Business Forecasting Project &middot; College of Business Administration, King Saud University
            </div>
            <div style="color: {body_col}; font-size: 0.92rem; margin-top: 0.15rem;">
                Designed &amp; Developed by <strong style="color: {title_col};">Sulaiman AlSaqer</strong> &amp; <strong style="color: {title_col};">Fahad AlSaab</strong> &middot; Supervised by <strong style="color: {title_col};">Prof. Fuad AlAwwad</strong>
            </div>
            <div style="color: {muted_col}; font-size: 0.82rem; margin-top: 0.35rem; font-style: italic;">
                Data Sources: SEC EDGAR (10-Q/10-K), Yahoo Finance &amp; Finnhub &middot; For academic and educational purposes only; not financial advice.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

def format_scaled_val(val, u_suf, decimals=1):
    """Formats dollar-million metrics cleanly as $123,456.7M."""
    if u_suf == f"{S}M":
        sign = "-" if val < 0 else ""
        return f"{sign}{S}{abs(val):,.{decimals}f}M"
    return f"{val:,.{decimals}f} {u_suf}"

def render_static_metric(label, value, subtext):
    """Renders a metric with neutral subtext and zero directional arrows across all Streamlit versions."""
    try:
        st.metric(label=label, value=value, delta=subtext, delta_color="off", delta_arrow="off")
    except TypeError:
        st.metric(label=label, value=value)
        st.caption(subtext)

# ---------------------------------------------------------
# 2. SIDEBAR: APPEARANCE, LIVE TICKER & MODEL CONTROLS
# ---------------------------------------------------------
st.sidebar.title("Data & Model Controls")
night_mode = st.sidebar.toggle(
    "Night Mode",
    value=True,
    help="Switch dashboard and charts between Night Mode and Light Mode (ideal for white-page reports)."
)
apply_theme_css(night_mode)
ptheme = get_plotly_theme(night_mode)

st.title("Quantitative Financial Forecasting & Valuation")

ticker_symbol = st.sidebar.text_input("US Ticker Symbol:", value="NVDA").upper().strip()
target_metric = st.sidebar.selectbox(
    "Primary Forecast Series:",
    ["Total Revenue", "Operating Income", "EBITDA", "Operating Cash Flow", "Net Income"]
)
max_hist_quarters = st.sidebar.slider(
    "Historical Quarters to Include:",
    min_value=8,
    max_value=24,
    value=16,
    step=4
)

eval_mode = st.sidebar.radio(
    "Accuracy Evaluation Method:",
    ["Walk-Forward One-Step-Ahead (No Lookahead)", "Holdout Split (Last 4 Quarters)"]
)

selection_metric = st.sidebar.radio(
    "Champion Selection Metric:",
    ["RMSE (%)", "MAPE (%)"],
    help="RMSE (%) = RMSE / Mean(|Actual|) x 100%. Penalizes large outlier misses and acts as an error standard deviation for Bear/Bull and Monte Carlo bands."
)

reg_mode = st.sidebar.radio(
    "Linear Regression Mode:",
    ["Time-Trend (Simple)", "Seasonal Dummies (Q1-Q3)"],
    help="Time-Trend fits Y = a + b*t. Seasonal Dummies adds Q1, Q2, and Q3 indicator variables (Q4 baseline)."
)

forecast_horizon = st.sidebar.slider("Forecast Chart Horizon (Quarters):", min_value=2, max_value=8, value=4)
wacc_input = st.sidebar.slider("Base WACC (%):", min_value=5.0, max_value=18.0, value=10.0, step=0.25) / 100.0
terminal_g = st.sidebar.slider("Terminal Growth Rate (%):", min_value=1.0, max_value=4.0, value=2.50, step=0.05) / 100.0
max_dcf_yr1_cap = st.sidebar.slider("Max Yr-1 DCF Growth Cap (%):", min_value=15, max_value=60, value=35, step=5) / 100.0
enable_peers = st.sidebar.checkbox(
    "Fetch Live Sector Peer Multiples",
    value=True,
    help="Pulls live P/E and EV/EBITDA from 5 sector rivals for Tab 2 relative valuation."
)

if not ticker_symbol:
    st.info("Enter a valid US ticker symbol (e.g., GOOG, NVDA, MSFT) in the sidebar to begin.")
    render_page_footer(night_mode)
    st.stop()

# ---------------------------------------------------------
# 3. DATA UTILITIES (CLOUD-RESILIENT SEC + FINNHUB + YAHOO)
# ---------------------------------------------------------
SECTOR_PEERS = {
    "Technology": ["AAPL", "MSFT", "NVDA", "AVGO", "ORCL", "CRM", "ADBE"],
    "Communication Services": ["GOOGL", "META", "NFLX", "DIS", "CMCSA", "TMUS", "TTD"],
    "Consumer Cyclical": ["AMZN", "TSLA", "HD", "MCD", "NKE", "LOW", "BKNG"],
    "Consumer Defensive": ["WMT", "COST", "PG", "KO", "PEP", "PM", "MDLZ"],
    "Healthcare": ["LLY", "UNH", "JNJ", "ABBV", "MRK", "TMO", "ABT"],
    "Financial Services": ["JPM", "V", "MA", "BAC", "WFC", "GS", "BLK"],
    "Industrials": ["GE", "CAT", "RTX", "HON", "UNP", "DE", "ETN"],
    "Energy": ["XOM", "CVX", "COP", "EOG", "SLB", "MPC", "PSX"],
    "Utilities": ["NEE", "SO", "DUK", "CEG", "SRE", "AEP", "EXC"],
    "Real Estate": ["PLD", "AMT", "EQIX", "SPG", "PSA", "O", "WELL"],
    "Basic Materials": ["LIN", "SHW", "FCX", "ECL", "APD", "NEM", "NUE"]
}

DUAL_CLASS_SIBLINGS = [
    {"GOOG", "GOOGL"},
    {"BRK-A", "BRK-B", "BRK.A", "BRK.B"},
    {"FOX", "FOXA"},
    {"NWS", "NWSA"},
    {"Z", "ZG"},
    {"UA", "UAA"},
    {"LEN", "LEN-B"},
    {"BF-A", "BF-B"}
]

YF_ROW_PRIORITIES = {
    "Total Revenue": ["Total Revenue", "Operating Revenue", "Revenue"],
    "Operating Income": ["Operating Income", "EBIT", "Total Operating Income As Reported"],
    "EBIT": ["EBIT", "Operating Income", "Total Operating Income As Reported"],
    "EBITDA": ["EBITDA", "Normalized EBITDA"],
    "Net Income": ["Net Income", "Net Income Common Stockholders", "Net Income Continuous Operations"],
    "Operating Cash Flow": ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"],
    "Free Cash Flow": ["Free Cash Flow"],
    "Tax Provision": ["Tax Provision"],
    "Pretax Income": ["Pretax Income"],
    "Depreciation": ["Reconciled Depreciation", "Depreciation And Amortization In Income Statement", "Depreciation"],
    "Total Assets": ["Total Assets"],
    "Stockholders Equity": ["Stockholders Equity", "Common Stock Equity", "Total Equity Gross Minority Interest"]
}

def map_sic_to_sector(sic_code):
    """Maps official SEC EDGAR 4-digit SIC codes to standard sector peer groups."""
    try:
        sic = int(str(sic_code).strip())
    except Exception:
        return "Technology"

    if sic == 6798 or (6500 <= sic <= 6553):
        return "Real Estate"
    if 6000 <= sic <= 6799:
        return "Financial Services"
    if (2833 <= sic <= 2836) or (3841 <= sic <= 3851) or (8000 <= sic <= 8099):
        return "Healthcare"
    if (1300 <= sic <= 1389) or sic == 2911 or (4610 <= sic <= 4619):
        return "Energy"
    if 4911 <= sic <= 4941:
        return "Utilities"
    if (4812 <= sic <= 4899) or (7812 <= sic <= 7999):
        return "Communication Services"
    if (3570 <= sic <= 3579) or (3661 <= sic <= 3679) or (3812 <= sic <= 3829) or (7370 <= sic <= 7379):
        return "Technology"
    if (2000 <= sic <= 2199) or (2840 <= sic <= 2844) or (5400 <= sic <= 5499) or sic == 5912:
        return "Consumer Defensive"
    if (2300 <= sic <= 2599) or (3711 <= sic <= 3716) or (5300 <= sic <= 5999) or (7011 <= sic <= 7299):
        return "Consumer Cyclical"
    if (1000 <= sic <= 1499) or (2600 <= sic <= 2899) or (3300 <= sic <= 3399):
        return "Basic Materials"
    if (1500 <= sic <= 1799) or (3400 <= sic <= 4799):
        return "Industrials"
    return "Technology"

def deduplicate_by_proximity(df, date_col="end", tol_days=35):
    if df is None or df.empty:
        return pd.DataFrame()
    kept_rows, kept_dates = [], []
    for _, row in df.iterrows():
        dt = row[date_col]
        if not any(abs((dt - kdt).days) <= tol_days for kdt in kept_dates):
            kept_rows.append(row)
            kept_dates.append(dt)
    if not kept_rows:
        return pd.DataFrame()
    return pd.DataFrame(kept_rows).sort_values(date_col).reset_index(drop=True)

def get_sorted_yf_series(df, metric_key):
    if df is None or df.empty:
        return pd.Series(dtype=float)
    df_clean = df.copy()
    try:
        df_clean.columns = pd.to_datetime(df_clean.columns)
        df_clean = df_clean.reindex(sorted(df_clean.columns), axis=1)
    except Exception:
        pass

    idx_lower_map = {str(idx).strip().lower(): idx for idx in df_clean.index}
    for label in YF_ROW_PRIORITIES.get(metric_key, [metric_key]):
        if label.lower() in idx_lower_map:
            s = df_clean.loc[idx_lower_map[label.lower()]].dropna()
            if not s.empty:
                s.index = pd.to_datetime(s.index)
                return s.sort_index().astype(float)

    for idx in df_clean.index:
        if metric_key.lower() in str(idx).lower():
            s = df_clean.loc[idx].dropna()
            if not s.empty:
                s.index = pd.to_datetime(s.index)
                return s.sort_index().astype(float)
    return pd.Series(dtype=float)

def get_ttm_from_yf(df, metric_key):
    s = get_sorted_yf_series(df, metric_key)
    if len(s) >= 4:
        return float(s.iloc[-4:].sum())
    return None

def get_avg_bs_from_yf(df, metric_key):
    """Returns 4-quarter average balance sheet stock for proper flow-to-stock ratios (e.g., DuPont ROE)."""
    s = get_sorted_yf_series(df, metric_key)
    if len(s) >= 4:
        return float(s.iloc[-4:].mean())
    if len(s) > 0:
        return float(s.mean())
    return None

def audit_contiguous_quarters(series):
    if len(series) < 2:
        return series
    dates = series.index
    cut_idx = 0
    for i in range(1, len(dates)):
        if (dates[i] - dates[i - 1]).days > 140:
            cut_idx = i
    return series.iloc[cut_idx:]

def get_monotonic_quarter_labels(index_obj):
    """Assigns strict periodic Q1-Q4 labels immune to 52/53-week fiscal boundary drift."""
    n_pts = len(index_obj)
    if n_pts == 0:
        return ()
    if isinstance(index_obj, pd.DatetimeIndex):
        start_q = int((index_obj[0] - pd.Timedelta(days=15)).quarter)
        return tuple(((start_q - 1 + i) % 4) + 1 for i in range(n_pts))
    return tuple((i % 4) + 1 for i in range(n_pts))

# ---------------------------------------------------------
# 3B. FINNHUB & MULTI-SOURCE LIVE QUOTE / PROFILE FETCHERS
# ---------------------------------------------------------
@st.cache_data(ttl=900, show_spinner=False)
def fetch_finnhub_quote(symbol, fh_key):
    if not fh_key:
        return None
    try:
        r = requests.get(
            f"https://finnhub.io/api/v1/quote?symbol={symbol.upper()}&token={fh_key}",
            timeout=6
        )
        if r.status_code == 200:
            data = r.json()
            px = data.get("c") or data.get("pc")
            if px is not None and float(px) > 0:
                return float(px)
    except Exception:
        pass
    return None

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_finnhub_profile(symbol, fh_key):
    if not fh_key:
        return {}
    try:
        r = requests.get(
            f"https://finnhub.io/api/v1/stock/profile2?symbol={symbol.upper()}&token={fh_key}",
            timeout=6
        )
        if r.status_code == 200:
            data = r.json()
            if isinstance(data, dict) and data.get("ticker"):
                return data
    except Exception:
        pass
    return {}

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_finnhub_metrics(symbol, fh_key):
    if not fh_key:
        return {}
    try:
        r = requests.get(
            f"https://finnhub.io/api/v1/stock/metric?symbol={symbol.upper()}&metric=all&token={fh_key}",
            timeout=6
        )
        if r.status_code == 200:
            return r.json().get("metric", {}) or {}
    except Exception:
        pass
    return {}

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_finnhub_insiders(symbol, fh_key):
    """Fetches Form 4 insider transactions from Finnhub when Yahoo Finance is rate-limited on cloud IPs."""
    if not fh_key:
        return pd.DataFrame()
    try:
        r = requests.get(
            f"https://finnhub.io/api/v1/stock/insider-transactions?symbol={symbol.upper()}&token={fh_key}",
            timeout=8
        )
        if r.status_code != 200:
            return pd.DataFrame()
        items = r.json().get("data", [])
        if not items:
            return pd.DataFrame()
        rows = []
        for tx in items[:25]:
            code = str(tx.get("transactionCode", "")).upper()
            chg = tx.get("change")
            if code == "P":
                tx_label = "Purchase (Open Market)"
            elif code == "S":
                tx_label = "Sale (Open Market)"
            else:
                tx_label = f"Other ({code})" if code else "Non-Open-Market"
            px = tx.get("transactionPrice")
            val = abs(float(chg)) * float(px) if (chg is not None and px is not None and float(px) > 0) else np.nan
            rows.append({
                "Insider": tx.get("name", "N/A"),
                "Start Date": tx.get("transactionDate") or tx.get("filingDate", ""),
                "Shares": abs(int(chg)) if chg is not None else np.nan,
                "Value": round(val, 0) if not np.isnan(val) else np.nan,
                "Transaction": tx_label
            })
        return pd.DataFrame(rows)
    except Exception:
        return pd.DataFrame()

@st.cache_data(ttl=900, show_spinner=False)
def fetch_live_quote_fallback(symbol, fh_key=""):
    """
    Cloud-resilient real market price fallback chain:
    1) Finnhub Official REST API (if FINNHUB_API_KEY configured)
    2) Yahoo Finance v8 Chart endpoint (query1 / query2)
    3) Stooq real-time/daily US equity CSV
    """
    fh_px = fetch_finnhub_quote(symbol, fh_key)
    if fh_px is not None and fh_px > 0:
        return fh_px, "Finnhub API", None

    browser_headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
        "Accept": "application/json,text/plain,*/*"
    }

    for host in ("query1.finance.yahoo.com", "query2.finance.yahoo.com"):
        try:
            url = f"https://{host}/v8/finance/chart/{symbol}?interval=1d&range=5d"
            r = requests.get(url, headers=browser_headers, timeout=6)
            if r.status_code == 200:
                payload = r.json()
                res_list = payload.get("chart", {}).get("result", [])
                if res_list:
                    meta = res_list[0].get("meta", {})
                    px = meta.get("regularMarketPrice") or meta.get("chartPreviousClose") or meta.get("previousClose")
                    if px is not None and float(px) > 0:
                        return float(px), "Yahoo Chart API", meta.get("longName") or meta.get("shortName")
        except Exception:
            continue

    try:
        stooq_sym = symbol.lower().replace(".", "-")
        url_stooq = f"https://stooq.com/q/l/?s={stooq_sym}.us&f=sd2t2ohlcv&h&e=csv"
        r_st = requests.get(url_stooq, headers=browser_headers, timeout=6)
        if r_st.status_code == 200 and r_st.text:
            df_st = pd.read_csv(io.StringIO(r_st.text))
            if not df_st.empty and "Close" in df_st.columns:
                close_val = pd.to_numeric(df_st["Close"].iloc[0], errors="coerce")
                if pd.notna(close_val) and float(close_val) > 0:
                    return float(close_val), "Stooq Market Data", None
    except Exception:
        pass

    return None, None, None

@st.cache_data(ttl=3600, show_spinner=False)
def load_company_data(symbol):
    """Fetches Yahoo Finance datasets with per-property isolation so a partial rate-limit never aborts everything."""
    tk = yf.Ticker(symbol)
    info = {}
    q_inc = pd.DataFrame()
    q_cf = pd.DataFrame()
    q_bs = pd.DataFrame()
    ins_tx = pd.DataFrame()
    inst_holders = pd.DataFrame()
    fast_price = None

    try:
        raw_info = tk.info
        if isinstance(raw_info, dict):
            info = raw_info
    except Exception:
        info = {}

    try:
        fi = tk.fast_info
        if fi is not None:
            fp = fi.get("lastPrice") or fi.get("regularMarketPrice") or fi.get("previousClose")
            if fp is not None and float(fp) > 0:
                fast_price = float(fp)
    except Exception:
        pass

    if fast_price is None:
        try:
            hist = tk.history(period="5d")
            if hist is not None and not hist.empty and "Close" in hist.columns:
                closes = hist["Close"].dropna()
                if not closes.empty and float(closes.iloc[-1]) > 0:
                    fast_price = float(closes.iloc[-1])
        except Exception:
            pass

    for attr_name, target in [
        ("quarterly_income_stmt", "q_inc"),
        ("quarterly_cashflow", "q_cf"),
        ("quarterly_balance_sheet", "q_bs"),
        ("insider_transactions", "ins_tx"),
        ("institutional_holders", "inst_holders")
    ]:
        try:
            df_val = getattr(tk, attr_name)
            if df_val is not None and not df_val.empty:
                if target == "q_inc":
                    q_inc = df_val
                elif target == "q_cf":
                    q_cf = df_val
                elif target == "q_bs":
                    q_bs = df_val
                elif target == "ins_tx":
                    ins_tx = df_val
                elif target == "inst_holders":
                    inst_holders = df_val
        except Exception:
            pass

    return info, q_inc, q_cf, q_bs, ins_tx, inst_holders, fast_price

@st.cache_data(ttl=3600, show_spinner=False)
def load_sec_company_facts(symbol):
    """Pulls official SEC EDGAR entity name, SIC sector, us-gaap facts, and dei facts."""
    headers = {"User-Agent": "KingSaudUniversityForecastingProject/8.1 (academic_research@ksu.edu.sa)"}
    try:
        r_map = requests.get("https://www.sec.gov/files/company_tickers.json", headers=headers, timeout=8)
        if r_map.status_code != 200:
            return None, "Technology", None, None
        cik = None
        for _, item in r_map.json().items():
            if item.get("ticker", "").upper() == symbol.upper():
                cik = str(item.get("cik_str")).zfill(10)
                break
        if not cik:
            return None, "Technology", None, None

        sec_sector = "Technology"
        try:
            r_sub = requests.get(f"https://data.sec.gov/submissions/CIK{cik}.json", headers=headers, timeout=8)
            if r_sub.status_code == 200:
                sec_sector = map_sic_to_sector(r_sub.json().get("sic"))
        except Exception:
            pass

        r_facts = requests.get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json", headers=headers, timeout=12)
        if r_facts.status_code != 200:
            return None, sec_sector, None, None
        data = r_facts.json()
        facts = data.get("facts", {})
        return data.get("entityName"), sec_sector, facts.get("us-gaap", {}), facts.get("dei", {})
    except Exception:
        return None, "Technology", None, None

def extract_sec_instant_series(facts_dict, concept_list, unit="USD"):
    """Extracts point-in-time balance sheet or share count series directly from SEC EDGAR filings."""
    if not facts_dict:
        return pd.Series(dtype=float)
    raw_rows = []
    for priority_idx, concept in enumerate(concept_list):
        if concept in facts_dict:
            units = facts_dict[concept].get("units", {}).get(unit, [])
            for row in units:
                end = row.get("end")
                form = row.get("form", "")
                val = row.get("val")
                if end and val is not None and form in ["10-Q", "10-K", "10-Q/A", "10-K/A"]:
                    raw_rows.append({
                        "priority": priority_idx,
                        "end": pd.to_datetime(end),
                        "val": float(val),
                        "filed": row.get("filed", "")
                    })
    if not raw_rows:
        return pd.Series(dtype=float)
    df_all = pd.DataFrame(raw_rows).sort_values(["priority", "filed"], ascending=[True, False])
    df_dedup = deduplicate_by_proximity(df_all, date_col="end", tol_days=35)
    if df_dedup.empty:
        return pd.Series(dtype=float)
    return pd.Series(df_dedup["val"].values, index=df_dedup["end"]).sort_index()

def extract_sec_concept_quarterly(us_gaap, concept_list):
    if not us_gaap:
        return None

    raw_rows = []
    for priority_idx, concept in enumerate(concept_list):
        if concept in us_gaap:
            units = us_gaap[concept].get("units", {}).get("USD", [])
            for row in units:
                start, end = row.get("start"), row.get("end")
                form = row.get("form", "")
                if start and end and form in ["10-Q", "10-K", "10-Q/A", "10-K/A"]:
                    s_dt, e_dt = pd.to_datetime(start), pd.to_datetime(end)
                    days = (e_dt - s_dt).days
                    if 60 <= days <= 385:
                        raw_rows.append({
                            "priority": priority_idx,
                            "start": s_dt,
                            "end": e_dt,
                            "days": days,
                            "val": float(row.get("val")),
                            "filed": row.get("filed", "")
                        })

    if not raw_rows:
        return None

    df_all = pd.DataFrame(raw_rows).sort_values(["priority", "filed"], ascending=[True, False])

    df_3m_raw = df_all[(df_all["days"] >= 65) & (df_all["days"] <= 120)]
    df_3m = deduplicate_by_proximity(df_3m_raw, date_col="end", tol_days=35)
    quarters_list = [{"end": r["end"], "val": r["val"], "rank": 1} for _, r in df_3m.iterrows()]

    def has_quarter_near(dt_check, q_list, tol=35):
        return any(abs((dt_check - q["end"]).days) <= tol for q in q_list)

    df_ytd = df_all.drop_duplicates(subset=["start", "end"], keep="first").copy()
    for _, grp in df_ytd.groupby("start"):
        grp = grp.sort_values("days")
        prev_val, prev_days = 0.0, 0
        for _, r in grp.iterrows():
            d_diff = r["days"] - prev_days
            if 60 <= d_diff <= 125:
                q_val = r["val"] - prev_val if prev_days > 0 else r["val"]
                if not has_quarter_near(r["end"], quarters_list):
                    quarters_list.append({"end": r["end"], "val": q_val, "rank": 2})
                prev_val, prev_days = r["val"], r["days"]
            elif 155 <= r["days"] <= 295:
                prev_val, prev_days = r["val"], r["days"]

    df_ann_raw = df_ytd[(df_ytd["days"] >= 340) & (df_ytd["days"] <= 385)]
    df_ann = deduplicate_by_proximity(df_ann_raw, date_col="end", tol_days=35)
    for _, r_ann in df_ann.iterrows():
        fy_start, fy_end = r_ann["start"], r_ann["end"]
        if not has_quarter_near(fy_end, quarters_list):
            q_in_fy = [
                q["val"] for q in quarters_list
                if (q["end"] > fy_start + pd.Timedelta(days=45)) and (q["end"] < fy_end - pd.Timedelta(days=45))
            ]
            if len(q_in_fy) == 3:
                quarters_list.append({"end": fy_end, "val": r_ann["val"] - sum(q_in_fy), "rank": 3})

    if not quarters_list:
        return None

    df_out = pd.DataFrame(quarters_list).sort_values(["rank", "end"], ascending=[True, True])
    df_out = deduplicate_by_proximity(df_out, date_col="end", tol_days=35)
    df_out = df_out[df_out["end"] >= pd.to_datetime("2019-01-01")]
    return pd.Series(df_out["val"].values, index=df_out["end"])

def fetch_sec_edgar_quarterly(us_gaap, metric_name):
    if not us_gaap:
        return None
    concept_map = {
        "Total Revenue": [
            "Revenues",
            "RevenueFromContractWithCustomerExcludingAssessedTax",
            "SalesRevenueNet",
            "RevenueFromContractWithCustomerIncludingAssessedTax",
            "RevenuesNetOfInterestExpense"
        ],
        "Operating Income": ["OperatingIncomeLoss"],
        "Net Income": [
            "NetIncomeLoss",
            "ProfitLoss",
            "NetIncomeLossAvailableToCommonStockholdersBasic"
        ],
        "Operating Cash Flow": [
            "NetCashProvidedByUsedInOperatingActivities",
            "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"
        ]
    }
    if metric_name in concept_map:
        return extract_sec_concept_quarterly(us_gaap, concept_map[metric_name])
    if metric_name == "EBITDA":
        op_inc = extract_sec_concept_quarterly(us_gaap, concept_map["Operating Income"])
        da = extract_sec_concept_quarterly(us_gaap, [
            "DepreciationDepletionAndAmortization",
            "DepreciationAndAmortization",
            "Depreciation"
        ])
        if op_inc is not None and da is not None:
            matched_dates, matched_vals = [], []
            for dt_op, val_op in op_inc.items():
                close_da = [val_da for dt_da, val_da in da.items() if abs((dt_op - dt_da).days) <= 35]
                if close_da:
                    matched_dates.append(dt_op)
                    matched_vals.append(val_op + close_da[0])
            if len(matched_vals) >= 8:
                return pd.Series(matched_vals, index=pd.to_datetime(matched_dates)).sort_index()
    return None

def get_sec_ttm(us_gaap, metric_name):
    s = fetch_sec_edgar_quarterly(us_gaap, metric_name)
    if s is not None and len(s) >= 4:
        s_clean = audit_contiguous_quarters(s)
        if len(s_clean) >= 4:
            return float(s_clean.iloc[-4:].sum())
    return None

def get_sec_concept_ttm(us_gaap, concept_list):
    s = extract_sec_concept_quarterly(us_gaap, concept_list)
    if s is not None and len(s) >= 4:
        s_clean = audit_contiguous_quarters(s)
        if len(s_clean) >= 4:
            return float(s_clean.iloc[-4:].sum())
    return None

def _fetch_single_peer_yahoo(p_sym):
    try:
        p_info = yf.Ticker(p_sym).info or {}
        f_pe = p_info.get("forwardPE")
        ev_eb = p_info.get("enterpriseToEbitda")
        f_pe_clean = float(f_pe) if (f_pe is not None and 3.0 <= float(f_pe) <= 90.0) else np.nan
        ev_eb_clean = float(ev_eb) if (ev_eb is not None and 2.0 <= float(ev_eb) <= 60.0) else np.nan
        if not np.isnan(f_pe_clean) or not np.isnan(ev_eb_clean):
            return {
                "Peer Ticker": p_sym,
                "Company": p_info.get("shortName", p_sym),
                "Forward P/E": round(f_pe_clean, 2) if not np.isnan(f_pe_clean) else np.nan,
                "EV/EBITDA": round(ev_eb_clean, 2) if not np.isnan(ev_eb_clean) else np.nan
            }
    except Exception:
        return None
    return None

def _fetch_single_peer_sec_live(p_sym, fh_key=""):
    """Computes real peer TTM P/E and EV/EBITDA from audited SEC filings + Finnhub/Chart/Stooq live prices."""
    try:
        px, _, _ = fetch_live_quote_fallback(p_sym, fh_key)
        if px is None or px <= 0:
            return None

        p_name, _, p_gaap, p_dei = load_sec_company_facts(p_sym)
        if not p_gaap:
            return None

        fh_prof = fetch_finnhub_profile(p_sym, fh_key)
        sh_fh = fh_prof.get("shareOutstanding")
        if sh_fh and float(sh_fh) > 0:
            p_shares = float(sh_fh) * 1e6
        else:
            s_sh = extract_sec_instant_series(p_dei, ["EntityCommonStockSharesOutstanding"], unit="shares")
            if s_sh.empty:
                s_sh = extract_sec_instant_series(p_gaap, ["CommonStockSharesOutstanding"], unit="shares")
            p_shares = float(s_sh.iloc[-1]) if (not s_sh.empty and float(s_sh.iloc[-1]) > 0) else None

        if not p_shares:
            return None

        ni_ttm = get_sec_ttm(p_gaap, "Net Income")
        eb_ttm = get_sec_ttm(p_gaap, "EBITDA") or get_sec_ttm(p_gaap, "Operating Income")

        s_cash = extract_sec_instant_series(p_gaap, [
            "CashCashEquivalentsAndShortTermInvestments",
            "CashAndCashEquivalentsAtCarryingValue"
        ])
        s_lt = extract_sec_instant_series(p_gaap, [
            "LongTermDebtNoncurrent",
            "LongTermDebt",
            "LongTermDebtAndCapitalLeaseObligations"
        ])
        s_st = extract_sec_instant_series(p_gaap, [
            "LongTermDebtCurrent",
            "ShortTermBorrowings",
            "DebtCurrent"
        ])
        p_cash = float(s_cash.iloc[-1]) if not s_cash.empty else 0.0
        p_debt = (float(s_lt.iloc[-1]) if not s_lt.empty else 0.0) + (float(s_st.iloc[-1]) if not s_st.empty else 0.0)
        p_net_debt = p_debt - p_cash

        pe_clean = np.nan
        if ni_ttm is not None and ni_ttm > 0:
            eps_ttm = float(ni_ttm) / p_shares
            if eps_ttm > 0:
                pe_raw = px / eps_ttm
                if 3.0 <= pe_raw <= 90.0:
                    pe_clean = round(pe_raw, 2)

        ev_clean = np.nan
        if eb_ttm is not None and eb_ttm > 0:
            ev_raw = (px * p_shares + p_net_debt) / float(eb_ttm)
            if 2.0 <= ev_raw <= 60.0:
                ev_clean = round(ev_raw, 2)

        if not np.isnan(pe_clean) or not np.isnan(ev_clean):
            return {
                "Peer Ticker": p_sym,
                "Company": fh_prof.get("name") or p_name or p_sym,
                "P/E": pe_clean,
                "EV/EBITDA": ev_clean
            }
    except Exception:
        return None
    return None

@st.cache_data(ttl=3600, show_spinner=False)
def load_live_sector_peer_multiples(sector_name, exclude_symbol, yf_rate_limited=False, fh_key=""):
    ex_upper = exclude_symbol.upper()
    excluded_set = {ex_upper}
    for group in DUAL_CLASS_SIBLINGS:
        if ex_upper in group:
            excluded_set.update(group)

    peer_list = SECTOR_PEERS.get(sector_name, ["AAPL", "MSFT", "JPM", "UNH", "XOM", "PG"])
    peer_list = [p for p in peer_list if p.upper() not in excluded_set][:5]

    rows = []
    peer_basis = "Forward P/E"

    if not yf_rate_limited:
        ex = ThreadPoolExecutor(max_workers=3)
        futures = {ex.submit(_fetch_single_peer_yahoo, p): p for p in peer_list}
        try:
            for fut in as_completed(futures, timeout=8):
                res = fut.result()
                if res:
                    rows.append(res)
        except Exception:
            pass
        finally:
            ex.shutdown(wait=False, cancel_futures=True)

    if len(rows) >= 3:
        df_peers = pd.DataFrame(rows)
        pe_vals = df_peers["Forward P/E"].dropna().values
        ev_vals = df_peers["EV/EBITDA"].dropna().values
        pe_stats = tuple(np.percentile(pe_vals, [25, 50, 75])) if len(pe_vals) >= 3 else (None, None, None)
        ev_stats = tuple(np.percentile(ev_vals, [25, 50, 75])) if len(ev_vals) >= 3 else (None, None, None)
        return df_peers, pe_stats, ev_stats, peer_basis

    # Cloud Fallback: SEC EDGAR audited TTM financials + Finnhub/Chart/Stooq live prices
    sec_rows = []
    for p in peer_list:
        res_sec = _fetch_single_peer_sec_live(p, fh_key)
        if res_sec:
            sec_rows.append(res_sec)

    df_peers = pd.DataFrame(sec_rows)
    peer_basis = "TTM P/E (SEC + Live Quote)"
    pe_vals = df_peers["P/E"].dropna().values if not df_peers.empty else np.array([])
    ev_vals = df_peers["EV/EBITDA"].dropna().values if not df_peers.empty else np.array([])

    pe_stats = tuple(np.percentile(pe_vals, [25, 50, 75])) if len(pe_vals) >= 3 else (None, None, None)
    ev_stats = tuple(np.percentile(ev_vals, [25, 50, 75])) if len(ev_vals) >= 3 else (None, None, None)
    return df_peers, pe_stats, ev_stats, peer_basis

def get_live_time_series(us_gaap, metric_name, q_inc, q_cf, max_q=16):
    source_df = q_cf if metric_name == "Operating Cash Flow" else q_inc
    yf_series = get_sorted_yf_series(source_df, metric_name)
    sec_series = fetch_sec_edgar_quarterly(us_gaap, metric_name)

    if sec_series is not None and len(sec_series) > 0:
        rows = [{"end": dt, "val": val, "src_rank": 1} for dt, val in sec_series.items()]
        for dt, val in yf_series.items():
            rows.append({"end": dt, "val": val, "src_rank": 2})
        merged_df = pd.DataFrame(rows).sort_values(["src_rank", "end"], ascending=[True, True])
        dedup_df = deduplicate_by_proximity(merged_df, date_col="end", tol_days=35)
        raw_s = pd.Series(dedup_df["val"].values, index=dedup_df["end"])
        clean_s = audit_contiguous_quarters(raw_s).tail(max_q)
        date_span = f"{clean_s.index[0].strftime('%Y-%m')} to {clean_s.index[-1].strftime('%Y-%m')}"
        src_note = "Official SEC EDGAR 10-Q/10-K + Yahoo Finance" if len(yf_series) > 0 else "Official SEC EDGAR 10-Q/10-K Filings"
        return clean_s, f"{src_note} ({len(clean_s)} Contiguous Quarters: {date_span})"

    if len(yf_series) > 0:
        clean_s = audit_contiguous_quarters(yf_series).tail(max_q)
        return clean_s, f"Yahoo Finance Quarterly Statements ({len(clean_s)} Real Quarters)"

    return pd.Series(dtype=float), "No Data Found"

# ---------------------------------------------------------
# 4. 7-MODEL LEAK-FREE FORECASTING ENGINE & DIAGNOSTICS
# ---------------------------------------------------------
def compute_ratio_to_yearly_avg_forecast(vals, q_vals, h=4):
    """Multiplicative Ratio-to-Yearly-Average forecast with indices mapped explicitly to calendar Q1-Q4."""
    n_total = len(vals)
    n_years = n_total // 4
    if n_years < 2 or np.any(vals <= 0):
        return None, None
    try:
        holt_base = ExponentialSmoothing(vals, trend="add", seasonal=None).fit(optimized=True)
        trend_fitted = holt_base.fittedvalues
        trend_future = holt_base.forecast(h)
    except Exception:
        return None, None

    start_idx = n_total - (n_years * 4)
    ratios_by_q = {1: [], 2: [], 3: [], 4: []}
    for y in range(n_years):
        idx_slice = slice(start_idx + y * 4, start_idx + (y + 1) * 4)
        yr_actuals = vals[idx_slice]
        yr_q = q_vals[idx_slice]
        yr_trend = np.maximum(trend_fitted[idx_slice], 1.0)
        yr_detrended = yr_actuals / yr_trend
        yr_avg = np.mean(yr_detrended)
        if yr_avg <= 0:
            return None, None
        for j in range(4):
            q_num = int(yr_q[j])
            ratios_by_q[q_num].append(yr_detrended[j] / yr_avg)

    if any(len(ratios_by_q[q]) == 0 for q in (1, 2, 3, 4)):
        return None, None
    raw_indices = np.array([np.mean(ratios_by_q[q]) for q in (1, 2, 3, 4)])
    if np.sum(raw_indices) <= 0:
        return None, None
    seasonal_indices = raw_indices * (4.0 / np.sum(raw_indices))  # Ordered [Q1, Q2, Q3, Q4]

    last_q = int(q_vals[-1])
    fut_qs = [((last_q - 1 + step) % 4) + 1 for step in range(1, h + 1)]
    fut_s_factors = np.array([seasonal_indices[q - 1] for q in fut_qs])
    return trend_future * fut_s_factors, seasonal_indices

def compute_decomposition_components(series):
    """Computes Observed, Trend, Seasonal, and Irregular series for the 4-panel Decomposition chart."""
    vals = series.values.astype(float)
    n = len(vals)
    if n < 8:
        return None

    try:
        holt_fit = ExponentialSmoothing(vals, trend="add", seasonal=None).fit(optimized=True)
        trend = np.asarray(holt_fit.fittedvalues, dtype=float)
    except Exception:
        t_idx = np.arange(1, n + 1, dtype=float)
        coef = np.polyfit(t_idx, vals, 1)
        trend = coef[0] * t_idx + coef[1]

    n_years = n // 4
    start_idx = n - (n_years * 4)

    if np.all(vals > 0) and np.all(trend > 0):
        ratios_by_q = {0: [], 1: [], 2: [], 3: []}
        for y in range(n_years):
            sl = slice(start_idx + y * 4, start_idx + (y + 1) * 4)
            detrended = vals[sl] / np.maximum(trend[sl], 1e-6)
            yr_avg = np.mean(detrended)
            if yr_avg <= 0:
                return None
            for q in range(4):
                ratios_by_q[q].append(detrended[q] / yr_avg)
        raw_idx = np.array([np.mean(ratios_by_q[q]) for q in range(4)])
        s_indices = raw_idx * (4.0 / np.sum(raw_idx))
        seasonal = np.array([s_indices[(i - start_idx) % 4] for i in range(n)], dtype=float)
        irregular = vals / np.maximum(trend * seasonal, 1e-6)
        return {
            "mode": "Multiplicative (Y = T x S x I)",
            "observed": vals,
            "trend": trend,
            "seasonal": seasonal,
            "irregular": irregular,
            "baseline_s": 1.0,
            "baseline_i": 1.0
        }

    diffs_by_q = {0: [], 1: [], 2: [], 3: []}
    for y in range(n_years):
        sl = slice(start_idx + y * 4, start_idx + (y + 1) * 4)
        detrended = vals[sl] - trend[sl]
        for q in range(4):
            diffs_by_q[q].append(detrended[q])
    raw_add = np.array([np.mean(diffs_by_q[q]) for q in range(4)])
    s_add = raw_add - np.mean(raw_add)
    seasonal = np.array([s_add[(i - start_idx) % 4] for i in range(n)], dtype=float)
    irregular = vals - trend - seasonal
    return {
        "mode": "Additive (Y = T + S + I)",
        "observed": vals,
        "trend": trend,
        "seasonal": seasonal,
        "irregular": irregular,
        "baseline_s": 0.0,
        "baseline_i": 0.0
    }

def build_ols_design_matrix(t_arr, q_arr, use_dummies: bool):
    t_col = np.asarray(t_arr, dtype=float).reshape(-1, 1)
    ones = np.ones((len(t_col), 1), dtype=float)
    if not use_dummies:
        return np.hstack([ones, t_col])
    q_np = np.asarray(q_arr, dtype=int)
    d1 = (q_np == 1).astype(float).reshape(-1, 1)
    d2 = (q_np == 2).astype(float).reshape(-1, 1)
    d3 = (q_np == 3).astype(float).reshape(-1, 1)
    return np.hstack([ones, t_col, d1, d2, d3])

def _fit_arima_scaled(y_arr, order, trend_opt):
    """Fits ARIMA on unit-scaled data for fast, stable convergence and returns original-scale fitted values."""
    y_scale = float(np.max(np.abs(y_arr)))
    if y_scale <= 0 or not np.isfinite(y_scale):
        return None
    y_scaled = y_arr / y_scale
    try:
        mod = ARIMA(
            y_scaled,
            order=order,
            trend=trend_opt,
            enforce_stationarity=True,
            enforce_invertibility=True
        )
        res = mod.fit(method_kwargs={"maxiter": 60})
        fitted_orig = np.asarray(res.fittedvalues, dtype=float) * y_scale
        if not np.all(np.isfinite(fitted_orig)):
            return None
        return res, fitted_orig, y_scale
    except Exception:
        return None

def select_best_arima_nbic(train_y, h=4, scale_div=1.0):
    """
    SPSS Expert Modeler-style Auto-ARIMA selector:
    Tests p, d, q in {0, 1, 2} (no ADF/KPSS required) and compares all candidates
    on the exact same aligned quarters using Normalized BIC on the displayed scale.
    """
    m = len(train_y)
    burn = 2 if m >= 6 else 1
    max_abs = float(np.max(np.abs(train_y))) if m > 0 else 1.0
    sanity_limit = max(50.0 * max_abs, 1e9)

    candidates = []
    for d in (0, 1, 2):
        trend_choices = ("c",) if d == 0 else (("n", "t") if d == 1 else ("n",))
        for tr in trend_choices:
            for p in (0, 1, 2):
                for q in (0, 1, 2):
                    if d == 0 and p == 0 and q == 0:
                        continue
                    if (p + q) > 3 and m < 16:
                        continue
                    est_k = p + q + (1 if tr != "n" else 0) + 1
                    if est_k >= (m - burn):
                        continue
                    candidates.append(((p, d, q), tr))

    best = None
    actual_aligned = train_y[burn:]
    n_eval = len(actual_aligned)

    for order, tr in candidates:
        out = _fit_arima_scaled(train_y, order, tr)
        if out is None:
            continue
        res, fitted_orig, y_scale = out
        try:
            fc = np.asarray(res.forecast(steps=h), dtype=float) * y_scale
        except Exception:
            continue
        if not np.all(np.isfinite(fc)) or np.max(np.abs(fc)) > sanity_limit:
            continue
        pred_aligned = fitted_orig[burn:]
        resid_aligned = actual_aligned - pred_aligned
        resid_disp = resid_aligned / scale_div
        mse_disp = max(float(np.mean(resid_disp ** 2)), 1e-12)
        k = int(len(res.params))
        nbic = float(np.log(mse_disp) + (k * np.log(max(n_eval, 2))) / max(n_eval, 1))
        if best is None or nbic < best["nbic"]:
            best = {
                "order": order,
                "trend": tr,
                "nbic": nbic,
                "forecast": fc,
                "residuals": resid_aligned
            }

    if best is None:
        for tr_fb in ("t", "n"):
            out = _fit_arima_scaled(train_y, (0, 1, 0), tr_fb)
            if out is not None:
                res, fitted_orig, y_scale = out
                fc = np.asarray(res.forecast(steps=h), dtype=float) * y_scale
                resid_aligned = train_y[burn:] - fitted_orig[burn:]
                resid_disp = resid_aligned / scale_div
                mse_disp = max(float(np.mean(resid_disp ** 2)), 1e-12)
                k = int(len(res.params))
                nbic = float(np.log(mse_disp) + (k * np.log(max(len(resid_aligned), 2))) / max(len(resid_aligned), 1))
                best = {
                    "order": (0, 1, 0),
                    "trend": tr_fb,
                    "nbic": nbic,
                    "forecast": fc,
                    "residuals": resid_aligned
                }
                break

    return best

def forecast_fixed_arima(train_y, order, trend_opt, h=1):
    """Fits a previously selected ARIMA(p,d,q) specification strictly on past training data."""
    out = _fit_arima_scaled(train_y, order, trend_opt)
    if out is not None:
        res, _, y_scale = out
        try:
            fc = np.asarray(res.forecast(steps=h), dtype=float) * y_scale
            if np.all(np.isfinite(fc)):
                return fc
        except Exception:
            pass
    step_diff = (train_y[-1] - train_y[-2]) if len(train_y) >= 2 else 0.0
    return np.array([train_y[-1] + step_diff * (i + 1) for i in range(h)], dtype=float)

@st.cache_data(ttl=3600, show_spinner=False)
def _run_forecasting_models_cached(y_tuple, q_tuple, eval_method, h, sort_metric, reg_mode):
    y_vals = np.array(y_tuple, dtype=float)
    q_vals = np.array(q_tuple, dtype=int)
    n = len(y_vals)
    h_calc = max(int(h), 4)
    use_holdout = (eval_method == "Holdout Split (Last 4 Quarters)") and (n >= 8)

    if use_holdout:
        eval_start = n - 4
    else:
        eval_start = max(8, n - 8) if n >= 12 else max(3, n - 4)

    eval_indices = list(range(eval_start, n))
    eval_actuals = y_vals[eval_indices]
    eval_len = len(eval_indices)

    is_large_dollars = np.max(np.abs(y_vals)) >= 1e6
    scale_div = 1e6 if is_large_dollars else 1.0
    unit_suffix = f"{S}M" if is_large_dollars else "Units"

    models_output = {}
    skipped_notes = []
    arima_diag = {"success": False, "residuals": None, "order_str": "N/A"}

    # 1. SMA-3
    sma_preds = (
        np.repeat(np.mean(y_vals[eval_start - 3 : eval_start]), eval_len)
        if use_holdout
        else np.array([np.mean(y_vals[t - 3 : t]) for t in eval_indices])
    )
    models_output["Simple Moving Average (SMA-3)"] = (
        sma_preds,
        np.repeat(np.mean(y_vals[-3:]), h_calc),
        "Window = 3Q",
        "—"
    )

    # 2. WMA-3
    w3 = np.array([0.2, 0.3, 0.5])
    wma_preds = (
        np.repeat(np.dot(y_vals[eval_start - 3 : eval_start], w3), eval_len)
        if use_holdout
        else np.array([np.dot(y_vals[t - 3 : t], w3) for t in eval_indices])
    )
    models_output["Weighted Moving Avg (WMA-3)"] = (
        wma_preds,
        np.repeat(np.dot(y_vals[-3:], w3), h_calc),
        "Weights: 50/30/20",
        "—"
    )

    # 3. SES
    try:
        ses_full = SimpleExpSmoothing(y_vals).fit(optimized=True)
        alpha = ses_full.params.get("smoothing_level", 0.3)
        ses_fut = ses_full.forecast(h_calc)
        if use_holdout:
            ses_preds = SimpleExpSmoothing(y_vals[:eval_start]).fit(optimized=True).forecast(eval_len)
        else:
            ses_preds = np.array([SimpleExpSmoothing(y_vals[:t]).fit(optimized=True).forecast(1)[0] for t in eval_indices])
        models_output["Exponential Smoothing (SES)"] = (
            ses_preds,
            ses_fut,
            f"α = {alpha:.2f}",
            "—"
        )
    except Exception:
        skipped_notes.append("Exponential Smoothing (SES) skipped: Convergence error.")

    # 4. Holt's Linear Trend
    try:
        holt_full = ExponentialSmoothing(y_vals, trend="add", seasonal=None).fit(optimized=True)
        holt_fut = holt_full.forecast(h_calc)
        if use_holdout:
            holt_preds = ExponentialSmoothing(y_vals[:eval_start], trend="add", seasonal=None).fit(optimized=True).forecast(eval_len)
        else:
            holt_preds = np.array([ExponentialSmoothing(y_vals[:t], trend="add", seasonal=None).fit(optimized=True).forecast(1)[0] for t in eval_indices])
        models_output["Holt's Linear Trend"] = (
            holt_preds,
            holt_fut,
            f"α={holt_full.params.get('smoothing_level', 0):.2f}, β={holt_full.params.get('smoothing_trend', 0):.2f}",
            "—"
        )
    except Exception:
        skipped_notes.append("Holt's Linear Trend skipped: Convergence error.")

    # 5. Seasonal (Ratio-to-Yearly-Average) with true Q1-Q4 mapping
    if eval_start >= 8 and np.all(y_vals > 0):
        fut_s, s_idx = compute_ratio_to_yearly_avg_forecast(y_vals, q_vals, h=h_calc)
        if fut_s is not None and s_idx is not None:
            if use_holdout:
                seas_preds, _ = compute_ratio_to_yearly_avg_forecast(y_vals[:eval_start], q_vals[:eval_start], h=eval_len)
            else:
                step_preds = []
                for t in eval_indices:
                    p_1, _ = compute_ratio_to_yearly_avg_forecast(y_vals[:t], q_vals[:t], h=1)
                    if p_1 is not None:
                        step_preds.append(p_1[0])
                seas_preds = np.array(step_preds) if len(step_preds) == eval_len else None

            if seas_preds is not None:
                idx_str = f"Q1={s_idx[0]:.2f}, Q2={s_idx[1]:.2f}, Q3={s_idx[2]:.2f}, Q4={s_idx[3]:.2f}"
                models_output["Seasonal (Ratio-to-Yearly-Avg)"] = (seas_preds, fut_s, idx_str, "—")
    else:
        if eval_start < 8:
            skipped_notes.append(f"Seasonal (Ratio-to-Yearly-Avg) skipped: Requires >= 12 real quarters ({n} available).")
        elif not np.all(y_vals > 0):
            skipped_notes.append("Seasonal (Ratio-to-Yearly-Avg) skipped: Series contains zero or negative quarters.")

    # 6. Linear Regression (OLS: Time-Trend OR Seasonal Dummies Q1-Q3) — ONLY model with valid Durbin-Watson
    use_dummies = (reg_mode == "Seasonal Dummies (Q1-Q3)")
    reg_label = "Linear Regression (Seasonal Dummies)" if use_dummies else "Linear Regression (Time-Trend)"
    min_train_req = 6 if use_dummies else 3

    if eval_start >= min_train_req:
        try:
            t_all = np.arange(1, n + 1, dtype=float)
            t_fut = np.arange(n + 1, n + h_calc + 1, dtype=float)
            q_fut = np.array([((int(q_vals[-1]) - 1 + step) % 4) + 1 for step in range(1, h_calc + 1)], dtype=int)

            X_full = build_ols_design_matrix(t_all, q_vals, use_dummies)
            X_fut = build_ols_design_matrix(t_fut, q_fut, use_dummies)

            if np.linalg.matrix_rank(X_full) == X_full.shape[1]:
                ols_full = sm.OLS(y_vals, X_full).fit()
                reg_fut = np.asarray(ols_full.predict(X_fut), dtype=float)

                dw_ols = float(durbin_watson(ols_full.resid)) if np.sum(ols_full.resid ** 2) > 0 else np.nan
                dw_str = f"{dw_ols:.2f}" if not np.isnan(dw_ols) else "N/A"

                if use_holdout:
                    X_tr = build_ols_design_matrix(t_all[:eval_start], q_vals[:eval_start], use_dummies)
                    X_te = build_ols_design_matrix(t_all[eval_indices], q_vals[eval_indices], use_dummies)
                    ols_tr = sm.OLS(y_vals[:eval_start], X_tr).fit()
                    reg_preds = np.asarray(ols_tr.predict(X_te), dtype=float)
                else:
                    reg_step_preds = []
                    for t_idx in eval_indices:
                        X_tr = build_ols_design_matrix(t_all[:t_idx], q_vals[:t_idx], use_dummies)
                        X_te = build_ols_design_matrix([t_all[t_idx]], [q_vals[t_idx]], use_dummies)
                        ols_tr = sm.OLS(y_vals[:t_idx], X_tr).fit()
                        reg_step_preds.append(float(ols_tr.predict(X_te)[0]))
                    reg_preds = np.array(reg_step_preds, dtype=float)

                slope_scaled = ols_full.params[1] / scale_div
                if use_dummies:
                    reg_param_str = f"b={slope_scaled:+,.1f}/Q | Adj.R²={ols_full.rsquared_adj:.2f} (Q4 base)"
                    if eval_start < 12:
                        skipped_notes.append(
                            f"Seasonal Dummies Note: Training uses {eval_start} quarters for 5 OLS parameters ({eval_start - 5} df). 16-20 quarters is recommended."
                        )
                else:
                    intercept_scaled = ols_full.params[0] / scale_div
                    reg_param_str = f"a={intercept_scaled:,.1f}, b={slope_scaled:+,.1f}/Q | R²={ols_full.rsquared:.2f}"

                models_output[reg_label] = (reg_preds, reg_fut, reg_param_str, dw_str)
            else:
                skipped_notes.append(f"{reg_label} skipped: Insufficient distinct quarters to estimate all dummy variables.")
        except Exception:
            skipped_notes.append(f"{reg_label} skipped: OLS estimation error.")
    else:
        skipped_notes.append(f"{reg_label} skipped: Requires at least {min_train_req} training quarters ({eval_start} available).")

    # 7. Expert Auto-ARIMA (Normalized BIC — SPSS Expert Modeler Style, Leak-Free)
    if eval_start >= 6:
        try:
            best_train_arima = select_best_arima_nbic(
                y_vals[:eval_start], h=eval_len if use_holdout else 1, scale_div=scale_div
            )
            best_full_arima = select_best_arima_nbic(y_vals, h=h_calc, scale_div=scale_div)

            if best_train_arima is not None and best_full_arima is not None:
                tr_order = best_train_arima["order"]
                tr_trend = best_train_arima["trend"]

                if use_holdout:
                    arima_preds = best_train_arima["forecast"][:eval_len]
                else:
                    arima_step_preds = []
                    for t_idx in eval_indices:
                        fc_1 = forecast_fixed_arima(y_vals[:t_idx], tr_order, tr_trend, h=1)
                        arima_step_preds.append(float(fc_1[0]))
                    arima_preds = np.array(arima_step_preds, dtype=float)

                p_f, d_f, q_f = best_full_arima["order"]
                drift_tag = "+drift" if (d_f == 1 and best_full_arima["trend"] == "t") else ""
                order_str = f"ARIMA({p_f},{d_f},{q_f}){drift_tag}"
                param_str = f"{order_str} | NBIC={best_full_arima['nbic']:.2f}"

                models_output["Auto-ARIMA (Expert BIC)"] = (
                    arima_preds,
                    best_full_arima["forecast"][:h_calc],
                    param_str,
                    "—"
                )
                arima_diag = {
                    "success": True,
                    "residuals": best_full_arima["residuals"],
                    "order_str": order_str
                }
        except Exception:
            skipped_notes.append("Auto-ARIMA (Expert BIC) skipped: Convergence error.")
    else:
        skipped_notes.append(f"Auto-ARIMA (Expert BIC) skipped: Requires >= 10 quarters ({n} available).")

    mean_abs_actual = float(np.mean(np.abs(eval_actuals)))

    leaderboard = []
    for name, (pred_arr, pred_fut_full, param_str, dw_str) in models_output.items():
        errors = eval_actuals - pred_arr
        mad = float(np.mean(np.abs(errors)))
        rmse = float(np.sqrt(np.mean(errors ** 2)))
        rmse_pct = (rmse / mean_abs_actual) * 100.0 if mean_abs_actual > 0 else np.nan
        denom = np.where(eval_actuals == 0, np.nan, eval_actuals)
        mape = float(np.nanmean(np.abs(errors / denom)) * 100.0) if not np.all(np.isnan(denom)) else np.nan

        ntm_sum = float(np.sum(pred_fut_full[:4]))
        last_4q_sum = float(np.sum(y_vals[-4:]))
        implied_growth = ((ntm_sum - last_4q_sum) / abs(last_4q_sum)) if last_4q_sum != 0 else 0.0

        leaderboard.append({
            "Model": name,
            "Parameters": param_str,
            "Common Eval Qtrs": eval_len,
            "RMSE (%)": round(rmse_pct, 2) if not np.isnan(rmse_pct) else 999.0,
            "MAPE (%)": round(mape, 2) if not np.isnan(mape) else 999.0,
            f"RMSE ({unit_suffix})": round(rmse / scale_div, 2),
            f"MAD ({unit_suffix})": round(mad / scale_div, 2),
            "OLS DW": dw_str,
            f"TTM Actual ({unit_suffix})": round(last_4q_sum / scale_div, 2),
            f"NTM Forecast ({unit_suffix})": round(ntm_sum / scale_div, 2),
            "Implied Growth (%)": round(implied_growth * 100.0, 2),
            "Future_Array": pred_fut_full[:h],
            "Scale_Div": scale_div,
            "Unit_Suffix": unit_suffix
        })

    active_sort_col = sort_metric
    if sort_metric == "MAPE (%)" and np.any(eval_actuals == 0):
        active_sort_col = "RMSE (%)"
        skipped_notes.append("MAPE (%) encountered a zero-value quarter in the evaluation window; ranked by RMSE (%) instead.")

    lb_df = pd.DataFrame(leaderboard).sort_values(active_sort_col).reset_index(drop=True)
    return lb_df, skipped_notes, use_holdout, eval_indices, active_sort_col, arima_diag

def run_forecasting_models(series, eval_method, h=4, sort_metric="RMSE (%)", reg_mode="Time-Trend (Simple)"):
    y_tuple = tuple(float(v) for v in series.values)
    q_tuple = get_monotonic_quarter_labels(series.index)
    return _run_forecasting_models_cached(y_tuple, q_tuple, eval_method, h, sort_metric, reg_mode)

# ---------------------------------------------------------
# 4B. PROMINENT CLICK-TO-EXPAND DIAGNOSTIC PANELS
# ---------------------------------------------------------
def render_decomposition_section(ts_data, s_div, u_suf, ptheme):
    with st.expander("4-Panel Time Series Decomposition — Observed, Trend, Seasonal & Irregular", expanded=False):
        decomp = compute_decomposition_components(ts_data)
        if decomp is None:
            st.info("Time Series Decomposition requires at least 8 contiguous quarters (2 full years).")
            return

        st.caption(f"**Decomposition Method:** {decomp['mode']} — separates long-term trajectory, repeating quarterly seasonality, and random noise.")
        is_mult = decomp["mode"].startswith("Multiplicative")
        s_plot = decomp["seasonal"] if is_mult else (decomp["seasonal"] / s_div)
        i_plot = decomp["irregular"] if is_mult else (decomp["irregular"] / s_div)
        s_title = "3. Seasonal Index (1.00 = Neutral)" if is_mult else f"3. Seasonal Effect ({u_suf})"
        i_title = "4. Irregular / Noise Ratio (1.00 = Exact)" if is_mult else f"4. Irregular / Residuals ({u_suf})"

        fig_d = make_subplots(
            rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.06,
            subplot_titles=(
                f"1. Observed Actuals ({u_suf})",
                f"2. Underlying Trend ({u_suf})",
                s_title,
                i_title
            )
        )
        fig_d.add_trace(go.Scatter(x=ts_data.index, y=decomp["observed"] / s_div, mode="lines+markers", name="Observed", line=dict(color=ptheme["line_primary"], width=2.5)), row=1, col=1)
        fig_d.add_trace(go.Scatter(x=ts_data.index, y=decomp["trend"] / s_div, mode="lines", name="Trend", line=dict(color=ptheme["line_trend"], width=2.5)), row=2, col=1)
        fig_d.add_trace(go.Scatter(x=ts_data.index, y=s_plot, mode="lines+markers", name="Seasonal", line=dict(color=ptheme["line_seasonal"], width=2.5)), row=3, col=1)
        fig_d.add_hline(y=decomp["baseline_s"], line_dash="dot", line_color="gray", opacity=0.6, row=3, col=1)
        fig_d.add_trace(go.Bar(x=ts_data.index, y=i_plot - decomp["baseline_i"], base=decomp["baseline_i"], name="Irregular", marker_color=ptheme["line_resid"], opacity=0.85), row=4, col=1)
        fig_d.add_hline(y=decomp["baseline_i"], line_dash="dot", line_color="gray", opacity=0.6, row=4, col=1)

        fig_d.update_layout(
            template=ptheme["template"],
            height=660,
            showlegend=False,
            margin=dict(l=20, r=20, t=40, b=20),
            paper_bgcolor=ptheme["paper_bg"],
            plot_bgcolor=ptheme["plot_bg"],
            font=dict(color=ptheme["font_color"], size=13)
        )
        fig_d.update_xaxes(gridcolor=ptheme["grid_color"])
        fig_d.update_yaxes(gridcolor=ptheme["grid_color"])
        st.plotly_chart(fig_d, use_container_width=True)

def render_acf_pacf_section(ts_data, arima_diag, ptheme):
    with st.expander("ARIMA Visual Diagnostics — ACF & PACF Correlograms (95% Confidence Bands)", expanded=False):
        diag_options = ["Original Series (d=0)", "1st Difference (d=1)"]
        if arima_diag and arima_diag.get("success") and arima_diag.get("residuals") is not None:
            diag_options.append(f"ARIMA Residuals ({arima_diag['order_str']})")

        diag_choice = st.radio(
            "Inspect Autocorrelation Structure:",
            diag_options,
            horizontal=True,
            key="live_acf_choice"
        )

        if diag_choice == "Original Series (d=0)":
            diag_vals = ts_data.values.astype(float)
            diag_note = "Slowly decaying ACF bars indicate a trend (non-stationary series requiring differencing d >= 1)."
        elif diag_choice == "1st Difference (d=1)":
            diag_vals = np.diff(ts_data.values.astype(float))
            diag_note = "Shows whether taking one consecutive difference (Yt - Yt-1) flattens the trend into stationary noise."
        else:
            diag_vals = np.asarray(arima_diag["residuals"], dtype=float)
            diag_note = f"Residual diagnostic for {arima_diag['order_str']}: bars inside the dashed 95% bands indicate clean white-noise mistakes."

        n_d = len(diag_vals)
        max_lags = min(10, (n_d // 2) - 1)
        if n_d < 6 or max_lags < 1 or np.std(diag_vals) == 0:
            st.info("Not enough observations (or zero variance) to compute ACF/PACF lags for this view.")
            return

        acf_vals = acf(diag_vals, nlags=max_lags, fft=False)[1:]
        try:
            pacf_vals = pacf(diag_vals, nlags=max_lags, method="ywm")[1:]
        except Exception:
            pacf_vals = pacf(diag_vals, nlags=max_lags, method="ols")[1:]

        lags = np.arange(1, max_lags + 1)
        conf_bound = 1.96 / np.sqrt(n_d)

        fig_ap = make_subplots(
            rows=1, cols=2,
            subplot_titles=("Autocorrelation Function (ACF)", "Partial Autocorrelation Function (PACF)"),
            horizontal_spacing=0.10
        )

        for col_idx, vals_plot in [(1, acf_vals), (2, pacf_vals)]:
            fig_ap.add_hrect(
                y0=-conf_bound, y1=conf_bound,
                fillcolor=ptheme["band_color"], line_width=0,
                row=1, col=col_idx
            )
            fig_ap.add_hline(y=conf_bound, line_dash="dash", line_color=ptheme["band_line"], line_width=1.3, row=1, col=col_idx)
            fig_ap.add_hline(y=-conf_bound, line_dash="dash", line_color=ptheme["band_line"], line_width=1.3, row=1, col=col_idx)
            fig_ap.add_hline(y=0, line_color="gray", line_width=1, row=1, col=col_idx)
            fig_ap.add_trace(
                go.Bar(
                    x=lags,
                    y=vals_plot,
                    width=0.38,
                    marker_color=ptheme["line_primary"],
                    showlegend=False
                ),
                row=1, col=col_idx
            )

        fig_ap.update_layout(
            template=ptheme["template"],
            height=380,
            margin=dict(l=20, r=20, t=40, b=20),
            paper_bgcolor=ptheme["paper_bg"],
            plot_bgcolor=ptheme["plot_bg"],
            font=dict(color=ptheme["font_color"], size=13)
        )
        fig_ap.update_xaxes(title_text="Lag (Quarters)", dtick=1, gridcolor=ptheme["grid_color"])
        fig_ap.update_yaxes(range=[-1.05, 1.05], gridcolor=ptheme["grid_color"])
        st.plotly_chart(fig_ap, use_container_width=True)
        st.caption(f"95% Confidence Band: +/-{conf_bound:.2f} (n = {n_d}). {diag_note}")

# ---------------------------------------------------------
# 5. LIVE US TICKER PIPELINE (SEC EDGAR + FINNHUB + YFINANCE)
# ---------------------------------------------------------
fh_api_key = get_finnhub_api_key()
yf_rate_limited = False
price_source_label = "Yahoo Finance"

with st.status(f"Loading real financial data & forecasting suite for {ticker_symbol}...", expanded=True) as status:
    st.write("1/5 Pulling multi-year audited 10-Q/10-K filings & SIC classification from SEC EDGAR...")
    sec_entity_name, sec_sector, us_gaap, dei_facts = load_sec_company_facts(ticker_symbol)

    st.write("2/5 Fetching live market quote, statements & institutional/insider activity...")
    info, q_inc, q_cf, q_bs, ins_tx, inst_holders, fast_price = load_company_data(ticker_symbol)
    yf_info_ok = bool(info and (info.get("sector") or info.get("currentPrice") or info.get("regularMarketPrice")))
    if not yf_info_ok:
        yf_rate_limited = True
        load_company_data.clear()  # Never cache throttled Yahoo stub responses

    fh_profile = fetch_finnhub_profile(ticker_symbol, fh_api_key) if yf_rate_limited else {}

    # Resilient live market price chain
    current_price = info.get("currentPrice") or info.get("regularMarketPrice") or info.get("previousClose")
    chart_long_name = None
    if current_price is not None and float(current_price) > 0:
        current_price = float(current_price)
        price_source_label = "Yahoo Finance"
    elif fast_price is not None and float(fast_price) > 0:
        current_price = float(fast_price)
        price_source_label = "Yahoo Finance (Chart/Fast)"
    else:
        fb_price, fb_src, chart_long_name = fetch_live_quote_fallback(ticker_symbol, fh_api_key)
        if fb_price is not None and fb_price > 0:
            current_price = float(fb_price)
            price_source_label = fb_src
        else:
            fetch_live_quote_fallback.clear()
            current_price = None

    if current_price is None:
        status.update(label="Failed to retrieve live stock price.", state="error")
        st.error(f"Live market price unavailable for `{ticker_symbol}`. Verify the ticker symbol or retry shortly.")
        render_page_footer(night_mode)
        st.stop()

    company_name = info.get("longName") or fh_profile.get("name") or chart_long_name or sec_entity_name or ticker_symbol
    company_sector = info.get("sector") or sec_sector or "Technology"
    market_cap = info.get("marketCap") or (float(fh_profile["marketCapitalization"]) * 1e6 if fh_profile.get("marketCapitalization") else None)

    # Diluted/common shares with Finnhub & SEC EDGAR fallback
    implied_sh = info.get("impliedSharesOutstanding")
    if implied_sh and float(implied_sh) > 0:
        shares_out = float(implied_sh)
    elif market_cap and float(market_cap) > 0:
        shares_out = float(market_cap) / current_price
    elif info.get("sharesOutstanding") and float(info.get("sharesOutstanding")) > 0:
        shares_out = float(info.get("sharesOutstanding"))
    elif fh_profile.get("shareOutstanding") and float(fh_profile.get("shareOutstanding")) > 0:
        shares_out = float(fh_profile["shareOutstanding"]) * 1e6
    else:
        s_sh = extract_sec_instant_series(dei_facts, ["EntityCommonStockSharesOutstanding"], unit="shares")
        if s_sh.empty:
            s_sh = extract_sec_instant_series(us_gaap, ["CommonStockSharesOutstanding"], unit="shares")
        shares_out = float(s_sh.iloc[-1]) if (not s_sh.empty and float(s_sh.iloc[-1]) > 0) else None

    if enable_peers:
        st.write(f"3/5 Fetching live {company_sector} peer multiples...")
        df_peers, (peer_pe_p25, peer_pe_p50, peer_pe_p75), (peer_ev_p25, peer_ev_p50, peer_ev_p75), peer_basis = load_live_sector_peer_multiples(
            company_sector, ticker_symbol, yf_rate_limited=yf_rate_limited, fh_key=fh_api_key
        )
    else:
        df_peers = pd.DataFrame()
        peer_pe_p25 = peer_pe_p50 = peer_pe_p75 = None
        peer_ev_p25 = peer_ev_p50 = peer_ev_p75 = None
        peer_basis = "Forward P/E"

    st.write(f"4/5 Running leak-free forecasting models (incl. OLS Regression & Auto-ARIMA BIC) ranked by {selection_metric}...")
    ts_data, data_source_label = get_live_time_series(us_gaap, target_metric, q_inc, q_cf, max_q=max_hist_quarters)
    if len(ts_data) < 4:
        status.update(label="Insufficient historical quarters.", state="error")
        st.error(f"Insufficient real historical quarters ({len(ts_data)} found) for `{target_metric}`.")
        render_page_footer(night_mode)
        st.stop()

    lb_df, skipped_notes, used_holdout, eval_indices, active_sort, arima_diag = run_forecasting_models(
        ts_data, eval_mode, h=forecast_horizon, sort_metric=selection_metric, reg_mode=reg_mode
    )
    champion = lb_df.iloc[0]
    u_suf = champion["Unit_Suffix"]

    def get_metric_forecast_bundle(metric_name):
        s_data, _ = get_live_time_series(us_gaap, metric_name, q_inc, q_cf, max_q=max_hist_quarters)
        if len(s_data) < 4:
            return None
        m_lb, _, _, _, m_sort, _ = run_forecasting_models(
            s_data, eval_mode, h=forecast_horizon, sort_metric=selection_metric, reg_mode=reg_mode
        )
        champ_row = m_lb.iloc[0]
        m_suf = champ_row["Unit_Suffix"]

        base_g = float(champ_row["Implied Growth (%)"]) / 100.0
        min_model_g = float(m_lb["Implied Growth (%)"].min()) / 100.0
        max_model_g = float(m_lb["Implied Growth (%)"].max()) / 100.0

        raw_err_pct = champ_row[m_sort]
        if raw_err_pct >= 900.0:
            raw_err_pct = champ_row["RMSE (%)"]
        champ_err = float(np.clip(raw_err_pct / 100.0, 0.05, 0.25))

        return {
            "Metric": metric_name,
            "Quarters": len(s_data),
            "Date_Range": f"{s_data.index[0].strftime('%Y-%m')} to {s_data.index[-1].strftime('%Y-%m')}",
            "Champion_Model": champ_row["Model"],
            "RMSE (%)": champ_row["RMSE (%)"],
            "MAPE (%)": champ_row["MAPE (%)"],
            "RMSE_Display": format_scaled_val(champ_row[f"RMSE ({m_suf})"], m_suf, 2),
            "Base_G": base_g,
            "Bear_G": min(min_model_g, base_g - 1.645 * champ_err),
            "Bull_G": max(max_model_g, base_g + 1.645 * champ_err),
            "Growth_Std": champ_err
        }

    cf_bundle = get_metric_forecast_bundle("Operating Cash Flow")
    ni_bundle = get_metric_forecast_bundle("Net Income")
    eb_bundle = get_metric_forecast_bundle("EBITDA") or get_metric_forecast_bundle("Operating Income")
    rev_bundle = get_metric_forecast_bundle("Total Revenue")

    st.write("5/5 Computing 10-Year Faded DCF, Peer Multiples & Vectorized 20,000-Run Monte Carlo...")

    # Fundamental inputs with audited SEC EDGAR fallback
    fcf_ttm = get_ttm_from_yf(q_cf, "Free Cash Flow") or info.get("freeCashflow")
    if fcf_ttm is None:
        ocf_sec_ttm = get_sec_ttm(us_gaap, "Operating Cash Flow")
        capex_sec_ttm = get_sec_concept_ttm(us_gaap, [
            "PaymentsToAcquirePropertyPlantAndEquipment",
            "PaymentsToAcquireProductiveAssets"
        ])
        if ocf_sec_ttm is not None and capex_sec_ttm is not None:
            fcf_ttm = float(ocf_sec_ttm) - abs(float(capex_sec_ttm))

    ebitda_ttm = get_ttm_from_yf(q_inc, "EBITDA") or info.get("ebitda") or get_sec_ttm(us_gaap, "EBITDA")
    ebit_ttm = get_ttm_from_yf(q_inc, "EBIT") or get_sec_ttm(us_gaap, "Operating Income")
    if ebit_ttm is None and ebitda_ttm is not None:
        da_ttm = get_ttm_from_yf(q_inc, "Depreciation") or 0.0
        ebit_ttm = float(ebitda_ttm) - float(da_ttm)

    trailing_eps = info.get("trailingEps")
    if trailing_eps is None and shares_out:
        ni_ttm_eps = get_ttm_from_yf(q_inc, "Net Income") or get_sec_ttm(us_gaap, "Net Income")
        if ni_ttm_eps is not None:
            trailing_eps = float(ni_ttm_eps) / float(shares_out)

    if info.get("totalDebt") is not None or info.get("totalCash") is not None:
        total_debt = float(info.get("totalDebt") or 0.0)
        total_cash = float(info.get("totalCash") or 0.0)
    else:
        s_cash = extract_sec_instant_series(us_gaap, [
            "CashCashEquivalentsAndShortTermInvestments",
            "CashAndCashEquivalentsAtCarryingValue"
        ])
        s_lt_debt = extract_sec_instant_series(us_gaap, [
            "LongTermDebtNoncurrent",
            "LongTermDebt",
            "LongTermDebtAndCapitalLeaseObligations"
        ])
        s_st_debt = extract_sec_instant_series(us_gaap, [
            "LongTermDebtCurrent",
            "ShortTermBorrowings",
            "DebtCurrent"
        ])
        total_cash = float(s_cash.iloc[-1]) if not s_cash.empty else 0.0
        lt_d = float(s_lt_debt.iloc[-1]) if not s_lt_debt.empty else 0.0
        st_d = float(s_st_debt.iloc[-1]) if not s_st_debt.empty else 0.0
        total_debt = lt_d + st_d

    net_debt = total_debt - total_cash
    analyst_target = info.get("targetMeanPrice")

    def run_ten_year_faded_dcf(base_fcf, yr1_g_entry, term_g, wacc, net_d, shares):
        fade_rates = np.linspace(yr1_g_entry, term_g, 10)
        cfs = float(base_fcf) * np.cumprod(1.0 + fade_rates)
        years = np.arange(1, 11)
        pv_cfs = float(np.sum(cfs / ((1.0 + wacc) ** years)))
        tv = (cfs[-1] * (1.0 + term_g)) / max(wacc - term_g, 0.015)
        pv_tv = tv / ((1.0 + wacc) ** 10)
        ev = pv_cfs + pv_tv
        fv_share = max(ev - net_d, 0.0) / float(shares)
        tv_share_pct = (pv_tv / ev) * 100.0 if ev > 0 else 0.0
        return fv_share, ev, tv_share_pct

    fallback_g = float(champion["Implied Growth (%)"]) / 100.0
    cf_bear_g, cf_base_g, cf_bull_g = (cf_bundle["Bear_G"], cf_bundle["Base_G"], cf_bundle["Bull_G"]) if cf_bundle else (fallback_g - 0.15, fallback_g, fallback_g + 0.15)
    ni_bear_g, ni_base_g, ni_bull_g = (ni_bundle["Bear_G"], ni_bundle["Base_G"], ni_bundle["Bull_G"]) if ni_bundle else (fallback_g - 0.15, fallback_g, fallback_g + 0.15)
    eb_bear_g, eb_base_g, eb_bull_g = (eb_bundle["Bear_G"], eb_bundle["Base_G"], eb_bundle["Bull_G"]) if eb_bundle else (fallback_g - 0.15, fallback_g, fallback_g + 0.15)

    bear_wacc = min(wacc_input + 0.015, 0.22)
    bull_wacc = max(wacc_input - 0.010, terminal_g + 0.02)

    val_rows = []
    is_financial = (company_sector == "Financial Services")

    # Model 1: 10-Year Faded DCF
    dcf_bear = dcf_base = dcf_bull = None
    enterprise_val_dcf = tv_pct = dcf_yr1_used = None
    if not is_financial and fcf_ttm is not None and fcf_ttm > 0 and shares_out:
        dcf_yr1_bear = float(np.clip(cf_bear_g, -0.30, max_dcf_yr1_cap))
        dcf_yr1_used = float(np.clip(cf_base_g, -0.30, max_dcf_yr1_cap))
        dcf_yr1_bull = float(np.clip(cf_bull_g, -0.30, max_dcf_yr1_cap + 0.10))
        dcf_bear, _, _ = run_ten_year_faded_dcf(fcf_ttm, dcf_yr1_bear, terminal_g, bear_wacc, net_debt, shares_out)
        dcf_base, enterprise_val_dcf, tv_pct = run_ten_year_faded_dcf(fcf_ttm, dcf_yr1_used, terminal_g, wacc_input, net_debt, shares_out)
        dcf_bull, _, _ = run_ten_year_faded_dcf(fcf_ttm, dcf_yr1_bull, terminal_g, bull_wacc, net_debt, shares_out)
        val_rows.append({
            "Valuation Model": "1. DCF (10-Yr Cash Flow Fade)",
            "Bear": dcf_bear, "Base": dcf_base, "Bull": dcf_bull,
            "Methodology": f"OCF Growth Proxy ({dcf_yr1_bear*100:+.1f}% / {dcf_yr1_used*100:+.1f}% / {dcf_yr1_bull*100:+.1f}%) & WACC ({bear_wacc*100:.1f}% / {wacc_input*100:.1f}% / {bull_wacc*100:.1f}%)"
        })

    # Model 2: P/E vs Live Sector Peers
    fpe_bear = fpe_base = fpe_bull = None
    pe_short_lbl = "Forward P/E" if peer_basis == "Forward P/E" else "P/E"
    if trailing_eps is not None and trailing_eps > 0 and peer_pe_p50 is not None:
        fpe_bear = max(float(trailing_eps) * (1.0 + np.clip(ni_bear_g, -0.40, 0.60)) * peer_pe_p25, 0.0)
        fpe_base = max(float(trailing_eps) * (1.0 + np.clip(ni_base_g, -0.40, 0.60)) * peer_pe_p50, 0.0)
        fpe_bull = max(float(trailing_eps) * (1.0 + np.clip(ni_bull_g, -0.40, 0.60)) * peer_pe_p75, 0.0)
        val_rows.append({
            "Valuation Model": f"2. {pe_short_lbl} vs {company_sector} Peers",
            "Bear": fpe_bear, "Base": fpe_base, "Bull": fpe_bull,
            "Methodology": f"Forecasted EPS x Live Peer {peer_basis} (P25 {peer_pe_p25:.1f}x / Med {peer_pe_p50:.1f}x / P75 {peer_pe_p75:.1f}x)"
        })

    # Model 3: EV/EBITDA vs Live Sector Peers
    ev_bear = ev_base = ev_bull = None
    if not is_financial and ebitda_ttm is not None and ebitda_ttm > 0 and peer_ev_p50 is not None and shares_out:
        ev_bear = max((((float(ebitda_ttm) * (1.0 + np.clip(eb_bear_g, -0.40, 0.60)) * peer_ev_p25) / (1.0 + bear_wacc)) - net_debt) / float(shares_out), 0.0)
        ev_base = max((((float(ebitda_ttm) * (1.0 + np.clip(eb_base_g, -0.40, 0.60)) * peer_ev_p50) / (1.0 + wacc_input)) - net_debt) / float(shares_out), 0.0)
        ev_bull = max((((float(ebitda_ttm) * (1.0 + np.clip(eb_bull_g, -0.40, 0.60)) * peer_ev_p75) / (1.0 + bull_wacc)) - net_debt) / float(shares_out), 0.0)
        val_rows.append({
            "Valuation Model": f"3. EV/EBITDA vs {company_sector} Peers",
            "Bear": ev_bear, "Base": ev_base, "Bull": ev_bull,
            "Methodology": f"Forecasted EBITDA x Live Peer EV/EBITDA (P25 {peer_ev_p25:.1f}x / Med {peer_ev_p50:.1f}x / P75 {peer_ev_p75:.1f}x) discounted 1yr"
        })

    # Vectorized 20,000-Run Monte Carlo DCF
    mc_p10 = mc_p50 = mc_p90 = None
    sim_fvs = None
    if dcf_yr1_used is not None and fcf_ttm is not None and fcf_ttm > 0 and shares_out:
        np.random.seed(42)
        sim_runs = 20000
        cf_std = cf_bundle["Growth_Std"] if cf_bundle else 0.10
        sim_g = np.clip(np.random.normal(dcf_yr1_used, cf_std, sim_runs), -0.35, max_dcf_yr1_cap + 0.15).reshape(-1, 1)
        sim_w = np.clip(np.random.normal(wacc_input, 0.010, sim_runs), terminal_g + 0.015, 0.24).reshape(-1, 1)
        fracs = np.linspace(0.0, 1.0, 10).reshape(1, 10)
        g_matrix = sim_g + (terminal_g - sim_g) * fracs
        cf_matrix = float(fcf_ttm) * np.cumprod(1.0 + g_matrix, axis=1)
        years_row = np.arange(1, 11).reshape(1, 10)
        pv_cfs_vec = np.sum(cf_matrix / ((1.0 + sim_w) ** years_row), axis=1)
        tv_vec = (cf_matrix[:, -1] * (1.0 + terminal_g)) / np.maximum(sim_w[:, 0] - terminal_g, 0.015)
        pv_tv_vec = tv_vec / ((1.0 + sim_w[:, 0]) ** 10)
        sim_fvs = np.maximum((pv_cfs_vec + pv_tv_vec - net_debt) / float(shares_out), 0.0)
        mc_p10, mc_p50, mc_p90 = np.percentile(sim_fvs, [10, 50, 90])

    # True EBIT-Based EPV (with SEC EDGAR tax fallback)
    epv_per_share = None
    eff_tax_rate = 0.21
    if not is_financial and ebit_ttm is not None and ebit_ttm > 0 and shares_out:
        pretax_ttm = get_ttm_from_yf(q_inc, "Pretax Income") or get_sec_concept_ttm(us_gaap, [
            "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
            "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments"
        ])
        tax_prov_ttm = get_ttm_from_yf(q_inc, "Tax Provision") or get_sec_concept_ttm(us_gaap, ["IncomeTaxExpenseBenefit"])
        if pretax_ttm is not None and pretax_ttm > 0 and tax_prov_ttm is not None:
            calc_rate = tax_prov_ttm / pretax_ttm
            if 0.0 <= calc_rate <= 0.45:
                eff_tax_rate = float(calc_rate)
        nopat = float(ebit_ttm) * (1.0 - eff_tax_rate)
        epv_per_share = max(((nopat / wacc_input) - net_debt) / float(shares_out), 0.0)

    val_df = pd.DataFrame(val_rows)
    if not val_df.empty:
        bear_case_fv = float(val_df["Bear"].mean())
        composite_fv = float(val_df["Base"].mean())
        bull_case_fv = float(val_df["Bull"].mean())
        upside_pct = ((composite_fv / current_price) - 1.0) * 100.0
        verdict = "STRONG BUY" if upside_pct > 20 else ("BUY" if upside_pct > 5 else ("HOLD" if upside_pct > -10 else "OVERVALUED"))
        n_val_models = len(val_df)
        bull_count = int((val_df["Base"] > current_price).sum())
        bear_count = int((val_df["Base"] < current_price).sum())
        if verdict in ("STRONG BUY", "BUY"):
            aligned_count = bull_count
            agreement_pct = int(round((aligned_count / n_val_models) * 100))
            agreement_sub = f"{aligned_count} of {n_val_models} Valuations Above Price"
        elif verdict == "OVERVALUED":
            aligned_count = bear_count
            agreement_pct = int(round((aligned_count / n_val_models) * 100))
            agreement_sub = f"{aligned_count} of {n_val_models} Valuations Below Price"
        else:
            aligned_count = int((((val_df["Base"] / current_price) - 1.0).abs() <= 0.15).sum())
            agreement_pct = int(round((aligned_count / n_val_models) * 100))
            agreement_sub = f"{bull_count} Above | {bear_count} Below Price"
    else:
        bear_case_fv = composite_fv = bull_case_fv = upside_pct = agreement_pct = None
        verdict = "N/A"
        agreement_sub = f"{len(lb_df)} Forecast Models Active"

    status.update(label=f"Analysis ready for {company_name} ({ticker_symbol})", state="complete", expanded=False)

# ---------------------------------------------------------
# 6. LAYER 1: HERO CONSENSUS BANNER
# ---------------------------------------------------------
shares_str = f"{shares_out/1e6:,.1f}M" if shares_out else "N/A"
st.subheader(f"{company_name} (`{ticker_symbol}`) — {company_sector}")
st.caption(
    f"**Primary Series Data Source:** {data_source_label} | "
    f"**Live Price Source:** {price_source_label} | "
    f"**Shares Used:** {shares_str} | "
    f"**Champion Metric:** {active_sort}"
)

hero1, hero2, hero3, hero4 = st.columns(4)
with hero1:
    with st.container(border=True):
        st.caption("COMPOSITE FAIR VALUE")
        if composite_fv is not None:
            st.metric(label="Consensus Target", value=f"{S}{composite_fv:.2f}", delta=f"{upside_pct:+.1f}% vs {S}{current_price:.2f}")
        else:
            render_static_metric("Consensus Target", "N/A", f"Current: {S}{current_price:.2f}")
with hero2:
    with st.container(border=True):
        st.caption(f"CHAMPION ({target_metric.upper()} · {active_sort})")
        st.metric(
            label=champion["Model"],
            value=format_scaled_val(champion[f"NTM Forecast ({u_suf})"], u_suf, 1),
            delta=f"{champion['Implied Growth (%)']:+.1f}% NTM Growth"
        )
with hero3:
    with st.container(border=True):
        st.caption("MODEL AGREEMENT & CONFIDENCE")
        if composite_fv is not None:
            render_static_metric(f"Verdict: {verdict}", f"{agreement_pct}% Aligned", agreement_sub)
        else:
            render_static_metric("Verdict: N/A", "Insufficient Data", agreement_sub)
with hero4:
    with st.container(border=True):
        st.caption("SCENARIO VALUATION RANGE")
        if composite_fv is not None:
            render_static_metric("Bear / Base / Bull", f"{S}{bear_case_fv:.2f} | {S}{composite_fv:.2f} | {S}{bull_case_fv:.2f}", "Bear / Consensus / Bull")
        else:
            render_static_metric("Bear / Base / Bull", "N/A", "Requires Positive Multiples")

st.divider()

# ---------------------------------------------------------
# 7. MAIN DASHBOARD TABS
# ---------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "1. Forecasting Engine (Course Models)",
    "2. Multi-Forecast Valuation & Peer Benchmarks",
    "3. Smart Money: Hedge Funds & Insiders",
    "4. Financial Health & Quality"
])

with tab1:
    st.subheader(f"Automated {len(lb_df)}-Model Time-Series Horse Race — {target_metric} ({len(ts_data)} Contiguous Quarters)")
    for note in skipped_notes:
        st.info(note)

    col_chart, col_table = st.columns([1.15, 1.05])
    s_div = champion["Scale_Div"]

    with col_chart:
        with st.container(border=True):
            fig = go.Figure()
            last_dt = ts_data.index[-1]
            last_val_scaled = float(ts_data.values[-1]) / s_div
            fut_dates = [last_dt + pd.DateOffset(months=3 * (step + 1)) for step in range(forecast_horizon)]
            anchored_dates = [last_dt] + fut_dates

            # Champion 95% Prediction Interval Band (+/- 1.96 * RMSE * sqrt(h))
            champ_rmse_scaled = float(champion[f"RMSE ({u_suf})"])
            champ_fut_scaled = np.asarray(champion["Future_Array"], dtype=float) / s_div
            steps_sqrt = np.sqrt(np.arange(1, len(champ_fut_scaled) + 1))
            pi_half = 1.96 * champ_rmse_scaled * steps_sqrt
            upper_band = [last_val_scaled] + list(champ_fut_scaled + pi_half)
            lower_band = [last_val_scaled] + list(champ_fut_scaled - pi_half)

            fig.add_trace(go.Scatter(
                x=anchored_dates + anchored_dates[::-1],
                y=upper_band + lower_band[::-1],
                fill="toself",
                fillcolor=ptheme["pi_fill"],
                line=dict(color="rgba(255,255,255,0)"),
                hoverinfo="skip",
                name="Champion 95% Prediction Band"
            ))

            fig.add_trace(go.Scatter(
                x=ts_data.index,
                y=ts_data.values / s_div,
                mode="lines+markers",
                name=f"Real Historical Actuals ({u_suf})",
                line=dict(width=3, color=ptheme["line_primary"])
            ))

            for _, row in lb_df.head(3).iterrows():
                anchored_y = [last_val_scaled] + list(np.asarray(row["Future_Array"], dtype=float) / s_div)
                fig.add_trace(go.Scatter(
                    x=anchored_dates,
                    y=anchored_y,
                    mode="lines+markers",
                    name=f"{row['Model']} ({active_sort} {row[active_sort]}%)",
                    line=dict(dash="dash", width=2)
                ))

            fig.update_layout(
                template=ptheme["template"],
                height=395,
                margin=dict(l=10, r=10, t=35, b=10),
                legend=dict(orientation="h", y=1.15),
                paper_bgcolor=ptheme["paper_bg"],
                plot_bgcolor=ptheme["plot_bg"],
                font=dict(color=ptheme["font_color"])
            )
            fig.update_xaxes(gridcolor=ptheme["grid_color"])
            fig.update_yaxes(gridcolor=ptheme["grid_color"])
            st.plotly_chart(fig, use_container_width=True)

    with col_table:
        with st.container(border=True):
            eval_title = "Holdout Split (Last 4Q)" if used_holdout else f"Walk-Forward One-Step-Ahead ({len(eval_indices)} Identical Quarters)"
            st.markdown(f"**Accuracy Leaderboard (Ranked by {active_sort}) — {eval_title}**")
            disp_lb = lb_df.drop(columns=["Future_Array", "Scale_Div", "Unit_Suffix"])
            st.dataframe(disp_lb, use_container_width=True, hide_index=True)
            st.caption("Zero future lookahead. OLS DW is computed strictly on Linear Regression residuals; Auto-ARIMA uses SPSS-style Normalized BIC.")
            st.download_button(
                "Download Forecast Leaderboard (CSV)",
                data=disp_lb.to_csv(index=False).encode("utf-8"),
                file_name=f"{ticker_symbol}_{target_metric.replace(' ', '_')}_leaderboard.csv",
                mime="text/csv"
            )

    st.markdown("#### Individual Forecasting Model Cards")
    f_cols = st.columns(3)
    for i, row in lb_df.iterrows():
        with f_cols[i % 3]:
            with st.container(border=True):
                badge = f"CHAMPION ({active_sort})" if i == 0 else "VALIDATED"
                st.caption(f"{badge} | {row['Parameters']}")
                st.markdown(f"**{row['Model']}**")
                st.metric(
                    "NTM Projection (4Q)",
                    format_scaled_val(row[f"NTM Forecast ({u_suf})"], u_suf, 1),
                    f"{row['Implied Growth (%)']:+.1f}% vs TTM ({format_scaled_val(row[f'TTM Actual ({u_suf})'], u_suf, 1)})"
                )
                st.markdown(f"- **RMSE (%):** `{row['RMSE (%)']}%` | **MAPE (%):** `{row['MAPE (%)']}%`")
                dw_line = f" | **OLS DW:** `{row['OLS DW']}`" if row["OLS DW"] != "—" else ""
                st.markdown(f"- **RMSE:** `{format_scaled_val(row[f'RMSE ({u_suf})'], u_suf, 2)}` | **MAD:** `{format_scaled_val(row[f'MAD ({u_suf})'], u_suf, 2)}`{dw_line}")

    st.divider()
    st.subheader("Supporting Diagnostics & Raw Filing Data")
    st.caption("Click any module below to expand full-size time-series diagnostics and audited historical SEC filing values.")
    render_decomposition_section(ts_data, s_div, u_suf, ptheme)
    render_acf_pacf_section(ts_data, arima_diag, ptheme)

    with st.expander("Audited Historical Quarters & Source Data — 100% Real SEC / Yahoo Filing Numbers", expanded=False):
        raw_df = pd.DataFrame({
            "Quarter #": np.arange(1, len(ts_data) + 1),
            "Quarter End Date": ts_data.index.strftime("%Y-%m-%d"),
            f"{target_metric} ({S})": [f"{S}{v:,.0f}" for v in ts_data.values],
            f"{target_metric} ({u_suf})": np.round(ts_data.values / s_div, 2),
            "Data Source": data_source_label
        })
        st.dataframe(raw_df, use_container_width=True, hide_index=True, height=380)

with tab2:
    if is_financial:
        st.info("Financial Services Sector detected: Free Cash Flow DCF, EV/EBITDA, and EBIT EPV are excluded per valuation standards; Composite Fair Value uses P/E vs Financial Peers.")

    st.subheader("1. Independent Bear / Base / Bull Valuation Matrix (Exact Components of Hero Banner)")
    if not val_df.empty:
        disp_val = val_df.copy()
        for c in ["Bear", "Base", "Bull"]:
            disp_val[f"{c} ({S})"] = disp_val[c].apply(lambda x: f"{S}{x:.2f}")
            disp_val[f"{c} vs Price"] = disp_val[c].apply(lambda x: f"{((x/current_price)-1)*100:+.1f}%")
        val_export_cols = ["Valuation Model", f"Bear ({S})", "Bear vs Price", f"Base ({S})", "Base vs Price", f"Bull ({S})", "Bull vs Price", "Methodology"]
        st.dataframe(disp_val[val_export_cols], use_container_width=True, hide_index=True)
        st.download_button(
            "Download Valuation Matrix (CSV)",
            data=disp_val[val_export_cols].to_csv(index=False).encode("utf-8"),
            file_name=f"{ticker_symbol}_valuation_matrix.csv",
            mime="text/csv"
        )

    st.subheader(f"2. Forecast-to-Valuation Bridge (Champions Selected by {selection_metric})")
    bridge_rows = []
    for f_obj, target_card in [
        (cf_bundle, "10-Yr DCF & Monte Carlo"),
        (ni_bundle, f"{pe_short_lbl} vs Sector Peers"),
        (eb_bundle, "EV/EBITDA vs Sector Peers"),
        (rev_bundle, "Top-Line Revenue Benchmark")
    ]:
        if f_obj is not None:
            bridge_rows.append({
                "Financial Statement Series": f_obj["Metric"],
                "Real Quarters": f"{f_obj['Quarters']}Q ({f_obj['Date_Range']})",
                "Champion Model": f_obj["Champion_Model"],
                "RMSE (%)": f_obj["RMSE (%)"],
                "MAPE (%)": f_obj["MAPE (%)"],
                "RMSE": f_obj["RMSE_Display"],
                "Bear Growth (%)": f"{f_obj['Bear_G']*100:+.1f}%",
                "Base Growth (%)": f"{f_obj['Base_G']*100:+.1f}%",
                "Bull Growth (%)": f"{f_obj['Bull_G']*100:+.1f}%",
                "Feeds Valuation Card": target_card
            })
    if bridge_rows:
        st.dataframe(pd.DataFrame(bridge_rows), use_container_width=True, hide_index=True)

    st.divider()
    v_col1, v_col2 = st.columns(2)
    with v_col1:
        with st.container(border=True):
            st.subheader("Discounted Cash Flow (10-Year Faded Cash Flow Forecast)")
            if dcf_base is not None:
                render_static_metric("DCF Base Fair Value", f"{S}{dcf_base:.2f}", f"Bear: {S}{dcf_bear:.2f} | Bull: {S}{dcf_bull:.2f}")
                st.table(pd.DataFrame({
                    "Parameter": ["Real TTM Free Cash Flow", "Operating Cash Flow Growth Proxy (Bear / Base / Bull)", "Base Yr-1 DCF Entry Growth (Capped)", "WACC (Bear / Base / Bull)", "Terminal Growth (Yr 10+)", "Enterprise Value (Base)", "Terminal Value %"],
                    "Value": [f"{S}{fcf_ttm:,.0f}", f"{cf_bear_g*100:+.1f}% / {cf_base_g*100:+.1f}% / {cf_bull_g*100:+.1f}%", f"{dcf_yr1_used*100:+.1f}% fading to {terminal_g*100:.2f}%", f"{bear_wacc*100:.1f}% / {wacc_input*100:.1f}% / {bull_wacc*100:.1f}%", f"{terminal_g*100:.2f}%", f"{S}{enterprise_val_dcf:,.0f}", f"{tv_pct:.1f}%"]
                }).set_index("Parameter"))
            else:
                st.warning("DCF Unavailable: Excluded for Financials or TTM Free Cash Flow is negative/missing.")

        with st.container(border=True):
            st.subheader("Earnings Power Value (True EBIT Zero-Growth Floor)")
            if epv_per_share is not None:
                st.metric("EPV Zero-Growth Floor (0% Growth)", f"{S}{epv_per_share:.2f}", f"{((epv_per_share/current_price)-1)*100:+.1f}% vs {S}{current_price:.2f}")
                epv_ratio = min(max(int((epv_per_share / current_price) * 100), 0), 100)
                st.progress(epv_ratio / 100.0, text=f"Price Composition: {epv_ratio}% backed by 0%-growth EBIT earnings | {100-epv_ratio}% growth expectations")
                st.caption(f"Calculated from real TTM EBIT (`{S}{ebit_ttm/1e6:,.1f}M`) x (1 - Effective Tax Rate `{eff_tax_rate*100:.1f}%`) / WACC (`{wacc_input*100:.2f}%`).")
            else:
                st.warning("EPV Unavailable: Requires positive real TTM Operating Income (EBIT).")

    with v_col2:
        with st.container(border=True):
            st.subheader("Monte Carlo DCF Sensitivity (20,000 Symmetric Runs)")
            if sim_fvs is not None:
                render_static_metric("Median Simulated DCF (P50)", f"{S}{mc_p50:.2f}", f"P10: {S}{mc_p10:.2f} | P90: {S}{mc_p90:.2f}")
                st.caption(f"Standalone probabilistic diagnostic around DCF using Champion {selection_metric} uncertainty (excluded from Composite average to prevent double-counting).")
                fig_mc = go.Figure()
                fig_mc.add_trace(go.Histogram(x=sim_fvs[sim_fvs < np.percentile(sim_fvs, 98)], nbinsx=45, name="Simulated DCF Prices", marker_color=ptheme["line_primary"]))
                fig_mc.add_vline(x=current_price, line_dash="dash", line_color="red", annotation_text="Current")
                fig_mc.add_vline(x=mc_p50, line_dash="solid", line_color="#4ADE80" if night_mode else "green", annotation_text="P50")
                fig_mc.update_layout(
                    template=ptheme["template"],
                    height=250,
                    margin=dict(l=10, r=10, t=20, b=10),
                    paper_bgcolor=ptheme["paper_bg"],
                    plot_bgcolor=ptheme["plot_bg"],
                    font=dict(color=ptheme["font_color"])
                )
                fig_mc.update_xaxes(gridcolor=ptheme["grid_color"])
                fig_mc.update_yaxes(gridcolor=ptheme["grid_color"])
                st.plotly_chart(fig_mc, use_container_width=True)
            else:
                st.warning("Monte Carlo Unavailable: Requires valid DCF inputs.")

        with st.container(border=True):
            st.subheader("Peer-Benchmarked Multiples & Wall Street Reference")
            m_c1, m_c2, m_c3 = st.columns(3)
            with m_c1:
                if fpe_base is not None:
                    render_static_metric(f"{pe_short_lbl} (Base)", f"{S}{fpe_base:.2f}", f"Bear {S}{fpe_bear:.0f} / Bull {S}{fpe_bull:.0f}")
                    st.caption(f"**Peer Median {pe_short_lbl}:** `{peer_pe_p50:.1f}x`")
                else:
                    render_static_metric(f"{pe_short_lbl} (Base)", "N/A", "Missing EPS/Peers")
            with m_c2:
                if ev_base is not None:
                    render_static_metric("EV/EBITDA (Base)", f"{S}{ev_base:.2f}", f"Bear {S}{ev_bear:.0f} / Bull {S}{ev_bull:.0f}")
                    st.caption(f"**Peer Median EV:** `{peer_ev_p50:.1f}x`")
                else:
                    render_static_metric("EV/EBITDA (Base)", "N/A", "Missing EBITDA/Peers")
            with m_c3:
                if analyst_target is not None:
                    st.metric("Wall St. Reference", f"{S}{analyst_target:.2f}", f"{((analyst_target/current_price)-1)*100:+.1f}% vs Current")
                    st.caption(f"**Low:** `{S}{info.get('targetLowPrice', 0):.2f}` | **High:** `{S}{info.get('targetHighPrice', 0):.2f}`")
                else:
                    render_static_metric("Wall St. Reference", "N/A", "Yahoo Coverage Unavailable")
            if not df_peers.empty:
                st.caption(f"Live {company_sector} peers ({peer_basis}): {', '.join(df_peers['Peer Ticker'].tolist())}")

with tab3:
    sm_col1, sm_col2 = st.columns(2)
    with sm_col1:
        with st.container(border=True):
            st.subheader("Insider Sentiment (Form 4 Tracker)")
            df_ins_active = ins_tx if (ins_tx is not None and not ins_tx.empty) else fetch_finnhub_insiders(ticker_symbol, fh_api_key)
            if df_ins_active is not None and not df_ins_active.empty:
                df_ins = df_ins_active.copy()
                combined_tx = pd.Series("", index=df_ins.index)
                for col_name in ["Transaction", "Text"]:
                    if col_name in df_ins.columns:
                        combined_tx = combined_tx + " " + df_ins[col_name].fillna("").astype(str)
                if combined_tx.str.strip().eq("").all():
                    combined_tx = df_ins.iloc[:, 0].fillna("").astype(str)
                buys = df_ins[combined_tx.str.contains("purchase|buy", case=False, na=False)]
                sells = df_ins[combined_tx.str.contains("sale|sell", case=False, na=False)]
                n_buys, n_sells = len(buys), len(sells)
                ins_score = int(np.clip(50 + 50 * ((n_buys * 2 - n_sells) / max(n_buys * 2 + n_sells, 1)), 5, 98))
                badge_ins = "Strong Buy" if ins_score >= 65 else ("Neutral" if ins_score >= 40 else "Heavy Selling")
                render_static_metric("Insider Conviction Score", f"{ins_score} / 100", f"{badge_ins} ({n_buys} Buys | {n_sells} Sells)")
                st.progress(ins_score / 100.0)
                cols_to_show = [c for c in ["Insider", "Position", "Start Date", "Shares", "Value", "Transaction", "Text"] if c in df_ins.columns]
                st.dataframe(df_ins[cols_to_show].head(8), use_container_width=True, hide_index=True)
            else:
                st.info("No recent Form 4 insider transactions available right now.")

    with sm_col2:
        with st.container(border=True):
            st.subheader("Institutional & Hedge Fund Alignment")
            inst_raw = info.get("heldPercentInstitutions")
            ins_raw = info.get("heldPercentInsiders")
            inst_str = f"{inst_raw * 100:.1f}%" if inst_raw is not None else "N/A"
            ins_str = f"Insider Ownership: {ins_raw * 100:.2f}%" if ins_raw is not None else "Insider Ownership: N/A"
            render_static_metric("Institutional Ownership % of Float", inst_str, ins_str)
            if inst_holders is not None and not inst_holders.empty:
                df_inst = inst_holders.head(10).copy()
                if "pctChange" in df_inst.columns:
                    buyers_cnt = int((df_inst["pctChange"] > 0).sum())
                    sellers_cnt = int((df_inst["pctChange"] < 0).sum())
                    st.markdown(f"**Latest 13F Quarterly Flow (Top {len(df_inst)}):** `{buyers_cnt} Buying | {sellers_cnt} Selling`")
                st.dataframe(df_inst, use_container_width=True, hide_index=True)
            else:
                st.info("Institutional 13F holder table unavailable from Yahoo Finance right now.")

with tab4:
    h_col1, h_col2, h_col3 = st.columns(3)

    with h_col1:
        with st.container(border=True):
            st.subheader("DuPont ROE Decomposition (3-Step)")
            ni_ttm_dp = get_ttm_from_yf(q_inc, "Net Income") or get_sec_ttm(us_gaap, "Net Income")
            rev_ttm_dp = get_ttm_from_yf(q_inc, "Total Revenue") or get_sec_ttm(us_gaap, "Total Revenue")
            assets_avg = get_avg_bs_from_yf(q_bs, "Total Assets")
            if assets_avg is None:
                s_ast = extract_sec_instant_series(us_gaap, ["Assets"])
                if len(s_ast) >= 4:
                    assets_avg = float(s_ast.iloc[-4:].mean())
                elif len(s_ast) > 0:
                    assets_avg = float(s_ast.mean())

            equity_avg = get_avg_bs_from_yf(q_bs, "Stockholders Equity")
            if equity_avg is None:
                s_eq = extract_sec_instant_series(us_gaap, [
                    "StockholdersEquity",
                    "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"
                ])
                if len(s_eq) >= 4:
                    equity_avg = float(s_eq.iloc[-4:].mean())
                elif len(s_eq) > 0:
                    equity_avg = float(s_eq.mean())

            if (
                ni_ttm_dp is not None and rev_ttm_dp is not None and rev_ttm_dp > 0
                and assets_avg is not None and assets_avg > 0
                and equity_avg is not None and equity_avg > 0
            ):
                net_margin = ni_ttm_dp / rev_ttm_dp
                asset_turn = rev_ttm_dp / assets_avg
                eq_mult = assets_avg / equity_avg
                dupont_roe = net_margin * asset_turn * eq_mult

                roe_status = (
                    "Strong Return (>20%)" if dupont_roe >= 0.20
                    else ("Solid Return (10%-20%)" if dupont_roe >= 0.10
                          else ("Modest Return (0%-10%)" if dupont_roe >= 0.0 else "Negative Return (<0%)"))
                )
                render_static_metric("Decomposed ROE (TTM)", f"{dupont_roe * 100:.1f}%", roe_status)
                st.markdown(
                    f"- **Net Profit Margin (NI / Rev):** `{net_margin * 100:.1f}%`\n"
                    f"- **Asset Turnover (Rev / Assets):** `{asset_turn:.2f}x`\n"
                    f"- **Equity Multiplier (Assets / Equity):** `{eq_mult:.2f}x`"
                )
                st.caption("Identity: Margin x Turnover x Leverage = ROE (TTM flow / 4Q avg. balance sheet).")
            elif equity_avg is not None and equity_avg <= 0:
                render_static_metric("Decomposed ROE (TTM)", "N/A", "Negative Book Equity (Buybacks / Deficit)")
                if ni_ttm_dp is not None and rev_ttm_dp is not None and rev_ttm_dp > 0:
                    st.markdown(f"- **Net Profit Margin (NI / Rev):** `{(ni_ttm_dp / rev_ttm_dp) * 100:.1f}%`")
                if rev_ttm_dp is not None and assets_avg is not None and assets_avg > 0:
                    st.markdown(f"- **Asset Turnover (Rev / Assets):** `{rev_ttm_dp / assets_avg:.2f}x`")
                st.caption("Equity Multiplier is undefined when average stockholders' equity is zero or negative.")
            else:
                roe_raw = info.get("returnOnEquity")
                pm_raw = info.get("profitMargins")
                roe_txt = f"{roe_raw * 100:.1f}%" if roe_raw is not None else "N/A"
                pm_txt = f"Net Profit Margin: {pm_raw * 100:.1f}%" if pm_raw is not None else "Full balance sheet unavailable"
                render_static_metric("Return on Equity (ROE)", roe_txt, pm_txt)
                st.caption("Fallback to headline ROE (quarterly balance sheet incomplete).")

    with h_col2:
        with st.container(border=True):
            st.subheader("Earnings Quality & Cash Backing")
            ocf_val = get_ttm_from_yf(q_cf, "Operating Cash Flow") or info.get("operatingCashflow") or get_sec_ttm(us_gaap, "Operating Cash Flow")
            ni_val = get_ttm_from_yf(q_inc, "Net Income") or info.get("netIncomeToCommon") or get_sec_ttm(us_gaap, "Net Income")
            if ocf_val is not None and ni_val is not None:
                if ni_val > 0:
                    cash_conv = float(ocf_val) / float(ni_val)
                    eq_status = "High Quality (>=1.0x)" if cash_conv >= 1.0 else "Accrual Heavy (<1.0x)"
                    render_static_metric("Cash Conversion Ratio (OCF / NI)", f"{cash_conv:.2f}x", eq_status)
                else:
                    eq_status = "Cash-Positive Loss" if float(ocf_val) > 0 else "Cash-Burning Loss"
                    render_static_metric("Cash Conversion Ratio (OCF / NI)", "N/A (Neg. NI)", eq_status)
                st.markdown(
                    f"- **Operating Cash Flow (TTM):** `{S}{ocf_val/1e6:,.1f}M`\n"
                    f"- **Net Income (TTM):** `{S}{ni_val/1e6:,.1f}M`"
                )
                st.caption("Ratios >= 1.0x confirm accounting profits are backed by realized operating cash.")
            else:
                st.warning("Operating Cash Flow or Net Income not available from SEC EDGAR or Yahoo Finance.")

    with h_col3:
        with st.container(border=True):
            st.subheader("Short Interest & Squeeze Risk")
            short_raw = info.get("shortPercentOfFloat")
            dtc_raw = info.get("shortRatio")
            if short_raw is not None:
                short_pct = float(short_raw) * 100.0
                short_status = (
                    "Elevated Risk (>10%)" if short_pct > 10.0
                    else ("Moderate Pressure (3%-10%)" if short_pct >= 3.0 else "Low Pressure (<3%)")
                )
                render_static_metric("Short % of Float", f"{short_pct:.1f}%", short_status)
            else:
                render_static_metric("Short % of Float", "N/A", "Yahoo Feed Unavailable")
            dtc_val_txt = f"`{dtc_raw:.1f} Days`" if dtc_raw is not None else "`N/A`"
            st.markdown(f"- **Days to Cover (Short Ratio):** {dtc_val_txt}")
            st.caption("Short float >10% paired with >5 days to cover signals elevated crowding or squeeze risk.")

render_page_footer(night_mode)
