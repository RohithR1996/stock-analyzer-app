"""
Stock Analyzer — search any public company by name, see its price trend,
momentum signals and risk numbers, each explained in plain English.

Data: Yahoo Finance via yfinance (free, delayed). Educational use only.
"""
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from arch import arch_model
from plotly.subplots import make_subplots

st.set_page_config(page_title="Stock Analyzer", page_icon="📈", layout="wide")

# ---------------------------------------------------------------------------
# Look and feel
# ---------------------------------------------------------------------------
ACCENT = "#4F8BF9"
UP, DOWN = "#22C55E", "#EF4444"

st.markdown(
    f"""
<style>
.block-container {{padding-top: 2.2rem; max-width: 1350px;}}
.hero {{
  border-radius: 16px; padding: 22px 26px; margin-bottom: 14px;
  background: linear-gradient(120deg, rgba(79,139,249,.22), rgba(34,197,94,.10));
  border: 1px solid rgba(128,128,128,.25);
}}
.hero h1 {{margin: 0; font-size: 2.1rem; line-height: 1.2;}}
.hero .sub {{opacity: .85; margin-top: 6px; font-size: .98rem;}}
.chip {{display:inline-block; padding:2px 10px; margin:0 6px 0 0; border-radius:999px;
  font-size:.80rem; font-weight:600; background: rgba(79,139,249,.18); border:1px solid rgba(79,139,249,.45);}}
.price {{font-size: 2.0rem; font-weight: 700; margin-top: 10px;}}
.chg-up {{color: {UP}; font-weight: 600;}}
.chg-down {{color: {DOWN}; font-weight: 600;}}
.readbox {{border-radius: 14px; padding: 14px 18px; border: 1px solid rgba(128,128,128,.25);
  background: rgba(128,128,128,.06); margin: 6px 0 4px 0;}}
.readbox li {{margin-bottom: 4px;}}
div[data-testid="stMetric"] {{
  border: 1px solid rgba(128,128,128,.25); border-radius: 12px; padding: 10px 14px;
  background: rgba(128,128,128,.05);
}}
.small {{font-size: .85rem; opacity: .75;}}
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Company list for the search box
# ---------------------------------------------------------------------------
@st.cache_data
def load_companies() -> pd.DataFrame:
    path = Path(__file__).parent / "companies.csv"
    if path.exists():
        df = pd.read_csv(path, dtype=str).fillna("")
    else:  # app still works without the file
        df = pd.DataFrame(
            [["AAPL", "Apple Inc.", "Information Technology", "", "", "", "S&P 500"]],
            columns=["ticker", "name", "sector", "industry", "hq", "founded", "group"],
        )
    df["label"] = df["name"] + "  ·  " + df["ticker"]
    return df.sort_values("name", key=lambda s: s.str.lower()).reset_index(drop=True)


companies = load_companies()
label_to_ticker = dict(zip(companies["label"], companies["ticker"]))


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def search_yahoo(text: str):
    """Find a ticker for any company name typed that is not in our list."""
    try:
        quotes = yf.Search(text, max_results=5).quotes
        for q in quotes:
            if q.get("symbol"):
                return q["symbol"], q.get("longname") or q.get("shortname") or q["symbol"]
    except Exception:
        pass
    return None, None


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def load_prices(ticker: str, start: date, end: date) -> pd.DataFrame:
    data = yf.download(ticker, start=start, end=end + timedelta(days=1),
                       auto_adjust=True, progress=False)
    if data is None or data.empty:
        return pd.DataFrame()
    # Newer yfinance returns two-level columns ("Close" / "AAPL"); flatten them.
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    data = data.loc[:, ~data.columns.duplicated()]
    return data.dropna(subset=["Close"])


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def load_profile(ticker: str) -> dict:
    try:
        info = yf.Ticker(ticker).info or {}
        return info if isinstance(info, dict) else {}
    except Exception:
        return {}


def fmt_big(x) -> str:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return "—"
    for unit, div in (("T", 1e12), ("B", 1e9), ("M", 1e6)):
        if abs(x) >= div:
            return f"${x / div:,.2f}{unit}"
    return f"${x:,.0f}"


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🔎 Find a company")
    _aapl = companies.index[companies["ticker"] == "AAPL"]
    default_label = companies["label"].iloc[_aapl[0] if len(_aapl) else 0]
    choice = st.selectbox(
        "Company name or ticker",
        options=companies["label"].tolist(),
        index=companies["label"].tolist().index(default_label),
        placeholder="Start typing… e.g. Apple, Nvidia, Costco",
        accept_new_options=True,
        help="Type part of a name and pick from the list. "
             "Not listed? Type any name or ticker and press Enter — the app searches Yahoo Finance.",
    )

    st.markdown("## 🗓️ Time period")
    period = st.segmented_control(
        "Period", ["1M", "6M", "YTD", "1Y", "3Y", "5Y", "Max", "Custom"],
        default="3Y", label_visibility="collapsed",
    ) or "3Y"
    today = date.today()
    starts = {
        "1M": today - timedelta(days=31), "6M": today - timedelta(days=183),
        "YTD": date(today.year, 1, 1), "1Y": today - timedelta(days=365),
        "3Y": today - timedelta(days=3 * 365), "5Y": today - timedelta(days=5 * 365),
        "Max": date(1980, 1, 1),
    }
    if period == "Custom":
        start_date = st.date_input("Start date", today - timedelta(days=3 * 365))
        end_date = st.date_input("End date", today)
    else:
        start_date, end_date = starts[period], today

    st.markdown("## 🎛️ Chart options")
    chart_style = st.radio("Price chart", ["Line", "Candles"], horizontal=True)
    show_ma = st.multiselect("Moving averages", ["20-day", "50-day", "200-day"], default=["50-day", "200-day"])
    show_bb = st.toggle("Bollinger Bands", value=False)

    st.markdown("## 🛡️ Risk settings")
    conf = st.slider("VaR confidence", 90, 99, 95, help="How sure we want to be about the 'bad day' loss.")
    position = st.number_input("Position size ($)", min_value=100, value=10_000, step=1_000,
                               help="Used to turn risk percentages into dollars.")

    st.caption("Data: Yahoo Finance (may be delayed). For education, not investment advice.")

# ---------------------------------------------------------------------------
# Resolve what the user picked into a ticker
# ---------------------------------------------------------------------------
note = None
if choice in label_to_ticker:
    ticker = label_to_ticker[choice]
    row = companies.loc[companies["ticker"] == ticker].iloc[0].to_dict()
else:
    typed = (choice or "").strip()
    row = {}
    looks_like_ticker = typed.replace("-", "").replace(".", "").replace("^", "").isalnum() \
        and len(typed) <= 6 and typed.upper() == typed
    if looks_like_ticker:
        ticker = typed.upper()
    else:
        found, found_name = search_yahoo(typed)
        ticker = found or typed.upper()
        if found:
            note = f"Showing **{found_name} ({found})**, the closest match for “{typed}”."

if start_date >= end_date:
    st.error("The start date must be before the end date.")
    st.stop()

with st.spinner(f"Loading {ticker}…"):
    # Pull extra history so 200-day averages are ready from the first visible day.
    data_all = load_prices(ticker, start_date - timedelta(days=320), end_date)

if data_all.empty:
    st.error(f"No price data found for **{ticker}**. Check the spelling, or try the ticker symbol instead.")
    st.stop()

if note:
    st.info(note)

profile = load_profile(ticker)
name = profile.get("longName") or profile.get("shortName") or row.get("name") or ticker
sector = profile.get("sector") or row.get("sector", "")
industry = profile.get("industry") or row.get("industry", "")
exchange = profile.get("fullExchangeName") or profile.get("exchange") or row.get("group", "")
currency = profile.get("currency") or "USD"
hq = row.get("hq") or ", ".join(x for x in [profile.get("city"), profile.get("state") or profile.get("country")] if x)

# ---------------------------------------------------------------------------
# Calculations
# ---------------------------------------------------------------------------
d = data_all.copy()
close = d["Close"]
d["MA20"] = close.rolling(20).mean()
d["MA50"] = close.rolling(50).mean()
d["MA200"] = close.rolling(200).mean()
std20 = close.rolling(20).std()
d["BB_Upper"], d["BB_Lower"] = d["MA20"] + 2 * std20, d["MA20"] - 2 * std20

delta = close.diff()
gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
d["RSI"] = 100 - 100 / (1 + gain / loss.replace(0, np.nan))

ema12, ema26 = close.ewm(span=12, adjust=False).mean(), close.ewm(span=26, adjust=False).mean()
d["MACD"] = ema12 - ema26
d["Signal"] = d["MACD"].ewm(span=9, adjust=False).mean()
d["Hist"] = d["MACD"] - d["Signal"]

data = d.loc[d.index >= pd.Timestamp(start_date)]
if len(data) < 2:
    st.error("Not enough trading days in this period. Pick a longer period.")
    st.stop()

returns = data["Close"].pct_change().dropna()
last, prev = float(data["Close"].iloc[-1]), float(data["Close"].iloc[-2])
day_chg = last / prev - 1
period_ret = last / float(data["Close"].iloc[0]) - 1
ann_vol = float(returns.std() * np.sqrt(252)) if len(returns) > 1 else np.nan
drawdown = data["Close"] / data["Close"].cummax() - 1
max_dd = float(drawdown.min())
alpha = 1 - conf / 100
var_hist = float(-np.percentile(returns, alpha * 100)) if len(returns) > 10 else np.nan
cvar = float(-returns[returns <= -var_hist].mean()) if len(returns) > 10 else np.nan
hi52 = float(d["Close"].loc[d.index >= d.index[-1] - pd.Timedelta(days=365)].max())
lo52 = float(d["Close"].loc[d.index >= d.index[-1] - pd.Timedelta(days=365)].min())
rsi_now = float(data["RSI"].iloc[-1]) if pd.notna(data["RSI"].iloc[-1]) else np.nan
ma50, ma200 = data["MA50"].iloc[-1], data["MA200"].iloc[-1]

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
chips = "".join(f"<span class='chip'>{c}</span>" for c in [ticker, exchange, sector] if c)
sub_bits = [b for b in [industry, hq, f"Founded {row.get('founded')}" if row.get("founded") else ""] if b]
cls = "chg-up" if day_chg >= 0 else "chg-down"
arrow = "▲" if day_chg >= 0 else "▼"
st.markdown(
    f"""
<div class="hero">
  <div>{chips}</div>
  <h1>{name}</h1>
  <div class="sub">{' · '.join(sub_bits)}</div>
  <div class="price">{last:,.2f} <span class="small">{currency}</span>
    <span class="{cls}" style="font-size:1.05rem;margin-left:10px">{arrow} {abs(last - prev):,.2f} ({day_chg:+.2%}) last session</span>
  </div>
  <div class="small">As of {data.index[-1]:%b %d, %Y}</div>
</div>
""",
    unsafe_allow_html=True,
)

summary = profile.get("longBusinessSummary")
if summary:
    with st.expander("What does this company do?", expanded=False):
        st.write(summary)
        if profile.get("website"):
            st.markdown(f"[Company website]({profile['website']})")

# ---------------------------------------------------------------------------
# Key numbers
# ---------------------------------------------------------------------------
m = st.columns(6)
m[0].metric(f"Return ({period})", f"{period_ret:+.1%}",
            help="How much the price moved over the selected period.")
m[1].metric("Volatility (yearly)", f"{ann_vol:.1%}" if pd.notna(ann_vol) else "—",
            help="How much the price usually swings in a year. Higher = bumpier ride.")
m[2].metric("Worst drop", f"{max_dd:.1%}",
            help="Biggest fall from a peak to a low during the period (max drawdown).")
m[3].metric("vs. 1-yr high", f"{last / hi52 - 1:.1%}",
            help=f"12-month closing range: {lo52:,.2f} to {hi52:,.2f}. 0% means the price is at its 1-year high.")
m[4].metric("Market cap", fmt_big(profile.get("marketCap")),
            help="Total value of all shares (price × shares outstanding).")
pe = profile.get("trailingPE")
m[5].metric("P/E ratio", f"{pe:,.1f}" if isinstance(pe, (int, float)) else "—",
            help="Price ÷ last 12 months' earnings per share. How many dollars investors pay for $1 of profit.")

# ---------------------------------------------------------------------------
# Plain-English quick read
# ---------------------------------------------------------------------------
reads = []
if pd.notna(ma50) and pd.notna(ma200):
    if last > ma50 > ma200:
        reads.append("📈 **Trend: up.** The price is above both its 50-day and 200-day averages.")
    elif last < ma50 < ma200:
        reads.append("📉 **Trend: down.** The price is below both its 50-day and 200-day averages.")
    else:
        reads.append("↔️ **Trend: mixed.** The price and its 50/200-day averages are crossing each other — no clear direction.")
if pd.notna(rsi_now):
    if rsi_now >= 70:
        reads.append(f"🔥 **Momentum: stretched ({rsi_now:.0f}).** RSI above 70 often means the stock has run up fast.")
    elif rsi_now <= 30:
        reads.append(f"🧊 **Momentum: washed out ({rsi_now:.0f}).** RSI below 30 often means heavy recent selling.")
    else:
        reads.append(f"⚖️ **Momentum: neutral ({rsi_now:.0f}).** RSI is between 30 and 70.")
if pd.notna(var_hist):
    reads.append(f"🛡️ **Risk:** on a typical bad day (worst {100 - conf}% of days), a **${position:,.0f}** position "
                 f"lost about **${var_hist * position:,.0f}** ({var_hist:.1%}) or more.")
if pd.notna(ann_vol):
    tone = "calm" if ann_vol < 0.2 else "moderate" if ann_vol < 0.35 else "very bumpy"
    reads.append(f"🌊 **Volatility:** {ann_vol:.0%} a year — a {tone} ride compared with the S&P 500's long-run ~15–20%.")
import re as _re
reads_html = "".join("<li>" + _re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", r) + "</li>" for r in reads)
st.markdown(f"<div class='readbox'><b>Quick read</b><ul>{reads_html}</ul></div>", unsafe_allow_html=True)
st.caption("These are rule-based readings of past prices, not predictions or advice.")

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
t_price, t_mom, t_risk, t_data, t_help = st.tabs(
    ["📈 Price & trend", "🧭 Momentum", "🛡️ Risk", "🗂️ Data", "📘 How to read this"]
)

with t_price:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.76, 0.24], vertical_spacing=0.03)
    if chart_style == "Candles" and {"Open", "High", "Low"}.issubset(data.columns):
        fig.add_trace(go.Candlestick(x=data.index, open=data["Open"], high=data["High"], low=data["Low"],
                                     close=data["Close"], name="Price",
                                     increasing_line_color=UP, decreasing_line_color=DOWN), row=1, col=1)
    else:
        fig.add_trace(go.Scatter(x=data.index, y=data["Close"], name="Close", line=dict(color=ACCENT, width=2),
                                 fill="tozeroy", fillcolor="rgba(79,139,249,0.08)"), row=1, col=1)
    ma_cols = {"20-day": ("MA20", "#F59E0B"), "50-day": ("MA50", "#A855F7"), "200-day": ("MA200", "#14B8A6")}
    for lbl in show_ma:
        col, color = ma_cols[lbl]
        fig.add_trace(go.Scatter(x=data.index, y=data[col], name=f"{lbl} avg", line=dict(color=color, width=1.4)), row=1, col=1)
    if show_bb:
        fig.add_trace(go.Scatter(x=data.index, y=data["BB_Upper"], name="Upper band",
                                 line=dict(color="rgba(239,68,68,.6)", dash="dot")), row=1, col=1)
        fig.add_trace(go.Scatter(x=data.index, y=data["BB_Lower"], name="Lower band",
                                 line=dict(color="rgba(34,197,94,.6)", dash="dot"),
                                 fill="tonexty", fillcolor="rgba(128,128,128,.06)"), row=1, col=1)
    if "Volume" in data.columns:
        vcol = np.where(data["Close"].diff().fillna(0) >= 0, "rgba(34,197,94,.55)", "rgba(239,68,68,.55)")
        fig.add_trace(go.Bar(x=data.index, y=data["Volume"], name="Volume", marker_color=vcol, showlegend=False), row=2, col=1)
    lo_y, hi_y = float(data["Close"].min()), float(data["Close"].max())
    pad = (hi_y - lo_y) * 0.08 or hi_y * 0.05
    fig.update_yaxes(range=[lo_y - pad, hi_y + pad], row=1, col=1, title_text=currency)
    fig.update_yaxes(title_text="Volume", row=2, col=1)
    fig.update_layout(height=560, margin=dict(l=10, r=10, t=10, b=10), hovermode="x unified",
                      xaxis_rangeslider_visible=False, legend=dict(orientation="h", y=1.04, x=0))
    st.plotly_chart(fig, width="stretch")
    st.caption("Moving averages smooth out daily noise. When the 50-day line sits above the 200-day line, "
               "the medium-term trend is up (a “golden cross”); below it, the trend is down (a “death cross”). "
               "Green volume bars are up days, red are down days.")

with t_mom:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**RSI — is the move stretched?**")
        f = go.Figure()
        f.add_hrect(y0=70, y1=100, fillcolor=DOWN, opacity=0.08, line_width=0)
        f.add_hrect(y0=0, y1=30, fillcolor=UP, opacity=0.08, line_width=0)
        f.add_trace(go.Scatter(x=data.index, y=data["RSI"], name="RSI", line=dict(color=ACCENT)))
        for y in (30, 70):
            f.add_hline(y=y, line_dash="dot", opacity=0.5)
        f.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), yaxis_range=[0, 100], showlegend=False)
        st.plotly_chart(f, width="stretch")
        st.caption("RSI runs from 0 to 100. Above 70 (red zone) = rose fast, may cool off. "
                   "Below 30 (green zone) = fell fast, may bounce. It measures speed, not value.")
    with c2:
        st.markdown("**MACD — is momentum building or fading?**")
        f = go.Figure()
        f.add_trace(go.Bar(x=data.index, y=data["Hist"], name="Histogram",
                           marker_color=np.where(data["Hist"] >= 0, "rgba(34,197,94,.6)", "rgba(239,68,68,.6)")))
        f.add_trace(go.Scatter(x=data.index, y=data["MACD"], name="MACD", line=dict(color=ACCENT)))
        f.add_trace(go.Scatter(x=data.index, y=data["Signal"], name="Signal", line=dict(color="#F59E0B", dash="dot")))
        f.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=1.1))
        st.plotly_chart(f, width="stretch")
        st.caption("When the blue MACD line crosses above the orange signal line (bars turn green), "
                   "upward momentum is strengthening; crossing below means it is weakening.")

with t_risk:
    r1, r2, r3 = st.columns(3)
    r1.metric(f"1-day VaR ({conf}%)", f"{var_hist:.2%}" if pd.notna(var_hist) else "—",
              help="Historical Value at Risk: the loss exceeded on only the worst days.")
    if pd.notna(var_hist):
        r1.caption(f"≈ **${var_hist * position:,.0f}** on a ${position:,.0f} position")
    r2.metric("Expected shortfall (CVaR)", f"{cvar:.2%}" if pd.notna(cvar) else "—",
              help="The average loss on the days that were worse than VaR.")
    if pd.notna(cvar):
        r2.caption(f"≈ **${cvar * position:,.0f}** average loss on those bad days")
    garch_vol = np.nan
    if len(returns) >= 100:
        try:
            res = arch_model(returns * 100, vol="Garch", p=1, q=1, rescale=False).fit(disp="off")
            fc = res.forecast(horizon=5).variance.iloc[-1]
            garch_daily = np.sqrt(fc.values) / 100
            garch_vol = float(garch_daily.mean() * np.sqrt(252))
        except Exception:
            garch_daily = None
    else:
        garch_daily = None
    r3.metric("GARCH volatility outlook", f"{garch_vol:.1%} / yr" if pd.notna(garch_vol) else "—",
              (f"{garch_vol - ann_vol:+.1%} vs. recent average" if pd.notna(garch_vol) and pd.notna(ann_vol) else
               "Needs 100+ trading days"), delta_color="inverse",
              help="A GARCH(1,1) model forecasts the next 5 days of volatility from how volatility has clustered.")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**How often do big daily moves happen?**")
        f = go.Figure()
        f.add_trace(go.Histogram(x=returns * 100, nbinsx=60, marker_color=ACCENT, opacity=0.8, name="Daily returns"))
        if pd.notna(var_hist):
            f.add_vline(x=-var_hist * 100, line_color=DOWN, line_dash="dash",
                        annotation_text=f"VaR {conf}%", annotation_position="top left")
        f.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="Daily return (%)",
                        yaxis_title="Number of days", showlegend=False)
        st.plotly_chart(f, width="stretch")
        st.caption("Each bar counts days with a given gain or loss. Days left of the red line are the "
                   f"worst {100 - conf}% — that cut-off is the VaR.")
    with c2:
        st.markdown("**Drawdown — how far below its last peak?**")
        f = go.Figure()
        f.add_trace(go.Scatter(x=drawdown.index, y=drawdown * 100, fill="tozeroy",
                               line=dict(color=DOWN), fillcolor="rgba(239,68,68,.18)", name="Drawdown"))
        f.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="% below peak", showlegend=False)
        st.plotly_chart(f, width="stretch")
        st.caption("0% means the price is at a new high. The deepest point is the worst drop an investor "
                   "who bought at the top would have sat through.")

    if garch_daily is not None:
        st.markdown("**GARCH forecast: expected daily swing for the next 5 trading days**")
        st.dataframe(pd.DataFrame({"Day": [f"Day {i}" for i in range(1, 6)],
                                   "Expected daily move (±)": [f"{v:.2%}" for v in garch_daily],
                                   f"On ${position:,.0f}": [f"±${v * position:,.0f}" for v in garch_daily]}),
                     hide_index=True, width="stretch")

with t_data:
    show = data[[c for c in ["Open", "High", "Low", "Close", "Volume", "MA50", "MA200", "RSI"] if c in data.columns]]
    st.dataframe(show.sort_index(ascending=False).round(2), width="stretch", height=420)
    st.download_button("⬇️ Download this data (CSV)", show.to_csv().encode(), file_name=f"{ticker}_prices.csv",
                       mime="text/csv")

with t_help:
    st.markdown(
        """
| Term | Plain-English meaning |
|---|---|
| **Moving average** | The average closing price over the last 20, 50 or 200 trading days. Smooths out noise to show the trend. |
| **Bollinger Bands** | A channel two standard deviations around the 20-day average. Price near the top band = high relative to recent range. |
| **RSI** | Speed of recent moves on a 0–100 scale. Above 70 = stretched up, below 30 = stretched down. |
| **MACD** | Difference between a fast (12-day) and slow (26-day) average. Crossing its signal line hints at a momentum shift. |
| **Volatility** | How much the price typically swings, scaled to a year. 15–20% is normal for the overall US market. |
| **Max drawdown** | The largest peak-to-low fall in the period. |
| **VaR** | Value at Risk: the daily loss that was exceeded only on the worst days (e.g. worst 5% at 95%). |
| **CVaR** | Expected shortfall: the *average* loss on those worst days — what a bad day really looks like. |
| **GARCH(1,1)** | A model that captures “volatility clustering”: calm days follow calm days, wild days follow wild days. Used to forecast near-term volatility. |
| **P/E ratio** | Price ÷ earnings per share. Higher means investors pay more for each dollar of profit, usually expecting growth. |
"""
    )
    st.caption("Built with Python, Streamlit, yfinance, Plotly and the arch package. Prices are adjusted for splits and dividends.")
