# app.py
import datetime as dt
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import yfinance as yf


st.set_page_config(page_title="Stock peer analysis", page_icon="📈", layout="wide")

st.markdown(
    """
    <style>
      .block-container { padding-top: 1.5rem; padding-bottom: 2.5rem; }
      .stMetric { background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.06);
                  padding: 0.8rem; border-radius: 14px; }
      .muted { opacity: 0.8; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Stock peer analysis")
st.caption("Easily compare stocks against others in their peer group.")


@dataclass
class Horizon:
    label: str
    days: int


HORIZONS: List[Horizon] = [
    Horizon("1 Month", 30),
    Horizon("3 Months", 92),
    Horizon("6 Months", 183),
    Horizon("1 Year", 365),
    Horizon("5 Years", 365 * 5),
    Horizon("10 Years", 365 * 10),
    Horizon("20 Years", 365 * 20),
]


def sanitize_tickers(raw: List[str]) -> List[str]:
    seen = set()
    out = []
    for t in raw:
        t2 = (t or "").strip().upper()
        if not t2 or t2 in seen:
            continue
        seen.add(t2)
        out.append(t2)
    return out


@st.cache_data(show_spinner=False, ttl=60 * 60)
def fetch_adj_close(tickers: Tuple[str, ...], start: dt.date, end: dt.date) -> pd.DataFrame:
    if not tickers:
        return pd.DataFrame()

    df = yf.download(
        tickers=list(tickers),
        start=start,
        end=end + dt.timedelta(days=1),
        auto_adjust=False,
        progress=False,
        group_by="column",
        threads=True,
        interval="1d",
    )

    if df.empty:
        return pd.DataFrame()

    if isinstance(df.columns, pd.MultiIndex):
        if ("Adj Close" in df.columns.get_level_values(0)):
            prices = df["Adj Close"].copy()
        else:
            prices = df["Close"].copy()
    else:
        col = "Adj Close" if "Adj Close" in df.columns else "Close"
        prices = df[[col]].copy()
        prices.columns = [tickers[0]]

    prices = prices.dropna(how="all")
    prices.index = pd.to_datetime(prices.index)
    return prices


def to_daily_calendar(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Make sure we have a row for EVERY calendar day.
    Weekends/holidays get forward-filled from last trading day.
    """
    if prices.empty:
        return prices

    prices = prices.sort_index()

    full_range = pd.date_range(
        start=prices.index.min().normalize(),
        end=prices.index.max().normalize(),
        freq="D",
    )

    daily = prices.reindex(full_range).ffill()
    daily.index.name = "Date"
    return daily


def normalize_prices(prices: pd.DataFrame) -> pd.DataFrame:
    norm = prices.copy()
    for c in norm.columns:
        s = norm[c].dropna()
        if s.empty:
            norm[c] = np.nan
            continue
        norm[c] = norm[c] / s.iloc[0]
    return norm


def compute_returns(prices: pd.DataFrame) -> pd.Series:
    rets = {}
    for c in prices.columns:
        s = prices[c].dropna()
        if len(s) < 2:
            rets[c] = np.nan
        else:
            rets[c] = float(s.iloc[-1] / s.iloc[0] - 1.0)
    return pd.Series(rets).sort_values(ascending=False)


def fmt_pct(x: float) -> str:
    if pd.isna(x):
        return "—"
    return f"{x*100:.1f}%"


with st.sidebar:
    st.subheader("Stock tickers")
    default = ["AAPL", "MSFT", "GOOGL", "NVDA", "AMZN", "TSLA", "META"]
    tickers_in = st.multiselect(
        " ",
        options=sorted(set(default + ["SPY", "QQQ", "NFLX", "AMD", "INTC", "CRM", "ORCL", "AVGO"])),
        default=default,
        help="Pick multiple tickers to compare.",
    )
    tickers = sanitize_tickers(tickers_in)

    st.subheader("Time horizon")
    horizon_label = st.radio(
        " ",
        [h.label for h in HORIZONS],
        index=2,
        horizontal=True,
        label_visibility="collapsed",
    )
    horizon_days = next(h.days for h in HORIZONS if h.label == horizon_label)

    st.divider()
    st.caption("Data source: Yahoo Finance via yfinance")


if len(tickers) < 2:
    st.warning("Select at least **2** tickers to compare.")
    st.stop()

end_date = dt.date.today()
start_date = end_date - dt.timedelta(days=horizon_days)

with st.spinner("Fetching price data…"):
    prices = fetch_adj_close(tuple(tickers), start_date, end_date)

if prices.empty:
    st.error("No price data returned. Try different tickers or a shorter horizon.")
    st.stop()

prices = prices.dropna(axis=1, how="all")
if prices.shape[1] < 2:
    st.error("Not enough valid tickers with data for this horizon.")
    st.stop()

# ✅ Make it daily calendar (every day exists)
prices_daily = to_daily_calendar(prices)

norm = normalize_prices(prices_daily)
returns = compute_returns(prices)  # returns based on trading days (original) is usually preferred

left, right = st.columns([1, 2.3], gap="large")

with left:
    st.markdown("#### Summary")

    best_ticker = returns.index[0] if len(returns) else None
    worst_ticker = returns.index[-1] if len(returns) else None

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Best stock**")
        st.metric(label=best_ticker or "—", value=best_ticker or "—", delta=fmt_pct(returns.get(best_ticker)))
    with c2:
        st.markdown("**Worst stock**")
        st.metric(label=worst_ticker or "—", value=worst_ticker or "—", delta=fmt_pct(returns.get(worst_ticker)))

    st.markdown("#### Period returns")
    table = returns.rename("Return").to_frame()
    table["Return"] = table["Return"].map(lambda x: f"{x*100:.2f}%" if pd.notna(x) else "—")
    st.dataframe(table, use_container_width=True, height=360)

with right:
    st.markdown("#### Normalized price (daily ticks)")

    plot_df = (
        norm.reset_index()
        .melt(id_vars=["Date"], var_name="Ticker", value_name="Normalized")
        .dropna()
    )

    fig = px.line(
        plot_df,
        x="Date",
        y="Normalized",
        color="Ticker",
        labels={"Normalized": "Normalized price"},
        hover_data={"Normalized": ":.3f"},
    )

    fig.update_layout(
        template="plotly_dark",
        height=560,
        legend_title_text="Stock",
        margin=dict(l=10, r=10, t=10, b=10),
        hovermode="x unified",
    )

    # ✅ Force one tick per day
    fig.update_xaxes(
        title_text="Date",
        dtick="D1",          # daily ticks
        tickformat="%b %d",  # e.g., Feb 18
        tickangle=0,
        showgrid=True,
    )

    fig.update_yaxes(title_text="Normalized price")
    st.plotly_chart(fig, use_container_width=True)

st.markdown(
    "<div class='muted'>Daily axis ticks enabled. Weekends/holidays are forward-filled to keep a value for every calendar day.</div>",
    unsafe_allow_html=True,
)