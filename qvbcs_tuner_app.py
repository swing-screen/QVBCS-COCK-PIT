import math
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="QVBCS 6-Dial Tuner", page_icon="🎛️", layout="wide")


def check_password() -> bool:
    expected_pw = st.secrets.get("APP_PASSWORD", "")
    if not expected_pw:
        st.error("APP_PASSWORD is not set in Streamlit Secrets.")
        st.stop()

    if st.session_state.get("qvbcs_unlocked", False):
        return True

    st.subheader("🔒 QVBCS 6-Dial Tuner Locked")
    with st.form("qvbcs_login_form"):
        entered_pw = st.text_input("Enter Access Password", type="password")
        submitted = st.form_submit_button("Unlock App")

    if submitted:
        if entered_pw == expected_pw:
            st.session_state["qvbcs_unlocked"] = True
            st.rerun()
        else:
            st.error("Incorrect password.")

    return False


if not check_password():
    st.stop()


# Low-priced / distorted tickers removed; keep liquid mid/large-cap & high-beta names
DEFAULT_TICKERS = [
    "CRWD", "CRWV", "SNDK", "PLTR", "AMD", "MSTR", "NVDA", "ORCL", "PANW", "ANET",
    "MU", "OKLO", "IWM", "SPY", "QQQ", "TLT", "XLF", "XOP", "USO",
    "IBOT", "NLR", "META", "ASML", "MSFT", "TSM", "LRCX", "ADBE", "GOOG", "AMZN",
    "TSLA", "ZBRA", "DELL", "OXY", "COP", "CVX", "VLO", "NEM",
    "EADSF", "FIX", "AVAV", "KTOS", "SYM", "RCL",
    "UBER", "JNJ", "WMT", "MCD", "EAT", "YUM",
    "GIS", "TSN", "SBUX", "DG", "QSR", "DIS", "AMAT", "WDC", "ETN", "GEV",
    "VST", "TLN", "CEG", "CAT", "PFE", "HOOD", "AAPL", "ARM", "COIN", "SPCX",
    "RKLB", "NBIS", "INTC", "SNOW", "SPX",
    "GLD", "DXYZ", "CSCO", "IEF", "MPC", "XME", "OIH", "XLE", "KRE", "ZS",
    "LULU", "MRVL", "QCOM", "SMCI", "LLY", "NKE", "XRT", "IBB", "XBI", "COST",
    "LITE", "STX", "SNPS", "NXPI", "ALAB", "MPWR", "VRTX", "ROP", "MELI", "MCHP",
    "FANG", "APP", "AVGO", "MRNA", "SOXL", "EWZ", "ANT", "SMH", "BABA",
]


def flatten_cols(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]
    return df


def compute_rsi(s: pd.Series, period: int = 14) -> pd.Series:
    delta = s.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def snap_strike(raw_price: float, spot: float) -> float:
    """Round raw target strike up to the nearest standard option strike increment."""
    step = 0.5 if spot < 50 else 1.0
    return round(math.ceil(raw_price / step) * step, 2)


@st.cache_data(ttl=300)
def load_ticker_data(tickers: tuple[str, ...], period: str = "2y") -> dict[str, pd.DataFrame]:
    data = {}
    for sym in tickers:
        try:
            df = yf.download(
                sym,
                period=period,
                interval="1d",
                progress=False,
                auto_adjust=True,
                multi_level_index=False,
            )
            df = flatten_cols(df)
            if df.empty or len(df) < 35:
                continue
            df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
            df["RSI14"] = compute_rsi(df["Close"], 14)
            df["RET_PCT"] = df["Close"].pct_change() * 100.0
            # 20-day annualized realized volatility (%) as a chart-based IV proxy
            df["HV20_PCT"] = df["Close"].pct_change().rolling(20).std() * np.sqrt(252) * 100.0
            data[sym] = df
        except Exception:
            continue
    return data


def build_live_snapshot(
    data: dict[str, pd.DataFrame],
    flush_rsi_max: float,
    pop_window: int,
    pop_min_pct: float,
    pop_max_pct: float,
    min_spot: float,
    min_hv_pct: float,
    require_below_ema20: bool,
    otm_pct: float,
    spread_width: float = 5.0,
) -> pd.DataFrame:
    live_rows = []
    for sym, df in data.items():
        if len(df) < pop_window + 2:
            continue
        last = df.iloc[-1]
        prior_win = df.iloc[-(pop_window + 1) : -1]

        spot = float(last["Close"])
        hv20 = float(last["HV20_PCT"]) if pd.notna(last["HV20_PCT"]) else 0.0
        if spot < min_spot or hv20 < min_hv_pct:
            continue

        ema20 = float(last["EMA20"])
        rsi_now = float(last["RSI14"]) if pd.notna(last["RSI14"]) else np.nan
        pop_now = float(last["RET_PCT"]) if pd.notna(last["RET_PCT"]) else 0.0

        short_k = snap_strike(spot * (1.0 + otm_pct / 100.0), spot)
        long_k = round(short_k + spread_width, 2)

        had_flush = (prior_win["RSI14"] <= flush_rsi_max).any()
        pop_ok = pop_min_pct <= pop_now <= pop_max_pct
        trend_ok = (spot < ema20) if require_below_ema20 else True

        if had_flush and pop_ok and trend_ok:
            status = "ACTIVE SIGNAL"
        elif had_flush and pop_now > pop_max_pct and trend_ok:
            status = "SKIP (Squeeze > Max Pop)"
        elif had_flush and trend_ok:
            status = "WATCH (Waiting for Pop)"
        elif pd.notna(rsi_now) and rsi_now <= flush_rsi_max:
            status = "FLUSHING (Oversold)"
        else:
            status = "WAIT"

        live_rows.append({
            "Ticker": sym,
            "Status": status,
            "Spot": round(spot, 2),
            "HV20 %": round(hv20, 1),
            "Rec Spread": f"{short_k:.1f} / {long_k:.1f} C",
            "Short Strike": short_k,
            "Long Strike": long_k,
            "EMA20": round(ema20, 2),
            "RSI14": round(rsi_now, 1) if pd.notna(rsi_now) else None,
            "Today %": round(pop_now, 2),
        })

    df_live = pd.DataFrame(live_rows)
    if not df_live.empty:
        order = {
            "ACTIVE SIGNAL": 0,
            "WATCH (Waiting for Pop)": 1,
            "FLUSHING (Oversold)": 2,
            "SKIP (Squeeze > Max Pop)": 3,
            "WAIT": 4,
        }
        df_live["_sort"] = df_live["Status"].map(order).fillna(5)
        df_live = df_live.sort_values(["_sort", "Ticker"]).drop(columns=["_sort"])
    return df_live


def run_six_dial_scan(
    data: dict[str, pd.DataFrame],
    flush_rsi_max: float,
    pop_window: int,
    pop_min_pct: float,
    pop_max_pct: float,
    min_spot: float,
    min_hv_pct: float,
    require_below_ema20: bool,
    otm_pct: float,
    exit_day: int,
    bars_back: int,
    spread_width: float = 5.0,
) -> pd.DataFrame:
    rows = []
    for sym, df in data.items():
        start_i = max(20, len(df) - bars_back)

        for i in range(start_i, len(df)):
            row = df.iloc[i]
            win = df.iloc[max(0, i - pop_window) : i]
            if win.empty or pd.isna(row["RSI14"]) or pd.isna(row["EMA20"]) or pd.isna(row["RET_PCT"]):
                continue

            spot = float(row["Close"])
            hv20 = float(row["HV20_PCT"]) if pd.notna(row["HV20_PCT"]) else 0.0
            if spot < min_spot or hv20 < min_hv_pct:
                continue

            had_flush = (win["RSI14"] <= flush_rsi_max).any()
            pop_val = float(row["RET_PCT"])
            pop_ok = pop_min_pct <= pop_val <= pop_max_pct
            trend_ok = (spot < float(row["EMA20"])) if require_below_ema20 else True

            if not (had_flush and pop_ok and trend_ok):
                continue

            short_k = snap_strike(spot * (1.0 + otm_pct / 100.0), spot)
            long_k = round(short_k + spread_width, 2)
            fwd = df.iloc[i + 1 : min(len(df), i + 11)]

            def cushion_at(k: int):
                sub = fwd.iloc[:k]
                if sub.empty:
                    return np.nan
                max_hi = float(sub["High"].max())
                return round(((short_k - max_hi) / short_k) * 100.0, 1)

            rows.append({
                "Ticker": sym,
                "Date": df.index[i].strftime("%Y-%m-%d"),
                "Spot": round(spot, 2),
                "HV20 %": round(hv20, 1),
                "Rec Spread": f"{short_k:.1f} / {long_k:.1f} C",
                "Short Strike": short_k,
                "Long Strike": long_k,
                "RSI14": round(float(row["RSI14"]), 1),
                "Pop %": round(pop_val, 2),
                f"Day {exit_day} Cushion %": cushion_at(min(exit_day, len(fwd))),
                "Day 7 Cushion %": cushion_at(min(7, len(fwd))),
                "Day 10 Cushion %": cushion_at(min(10, len(fwd))),
                "EMA20": round(float(row["EMA20"]), 2),
            })

    return pd.DataFrame(rows)


st.title("🎛️ QVBCS 6-Dial Parameter Tuner")
st.caption("Locked Baseline: RSI ≤ 28 | Pop 3.0%–8.5% | Below EMA20 | 10.5% OTM | 3-Day Exit | Spot ≥ $25")

with st.sidebar:
    st.subheader("6 Core Dials (Crystallized)")
    flush_rsi_max = st.slider("Dial 1: Prior Flush RSI14 ≤", 20.0, 45.0, 28.0, 1.0)
    pop_window = st.slider("Dial 2: Pop Lookback (Days)", 1, 5, 3)
    pop_min_pct, pop_max_pct = st.slider("Dial 3: Pop Day Gain Range (%)", 0.5, 20.0, (3.0, 8.5), 0.5)
    require_below_ema20 = st.checkbox("Dial 4: Price Below EMA20", value=True)
    otm_pct = st.slider("Dial 5: Short Strike % OTM", 1.0, 15.0, 10.5, 0.5)
    exit_day = st.slider("Dial 6: Target Exit (Days)", 2, 5, 3)

    st.divider()
    min_spot = st.number_input("Min Stock Price ($)", min_value=0.0, max_value=200.0, value=25.0, step=5.0)
    min_hv_pct = st.number_input("Min 20d Volatility / IV Proxy (%)", min_value=0.0, max_value=200.0, value=0.0, step=5.0)
    bars_back = st.selectbox("Backtest Window (Trading Days)", [14, 30, 60, 126, 252], index=3)
    tickers_txt = st.text_area("Tickers", ", ".join(DEFAULT_TICKERS), height=90)
    tickers = tuple(t.strip().upper() for t in tickers_txt.split(",") if t.strip())

data = load_ticker_data(tickers, period="2y")

# ---------------------------------------------------------
# SECTION 1: LIVE SPOT & RECOMMENDED STRIKES
# ---------------------------------------------------------
st.subheader("1. Live Watchlist — Spot Price & Recommended Strikes")
df_live = build_live_snapshot(
    data=data,
    flush_rsi_max=flush_rsi_max,
    pop_window=pop_window,
    pop_min_pct=pop_min_pct,
    pop_max_pct=pop_max_pct,
    min_spot=min_spot,
    min_hv_pct=min_hv_pct,
    require_below_ema20=require_below_ema20,
    otm_pct=otm_pct,
)
if not df_live.empty:
    st.dataframe(df_live, use_container_width=True, hide_index=True)

st.divider()

# ---------------------------------------------------------
# SECTION 2: HISTORICAL SIGNAL & HORIZON BACKTEST
# ---------------------------------------------------------
st.subheader("2. Historical Signal Scan & Forward Cushion")
df_out = run_six_dial_scan(
    data=data,
    flush_rsi_max=flush_rsi_max,
    pop_window=pop_window,
    pop_min_pct=pop_min_pct,
    pop_max_pct=pop_max_pct,
    min_spot=min_spot,
    min_hv_pct=min_hv_pct,
    require_below_ema20=require_below_ema20,
    otm_pct=otm_pct,
    exit_day=exit_day,
    bars_back=bars_back,
)

if df_out.empty:
    st.info("No historical signals hit all active dials in this window. Widen the Backtest Window or ease one dial to see more samples.")
else:
    exit_col = f"Day {exit_day} Cushion %"
    c1, c2, c3 = st.columns(3)
    c1.metric("Signals Matched", len(df_out))
    c2.metric(f"Avg Day {exit_day} Cushion", f"{df_out[exit_col].mean():.1f}%" if df_out[exit_col].notna().any() else "N/A")
    c3.metric("Avg Day 7 Cushion", f"{df_out['Day 7 Cushion %'].mean():.1f}%" if df_out["Day 7 Cushion %"].notna().any() else "N/A")

    display_df = df_out.sort_values("Date", ascending=False)
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    st.download_button(
        "Download Full Data CSV",
        display_df.to_csv(index=False).encode("utf-8"),
        file_name="qvbcs_6dial_data.csv",
        mime="text/csv",
    )
