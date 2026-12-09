import math
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="QVBCS 6-Dial & 4-Strategy Router", page_icon="🎛️", layout="wide")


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
def load_vix_series(period: str = "2y") -> pd.Series:
    try:
        vix_df = yf.download(
            "^VIX",
            period=period,
            interval="1d",
            progress=False,
            auto_adjust=True,
            multi_level_index=False,
        )
        vix_df = flatten_cols(vix_df)
        if vix_df.empty or "Close" not in vix_df.columns:
            return pd.Series(dtype=float)
        s = vix_df["Close"].copy()
        s.index = pd.to_datetime(s.index).normalize()
        return s
    except Exception:
        return pd.Series(dtype=float)


@st.cache_data(ttl=900)
def check_earnings_in_window(sym: str, max_dte: int = 45) -> str:
    """Flag if an upcoming earnings date falls inside the option DTE window."""
    try:
        t = yf.Ticker(sym)
        cal = t.calendar
        dates_found = []
        if isinstance(cal, dict):
            raw_ed = cal.get("Earnings Date")
            if isinstance(raw_ed, (list, tuple, pd.Index, pd.Series)):
                dates_found.extend(list(raw_ed))
            elif raw_ed is not None:
                dates_found.append(raw_ed)
        elif isinstance(cal, pd.DataFrame) and not cal.empty:
            if "Earnings Date" in cal.index:
                dates_found.extend(list(cal.loc["Earnings Date"].dropna().values))

        today = pd.Timestamp.now(tz=None).normalize()
        cutoff = today + pd.Timedelta(days=max_dte)
        for d in dates_found:
            dt = pd.to_datetime(d, errors="coerce")
            if pd.notna(dt):
                dt_norm = dt.tz_localize(None).normalize() if getattr(dt, "tzinfo", None) else dt.normalize()
                if today <= dt_norm <= cutoff:
                    days_away = (dt_norm - today).days
                    return f"EARNINGS ({days_away}d)"
        return "Clear"
    except Exception:
        return "Unchecked"


@st.cache_data(ttl=300)
def load_ticker_data(tickers: tuple[str, ...], period: str = "2y") -> dict[str, pd.DataFrame]:
    vix_close = load_vix_series(period=period)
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
            if df.empty or len(df) < 55:
                continue
            df.index = pd.to_datetime(df.index).normalize()
            df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
            df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()
            df["BB_MID"] = df["Close"].rolling(20).mean()
            df["BB_STD"] = df["Close"].rolling(20).std()
            df["BB_UPPER"] = df["BB_MID"] + 2.0 * df["BB_STD"]
            df["RSI14"] = compute_rsi(df["Close"], 14)
            df["RET_PCT"] = df["Close"].pct_change() * 100.0
            df["HV20_PCT"] = df["Close"].pct_change().rolling(20).std() * np.sqrt(252) * 100.0
            if not vix_close.empty:
                df["VIX"] = vix_close.reindex(df.index, method="ffill")
            else:
                df["VIX"] = np.nan
            data[sym] = df
        except Exception:
            continue
    return data


def is_rejection_candle(curr: pd.Series, prev: pd.Series | None) -> bool:
    close_val = float(curr["Close"])
    open_val = float(curr["Open"]) if "Open" in curr and pd.notna(curr["Open"]) else close_val
    prev_close = float(prev["Close"]) if prev is not None and pd.notna(prev["Close"]) else close_val
    return (close_val < open_val) or (close_val < prev_close)


def is_flat_or_declining_ema(ema_series: pd.Series, idx: int, lookback: int = 3) -> bool:
    if idx < lookback:
        return True
    now_val = float(ema_series.iloc[idx])
    past_val = float(ema_series.iloc[idx - lookback])
    return now_val <= past_val * 1.001


def is_rising_ema(ema_series: pd.Series, idx: int, lookback: int = 3) -> bool:
    if idx < lookback:
        return False
    now_val = float(ema_series.iloc[idx])
    past_val = float(ema_series.iloc[idx - lookback])
    return now_val > past_val


def evaluate_bar_setups(df: pd.DataFrame, idx: int, vix_val: float, macro_shock: bool) -> dict:
    """Evaluate QVBCS (Setup A / Setup B) and 4-strategy regime router tags at bar idx."""
    row = df.iloc[idx]
    prev = df.iloc[idx - 1] if idx > 0 else None

    spot = float(row["Close"])
    ema20 = float(row["EMA20"])
    ema50 = float(row["EMA50"])
    bb_up = float(row["BB_UPPER"]) if pd.notna(row["BB_UPPER"]) else ema20 * 1.05
    rsi = float(row["RSI14"]) if pd.notna(row["RSI14"]) else np.nan
    pop_pct = float(row["RET_PCT"]) if pd.notna(row["RET_PCT"]) else 0.0

    regime = "HMR" if (macro_shock or (pd.notna(vix_val) and vix_val >= 20.0)) else "Neutral"
    rej = is_rejection_candle(row, prev)

    # Setup A (Overbought Fade): D-RSI > 60, price stretched above EMA20, rejection candle
    stretched_above_ema20 = (spot > ema20 * 1.02) or (spot >= bb_up * 0.99)
    setup_a = pd.notna(rsi) and (rsi > 60.0) and stretched_above_ema20 and rej

    # Setup B (Wave 2 EMA Rejection): D-RSI 42-55 + rejection candle at or below flat/declining EMA20 (and EMA50 / BB resistance)
    ema20_flat_or_down = is_flat_or_declining_ema(df["EMA20"], idx, lookback=3)
    at_or_below_ema20 = spot <= ema20 * 1.005
    near_ema50_or_bb = (abs(spot - ema50) / max(ema50, 1e-6) <= 0.025) or (spot >= bb_up * 0.98) or (spot <= ema20)
    setup_b = (
        pd.notna(rsi)
        and (42.0 <= rsi <= 55.0)
        and rej
        and ema20_flat_or_down
        and at_or_below_ema20
        and near_ema50_or_bb
    )

    # Guardrail: Never trigger QVBCS when D-RSI < 42
    qvbcs_valid = (pd.notna(rsi) and rsi >= 42.0) and (setup_a or setup_b)

    # 4-Strategy Regime Router
    if regime == "HMR" and qvbcs_valid:
        setup_tag = "Setup A (Overbought Fade)" if setup_a else "Setup B (Wave 2 EMA Rejection)"
        strategy = "QVBCS"
        dte_plan = "10–14 DTE | 3–7d Swing (50% GTC / Day 7–8 Cut)"
    elif regime == "HMR" and pd.notna(rsi) and rsi > 60.0:
        setup_tag = "HMR Overbought Rally (D-RSI > 60)"
        strategy = "BCVS"
        dte_plan = "30–45 DTE"
    elif regime == "HMR" and pd.notna(rsi) and (25.0 <= rsi <= 32.0):
        setup_tag = "HMR Oversold Capitulation (D-RSI 25–32)"
        strategy = "OS-BPVS"
        dte_plan = "30–45 DTE"
    elif regime == "Neutral" and pd.notna(rsi) and (45.0 <= rsi <= 58.0):
        rising_trend = is_rising_ema(df["EMA20"], idx, 3) and is_rising_ema(df["EMA50"], idx, 3)
        above_trend = (spot >= ema20 * 0.99) and (spot >= ema50 * 0.98)
        if rising_trend and above_trend:
            setup_tag = "Neutral Pullback Above Rising EMA20/50"
            strategy = "BPVS"
            dte_plan = "30–45 DTE"
        else:
            setup_tag = "Neutral RSI 45–58 (Trend Not Rising)"
            strategy = "WAIT"
            dte_plan = "—"
    else:
        setup_tag = "No Regime Match"
        strategy = "WAIT"
        dte_plan = "—"

    return {
        "regime": regime,
        "strategy": strategy,
        "setup_tag": setup_tag,
        "dte_plan": dte_plan,
        "qvbcs_signal": (regime == "HMR" and qvbcs_valid),
        "rsi": round(float(rsi), 1) if pd.notna(rsi) else np.nan,
        "pop_pct": round(pop_pct, 2),
        "ema20": round(ema20, 2),
        "ema50": round(ema50, 2),
    }


def build_live_snapshot(
    data: dict[str, pd.DataFrame],
    min_spot: float,
    min_hv_pct: float,
    otm_pct: float,
    macro_shock: bool,
    vix_override: float | None,
    spread_width: float = 5.0,
) -> pd.DataFrame:
    live_rows = []
    for sym, df in data.items():
        if len(df) < 55:
            continue
        idx = len(df) - 1
        last = df.iloc[idx]
        spot = float(last["Close"])
        hv20 = float(last["HV20_PCT"]) if pd.notna(last["HV20_PCT"]) else 0.0
        if spot < min_spot or hv20 < min_hv_pct:
            continue

        vix_val = vix_override if vix_override is not None else float(last.get("VIX", np.nan))
        ev = evaluate_bar_setups(df, idx, vix_val=vix_val, macro_shock=macro_shock)

        short_k = snap_strike(spot * (1.0 + otm_pct / 100.0), spot)
        long_k = round(short_k + spread_width, 2)

        earnings_flag = check_earnings_in_window(sym, max_dte=45) if ev["strategy"] == "OS-BPVS" else "—"

        live_rows.append({
            "Ticker": sym,
            "Strategy": ev["strategy"],
            "Regime": ev["regime"],
            "Setup / Trigger": ev["setup_tag"],
            "DTE / Swing Plan": ev["dte_plan"],
            "Earnings (≤45d)": earnings_flag,
            "Spot": round(spot, 2),
            "Rec Spread": f"{short_k:.1f} / {long_k:.1f} C",
            "Short Strike": short_k,
            "Long Strike": long_k,
            "RSI14": ev["rsi"],
            "Today %": ev["pop_pct"],
            "EMA20": ev["ema20"],
            "EMA50": ev["ema50"],
            "HV20 %": round(hv20, 1),
        })

    df_live = pd.DataFrame(live_rows)
    if not df_live.empty:
        order = {"QVBCS": 0, "BCVS": 1, "OS-BPVS": 2, "BPVS": 3, "WAIT": 4}
        df_live["_sort"] = df_live["Strategy"].map(order).fillna(5)
        df_live = df_live.sort_values(["_sort", "Ticker"]).drop(columns=["_sort"])
    return df_live


def run_qvbcs_swing_scan(
    data: dict[str, pd.DataFrame],
    min_spot: float,
    min_hv_pct: float,
    otm_pct: float,
    bars_back: int,
    macro_shock: bool,
    vix_override: float | None,
    spread_width: float = 5.0,
) -> pd.DataFrame:
    """Backtest QVBCS (10-14 DTE, $5 wide, 3-7d quick swing) with Day 3, Day 5, Day 7 cushion & highs."""
    rows = []
    for sym, df in data.items():
        start_i = max(50, len(df) - bars_back)
        for i in range(start_i, len(df)):
            row = df.iloc[i]
            if pd.isna(row["RSI14"]) or pd.isna(row["EMA20"]) or pd.isna(row["EMA50"]) or pd.isna(row["RET_PCT"]):
                continue

            spot = float(row["Close"])
            hv20 = float(row["HV20_PCT"]) if pd.notna(row["HV20_PCT"]) else 0.0
            if spot < min_spot or hv20 < min_hv_pct:
                continue

            vix_val = vix_override if vix_override is not None else float(row.get("VIX", np.nan))
            ev = evaluate_bar_setups(df, i, vix_val=vix_val, macro_shock=macro_shock)
            if not ev["qvbcs_signal"]:
                continue

            short_k = snap_strike(spot * (1.0 + otm_pct / 100.0), spot)
            long_k = round(short_k + spread_width, 2)
            fwd = df.iloc[i + 1 : min(len(df), i + 8)]

            def horizon_stats(k: int):
                sub = fwd.iloc[:k]
                if sub.empty:
                    return np.nan, np.nan
                max_hi = round(float(sub["High"].max()), 2)
                cush = round(((short_k - max_hi) / short_k) * 100.0, 1)
                return cush, max_hi

            c3, h3 = horizon_stats(min(3, len(fwd)))
            c5, h5 = horizon_stats(min(5, len(fwd)))
            c7, h7 = horizon_stats(min(7, len(fwd)))

            rows.append({
                "Ticker": sym,
                "Date": df.index[i].strftime("%Y-%m-%d"),
                "Regime": ev["regime"],
                "Setup": ev["setup_tag"],
                "Spot": round(spot, 2),
                "Rec Spread": f"{short_k:.1f} / {long_k:.1f} C",
                "Short Strike": short_k,
                "Long Strike": long_k,
                "RSI14": ev["rsi"],
                "Pop %": ev["pop_pct"],
                "Day 3 Cushion %": c3,
                "Day 3 High": h3,
                "Day 5 Cushion %": c5,
                "Day 5 High": h5,
                "Day 7 Cushion %": c7,
                "Day 7 High": h7,
                "Exit Rule": "50% GTC / Day 7–8 Cut",
                "EMA20": ev["ema20"],
                "EMA50": ev["ema50"],
            })

    return pd.DataFrame(rows)


st.title("🎛️ QVBCS Quick-Swing & 4-Strategy Regime Router")
st.caption("QVBCS (10–14 DTE | $5 Wide | 3–7d Swing, 50% GTC / Day 7–8 Cut) • Never triggers D-RSI < 42 • Router: QVBCS | BCVS | OS-BPVS | BPVS")

with st.sidebar:
    st.subheader("Macro Regime & Router Controls")
    vix_series = load_vix_series("2y")
    latest_vix = float(vix_series.iloc[-1]) if not vix_series.empty else np.nan
    use_vix_override = st.checkbox("Override Live VIX", value=False)
    vix_override_val = st.number_input("Manual VIX Value", min_value=8.0, max_value=90.0, value=22.0, step=0.5) if use_vix_override else None
    macro_shock = st.checkbox("Hawkish / High-Rate / Dollar Shock (Force HMR)", value=False)

    st.divider()
    st.subheader("QVBCS & Universe Filters")
    otm_pct = st.slider("Short Strike % OTM", 1.0, 15.0, 10.5, 0.5)
    min_spot = st.number_input("Min Stock Price ($)", min_value=0.0, max_value=500.0, value=25.0, step=5.0)
    min_hv_pct = st.number_input("Min 20d Volatility / IV Proxy (%)", min_value=0.0, max_value=200.0, value=0.0, step=5.0)
    bars_back = st.selectbox("Backtest Window (Trading Days)", [14, 30, 60, 126, 252], index=3)
    tickers_txt = st.text_area("Tickers", ", ".join(DEFAULT_TICKERS), height=90)
    tickers = tuple(t.strip().upper() for t in tickers_txt.split(",") if t.strip())

active_vix_display = f"{vix_override_val:.1f} (Override)" if use_vix_override and vix_override_val is not None else (f"{latest_vix:.1f}" if pd.notna(latest_vix) else "N/A")
st.info(f"Live VIX: **{active_vix_display}** | Regime Threshold: **VIX ≥ 20** (or Macro Shock toggle) = **HMR**, else **Neutral**.")

data = load_ticker_data(tickers, period="2y")

st.subheader("1. 4-Strategy Regime Router — Live Watchlist")
df_live = build_live_snapshot(
    data=data,
    min_spot=min_spot,
    min_hv_pct=min_hv_pct,
    otm_pct=otm_pct,
    macro_shock=macro_shock,
    vix_override=vix_override_val,
)
if not df_live.empty:
    st.dataframe(df_live, use_container_width=True, hide_index=True)
else:
    st.info("No tickers passed the active Spot / Volatility filters.")

st.divider()

st.subheader("2. QVBCS (10–14 DTE | 3–7d Swing) Historical Scan & Cushion")
df_out = run_qvbcs_swing_scan(
    data=data,
    min_spot=min_spot,
    min_hv_pct=min_hv_pct,
    otm_pct=otm_pct,
    bars_back=bars_back,
    macro_shock=macro_shock,
    vix_override=vix_override_val,
)

if df_out.empty:
    st.info("No historical QVBCS signals matched in this window under the active regime and D-RSI ≥ 42 filters.")
else:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("QVBCS Signals Matched", len(df_out))
    c2.metric("Avg Day 3 Cushion", f"{df_out['Day 3 Cushion %'].mean():.1f}%" if df_out["Day 3 Cushion %"].notna().any() else "N/A")
    c3.metric("Avg Day 5 Cushion", f"{df_out['Day 5 Cushion %'].mean():.1f}%" if df_out["Day 5 Cushion %"].notna().any() else "N/A")
    c4.metric("Avg Day 7 Cushion", f"{df_out['Day 7 Cushion %'].mean():.1f}%" if df_out["Day 7 Cushion %"].notna().any() else "N/A")

    display_df = df_out.sort_values("Date", ascending=False)
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    st.download_button(
        "Download QVBCS Swing CSV",
        display_df.to_csv(index=False).encode("utf-8"),
        file_name="qvbcs_4strategy_router_data.csv",
        mime="text/csv",
    )
