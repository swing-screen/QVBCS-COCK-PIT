import math
import hmac
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import yfinance as yf
from scipy.stats import norm

st.set_page_config(
    page_title="QVBCS Quick-Swing & 4-Strategy Regime Router",
    page_icon="🎛️",
    layout="wide",
)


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
        if hmac.compare_digest(entered_pw, expected_pw):
            st.session_state["qvbcs_unlocked"] = True
            st.rerun()
        else:
            st.error("Incorrect password.")
    return False


if not check_password():
    st.stop()


DEFAULT_TICKERS = [
    "AAPL", "ADBE", "ALAB", "AMAT", "AMD", "AMZN", "ANT", "APP", "ARM", "ASML",
    "AVAV", "AVGO", "B", "BABA", "CAT", "CEG", "COIN", "COHR", "COP", "COST",
    "CRWD", "CRWV", "CSCO", "CVX", "DAL", "DELL", "DG", "DIS", "DXYZ", "EAT",
    "ETN", "EWZ", "FANG", "FIX", "GDX", "GDXD", "GDXJ", "GDXW", "GEV", "GIS",
    "GLD", "GOOG", "HOOD", "IBB", "IBOT", "IEF", "INTC", "IREN", "JNJ", "KTOS",
    "LITE", "LLY", "LRCX", "LULU", "LUV", "MCD", "MCHP", "MELI", "META", "MPC",
    "MPWR", "MRNA", "MRVL", "MSFT", "MSTR", "MU", "NBIS", "NEM", "NKE", "NLR",
    "NOK", "NVDA", "NXPI", "OIH", "OKLO", "ORCL", "OXY", "PANW", "PFE", "PLTR",
    "QCOM", "QSR", "RCL", "RKLB", "ROP", "SBUX", "SMCI", "SMH", "SNDK", "SNOW",
    "SOXL", "SOXS", "SPCX", "STX", "SYM", "TER", "TLN", "TSLA", "TSM", "UBER",
    "VLO", "VRTX", "VST", "WDC", "WMT", "XBI", "XLE", "XME", "XRT", "YUM",
    "ZBRA", "ZS",
]

NON_EQUITY_SKIP = {
    "SPX", "USDCNH", "NZDUSD", "EURJPY", "EURGBP",
    "6MH5", "MCDH5", "M6EH5", "M6AM5", "CLK6",
}

STRATEGY_PRESETS = {
    "QVBCS": {
        "side": "call",
        "dte_range": (14, 21),
        "delta_range": (0.20, 0.35),
        "width": 5.0,
        "plan": "14–21 DTE | Quick Swing (50% GTC / Day 7–8 Cut)",
    },
    "BCVS": {
        "side": "call",
        "dte_range": (35, 45),
        "delta_range": (0.20, 0.30),
        "width": 5.0,
        "plan": "35–45 DTE | Bear Call Vertical",
    },
    "BPVS": {
        "side": "put",
        "dte_range": (21, 45),
        "delta_range": (0.20, 0.30),
        "width": 5.0,
        "plan": "21–45 DTE | Neutral Bull Put (RSI 42–55)",
    },
    "OS-BPVS": {
        "side": "put",
        "dte_range": (21, 45),
        "delta_range": (0.20, 0.35),
        "width": 5.0,
        "plan": "21–45 DTE | Oversold Bull Put (RSI ≤ 32)",
    },
}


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


def snap_strike(raw_price: float, spot: float, side: str = "call") -> float:
    step = 0.5 if spot < 50 else 1.0
    if side == "call":
        return round(math.ceil(raw_price / step) * step, 2)
    return round(math.floor(raw_price / step) * step, 2)


def bs_delta_theta(
    spot: float,
    strike: float,
    dte: int,
    iv: float,
    r: float = 0.042,
    side: str = "call",
) -> tuple[float, float]:
    if spot <= 0 or strike <= 0 or dte <= 0 or iv <= 0 or np.isnan(iv):
        return np.nan, np.nan
    t = max(dte / 365.0, 1e-5)
    sqrt_t = math.sqrt(t)
    d1 = (math.log(spot / strike) + (r + 0.5 * iv * iv) * t) / (iv * sqrt_t)
    d2 = d1 - iv * sqrt_t
    pdf_d1 = norm.pdf(d1)
    if side == "call":
        delta = float(norm.cdf(d1))
        theta_annual = -(spot * pdf_d1 * iv) / (2.0 * sqrt_t) - r * strike * math.exp(-r * t) * norm.cdf(d2)
    else:
        delta = float(abs(norm.cdf(d1) - 1.0))
        theta_annual = -(spot * pdf_d1 * iv) / (2.0 * sqrt_t) + r * strike * math.exp(-r * t) * norm.cdf(-d2)
    return round(delta, 2), round(theta_annual / 365.0, 3)


@st.cache_data(ttl=300)
def load_macro_series(symbol: str, period: str = "6mo") -> pd.Series:
    try:
        df = yf.download(
            symbol, period=period, interval="1d", progress=False, auto_adjust=True, multi_level_index=False
        )
        df = flatten_cols(df)
        if df.empty or "Close" not in df.columns:
            return pd.Series(dtype=float)
        s = pd.to_numeric(df["Close"], errors="coerce").dropna()
        s.index = pd.to_datetime(s.index).normalize()
        return s
    except Exception:
        return pd.Series(dtype=float)


@st.cache_data(ttl=300)
def load_four_macro_indicators() -> dict:
    oil = load_macro_series("CL=F", "6mo")
    dxy = load_macro_series("DX-Y.NYB", "6mo")
    vix = load_macro_series("^VIX", "2y")
    rates = load_macro_series("^TNX", "6mo")
    rate_symbol = "10Y (^TNX)"
    if rates.empty:
        rates = load_macro_series("^IRX", "6mo")
        rate_symbol = "3M (^IRX)"

    def _stats(s: pd.Series) -> tuple[float, float]:
        if s.empty:
            return np.nan, np.nan
        last_val = float(s.iloc[-1])
        chg_pct = ((last_val - float(s.iloc[-2])) / float(s.iloc[-2]) * 100.0) if len(s) >= 2 and float(s.iloc[-2]) != 0 else 0.0
        return last_val, chg_pct

    oil_val, oil_chg = _stats(oil)
    dxy_val, dxy_chg = _stats(dxy)
    vix_val, vix_chg = _stats(vix)
    rate_val, rate_chg = _stats(rates)

    return {
        "oil": {"label": "Crude Oil (CL=F)", "val": oil_val, "chg_pct": oil_chg, "series": oil},
        "dxy": {"label": "US Dollar (DXY)", "val": dxy_val, "chg_pct": dxy_chg, "series": dxy},
        "vix": {"label": "VIX (^VIX)", "val": vix_val, "chg_pct": vix_chg, "series": vix},
        "rate": {"label": rate_symbol, "val": rate_val, "chg_pct": rate_chg, "series": rates},
    }


def classify_four_macro_regime(
    macro: dict,
    oil_override: float | None = None,
    dxy_override: float | None = None,
    vix_override: float | None = None,
    rate_override: float | None = None,
    macro_shock: bool = False,
) -> tuple[str, float, dict[str, str]]:
    oil_v = oil_override if oil_override is not None else macro["oil"]["val"]
    dxy_v = dxy_override if dxy_override is not None else macro["dxy"]["val"]
    vix_v = vix_override if vix_override is not None else macro["vix"]["val"]
    rate_v = rate_override if rate_override is not None else macro["rate"]["val"]

    signals = {}
    scores = []

    if pd.notna(oil_v):
        if oil_v >= 85.0 or macro["oil"]["chg_pct"] >= 3.0:
            signals["oil"] = "HMR"
            scores.append(1.0)
        elif oil_v <= 68.0:
            signals["oil"] = "LMR"
            scores.append(-1.0)
        else:
            signals["oil"] = "NEUTRAL"
            scores.append(0.0)
    else:
        signals["oil"] = "N/A"

    if pd.notna(dxy_v):
        if dxy_v >= 105.0 or macro["dxy"]["chg_pct"] >= 0.8:
            signals["dxy"] = "HMR"
            scores.append(1.0)
        elif dxy_v <= 100.0:
            signals["dxy"] = "LMR"
            scores.append(-1.0)
        else:
            signals["dxy"] = "NEUTRAL"
            scores.append(0.0)
    else:
        signals["dxy"] = "N/A"

    if pd.notna(vix_v):
        if vix_v >= 20.0:
            signals["vix"] = "HMR"
            scores.append(1.0)
        elif vix_v <= 14.0:
            signals["vix"] = "LMR"
            scores.append(-1.0)
        else:
            signals["vix"] = "NEUTRAL"
            scores.append(0.0)
    else:
        signals["vix"] = "N/A"

    if pd.notna(rate_v):
        if rate_v >= 4.50 or macro["rate"]["chg_pct"] >= 3.0:
            signals["rate"] = "HMR"
            scores.append(1.0)
        elif rate_v <= 3.50:
            signals["rate"] = "LMR"
            scores.append(-1.0)
        else:
            signals["rate"] = "NEUTRAL"
            scores.append(0.0)
    else:
        signals["rate"] = "N/A"

    avg_score = float(np.mean(scores)) if scores else 0.0
    if macro_shock or avg_score >= 0.35:
        regime = "HMR"
    elif avg_score <= -0.35:
        regime = "LMR"
    else:
        regime = "NEUTRAL"
    return regime, avg_score, signals


@st.cache_data(ttl=300)
def load_risk_free_rate() -> float:
    irx = load_macro_series("^IRX", "5d")
    if not irx.empty:
        val = float(irx.iloc[-1])
        if 0 < val < 20:
            return val / 100.0
    return 0.042


@st.cache_data(ttl=300)
def load_ticker_data(tickers: tuple[str, ...], period: str = "2y") -> dict[str, pd.DataFrame]:
    vix_close = load_macro_series("^VIX", period=period)
    data = {}
    clean_syms = [s for s in tickers if s not in NON_EQUITY_SKIP]
    for sym in clean_syms:
        try:
            df = yf.download(
                sym, period=period, interval="1d", progress=False, auto_adjust=True, multi_level_index=False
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
            df["VIX"] = vix_close.reindex(df.index, method="ffill") if not vix_close.empty else np.nan
            data[sym] = df
        except Exception:
            continue
    return data


@st.cache_data(ttl=21600)
def load_monthly_rsi(sym: str) -> float:
    try:
        mdf = yf.download(
            sym, period="5y", interval="1mo", progress=False, auto_adjust=True, multi_level_index=False
        )
        mdf = flatten_cols(mdf)
        if mdf.empty or len(mdf) < 16 or "Close" not in mdf.columns:
            return np.nan
        rsi_m = compute_rsi(mdf["Close"], 14).dropna()
        return round(float(rsi_m.iloc[-1]), 1) if not rsi_m.empty else np.nan
    except Exception:
        return np.nan


@st.cache_data(ttl=21600)
def get_ticker_4pillar_health(sym: str) -> dict:
    out = {
        "earnings_txt": "Clear",
        "rd_txt": "N/A",
        "cash_txt": "N/A",
        "shares_txt": "N/A",
    }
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
        elif isinstance(cal, pd.DataFrame) and not cal.empty and "Earnings Date" in cal.index:
            dates_found.extend(list(cal.loc["Earnings Date"].dropna().values))

        today = pd.Timestamp.now(tz=None).normalize()
        future_eds = []
        for d in dates_found:
            dt = pd.to_datetime(d, errors="coerce")
            if pd.notna(dt):
                dt_norm = dt.tz_localize(None).normalize() if getattr(dt, "tzinfo", None) else dt.normalize()
                if dt_norm >= today:
                    future_eds.append(dt_norm)
        if future_eds:
            nxt = min(future_eds)
            days_away = int((nxt - today).days)
            out["earnings_txt"] = f"⚠️ {days_away}d ({nxt.strftime('%b %d')})" if days_away <= 45 else f"Clear ({days_away}d)"

        quote_type = getattr(t.fast_info, "quote_type", "") or ""
        if quote_type in {"ETF", "INDEX", "MUTUALFUND"}:
            out["rd_txt"] = "ETF"
            out["cash_txt"] = "ETF"
            out["shares_txt"] = "ETF"
            return out

        inc = t.quarterly_income_stmt
        cf = t.quarterly_cashflow
        bs = t.quarterly_balance_sheet

        def _series(df, names):
            if df is None or df.empty:
                return pd.Series(dtype=float)
            for n in names:
                if n in df.index:
                    s = pd.to_numeric(df.loc[n], errors="coerce").dropna()
                    if not s.empty:
                        return s
            return pd.Series(dtype=float)

        rev = _series(inc, ["Total Revenue", "Operating Revenue"])
        rd = _series(inc, ["Research And Development"])
        net_inc = _series(inc, ["Net Income", "Net Income Common Stockholders"])
        ocf = _series(cf, ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"])
        capex = _series(cf, ["Capital Expenditure", "Purchase Of PPE"])
        issuance = _series(cf, ["Issuance Of Capital Stock", "Common Stock Issuance"])
        cash_bal = _series(bs, ["Cash And Short Term Investments", "Cash Cash Equivalents And Short Term Investments"])
        shares = _series(bs, ["Ordinary Shares Number", "Share Issued"])
        if shares.empty:
            shares = _series(inc, ["Diluted Average Shares", "Basic Average Shares"])

        if not rd.empty and not rev.empty and float(rev.iloc[0]) > 0:
            out["rd_txt"] = f"{(float(rd.iloc[0]) / float(rev.iloc[0])) * 100.0:.1f}%"

        making_money = False
        if not ocf.empty:
            fcf = float(ocf.iloc[0]) - (abs(float(capex.iloc[0])) if not capex.empty else 0.0)
            making_money = fcf > 0
            if fcf >= 0:
                out["cash_txt"] = f"NET +{(fcf / float(rev.iloc[0])) * 100.0:.1f}%" if (not rev.empty and float(rev.iloc[0]) > 0) else f"NET +${fcf/1e6:,.0f}M"
            else:
                out["cash_txt"] = f"BURN ({float(cash_bal.iloc[0]) / abs(fcf):.1f}Q)" if (not cash_bal.empty and float(cash_bal.iloc[0]) > 0) else f"BURN (-${abs(fcf)/1e6:,.0f}M)"
        elif not net_inc.empty:
            ni = float(net_inc.iloc[0])
            making_money = ni > 0
            out["cash_txt"] = f"{'PROFIT' if ni > 0 else 'LOSS'} (${ni/1e6:,.0f}M)"

        if len(shares) >= 5 and float(shares.iloc[4]) > 0:
            sh_yoy = ((float(shares.iloc[0]) - float(shares.iloc[4])) / float(shares.iloc[4])) * 100.0
            issued_recent = (not issuance.empty) and (float(issuance.iloc[0]) > 0)
            if sh_yoy > 3.0 or (issued_recent and not making_money):
                out["shares_txt"] = f"⚠️ +{sh_yoy:.1f}%"
            elif sh_yoy < -0.5:
                out["shares_txt"] = f"Buyback {sh_yoy:.1f}%"
            else:
                out["shares_txt"] = f"{sh_yoy:+.1f}%"
    except Exception:
        pass
    return out


@st.cache_data(ttl=900)
def scan_best_expiry_greeks(
    sym: str, spot: float, side: str, dte_min: int, dte_max: int, delta_min: float, delta_max: float, width: float, r: float
) -> dict:
    empty_res = {"best_expiry": "—", "spread_str": "—", "delta": np.nan, "theta": np.nan, "opt_vol": 0}
    try:
        t = yf.Ticker(sym)
        expiries = t.options
        if not expiries:
            return empty_res
        today = pd.Timestamp.now(tz=None).normalize()
        candidates = []
        for exp in expiries:
            exp_dt = pd.to_datetime(exp, errors="coerce")
            if pd.isna(exp_dt):
                continue
            dte = int((exp_dt - today).days)
            if dte_min <= dte <= dte_max:
                candidates.append((dte, exp))
        if not candidates:
            return empty_res

        target_delta = 0.5 * (delta_min + delta_max)
        best_pick, best_score = None, float("inf")

        for dte, exp in candidates[:3]:
            chain = t.option_chain(exp)
            df = chain.calls if side == "call" else chain.puts
            if df is None or df.empty:
                continue
            df = df.copy()
            df["strike"] = pd.to_numeric(df["strike"], errors="coerce")
            df["impliedVolatility"] = pd.to_numeric(df["impliedVolatility"], errors="coerce")
            df["volume"] = pd.to_numeric(df.get("volume", 0), errors="coerce").fillna(0)
            chain_vol = int(df["volume"].sum())
            otm = df[df["strike"] >= spot * 1.01].sort_values("strike").head(15) if side == "call" else df[df["strike"] <= spot * 0.99].sort_values("strike", ascending=False).head(15)

            for _, r_opt in otm.iterrows():
                k = float(r_opt["strike"])
                iv = float(r_opt["impliedVolatility"])
                d_val, th_val = bs_delta_theta(spot, k, dte, iv, r=r, side=side)
                if np.isnan(d_val) or not (delta_min <= d_val <= delta_max):
                    continue
                long_k = round(k + width, 2) if side == "call" else round(max(0.5, k - width), 2)
                suffix = "C" if side == "call" else "P"
                dist = abs(d_val - target_delta)
                if dist < best_score:
                    best_score = dist
                    best_pick = {
                        "best_expiry": f"{pd.to_datetime(exp).strftime('%b %d')} ({dte}d)",
                        "spread_str": f"{k:.1f} / {long_k:.1f} {suffix}",
                        "delta": d_val,
                        "theta": th_val,
                        "opt_vol": chain_vol,
                    }
        if best_pick:
            return best_pick
        first_dte, first_exp = candidates[0]
        chain = t.option_chain(first_exp)
        df = chain.calls if side == "call" else chain.puts
        vol_sum = int(pd.to_numeric(df.get("volume", 0), errors="coerce").fillna(0).sum()) if df is not None else 0
        empty_res["best_expiry"] = f"{pd.to_datetime(first_exp).strftime('%b %d')} ({first_dte}d)"
        empty_res["opt_vol"] = vol_sum
        return empty_res
    except Exception:
        return empty_res


def is_rejection_candle(curr: pd.Series, prev: pd.Series | None) -> bool:
    close_val = float(curr["Close"])
    open_val = float(curr["Open"]) if "Open" in curr and pd.notna(curr["Open"]) else close_val
    prev_close = float(prev["Close"]) if prev is not None and pd.notna(prev["Close"]) else close_val
    return (close_val < open_val) or (close_val < prev_close)


def is_flat_or_declining_ema(ema_series: pd.Series, idx: int, lookback: int = 3) -> bool:
    if idx < lookback:
        return True
    return float(ema_series.iloc[idx]) <= float(ema_series.iloc[idx - lookback]) * 1.001


def is_rising_ema(ema_series: pd.Series, idx: int, lookback: int = 3) -> bool:
    if idx < lookback:
        return False
    return float(ema_series.iloc[idx]) > float(ema_series.iloc[idx - lookback])


def evaluate_bar_setups(df: pd.DataFrame, idx: int, regime: str) -> dict:
    row = df.iloc[idx]
    prev = df.iloc[idx - 1] if idx > 0 else None
    spot = float(row["Close"])
    ema20, ema50 = float(row["EMA20"]), float(row["EMA50"])
    bb_up = float(row["BB_UPPER"]) if pd.notna(row["BB_UPPER"]) else ema20 * 1.05
    rsi = float(row["RSI14"]) if pd.notna(row["RSI14"]) else np.nan
    pop_pct = float(row["RET_PCT"]) if pd.notna(row["RET_PCT"]) else 0.0

    rej = is_rejection_candle(row, prev)
    setup_a = pd.notna(rsi) and (rsi > 60.0) and ((spot > ema20 * 1.02) or (spot >= bb_up * 0.99)) and rej
    setup_b = (
        pd.notna(rsi) and (42.0 <= rsi <= 55.0) and rej
        and is_flat_or_declining_ema(df["EMA20"], idx, 3)
        and (spot <= ema20 * 1.005)
        and ((abs(spot - ema50) / max(ema50, 1e-6) <= 0.025) or (spot >= bb_up * 0.98) or (spot <= ema20))
    )
    qvbcs_valid = (pd.notna(rsi) and rsi >= 42.0) and (setup_a or setup_b)

    if regime == "HMR" and qvbcs_valid:
        strategy = "QVBCS"
    elif regime == "HMR" and pd.notna(rsi) and rsi > 60.0:
        strategy = "BCVS"
    elif pd.notna(rsi) and (25.0 <= rsi <= 32.0):
        strategy = "OS-BPVS"
    elif regime in {"NEUTRAL", "LMR"} and pd.notna(rsi) and (42.0 <= rsi <= 55.0) and is_rising_ema(df["EMA20"], idx, 3) and is_rising_ema(df["EMA50"], idx, 3) and (spot >= ema20 * 0.99) and (spot >= ema50 * 0.98):
        strategy = "BPVS"
    else:
        strategy = "WAIT"

    return {
        "regime": regime,
        "strategy": strategy,
        "dte_plan": STRATEGY_PRESETS[strategy]["plan"] if strategy in STRATEGY_PRESETS else "—",
        "qvbcs_signal": (regime == "HMR" and qvbcs_valid),
        "rsi": round(float(rsi), 1) if pd.notna(rsi) else np.nan,
        "pop_pct": round(pop_pct, 2),
    }


def render_top_dials(regime: str, macro_score: float, compass_angle: int, direction_label: str, sub_label: str):
    needle_deg = -65 if regime == "HMR" else (0 if regime == "NEUTRAL" else 65)
    regime_title = "HMR (HIGH MACRO REGIME)" if regime == "HMR" else ("LMR (LOW MACRO REGIME)" if regime == "LMR" else "NEUTRAL MACRO REGIME")
    regime_color = "#ff5a36" if regime == "HMR" else ("#38bdf8" if regime == "LMR" else "#eab308")

    html = f"""
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:18px;font-family:Inter,system-ui,sans-serif;color:#f1f5f9;">
      <div style="background:#111827;border:1px solid #1f2937;border-radius:12px;padding:16px;text-align:center;">
        <div style="font-size:13px;font-weight:700;letter-spacing:0.08em;color:#cbd5e1;margin-bottom:6px;">4-DRIVER MACRO REGIME DIAL</div>
        <svg viewBox="0 0 320 175" style="width:100%;max-width:340px;height:auto;">
          <defs>
            <linearGradient id="regGrad" x1="0%" y1="0%" x2="100%" y2="0%">
              <stop offset="0%" stop-color="#ef4444"/><stop offset="35%" stop-color="#f59e0b"/>
              <stop offset="68%" stop-color="#22c55e"/><stop offset="100%" stop-color="#38bdf8"/>
            </linearGradient>
          </defs>
          <path d="M 40 145 A 120 120 0 0 1 280 145" fill="none" stroke="url(#regGrad)" stroke-width="22" stroke-linecap="round"/>
          <text x="24" y="138" fill="#f87171" font-size="11" font-weight="700">HMR</text>
          <text x="72" y="45" fill="#fbbf24" font-size="10" font-weight="700">TRANSITIONAL</text>
          <text x="195" y="45" fill="#4ade80" font-size="10" font-weight="700">NEUTRAL</text>
          <text x="282" y="138" fill="#38bdf8" font-size="11" font-weight="700">LMR</text>
          <g transform="translate(160,145) rotate({needle_deg})">
            <polygon points="-5,0 0,-96 5,0" fill="#f8fafc"/>
            <circle cx="0" cy="0" r="10" fill="#1e293b" stroke="#f8fafc" stroke-width="3"/>
          </g>
        </svg>
        <div style="font-size:22px;font-weight:800;color:{regime_color};margin-top:-8px;">{regime}</div>
        <div style="font-size:12px;color:#94a3b8;">(Composite Score: {macro_score:+.2f})</div>
        <div style="font-size:12px;font-weight:700;margin-top:4px;">CURRENT REGIME: {regime_title}</div>
      </div>
      <div style="background:#111827;border:1px solid #1f2937;border-radius:12px;padding:16px;text-align:center;">
        <div style="font-size:13px;font-weight:700;letter-spacing:0.08em;color:#cbd5e1;margin-bottom:6px;">TREND &amp; MOMENTUM COMPASS</div>
        <svg viewBox="0 0 320 175" style="width:100%;max-width:340px;height:auto;">
          <text x="160" y="14" text-anchor="middle" fill="#4ade80" font-size="10" font-weight="700">BULLISH</text>
          <text x="160" y="170" text-anchor="middle" fill="#f87171" font-size="10" font-weight="700">BEARISH</text>
          <text x="48" y="92" text-anchor="end" fill="#94a3b8" font-size="10" font-weight="700">CONSOLIDATING</text>
          <text x="272" y="92" text-anchor="start" fill="#94a3b8" font-size="10" font-weight="700">ACCELERATING</text>
          <circle cx="160" cy="90" r="64" fill="#0f172a" stroke="#475569" stroke-width="3"/>
          <circle cx="160" cy="90" r="56" fill="none" stroke="#334155" stroke-width="1" stroke-dasharray="3,3"/>
          <text x="160" y="42" text-anchor="middle" fill="#e2e8f0" font-size="11" font-weight="700">N</text>
          <text x="160" y="145" text-anchor="middle" fill="#e2e8f0" font-size="11" font-weight="700">S</text>
          <text x="110" y="94" text-anchor="middle" fill="#e2e8f0" font-size="11" font-weight="700">W</text>
          <text x="210" y="94" text-anchor="middle" fill="#e2e8f0" font-size="11" font-weight="700">E</text>
          <g transform="translate(160,90) rotate({compass_angle})">
            <polygon points="-6,0 0,-48 6,0" fill="#ef4444"/><polygon points="-6,0 0,48 6,0" fill="#e2e8f0"/>
            <circle cx="0" cy="0" r="7" fill="#0f172a" stroke="#f8fafc" stroke-width="2"/>
          </g>
        </svg>
        <div style="font-size:12px;font-weight:700;color:#fbbf24;margin-top:2px;">DIRECTION: {direction_label}</div>
        <div style="font-size:11px;color:#94a3b8;">{sub_label}</div>
      </div>
    </div>
    """
    components.html(html, height=275)


def build_live_snapshot(
    data: dict[str, pd.DataFrame], min_spot: float, min_hv_pct: float, min_opt_vol: int,
    otm_pct: float, regime: str, delta_band: tuple[float, float], r_rate: float, spread_width: float = 5.0,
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

        ev = evaluate_bar_setups(df, idx, regime=regime)
        strat = ev["strategy"]
        preset = STRATEGY_PRESETS.get(strat)
        side = preset["side"] if preset else "call"
        dte_min, dte_max = preset["dte_range"] if preset else (14, 45)

        greeks = scan_best_expiry_greeks(
            sym=sym, spot=spot, side=side, dte_min=dte_min, dte_max=dte_max,
            delta_min=delta_band[0], delta_max=delta_band[1], width=spread_width, r=r_rate,
        )
        if greeks["opt_vol"] < min_opt_vol:
            continue
        if greeks["spread_str"] != "—":
            rec_spread = greeks["spread_str"]
        else:
            raw_k = spot * (1.0 + otm_pct / 100.0) if side == "call" else spot * (1.0 - otm_pct / 100.0)
            sk = snap_strike(raw_k, spot, side=side)
            lk = round(sk + spread_width, 2) if side == "call" else round(max(0.5, sk - spread_width), 2)
            rec_spread = f"{sk:.1f} / {lk:.1f} {'C' if side == 'call' else 'P'}"

        health = get_ticker_4pillar_health(sym)
        live_rows.append({
            "Ticker": sym,
            "Spot": round(spot, 2),
            "Strategy": strat,
            "RSI 14D": ev["rsi"],
            "RSI 14M": load_monthly_rsi(sym),
            "DTE / Swing Plan": ev["dte_plan"],
            "Best Expiry & DTE": greeks["best_expiry"],
            "Rec Spread": rec_spread,
            "Delta (Δ)": greeks["delta"],
            "Theta (θ)": greeks["theta"],
            "Opt Vol": greeks["opt_vol"],
            "Earnings": health["earnings_txt"],
            "R&D": health["rd_txt"],
            "Cash (FCF)": health["cash_txt"],
            "Shares YoY": health["shares_txt"],
            "HV20 %": round(hv20, 1),
        })

    df_live = pd.DataFrame(live_rows)
    if not df_live.empty:
        order = {"QVBCS": 0, "BCVS": 1, "OS-BPVS": 2, "BPVS": 3, "WAIT": 4}
        df_live["_sort"] = df_live["Strategy"].map(order).fillna(5)
        df_live = df_live.sort_values(["_sort", "Ticker"]).drop(columns=["_sort"])
    return df_live


def run_qvbcs_swing_scan(
    data: dict[str, pd.DataFrame], min_spot: float, min_hv_pct: float, otm_pct: float,
    bars_back: int, regime: str, spread_width: float = 5.0,
) -> pd.DataFrame:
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
            ev = evaluate_bar_setups(df, i, regime=regime)
            if not ev["qvbcs_signal"]:
                continue
            short_k = snap_strike(spot * (1.0 + otm_pct / 100.0), spot, side="call")
            long_k = round(short_k + spread_width, 2)
            fwd = df.iloc[i + 1 : min(len(df), i + 8)]

            def horizon_stats(k: int):
                sub = fwd.iloc[:k]
                if sub.empty:
                    return np.nan
                max_hi = float(sub["High"].max())
                return round(((short_k - max_hi) / short_k) * 100.0, 1)

            rows.append({
                "Ticker": sym,
                "Date": df.index[i].strftime("%Y-%m-%d"),
                "Strategy": "QVBCS",
                "Spot": round(spot, 2),
                "Rec Spread": f"{short_k:.1f} / {long_k:.1f} C",
                "RSI 14D": ev["rsi"],
                "Pop %": ev["pop_pct"],
                "Day 3 Cushion %": horizon_stats(min(3, len(fwd))),
                "Day 5 Cushion %": horizon_stats(min(5, len(fwd))),
                "Day 7 Cushion %": horizon_stats(min(7, len(fwd))),
                "Swing Plan": STRATEGY_PRESETS["QVBCS"]["plan"],
            })
    return pd.DataFrame(rows)


macro = load_four_macro_indicators()

with st.sidebar:
    c_top1, c_top2 = st.columns([3, 1])
    c_top1.markdown("### 🔒 QVBCS Tuner (Unlocked)")
    if c_top2.button("Lock"):
        st.session_state["qvbcs_unlocked"] = False
        st.rerun()

    st.subheader("4-Driver Macro Controls")
    override_4 = st.checkbox("Override Live Macro Inputs", value=False)
    oil_ov = st.number_input("Crude Oil ($/bbl)", 20.0, 200.0, float(macro["oil"]["val"]) if pd.notna(macro["oil"]["val"]) else 75.0, 0.5) if override_4 else None
    dxy_ov = st.number_input("Dollar Index (DXY)", 75.0, 130.0, float(macro["dxy"]["val"]) if pd.notna(macro["dxy"]["val"]) else 104.0, 0.25) if override_4 else None
    vix_ov = st.number_input("VIX", 8.0, 90.0, float(macro["vix"]["val"]) if pd.notna(macro["vix"]["val"]) else 18.0, 0.5) if override_4 else None
    rate_ov = st.number_input("Interest Rate (%)", 0.0, 15.0, float(macro["rate"]["val"]) if pd.notna(macro["rate"]["val"]) else 4.25, 0.05) if override_4 else None
    macro_shock = st.checkbox("Hawkish / Rate / Dollar Shock (Force HMR)", value=False)

    st.divider()
    st.subheader("QVBCS & Universe Filters")
    min_spot = st.number_input("Min Stock Price ($)", 0.0, 500.0, 15.0, 5.0)
    min_hv_pct = st.number_input("Min 20d Volatility / IV Proxy (%)", 0.0, 200.0, 50.0, 5.0)
    min_opt_vol = st.number_input("Min Options Volume (Contracts)", 0, 500000, 100, 50)
    delta_band = st.slider("Target Short Delta Band (|Δ|)", 0.10, 0.45, (0.20, 0.35), 0.05)
    otm_pct = st.slider("Fallback Strike % OTM", 1.0, 15.0, 10.5, 0.5)
    show_wait_rows = st.checkbox("Include WAIT Tickers in Table", value=False)
    show_history_table = st.checkbox("Show Historical Scan Table", value=True)

    with st.expander("Backtest & Watchlist Settings", expanded=False):
        bars_back = st.selectbox("Backtest Window (Trading Days)", [14, 30, 60, 126, 252], index=3)
        tickers_txt = st.text_area("Tickers", ", ".join(DEFAULT_TICKERS), height=110)

    tickers = tuple(dict.fromkeys(t.strip().upper() for t in tickers_txt.split(",") if t.strip()))

active_regime, macro_score, macro_sigs = classify_four_macro_regime(
    macro,
    oil_override=oil_ov,
    dxy_override=dxy_ov,
    vix_override=vix_ov,
    rate_override=rate_ov,
    macro_shock=macro_shock,
)

data = load_ticker_data(tickers, period="2y")
r_rate = load_risk_free_rate()

rsi_vals = [float(df["RSI14"].iloc[-1]) for df in data.values() if not df.empty and pd.notna(df["RSI14"].iloc[-1])]
avg_rsi = float(np.mean(rsi_vals)) if rsi_vals else 50.0
if avg_rsi >= 58:
    compass_angle, dir_label, sub_label = 25, "BULLISH ACCELERATION", f"Universe Avg RSI(14D): {avg_rsi:.1f}"
elif avg_rsi <= 42:
    compass_angle, dir_label, sub_label = 165, "BEARISH DRIFT / FADE", f"Universe Avg RSI(14D): {avg_rsi:.1f}"
else:
    compass_angle, dir_label, sub_label = 90, "RANGE / CONSOLIDATING", f"Universe Avg RSI(14D): {avg_rsi:.1f}"

st.title("🎛️ QVBCS Quick-Swing & 4-Strategy Regime Router")
render_top_dials(active_regime, macro_score, compass_angle, dir_label, sub_label)

m1, m2, m3, m4 = st.columns(4)
oil_disp = oil_ov if oil_ov is not None else macro["oil"]["val"]
dxy_disp = dxy_ov if dxy_ov is not None else macro["dxy"]["val"]
vix_disp = vix_ov if vix_ov is not None else macro["vix"]["val"]
rate_disp = rate_ov if rate_ov is not None else macro["rate"]["val"]

m1.metric(macro["oil"]["label"], f"${oil_disp:.2f}" if pd.notna(oil_disp) else "N/A", f"{macro['oil']['chg_pct']:+.2f}% · {macro_sigs['oil']}")
m2.metric(macro["dxy"]["label"], f"{dxy_disp:.2f}" if pd.notna(dxy_disp) else "N/A", f"{macro['dxy']['chg_pct']:+.2f}% · {macro_sigs['dxy']}")
m3.metric(macro["vix"]["label"], f"{vix_disp:.2f}" if pd.notna(vix_disp) else "N/A", f"{macro['vix']['chg_pct']:+.2f}% · {macro_sigs['vix']}")
m4.metric(macro["rate"]["label"], f"{rate_disp:.2f}%" if pd.notna(rate_disp) else "N/A", f"{macro['rate']['chg_pct']:+.2f}% · {macro_sigs['rate']}")

df_live = build_live_snapshot(
    data=data, min_spot=min_spot, min_hv_pct=min_hv_pct, min_opt_vol=min_opt_vol,
    otm_pct=otm_pct, regime=active_regime, delta_band=delta_band, r_rate=r_rate,
)
df_display = df_live[df_live["Strategy"] != "WAIT"].copy() if (not df_live.empty and not show_wait_rows) else df_live.copy()

k1, k2, k3, k4 = st.columns(4)
k1.metric("Active Regime", f"{active_regime} ({macro_score:+.2f})")
k2.metric("Actionable Setups", int((df_live["Strategy"] != "WAIT").sum()) if not df_live.empty else 0)
k3.metric("Visible Opt Volume", f"{int(df_display['Opt Vol'].sum()):,}" if not df_display.empty else "0")
k4.metric("Universe Scanned", f"{len(data)} Tickers")

st.subheader("1. 4-Strategy Regime Router — Live Watchlist")
if not df_display.empty:
    st.dataframe(df_display, use_container_width=True, hide_index=True)
else:
    st.info("No tickers matched the active Spot ($15+), Volatility (50%+), Options Volume, and Strategy filters.")

if show_history_table:
    st.divider()
    st.subheader("2. QVBCS Historical Scan & Cushion")
    df_out = run_qvbcs_swing_scan(
        data=data, min_spot=min_spot, min_hv_pct=min_hv_pct, otm_pct=otm_pct,
        bars_back=bars_back, regime=active_regime,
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
