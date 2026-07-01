"""
screener.py  –  Automated NSE Stock Screener
Scans 100+ stocks, scores each one, and returns top short-term picks.
No symbol input needed – runs fully autonomously.
"""

import math
import logging
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

import yfinance as yf
import pandas as pd
import ta

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# UNIVERSE  –  NSE symbols (auto-appended with .NS)
# ──────────────────────────────────────────────────────────────────────────────

LARGE_CAP = [
    "RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK",
    "HINDUNILVR", "ITC", "SBIN", "BHARTIARTL", "KOTAKBANK",
    "LT", "AXISBANK", "BAJFINANCE", "ASIANPAINT", "MARUTI",
    "WIPRO", "ULTRACEMCO", "TITAN", "SUNPHARMA", "NTPC",
    "POWERGRID", "ONGC", "COALINDIA", "HCLTECH", "TECHM",
    "BAJAJFINSV", "NESTLEIND", "TATAMOTORS", "ADANIENT", "ADANIPORTS",
    "JSWSTEEL", "TATASTEEL", "HINDALCO", "VEDL", "GRASIM",
    "DIVISLAB", "DRREDDY", "CIPLA", "APOLLOHOSP", "M&M",
    "EICHERMOT", "HEROMOTOCO", "BAJAJ-AUTO", "TATACONSUM", "BRITANNIA",
]

MID_CAP = [
    "PERSISTENT", "MPHASIS", "LTTS", "COFORGE", "KPITTECH",
    "ABFRL", "PAGEIND", "HAVELLS", "VOLTAS", "CROMPTON",
    "INDHOTEL", "ZOMATO", "NYKAA", "DELHIVERY", "POLICYBZR",
    "IRCTC", "RAILTEL", "RVNL", "IRFC", "RECLTD",
    "PFC", "CANBK", "BANKBARODA", "UNIONBANK", "IDBI",
    "FEDERALBNK", "IDFCFIRSTB", "RBLBANK", "BANDHANBNK", "INDUSINDBK",
    "PIIND", "UPL", "GNFC", "DEEPAKNTR", "AARTI",
    "LALPATHLAB", "METROPOLIS", "MAXHEALTH", "FORTIS", "NARAYANA",
    "JUBLFOOD", "DEVYANI", "SAPPHIRE", "WESTLIFE", "BARBEQUE",
    "POLYCAB", "KEI", "FINOLEX", "CUMMINSIND", "THERMAX",
]

SMALL_CAP = [
    "IREDA", "NHPC", "SJVN", "GPPL", "RENUKA",
    "TANLA", "ROUTES", "EASEMYTRIP", "YATHARTH", "MEDANTA",
    "CDSL", "BSELTD", "MCX", "ANGELONE", "5PAISA",
    "BIKAJI", "DRAFTMN", "FINEORG", "TATACHEM", "GSPL",
]

ALL_SYMBOLS = LARGE_CAP + MID_CAP + SMALL_CAP

CAP_MAP = (
    {s: "LARGE_CAP" for s in LARGE_CAP}
    | {s: "MID_CAP"   for s in MID_CAP}
    | {s: "SMALL_CAP" for s in SMALL_CAP}
)


# ──────────────────────────────────────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────────────────────────────────────

def _to_float(x):
    try:
        return round(float(x), 2)
    except Exception:
        return None


def _add_trading_days(start: datetime, n: int) -> str:
    date, counted = start, 0
    while counted < n:
        date += timedelta(days=1)
        if date.weekday() < 5:
            counted += 1
    return date.strftime("%Y-%m-%d")


def _estimate_days(price: float, level: float, atr: float) -> int:
    distance   = abs(level - price)
    daily_move = max(atr * 0.5, 0.01)
    return max(1, math.ceil(distance / daily_move))


# ──────────────────────────────────────────────────────────────────────────────
# SINGLE STOCK ANALYSIS
# ──────────────────────────────────────────────────────────────────────────────

def _analyse_symbol(raw_symbol: str) -> Optional[dict]:
    symbol = raw_symbol + ".NS" if "." not in raw_symbol else raw_symbol

    try:
        # ── Fetch ────────────────────────────────────────────────────────────
        df = yf.download(symbol, period="1y", interval="1d",
                         progress=False, auto_adjust=True)
        if df.empty or len(df) < 60:
            return None

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.dropna(inplace=True)

        close  = df["Close"].squeeze()
        high   = df["High"].squeeze()
        low    = df["Low"].squeeze()
        volume = df["Volume"].squeeze()

        # ── Indicators ───────────────────────────────────────────────────────
        df["RSI"]      = ta.momentum.RSIIndicator(close).rsi()
        df["ATR"]      = ta.volatility.AverageTrueRange(high, low, close).average_true_range()
        df["MA20"]     = close.rolling(20).mean()
        df["MA50"]     = close.rolling(50).mean()
        df["MA200"]    = close.rolling(200).mean()
        df["VolMA20"]  = volume.rolling(20).mean()

        macd_obj       = ta.trend.MACD(close)
        df["MACD"]     = macd_obj.macd()
        df["MACD_sig"] = macd_obj.macd_signal()

        adx_obj    = ta.trend.ADXIndicator(high, low, close)
        df["ADX"]  = adx_obj.adx()
        df["DI_p"] = adx_obj.adx_pos()
        df["DI_n"] = adx_obj.adx_neg()

        bb          = ta.volatility.BollingerBands(close)
        df["BB_up"] = bb.bollinger_hband()
        df["BB_lo"] = bb.bollinger_lband()
        df["BB_w"]  = bb.bollinger_wband()

        df.dropna(inplace=True)
        if len(df) < 5:
            return None

        # ── Latest values ─────────────────────────────────────────────────────
        price      = _to_float(close.iloc[-1])
        rsi        = _to_float(df["RSI"].iloc[-1])
        atr        = _to_float(df["ATR"].iloc[-1])
        ma20       = _to_float(df["MA20"].iloc[-1])
        ma50       = _to_float(df["MA50"].iloc[-1])
        ma200      = _to_float(df["MA200"].iloc[-1])
        macd       = _to_float(df["MACD"].iloc[-1])
        macd_sig   = _to_float(df["MACD_sig"].iloc[-1])
        adx        = _to_float(df["ADX"].iloc[-1])
        di_p       = _to_float(df["DI_p"].iloc[-1])
        di_n       = _to_float(df["DI_n"].iloc[-1])
        bb_up      = _to_float(df["BB_up"].iloc[-1])
        bb_lo      = _to_float(df["BB_lo"].iloc[-1])
        bb_w       = _to_float(df["BB_w"].iloc[-1])
        vol_today  = float(volume.iloc[-1])
        vol_avg    = float(df["VolMA20"].iloc[-1])

        if None in (price, rsi, atr, ma20, ma50, ma200, macd, macd_sig, adx):
            return None

        # ── Regime ───────────────────────────────────────────────────────────
        if price > ma200 and ma50 > ma200 and ma20 > ma50:
            regime = "STRONG_BULL"
        elif price > ma200:
            regime = "BULL"
        elif price < ma200 and ma50 < ma200:
            regime = "BEAR"
        else:
            regime = "SIDEWAYS"

        # ── Trend ────────────────────────────────────────────────────────────
        if adx >= 40:   trend_strength = "VERY_STRONG"
        elif adx >= 25: trend_strength = "STRONG"
        elif adx >= 15: trend_strength = "MODERATE"
        else:           trend_strength = "WEAK"

        trend_dir = ("UP"   if di_p > di_n and adx >= 20 else
                     "DOWN" if di_n > di_p and adx >= 20 else "SIDEWAYS")

        # ── Breakout ─────────────────────────────────────────────────────────
        rolling_high = float(df["High"].rolling(20).max().iloc[-2])
        breakout     = price > rolling_high

        # ── Volume ───────────────────────────────────────────────────────────
        vol_ratio  = round(vol_today / vol_avg, 2) if vol_avg > 0 else 1.0
        vol_signal = ("VERY_HIGH" if vol_ratio >= 2.0 else
                      "HIGH"      if vol_ratio >= 1.3 else
                      "NORMAL"    if vol_ratio >= 0.7 else "LOW")

        # ── Signal scoring ───────────────────────────────────────────────────
        score = 0
        reasons = []

        if regime == "STRONG_BULL":
            score += 3; reasons.append("Strong bull trend (MA alignment)")
        elif regime == "BULL":
            score += 2; reasons.append("Above 200 MA (bullish)")

        if breakout:
            score += 2; reasons.append("20-day breakout 🚀")

        if macd > macd_sig:
            score += 1; reasons.append("MACD bullish crossover")

        if rsi < 60:
            score += 1; reasons.append(f"RSI favorable ({rsi})")

        if price > ma50:
            score += 1; reasons.append("Price above MA50")

        if trend_dir == "UP" and adx >= 25:
            score += 1; reasons.append(f"Strong uptrend (ADX={adx})")

        if vol_signal in ("HIGH", "VERY_HIGH"):
            score += 1; reasons.append(f"Above-avg volume ({vol_ratio}x)")

        if price <= bb_lo:
            score += 1; reasons.append("At lower Bollinger Band (oversold)")

        # ── Bearish penalties ────────────────────────────────────────────────
        if rsi > 75:
            score -= 2; reasons.append("⚠️ RSI very overbought")
        elif rsi > 68:
            score -= 1; reasons.append("⚠️ RSI overbought")

        if trend_dir == "DOWN":
            score -= 2

        if regime == "BEAR":
            score -= 2

        score = max(0, score)

        # ── Generate action ──────────────────────────────────────────────────
        if score >= 5 and rsi < 68 and trend_dir != "DOWN":
            action = "STRONG_BUY"
        elif score >= 3 and rsi < 72 and regime not in ("BEAR",):
            action = "BUY"
        elif rsi > 72 or (regime == "BEAR" and trend_dir == "DOWN"):
            action = "SELL"
        else:
            action = "HOLD"

        # ── Risk levels ───────────────────────────────────────────────────────
        sl        = _to_float(price - 1.5 * atr)
        target_1  = _to_float(price + 2.0 * atr)   # conservative
        target_2  = _to_float(price + 3.5 * atr)   # aggressive
        risk_amt  = price - sl
        rrr       = round((target_1 - price) / risk_amt, 2) if risk_amt > 0 else 0.0

        # ── Potential % gain ──────────────────────────────────────────────────
        pct_to_target1 = round(((target_1 - price) / price) * 100, 2)
        pct_to_target2 = round(((target_2 - price) / price) * 100, 2)
        pct_to_sl      = round(((sl - price)       / price) * 100, 2)

        # ── Timing projections ────────────────────────────────────────────────
        today       = datetime.today()
        days_t1     = _estimate_days(price, target_1, atr)
        days_t2     = _estimate_days(price, target_2, atr)
        days_sl     = _estimate_days(price, sl,       atr)
        date_t1     = _add_trading_days(today, days_t1)
        date_t2     = _add_trading_days(today, days_t2)
        date_sl     = _add_trading_days(today, days_sl)

        # ── 52-week ───────────────────────────────────────────────────────────
        high52 = _to_float(df["High"].rolling(min(252, len(df))).max().iloc[-1])
        low52  = _to_float(df["Low"].rolling(min(252, len(df))).min().iloc[-1])
        pct_from_high = round(((price - high52) / high52) * 100, 2) if high52 else None
        pct_from_low  = round(((price - low52)  / low52)  * 100, 2) if low52  else None

        # ── Confidence ────────────────────────────────────────────────────────
        if score >= 6:   confidence = "HIGH"
        elif score >= 4: confidence = "MEDIUM"
        else:            confidence = "LOW"

        prob = int(min(92, 48 + score * 6))

        # ── Short-term viability (10-20 day filter) ───────────────────────────
        short_term_viable = days_t1 <= 20 and rrr >= 1.2 and score >= 3

        return {
            # identity
            "symbol":            raw_symbol,
            "full_symbol":       symbol,
            "cap_category":      CAP_MAP.get(raw_symbol, "UNKNOWN"),

            # signal
            "action":            action,
            "score":             score,
            "confidence":        confidence,
            "probability":       prob,

            # price levels
            "current_price":     price,
            "stop_loss":         sl,
            "target_1":          target_1,    # conservative
            "target_2":          target_2,    # aggressive

            # % returns
            "upside_pct":        pct_to_target1,
            "upside_pct_aggressive": pct_to_target2,
            "downside_risk_pct": pct_to_sl,

            # timing
            "target1_days":      days_t1,
            "target1_date":      date_t1,
            "target2_days":      days_t2,
            "target2_date":      date_t2,
            "stoploss_days":     days_sl,
            "stoploss_date":     date_sl,

            # quality
            "risk_reward_ratio": rrr,
            "short_term_viable": short_term_viable,

            # market context
            "regime":            regime,
            "trend_direction":   trend_dir,
            "trend_strength":    trend_strength,
            "breakout":          breakout,

            # indicators
            "rsi":               rsi,
            "macd":              macd,
            "adx":               adx,
            "atr":               atr,
            "bb_width":          bb_w,

            # volume
            "volume_signal":     vol_signal,
            "volume_vs_avg":     vol_ratio,

            # 52-week
            "52w_high":          high52,
            "52w_low":           low52,
            "pct_from_52w_high": pct_from_high,
            "pct_from_52w_low":  pct_from_low,

            # why
            "reasons":           reasons,
        }

    except Exception as e:
        logger.warning(f"[screener] {symbol} failed: {e}")
        return None


# ──────────────────────────────────────────────────────────────────────────────
# SCREENER  –  scan universe concurrently
# ──────────────────────────────────────────────────────────────────────────────

def run_screener(
    min_score:    int   = 4,
    max_days:     int   = 20,
    min_rrr:      float = 1.2,
    min_upside:   float = 3.0,      # minimum % upside to target_1
    limit:        int   = 15,
    cap_filter:   str   = "ALL",    # ALL | LARGE_CAP | MID_CAP | SMALL_CAP
    actions:      list  = None,     # ["BUY","STRONG_BUY"] default
    workers:      int   = 12,
) -> dict:

    if actions is None:
        actions = ["BUY", "STRONG_BUY"]

    universe = (
        ALL_SYMBOLS if cap_filter == "ALL" else
        [s for s in ALL_SYMBOLS if CAP_MAP.get(s) == cap_filter]
    )

    results, errors = [], []
    scanned = 0

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_analyse_symbol, sym): sym for sym in universe}
        for future in as_completed(futures):
            scanned += 1
            res = future.result()
            if res is None:
                errors.append(futures[future])
                continue

            # apply filters
            if (
                res["action"]            in actions
                and res["score"]         >= min_score
                and res["target1_days"]  <= max_days
                and res["risk_reward_ratio"] >= min_rrr
                and res["upside_pct"]    >= min_upside
            ):
                results.append(res)

    # sort by score desc → probability desc → upside desc
    results.sort(key=lambda x: (-x["score"], -x["probability"], -x["upside_pct"]))
    top = results[:limit]

    # ── Summary stats ────────────────────────────────────────────────────────
    avg_upside  = round(sum(r["upside_pct"] for r in top) / len(top), 2) if top else 0
    avg_days    = round(sum(r["target1_days"] for r in top) / len(top), 2) if top else 0
    strong_buys = sum(1 for r in top if r["action"] == "STRONG_BUY")

    return {
        "generated_at":     datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "universe_scanned": scanned,
        "total_qualified":  len(results),
        "showing":          len(top),
        "filters_applied": {
            "min_score":   min_score,
            "max_days":    max_days,
            "min_rrr":     min_rrr,
            "min_upside":  min_upside,
            "cap_filter":  cap_filter,
        },
        "summary": {
            "strong_buys":      strong_buys,
            "avg_upside_pct":   avg_upside,
            "avg_days_to_target": avg_days,
        },
        "top_picks": top,
    }