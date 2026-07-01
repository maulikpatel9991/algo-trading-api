import yfinance as yf
import pandas as pd
import ta
import math
from datetime import datetime, timedelta

# =========================
# SAFE CONVERTERS
# =========================
def to_float(x):
    return round(float(x), 2) if x is not None else None

def to_bool(x):
    return bool(x) if x is not None else False


# =========================
# DATA
# =========================
def get_data(symbol: str):
    df = yf.download(symbol, period="1y", interval="1d")   # 1y for 52-week range

    if df.empty:
        raise ValueError(f"No data for {symbol}")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    return df.dropna()


# =========================
# FEATURES
# =========================
def compute_features(df):
    close = df["Close"].squeeze()
    high  = df["High"].squeeze()
    low   = df["Low"].squeeze()

    df["RSI"] = ta.momentum.RSIIndicator(close).rsi()

    df["ATR"] = ta.volatility.AverageTrueRange(high, low, close).average_true_range()

    # MACD
    macd_obj      = ta.trend.MACD(close)
    df["MACD"]    = macd_obj.macd()
    df["MACD_sig"] = macd_obj.macd_signal()

    # ADX – trend strength
    adx_obj  = ta.trend.ADXIndicator(high, low, close)
    df["ADX"] = adx_obj.adx()

    # Bollinger Bands
    bb         = ta.volatility.BollingerBands(close)
    df["BB_up"] = bb.bollinger_hband()
    df["BB_lo"] = bb.bollinger_lband()

    # Moving averages
    df["MA20"]  = close.rolling(20).mean()
    df["MA50"]  = close.rolling(50).mean()
    df["MA200"] = close.rolling(200).mean()

    # Volume MA
    df["Vol_MA20"] = df["Volume"].rolling(20).mean()

    return df


# =========================
# REGIME
# =========================
def detect_regime(df):
    price  = df["Close"].iloc[-1]
    ma200  = df["MA200"].iloc[-1]
    ma50   = df["MA50"].iloc[-1]
    ma20   = df["MA20"].iloc[-1]

    if price > ma200 and ma50 > ma200 and ma20 > ma50:
        return "STRONG_BULL"
    elif price > ma200:
        return "BULL"
    elif price < ma200 and ma50 < ma200:
        return "BEAR"
    return "SIDEWAYS"


# =========================
# TREND DIRECTION & STRENGTH
# =========================
def trend_info(df):
    adx   = df["ADX"].iloc[-1]
    close = df["Close"].iloc[-1]
    ma20  = df["MA20"].iloc[-1]
    ma50  = df["MA50"].iloc[-1]

    if adx >= 40:
        strength = "VERY_STRONG"
    elif adx >= 25:
        strength = "STRONG"
    elif adx >= 15:
        strength = "MODERATE"
    else:
        strength = "WEAK"

    direction = "UP" if close > ma50 and ma20 > ma50 else ("DOWN" if close < ma50 and ma20 < ma50 else "SIDEWAYS")

    return direction, strength, round(float(adx), 2)


# =========================
# VOLUME SIGNAL
# =========================
def volume_signal(df):
    vol_today = df["Volume"].iloc[-1]
    vol_avg   = df["Vol_MA20"].iloc[-1]

    if vol_today == 0 or pd.isna(vol_avg) or vol_avg == 0:
        return "UNKNOWN", 0.0

    ratio = float(vol_today) / float(vol_avg)

    if ratio >= 2.0:
        label = "VERY_HIGH"
    elif ratio >= 1.3:
        label = "HIGH"
    elif ratio >= 0.7:
        label = "NORMAL"
    else:
        label = "LOW"

    return label, round(ratio, 2)


# =========================
# 52-WEEK POSITION
# =========================
def week52_info(df):
    close      = float(df["Close"].iloc[-1])
    high_52w   = float(df["High"].rolling(252).max().iloc[-1])
    low_52w    = float(df["Low"].rolling(252).min().iloc[-1])

    pct_from_high = round(((close - high_52w) / high_52w) * 100, 2)
    pct_from_low  = round(((close - low_52w)  / low_52w)  * 100, 2)

    return round(high_52w, 2), round(low_52w, 2), pct_from_high, pct_from_low


# =========================
# STRATEGY
# =========================
def generate_signal(df, regime):
    rsi   = df["RSI"].iloc[-1]
    price = df["Close"].iloc[-1]
    ma20  = df["MA20"].iloc[-1]
    macd  = df["MACD"].iloc[-1]
    msig  = df["MACD_sig"].iloc[-1]

    macd_bull = bool(macd > msig)

    if regime in ("STRONG_BULL", "BULL") and price > ma20 and rsi < 65 and macd_bull:
        return "BUY"
    if rsi < 35:
        return "BUY"
    if rsi > 70:
        return "SELL"
    if regime == "BEAR" and not macd_bull and rsi > 55:
        return "SELL"

    return "HOLD"


# =========================
# BREAKOUT
# =========================
def breakout(df):
    val = df["Close"].iloc[-1] > df["High"].rolling(20).max().iloc[-2]
    return bool(val)


# =========================
# SCORE
# =========================
def compute_score(df, regime, breakout_flag):
    sc = 0

    if regime == "STRONG_BULL":
        sc += 3
    elif regime == "BULL":
        sc += 2

    if breakout_flag:
        sc += 2

    if df["RSI"].iloc[-1] < 60:
        sc += 1

    if df["Close"].iloc[-1] > df["MA50"].iloc[-1]:
        sc += 1

    macd  = df["MACD"].iloc[-1]
    msig  = df["MACD_sig"].iloc[-1]
    if macd > msig:
        sc += 1

    return int(sc)


# =========================
# RISK / LEVELS
# =========================
def risk_levels(df):
    price  = float(df["Close"].iloc[-1])
    atr    = float(df["ATR"].iloc[-1])

    sl     = price - (1.5 * atr)
    target = price + (2.5 * atr)

    risk_amt   = price - sl
    reward_amt = target - price
    rrr        = round(reward_amt / risk_amt, 2) if risk_amt > 0 else 0.0

    return to_float(price), to_float(sl), to_float(target), to_float(atr), rrr


# =========================
# DATE PROJECTIONS
# =========================
def add_trading_days(start: datetime, n_days: int) -> str:
    """Add n trading days (Mon–Fri) to start date and return ISO date string."""
    date    = start
    counted = 0
    while counted < n_days:
        date += timedelta(days=1)
        if date.weekday() < 5:          # 0=Mon … 4=Fri
            counted += 1
    return date.strftime("%Y-%m-%d")


def estimate_days(price: float, level: float, atr: float) -> int:
    """Estimate trading days to reach a price level using ATR as daily range proxy."""
    distance = abs(level - price)
    daily_move = max(atr * 0.5, 0.01)  # conservative: price moves ~50 % of ATR per day
    return max(1, math.ceil(distance / daily_move))


def date_projections(price: float, sl: float, target: float, atr: float):
    today         = datetime.today()
    days_target   = estimate_days(price, target, atr)
    days_sl       = estimate_days(price, sl,     atr)
    target_date   = add_trading_days(today, days_target)
    sl_date       = add_trading_days(today, days_sl)

    return days_target, target_date, days_sl, sl_date


# =========================
# PROBABILITY & CONFIDENCE
# =========================
def probability(sc):
    return int(min(90, 50 + sc * 5))

def confidence(sc):
    if sc >= 5:
        return "HIGH"
    elif sc >= 3:
        return "MEDIUM"
    return "LOW"


# =========================
# RECOMMENDATION TEXT
# =========================
def build_recommendation(action, confidence_lvl, regime, trend_dir,
                          trend_str, prob, days_target, target_price,
                          days_sl, sl_price, rrr, vol_label, breakout_flag):

    action_map = {
        "BUY":  "✅ BUY – Favorable setup detected.",
        "SELL": "🔴 SELL – Bearish conditions indicate an exit.",
        "HOLD": "⏸ HOLD – No strong signal at this time.",
    }
    base = action_map.get(action, "⚠️ NO_TRADE – Setup is too weak to act.")

    lines = [
        base,
        f"Regime: {regime} | Trend: {trend_dir} ({trend_str})",
        f"Win probability: {prob}% | Confidence: {confidence_lvl} | R:R = 1:{rrr}",
        f"📈 Target ₹{target_price} expected in ~{days_target} trading days (by {add_trading_days(datetime.today(), days_target)})",
        f"🛑 Stop-loss ₹{sl_price} could be hit in ~{days_sl} trading days (by {add_trading_days(datetime.today(), days_sl)})",
        f"Volume: {vol_label} | Breakout: {'Yes 🚀' if breakout_flag else 'No'}",
    ]
    return " | ".join(lines)


# =========================
# FINAL ENGINE  (v2)
# =========================
def run_advanced_engine(symbol: str):

    if "." not in symbol:
        symbol += ".NS"

    df = get_data(symbol)
    df = compute_features(df)

    regime       = detect_regime(df)
    signal       = generate_signal(df, regime)
    breakout_flag = breakout(df)
    sc           = compute_score(df, regime, breakout_flag)

    if signal == "HOLD" and sc < 2:
        return {
            "symbol":     symbol,
            "action":     "NO_TRADE",
            "reason":     "Weak setup – insufficient confluence of signals",
            "score":      sc,
            "regime":     regime,
            "confidence": "LOW",
        }

    price, sl, target, atr, rrr = risk_levels(df)
    days_target, target_date, days_sl, sl_date = date_projections(price, sl, target, atr)

    trend_dir, trend_str, adx_val = trend_info(df)
    vol_label, vol_ratio          = volume_signal(df)
    high52, low52, pct_hi, pct_lo  = week52_info(df)

    prob       = probability(sc)
    conf       = confidence(sc)
    rsi_now    = to_float(df["RSI"].iloc[-1])
    macd_now   = to_float(df["MACD"].iloc[-1])
    adx_now    = adx_val

    recommendation = build_recommendation(
        signal, conf, regime, trend_dir, trend_str,
        prob, days_target, target, days_sl, sl, rrr,
        vol_label, breakout_flag
    )

    return {
        # ── Core signal ──────────────────────────────────
        "symbol":           symbol,
        "action":           signal,
        "entry":            price,
        "stop_loss":        sl,
        "target":           target,

        # ── Timing projections ───────────────────────────
        "target_expected_days":  days_target,
        "target_expected_date":  target_date,
        "stoploss_expected_days": days_sl,
        "stoploss_expected_date": sl_date,

        # ── Quality metrics ──────────────────────────────
        "probability":      prob,
        "confidence":       conf,
        "score":            sc,
        "risk_reward_ratio": rrr,

        # ── Market context ───────────────────────────────
        "regime":           regime,
        "trend_direction":  trend_dir,
        "trend_strength":   trend_str,
        "breakout":         to_bool(breakout_flag),

        # ── Technical indicators ─────────────────────────
        "rsi":              rsi_now,
        "macd":             macd_now,
        "adx":              adx_now,
        "atr":              to_float(atr),

        # ── Volume ───────────────────────────────────────
        "volume_signal":    vol_label,
        "volume_vs_avg":    vol_ratio,

        # ── 52-week levels ───────────────────────────────
        "52w_high":         high52,
        "52w_low":          low52,
        "pct_from_52w_high": pct_hi,
        "pct_from_52w_low":  pct_lo,

        # ── Plain-English summary ────────────────────────
        "recommendation":   recommendation,
    }