"""
routes.py  –  FastAPI routes for all signal and screener endpoints
"""

import math
from datetime import datetime, timedelta
from typing import Optional

import ta
from fastapi import APIRouter, HTTPException, Query

from app.services.data_service import fetch_data
from app.utils.indicators import add_indicators
from app.services.market_condition import detect_market
from app.services.strategy import trend_rsi_strategy
from app.services.risk import risk_management
from app.services.notifier import send_telegram
from app.services_v2.engine import run_advanced_engine
from app.services_v2.screener import run_screener


router = APIRouter()


# ══════════════════════════════════════════════════════════════════════════════
# SHARED HELPERS
# ══════════════════════════════════════════════════════════════════════════════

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


def _rrr(price: float, sl: float, target: float) -> float:
    risk   = price - sl
    reward = target - price
    return round(reward / risk, 2) if risk > 0 else 0.0


def _rsi_label(rsi: float) -> str:
    if rsi >= 70: return "OVERBOUGHT"
    if rsi <= 30: return "OVERSOLD"
    return "NEUTRAL"


def _volume_label(df):
    vol_today = float(df["Volume"].iloc[-1])
    vol_avg   = float(df["Volume"].rolling(20).mean().iloc[-1])
    if vol_avg == 0:
        return "UNKNOWN", 0.0
    ratio = round(vol_today / vol_avg, 2)
    label = ("VERY_HIGH" if ratio >= 2.0 else
             "HIGH"      if ratio >= 1.3 else
             "NORMAL"    if ratio >= 0.7 else "LOW")
    return label, ratio


def _recommendation_v1(signal, market, rsi_label, vol_label, rrr,
                        days_target, target, days_sl, sl):
    action_map = {"BUY": "✅ BUY", "SELL": "🔴 SELL", "HOLD": "⏸ HOLD"}
    base  = action_map.get(signal, "⏸ HOLD")
    today = datetime.today()
    return (
        f"{base} | Market: {market} | RSI: {rsi_label} | Volume: {vol_label} | R:R = 1:{rrr} | "
        f"Target ₹{target} in ~{days_target} trading days ({_add_trading_days(today, days_target)}) | "
        f"Stop-loss ₹{sl} risk in ~{days_sl} trading days ({_add_trading_days(today, days_sl)})"
    )


# ══════════════════════════════════════════════════════════════════════════════
# V1  /signal/{symbol}
# ══════════════════════════════════════════════════════════════════════════════

@router.get("/signal/{symbol}", summary="V1 signal for a given symbol")
def get_signal(symbol: str):
    try:
        df    = fetch_data(symbol)
        df    = add_indicators(df)

        close = df["Close"].squeeze()
        atr_series = ta.volatility.AverageTrueRange(
            df["High"], df["Low"], close
        ).average_true_range()

        market    = detect_market(df)
        signal    = trend_rsi_strategy(df)
        price     = float(df["Close"].iloc[-1])
        atr_val   = float(atr_series.iloc[-1])
        rsi_val   = float(df["RSI"].iloc[-1])
        sl, tgt   = risk_management(price)
        sl, tgt   = float(sl), float(tgt)

        today       = datetime.today()
        days_target = _estimate_days(price, tgt, atr_val)
        days_sl_    = _estimate_days(price, sl,  atr_val)

        rrr        = _rrr(price, sl, tgt)
        vol_lbl, vol_ratio = _volume_label(df)

        high52 = round(float(df["High"].rolling(min(252, len(df))).max().iloc[-1]), 2)
        low52  = round(float(df["Low"].rolling(min(252, len(df))).min().iloc[-1]),  2)

        return {
            "symbol":                 symbol,
            "signal":                 signal,
            "price":                  round(price, 2),
            "stop_loss":              round(sl,    2),
            "target":                 round(tgt,   2),
            "target_expected_days":   days_target,
            "target_expected_date":   _add_trading_days(today, days_target),
            "stoploss_expected_days": days_sl_,
            "stoploss_expected_date": _add_trading_days(today, days_sl_),
            "risk_reward_ratio":      rrr,
            "market_type":            market,
            "rsi":                    round(rsi_val, 2),
            "rsi_zone":               _rsi_label(rsi_val),
            "atr":                    round(atr_val, 2),
            "volume_signal":          vol_lbl,
            "volume_vs_avg":          vol_ratio,
            "52w_high":               high52,
            "52w_low":                low52,
            "pct_from_52w_high":      round(((price - high52) / high52) * 100, 2),
            "pct_from_52w_low":       round(((price - low52)  / low52)  * 100, 2),
            "recommendation":         _recommendation_v1(
                signal, market, _rsi_label(rsi_val), vol_lbl, rrr,
                days_target, round(tgt, 2), days_sl_, round(sl, 2)
            ),
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ══════════════════════════════════════════════════════════════════════════════
# V2  /v2/signal-advanced/{symbol}
# ══════════════════════════════════════════════════════════════════════════════

@router.get("/v2/signal-advanced/{symbol}", summary="V2 advanced signal for a given symbol")
def advanced_signal(symbol: str):
    try:
        return run_advanced_engine(symbol)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ══════════════════════════════════════════════════════════════════════════════
# SCREENER  –  no symbol needed, fully automatic
# ══════════════════════════════════════════════════════════════════════════════

@router.get(
    "/v2/screener/top-picks",
    summary="Auto-screen top NSE BUY picks (no symbol needed)",
)
def screener_top_picks(
    min_score:  int   = Query(default=4,   ge=0,   le=10),
    max_days:   int   = Query(default=20,  ge=1,   le=60),
    min_rrr:    float = Query(default=1.2, ge=0.5, le=5.0),
    min_upside: float = Query(default=3.0, ge=0.0, le=50.0),
    limit:      int   = Query(default=15,  ge=1,   le=50),
    cap_filter: str   = Query(default="ALL"),
):
    try:
        return run_screener(
            min_score=min_score,
            max_days=max_days,
            min_rrr=min_rrr,
            min_upside=min_upside,
            limit=limit,
            cap_filter=cap_filter.upper(),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/v2/screener/strong-buys",
            summary="Only STRONG_BUY signals – highest conviction picks")
def screener_strong_buys(
    limit:      int = Query(default=10, ge=1, le=30),
    cap_filter: str = Query(default="ALL"),
):
    try:
        return run_screener(
            min_score=5, max_days=15, min_rrr=1.5,
            min_upside=5.0, limit=limit,
            cap_filter=cap_filter.upper(),
            actions=["STRONG_BUY"],
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/v2/screener/breakouts",
            summary="Stocks breaking 20-day high with strong volume")
def screener_breakouts(
    limit:      int = Query(default=10, ge=1, le=30),
    cap_filter: str = Query(default="ALL"),
):
    try:
        result = run_screener(
            min_score=3, max_days=20, min_rrr=1.0,
            min_upside=2.0, limit=50,
            cap_filter=cap_filter.upper(),
        )
        picks = [r for r in result["top_picks"] if r.get("breakout")][:limit]
        result.update({"top_picks": picks, "showing": len(picks),
                        "endpoint_note": "Filtered to breakout stocks only"})
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/v2/screener/mid-small-gems",
            summary="Best mid & small cap picks with high upside potential")
def screener_mid_small(
    limit: int = Query(default=10, ge=1, le=30),
):
    try:
        result = run_screener(
            min_score=3, max_days=20, min_rrr=1.2,
            min_upside=5.0, limit=50, cap_filter="ALL",
        )
        picks = [r for r in result["top_picks"]
                 if r.get("cap_category") in ("MID_CAP", "SMALL_CAP")][:limit]
        result.update({"top_picks": picks, "showing": len(picks)})
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))