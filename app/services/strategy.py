def trend_rsi_strategy(df):
    if df['Close'].iloc[-1] > df['MA200'].iloc[-1]:
        if df['RSI'].iloc[-1] < 40:
            return "BUY"
        elif df['RSI'].iloc[-1] > 70:
            return "SELL"
    return "HOLD"