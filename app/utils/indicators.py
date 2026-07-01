import ta

def add_indicators(df):

    # Ensure it's a Series (CRITICAL FIX)
    close = df["Close"]
    if hasattr(close, "values") and len(close.shape) > 1:
        close = close.squeeze()

    df["MA200"] = close.rolling(200).mean()
    df["RSI"] = ta.momentum.RSIIndicator(close).rsi()

    return df