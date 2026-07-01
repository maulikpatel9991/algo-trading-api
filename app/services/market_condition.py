def detect_market(df):
    if df['Close'].rolling(20).std().iloc[-1] > 2:
        return "VOLATILE"
    elif df['Close'].iloc[-1] > df['MA200'].iloc[-1]:
        return "TREND"
    else:
        return "SIDEWAYS"