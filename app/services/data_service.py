import yfinance as yf
import pandas as pd

def fetch_data(symbol: str, interval="1d", period="6mo") -> pd.DataFrame:
    df = yf.download(symbol, interval=interval, period=period)

    if df.empty:
        raise ValueError(f"No data found for symbol: {symbol}")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df.dropna(inplace=True)

    return df