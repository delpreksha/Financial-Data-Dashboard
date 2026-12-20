import yfinance as yf
import pandas as pd


def fetch_multiple_stocks(tickers: list, period: str = "1y") -> pd.DataFrame:
    """
    Fetch closing prices for multiple stocks
    """
    data = yf.download(tickers, period=period)
    if isinstance(data.columns, pd.MultiIndex):
        data = data["Close"]
    data.index.name = "Date"
    data = data.dropna()
    return data