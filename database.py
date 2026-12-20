import sqlite3
import pandas as pd


def save_portfolio_prices(df: pd.DataFrame, db_name: str = "finance.db"):
    """Save multi-stock price DataFrame to SQLite."""
    conn = sqlite3.connect(db_name)
    df.to_sql("portfolio_prices", conn, if_exists="replace", index=True)
    conn.close()


def load_portfolio_prices(db_name: str = "finance.db") -> pd.DataFrame:
    """Load multi-stock price DataFrame from SQLite."""
    conn = sqlite3.connect(db_name)
    df = pd.read_sql("SELECT * FROM portfolio_prices", conn, index_col="Date", parse_dates=["Date"])
    conn.close()
    return df