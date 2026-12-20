import subprocess
import sys

from ingestion import fetch_multiple_stocks
from database import save_portfolio_prices

# ---- Configuration ----
STOCKS = ["WMT", "MSFT", "GOOGL", "INTC", "NVDA", "JNJ", "TSLA", "JPM"]
MARKET = "SPY"
PERIOD = "2y"

# ---- Fetch portfolio data ----
all_tickers = STOCKS + [MARKET]
print(f"Fetching data: {', '.join(all_tickers)}...")
prices_df = fetch_multiple_stocks(all_tickers, period=PERIOD)
save_portfolio_prices(prices_df)
print("Data saved.")

# ---- Launch dashboard ----
print("Launching dashboard...")
subprocess.run([sys.executable, "-m", "streamlit", "run", "dashboard.py"])
