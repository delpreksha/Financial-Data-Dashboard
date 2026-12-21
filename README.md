# Financial Data Dashboard

An interactive financial analytics dashboard built using Python and Streamlit for stock market analysis, risk assessment, portfolio optimization, and quantitative modelling.

The application implements an end-to-end pipeline covering data ingestion, preprocessing, persistent storage, financial computations, and interactive visualization. It analyzes two years of historical market data across eight stocks from six sectors, using SPY as the market benchmark.

## Key Features

- **Risk-Return Analysis:** Annualized returns, volatility, Sharpe ratio, and comparative stock performance.
- **CAPM Analysis:** Beta, Jensen's Alpha, expected returns, and Security Market Line visualization.
- **Portfolio Optimization:** Correlation analysis, covariance-based risk estimation, customizable asset allocation, and simulation of 5,000 portfolios to approximate the efficient frontier.
- **Trading Signals:** Rule-based Buy, Hold, and Sell classifications using rolling Sharpe ratios and CAPM Alpha.
- **Interactive Dashboard:** Dynamic stock selection, adjustable portfolio weights, risk-free rate customization, and financial visualizations.

## Dashboard Preview

*Dashboard screenshots coming soon.*

---

## Tech Stack

- **Language:** Python
- **Computing:** Pandas, NumPy
- **Visualization:** Matplotlib, Streamlit
- **Data Source:** Yahoo Finance (yfinance)
- **Database:** SQLite

## Architecture

```text
Data Ingestion (Yahoo Finance)
            |
Data Cleaning and Preprocessing
            |
      SQLite Database
            |
Financial and Statistical Modelling
            |
 Interactive Streamlit Dashboard
```

## Project Structure

| File | Description |
|---|---|
| `ingestion.py` | Historical market data retrieval and preprocessing |
| `database.py` | Persistent data storage and retrieval |
| `processing.py` | Financial models and statistical computations |
| `dashboard.py` | Interactive dashboard and visualizations |
| `run.py` | Pipeline orchestration and application launch |

---

This project is intended for educational and quantitative research purposes. Financial models and trading signals are based on historical data and do not constitute investment advice.
