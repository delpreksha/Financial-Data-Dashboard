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

![Risk-Return Analysis](Screenshots/risk-return-analysis.png)

<table>
  <tr>
    <td width="50%">
      <img src="Screenshots/security-market-line.png" alt="Security Market Line" width="100%">
    </td>
    <td width="50%">
      <img src="Screenshots/portfolio-diversification.png" alt="Portfolio Diversification" width="100%">
    </td>
  </tr>
  <tr>
    <td width="50%">
      <img src="Screenshots/efficient-frontier.png" alt="Efficient Frontier" width="100%">
    </td>
    <td width="50%">
      <img src="Screenshots/trading-signals.png" alt="Trading Signals" width="100%">
    </td>
  </tr>
</table>

[View all dashboard screenshots](Screenshots/)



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
