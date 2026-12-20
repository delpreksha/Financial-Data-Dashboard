import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from database import load_portfolio_prices
from processing import (
    compute_risk_return_table,
    compute_portfolio_stats,
    generate_random_portfolios,
    compute_capm_metrics,
    compute_trading_signals
)

# ---- Page Config ----
st.set_page_config(page_title="Financial Concepts Visualization", layout="wide")
st.title("Financial Concepts Visualization")
st.caption("Exploring core finance concepts with real market data")

# ---- Sidebar ----
st.sidebar.header("Settings")
rf_rate = st.sidebar.slider("Risk-Free Rate (%)", 0.0, 10.0, 4.0, 0.25) / 100
st.sidebar.markdown("---")
st.sidebar.markdown("**Data Source:** Yahoo Finance")

# ---- Load Data ----
@st.cache_data
def load_prices():
    return load_portfolio_prices()

prices_df_full = load_prices()

# Separate market benchmark from investable stocks
market_ticker = "SPY"
stock_tickers = [c for c in prices_df_full.columns if c != market_ticker]

# Last 1 year of data for Tabs 1 & 2 (approx 252 trading days)
prices_df = prices_df_full.iloc[-252:]

# Daily returns
daily_returns = prices_df.pct_change().dropna()
stock_returns = daily_returns[stock_tickers]

st.sidebar.markdown("**Stocks:** " + ", ".join(stock_tickers))
st.sidebar.markdown(f"**Benchmark:** {market_ticker}")

# ---- Stock info (used across tabs) ----
stock_info = {
    "WMT": ("Walmart", "Consumer Staples"),
    "MSFT": ("Microsoft", "IT"),
    "GOOGL": ("Alphabet", "IT"),
    "INTC": ("Intel", "Semiconductors"),
    "NVDA": ("NVIDIA", "Semiconductors"),
    "JNJ": ("Johnson & Johnson", "Healthcare"),
    "TSLA": ("Tesla", "Automotive"),
    "JPM": ("JPMorgan Chase", "Finance"),
    "SPY": ("S&P 500 ETF", "Index"),
}

# ---- Tabs ----
tab1, tab2, tab3, tab4 = st.tabs([
    "Risk & Return",
    "CAPM & SML",
    "Diversification & Efficient Frontier",
    "Trading Signals"
])

# =========================================
# Tab 1: Risk & Return
# =========================================
with tab1:
    st.header("Risk & Return")
    st.markdown(f"""
    We compare these 8 stocks to the S&P 500 (SPY) to see which ones are truly worth the investment.

    **Mean Annual Return**: Shows how much money the stock made on average for a year.

    **Mean Annual Volatility**: Measures "risk" - how much the price swings up and down for a year.

    **Sharpe Ratio**: Measures "efficiency" - it tells us if the extra profit was worth the extra risk.

    *Risk-free rate = {rf_rate:.2%}, Market = {market_ticker}*
    """)

    risk_table = compute_risk_return_table(prices_df, rf_annual=rf_rate)

    risk_table["Company"] = risk_table.index.map(lambda t: stock_info.get(t, ("", ""))[0])
    risk_table["Sector"] = risk_table.index.map(lambda t: stock_info.get(t, ("", ""))[1])

    rr_display_cols = ["Company", "Sector", "Mean Return (Annualized)", "Annual Volatility", "Sharpe Ratio"]

    # Sort: group by sector, SPY last
    sector_order = ["Consumer Staples", "IT", "Semiconductors", "Healthcare", "Automotive", "Finance", "Index"]
    risk_table["_sector_rank"] = risk_table["Sector"].map({s: i for i, s in enumerate(sector_order)})
    risk_table_sorted = risk_table.sort_values(by="_sector_rank").drop(columns=["_sector_rank"])

    def highlight_benchmark(row):
        if risk_table_sorted.loc[row.name, "Sector"] == "Index":
            return ["background-color: #e8e8e8; font-style: italic"] * len(row)
        return [""] * len(row)

    st.dataframe(
        risk_table_sorted[rr_display_cols].style
        .format({
            "Mean Return (Annualized)": "{:.2%}",
            "Annual Volatility": "{:.2%}",
            "Sharpe Ratio": "{:.2f}",
        })
        .apply(highlight_benchmark, axis=1),
        width="stretch"
    )

    # ---- Stock Performance Chart ----
    st.markdown("---")
    st.subheader("Stock Performance in Past 1 Year")
    st.markdown("If you had invested **$100 in each stock** one year ago, here is what each investment would be worth today.")

    all_plot_tickers = stock_tickers + [market_ticker]
    cols = st.columns(len(all_plot_tickers))
    visible = []
    for i, ticker in enumerate(all_plot_tickers):
        with cols[i]:
            if st.checkbox(ticker, value=True, key=f"vis_{ticker}"):
                visible.append(ticker)

    growth = prices_df[all_plot_tickers] / prices_df[all_plot_tickers].iloc[0] * 100

    fig, ax = plt.subplots(figsize=(10, 5))
    for ticker in all_plot_tickers:
        if ticker in visible:
            style = {"linestyle": "--", "linewidth": 2, "color": "black"} if ticker == market_ticker else {"linewidth": 1.5}
            ax.plot(growth.index, growth[ticker], label=ticker, **style)
    ax.axhline(y=100, color="gray", linestyle=":", alpha=0.5, label="$100 invested")
    ax.set_xlabel("Date")
    ax.set_ylabel("Value ($)")
    ax.set_title("Stock Performance in Past 1 Year (Starting at $100)")
    if visible:
        ax.legend(loc="best", fontsize=9)
    import matplotlib.dates as mdates
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    plt.xticks(rotation=45)
    plt.tight_layout()
    st.pyplot(fig)

# =========================================
# Tab 2: CAPM & SML
# =========================================
with tab2:
    st.header("CAPM & Security Market Line")
    st.markdown(f"""
    The **Capital Asset Pricing Model (CAPM)** predicts a stock's expected return based on how it moves relative to the overall market (S&P 500 in this analysis).
    """)

    capm_df = compute_capm_metrics(daily_returns, market_ticker=market_ticker, rf_annual=rf_rate)

    capm_display = capm_df.copy()
    capm_display.insert(0, "Company", capm_display.index.map(lambda t: stock_info.get(t, ("", ""))[0]))
    capm_display.insert(1, "Sector", capm_display.index.map(lambda t: stock_info.get(t, ("", ""))[1]))

    # Add SPY row
    capm_display.loc[market_ticker] = {
        "Company": stock_info[market_ticker][0],
        "Sector": stock_info[market_ticker][1],
        "Beta": 1.0,
        "Expected Return (CAPM)": daily_returns[market_ticker].mean() * 252,
        "Actual Return": daily_returns[market_ticker].mean() * 252,
        "Jensen's Alpha": 0.0,
    }

    capm_display_cols = ["Company", "Sector", "Beta", "Expected Return (CAPM)", "Actual Return", "Jensen's Alpha"]

    sector_order = ["Consumer Staples", "IT", "Semiconductors", "Healthcare", "Automotive", "Finance", "Index"]
    capm_display["_sector_rank"] = capm_display["Sector"].map({s: i for i, s in enumerate(sector_order)})
    capm_sorted = capm_display.sort_values(by="_sector_rank").drop(columns=["_sector_rank"])

    def highlight_benchmark_capm(row):
        if capm_sorted.loc[row.name, "Sector"] == "Index":
            return ["background-color: #e8e8e8; font-style: italic"] * len(row)
        return [""] * len(row)

    st.dataframe(
        capm_sorted[capm_display_cols].style
        .format({
            "Beta": "{:.2f}",
            "Expected Return (CAPM)": "{:.2%}",
            "Actual Return": "{:.2%}",
            "Jensen's Alpha": "{:.2%}",
        })
        .apply(highlight_benchmark_capm, axis=1),
        width="stretch"
    )

    st.markdown(f"""
    $$\\text{{Expected Return}} = R_f + \\beta \\times (\\text{{Market Return}} - R_f)$$

    **Beta** $= \\dfrac{{\\text{{Covariance(Stock, Market)}}}}{{\\text{{Variance(Market)}}}}$ &nbsp;&nbsp;($\\beta > 1$ means more volatile than market)

    **Alpha** $= \\text{{Actual Return}} - \\text{{Expected Return}}$ &nbsp;&nbsp;(positive alpha = outperformance)

    *Risk-free rate = {rf_rate:.2%}, Market = {market_ticker}*
    """)

    # ---- Security Market Line ----
    st.markdown("---")
    st.subheader("Security Market Line")
    st.markdown("""
    The SML plots expected return vs beta. Stocks above the line have positive alpha (outperformance),
    stocks below have negative alpha (underperformance).
    """)
    market_annual_return = daily_returns[market_ticker].mean() * 252

    fig, ax = plt.subplots(figsize=(7, 4))

    beta_range = np.linspace(0, max(capm_df["Beta"].max() * 1.2, 1.5), 100)
    sml = rf_rate + beta_range * (market_annual_return - rf_rate)
    ax.plot(beta_range, sml * 100, "b-", linewidth=2, label="SML")

    for ticker, row in capm_df.iterrows():
        color = "green" if row["Jensen's Alpha"] > 0 else "red"
        ax.scatter(row["Beta"], row["Actual Return"] * 100, color=color, s=100, zorder=5, edgecolors="black")
        ax.annotate(ticker, (row["Beta"], row["Actual Return"] * 100),
                    textcoords="offset points", xytext=(8, 5), fontsize=10)

    ax.scatter(1.0, market_annual_return * 100, color="blue", marker="D", s=100, zorder=5, label=f"Market ({market_ticker})")
    ax.annotate(market_ticker, (1.0, market_annual_return * 100), textcoords="offset points", xytext=(8, 5), fontsize=10)

    ax.set_xlabel("Beta")
    ax.set_ylabel("Annual Average Return (%)")
    ax.set_title("Security Market Line")
    ax.legend()
    ax.set_xlim(left=0)
    ax.axhline(y=rf_rate * 100, color="gray", linestyle=":", alpha=0.5)
    plt.tight_layout()
    st.pyplot(fig)


# =========================================
# Tab 3: Portfolio Diversification
# =========================================
with tab3:
    st.header("Portfolio Diversification")
    st.markdown(r"""
    Portfolio risk depends not just on individual stock volatilities, but on how stocks move together (**correlation**).
    When correlations are < 1, diversification reduces portfolio risk.
    """)

    # Correlation matrix
    st.subheader("Correlation Matrix")
    corr = stock_returns.corr()

    fig, ax = plt.subplots(figsize=(4, 3.2), dpi=150)
    im = ax.imshow(corr.values, cmap="RdYlGn", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(corr.columns, fontsize=9)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("Pairwise Correlation of Daily Returns", fontsize=10)
    plt.tight_layout()
    st.pyplot(fig, use_container_width=False)

    st.markdown("---")

    # Portfolio weights
    st.subheader("Build Your Portfolio")
    st.markdown(r"""
    **Portfolio Return** is simply the weighted average of individual stock returns:

    $$R_p = w_1 R_1 + w_2 R_2 + \cdots + w_n R_n$$

    **Portfolio Risk** for a 2-stock portfolio:

    $$\sigma_p = \sqrt{w_1^2 \sigma_1^2 + w_2^2 \sigma_2^2 + 2 \, w_1 w_2 \, \sigma_1 \sigma_2 \, \rho_{12}}$$

    $w$ = Weight  
    $\sigma$ = Standard Deviation (Volatility)  
    $\rho_{12}$ = Correlation between the two stocks.
    
    Lower the correlation ($\rho_{12}$), lower the portfolio volatility. 
    
    """)
    st.markdown("**Adjust weights below:**")

    weight_cols = st.columns(len(stock_tickers))
    raw_weights = {}
    for i, ticker in enumerate(stock_tickers):
        with weight_cols[i]:
            raw_weights[ticker] = st.slider(ticker, 0, 100, 100 // len(stock_tickers), key=f"w_{ticker}")

    total = sum(raw_weights.values())
    if total == 0:
        st.warning("Set at least one weight > 0")
    else:
        weights = np.array([raw_weights[t] / total for t in stock_tickers])

        port_return, port_vol = compute_portfolio_stats(weights, stock_returns)
        sharpe = (port_return - rf_rate) / port_vol if port_vol > 0 else 0

        m1, m2, m3 = st.columns(3)
        m1.metric("Portfolio Return", f"{port_return:.2%}")
        m2.metric("Portfolio Volatility", f"{port_vol:.2%}")
        m3.metric("Sharpe Ratio", f"{sharpe:.2f}")

        st.markdown("**Normalized Weights:**")
        weight_df = pd.DataFrame({
            "Stock": stock_tickers,
            "Weight": [f"{w:.1%}" for w in weights]
        })
        st.dataframe(weight_df, hide_index=True)

    # ---- Efficient Frontier ----
    st.markdown("---")
    st.subheader("Efficient Frontier")
    st.markdown("""
    The **efficient frontier** is the set of portfolios offering the highest expected return for each level of risk.
    Portfolios below the frontier are sub-optimal. Each dot below is a randomly generated portfolio with different weight allocations.
    """)

    results = generate_random_portfolios(stock_returns, n=5000, rf=rf_rate)

    returns_arr = results[:, 0]
    vol_arr = results[:, 1]
    sharpe_arr = results[:, 2]

    min_vol_idx = vol_arr.argmin()
    max_sharpe_idx = sharpe_arr.argmax()

    # Build efficient frontier line by finding max return for each volatility bin
    n_bins = 50
    vol_min, vol_max = vol_arr.min(), vol_arr.max()
    bin_edges = np.linspace(vol_min, vol_max, n_bins + 1)
    frontier_vol = [vol_arr[min_vol_idx]]
    frontier_ret = [returns_arr[min_vol_idx]]
    for i in range(n_bins):
        mask = (vol_arr >= bin_edges[i]) & (vol_arr < bin_edges[i + 1])
        if mask.any():
            best = returns_arr[mask].max()
            mid = (bin_edges[i] + bin_edges[i + 1]) / 2
            if mid > vol_arr[min_vol_idx]:
                frontier_vol.append(mid)
                frontier_ret.append(best)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    scatter = ax.scatter(vol_arr * 100, returns_arr * 100, c=sharpe_arr, cmap="viridis", alpha=0.5, s=10)
    plt.colorbar(scatter, ax=ax, label="Sharpe Ratio")

    ax.plot([v * 100 for v in frontier_vol], [r * 100 for r in frontier_ret], "r--", linewidth=2, label="Efficient Frontier", zorder=4)

    ax.scatter(vol_arr[min_vol_idx] * 100, returns_arr[min_vol_idx] * 100,
               c="red", marker="*", s=300, label="Min Volatility", zorder=5)
    ax.scatter(vol_arr[max_sharpe_idx] * 100, returns_arr[max_sharpe_idx] * 100,
               c="gold", marker="*", s=300, label="Max Sharpe", zorder=5)

    ax.set_xlabel("Annual Volatility (%)")
    ax.set_ylabel("Annual Return (%)")
    ax.set_title("Efficient Frontier (5,000 Random Portfolios)")
    ax.legend()
    plt.tight_layout()
    st.pyplot(fig)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Minimum Volatility Portfolio**")
        st.metric("Return", f"{returns_arr[min_vol_idx]:.2%}")
        st.metric("Volatility", f"{vol_arr[min_vol_idx]:.2%}")
        st.metric("Sharpe", f"{sharpe_arr[min_vol_idx]:.2f}")
        min_w = pd.DataFrame({
            "Ticker": stock_tickers,
            "Weight": [f"{w:.1%}" for w in results[min_vol_idx, 3:]]
        })
        st.dataframe(min_w, hide_index=True)

    with col2:
        st.markdown("**Maximum Sharpe Ratio Portfolio**")
        st.metric("Return", f"{returns_arr[max_sharpe_idx]:.2%}")
        st.metric("Volatility", f"{vol_arr[max_sharpe_idx]:.2%}")
        st.metric("Sharpe", f"{sharpe_arr[max_sharpe_idx]:.2f}")
        max_w = pd.DataFrame({
            "Ticker": stock_tickers,
            "Weight": [f"{w:.1%}" for w in results[max_sharpe_idx, 3:]]
        })
        st.dataframe(max_w, hide_index=True)

# =========================================
# Tab 4: Trading Signals
# =========================================
with tab4:
    st.header("Trading Signals")
    st.markdown("""
    A **2-factor scoring system** to rate each stock as Buy, Hold, or Sell.

    | Factor | Score +1 | Score 0 | Score -1 |
    |---|---|---|---|
    | **Rolling Sharpe (60d)** | Sharpe > 1.0 | 0 to 1.0 | Sharpe < 0 |
    | **CAPM Alpha** | Alpha > 2% | -2% to 2% | Alpha < -2% |

    **Rating:** Both factors agree (+2) → Buy, both disagree (-2) → Sell, otherwise → Hold
    """)

    full_daily_returns = prices_df_full.pct_change().dropna()
    signals_df = compute_trading_signals(prices_df_full, full_daily_returns, market_ticker=market_ticker, rf_annual=rf_rate)

    signals_df.insert(0, "Company", signals_df.index.map(lambda t: stock_info.get(t, ("", ""))[0]))

    st.subheader("Current Ratings")
    st.markdown("Based on the scoring system above, here is this month's rating for each stock:")

    def color_rating(val):
        if val == "Buy":
            return "background-color: #c6efce; color: #006100; font-weight: bold"
        elif val == "Sell":
            return "background-color: #ffc7ce; color: #9c0006; font-weight: bold"
        return "background-color: #ffeb9c; color: #9c6500; font-weight: bold"

    def color_score(val):
        try:
            v = int(val)
            if v > 0: return "color: green"
            if v < 0: return "color: red"
        except (ValueError, TypeError):
            pass
        return ""

    st.dataframe(
        signals_df.style
        .map(color_rating, subset=["Rating"])
        .map(color_score, subset=["Sharpe Signal", "Alpha Signal", "Total Score"]),
        width="stretch"
    )
