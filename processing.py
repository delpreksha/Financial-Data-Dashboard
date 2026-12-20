import pandas as pd
import numpy as np


# ---- Portfolio Analysis Functions ----

def compute_risk_return_table(prices_df: pd.DataFrame, rf_annual: float = 0.04) -> pd.DataFrame:
    """Compute annualized return, volatility, and Sharpe ratio for each stock."""
    daily_returns = prices_df.pct_change().dropna()
    total_return = (prices_df.iloc[-1] / prices_df.iloc[0]) - 1
    mean_return = daily_returns.mean() * 252
    daily_std = daily_returns.std()
    annual_std = daily_std * np.sqrt(252)
    sharpe = (mean_return - rf_annual) / annual_std
    return pd.DataFrame({
        "Total Return": total_return,
        "Mean Return (Annualized)": mean_return,
        "Daily Std Dev": daily_std,
        "Annual Volatility": annual_std,
        "Sharpe Ratio": sharpe
    })


def compute_portfolio_stats(weights, daily_returns: pd.DataFrame) -> tuple:
    """Compute annualized portfolio return and volatility given weights."""
    weights = np.array(weights)
    annual_return = np.dot(weights, daily_returns.mean() * 252)
    cov_matrix = daily_returns.cov() * 252
    annual_std = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
    return annual_return, annual_std


def generate_random_portfolios(daily_returns: pd.DataFrame, n: int = 5000, rf: float = 0.04) -> np.ndarray:
    """Generate n random portfolios and return their return, volatility, sharpe, and weights."""
    n_assets = len(daily_returns.columns)
    results = np.zeros((n, 3 + n_assets))
    for i in range(n):
        w = np.random.random(n_assets)
        w /= w.sum()
        ret, std = compute_portfolio_stats(w, daily_returns)
        sharpe = (ret - rf) / std if std > 0 else 0
        results[i, :3] = [ret, std, sharpe]
        results[i, 3:] = w
    return results


def compute_capm_metrics(daily_returns: pd.DataFrame, market_ticker: str = "SPY", rf_annual: float = 0.04) -> pd.DataFrame:
    """Compute beta, CAPM expected return, actual return, and Jensen's alpha."""
    market_returns = daily_returns[market_ticker]
    rf_daily = rf_annual / 252
    market_excess = market_returns - rf_daily
    results = {}
    for ticker in daily_returns.columns:
        if ticker == market_ticker:
            continue
        stock_excess = daily_returns[ticker] - rf_daily
        beta = stock_excess.cov(market_excess) / market_excess.var()
        market_annual = market_returns.mean() * 252
        expected_return = rf_annual + beta * (market_annual - rf_annual)
        actual_return = daily_returns[ticker].mean() * 252
        alpha = actual_return - expected_return
        results[ticker] = {
            "Beta": round(beta, 4),
            "Expected Return (CAPM)": round(expected_return, 4),
            "Actual Return": round(actual_return, 4),
            "Jensen's Alpha": round(alpha, 4)
        }
    return pd.DataFrame(results).T


def compute_trading_signals(prices_df: pd.DataFrame, daily_returns: pd.DataFrame,
                            market_ticker: str = "SPY", rf_annual: float = 0.04) -> pd.DataFrame:
    """
    2-factor scoring system to generate Buy/Hold/Sell signals.

    Factors (each scored -1, 0, or +1):
    1. Rolling Sharpe Ratio: risk-adjusted return over 60 days
    2. CAPM Alpha: positive or negative

    Aggregate score -> rating:
      +2: Buy (both agree),  -2: Sell (both agree),  otherwise: Hold
    """
    stock_tickers = [c for c in prices_df.columns if c != market_ticker]
    capm_df = compute_capm_metrics(daily_returns, market_ticker=market_ticker, rf_annual=rf_annual)
    rf_daily = rf_annual / 252

    results = {}
    for ticker in stock_tickers:
        returns = daily_returns[ticker]

        # Factor 1: Rolling Sharpe Ratio (60-day)
        excess = returns - rf_daily
        rolling_mean = excess.rolling(60).mean().iloc[-1]
        rolling_std = excess.rolling(60).std().iloc[-1]
        sharpe_60d = (rolling_mean / rolling_std * np.sqrt(252)) if rolling_std > 0 else 0
        if sharpe_60d > 1.0:
            sharpe_score = 1
        elif sharpe_60d < 0:
            sharpe_score = -1
        else:
            sharpe_score = 0

        # Factor 2: CAPM Alpha — positive = outperforming, negative = underperforming
        alpha = capm_df.loc[ticker, "Jensen's Alpha"] if ticker in capm_df.index else 0
        if alpha > 0.02:
            alpha_score = 1
        elif alpha < -0.02:
            alpha_score = -1
        else:
            alpha_score = 0

        total_score = sharpe_score + alpha_score
        if total_score >= 2:
            rating = "Buy"
        elif total_score <= -2:
            rating = "Sell"
        else:
            rating = "Hold"

        results[ticker] = {
            "Sharpe (60d)": round(sharpe_60d, 2),
            "Sharpe Signal": sharpe_score,
            "Alpha": round(alpha, 4) if isinstance(alpha, float) else alpha,
            "Alpha Signal": alpha_score,
            "Total Score": total_score,
            "Rating": rating
        }

    return pd.DataFrame(results).T


def _compute_score(sharpe_60d, alpha):
    """Compute total score and rating for a single stock at a single point in time."""
    sharpe_score = 1 if sharpe_60d > 1.0 else (-1 if sharpe_60d < 0 else 0)
    alpha_score = 1 if alpha > 0.02 else (-1 if alpha < -0.02 else 0)

    total = sharpe_score + alpha_score
    if total >= 2:
        return "Buy", total
    elif total <= -2:
        return "Sell", total
    return "Hold", total


def backtest_signals(prices_df: pd.DataFrame, market_ticker: str = "SPY",
                     rf_annual: float = 0.04, eval_period: int = 21,
                     monthly_invest: float = 100.0) -> tuple:
    """
    SIP-based backtest with detailed per-month snapshots.

    Returns:
      - summary_df: one row per month (for chart)
      - detail_rows: four rows per month (Signal, Present Value, Invested, Total Value)
      - stock_tickers: list of stock column names
    """
    stock_tickers = [c for c in prices_df.columns if c != market_ticker]
    lookback = 252  # fixed 1-year window for every evaluation point
    min_lookback = lookback
    eval_dates = list(range(min_lookback, len(prices_df) - 1, eval_period))
    if not eval_dates:
        return pd.DataFrame(), [], stock_tickers

    positions = {t: 0.0 for t in stock_tickers}
    cash_residue = 0.0
    total_invested = 0.0
    spy_shares = 0.0
    ew_positions = {t: 0.0 for t in stock_tickers}  # equal-weight benchmark

    summary_rows = []
    detail_rows = []
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                   "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    for i, idx in enumerate(eval_dates):
        end_idx = min(idx + eval_period, len(prices_df) - 1)
        date = prices_df.index[end_idx]
        month_label = f"{month_names[date.month - 1]} {str(date.year)[-2:]}"

        # --- Step 1: Update existing positions with price movement ---
        value_before = {}
        for ticker in stock_tickers:
            ret = (prices_df[ticker].iloc[end_idx] / prices_df[ticker].iloc[idx]) - 1
            if positions[ticker] > 0:
                positions[ticker] *= (1 + ret)
            ew_positions[ticker] *= (1 + ret)
            value_before[ticker] = positions[ticker]

        # --- Step 2: Compute signals (fixed 1-year lookback window) ---
        start_idx = max(0, end_idx - lookback)
        prices_slice = prices_df.iloc[start_idx:end_idx]
        returns_slice = prices_slice.pct_change().dropna()
        if len(returns_slice) < 63:
            continue

        market_ret = returns_slice[market_ticker]
        rf_daily = rf_annual / 252
        market_excess = market_ret - rf_daily
        market_annual = market_ret.mean() * 252

        signals = {}
        for ticker in stock_tickers:
            stock_excess = returns_slice[ticker] - rf_daily
            beta = stock_excess.cov(market_excess) / market_excess.var()
            expected = rf_annual + beta * (market_annual - rf_annual)
            actual = returns_slice[ticker].mean() * 252
            alpha = actual - expected

            # Rolling Sharpe (60-day)
            excess_60 = stock_excess.iloc[-60:] if len(stock_excess) >= 60 else stock_excess
            sharpe_60d = (excess_60.mean() / excess_60.std() * np.sqrt(252)) if excess_60.std() > 0 else 0

            signal, _ = _compute_score(sharpe_60d, alpha)
            signals[ticker] = signal

        # --- Step 3: Sell stocks rated "Sell" ---
        amount_change = {t: 0.0 for t in stock_tickers}
        sell_proceeds = 0.0
        for ticker in stock_tickers:
            if signals[ticker] == "Sell" and positions[ticker] > 0:
                sell_proceeds += positions[ticker]
                amount_change[ticker] = -positions[ticker]
                positions[ticker] = 0.0

        # --- Step 4: Compute available cash ---
        available_cash = monthly_invest + sell_proceeds + cash_residue
        total_invested += monthly_invest
        cash_before = cash_residue
        cash_residue = 0.0

        # --- Step 5: Distribute cash among Buy stocks ---
        buy_list = [t for t in stock_tickers if signals[t] == "Buy"]
        if buy_list:
            per_stock = available_cash / len(buy_list)
            for ticker in buy_list:
                amount_change[ticker] = per_stock
                positions[ticker] += per_stock
        else:
            cash_residue = available_cash

        # --- Step 6: Market benchmark (DCA into SPY) ---
        spy_price = prices_df[market_ticker].iloc[end_idx]
        spy_shares += monthly_invest / spy_price
        market_value = spy_shares * spy_price

        # --- Step 7: Equal-weight benchmark (DCA into all 8 stocks) ---
        ew_per_stock = monthly_invest / len(stock_tickers)
        for ticker in stock_tickers:
            ew_positions[ticker] += ew_per_stock
        ew_value = sum(ew_positions.values())

        portfolio_value = sum(positions.values()) + cash_residue

        # --- Build summary row (for chart) ---
        summary_rows.append({
            "Date": date,
            "Portfolio ($)": portfolio_value,
            "Invested ($)": total_invested,
            "Market ($)": market_value,
            "Equal-Weight ($)": ew_value
        })

        # --- Build 4 detail rows ---
        # Only first row of the group shows the month label
        # Row 1: Signal
        r1 = {"Month": month_label, "Detail": "Signal"}
        for t in stock_tickers:
            r1[t] = signals[t]
        r1["Cash"] = ""
        r1["Total"] = ""

        # Row 2: Present Value (after price movement, before buy/sell action)
        r2 = {"Month": "", "Detail": "Present Value"}
        for t in stock_tickers:
            r2[t] = f"${value_before[t]:.2f}" if value_before[t] > 0.005 else "—"
        r2["Cash"] = f"${cash_before + monthly_invest + sell_proceeds:.2f}" if buy_list else f"${available_cash:.2f}"
        r2["Total"] = ""

        # Row 3: Invested This Month (+ = bought, - = sold, 0 = hold)
        r3 = {"Month": "", "Detail": "Action ($)"}
        for t in stock_tickers:
            v = amount_change[t]
            if v > 0.005:
                r3[t] = f"+${v:.2f}"
            elif v < -0.005:
                r3[t] = f"-${abs(v):.2f}"
            else:
                r3[t] = "—"
        r3["Cash"] = f"-${available_cash:.2f}" if buy_list else "—"
        r3["Total"] = f"+${monthly_invest:.0f} SIP"

        # Row 4: Total Value (final position after all actions)
        r4 = {"Month": "", "Detail": "Final Value"}
        for t in stock_tickers:
            r4[t] = f"${positions[t]:.2f}" if positions[t] > 0.005 else "—"
        r4["Cash"] = f"${cash_residue:.2f}" if cash_residue > 0.005 else "—"
        r4["Total"] = f"${portfolio_value:.2f}"

        detail_rows.extend([r1, r2, r3, r4])

    return pd.DataFrame(summary_rows), pd.DataFrame(detail_rows), stock_tickers
