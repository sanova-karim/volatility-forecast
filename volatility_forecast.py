"""
Volatility forecasting project (version 2)
==========================================

Purpose
-------
Test whether volatility observed in one month helps forecast volatility in the
following month, and measure how much better a regression forecast is than a
simple baseline forecast. The test is repeated for several assets so that the
conclusion does not rest on a single ticker.

Definitions
-----------
Daily return
    Percentage change in price from one trading day to the next:
    (price_today / price_yesterday) - 1.

Volatility
    The standard deviation of daily returns. A larger value means prices moved
    more from day to day. Volatility measures the size of price swings, not
    their direction.

Realized monthly volatility
    The standard deviation of the daily returns inside one calendar month,
    scaled to an annual figure so that values are comparable to the usual
    market convention (for example "VIX-style" percentages).

Forecasts compared
------------------
1. Baseline: next month's volatility equals this month's volatility.
2. Regression: a linear model that uses this month's volatility and the
   average volatility of the last three months.

How the forecasts are tested (walk-forward testing)
---------------------------------------------------
Version 1 used one split: fit on the first 70 percent of months, test on the
last 30 percent. A single split can flatter or punish a model by luck.

Version 2 repeats the process month by month:

    1. Fit the regression on the first 60 months only.
    2. Forecast month 61 and record the miss.
    3. Add month 61 to the training data, refit, forecast month 62.
    4. Continue to the end of the data.

Every forecast is made by a model that has seen only the past, so there is no
look-ahead bias, and the error is measured over many months instead of one
block. The baseline forecast is scored on exactly the same months.

Usage
-----
    pip install yfinance pandas matplotlib scikit-learn

    python volatility_forecast.py                  # default basket of tickers
    python volatility_forecast.py SPY AAPL TSLA    # only the tickers typed
    python volatility_forecast.py SPY --years 20   # different history length

When tickers are typed on the command line they replace the default basket.
"""

import argparse

import numpy as np
import pandas as pd
import matplotlib

# The program only saves charts to PNG files and never opens a window. The
# "Agg" backend draws straight to files and does not use the Tk window system.
# Without this line, Matplotlib on Windows may create hidden Tk windows, which
# can raise "RuntimeError: main thread is not in main loop" when the program
# creates and closes many charts. The line must come before pyplot is imported.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import yfinance as yf
from sklearn.linear_model import LinearRegression


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

# Default basket, used when no tickers are typed on the command line.
# The basket mixes a broad index, large technology stocks and two retailers.
# It should be chosen BEFORE looking at results and reported in full. Removing
# tickers on which the regression lost would make the summary misleading.
DEFAULT_TICKERS = ["SPY", "AAPL", "NVDA", "WMT", "DKS"]

# Columns of the monthly table that the regression uses as inputs.
FEATURES = ["vol_now", "vol_3m_avg"]

# Months of history required before the first forecast is made.
MIN_TRAIN_MONTHS = 60

# Fewest forecast months worth reporting. With fewer, the error figures are
# too noisy to mean much, so the ticker is skipped.
MIN_TEST_MONTHS = 24


# ---------------------------------------------------------------------------
# Step 1: load the data
# ---------------------------------------------------------------------------
def load_prices(ticker, years=10):
    """Download daily closing prices for one ticker from Yahoo Finance.

    Parameters
    ----------
    ticker : str
        Symbol such as "SPY", "AAPL" or "BTC-USD".
    years : int
        Length of history to download. Ten years gives roughly 120 monthly
        observations. Some tickers have less history than requested, in which
        case everything available is returned.

    Returns
    -------
    pandas.Series
        Closing prices indexed by date. Empty if nothing could be downloaded.
    """
    # auto_adjust=True adjusts prices for stock splits and dividends, so that
    # returns computed from them reflect what an investor actually earned.
    data = yf.download(ticker, period=f"{years}y", auto_adjust=True, progress=False)

    # Recent yfinance versions return two-level column labels such as
    # ("Close", "SPY"). Keeping only the first level allows data["Close"] to
    # select the closing-price column in both old and new versions.
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    if data.empty:
        return pd.Series(dtype=float)

    # dropna() removes days with missing prices so that later calculations
    # do not produce undefined values.
    return data["Close"].dropna()


# ---------------------------------------------------------------------------
# Step 2: convert daily prices into one volatility value per month
# ---------------------------------------------------------------------------
def trading_days_per_year(ticker):
    """Return the number of trading days per year used to annualize volatility.

    Stocks and ETFs trade about 252 days a year. Cryptocurrencies such as
    BTC-USD trade every day, so 365 applies. Using 252 for a crypto asset
    would understate its annualized volatility by roughly one sixth.
    """
    return 365 if ticker.upper().endswith("-USD") else 252


def monthly_volatility(prices, days_per_year=252):
    """Compute annualized realized volatility for each calendar month.

    Returns
    -------
    pandas.Series
        Index: calendar month (for example 2024-03).
        Values: annualized volatility in percent.
    """
    # pct_change() gives each day's return relative to the previous day.
    # The first day has no previous day, so its value is missing and is dropped.
    daily_returns = prices.pct_change().dropna()

    # to_period("M") labels every date with its calendar month. Grouping by
    # that label collects all daily returns that belong to the same month.
    by_month = daily_returns.groupby(daily_returns.index.to_period("M"))

    # std() of each month's daily returns is that month's realized volatility,
    # still expressed per day at this point.
    daily_scale_vol = by_month.std()

    # Annualization: if daily returns are independent, variance grows in
    # proportion to time, so volatility grows with the square root of time.
    # Multiplying by 100 expresses the result as a percentage.
    return daily_scale_vol * np.sqrt(days_per_year) * 100


# ---------------------------------------------------------------------------
# Step 3: build the table used for fitting and testing
# ---------------------------------------------------------------------------
def build_dataset(vol):
    """Arrange monthly volatility into inputs (features) and a target.

    Each row describes one month using only information available at its end,
    paired with the value to be predicted: the next month's volatility.

    Columns
    -------
    vol_now    : volatility of the current month (feature 1)
    vol_3m_avg : average volatility of the current and previous two months
                 (feature 2)
    vol_next   : volatility of the following month (target)
    """
    df = pd.DataFrame({"vol_now": vol})

    # rolling(3).mean() averages each month with the two months before it.
    # Averaging smooths out one unusually calm or turbulent month.
    df["vol_3m_avg"] = df["vol_now"].rolling(3).mean()

    # shift(-1) moves every value up one row, so each row receives the value
    # from the following month. This creates the quantity to be forecast.
    df["vol_next"] = df["vol_now"].shift(-1)

    # The first two rows lack a 3-month average, and the final row has no
    # following month yet. Rows with any missing value are removed.
    return df.dropna()


# ---------------------------------------------------------------------------
# Step 4: walk-forward testing
# ---------------------------------------------------------------------------
def walk_forward(df, min_train=MIN_TRAIN_MONTHS):
    """Forecast every month after the first `min_train`, one month at a time.

    For the row at position i, the regression is fitted on rows 0 to i-1 only.
    The target of row i-1 is the volatility of month i, which is already known
    at the end of month i, so nothing from the future is used. The fitted
    model then forecasts the target of row i.

    Returns
    -------
    pandas.DataFrame
        One row per forecast, with columns:
        actual     : the volatility that really occurred the following month
        regression : the regression forecast of it
        baseline   : the baseline forecast of it (this month's volatility)
        The index is the month in which each forecast was made.
    """
    months, actual, regression, baseline = [], [], [], []

    for i in range(min_train, len(df)):
        # Everything before row i is available for fitting.
        train = df.iloc[:i]
        model = LinearRegression()
        model.fit(train[FEATURES], train["vol_next"])

        # Row i supplies the inputs for the forecast. Double brackets keep it
        # as a one-row table, which is the shape that predict() expects.
        row = df.iloc[[i]]
        months.append(df.index[i])
        actual.append(row["vol_next"].iloc[0])
        regression.append(model.predict(row[FEATURES])[0])
        baseline.append(row["vol_now"].iloc[0])

    return pd.DataFrame(
        {"actual": actual, "regression": regression, "baseline": baseline},
        index=pd.PeriodIndex(months, freq="M"),
    )


# ---------------------------------------------------------------------------
# Step 5: error measures
# ---------------------------------------------------------------------------
def rmse(actual, predicted):
    """Root mean squared error between actual and predicted values.

    Computation: square each error, average the squares, take the square root.
    Squaring penalizes large misses more than small ones. The result is in the
    same units as the data (here, volatility percentage points). A smaller
    value means a more accurate forecast.
    """
    errors = np.asarray(actual) - np.asarray(predicted)
    return float(np.sqrt(np.mean(errors ** 2)))


def mae(actual, predicted):
    """Mean absolute error between actual and predicted values.

    Computation: take the absolute value of each error and average them. Every
    miss counts in proportion to its size, so a few large misses affect MAE
    less than they affect RMSE. Reporting both gives a fuller picture.
    """
    errors = np.asarray(actual) - np.asarray(predicted)
    return float(np.mean(np.abs(errors)))


# ---------------------------------------------------------------------------
# Step 6: describe the fitted relationship
# ---------------------------------------------------------------------------
def describe_model(df):
    """Fit the regression once on ALL months, to describe the relationship.

    This fit is for interpretation only. It is not used to score forecasts,
    because it has seen every month, including the ones being scored.

    Returns
    -------
    tuple of (weight on vol_now, weight on vol_3m_avg, intercept, long-run level)
        The long-run level is the volatility at which the forecast equals the
        current value, i.e. the level the model pulls volatility toward:
        intercept / (1 - sum of weights). It is NaN if the weights sum to
        nearly 1 or more, in which case no stable long-run level exists.
    """
    model = LinearRegression()
    model.fit(df[FEATURES], df["vol_next"])

    weight_now, weight_avg = model.coef_
    denominator = 1.0 - weight_now - weight_avg
    long_run = model.intercept_ / denominator if denominator > 0.05 else float("nan")
    return float(weight_now), float(weight_avg), float(model.intercept_), float(long_run)


# ---------------------------------------------------------------------------
# Step 7: chart
# ---------------------------------------------------------------------------
def save_chart(ticker, results):
    """Plot actual volatility against both forecasts and save it as a PNG."""
    # Each row is labelled by the month the forecast was made in, but it
    # predicts the following month. Adding 1 shifts the labels to the month
    # that was being predicted. Matplotlib plots timestamps, not periods.
    dates = (results.index + 1).to_timestamp()

    plt.figure(figsize=(10, 5))
    plt.plot(dates, results["actual"], label="Actual", color="black")
    plt.plot(dates, results["baseline"], label="Baseline (same as this month)", alpha=0.7)
    plt.plot(dates, results["regression"], label="Regression (walk-forward)", alpha=0.7)
    plt.title(f"{ticker}: forecasting next month's volatility")
    plt.ylabel("Annualized volatility (%)")
    plt.legend()
    plt.tight_layout()
    filename = f"{ticker}_vol_forecast.png"
    plt.savefig(filename, dpi=150)

    # close() frees the figure. Without it, a long list of tickers would keep
    # every chart in memory.
    plt.close()
    return filename


# ---------------------------------------------------------------------------
# Step 8: run the experiment for one ticker
# ---------------------------------------------------------------------------
def run_one(ticker, years):
    """Run the full experiment for one ticker.

    Returns a dictionary of results, or None if the ticker has to be skipped
    (download failed, or too little history for a meaningful test).
    """
    try:
        prices = load_prices(ticker, years)
    except Exception as error:
        print(f"{ticker}: download failed ({error}), skipped")
        return None

    if prices.empty:
        print(f"{ticker}: no data returned, skipped")
        return None

    vol = monthly_volatility(prices, trading_days_per_year(ticker))
    df = build_dataset(vol)

    needed = MIN_TRAIN_MONTHS + MIN_TEST_MONTHS
    if len(df) < needed:
        print(f"{ticker}: only {len(df)} months of data, need {needed}, skipped")
        return None

    results = walk_forward(df)

    # Both forecasts are scored on the same months against the same actuals.
    reg_rmse = rmse(results["actual"], results["regression"])
    base_rmse = rmse(results["actual"], results["baseline"])
    reg_mae = mae(results["actual"], results["regression"])
    base_mae = mae(results["actual"], results["baseline"])

    weight_now, weight_avg, intercept, long_run = describe_model(df)
    chart = save_chart(ticker, results)

    print(f"{ticker}: {len(results)} forecast months scored, chart saved to {chart}")

    return {
        "ticker": ticker,
        "tested": len(results),
        "reg_rmse": reg_rmse,
        "base_rmse": base_rmse,
        "reg_mae": reg_mae,
        "base_mae": base_mae,
        "weight_now": weight_now,
        "weight_avg": weight_avg,
        "intercept": intercept,
        "long_run": long_run,
    }


# ---------------------------------------------------------------------------
# Step 9: command line, loop over tickers, summary table
# ---------------------------------------------------------------------------
def main():
    # argparse reads the words typed after the script name.
    # nargs="*" means "zero or more tickers", which makes them optional.
    parser = argparse.ArgumentParser(
        description="Test whether a regression beats a baseline at forecasting "
                    "next month's volatility."
    )
    parser.add_argument(
        "tickers", nargs="*",
        help="tickers to test; the default basket is used if none are given",
    )
    parser.add_argument(
        "--years", type=int, default=10,
        help="years of daily history to download (default 10)",
    )
    args = parser.parse_args()

    # Typed tickers replace the default basket. upper() accepts "spy" as "SPY".
    tickers = [t.upper() for t in args.tickers] or DEFAULT_TICKERS
    print(f"Tickers: {', '.join(tickers)}   History requested: {args.years} years\n")

    results = []
    for ticker in tickers:
        result = run_one(ticker, args.years)
        if result is not None:
            results.append(result)

    if not results:
        print("\nNo ticker could be tested.")
        return

    # -- Summary table -----------------------------------------------------
    print("\nSummary (errors are in annualized volatility points; lower is better)")
    header = (f"{'Ticker':8}{'Months':>7}{'RMSE base':>11}{'RMSE reg':>10}"
              f"{'MAE base':>10}{'MAE reg':>9}{'Weight':>8}{'Long-run':>10}  Winner")
    print(header)
    print("-" * len(header))

    wins = 0
    for r in results:
        # The winner is decided by RMSE, the main error measure.
        regression_won = r["reg_rmse"] < r["base_rmse"]
        wins += regression_won
        print(f"{r['ticker']:8}{r['tested']:>7}{r['base_rmse']:>11.2f}{r['reg_rmse']:>10.2f}"
              f"{r['base_mae']:>10.2f}{r['reg_mae']:>9.2f}{r['weight_now']:>8.2f}"
              f"{r['long_run']:>9.1f}%  {'Regression' if regression_won else 'Baseline'}")

    print(f"\nThe regression beat the baseline on {wins} of {len(results)} tickers.")

    # Interpretation notes printed with every run.
    # Weight    : weight on this month's volatility in a fit on all months.
    #             Well below 1 means mean reversion.
    # Long-run  : the volatility level the fitted model pulls toward.
    print("Weight = coefficient on this month's volatility (below 1 means mean reversion).")
    print("Long-run = volatility level the fitted model pulls toward.")


# This guard runs main() only when the file is executed directly
# (python volatility_forecast.py). It does not run when the file is imported
# as a module by another program.
if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------------
# Practice exercises
# ---------------------------------------------------------------------------
# 1. Run with --years 10, --years 15 and --years 20 for SPY. Does the
#    conclusion (regression better or worse than the baseline) stay the same?
# 2. Change MIN_TRAIN_MONTHS from 60 to 48 and to 84. Observe how the number
#    of scored months and the errors change.
# 3. Replace the 3-month average with a 6-month average (rolling(6)). Check
#    whether the errors improve and whether the weight on it stays near zero.
# 4. Add the VIX index as a third feature. Download "^VIX", take its monthly
#    average, and join it to the table by month.
# 5. Choose a different basket of five tickers BEFORE running it. Compare how
#    often the regression wins with the default basket.
# 6. Explain in one or two sentences why the model is refitted at every step
#    of the walk-forward test instead of fitted once.
