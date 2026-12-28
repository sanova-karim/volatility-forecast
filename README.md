# volatility-forecast
Python program that tests whether this month's volatility helps forecast next month's volatility, and compares a linear regression against a simple no-model baseline. Forecasts are scored with walk-forward testing on stocks and BTC-USD.

![SPY volatility forecast](SPY_vol_forecast.png)

The baseline line is last month's value, so it looks like the actual line delayed by one month. The regression reacts less strongly to spikes, which is why its error is lower even though its line looks flatter.

## The question

Volatility measures how much a price bounces around. Traders and risk managers use it to size positions and judge risk. Volatility also tends to move back toward a long-run level: unusually wild months are usually followed by calmer ones, and unusually calm months by busier ones. This project asks whether a regression can use that pattern to forecast better than the obvious shortcut.

Two forecasts are compared:

| Forecast | Rule |
| --- | --- |
| Baseline | Next month's volatility equals this month's volatility |
| Regression | Linear model using this month's volatility and the average of the last three months |

## Results

Run on ten years of daily prices, with 58 forecast months scored per ticker. Errors are in annualized volatility points, and lower is better.

| Ticker | RMSE baseline | RMSE regression | Regression RMSE lower by | MAE baseline | MAE regression | Weight | Long-run level |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SPY | 8.15 | 7.09 | 13% | 4.94 | 4.67 | 0.46 | 15.4% |
| NVDA | 25.67 | 21.23 | 17% | 16.79 | 14.70 | 0.33 | 47.0% |
| INTC | 24.82 | 22.16 | 11% | 17.90 | 15.55 | 0.20 | 45.1% |
| BTC-USD | 20.54 | 19.39 | 6% | 16.76 | 16.31 | 0.21 | 61.6% |
| WMT | 10.56 | 8.59 | 19% | 7.72 | 6.39 | 0.18 | 20.0% |
| AMD | 24.85 | 19.98 | 20% | 17.95 | 13.73 | 0.14 | 54.7% |
| AAPL | 12.42 | 10.44 | 16% | 8.56 | 7.64 | 0.40 | 26.5% |
| MSFT | 10.69 | 9.34 | 13% | 7.98 | 7.34 | 0.48 | 25.7% |
| AMZN | 14.19 | 11.81 | 17% | 11.74 | 9.59 | 0.35 | 31.2% |

The regression had the lower RMSE on all 9 tickers and the lower MAE on all 9. The results come from running

```
python volatility_forecast.py SPY NVDA INTC BTC-USD WMT AMD AAPL MSFT AMZN
```

and will change somewhat as new data arrives.

**What the results show**

- **Mean reversion appears in every asset.** The weight on this month's volatility is between 0.14 and 0.48, well below 1. Only part of an unusual month carries over, and the rest fades.
- **The size of the gain varies.** The regression's RMSE was lower by about 6% on BTC-USD and by about 20% on AMD.
- **Persistence differs by asset.** The weight is highest for SPY and MSFT (0.46 and 0.48) and lowest for AMD and WMT (0.14 and 0.18).

## How it works

1. **Download** up to ten years of daily closing prices for each ticker from Yahoo Finance with `yfinance`.
2. **Compute daily returns**, the percentage change in price from one day to the next.
3. **Compute monthly volatility.** For each calendar month, take the standard deviation of the daily returns and annualize it by multiplying by the square root of the number of trading days in a year (252 for stocks, 365 for tickers ending in `-USD`, which trade every day), then by 100.
4. **Build the table.** Each row is one month with three columns: `vol_now`, `vol_3m_avg` (the average of the current and previous two months) and `vol_next` (next month's volatility, the value to forecast).
5. **Walk forward.** Starting after the first 60 rows, the regression is fitted on all earlier rows, forecasts from the current row, and the program moves forward one row. The model is refitted at every step, so every forecast is made by a model that has seen only the past.
6. **Score both forecasts** on the same months with RMSE and MAE.
7. **Describe the relationship.** One further fit on all months prints the weight on this month's volatility and the long-run level the model pulls toward. This fit is for description only and is not used for scoring.

### Why walk-forward testing

A forecast can only use information from the past. Fitting a model on months that come after the months it is tested on would let it learn from the future, and its test score would look better than it could be in real use. This is called look-ahead bias. Walk-forward testing refits as time moves forward, which copies real use, and it scores about 58 months per ticker instead of a single block of months.

## Usage

```
pip install -r requirements.txt

python volatility_forecast.py                    # default basket: SPY, AAPL, NVDA, WMT, DKS
python volatility_forecast.py SPY AAPL TSLA      # only the tickers typed
python volatility_forecast.py SPY --years 20     # different history length
```

Tickers typed on the command line replace the default basket. A ticker that fails to download, or has fewer than about 84 usable months of history, is skipped with a message and the others still run.

The program prints a summary table and the number of tickers on which the regression won, and saves one chart per ticker as `TICKER_vol_forecast.png`, showing actual volatility against both forecasts.

### Summary table columns

| Column | Meaning |
| --- | --- |
| Months | Number of forecast months scored |
| RMSE | Root mean squared error: square each error, average, take the square root. Large misses count more |
| MAE | Mean absolute error: the average size of the misses |
| Weight | Weight on this month's volatility in a fit on all months. Below 1 means mean reversion |
| Long-run | The volatility level the fitted model pulls toward |
| Winner | Regression if its RMSE is lower, otherwise Baseline |

## Limits

- **The tickers are not independent tests.** All were scored over the same period, and they react to the same market shocks.
- **The baseline is easy to beat.** Because volatility reverts toward a long-run level, "next month equals this month" overreacts to spikes. A tougher benchmark would be the historical average volatility.
- **A modest number of test months.** About 58 scored months per ticker is better than one split but still a small sample.
- **A simple model.** A straight-line formula cannot capture sudden shocks.
- **Overlapping inputs.** This month's volatility and the 3-month average move together, which makes their separate weights hard to interpret.
- **Fixed choices.** The first 60 months, the 3-month window and the ticker basket were set by hand.
- **Realized volatility only.** The monthly figures are computed from past daily prices. They are not the forward-looking volatility implied by option prices, such as the VIX.

## Possible next steps

- Add a tougher baseline: the historical average volatility.
- Add the VIX index as a third input.
- Try other window lengths in place of the 3-month average.
- Test models built for volatility, such as HAR or GARCH.
- Report how much the results change with the first-forecast cutoff and the amount of history.

## Requirements

Python 3 with `yfinance`, `pandas`, `numpy`, `matplotlib` and `scikit-learn`, installed with `pip install -r requirements.txt`.
