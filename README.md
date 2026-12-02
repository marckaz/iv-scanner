# IV Scanner

Type any ticker and get its implied volatility.

> "The only math equation in this business is implied volatility." (Tom Sosnoff)

That's why there's no price chart. Every number on the page is a volatility number.

## What it shows

- **30-day IV**, calculated the way the VIX is: total variance is interpolated between the expirations on either side of 30 days.
- **Expected move:** the 1-standard-deviation dollar move over 30 days and for each expiration.
- **Term structure:** at-the-money IV, expected move and straddle price for each expiration out to about a year.
- **Skew and smile:** IV of the 1-SD put compared to the 1-SD call, and IV across strikes.
- **Realized volatility** (20 and 30 day) and the IV / realized ratio.
- **IV Rank and IV Percentile**, built from a local history that grows by one reading per ticker per day you look it up. They appear after 20 days.
- **Vol Signal:** a fixed set of rules that scores whether *options* are rich (sell premium) or cheap (buy premium). The rules use IV against realized vol, IV Rank, and near-term against longer-term IV. The panel lists each rule that fired, strategies that fit the environment, the 1-SD range, and an earnings warning. When one event-gap day dominates realized vol, that rule gets less weight.

The signal says nothing about which way the stock will move. IV measures how big a move the market expects, not its direction.

## How IV is calculated

The app works out IV itself rather than using Yahoo's IV column:

1. It finds the forward price from put-call parity at the strike where the call and put prices are closest.
2. It takes the midpoint of each option's bid and ask, falling back to the last trade when there's no live quote.
3. It solves Black-76 for each strike by bisection.
4. At-the-money IV is the call and put IVs interpolated to the forward price.

Quotes come from Yahoo Finance via [yfinance](https://github.com/ranaroussi/yfinance) and are about 15 minutes delayed. The risk-free rate is the 13-week T-bill yield (`^IRX`).

## Run it

```bash
pip install -r requirements.txt

python iv.py              # web app at http://127.0.0.1:4700 (opens your browser)
python iv.py NVDA SPY     # print a report in the terminal
```

On Windows you can double-click `start.bat` instead.

## Files

| File | What it is |
|---|---|
| `iv_engine.py` | Data fetching, the IV solver, term structure, realized vol, the IV history and the signal |
| `iv.py` | Local web server, JSON API (`/api/iv?t=SPY`) and terminal mode |
| `index.html` | The web UI, with no build step |

For education only. Not investment advice.
