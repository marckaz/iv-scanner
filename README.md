<p align="center">
  <a href="https://marckaz.github.io/iv-scanner/"><img src="docs/banner.svg" alt="IV Scanner Pro: implied volatility terminal" width="100%"></a>
</p>

<p align="center">
  <a href="https://marckaz.github.io/iv-scanner/"><img src="https://img.shields.io/badge/%E2%96%B6%20OPEN%20THE%20TERMINAL-marckaz.github.io-ffb000?style=for-the-badge&labelColor=0b0f14" alt="Open the live terminal"></a>
  <a href="https://github.com/marckaz/iv-scanner/actions/workflows/pages.yml"><img src="https://img.shields.io/github/actions/workflow/status/marckaz/iv-scanner/pages.yml?style=for-the-badge&label=snapshot&labelColor=0b0f14" alt="Snapshot build status"></a>
  <img src="https://img.shields.io/badge/tickers-1%2C100%2B-3fd0ff?style=for-the-badge&labelColor=0b0f14" alt="1,100+ tickers">
  <img src="https://img.shields.io/badge/python-3.12-d6dbe1?style=for-the-badge&labelColor=0b0f14&logo=python&logoColor=d6dbe1" alt="Python 3.12">
</p>

<p align="center"><i>"The only math equation in this business is implied volatility." (Tom Sosnoff)</i></p>

An implied volatility terminal. Type a ticker and get IV, where the options say price can go (expected moves, ranges and odds
for 1 day to 6 months), a direction lean, the vol surface, the term structure, the earnings move, and a trade builder that picks
strikes by delta. The only price line on the screen is the last 3 months leading into the options-implied range.

**[Open it in your browser →](https://marckaz.github.io/iv-scanner/)** It's a hosted snapshot of 1,100+ tickers (the whole S&P 500 and MidCap 400, plus popular options names and ETFs), with nothing to install.

![Snapshot view: quote board, term structure, vol cone, smile, delta surface and trade builder](docs/snapshot.png)

![Scanner view: 1,100+ tickers sortable by IV, IV/HV, skew, term slope and vol signal](docs/scanner.png)

## What's on the screen

**Snapshot (key `1`)**

| Panel | What it tells you |
|---|---|
| Outlook | The last 3 months of price running into the 68% and 95% ranges the options price in for the next 90 days, with the options-implied median and a lean path |
| Expected moves by horizon | 1D, 1W, 1M, 2M, 3M, 6M: ±1σ move in $ and %, 68% / 95% ranges, median, odds of finishing up, odds of a move beyond ±1σ, and the lean target |
| Direction lean | A score from trend (50/200-day averages), 1- and 3-month momentum, RSI, 25Δ skew and put/call volume, with each factor's reasoning |
| Quote board | 30/90-day IV, IV Rank / Percentile, IV vs HV30, where IV sits in 2 years of realized vol, ±1σ 30-day move, 25Δ risk reversal and butterfly, 30–90 day term slope, earnings, vol signal score |
| Term structure | ATM, 25Δ put and 25Δ call IV across expirations, with HV30 and the earnings date marked |
| Vol cone | 2-year realized-vol bands (min–max, 25th–75th percentile) for 10–120 day windows, with today's IV laid over them |
| Smile | Out-of-the-money IV by strike for the expiry nearest 30 days, with the forward and ±1σ marked |
| Vol surface | IV at 10Δ/25Δ puts, ATM and 25Δ/10Δ calls for each expiry, plus RR25, FLY25, expected move and straddle (heat-mapped) |
| Trade builder | Short strangle, iron condor (equal-width wings), short put or short call by delta and expiry: legs, mid/natural credit, breakevens, risk-neutral POP, max loss, credit/width, 50% target, and whether the shorts sit outside the expected move |
| Vol signal | Fixed rules that score whether *options* are rich (sell premium) or cheap (buy premium), with every rule's reasoning shown |
| Event | Implied earnings move backed out of the term structure, plus pre/post-event IV and the post-event straddle |

**Scanner (key `2`)**: a sortable table (IV30, IVR, IV/HV, HV30, IV percentile, expected move, RR25, term slope,
earnings, direction lean, 30-day odds up, vol signal). Browse the 15 hosted groups (indexes, sectors, macro, mega caps, semis, software, high IV and more) or your own lists.

**Watchlist builder**: make as many named lists as you like.
- **Add tickers:** type a ticker or company name (it autocompletes), paste a batch (`SPY, QQQ NVDA …`), or add a whole group in one click.
- **From a snapshot:** star a ticker with the ★ button to add it to your current list.
- **Manage lists:** rename, duplicate, clear or delete a list, and remove rows straight from the table.
- **Save a group:** turn any hosted group into your own editable list with **SAVE AS MY LIST**.
- **Share:** **SHARE LINK** copies a URL that rebuilds the list for whoever opens it.

Lists are saved in your browser, so no account is needed.

**Vol regime strip**: VIX9D, VIX, VIX3M and VVIX, plus the VIX/VIX3M ratio (contango = calm, backwardation = stress).

**Command bar**: `NVDA` opens a snapshot, `+COIN HOOD` adds to your current list, `-TLT` removes, `SCAN` rescans.
Hotkeys: `/` command, `1`/`2` views, `R` refresh, `A` auto-refresh every 60s, `Esc` leave a field.

The vol signal says nothing about which way a stock will move. IV measures how big a move is expected, not its direction.

**About the outlook.** The ranges and odds come straight from option prices. They are *risk-neutral*: the market's priced
distribution, including its fear premium, not a forecast. That is why SPY usually shows about 60% odds of finishing higher:
put skew prices in rare big drops, which pushes the middle of the distribution up. The direction lean is a separate read
on trend and positioning. Signals like these are right only a little more than half the time, so it shifts the center of
the range by at most half a standard deviation.

## How IV is calculated

1. **Forward price:** from put-call parity at the strike where the call and put prices are closest.
2. **Prices:** the midpoint of each option's bid and ask, or the last trade when there's no live quote.
3. **IV per strike:** solves Black-76 by bisection.
4. **ATM IV:** the call and put IVs interpolated to the forward price.
5. **Delta-based IVs:** 10Δ and 25Δ IVs are interpolated in Black-76 forward delta, using out-of-the-money options only.
6. **30- and 90-day IV:** total variance (σ²T) is interpolated linearly in time, the same way the VIX is built.
7. **Earnings move:** extra variance in the first post-earnings expiry, measured against the IV of the last pre-earnings expiry.
8. **Outlook odds and ranges:** each expiry's smile is fitted as a smooth quadratic in standardized moneyness and rescaled to the
   horizon's IV. P(finish above K) is −dC/dK of the smile-consistent call price (Breeden-Litzenberger), and ranges are its quantiles.
9. **POP:** the risk-neutral probability of finishing between the breakevens, from a lognormal around the forward using the expiry's ATM IV.

Quotes come from Yahoo Finance via [yfinance](https://github.com/ranaroussi/yfinance) and are about 15 minutes delayed. The risk-free rate is the 13-week T-bill yield (`^IRX`).
IV Rank needs IV history, which free data doesn't provide, so the app logs one reading per ticker per day and shows the rank after 20 days.

## Two ways to run it

**Hosted (nothing to install):** https://marckaz.github.io/iv-scanner/
A GitHub Action runs the engine every 30 minutes during market hours and publishes the result to GitHub Pages:
- **`watchlist.txt`** (180 core tickers in 15 groups: indexes, sectors, macro, mega caps, semis, software, high IV and more) refreshes on every run.
- **`universe.txt`** (about 1,000 more: the S&P 500, the S&P MidCap 400, popular options names and ETFs) refreshes a quarter at a time, so each of those tickers is at most about 2 hours old. All of them refresh after the close.

Free Yahoo data gets rate-limited if you pull too much at once, which is why the bigger set rotates. The hosted scanner has group filters and a search box.
It covers the watchlist tickers only. Edit `watchlist.txt` to change them.

**Local (any ticker, live):**

```bash
pip install -r requirements.txt
python iv.py              # terminal UI at http://127.0.0.1:4700
python iv.py NVDA SPY     # print a report in the terminal
```

On Windows you can double-click `start.bat` instead.

## Files

| File | What it is |
|---|---|
| `iv_engine.py` | Data, IV solver, delta surface, term structure, vol cone, event move, VIX regime, IV history, signal |
| `iv.py` | Local web server (`/api/iv`, `/api/market`) and terminal mode |
| `index.html` | The terminal UI, with no build step. It uses the local API when available and the static snapshot otherwise |
| `build_static.py` | Builds the hosted snapshot (`site/`) from `watchlist.txt` and `universe.txt` |
| `watchlist.txt` / `universe.txt` | Hosted tickers: 180 core (refreshed every run) plus about 1,000 more (refreshed in rotation) |
| `.github/workflows/pages.yml` | Scheduled build and deploy to GitHub Pages |

v1 (the simpler single-ticker version) is tagged [`v1.0`](https://github.com/marckaz/iv-scanner/tree/v1.0).

For education only. Not investment advice.
