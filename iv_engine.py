"""Implied volatility engine.

Pulls option chains from Yahoo Finance (via yfinance) and solves for IV
ourselves with Black-76 on put-call-parity forwards, instead of trusting
Yahoo's own IV column. Produces:

  * 30-day constant-maturity IV (VIX-style variance interpolation)
  * ATM IV term structure, expected moves, straddle prices, 1-SD skew
  * Realized (historical) vol for comparison
  * IV Rank / IV Percentile from a local history that builds over time
"""
from __future__ import annotations

import concurrent.futures as cf
import datetime as dt
import json
import math
import threading
import time
from pathlib import Path

import logging

import numpy as np
import pytz
import yfinance as yf

logging.getLogger("yfinance").setLevel(logging.CRITICAL)  # ETFs 404 on fundamentals; that's fine

NY = pytz.timezone("America/New_York")
YEAR_SECONDS = 365.0 * 86400.0
DATA_DIR = Path(__file__).parent / "data"
HISTORY_FILE = DATA_DIR / "iv_history.json"
TARGET_DTES = [7, 14, 21, 30, 45, 60, 90, 120, 180, 270, 365]
LIGHT_DTES = [7, 30, 45, 60, 90, 180, 365]  # fewer chains per ticker for bulk (hosted) builds
DELTA_FLOOR = 0.03  # ignore options further out than 3-delta (stale, wide quotes)

_hist_lock = threading.Lock()
_rate_cache: dict = {"t": 0.0, "r": 0.04}


# ---------------------------------------------------------------- math ----

def _ncdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def black76(F: float, K: float, T: float, r: float, sigma: float, call: bool) -> float:
    df = math.exp(-r * T)
    if sigma <= 0 or T <= 0:
        return df * max(F - K, 0.0) if call else df * max(K - F, 0.0)
    sd = sigma * math.sqrt(T)
    d1 = (math.log(F / K) + 0.5 * sd * sd) / sd
    d2 = d1 - sd
    if call:
        return df * (F * _ncdf(d1) - K * _ncdf(d2))
    return df * (K * _ncdf(-d2) - F * _ncdf(-d1))


def implied_vol(price: float, F: float, K: float, T: float, r: float, call: bool) -> float | None:
    """Solve Black-76 for sigma by bisection (monotone in sigma, always converges)."""
    if not price or price <= 0 or T <= 0 or F <= 0 or K <= 0:
        return None
    df = math.exp(-r * T)
    intrinsic = df * max(F - K, 0.0) if call else df * max(K - F, 0.0)
    upper = df * F if call else df * K
    if price <= intrinsic + 1e-6 or price >= upper:
        return None
    lo, hi = 1e-4, 8.0
    if black76(F, K, T, r, hi, call) < price:
        return None
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if black76(F, K, T, r, mid, call) > price:
            hi = mid
        else:
            lo = mid
        if hi - lo < 1e-6:
            break
    return 0.5 * (lo + hi)


def _interp(points: list[tuple[float, float]], x: float) -> float | None:
    """Linear interpolation over sorted (x, y) points; None if x is outside."""
    if not points:
        return None
    if len(points) == 1:
        return points[0][1] if abs(points[0][0] - x) / x < 0.02 else None
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x0 <= x <= x1:
            if x1 == x0:
                return y0
            w = (x - x0) / (x1 - x0)
            return y0 + w * (y1 - y0)
    return None


# ---------------------------------------------------------------- data ----

def risk_free_rate() -> float:
    """13-week T-bill yield (^IRX), cached for an hour."""
    now = time.time()
    if now - _rate_cache["t"] < 3600:
        return _rate_cache["r"]
    try:
        h = yf.Ticker("^IRX").history(period="5d")
        r = float(h["Close"].dropna().iloc[-1]) / 100.0
        if 0 <= r < 0.25:
            _rate_cache.update(t=now, r=r)
    except Exception:
        pass
    return _rate_cache["r"]


def _mid(bid, ask, last) -> tuple[float | None, bool, bool]:
    """(price, live, tradeable). Live = real two-sided quote; tradeable = spread not absurd."""
    bid = float(bid) if bid == bid else 0.0  # NaN-safe
    ask = float(ask) if ask == ask else 0.0
    last = float(last) if last == last else 0.0
    if bid > 0 and ask > 0 and ask >= bid:
        mid = (bid + ask) / 2.0
        return mid, True, (ask - bid) <= max(mid, 0.10)  # ask no more than ~3x bid (or a dime wide)
    if last > 0:
        return last, False, False
    return None, False, False


def _expiry_T(exp: str, now: dt.datetime) -> float:
    y, m, d = map(int, exp.split("-"))
    close = NY.localize(dt.datetime(y, m, d, 16, 0))
    return (close - now).total_seconds() / YEAR_SECONDS


def _pick_expiries(exps: list[str], now: dt.datetime, earn_date: dt.date | None = None,
                   targets: list[int] = TARGET_DTES) -> list[tuple[str, float]]:
    pool = sorted(((e, _expiry_T(e, now)) for e in exps), key=lambda p: p[1])
    pool = [(e, T) for e, T in pool if T * 365 >= 1.0]  # drop expiring-today
    if not pool:
        return []
    chosen = set()
    for target in targets:
        best = min(pool, key=lambda p: abs(p[1] * 365 - target))
        if abs(best[1] * 365 - target) <= max(5, target * 0.35):
            chosen.add(best)
    # guarantee the two expiries that bracket 30 days
    below = [p for p in pool if p[1] * 365 <= 30]
    above = [p for p in pool if p[1] * 365 >= 30]
    if below:
        chosen.add(max(below, key=lambda p: p[1]))
    if above:
        chosen.add(min(above, key=lambda p: p[1]))
    # and the two that bracket earnings, so the event move can be backed out
    if earn_date:
        pre = [p for p in pool if dt.date.fromisoformat(p[0]) < earn_date]
        post = [p for p in pool if dt.date.fromisoformat(p[0]) > earn_date]
        if post and post[0][1] * 365 <= 150:
            chosen.add(post[0])
            if pre:
                chosen.add(pre[-1])
    if not chosen:
        chosen.add(pool[0])
    return sorted(chosen, key=lambda p: p[1])


def _delta(F: float, K: float, T: float, iv: float, call: bool) -> float:
    d1 = (math.log(F / K) + 0.5 * iv * iv * T) / (iv * math.sqrt(T))
    n = _ncdf(d1)
    return n if call else n - 1.0


def _num(x) -> float:
    try:
        x = float(x)
        return x if x == x else 0.0
    except (TypeError, ValueError):
        return 0.0


def analyze_expiry(tk: yf.Ticker, exp: str, T: float, spot: float, r: float) -> dict | None:
    chain = tk.option_chain(exp)
    cols = ["strike", "bid", "ask", "lastPrice"]
    calls = {q[0]: q[1:] for q in chain.calls[cols].itertuples(index=False)}
    puts = {q[0]: q[1:] for q in chain.puts[cols].itertuples(index=False)}
    strikes = sorted(set(calls) | set(puts))
    if not strikes:
        return None

    def _total(df, col):
        return float(np.nansum(df[col].astype(float).values)) if col in df else 0.0

    flow = {"cvol": _total(chain.calls, "volume"), "pvol": _total(chain.puts, "volume"),
            "coi": _total(chain.calls, "openInterest"), "poi": _total(chain.puts, "openInterest")}

    quotes = []  # (K, call_quote, put_quote, call_mid, put_mid)
    live_n = total_n = 0
    for K in strikes:
        if not (0.5 * spot <= K <= 1.5 * spot):
            continue
        cq, pq = calls.get(K), puts.get(K)
        cm = _mid(*cq) if cq is not None else (None, False, False)
        pm = _mid(*pq) if pq is not None else (None, False, False)
        for q, m in ((cq, cm), (pq, pm)):
            if q is not None:
                total_n += 1
                live_n += m[1]
        quotes.append((K, cq, pq, cm, pm))

    # When the market is open, ignore stale last-trade prices and absurdly wide quotes:
    # they are what produce garbage IVs on thin names. When it's closed, last trades are all we have.
    strict = total_n and live_n / total_n >= 0.5

    def usable(m):
        return m[0] if (not strict or (m[1] and m[2])) else None

    rows = [(K, usable(cm), usable(pm), cq, pq) for K, cq, pq, cm, pm in quotes]

    # Forward from put-call parity at the strike where C and P are closest.
    growth = math.exp(r * T)
    pairs = [(K, c, p) for K, c, p, _, _ in rows if c and p and abs(K / spot - 1) < 0.1]
    if pairs:
        K0, c0, p0 = min(pairs, key=lambda x: abs(x[1] - x[2]))
        F = K0 + growth * (c0 - p0)
        if not (0.8 * spot < F < 1.2 * spot):
            F = spot * growth
    else:
        F = spot * growth

    call_ivs, put_ivs, chain_rows = [], [], []
    for K, c, p, cq, pq in rows:
        civ = implied_vol(c, F, K, T, r, True) if c else None
        piv = implied_vol(p, F, K, T, r, False) if p else None
        if civ:
            call_ivs.append((K, civ))
        if piv:
            put_ivs.append((K, piv))
        # out-of-the-money side only: cleaner quotes, and what premium sellers trade
        if K >= F and civ:
            d = _delta(F, K, T, civ, True)
            if d >= DELTA_FLOOR:
                chain_rows.append({"k": K, "t": "C", "mid": round(c, 4), "bid": _num(cq[0]),
                                   "ask": _num(cq[1]), "iv": round(civ, 5), "d": round(d, 4)})
        if K < F and piv:
            d = _delta(F, K, T, piv, False)
            if d <= -DELTA_FLOOR:
                chain_rows.append({"k": K, "t": "P", "mid": round(p, 4), "bid": _num(pq[0]),
                                   "ask": _num(pq[1]), "iv": round(piv, 5), "d": round(d, 4)})

    atm_c, atm_p = _interp(call_ivs, F), _interp(put_ivs, F)
    atm_vals = [v for v in (atm_c, atm_p) if v]
    if not atm_vals:
        return None
    atm = sum(atm_vals) / len(atm_vals)

    sd = atm * math.sqrt(T)
    put_1sd = _interp(put_ivs, F * math.exp(-sd))
    call_1sd = _interp(call_ivs, F * math.exp(sd))

    def at_delta(side: str, target: float):
        pts = sorted({abs(x["d"]): x["iv"] for x in chain_rows if x["t"] == side}.items())
        return _interp(pts, target)

    p10, p25 = at_delta("P", 0.10), at_delta("P", 0.25)
    c25, c10 = at_delta("C", 0.25), at_delta("C", 0.10)

    straddle = straddle_k = None
    cand = [(K, c, p) for K, c, p, _, _ in rows if c and p]
    if cand:
        straddle_k, c, p = min(cand, key=lambda x: abs(x[0] - F))
        straddle = c + p

    return {
        "expiry": exp,
        "dte": round(T * 365, 1),
        "T": T,
        "forward": F,
        "atm_iv": atm,
        "expected_move": spot * sd,
        "straddle": straddle,
        "straddle_strike": straddle_k,
        "put_1sd_iv": put_1sd,
        "call_1sd_iv": call_1sd,
        "skew": (put_1sd - call_1sd) if put_1sd and call_1sd else None,
        "p10": p10, "p25": p25, "c25": c25, "c10": c10,
        "rr25": (c25 - p25) if c25 and p25 else None,
        "fly25": ((c25 + p25) / 2 - atm) if c25 and p25 else None,
        "live_quotes": (live_n / total_n) if total_n else 0.0,
        "flow": flow,
        "chain": chain_rows,
    }


def drop_calendar_outliers(term: list[dict]) -> list[dict]:
    """Remove expiries that break calendar arbitrage.

    Total implied variance (iv^2 * T) can't fall as maturity grows: if an expiry
    carries clearly more variance than the next one, one of the two is a bad print.
    The expiry before them decides which: if it agrees with the later one, the
    middle is a spike; otherwise the later one is a dip. Earnings don't trip this,
    because event variance carries into every later expiry.
    """
    term = sorted(term, key=lambda e: e["T"])
    for _ in range(len(term)):
        w = [e["atm_iv"] ** 2 * e["T"] for e in term]
        bad = None
        for i in range(len(term) - 1):
            if w[i] > 1.25 * w[i + 1]:
                if i > 0:   # does the expiry before agree with the later one?
                    spike = w[i - 1] <= 1.1 * w[i + 1]
                else:       # first expiry: check whether the one after next sides with it
                    spike = not (len(term) > 2 and w[2] >= w[0])
                bad = i if spike else i + 1
                break
        if bad is None:
            break
        term.pop(bad)
    return term


def constant_maturity_iv(term: list[dict], days: float = 30.0) -> float | None:
    """Interpolate total variance (sigma^2 * T) linearly in time, like the VIX."""
    if not term:
        return None
    Tt = days / 365.0
    pts = sorted((e["T"], e["atm_iv"] ** 2 * e["T"]) for e in term)
    if Tt <= pts[0][0]:
        return math.sqrt(pts[0][1] / pts[0][0])
    if Tt >= pts[-1][0]:
        return math.sqrt(pts[-1][1] / pts[-1][0])
    w = _interp(pts, Tt)
    return math.sqrt(w / Tt) if w and w > 0 else None


def realized_vol(closes, n: int) -> float | None:
    lr = np.diff(np.log(np.asarray(closes, dtype=float)))
    lr = lr[~np.isnan(lr)]
    if len(lr) < n:
        return None
    return float(np.std(lr[-n:], ddof=1) * math.sqrt(252))


def _next_earnings(tk: yf.Ticker) -> str | None:
    try:
        cal = tk.calendar
        dates = cal.get("Earnings Date") if isinstance(cal, dict) else None
        if dates:
            d = dates[0]
            return d.isoformat() if hasattr(d, "isoformat") else str(d)
    except Exception:
        pass
    return None


def _safe(fn, default):
    try:
        return fn()
    except Exception:
        return default


def _name(tk: yf.Ticker) -> str | None:
    try:
        info = tk.info
        return info.get("longName") or info.get("shortName")
    except Exception:
        return None


# ------------------------------------------------------------- history ----

def _record_and_rank(ticker: str, iv30: float, today: str) -> dict:
    with _hist_lock:
        DATA_DIR.mkdir(exist_ok=True)
        try:
            hist = json.loads(HISTORY_FILE.read_text())
        except Exception:
            hist = {}
        series = hist.setdefault(ticker, {})
        series[today] = round(iv30, 6)
        cutoff = (dt.date.fromisoformat(today) - dt.timedelta(days=365)).isoformat()
        hist[ticker] = {d: v for d, v in sorted(series.items()) if d >= cutoff}
        HISTORY_FILE.write_text(json.dumps(hist, indent=1))
        vals = list(hist[ticker].values())

    out = {"days": len(vals), "iv_rank": None, "iv_percentile": None,
           "low": min(vals), "high": max(vals)}
    if len(vals) >= 20:
        lo, hi = min(vals), max(vals)
        out["iv_rank"] = (iv30 - lo) / (hi - lo) if hi > lo else None
        out["iv_percentile"] = sum(v < iv30 for v in vals) / len(vals)
    return out


# ------------------------------------------------------------ analytics ----

CONE_WINDOWS = (10, 20, 30, 60, 90, 120)


def _rolling_hv(closes, n: int):
    lr = np.diff(np.log(np.asarray(closes, dtype=float)))
    lr = lr[~np.isnan(lr)]
    if len(lr) < n + 20:
        return None
    return np.lib.stride_tricks.sliding_window_view(lr, n).std(axis=1, ddof=1) * math.sqrt(252)


def vol_cone(closes) -> list[dict]:
    """Distribution of realized vol over several look-back windows (2y of data)."""
    out = []
    for n in CONE_WINDOWS:
        s = _rolling_hv(closes, n)
        if s is None:
            continue
        out.append({"window": n, "min": float(s.min()), "p25": float(np.percentile(s, 25)),
                    "median": float(np.median(s)), "p75": float(np.percentile(s, 75)),
                    "max": float(s.max()), "current": float(s[-1])})
    return out


def hv_percentile(closes, iv: float | None, n: int = 30) -> float | None:
    """Where IV sits inside the 2y distribution of n-day realized vol."""
    s = _rolling_hv(closes, n)
    if s is None or not iv:
        return None
    return float(np.mean(s < iv))


def event_move(term: list[dict], earn_date: dt.date | None, spot: float) -> dict | None:
    """Back out the earnings move from the term structure.

    Treats the last pre-earnings expiry's IV as 'normal' (diffusive) vol, so any
    extra total variance in the first post-earnings expiry is the event:
        event_var = iv_post^2 * T_post - iv_pre^2 * T_post
    """
    if not earn_date:
        return None
    pre = [e for e in term if dt.date.fromisoformat(e["expiry"]) < earn_date]
    post = [e for e in term if dt.date.fromisoformat(e["expiry"]) > earn_date]
    if not post or not pre:
        return None
    a, b = pre[-1], post[0]
    ev = b["atm_iv"] ** 2 * b["T"] - a["atm_iv"] ** 2 * b["T"]
    move = math.sqrt(ev) if ev > 0 else None
    return {"pre_expiry": a["expiry"], "pre_iv": a["atm_iv"],
            "post_expiry": b["expiry"], "post_iv": b["atm_iv"],
            "move": move, "move_usd": spot * move if move else None,
            "post_straddle": b["straddle"]}


_mkt_cache: dict = {"t": 0.0, "d": None}
VIX_SYMBOLS = [("VIX9D", "^VIX9D"), ("VIX", "^VIX"), ("VIX3M", "^VIX3M"), ("VVIX", "^VVIX")]


def _vix_quote(sym: str) -> dict:
    h = yf.Ticker(sym).history(period="5d")["Close"].dropna()
    last = float(h.iloc[-1])
    prev = float(h.iloc[-2]) if len(h) > 1 else None
    return {"last": last, "chg": (last - prev) if prev else None}


def market_regime() -> dict:
    """VIX term structure: the market's own fear gauge."""
    if _mkt_cache["d"] and time.time() - _mkt_cache["t"] < 60:
        return _mkt_cache["d"]
    with cf.ThreadPoolExecutor(max_workers=4) as pool:
        futs = {name: pool.submit(_safe, lambda s=sym: _vix_quote(s), None) for name, sym in VIX_SYMBOLS}
        vals = {name: f.result() for name, f in futs.items()}

    def last(k):
        return vals[k]["last"] if vals.get(k) else None

    vix, vix3m, vix9d = last("VIX"), last("VIX3M"), last("VIX9D")
    ratio = vix / vix3m if vix and vix3m else None
    if ratio is None:
        regime = None
    elif ratio >= 1.0:
        regime = "backwardation"
    elif ratio >= 0.93:
        regime = "flat"
    else:
        regime = "contango"
    d = {"quotes": vals, "vix_vix3m": ratio, "vix9d_vix": (vix9d / vix) if vix9d and vix else None,
         "regime": regime, "asof": dt.datetime.now(NY).strftime("%Y-%m-%d %H:%M %Z")}
    _mkt_cache.update(t=time.time(), d=d)
    return d


# -------------------------------------------------------------- signal ----

def outlier_share(closes, n: int = 30) -> float | None:
    """Fraction of the last n days' realized variance that came from the single biggest day."""
    lr = np.diff(np.log(np.asarray(closes, dtype=float)))[-n:]
    lr = lr[~np.isnan(lr)]
    tot = float(np.sum(lr ** 2))
    return float(np.max(lr ** 2)) / tot if tot > 0 and len(lr) >= n // 2 else None


def build_signal(iv30, iv90, hv20, hv30, rank, earn_days, near30, outlier=None) -> dict:
    """Rules-based read on whether OPTIONS are rich or cheap (tastytrade-style).

    Says nothing about stock direction: IV is a size-of-move number, not a
    which-way number. Every rule that fired is returned so the verdict is
    transparent.
    """
    factors, score = [], 0

    if iv30 and hv30:
        ratio = iv30 / hv30
        if ratio >= 1.25:
            pts, note = 2, "Options price in much more movement than the stock has actually made."
        elif ratio >= 1.05:
            pts, note = 1, "Options price in a bit more movement than realized."
        elif ratio <= 0.8:
            pts, note = -2, "Stock is moving far more than options are pricing in."
        elif ratio <= 0.95:
            pts, note = -1, "Stock is moving a bit more than options are pricing in."
        else:
            pts, note = 0, "Implied and realized volatility roughly agree."
        if outlier is not None and outlier > 0.3 and pts != 0:
            pts = 1 if pts > 0 else -1
            note += (f" One day made up {outlier * 100:.0f}% of recent realized variance (likely an event gap),"
                     " so realized vol is distorted. Weight reduced.")
        elif hv20 and hv30 and hv20 > hv30 * 1.25:
            note += " Recent realized vol is spiking, which can make options look cheaper than usual."
        factors.append({"label": "IV vs realized", "value": f"{ratio:.2f}x", "points": pts, "note": note})
        score += pts

    ir = rank.get("iv_rank")
    if ir is not None:
        if ir >= 0.5:
            pts, note = 2, "IV is in the top half of its 1-year range."
        elif ir >= 0.3:
            pts, note = 1, "IV is middle-of-range."
        elif ir < 0.15:
            pts, note = -1, "IV is near the bottom of its 1-year range."
        else:
            pts, note = 0, "IV is in the lower part of its range."
        factors.append({"label": "IV Rank", "value": f"{ir * 100:.0f}", "points": pts, "note": note})
        score += pts
    else:
        factors.append({"label": "IV Rank", "value": f"{rank.get('days', 0)}/20d", "points": 0,
                        "note": "Not enough history yet; one reading is logged per day you look this ticker up."})

    if iv30 and iv90:
        diff = iv30 - iv90
        if diff > 0.02:
            pts, note = 1, "Backwardation: near-term IV is above longer-term IV. The market is paying up for short-term protection."
        elif diff < -0.04:
            pts, note = -1, "Steep contango: near-term options are cheap relative to longer-dated ones."
        else:
            pts, note = 0, "Normal term structure."
        factors.append({"label": "Term structure", "value": f"{diff * 100:+.1f} pts (30d−90d)", "points": pts, "note": note})
        score += pts

    warnings = []
    if earn_days is not None and 0 <= earn_days <= 35:
        warnings.append(f"Earnings in {earn_days} days. Part of this IV is event premium and usually collapses right after the report (IV crush).")

    if score >= 3:
        verdict, tone = "Options rich: premium-selling environment", "rich"
    elif score >= 1:
        verdict, tone = "Leaning rich", "lean-rich"
    elif score <= -2:
        verdict, tone = "Options cheap: premium-buying environment", "cheap"
    elif score == -1:
        verdict, tone = "Leaning cheap", "lean-cheap"
    else:
        verdict, tone = "Fairly priced: no volatility edge", "neutral"

    strategies = {
        "rich": ["Short strangle / iron condor", "Short put or covered call", "Credit spreads"],
        "lean-rich": ["Defined-risk credit spreads", "Iron condor"],
        "neutral": ["No clear vol edge; size small or pass"],
        "lean-cheap": ["Debit spreads", "Calendars (if front is cheap)"],
        "cheap": ["Long straddle / strangle", "Debit spreads", "Calendars"],
    }[tone]

    levels = None
    if near30 and near30.get("atm_iv"):
        sd = near30["atm_iv"] * math.sqrt(near30["T"])
        F = near30["forward"]
        levels = {"expiry": near30["expiry"], "dte": near30["dte"],
                  "low": F * math.exp(-sd), "high": F * math.exp(sd)}

    return {"score": score, "verdict": verdict, "tone": tone, "factors": factors,
            "warnings": warnings, "strategies": strategies, "one_sd": levels}


# ---------------------------------------------------------------- main ----

# ------------------------------------------------------------ outlook ----
# Where the options market thinks price can go (skew-aware ranges and odds), plus a
# separate, much weaker guess at direction from trend, momentum, skew and flow.

OUTLOOK_HORIZONS = (("1D", 365 / 252), ("1W", 7), ("1M", 30), ("2M", 60), ("3M", 90), ("6M", 180))


def _smile_fn(e: dict):
    """IV (as a multiple of ATM) against standardized moneyness z = ln(K/F) / (atm * sqrt(T)) for one expiry.

    Beyond the fitted range the wing keeps its slope instead of going flat: a flat cut-off puts a
    kink in the smile and a fake lump of probability right at the last strike.
    """
    sd = e["atm_iv"] * math.sqrt(e["T"])
    pts = sorted({math.log(r["k"] / e["forward"]) / sd: r["iv"] / e["atm_iv"] for r in e.get("chain", [])}.items())
    if len(pts) < 5:
        return lambda z: 1.0
    # Mid-price IVs are noisy strike to strike, and the odds depend on the smile's slope, so fit a
    # smooth quadratic (the usual skew + smile shape) over the liquid part instead of joining dots.
    zs = np.array([p[0] for p in pts])
    ys = np.array([p[1] for p in pts])
    m = np.abs(zs) <= 2.5
    if m.sum() < 5:
        m = np.ones_like(zs, dtype=bool)
    c2, c1, c0 = np.polyfit(zs[m], ys[m], 2)
    if c2 < 0:  # a concave smile is noise, not shape
        c2, (c1, c0) = 0.0, np.polyfit(zs[m], ys[m], 1)
    zl, zh = float(zs[m].min()), float(zs[m].max())

    def poly(z):
        return c0 + c1 * z + c2 * z * z

    # beyond the fitted range keep the edge slope (puts keep getting richer, calls never get cheaper)
    sl, sh = min(c1 + 2 * c2 * zl, 0.0), max(c1 + 2 * c2 * zh, 0.0)

    def f(z):
        v = poly(zl) + sl * (z - zl) if z < zl else poly(zh) + sh * (z - zh) if z > zh else poly(z)
        return min(max(v, 0.3), 4.0)
    return f


class _Dist:
    """Risk-neutral terminal distribution at T with ATM vol sigma, shaped by an expiry's smile.

    P(S_T > K) = -dC/dK (Breeden-Litzenberger) on a log-strike grid, forced monotone.
    """

    def __init__(self, F: float, T: float, sigma: float, smile):
        self.F, self.T, self.sigma, self.smile = F, T, sigma, smile
        self.sd = sd = sigma * math.sqrt(T)
        ks = [F * math.exp(sd * (-7 + 14 * i / 280)) for i in range(281)]
        below, run = [], 0.0
        for K in ks:
            run = max(run, min(1.0, max(0.0, 1 - self._dcall(K))))
            below.append(run)
        self.grid = list(zip(ks, below))

    def _call(self, K: float) -> float:  # undiscounted Black-76 call with the smile's vol at K
        v = self.sigma * self.smile(math.log(K / self.F) / self.sd) * math.sqrt(self.T)
        d1 = (math.log(self.F / K) + v * v / 2) / v
        return self.F * _ncdf(d1) - K * _ncdf(d1 - v)

    def _dcall(self, K: float) -> float:
        h = K * 0.002
        return -(self._call(K + h) - self._call(K - h)) / (2 * h)

    def p_below(self, K: float) -> float:
        g = self.grid
        if K <= g[0][0]:
            return 0.0
        if K >= g[-1][0]:
            return 1.0
        return _interp(g, K)

    def p_above(self, K: float) -> float:
        return 1 - self.p_below(K)

    def quantile(self, q: float) -> float:  # K with P(S_T < K) = q
        g = self.grid
        for (k0, p0), (k1, p1) in zip(g, g[1:]):
            if p0 <= q <= p1:
                return k0 if p1 == p0 else k0 + (q - p0) / (p1 - p0) * (k1 - k0)
        return g[0][0] if q < g[0][1] else g[-1][0]


def _sma(c, n):
    return float(np.mean(c[-n:])) if len(c) >= n else None


def _rsi(c, n: int = 14):
    d = np.diff(np.asarray(c, dtype=float))
    if len(d) < n * 3:
        return None
    up, dn = np.where(d > 0, d, 0.0), np.where(d < 0, -d, 0.0)
    au, ad = up[:n].mean(), dn[:n].mean()
    for u, w in zip(up[n:], dn[n:]):  # Wilder smoothing
        au, ad = (au * (n - 1) + u) / n, (ad * (n - 1) + w) / n
    return 100.0 if ad == 0 else float(100 - 100 / (1 + au / ad))


LEAN_TONES = ((3, "up", "BULLISH"), (1, "lean-up", "LEANING UP"), (0, "neutral", "NO CLEAR LEAN"),
              (-2, "lean-down", "LEANING DOWN"), (-99, "down", "BEARISH"))


def direction_lean(closes, term: list[dict], rr25) -> dict:
    """Score direction from trend, momentum, stretch, skew and options flow. Low-confidence by nature."""
    c = np.asarray(closes, dtype=float)
    spot = float(c[-1])
    f = []

    def add(label, value, points, note):
        f.append({"label": label, "value": value, "points": points, "note": note})

    s20, s50, s200 = _sma(c, 20), _sma(c, 50), _sma(c, 200)
    if s50:
        up = spot > s50
        add("Price vs 50-day avg", f"{(spot / s50 - 1) * 100:+.1f}%", 1 if up else -1,
            "Above the 50-day average: the intermediate trend is up." if up
            else "Below the 50-day average: the intermediate trend is down.")
    if s50 and s200:
        up = s50 > s200
        add("50-day vs 200-day", "golden cross" if up else "death cross", 1 if up else -1,
            "50-day average above the 200-day: a long-term uptrend." if up
            else "50-day average below the 200-day: a long-term downtrend.")
    if len(c) > 63:
        r3 = spot / c[-64] - 1
        add("3-month return", f"{r3 * 100:+.1f}%", 1 if r3 > 0.05 else -1 if r3 < -0.05 else 0,
            "Strong 3-month momentum tends to persist for a while." if r3 > 0.05 else
            "Weak 3-month momentum tends to persist for a while." if r3 < -0.05 else "Flat over 3 months.")
    if len(c) > 21:
        r1 = spot / c[-22] - 1
        add("1-month return", f"{r1 * 100:+.1f}%", 1 if r1 > 0.03 else -1 if r1 < -0.03 else 0,
            "Up over the last month." if r1 > 0.03 else "Down over the last month." if r1 < -0.03 else "Flat over the last month.")
    rsi = _rsi(c)
    if rsi is not None:
        add("RSI 14", f"{rsi:.0f}", -1 if rsi > 70 else 1 if rsi < 30 else 0,
            "Overbought: after a run like this, pullbacks are common." if rsi > 70 else
            "Oversold: after a drop like this, bounces are common." if rsi < 30 else "Not stretched either way.")
    if rr25 is not None:
        v = rr25 * 100
        add("25Δ risk reversal", f"{v:+.1f} vol", 1 if v > 1 else -1 if v < -8 else 0,
            "Calls priced above puts: traders are paying up for upside." if v > 1 else
            "Puts far richer than calls: heavy demand for crash protection." if v < -8 else
            "Normal put skew, no unusual fear or greed.")
    cv = sum(e.get("flow", {}).get("cvol", 0) for e in term)
    pv = sum(e.get("flow", {}).get("pvol", 0) for e in term)
    basis = "volume"
    if cv + pv < 500:  # early in the session volume is thin; fall back to open interest
        cv = sum(e.get("flow", {}).get("coi", 0) for e in term)
        pv = sum(e.get("flow", {}).get("poi", 0) for e in term)
        basis = "open interest"
    pcr = pv / cv if cv > 0 else None
    if pcr is not None and cv + pv >= 200:
        add(f"Put/call {basis}", f"{pcr:.2f}", 1 if pcr < 0.6 else -1 if pcr > 1.3 else 0,
            "Call-heavy options activity: traders are positioned for upside." if pcr < 0.6 else
            "Put-heavy options activity: traders are hedging or betting on downside (normal for index ETFs)." if pcr > 1.3 else
            "Balanced put/call activity.")

    score = sum(x["points"] for x in f)
    tone, label = next((t, l) for th, t, l in LEAN_TONES if score >= th)
    n = max(len(f), 1)
    agree = max(sum(x["points"] > 0 for x in f), sum(x["points"] < 0 for x in f)) / n
    return {"score": score, "max": len(f), "tone": tone, "label": label, "factors": f,
            "agreement": agree, "tilt": 0.5 * score / n,  # center shift in sigmas, capped at half a sigma
            "sma20": s20, "sma50": s50, "sma200": s200, "rsi": rsi, "put_call": pcr, "pc_basis": basis}


def build_outlook(spot: float, r: float, term: list[dict], closes, dates, lean: dict) -> dict:
    rows = []
    usable = [e for e in term if len(e.get("chain", [])) >= 5] or term
    max_days = term[-1]["dte"] * 1.05
    for label, days in OUTLOOK_HORIZONS:
        if days > max_days:
            continue
        T = days / 365
        sig = constant_maturity_iv(term, days)
        if not sig:
            continue
        src = min(usable, key=lambda e: abs(math.log(max(e["dte"], 0.5) / days)))
        F = spot * math.exp(r * T)
        dist = _Dist(F, T, sig, _smile_fn(src))
        em = spot * sig * math.sqrt(T)
        tilt_c = spot * math.exp(lean["tilt"] * sig * math.sqrt(T))
        rows.append({
            "label": label, "days": round(days, 2), "iv": sig, "src_expiry": src["expiry"],
            "em": em, "em_pct": em / spot, "forward": F,
            "lo1": dist.quantile(0.1587), "hi1": dist.quantile(0.8413),
            "lo2": dist.quantile(0.025), "hi2": dist.quantile(0.975),
            "median": dist.quantile(0.5),
            "p_up": dist.p_above(spot),
            "p_up_1sd": dist.p_above(spot + em), "p_dn_1sd": 1 - dist.p_above(max(spot - em, 1e-9)),
            "p_up_2sd": dist.p_above(spot + 2 * em),
            "p_dn_2sd": 1 - dist.p_above(spot - 2 * em) if spot - 2 * em > 0 else 0.0,
            "lean_target": tilt_c,
        })
    # fine-grained cone for the chart
    cone = []
    for days in (1, 2, 3, 5, 7, 10, 14, 21, 30, 40, 50, 60, 75, 90, 120, 150, 180):
        if days > max_days:
            break
        T = days / 365
        sig = constant_maturity_iv(term, days)
        if not sig:
            continue
        src = min(usable, key=lambda e: abs(math.log(max(e["dte"], 0.5) / days)))
        dist = _Dist(spot * math.exp(r * T), T, sig, _smile_fn(src))
        cone.append([days, round(dist.quantile(0.025), 4), round(dist.quantile(0.1587), 4),
                     round(dist.quantile(0.5), 4), round(dist.quantile(0.8413), 4), round(dist.quantile(0.975), 4),
                     round(spot * math.exp(lean["tilt"] * sig * math.sqrt(T)), 4)])
    # recent path (about 3 months) so the cone has something to hang off; x = calendar days from today
    path = []
    if dates is not None and len(closes) > 1:
        last = dates[-1]
        for d, cl in list(zip(dates, closes))[-64:]:
            path.append([-(last - d).days, round(float(cl), 4)])
    return {"horizons": rows, "lean": lean, "path": path, "cone": cone,
            "cone_cols": ["days", "q025", "q16", "median", "q84", "q975", "lean"]}


def analyze(ticker: str, name: str | None = None, light: bool = False) -> dict:
    """Full IV analysis for one ticker.

    name:  skip the company-name lookup when the caller already knows it
    light: fewer expirations and no live-quote call (bulk builds, ~10 requests per ticker)
    """
    ticker = ticker.strip().upper()
    tk = yf.Ticker(ticker)
    now = dt.datetime.now(NY)

    with cf.ThreadPoolExecutor(max_workers=4) as pool:
        f_opts = pool.submit(_safe, lambda: list(tk.options or []), [])
        f_hist = pool.submit(_safe, lambda: tk.history(period="2y", interval="1d"), None)
        f_name = pool.submit(lambda: name) if name else pool.submit(_name, tk)
        f_earn = pool.submit(_next_earnings, tk)
        f_rate = pool.submit(risk_free_rate)
        exps = f_opts.result()
        hist = f_hist.result()
        r = f_rate.result()
        earnings = f_earn.result()
        name = f_name.result()

    earn_date = None
    if earnings:
        try:
            earn_date = dt.date.fromisoformat(earnings[:10])
        except ValueError:
            earn_date = None

    if hist is None or hist.empty:
        raise ValueError(f"No price data for '{ticker}'. Check the symbol.")
    if not exps:
        raise ValueError(f"'{ticker}' has no listed options.")

    close_s = hist["Close"].dropna()
    closes = close_s.values
    spot = float(closes[-1])
    if not light:  # daily history already carries today's last price; this just refreshes it
        try:
            lp = tk.fast_info.get("lastPrice")
            if lp and lp > 0:
                spot = float(lp)
        except Exception:
            pass

    picks = _pick_expiries(exps, now, earn_date, LIGHT_DTES if light else TARGET_DTES)
    with cf.ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(analyze_expiry, tk, e, T, spot, r) for e, T in picks]
        term = []
        for f in futs:
            try:
                res = f.result()
                if res:
                    term.append(res)
            except Exception:
                continue
    term = drop_calendar_outliers(term)
    if not term:
        raise ValueError(f"Couldn't solve IV for '{ticker}' — option quotes look empty.")

    iv30 = constant_maturity_iv(term, 30)
    hv20, hv30 = realized_vol(closes, 20), realized_vol(closes, 30)
    rank = _record_and_rank(ticker, iv30, now.date().isoformat())

    near30 = min(term, key=lambda e: abs(e["dte"] - 30))
    earn_days = (earn_date - now.date()).days if earn_date else None

    iv90 = constant_maturity_iv(term, 90) if term[-1]["dte"] >= 60 else None
    outlier = outlier_share(closes)
    signal = build_signal(iv30, iv90, hv20, hv30, rank, earn_days, near30, outlier)
    try:
        outlook = build_outlook(spot, r, term, closes, close_s.index,
                                direction_lean(closes, term, near30.get("rr25")))
    except Exception as e:  # never let the forecast panel break the core IV lookup
        outlook = {"error": str(e), "horizons": [], "path": []}

    return {
        "ticker": ticker,
        "outlier_share": outlier,
        "iv90": iv90,
        "signal": signal,
        "name": name,
        "rr25_30d": near30.get("rr25"),
        "fly25_30d": near30.get("fly25"),
        "cone": vol_cone(closes),
        "iv_hv_pctl": hv_percentile(closes, iv30),
        "event": event_move(term, earn_date, spot),
        "spot": spot,
        "rate": r,
        "asof": now.strftime("%Y-%m-%d %H:%M %Z"),
        "iv30": iv30,
        "expected_move_30d": spot * iv30 * math.sqrt(30 / 365) if iv30 else None,
        "hv20": hv20,
        "hv30": hv30,
        "iv_hv_ratio": (iv30 / hv30) if iv30 and hv30 else None,
        "skew_30d": near30.get("skew"),
        "history": rank,
        "earnings": earnings[:10] if earnings else None,
        "earnings_in_days": earn_days,
        "live_quotes": sum(e["live_quotes"] for e in term) / len(term),
        "outlook": outlook,
        "term": term,
    }
