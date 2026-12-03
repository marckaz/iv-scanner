"""IV — type a ticker, get its implied volatility.

  python iv.py              start the web app at http://127.0.0.1:4700
  python iv.py NVDA SPY     print IV for tickers in the terminal
"""
from __future__ import annotations

import json
import math
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import iv_engine

PORT = 4700
ROOT = Path(__file__).parent
CACHE_SECONDS = 45
_cache: dict[str, tuple[float, dict]] = {}
_cache_lock = threading.Lock()


def _clean(obj):
    """JSON can't carry NaN/inf; turn them into null."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    return obj


def lookup(ticker: str) -> dict:
    t = ticker.strip().upper()
    with _cache_lock:
        hit = _cache.get(t)
        if hit and time.time() - hit[0] < CACHE_SECONDS:
            return hit[1]
    data = _clean(iv_engine.analyze(t))
    with _cache_lock:
        _cache[t] = (time.time(), data)
    return data


# ----------------------------------------------------------------- web ----

class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlparse(self.path)
        if url.path in ("/", "/index.html"):
            self._send(200, (ROOT / "index.html").read_bytes(), "text/html; charset=utf-8")
            return
        if url.path == "/api/health":
            self._send(200, b'{"ok":true,"mode":"live"}', "application/json")
            return
        if url.path == "/api/market":
            try:
                self._send(200, json.dumps(_clean(iv_engine.market_regime())).encode(), "application/json")
            except Exception as e:
                self._send(502, json.dumps({"error": f"{type(e).__name__}: {e}"}).encode(), "application/json")
            return
        if url.path == "/api/iv":
            t = (parse_qs(url.query).get("t") or [""])[0]
            if not t or len(t) > 12 or not all(c.isalnum() or c in ".-^=" for c in t):
                self._send(400, b'{"error":"Enter a valid ticker."}', "application/json")
                return
            try:
                body = json.dumps(lookup(t)).encode()
                self._send(200, body, "application/json")
            except ValueError as e:
                self._send(404, json.dumps({"error": str(e)}).encode(), "application/json")
            except Exception as e:
                msg = f"Data fetch failed: {type(e).__name__}: {e}"
                self._send(502, json.dumps({"error": msg}).encode(), "application/json")
            return
        self._send(404, b"not found", "text/plain")


def serve(open_browser: bool = True):
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    url = f"http://127.0.0.1:{PORT}"
    print(f"IV scanner running at {url}  (Ctrl+C to stop)", flush=True)
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


# ----------------------------------------------------------------- cli ----

def pct(x, digits=1):
    return "—" if x is None else f"{x * 100:.{digits}f}%"


def money(x):
    return "—" if x is None else f"${x:,.2f}"


def print_report(d: dict):
    name = f"  {d['name']}" if d.get("name") else ""
    print(f"\n{d['ticker']}{name}   {money(d['spot'])}   ({d['asof']})")
    print("=" * 64)
    print(f"  IV (30-day)        {pct(d['iv30'])}")
    print(f"  1-SD move, 30d     ±{money(d['expected_move_30d'])}")
    print(f"  Realized vol 30d   {pct(d['hv30'])}   (20d {pct(d['hv20'])})")
    ratio = d.get("iv_hv_ratio")
    if ratio:
        tag = "options rich vs realized" if ratio > 1.1 else "options cheap vs realized" if ratio < 0.9 else "roughly fair vs realized"
        print(f"  IV / HV            {ratio:.2f}x  — {tag}")
    h = d["history"]
    if h["iv_rank"] is not None:
        print(f"  IV Rank / Pctl     {h['iv_rank'] * 100:.0f} / {h['iv_percentile'] * 100:.0f}   ({h['days']} days of history)")
    else:
        print(f"  IV Rank            building history ({h['days']}/20 days logged)")
    if d.get("rr25_30d") is not None:
        print(f"  25d RR / fly       {d['rr25_30d'] * 100:+.1f} / {d['fly25_30d'] * 100:+.1f} vol pts")
    if d.get("iv_hv_pctl") is not None:
        print(f"  IV vs 2y realized  {d['iv_hv_pctl'] * 100:.0f}th percentile")
    ev = d.get("event")
    if ev and ev.get("move"):
        print(f"  Earnings move      ±{ev['move'] * 100:.1f}% (±{money(ev['move_usd'])}) implied, {ev['pre_expiry']} -> {ev['post_expiry']}")
    if d.get("earnings_in_days") is not None and d["earnings_in_days"] >= 0:
        print(f"  Earnings           {d['earnings']} (in {d['earnings_in_days']}d)")
    s = d["signal"]
    print(f"\n  VOL SIGNAL  [{s['score']:+d}]  {s['verdict']}")
    for f in s["factors"]:
        print(f"    {f['points']:+d}  {f['label']:<15} {f['value']:<20} {f['note']}")
    for w in s["warnings"]:
        print(f"    !  {w}")
    print(f"    Fits: {', '.join(s['strategies'])}")
    if s.get("one_sd"):
        lv = s["one_sd"]
        print(f"    1-SD range to {lv['expiry']}: {money(lv['low'])} – {money(lv['high'])}")
    o = d.get("outlook") or {}
    if o.get("horizons"):
        L = o["lean"]
        print(f"\n  DIRECTION LEAN  [{L['score']:+d} of ±{L['max']}]  {L['label']}  (trend/flow read, not a prediction)")
        for f in L["factors"]:
            print(f"    {f['points']:+d}  {f['label']:<20} {f['value']:<14} {f['note']}")
        print("\n  Horizon   ±1-SD move       68% range            Median    Odds up   Lean target")
        for h in o["horizons"]:
            rng = f"{money(h['lo1'])} – {money(h['hi1'])}"
            print(f"  {h['label']:<6} {money(h['em']):>9} {h['em_pct'] * 100:5.1f}%  {rng:<22} {money(h['median']):>9}"
                  f"   {h['p_up'] * 100:5.0f}%   {money(h['lean_target']):>9}")
    print("\n  Expiry       DTE   ATM IV   ±1-SD move   Straddle")
    for e in d["term"]:
        print(f"  {e['expiry']}  {e['dte']:>5.0f}   {pct(e['atm_iv']):>6}   {money(e['expected_move']):>10}   {money(e['straddle']):>8}")
    if d["live_quotes"] < 0.5:
        print("\n  ! Most quotes have no live bid/ask (market closed?) — using last trade prices.")
    print()


def main(argv):
    if not argv or argv == ["--no-browser"]:
        serve(open_browser=not argv)
        return
    for t in argv:
        try:
            print_report(lookup(t))
        except Exception as e:
            print(f"\n{t.upper()}: {e}\n")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1:])
