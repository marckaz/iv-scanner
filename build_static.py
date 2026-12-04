"""Build the hosted snapshot for GitHub Pages.

Runs the engine over watchlist.txt and writes static JSON next to index.html,
which detects there is no local API and switches to snapshot mode.

  site/data/<TICKER>.json   full analysis, loaded when a ticker is opened
  site/data/scan.json       one compact row per ticker for the scanner table
  site/data/market.json     VIX term structure
  site/data/manifest.json   tickers, groups, build time, failures

Yahoo rate-limits bursts per IP, so the build is gentle with it:
  * light mode (fewer expirations, ~10 requests per ticker), cached company names
  * when a ticker fails, probe a known-good symbol: if that fails too we're being
    rate-limited, so everyone pauses and the ticker is retried; if it works, the
    symbol itself is bad and isn't retried
  * a ticker that still fails keeps its last good snapshot (marked stale), which is
    kept between runs in data/last/ (cached by the workflow)

Two lists:
  watchlist.txt   core tickers, refreshed on every run
  universe.txt    ~1,000 more (S&P 500, MidCap 400, popular options names, ETFs), refreshed
                  in rotation: a quarter per run, plus anything with no snapshot or one older
                  than MAX_AGE. Tickers not refreshed this run publish their last snapshot.

  python build_static.py            # core + this run's slice of the universe -> ./site
  python build_static.py --all      # everything (the after-close run)
  python build_static.py SPY NVDA   # just these tickers
"""
from __future__ import annotations

import concurrent.futures as cf
import datetime as dt
import json
import shutil
import sys
import threading
import time
from pathlib import Path

import yfinance as yf

import iv_engine
from iv import _clean

ROOT = Path(__file__).parent
OUT = ROOT / "site"
STATE = ROOT / "data"            # persisted between workflow runs (actions/cache)
LAST = STATE / "last"            # last good full snapshot per ticker
NAMES = STATE / "names.json"     # company names never change; don't re-fetch them
WORKERS = 3
PACE = 0.8                       # seconds each worker rests between tickers
MAX_ATTEMPTS = 4
SHARDS = 4                       # the universe refreshes over this many 30-minute runs
MAX_AGE = 3 * 3600               # always refresh a universe snapshot older than this

_lock = threading.Lock()
_pause_until = 0.0


def load_list(path: Path, names: dict) -> tuple[list[str], dict[str, list[str]]]:
    """Parse a ticker list: "## Group" headings, one ticker per line, optional "# Company" comment."""
    tickers, groups, current = [], {}, "Other"
    if not path.exists():
        return tickers, groups
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("##"):
            current = line.lstrip("#").strip()
            continue
        sym, _, comment = line.partition("#")
        sym = sym.strip().upper()
        if not sym:
            continue
        if comment.strip() and sym not in names:
            names[sym] = comment.strip()
        if sym not in tickers:
            tickers.append(sym)
        groups.setdefault(current, []).append(sym)
    return tickers, groups


def _slim(o):
    """Round floats to 6 significant digits: a third smaller JSON, no visible difference."""
    if isinstance(o, float):
        return float(f"{o:.6g}")
    if isinstance(o, dict):
        return {k: _slim(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_slim(v) for v in o]
    return o


def _read_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _wait_gate():
    while True:
        with _lock:
            wait = _pause_until - time.time()
        if wait <= 0:
            return
        time.sleep(min(wait, 5))


def _pause(seconds: float):
    global _pause_until
    with _lock:
        if _pause_until < time.time() + seconds:
            _pause_until = time.time() + seconds
            print(f"  .. rate limited, pausing {seconds:.0f}s", flush=True)


def _rate_limited() -> bool:
    """Probe a symbol that always has data. Empty means Yahoo is throttling us."""
    try:
        return yf.Ticker("SPY").history(period="5d").empty
    except Exception:
        return True


def run(ticker: str, names: dict):
    err = None
    for attempt in range(MAX_ATTEMPTS):
        _wait_gate()
        try:
            d = iv_engine.analyze(ticker, name=names.get(ticker), light=True)
            time.sleep(PACE)
            return ticker, d, None
        except Exception as e:
            err = str(e)
        if not _rate_limited():
            return ticker, None, err  # the market data is fine; this symbol is the problem
        _pause(30 * (attempt + 1))
    return ticker, None, f"rate limited: {err}"


def summary(d: dict, stale: bool = False) -> dict:
    """Just the fields the scanner table needs."""
    h, s = d["history"], d["signal"]
    keep = ["ticker", "name", "spot", "asof", "iv30", "iv90", "hv30", "iv_hv_ratio", "iv_hv_pctl",
            "expected_move_30d", "rr25_30d", "earnings", "earnings_in_days"]
    out = {k: d.get(k) for k in keep}
    out["history"] = {"iv_rank": h.get("iv_rank"), "iv_percentile": h.get("iv_percentile"), "days": h.get("days")}
    out["signal"] = {"score": s["score"], "tone": s["tone"]}
    o = d.get("outlook") or {}
    lean = o.get("lean")
    out["lean"] = {"score": lean["score"], "tone": lean["tone"], "max": lean["max"]} if lean else None
    m = next((h for h in o.get("horizons", []) if h["label"] == "1M"), None)
    out["p_up_30"] = m["p_up"] if m else None
    out["summary"] = True
    out["stale"] = stale
    return out


def main(argv: list[str]) -> int:
    full = "--all" in argv
    argv = [a for a in argv if not a.startswith("--")]
    LAST.mkdir(parents=True, exist_ok=True)
    names = _read_json(NAMES, {})
    if argv:
        core, groups, ext = [t.upper() for t in argv], {}, []
    else:
        core, groups = load_list(ROOT / "watchlist.txt", names)
        uni, ugroups = load_list(ROOT / "universe.txt", names)
        ext = [t for t in uni if t not in core]
        for g, ts in ugroups.items():
            groups.setdefault(g, []).extend(ts)
    tickers = core + ext

    # which universe tickers to refresh this run
    slot = int(time.time() // 1800) % SHARDS
    now = time.time()
    refresh_ext, carry = [], []
    for i, t in enumerate(ext):
        prev = _read_json(LAST / f"{t}.json", None)
        old = not prev or now - prev.get("built_ts", 0) > MAX_AGE
        (refresh_ext if full or old or i % SHARDS == slot else carry).append(t)
    todo = core + refresh_ext
    print(f"refreshing {len(todo)} ({len(core)} core + {len(refresh_ext)} universe, slot {slot}), "
          f"carrying {len(carry)}", flush=True)

    data_dir = OUT / "data"
    if data_dir.exists():
        shutil.rmtree(data_dir)  # drop tickers that left the lists
    data_dir.mkdir(parents=True)

    started = time.time()
    fresh, stale, rows, errors = [], [], [], {}
    with cf.ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for t, d, err in pool.map(lambda s: run(s, names), todo):
            if d:
                d = _slim(_clean(d))
                d["built_ts"] = int(time.time())
                blob = json.dumps(d, separators=(",", ":"))
                (data_dir / f"{t}.json").write_text(blob, encoding="utf-8")
                (LAST / f"{t}.json").write_text(blob, encoding="utf-8")
                if d.get("name"):
                    names[t] = d["name"]
                rows.append(summary(d))
                fresh.append(t)
                print(f"ok    {t:6} IV30 {d['iv30'] * 100:5.1f}%", flush=True)
                continue
            errors[t] = err
            prev = LAST / f"{t}.json"
            if prev.exists():  # keep the last good snapshot rather than dropping the ticker
                d = _read_json(prev, None)
                if d:
                    d["stale"] = True
                    (data_dir / f"{t}.json").write_text(json.dumps(d), encoding="utf-8")
                    rows.append(summary(d, stale=True))
                    stale.append(t)
                    print(f"stale {t:6} {err}", flush=True)
                    continue
            print(f"FAIL  {t:6} {err}", flush=True)

    carried = []
    for t in carry:  # refreshed on an earlier run of the rotation; publish as-is
        prev = LAST / f"{t}.json"
        d = _read_json(prev, None)
        if d:
            shutil.copy(prev, data_dir / f"{t}.json")
            rows.append(summary(d))
            carried.append(t)

    NAMES.write_text(json.dumps(names, indent=0), encoding="utf-8")
    try:
        market = iv_engine.market_regime()
        (data_dir / "market.json").write_text(json.dumps(_clean(market)), encoding="utf-8")
    except Exception as e:
        print(f"FAIL market {e}")

    published = set(fresh) | set(stale) | set(carried)
    generated = dt.datetime.now(iv_engine.NY).strftime("%Y-%m-%d %H:%M %Z")
    (data_dir / "scan.json").write_text(json.dumps({"generated": generated, "rows": _slim(rows)}, separators=(",", ":")), encoding="utf-8")
    manifest = {
        "generated": generated,
        "tickers": [t for t in tickers if t in published],
        "groups": {g: [t for t in ts if t in published] for g, ts in groups.items()},
        "stale": stale,
        "errors": errors,
    }
    (data_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    shutil.copy(ROOT / "index.html", OUT / "index.html")
    if (ROOT / "docs").exists():
        shutil.copytree(ROOT / "docs", OUT / "docs", dirs_exist_ok=True)
    print(f"\n{len(fresh)} fresh, {len(carried)} carried, {len(stale)} stale, {len(tickers) - len(published)} missing "
          f"of {len(tickers)} in {time.time() - started:.0f}s -> {OUT}")
    if errors:
        print("errors:", " ".join(errors))
    return 0 if published else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
