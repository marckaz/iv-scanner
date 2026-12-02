"""Build the hosted snapshot for GitHub Pages.

Runs the engine over watchlist.txt and writes static JSON next to index.html,
which detects there is no local API and switches to snapshot mode.

  python build_static.py            # whole watchlist -> ./site
  python build_static.py SPY NVDA   # just these tickers
"""
from __future__ import annotations

import concurrent.futures as cf
import datetime as dt
import json
import shutil
import sys
import time
from pathlib import Path

import iv_engine
from iv import _clean

ROOT = Path(__file__).parent
OUT = ROOT / "site"


def load_watchlist() -> list[str]:
    lines = (ROOT / "watchlist.txt").read_text(encoding="utf-8").splitlines()
    return [ln.split("#")[0].strip().upper() for ln in lines if ln.split("#")[0].strip()]


def run(ticker: str):
    err = None
    for attempt in range(3):
        try:
            return ticker, iv_engine.analyze(ticker), None
        except ValueError as e:  # bad symbol / no options: retrying won't help
            return ticker, None, str(e)
        except Exception as e:  # network hiccup or rate limit: back off and retry
            err = f"{type(e).__name__}: {e}"
            time.sleep(4 * (attempt + 1))
    return ticker, None, err


def main(argv: list[str]) -> int:
    tickers = [t.upper() for t in argv] or load_watchlist()
    (OUT / "data").mkdir(parents=True, exist_ok=True)

    done, errors = {}, {}
    with cf.ThreadPoolExecutor(max_workers=3) as pool:
        for t, d, err in pool.map(run, tickers):
            if d:
                (OUT / "data" / f"{t}.json").write_text(json.dumps(_clean(d)), encoding="utf-8")
                done[t] = True
                print(f"ok   {t:6} IV30 {d['iv30'] * 100:5.1f}%")
            else:
                errors[t] = err
                print(f"FAIL {t:6} {err}")

    try:
        market = iv_engine.market_regime()
        (OUT / "data" / "market.json").write_text(json.dumps(_clean(market)), encoding="utf-8")
    except Exception as e:
        print(f"FAIL market {e}")

    manifest = {
        "generated": dt.datetime.now(iv_engine.NY).strftime("%Y-%m-%d %H:%M %Z"),
        "tickers": [t for t in tickers if t in done],
        "errors": errors,
    }
    (OUT / "data" / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    shutil.copy(ROOT / "index.html", OUT / "index.html")
    print(f"\n{len(done)}/{len(tickers)} tickers -> {OUT}")
    return 0 if done else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
