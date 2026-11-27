# Development notes: Replay Simulator

These notes are the hand-off for any future session that works on this repo. Read them together with `README.md`.

## What it is
`replay_sim.py` is a single file. It runs a local Python HTTP server on `localhost:8765`, and the browser page is written into the file as one HTML/JS string. The charts use lightweight-charts v5.0.9, loaded from unpkg as `/lwc.js`; if a local `lightweight-charts.standalone.production.js` sits next to the script, that copy is used instead. Only `pandas` and `numpy` are needed. The owner runs it on Windows with Python 3.14:
`& $py replay_sim.py --csv "$HOME\Downloads\usa500idxusd-m1-bid-2023-06-01-2024-12-31.csv"`

## Data conventions
- **Input:** 1-minute OHLC data. The main source is a Dukascopy `usa500idxusd` CSV with epoch-millisecond UTC timestamps. Optional columns: `volume`.
- **Times:** everything is shown in **ET wall-clock time stored as fake-UTC epoch seconds**. The server converts ET to naive time and treats it as UTC. The JS front end formats with `toISOString`.
- **Loading:** `load_csv` makes two corrections.
  - It drops vendor "flat" filler bars: o=h=l=c with zero volume, or, if there is no volume column, inside weekend or closed hours.
  - It removes the repeated DST fall-back hour. Times must stay strictly increasing; otherwise LWC refuses the data and the chart goes blank.
- **Trading day:** starts at 18:00 ET (`SHIFT = 6h`). Daily candles are labelled with the trading date.
- **RTH view:** 09:30–16:00 ET, built by `Data.rth()`. RTH 1H candles start at 09:30, and stepping skips the overnight session.
- **Replay cursor `T`:** a 1m bar is visible when its open time is ≤ T−60. The forming (partial) bar is built from 1m data up to T. **There is no look-ahead anywhere.** Insight and Find setup use only bars before their evaluation time, and this has been checked by truncating the data and re-running.

## Main parts in the file
| Part | Where |
|---|---|
| Data aggregation, `bars` / `step` / `goto` / levels | `class Data` |
| Paper engine: orders, fills on 1m bars (SL first if both hit), spread, context features, autosave to `replay_session.json` | `class Engine` |
| Trade probability: history analogues in ATR units, similar-context match, ICT/SMC/AMT checklist with heuristic weights | `insight()`, `_hist_matrix`, `_obs`, `_fvgs`, `_ifvgs` |
| Forward scan (`Any` timeframe supported) | `find_setup()`, `_candidates()` |
| Results stats, insights, CSV export | `compute_stats()` |
| Tradier sandbox live trading: token in `tradier_config.json`, optional production `data_token` for real-time quotes, orders always go to the sandbox | `tr_*` functions, `/api/tr/*` |
| Front end: TradingView-style UI, drawing tools (incl. ICT lines/boxes, Fib, R:R boxes), markers (day/session H/L), Insight panel, OptionAlpha-style options ticket, chain modal | `HTML = r"""…"""` |

## Owner preferences and decisions so far
- ICT model: the 4H sets direction; a sweep must close back inside the level; no 08:30/09:30 displacement entries; the stop sits beyond the swept extreme, never in front of liquidity; one trade per day.
- Closed trades are hidden on the chart by default. Day markers are off by default; when on, they show a dotted separator plus the H/L lines once the day has closed.
- Probabilities come from statistics plus rules. No AI model is needed (the owner asked).
- Futures, forex and metals aren't available through Tradier's API. Use proxies (GLD/SLV, UUP/FXE, SPX/XSP options).

## Testing approach used
- Synthetic 1m CSVs: random walk, plus a Dukascopy-like file with weekend flats across the Nov 5, 2023 DST change.
- Headless Chromium through Playwright, driving the real UI.
- A mock Tradier HTTP server for the live-trading flows, enabled with `TRADIER_BASE=http://127.0.0.1:8899/v1/`.

## Never commit
`tradier_config.json` (holds the token), `replay_session*.json`, data CSVs.
