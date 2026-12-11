# Replay Backtest Simulator

## Run (PowerShell)
```
$py = "C:\Users\Tommy\AppData\Local\Python\pythoncore-3.14-64\python.exe"
& $py -m pip install pandas numpy
cd $HOME\Downloads
& $py replay_sim.py --csv "$HOME\Downloads\usa500idxusd-m1-bid-2023-06-01-2024-12-31.csv"
```
The simulator opens in your browser at http://localhost:8765. To stop it, press Ctrl+C in PowerShell. Your session saves to `replay_session.json` automatically, and the start screen offers **Resume**.

The chart library loads from the internet (unpkg). If you need to run offline, download `lightweight-charts.standalone.production.js` (v5.0.9) and put it next to the script.

## Features
- **Start prompt**: start date and time (ET), starting balance, spread, $ per point and commission.
- **Layouts**: 1, 2 side by side, 2 stacked, 1+2, or a 4-chart grid. Each chart has its own timeframe (1m to D). All charts stay in sync with the replay clock.
- **Chart design** (⚙ Chart):
  - Colours for the background, grid, candle bodies, borders, wicks, crosshair and sessions.
  - Font size.
  - Dark, Light and Mono presets.
- **Light / dark mode**: ☀ / 🌙 button in the top bar. It switches the whole interface and the charts.
- **Day H/L** (top-bar button, off by default): turns the ICT-style daily markers on and off. Each day gets a dotted separator line and solid high/low lines that span that day.
- **Markers ▾** (all charts, saved in your browser):
  - Daily markers: separator and high/low lines can be switched separately. The day can start at 00:00 or 18:00 ET, and date/price labels are optional.
  - Day-of-week labels (Mon, Tue …) at the top of each day.
  - RTH gap: the box between the previous session's 16:00 close and the 09:30 open, with its CE, drawn across that session. It needs a candle that starts at 09:30 (charts of 30m and below, or 1H in RTH mode).
  - Week high/low lines for each week, with the previous week's high and low (PWH / PWL) extended to the latest candle. Weeks start Monday 00:00, or Sunday 18:00 when the day starts at 18:00.
  - ICT opens and gaps: **Midnight Open (MNO)** at 00:00 ET, **NDOG** (new day opening gap, 17:00 close → 18:00 open) and **NWOG** (new week opening gap, Friday close → Sunday 18:00 open). Gaps are boxed with their CE (midpoint), start at the prior session's closing candle and extend to the latest candle. Gaps are always measured on the **1-minute** candles either side (for example 15:59 and 09:30), whatever timeframe you are viewing. By default the box covers both candles in full: for a gap up from the closing candle's low to the opening candle's high, for a gap down from the closing candle's high to the opening candle's low; switch **Gap edges** to *close → open* for the classic ICT definition; choose how many recent gaps to show (1–5). MNO needs a candle that starts at 00:00, so it shows on charts up to 2H; NWOG and week high/low also show on the daily chart.
  - Asia, London and New York sessions, each with editable ET times. For each session you can turn on open/close vertical lines, the high/low lines, or both. These show on charts of 1H and below.
  - Closed trades are hidden from the chart each time the simulator starts. Tick "Show closed trades" to see them. The 👁 button in the Positions, Orders and History tabs hides or shows a single trade.
- **Navigation**:
  - ◀ / ▶| step one candle (or ← / →).
  - ▶ plays the replay (Space), at speeds from 1x to max.
  - "Step" sets the candle size for each step.
  - **Go to** jumps to the next Asian open (20:00), London open (03:00), London killzone (02:00), NY killzone (07:00), NY open (09:30), Silver Bullet (03:00 / 10:00 / 14:00), PM session (13:30), midnight or next trading day. You can also enter any date and time.
  - Going back is view-only. Press ⏭ Live to trade again.
  - **🎲 Random** jumps to a random weekday in your data (and in any ⇄ Compare symbols) at the time of day you choose (keep current, 18:00, 20:00, 02:00, 07:00, 08:30, 09:30, 10:00, 13:30), optionally between two dates. Trading continues from there in the same session, so your stats cover many different market conditions instead of one stretch. Open positions are closed at market (exit reason "Random jump") and pending orders cancelled first, after you confirm.
- **Drawing tools** (left bar):

  | Tool | Shortcut |
  |---|---|
  | Horizontal line | H |
  | Horizontal ray | R |
  | Trend line | T |
  | Ray | — |
  | Vertical line | V |
  | Rectangle | B |
  | Fib / OTE | F |
  | Long position | L |
  | Short position | S |
  | Text | — |

  - The 🧲 magnet snaps points to the candle's open, high, low or close.
  - Drag a drawing to move it, or drag its handles to reshape it. Del removes the selected drawing. Right-click a drawing for more options.
  - A long or short position drawing shows the R:R and position size. Use **Send as order** to place it.
- **Indicators** (active chart):
  - EMA, SMA, daily VWAP and Bollinger bands.
  - RSI, ATR and MACD in their own panes.
  - ICT levels: PDH/PDL, Asia and London highs/lows, midnight open, NY open.
  - Session and killzone shading.
- **Orders**:
  - Quick BUY / SELL with risk %, SL points and R:R.
  - Order ticket with market, limit or stop orders, sized by risk % or by units. You can tag a setup, tick confluences and add notes.
  - Drag SL, TP or a pending order's price line on the chart to change it.
  - Positions table actions: BE (stop to breakeven), ½ (close half), Close, and edit SL/TP.
- **Account**: balance, equity, open P&L, realized P&L, win rate. Tabs for Positions, Orders, History and Log.
- **Trade journal (📝)**: every open position and closed trade has a 📝 button in the Positions and History tabs. Write notes and set a grade (A+–D), whether you followed your plan, and your emotion. You can edit it any time, even after the trade closes. The journal is saved with the session, included in the trades CSV, and 🏁 Finalize breaks results down by grade, plan and emotion.
- **🏁 Finalize**:
  - Summary stats: win rate, profit factor, expectancy, drawdown, streaks, Sharpe ratio.
  - Equity curve and R-multiple distribution.
  - Breakdowns by session, Silver Bullet window, weekday, hour, tag, confluences, liquidity swept, PO3, premium/discount, daily and 1H alignment, R:R, stop size in ATR, trade number of the day, and previous result.
  - MFE/MAE insights.
  - **Download** the trades CSV and the stats CSV.

## Fill rules (1-minute bars)
- Bid data. Buys pay the spread.
- Limit and stop orders fill on touch. If price gaps through the level, the fill is at the bar's open.
- If the SL and TP are both inside the same 1-minute bar, the SL is assumed to hit first (conservative).
- Daily candles start at 18:00 ET. All times are ET.

## Running it directly on a phone (no PC)
- **Android – Pydroid 3** (recommended):
  1. Install Pydroid 3 from the Play Store. In its **Pip** menu, install `pandas` and `numpy`.
  2. Put `replay_sim.py` and your CSV in the phone's **Download** folder.
  3. Open `replay_sim.py` in Pydroid and press ▶. With no `--csv`, it finds the CSV by itself; if there are several, it asks which one to use.
  4. Open Chrome at `http://localhost:8765`. If Android stops Pydroid in the background, go back to Pydroid and press ▶ again; your session resumes.
- **iPhone – Pyto** comes with pandas and numpy, but iOS pauses apps in the background, so the server usually stops as soon as you switch to Safari. On iPhone, use the PC + Wi-Fi method below.
- You can also set `CSV_PATH = "..."` near the top of the script instead of passing `--csv`.

## Using it on a phone or tablet (PC runs it)
The simulator still runs on your PC; the phone is a screen for it.
1. On the PC, start it with `--lan` added:
   `& $py replay_sim.py --csv "...csv" --lan`
2. PowerShell prints an address such as `http://192.168.1.23:8765`. If Windows Firewall asks, allow access on **Private** networks.
3. On the phone, connect to the **same Wi-Fi** and open that address in Safari or Chrome.
4. Optional: use Share → **Add to Home Screen** to open it like an app.

### Phone layout
- One chart by default. Pinch to zoom the chart and drag with one finger to scroll it.
- The tool bar sits above the chart.
  - Tap a tool, then tap the chart (one-point tools).
  - For two-point tools, tap twice or tap and drag.
- Tapping a drawing selects it. Drag it to move it, or use the floating **Delete / Send order** buttons.
- The floating **SELL / BUY** buttons are quick orders. **☰ Trade** opens the full order ticket.

Only use `--lan` on a network you trust, such as home Wi-Fi. Anyone on that network can open the simulator.

## ⇄ Compare symbols & SMT (replay)
- **⇄ Compare** in the top bar lists your other data files (for example NQ next to ES). Tick one to load it; it runs on the same replay clock as the main symbol. Loaded files are remembered and reloaded when you resume.
- Each chart's title then becomes a symbol picker, so a 2- or 4-chart layout can show ES and NQ side by side. Drawings stay with the symbol they were drawn on.
- **Orders always go to the trading symbol**, the file chosen under *Symbol* when you start or resume a session; the order panel says which one. Compare charts are view-only: no positions, order lines or Insight on them.
- **Markers → SMT divergence** marks where one symbol makes a higher high (red ▼) or lower low (green ▲) that the other doesn't, comparing swing points on the same timeframe. Pick the symbol to compare against (auto = the other one) and the swing size (candles each side that confirm a swing). It only uses candles up to the replay time.

## 💡 Insight (probability of profit)
Click **💡 Insight**. A long/short position box appears on the chart next to a floating panel (drag the panel by its title).
- **Drag the box's entry, stop and target handles** on the chart, or type the prices. The panel and the box stay in sync, and the probability recalculates after each change ("auto-update").
- If a Long/Short position drawing is already selected, Insight uses it instead of making a new box.
- Closing the panel removes the temporary box. Use **Keep box on chart** to keep it, or **Place order** to trade it.
The estimate uses **only data up to the replay time**, so there's no look-ahead:
1. **History.** The simulator replays your exact trade, with the same direction, time of day (±60 min) and stop/target measured in 5m ATR, on every past day in the look-back. It counts how often TP was hit before SL.
2. **Similar context.** It narrows that history to past days that matched today on four things: 1H trend, prior-day premium/discount, Power of Three vs the midnight open, and the prior daily candle. If too few days match, it drops features until there are enough.
3. **ICT / AMT checklist.** These checks nudge the rate up or down using heuristic weights:
   - a liquidity sweep before entry
   - a 5m MSS with displacement
   - entry at an FVG
   - opposing HTF FVGs in the way
   - a stop resting at obvious liquidity
   - a target at the draw on liquidity
   - the 1H dealing range and OTE
   - room left in the ADR
   - the prior day's value area (POC, VAH, VAL)

   SMT is shown as N/A because it needs a second index.

The result shows the probability, the break-even win rate, expected value in R, a grade, and every check. From there you can **Draw on chart**, **Place order**, or **Copy summary** to paste into Claude for a second opinion.

### 🔎 Find setup (inside the Insight panel)
Set the **minimum probability %**, the **minimum R:R**, the direction, how many days ahead to search, and whether to search killzones only. Press **Find next setup** to scan forward from the replay time in 15-minute steps.
- At each step it tries several structure-based ideas: a market entry, a stop beyond the recent 5m swing or 1–1.5 ATR, and a target at your R:R or the next liquidity pool.
- It stops at the first idea that meets your criteria, jumps the replay to that moment, and draws the box.
- Each moment is judged only with data available then.
- To guard against the checklist inflating a weak idea, the history-only rate must be within 10 points of your target, and at least 40 similar past days are needed.
- A search runs for up to about 45 seconds. Press again to continue from where it stopped.

- **Setup TF → Any**: checks every minute and tries every timeframe whose candle closes at that minute (1H, 30m, 15m, 5m, 3m, 2m, 1m). The result says which timeframe produced the setup, and later edits are evaluated on that timeframe.
- Long searches continue automatically in chunks of about 45 seconds. Press **■ Stop** to end one early; it shows the best idea seen so far.

**Checklist groups (Insight):**
- **Higher-timeframe context:** the four history-matched items, entry inside a 4H/Daily FVG or order block, and the 1H dealing range.
- **Liquidity:** a fresh sweep and reclaim of a session or external swing pool in the last ~90 minutes, and opposing liquidity taken earlier today.
- **Entry PD array:**
  - an unmitigated FVG
  - an order block (scored higher on its first touch)
  - a breaker block
  - an inverse FVG
  - OTE (62–79% of the last leg)
  - stacked confluence when two or more of these overlap
- **Confirmation:** an MSS with displacement on the setup TF, a bonus for a sweep followed by an MSS, a rejection candle, and not chasing (distance from EMA20).
- **Timing:** killzone, avoiding the 08:30/09:30 print, and the Silver Bullet window with an FVG.
- **Risk & target:** a stop beyond the protective swing, a stop not resting at a liquidity pool, a target at or before the draw on liquidity, no opposing FVG or OB in the path, and ADR room.
- **AMT:** prior-day value area.
- **SMT:** not available, because it needs a second index.

Weights are heuristic. The total nudge is capped at ±1.0 log-odds.

## Fibonacci retracement
Use the ƒ tool (or press F) and drag from one swing to the other. The default levels are 0, .236, .382, .5, .618, .705, .786, 1, -0.272, -0.618 and -1, with the OTE zone (.618–.786) shaded. Select the fib to edit its levels, extend it right, or reverse it.

## TradingView-style layout
- TradingView colours (#131722 dark / white light) with teal and red candles.
- Icon toolbar, and a symbol, timeframe and OHLC legend on each chart.
- Your old custom colours are reset once. Change them again under ⚙ Chart.

## ICT drawing tools (left toolbar → **ICT**)
- **Lines:** BOS, iBOS (dashed), MSS, CHoCH, BSL/SSL, EQH/EQL and Sweep. Each is a horizontal line from the first click to where you release, labelled on the line.
- **Boxes:** bullish/bearish FVG and inverse FVG (with a CE midline), order blocks, breakers, mitigation blocks (with a 50% line), and volume imbalance.
- Select a drawing to change its type or label, or to extend it right.

## 🔍 HTF candle magnifier (replay and Tradier)
Click **🔍 HTF**, choose how many candles (1–6) and a timeframe above 5m (10m, 15m, 30m, 1H, 2H, 4H, D; on Tradier also W). The last candles of that timeframe are drawn large in a panel on the right of the active chart (or every chart), with their time labels, high/low and the current price. The last candle is the one still forming (dashed outline), and it grows as the chart plays or refreshes. FVGs between the shown candles are shaded. Set Candles to *off* to hide it.

## RTH / ETH
- The **ETH/RTH** button in the top bar, also under ⚙ Chart → Trading hours, switches between extended hours and regular 09:30–16:00 ET candles. RTH hourly candles start at 09:30, and stepping skips the overnight session.
- Orders still fill on every minute of data in both modes.

## 📡 Tradier (sandbox live trading)
Click **📡 Tradier** in the top bar, then paste your **sandbox** access token (Tradier → API Access). The token is saved only on this computer in `tradier_config.json`. Instead, you can set environment variables (on Replit: **Secrets**): `TRADIER_TOKEN` (sandbox token), optional `TRADIER_DATA_TOKEN` (production token, real-time quotes only) and optional `TRADIER_ACCOUNT`. Environment variables take priority over the saved file. Orders go to Tradier's paper-trading sandbox, and its market data is delayed.
- **Same chart tools as the replay:** drawing tools, Indicators, Markers, Day H/L, light/dark and ⚙ Chart settings all work on the live charts. ICT levels and ETH/RTH are replay-only.
- **Several symbols at once:** pick a layout (1, 2 side by side, 2 stacked, 1+2 or 4) and give each chart its own symbol and timeframe (1m to 4H, D). Click a chart, then type a symbol in the search box to put it on that chart. The quote, order panel and option chain follow the chart you clicked. Drawings are kept per symbol in your browser, and the layout and symbols are remembered.
- **Charts and quotes:** search any symbol (stocks, ETFs, indexes such as SPX). Charts refresh about every 15 s.
- **Stock / ETF orders:** buy, sell, sell short or buy to cover. Types are market, limit, stop and stop-limit, for day, GTC, pre-market or post-market. Each ticket has Preview and Place buttons.
- **Options:** pick an expiry and the chain shows bid, ask and delta. Click a **bid** to add a sell leg or an **ask** to add a buy leg.
  - With 1 leg, it sends a single option order (market, limit, stop or stop-limit).
  - With 2–4 legs, it sends a **multileg** order (market, debit, credit or even), with a net debit or credit estimated at mid.
- **Account:** balances, positions and today's orders (with a cancel button).
- **Close rules (⏱):** on the Positions tab, click ⏱ next to a position or a multileg group to add conditions that close it automatically: take profit (P&L ≥ $), stop loss (P&L ≤ −$), the underlying rising to or falling to a price, and a time limit (hold for minutes/hours/days, or close at a date and time ET). The first condition met sends the close order, at market or at your limit price. Rules are checked by the app's server every 5–10 s while it runs, even with the page closed, and are saved in `tradier_rules.json`. The **Close rules** tab lists every rule with its status and the order it sent. When a rule fires, the app also records the real-time bid/ask it would have closed at, then shows Tradier's actual fill next to it with the difference in $. The sandbox fills against prices delayed by about 15 minutes, so this shows what the trade would really have done. A rule fires once; if Tradier rejects the order (for example while the market is closed), it shows as failed and you close the position yourself or set a new rule.
- **Closing positions:** every position has a **Close** button, and option legs that belong together get a **Close all legs** row. Legs are grouped when they were opened by the same multileg order, or otherwise when they share an underlying. The close dialog lets you untick legs (up to 4), set how many contracts or spreads to close, and pick **Market** or **Limit**. For a limit, enter your price; for spreads, choose credit or debit (it's pre-set from the mid). It shows the mid and natural price, and you can preview with Tradier before sending.
- Tradier's API doesn't cover futures, forex or metals. Use proxies such as GLD/SLV, UUP/FXE, or SPX/XSP options.

### New Position panel (OptionAlpha style)
- **Strategy:** Equity, long/short call or put, call/put spreads, iron condor/butterfly and their reverse versions, strangles, straddles, or Custom.
- **Strikes:** each leg has −/+ steppers and a strike list. Use ◂ ▸ to step through expirations, and ▦ to open the option chain (OTM %, OI, delta, bid, ask; LC/SC/LP/SP badges mark the strikes you've picked).
- **Stats:**
  - Debit/credit range, mid, DTE, breakeven, max profit/loss, reward/risk.
  - EV, alpha (EV ÷ max loss), and the probability of profit, max profit and max loss, all from a lognormal model using the legs' implied volatility.
  - A payoff chart you can hover over.
- **SmartPricing:** Normal, Fast and Patient walk a limit order from your price toward the natural price (4×10 s, 3×5 s or 5×20 s). Off and Day send one limit price; Market sends a market order.
- **Chart buttons:** ⟲ resets the chart (auto-scale plus latest bars) and » jumps to the latest bar. Alt+R does the same as ⟲, on both the replay charts and the live chart.

### Distance from an indicator
- **Go to → Distance from indicator**: pick VWAP / EMA / SMA, a parameter (period; for VWAP the number of bars, 0 = daily VWAP from 18:00), a frame (1m…D) and a distance %. Jumps to just after the next *closed* candle on that frame where `close ÷ indicator − 1` reaches the distance (negative % = below). "New crossing only" skips candles that were already beyond it.
- **Indicators → Dist VWAP % / Dist EMA % / Dist SMA %**: parameters `len, tf` (e.g. `20,1H`; blank tf = the chart's own timeframe). Plots the % distance as a line on a subchart with a 0 line. Works in replay and Tradier mode.
