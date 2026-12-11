#!/usr/bin/env python3
"""
Replay Backtest Simulator  (FX-Replay style, runs locally in your browser)

    python replay_sim.py --csv "C:\\Users\\you\\Downloads\\usa500idxusd-m1-bid-2023-06-01-2024-12-31.csv"

Opens http://localhost:8765 . Needs: pip install pandas numpy
CSV: 1-minute bars with timestamp/time (epoch s/ms or text) + open, high, low, close.
All times are shown in New York time (ET). Daily candles start 18:00 ET.
"""
import argparse
import csv
import io
import json
import re
import math
import os
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd

ET = "America/New_York"
TFS = {"1m": 1, "2m": 2, "3m": 3, "5m": 5, "10m": 10, "15m": 15, "30m": 30, "1H": 60, "2H": 120, "4H": 240, "D": 1440}
SHIFT = 6 * 3600                      # 18:00 ET becomes the start of a trading day
LWC_URL = "https://unpkg.com/lightweight-charts@5.0.9/dist/lightweight-charts.standalone.production.js"
HERE = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = ""      # optional: put your CSV path here (handy on phone IDEs that can't pass --csv)
SESSION_FILE = os.path.join(HERE if os.access(HERE, os.W_OK) else os.getcwd(), "replay_session.json")
GOTO = {  # preset name -> list of ET times of day
    "asia": ["20:00"], "london": ["03:00"], "london_kz": ["02:00"], "ny_kz": ["07:00"], "ny": ["09:30"],
    "sb": ["03:00", "10:00", "14:00"], "pm": ["13:30"], "day": ["18:00"], "midnight": ["00:00"],
}


# ============================================================ data
def load_csv(path, src_tz="UTC"):
    head = [c.strip().lower() for c in pd.read_csv(path, nrows=0).columns]       # read only the needed columns (saves memory on phones)
    want = {"timestamp", "time", "datetime", "date", "gmt time", "local time", "open", "high", "low", "close", "volume"}
    keep = [i for i, c in enumerate(head) if c in want] or None
    df = pd.read_csv(path, usecols=keep)
    df.columns = [c.strip().lower() for c in df.columns]
    tcol = next((c for c in df.columns if c in ("timestamp", "time", "datetime", "date", "gmt time", "local time")), df.columns[0])
    s = df[tcol]
    if np.issubdtype(s.dtype, np.number):
        v = s.astype("int64")
        unit = "ns" if v.iloc[0] > 1e17 else "ms" if v.iloc[0] > 1e11 else "s"
        idx = pd.to_datetime(v, unit=unit, utc=True)
    else:
        idx = pd.to_datetime(s, utc=False, dayfirst=False, format="mixed")
        idx = idx.dt.tz_localize(src_tz) if idx.dt.tz is None else idx
    idx = pd.DatetimeIndex(idx).tz_convert(ET)
    out = pd.DataFrame({k: df[k].astype(float).values for k in ("open", "high", "low", "close")}, index=idx)
    vol = df["volume"].astype(float).values if "volume" in df.columns else None
    del df
    keep = ~out.index.duplicated()
    out, vol = out[keep], (vol[keep] if vol is not None else None)
    order = np.argsort(out.index.values, kind="stable")
    out, vol = out.iloc[order], (vol[order] if vol is not None else None)
    ok = out.notna().all(axis=1).values.copy()
    # 1) drop "flat" filler bars (o=h=l=c) that data vendors such as Dukascopy add while the market is closed
    flat = ((out.open == out.high) & (out.high == out.low) & (out.low == out.close)).values
    if vol is not None:
        ok &= ~(flat & (vol <= 0))
    else:
        dow, hr = out.index.dayofweek.values, out.index.hour.values
        closed = (dow == 5) | ((dow == 6) & (hr < 18)) | ((dow == 4) & (hr >= 17))
        ok &= ~(flat & closed)
    out = out[ok]
    # 2) daylight-saving fall-back repeats 01:00-01:59 ET; times must keep increasing on the ET clock
    naive = out.index.tz_localize(None)
    out = out[~naive.duplicated(keep="first")]
    return out


class Data:
    def __init__(self, df):
        naive = df.index.tz_localize(None)
        self.t = (naive.values.astype("datetime64[s]").astype(np.int64))          # ET wall clock as epoch seconds
        self.o, self.h, self.l, self.c = (df[k].values.astype(float) for k in ("open", "high", "low", "close"))
        self.n = len(self.t)
        self.tf = {}
        for name, m in TFS.items():
            key = (self.t + SHIFT) // (m * 60)
            first = np.r_[True, key[1:] != key[:-1]]
            starts = np.flatnonzero(first).astype(np.int32)
            ends = np.r_[starts[1:], self.n].astype(np.int32)
            gof = (np.cumsum(first, dtype=np.int32) - 1)
            del first
            if len(starts) == self.n:                       # 1m: every bar is its own group -> reuse arrays (saves memory)
                self.tf[name] = dict(starts=starts, ends=ends, gof=gof, t=self.t, o=self.o, h=self.h, l=self.l, c=self.c)
                continue
            lab = key[starts] * 86400 if name == "D" else key[starts] * m * 60 - SHIFT
            del key
            self.tf[name] = dict(starts=starts, ends=ends, gof=gof, t=lab.astype(np.int64),
                                 o=self.o[starts], h=np.maximum.reduceat(self.h, starts),
                                 l=np.minimum.reduceat(self.l, starts), c=self.c[ends - 1])
        # helpers for context
        H = self.tf["1H"]
        H["ema50"] = pd.Series(H["c"]).ewm(span=50, adjust=False).mean().values
        for name in TFS:                                       # ATR(14) for every timeframe (setup scaling)
            F = self.tf[name]
            pc = np.r_[F["c"][0], F["c"][:-1]]
            tr = np.maximum(F["h"] - F["l"], np.maximum(abs(F["h"] - pc), abs(F["l"] - pc)))
            F["atr"] = pd.Series(tr).rolling(14, min_periods=1).mean().values
        self.dec = max(0, min(5, int(-math.floor(math.log10(max(np.median(np.abs(np.diff(self.c[:5000]))) or 0.01, 1e-5))) + 1)))

    def rth(self):
        """Regular trading hours (09:30-16:00 ET) view: 1m subset + its own candles (1H bars at 09:30, 10:30 ...)."""
        if getattr(self, "_R", None) is None:
            tod = self.t % 86400
            idx = np.flatnonzero((tod >= 34200) & (tod < 57600))
            t = self.t[idx]
            o, h, l, c = (a[idx] for a in (self.o, self.h, self.l, self.c))
            day, mins = t // 86400, (t % 86400 - 34200) // 60
            tf = {}
            for name, m in TFS.items():
                key = day * 10000 + (0 if name == "D" else mins // m)
                first = np.r_[True, key[1:] != key[:-1]] if len(key) else np.zeros(0, bool)
                starts = np.flatnonzero(first)
                ends = np.r_[starts[1:], len(t)]
                gof = np.cumsum(first) - 1
                lab = day[starts] * 86400 if name == "D" else day[starts] * 86400 + 34200 + (mins[starts] // m) * m * 60
                tf[name] = dict(starts=starts, ends=ends, gof=gof, t=lab.astype(np.int64), o=o[starts],
                                h=np.maximum.reduceat(h, starts) if len(starts) else h[:0],
                                l=np.minimum.reduceat(l, starts) if len(starts) else l[:0], c=c[ends - 1])
            self._R = dict(idx=idx, t=t, o=o, h=h, l=l, c=c, tf=tf)
        return self._R

    def end_idx(self, T):                    # number of 1m bars visible at cursor T (bar open <= T-60)
        return int(np.searchsorted(self.t, T - 60, "right"))

    def bars(self, tf, T, n=1500, since=None, before=None, sess="eth"):
        A = self.tf[tf]
        ie = self.end_idx(T)
        so, sh, sl_, sc = self.o, self.h, self.l, self.c
        if sess == "rth":
            Rt = self.rth()
            A = Rt["tf"][tf]
            ie = int(np.searchsorted(Rt["idx"], ie))         # RTH minutes visible
            so, sh, sl_, sc = Rt["o"], Rt["h"], Rt["l"], Rt["c"]
        if ie == 0:
            return dict(full=True, t=[], o=[], h=[], l=[], c=[])
        g = int(A["gof"][ie - 1])
        full = True
        if before is not None:
            g = int(np.searchsorted(A["t"], before, "left")) - 1
            if g < 0:
                return dict(full=False, older=True, t=[], o=[], h=[], l=[], c=[])
            g0 = max(0, g - n + 1)
            sl = slice(g0, g + 1)
            return dict(full=False, older=True, t=A["t"][sl].tolist(), o=A["o"][sl].tolist(), h=A["h"][sl].tolist(),
                        l=A["l"][sl].tolist(), c=A["c"][sl].tolist())
        g0 = max(0, g - n + 1)
        if since is not None:
            gs = int(np.searchsorted(A["t"], since, "left"))
            if gs <= g and g - gs < 600 and gs < len(A["t"]) and A["t"][gs] == since:
                g0, full = gs, False
        t = A["t"][g0:g + 1].tolist()
        o, h, l, c = (A[k][g0:g].tolist() for k in "ohlc")
        s = int(A["starts"][g])                                   # forming bar built from 1m data up to T
        o.append(float(so[s])); h.append(float(sh[s:ie].max())); l.append(float(sl_[s:ie].min())); c.append(float(sc[ie - 1]))
        return dict(full=full, t=t, o=o, h=h, l=l, c=c)

    def step(self, T, tf, d, sess="eth"):
        if sess == "rth":                       # step from one RTH candle close to the next (overnight is skipped)
            Rt = self.rth()
            A, tt = Rt["tf"][tf], Rt["t"]
            j = int(np.searchsorted(Rt["idx"], self.end_idx(T)))
            if d > 0:
                if j >= len(tt):
                    return T
                return int(tt[A["ends"][A["gof"][j]] - 1] + 60)
            if j <= 1:
                return T
            s0 = int(A["starts"][A["gof"][j - 1]])
            return int(tt[s0 - 1] + 60) if s0 > 0 else T
        A = self.tf[tf]
        ie = self.end_idx(T)
        if d > 0:
            if ie >= self.n:
                return T
            g = A["gof"][ie]
            return int(self.t[A["ends"][g] - 1] + 60)
        if ie <= 1:
            return T
        s = int(A["starts"][A["gof"][ie - 1]])
        if s == 0:
            return T
        return int(self.t[s - 1] + 60)

    def goto(self, T, preset):
        day0 = (T // 86400) * 86400
        cands = []
        for k in range(0, 15):
            for hm in GOTO[preset]:
                hh, mm = map(int, hm.split(":"))
                x = day0 + k * 86400 + hh * 3600 + mm * 60
                if x > T:
                    i = int(np.searchsorted(self.t, x, "left"))
                    if i < self.n and self.t[i] < x + 3600:
                        cands.append(x)
            if cands:
                break
        return min(cands) if cands else T

    def price(self, T):
        ie = self.end_idx(T)
        return float(self.c[max(ie - 1, 0)])

    def levels(self, T):
        """Session reference levels at cursor T."""
        ie = self.end_idx(T)
        if ie < 2:
            return {}
        D = self.tf["D"]
        g = int(D["gof"][ie - 1])
        out = {}
        if g > 0:
            out["PDH"], out["PDL"] = float(D["h"][g - 1]), float(D["l"][g - 1])
        out["Day open (18:00)"] = float(D["o"][g])
        day = int(D["t"][g])                                   # trading date midnight
        for name, a, b in (("Asia", day - 4 * 3600, day), ("London", day + 2 * 3600, day + 5 * 3600)):
            i0, i1 = np.searchsorted(self.t, a), min(np.searchsorted(self.t, b), ie)
            if i1 > i0:
                out[name + " H"], out[name + " L"] = float(self.h[i0:i1].max()), float(self.l[i0:i1].min())
        i = int(np.searchsorted(self.t, day))
        if i < ie and self.t[i] < day + 3600:
            out["Midnight open"] = float(self.o[i])
        i = int(np.searchsorted(self.t, day + 9.5 * 3600))
        if i < ie and self.t[i] < day + 11 * 3600:
            out["NY open 09:30"] = float(self.o[i])
        return out


# ============================================================ context + engine
def session_of(sec):
    m = (sec % 86400) // 60
    if 20 * 60 <= m or m < 0:
        return "Asia"
    if 2 * 60 <= m < 5 * 60:
        return "London KZ"
    if 7 * 60 <= m < 10 * 60:
        return "NY AM KZ"
    if 12 * 60 <= m < 13 * 60 + 30:
        return "NY Lunch"
    if 13 * 60 + 30 <= m < 16 * 60:
        return "NY PM"
    return "Off-KZ"


def fmt_t(sec):
    return pd.Timestamp(int(sec), unit="s").strftime("%Y-%m-%d %H:%M")


class Engine:
    def __init__(self, data: Data, balance, spread=0.0, commission=0.0, point_value=1.0, start_T=None):
        self.d = data
        self.start_balance = self.balance = float(balance)
        self.spread, self.commission, self.pv = float(spread), float(commission), float(point_value)
        self.T = self.head = int(start_T)
        self.orders, self.positions, self.trades, self.events = [], [], [], []
        self.equity = [[self.T, self.balance]]
        self.next_id = 1
        self.drawings = []
        self.ui = {}
        self.lock = threading.RLock()

    # ---------- persistence
    def to_json(self):
        keep = ("start_balance", "balance", "spread", "commission", "pv", "T", "head", "orders", "positions", "trades",
                "events", "equity", "next_id", "drawings", "ui", "csv")
        return {k: getattr(self, k) for k in keep}

    @classmethod
    def from_json(cls, data, js):
        e = cls(data, js["start_balance"], js["spread"], js["commission"], js["pv"], js["T"])
        for k, v in js.items():
            setattr(e, k, v)
        return e

    def save(self):
        try:
            with open(SESSION_FILE, "w") as f:
                json.dump(self.to_json(), f, default=float)
        except Exception as ex:
            print("autosave failed:", ex)

    # ---------- helpers
    def bid(self):
        return self.d.price(self.head)

    def log(self, kind, text, t=None):
        self.events.append(dict(t=int(t or self.head), kind=kind, text=text))

    def units_for(self, risk_pct, entry, sl):
        dist = abs(entry - sl)
        if not dist:
            raise ValueError("Stop loss equals entry")
        return round(self.balance * risk_pct / 100 / (dist * self.pv), 2)

    def context(self, i, side, entry, sl):
        d = self.d
        t = int(d.t[i])
        D, H, F = d.tf["D"], d.tf["1H"], d.tf["5m"]
        g = int(D["gof"][i]); day = int(D["t"][g])
        ctx = dict(session=session_of(t), weekday=pd.Timestamp(t, unit="s").day_name()[:3], hour=int((t % 86400) // 3600))
        m = (t % 86400) // 60
        ctx["silver_bullet"] = "yes" if (180 <= m < 240 or 600 <= m < 660 or 840 <= m < 900) else "no"
        lv = d.levels(t + 60)
        if "Midnight open" in lv:
            above = entry > lv["Midnight open"]
            ctx["vs_midnight_open"] = "above" if above else "below"
            ctx["po3_aligned"] = "yes" if (side == 1 and not above) or (side == -1 and above) else "no"
        else:
            ctx["vs_midnight_open"] = ctx["po3_aligned"] = "n/a"
        if "PDH" in lv:
            rng = lv["PDH"] - lv["PDL"]
            pos = (entry - lv["PDL"]) / rng if rng else 0.5
            ctx["pd_range_zone"] = "above PDH" if pos > 1 else "below PDL" if pos < 0 else "premium" if pos > 0.5 else "discount"
            ctx["zone_aligned"] = "yes" if (side == 1 and pos <= 0.5) or (side == -1 and pos >= 0.5) else "no"
        # liquidity taken earlier in the trading day (sweep before entry)
        i0 = int(D["starts"][g])
        hi_today = d.h[i0:i + 1].max(); lo_today = d.l[i0:i + 1].min()
        if side == 1:
            taken = [k for k in ("PDL", "Asia L", "London L") if k in lv and lo_today < lv[k]]
        else:
            taken = [k for k in ("PDH", "Asia H", "London H") if k in lv and hi_today > lv[k]]
        ctx["liquidity_swept"] = ", ".join(taken) if taken else "none"
        ctx["sweep_before_entry"] = "yes" if taken else "no"
        # HTF context
        if g > 0:
            pd_bull = D["c"][g - 1] > D["o"][g - 1]
            ctx["prev_day_candle"] = "bull" if pd_bull else "bear"
            ctx["daily_aligned"] = "yes" if pd_bull == (side == 1) else "no"
        gh = int(H["gof"][i]) - 1
        if gh > 5:
            ema, slope = H["ema50"][gh], H["ema50"][gh] - H["ema50"][gh - 5]
            trend = "up" if H["c"][gh] > ema and slope > 0 else "down" if H["c"][gh] < ema and slope < 0 else "range"
            ctx["h1_trend"] = trend
            ctx["h1_aligned"] = "yes" if (trend == "up" and side == 1) or (trend == "down" and side == -1) else "no"
        gf = int(F["gof"][i]) - 1
        if gf >= 0 and sl is not None:
            atr = F["atr"][gf]
            ctx["atr5m"] = round(float(atr), 2)
            ctx["risk_atr"] = round(abs(entry - sl) / atr, 2) if atr else None
        # sequence features
        today = [x for x in self.trades if x["entry_time"] >= day - SHIFT] + [p for p in self.positions if p["entry_time"] >= day - SHIFT]
        ctx["trade_of_day"] = len(today) + 1
        ctx["after"] = ("win" if self.trades[-1]["pnl"] > 0 else "loss") if self.trades else "first"
        return ctx

    # ---------- orders
    def place(self, o):
        with self.lock:
            if self.T < self.head:
                raise ValueError("You are reviewing the past – press ⏭ Live before trading.")
            side = 1 if o["side"] == "buy" else -1
            typ = o.get("type", "market")
            px_now = self.bid() + (self.spread if side == 1 else 0)
            entry = px_now if typ == "market" else float(o["price"])
            sl = float(o["sl"]) if o.get("sl") not in (None, "") else None
            tp = float(o["tp"]) if o.get("tp") not in (None, "") else None
            if sl is not None and (sl - entry) * side >= 0:
                raise ValueError("Stop loss is on the wrong side of entry")
            if tp is not None and (tp - entry) * side <= 0:
                raise ValueError("Take profit is on the wrong side of entry")
            if o.get("risk_pct") not in (None, "", 0, "0"):
                if sl is None:
                    raise ValueError("Risk % sizing needs a stop loss")
                units = self.units_for(float(o["risk_pct"]), entry, sl)
            else:
                units = float(o.get("units") or 1)
            if units <= 0:
                raise ValueError("Size must be > 0")
            if typ == "limit" and (entry - px_now) * side > 0:
                raise ValueError("Limit price must be below market for buys / above for sells (use Stop)")
            if typ == "stop" and (entry - px_now) * side < 0:
                raise ValueError("Stop price must be above market for buys / below for sells (use Limit)")
            od = dict(id=self.next_id, side=side, type=typ, price=entry, units=units, sl=sl, tp=tp,
                      tag=o.get("tag", ""), confluences=o.get("confluences", []), notes=o.get("notes", ""),
                      placed=self.head, source=o.get("source", "ticket"))
            self.next_id += 1
            if typ == "market":
                self._open(od, self.d.end_idx(self.head) - 1, entry, self.head)
            else:
                self.orders.append(od)
                self.log("order", f"#{od['id']} {o['side'].upper()} {typ.upper()} {units:g} @ {entry:.2f}")
            self.save()
            return od["id"]

    def _open(self, od, i, fill, t):
        p = dict(od)
        p.update(entry=fill, entry_time=int(t), sl0=p["sl"], tp0=p["tp"], units0=p["units"], realized=0.0, mfe=0.0, mae=0.0,
                 partials=0, exits=[], fill_bar=int(i))
        p["risk_pts"] = abs(fill - p["sl"]) if p["sl"] is not None else None
        p["risk_usd"] = p["risk_pts"] * p["units0"] * self.pv if p["risk_pts"] else None
        p["planned_rr"] = round(abs(p["tp"] - fill) / p["risk_pts"], 2) if p["tp"] is not None and p["risk_pts"] else None
        p["context"] = self.context(max(i, 0), p["side"], fill, p["sl"])
        self.balance -= self.commission * p["units"]
        p["realized"] -= self.commission * p["units"]
        self.positions.append(p)
        self.log("fill", f"#{p['id']} {'BUY' if p['side'] == 1 else 'SELL'} {p['units']:g} filled @ {fill:.2f}", t)

    def _exit(self, p, units, px, t, reason):
        units = min(units, p["units"])
        pnl = (px - p["entry"]) * p["side"] * units * self.pv - self.commission * units
        p["units"] -= units
        p["realized"] += pnl
        p["exits"].append(dict(t=int(t), px=px, units=units, reason=reason))
        self.balance += pnl
        self.log("exit", f"#{p['id']} {reason} {units:g} @ {px:.2f}  P&L {pnl:+,.2f}", t)
        if p["units"] <= 1e-9:
            self.positions.remove(p)
            self._record(p, t, reason)
        else:
            p["partials"] += 1

    def _record(self, p, t, reason):
        ex_units = sum(e["units"] for e in p["exits"])
        avg_exit = sum(e["px"] * e["units"] for e in p["exits"]) / ex_units
        R = p["realized"] / p["risk_usd"] if p["risk_usd"] else None
        rp = p["risk_pts"]
        tr = dict(id=p["id"], side="long" if p["side"] == 1 else "short", type=p["type"], source=p["source"], units=p["units0"],
                  entry_time=p["entry_time"], exit_time=int(t), entry=p["entry"], exit=round(avg_exit, 5),
                  sl_initial=p["sl0"], tp_initial=p["tp0"], sl_final=p["sl"], tp_final=p["tp"],
                  risk_pts=round(rp, 4) if rp else None, risk_usd=round(p["risk_usd"], 2) if p["risk_usd"] else None,
                  planned_rr=p["planned_rr"], pnl=round(p["realized"], 2), r=round(R, 3) if R is not None else None,
                  mfe_pts=round(p["mfe"], 4), mae_pts=round(p["mae"], 4),
                  mfe_r=round(p["mfe"] / rp, 2) if rp else None, mae_r=round(p["mae"] / rp, 2) if rp else None,
                  duration_min=int((t - p["entry_time"]) // 60), exit_reason=reason, partials=p["partials"],
                  tag=p["tag"], confluences="|".join(p["confluences"]), n_confluences=len(p["confluences"]), notes=p["notes"],
                  grade=p.get("grade", ""), followed_plan=p.get("followed_plan", ""), emotion=p.get("emotion", ""),
                  balance_after=round(self.balance, 2))
        tr.update(p["context"])
        self.trades.append(tr)
        self.equity.append([int(t), round(self.balance, 2)])

    def journal(self, tid, notes=None, grade=None, followed_plan=None, emotion=None):
        """Journal entry for an open position or a closed trade: free-text notes, a grade, plan followed, emotion."""
        with self.lock:
            hit = [x for x in self.positions + self.trades + self.orders if x["id"] == tid]
            if not hit:
                raise ValueError(f"Trade #{tid} not found")
            for x in hit:
                for k, v in (("notes", notes), ("grade", grade), ("followed_plan", followed_plan), ("emotion", emotion)):
                    if v is not None:
                        x[k] = str(v)[:4000]
            self.log("journal", f"#{tid} journal updated", self.T)
            self.save()

    def modify(self, pid, sl=None, tp=None, price=None):
        with self.lock:
            for p in self.positions:
                if p["id"] == pid:
                    if sl is not None:
                        if (float(sl) - self.bid()) * p["side"] >= 0:
                            raise ValueError("Stop would be through current price")
                        p["sl"] = float(sl)
                    if tp is not None:
                        p["tp"] = float(tp) if tp != "" else None
                    self.log("modify", f"#{pid} SL {p['sl']} TP {p['tp']}")
                    self.save()
                    return
            for o in self.orders:
                if o["id"] == pid:
                    if sl is not None: o["sl"] = float(sl)
                    if tp is not None: o["tp"] = float(tp) if tp != "" else None
                    if price is not None: o["price"] = float(price)
                    self.save()
                    return
            raise ValueError("Not found")

    def jump(self, newT):
        """Random-date jump: close what's open at the current price, cancel orders, and continue trading from newT."""
        with self.lock:
            self.T = self.head = max(self.T, self.head)
            for p in list(self.positions):
                px = self.bid() + (self.spread if p["side"] == -1 else 0)
                self._exit(p, p["units"], px, self.head, "Random jump")
            if self.orders:
                self.orders = []
                self.log("cancel", "all orders cancelled (random jump)")
            self.T = self.head = int(newT)
            self.log("jump", f"Jumped to {pd.Timestamp(int(newT), unit='s'):%a %Y-%m-%d %H:%M} ET", newT)
            self.save()

    def close(self, pid, frac=1.0):
        with self.lock:
            if self.T < self.head:
                raise ValueError("Return to live (⏭) first.")
            for p in list(self.positions):
                if pid in (None, p["id"]):
                    px = self.bid() + (self.spread if p["side"] == -1 else 0)
                    self._exit(p, p["units"] * frac if frac < 1 else p["units"], px, self.head, "Manual" if frac >= 1 else "Partial")
            self.save()

    def cancel(self, oid):
        with self.lock:
            self.orders = [o for o in self.orders if oid not in (None, o["id"])]
            self.log("cancel", f"order #{oid} cancelled" if oid else "all orders cancelled")
            self.save()

    def breakeven(self, pid):
        for p in self.positions:
            if p["id"] == pid:
                if (p["entry"] - self.bid()) * p["side"] >= 0:
                    raise ValueError("Price is not beyond entry yet")
                p["sl"] = p["entry"]
                self.log("modify", f"#{pid} stop to breakeven")
        self.save()

    # ---------- time
    def advance(self, newT):
        with self.lock:
            newT = int(min(newT, self.d.t[-1] + 60))
            if newT > self.head:
                self._run(self.d.end_idx(self.head), self.d.end_idx(newT))
                self.head = newT
            self.T = newT

    def _run(self, i0, i1):
        if not self.orders and not self.positions:
            return
        d, sp = self.d, self.spread
        for i in range(i0, i1):
            if not self.orders and not self.positions:
                return
            o, h, l, c, t = d.o[i], d.h[i], d.l[i], d.c[i], int(d.t[i]) + 60
            filled_now = set()
            for od in list(self.orders):
                s, px = od["side"], od["price"]
                ask_o, ask_h, ask_l = o + sp, h + sp, l + sp
                hit = fill = None
                if od["type"] == "limit":
                    if s == 1 and ask_l <= px: hit, fill = True, min(px, ask_o)
                    if s == -1 and h >= px: hit, fill = True, max(px, o)
                else:
                    if s == 1 and ask_h >= px: hit, fill = True, max(px, ask_o)
                    if s == -1 and l <= px: hit, fill = True, min(px, o)
                if hit:
                    self.orders.remove(od)
                    self._open(od, i, float(fill), int(d.t[i]))
                    filled_now.add(od["id"])
            for p in list(self.positions):
                s = p["side"]
                fav = (h - p["entry"]) if s == 1 else (p["entry"] - (l + sp))
                adv = (p["entry"] - l) if s == 1 else ((h + sp) - p["entry"])
                p["mfe"], p["mae"] = max(p["mfe"], fav), max(p["mae"], adv)
                lo, hi, op = (l, h, o) if s == 1 else (l + sp, h + sp, o + sp)
                if p["sl"] is not None and ((s == 1 and lo <= p["sl"]) or (s == -1 and hi >= p["sl"])):
                    px = min(p["sl"], op) if s == 1 else max(p["sl"], op)
                    reason = "BE" if abs(p["sl"] - p["entry"]) < 1e-9 else ("SL" if p["sl"] == p["sl0"] else "Trail SL")
                    self._exit(p, p["units"], float(px), t, reason)
                    continue
                if p["id"] in filled_now:
                    continue
                if p["tp"] is not None and ((s == 1 and hi >= p["tp"]) or (s == -1 and lo <= p["tp"])):
                    px = max(p["tp"], op) if s == 1 else min(p["tp"], op)
                    self._exit(p, p["units"], float(px), t, "TP")

    def state(self):
        bid = self.bid()
        pos = []
        unreal = 0.0
        for p in self.positions:
            px = bid if p["side"] == 1 else bid + self.spread
            u = (px - p["entry"]) * p["side"] * p["units"] * self.pv
            unreal += u
            pos.append(dict(id=p["id"], side="long" if p["side"] == 1 else "short", units=p["units"], entry=p["entry"],
                            entry_time=p["entry_time"], sl=p["sl"], tp=p["tp"], upnl=round(u, 2),
                            r=round(u / p["risk_usd"], 2) if p["risk_usd"] else None, tag=p["tag"],
                            notes=p.get("notes", ""), grade=p.get("grade", ""), followed_plan=p.get("followed_plan", ""), emotion=p.get("emotion", "")))
        closed = self.trades
        wins = sum(1 for x in closed if x["pnl"] > 0)
        return dict(T=self.T, head=self.head, live=self.T >= self.head, balance=round(self.balance, 2),
                    equity=round(self.balance + unreal, 2), upnl=round(unreal, 2), start_balance=self.start_balance,
                    realized=round(self.balance - self.start_balance, 2), bid=bid, ask=bid + self.spread,
                    positions=pos, orders=[dict(id=o["id"], side="buy" if o["side"] == 1 else "sell", type=o["type"], price=o["price"],
                                                units=o["units"], sl=o["sl"], tp=o["tp"], tag=o["tag"]) for o in self.orders],
                    trades=closed[-300:], n_trades=len(closed), win_rate=round(wins / len(closed), 3) if closed else None,
                    events=self.events[-60:], levels=self.d.levels(self.T), spread=self.spread, pv=self.pv)


# ============================================================ insight (trade probability)
def _sig(x):
    return 1 / (1 + math.exp(-x))


def _logit(p):
    p = min(max(p, 1e-3), 1 - 1e-3)
    return math.log(p / (1 - p))


def _expiry(t, mode):
    day = (t // 86400) * 86400
    if mode == "session":                      # flat by 16:00 ET (next one if after 16:00)
        x = day + 16 * 3600
        return x if t < x else x + 86400
    if mode == "day":                          # end of the trading day (18:00 ET)
        x = day + 18 * 3600
        return x if t < x else x + 86400
    return t + 3 * 86400                       # "3d"


def _midnight_opens(d):
    if getattr(d, "_mo", None) is None:
        D = d.tf["D"]
        mo = np.full(len(D["t"]), np.nan)
        for g, day in enumerate(D["t"]):
            i = int(np.searchsorted(d.t, day))
            if i < d.n and d.t[i] < day + 3600:
                mo[g] = d.o[i]
        d._mo = mo
    return d._mo


def _features(d, i, side, entry):
    """Context features at 1m index i (uses only data up to i)."""
    D, H = d.tf["D"], d.tf["1H"]
    f = {}
    gh = int(H["gof"][i]) - 1
    if gh > 5:
        ema, slope = H["ema50"][gh], H["ema50"][gh] - H["ema50"][gh - 5]
        tr = 1 if H["c"][gh] > ema and slope > 0 else -1 if H["c"][gh] < ema and slope < 0 else 0
        f["h1_trend"] = tr == side
    g = int(D["gof"][i])
    if g > 0:
        mid = (D["h"][g - 1] + D["l"][g - 1]) / 2
        f["discount_premium"] = entry < mid if side == 1 else entry > mid
        f["prev_day_candle"] = (D["c"][g - 1] > D["o"][g - 1]) == (side == 1)
    mo = _midnight_opens(d)[g]
    if not np.isnan(mo) and d.t[i] >= D["t"][g]:
        f["po3_midnight"] = entry < mo if side == 1 else entry > mo
    return f


def _fvgs(d, tf, ie, n=150):
    """Unmitigated FVGs on tf using complete bars before 1m index ie."""
    A = d.tf[tf]
    g1 = int(A["gof"][ie - 1])                  # forming bar excluded
    g0 = max(0, g1 - n)
    h, l = A["h"][g0:g1], A["l"][g0:g1]
    out = []
    for k in range(2, len(h)):
        if h[k - 2] < l[k]:                      # bullish gap
            bot, top = h[k - 2], l[k]
            if len(l[k + 1:]) == 0 or l[k + 1:].min() > bot:
                out.append(dict(tf=tf, dir=1, bottom=float(bot), top=float(top)))
        if l[k - 2] > h[k]:                      # bearish gap
            bot, top = h[k], l[k - 2]
            if len(h[k + 1:]) == 0 or h[k + 1:].max() < top:
                out.append(dict(tf=tf, dir=-1, bottom=float(bot), top=float(top)))
    return out


def _cached(d, key, fn):
    c = d.__dict__.setdefault("_pda_cache", {})
    if key not in c:
        if len(c) > 20000:
            c.clear()
        c[key] = fn()
    return c[key]


def _obs(d, tf, ie, n=150):
    """Order blocks and breakers on tf from complete bars before 1m index ie.
    Bullish OB = last down-close candle before an up-displacement that closes above it and leaves a FVG.
    An OB later closed through becomes a breaker for the other side."""
    A = d.tf[tf]
    g1 = int(A["gof"][ie - 1])

    def build():
        g0 = max(0, g1 - n)
        o, h, l, c, atr = (A[k][g0:g1] for k in ("o", "h", "l", "c", "atr"))
        m = len(c)
        out = []
        for k in range(1, m - 3):
            for s in (1, -1):
                if (c[k] - o[k]) * s >= 0:                       # need the opposite-colour candle
                    continue
                nxt = slice(k + 1, k + 4)
                ext = c[nxt].max() > h[k] if s == 1 else c[nxt].min() < l[k]
                disp = (((c[nxt] - o[nxt]) * s) >= 1.0 * atr[nxt]).any()
                gap = (l[k + 2] > h[k] or l[k + 3] > h[k + 1]) if s == 1 else (h[k + 2] < l[k] or h[k + 3] < l[k + 1])
                if not (ext and disp and gap):
                    continue
                later_c, later_l, later_h = c[k + 4:], l[k + 4:], h[k + 4:]
                brk = (later_c < l[k]) if s == 1 else (later_c > h[k])
                if brk.any():                                    # failed OB -> breaker in the other direction
                    b = int(brk.argmax())
                    after = later_c[b + 1:]
                    held = not ((after > h[k]).any() if s == 1 else (after < l[k]).any())   # not reclaimed since
                    if held and k >= m - 60:
                        out.append(dict(tf=tf, dir=-s, kind="Breaker", bottom=float(l[k]), top=float(h[k]), fresh=False))
                else:
                    touched = (later_l[:-1] <= h[k]).any() if s == 1 else (later_h[:-1] >= l[k]).any()
                    out.append(dict(tf=tf, dir=s, kind="OB", bottom=float(l[k]), top=float(h[k]), fresh=not touched))
        return out
    return _cached(d, ("obs", tf, g1, n), build)


def _ifvgs(d, tf, ie, n=150):
    """Inverse FVGs: gaps that price later closed through; they now act as support/resistance for the other side."""
    A = d.tf[tf]
    g1 = int(A["gof"][ie - 1])

    def build():
        g0 = max(0, g1 - n)
        h, l, c = A["h"][g0:g1], A["l"][g0:g1], A["c"][g0:g1]
        out = []
        for k in range(max(2, len(h) - 60), len(h)):            # recent gaps only
            if h[k - 2] < l[k]:
                inv = c[k + 1:] < h[k - 2]                      # bullish gap closed through -> bearish IFVG
                if inv.any() and not (c[k + 1 + int(inv.argmax()) + 1:] > l[k]).any():
                    out.append(dict(tf=tf, dir=-1, bottom=float(h[k - 2]), top=float(l[k])))
            if l[k - 2] > h[k]:
                inv = c[k + 1:] > l[k - 2]
                if inv.any() and not (c[k + 1 + int(inv.argmax()) + 1:] < h[k]).any():
                    out.append(dict(tf=tf, dir=1, bottom=float(h[k]), top=float(l[k - 2])))
        return out
    return _cached(d, ("ifvg", tf, g1, n), build)


def _tpo_value_area(d, i0, i1, pct=0.7):
    c = d.c[i0:i1]
    if len(c) < 30:
        return None
    lo, hi = c.min(), c.max()
    bins = max(20, min(120, int((hi - lo) / max(np.median(np.abs(np.diff(c))), 1e-9) / 2) or 20))
    cnt, edges = np.histogram(c, bins=bins, range=(lo, hi + 1e-9))
    poc = int(cnt.argmax())
    a = b = poc
    tot = cnt[poc]
    while tot < pct * cnt.sum():
        left = cnt[a - 1] if a > 0 else -1
        right = cnt[b + 1] if b < len(cnt) - 1 else -1
        if right >= left:
            b += 1; tot += cnt[b]
        else:
            a -= 1; tot += cnt[a]
    mid = (edges[:-1] + edges[1:]) / 2
    return dict(poc=float(mid[poc]), vah=float(edges[b + 1]), val=float(edges[a]))


_HCACHE = {}


def _h1_trend(d):
    if getattr(d, "_h1tr", None) is None:
        H = d.tf["1H"]
        ema = H["ema50"]
        slope = ema - np.r_[np.full(5, np.nan), ema[:-5]]
        d._h1tr = np.where((H["c"] > ema) & (slope > 0), 1, np.where((H["c"] < ema) & (slope < 0), -1, 0))
    return d._h1tr


def _hist_matrix(d, T, ie, side, expire, lookback, window, step, etf):
    """Past analogues of 'enter now': same time of day (± window), same direction. Only bars before the cursor are used.
    Returns favourable / adverse excursion per bar in ATR units, so any stop/target can be tested quickly."""
    key = (int(T), side, expire, lookback, window, step, etf, d.n)
    if key in _HCACHE:
        return _HCACHE[key]
    F, D = d.tf[etf], d.tf["D"]
    if expire == "3d":
        step = max(step, 900)                                                # long horizon: thinner sample
    days = np.arange(1, int(lookback * 1.45) + 1)
    offs = np.arange(-window * 60, window * 60 + 1, step)
    st = (T - days[:, None] * 86400 + offs[None, :]).ravel()
    s = np.searchsorted(d.t, st)
    ok = (s < ie) & (s >= 300)
    s, st = s[ok], st[ok]
    ok = d.t[s] - st < 300
    s = np.unique(s[ok])
    ts = d.t[s]
    day = (ts // 86400) * 86400
    if expire == "session":
        x = day + 16 * 3600; ex = np.where(ts < x, x, x + 86400)
    elif expire == "day":
        x = day + 18 * 3600; ex = np.where(ts < x, x, x + 86400)
    else:
        ex = ts + 3 * 86400
    e = np.searchsorted(d.t, ex)
    a = F["atr"][np.maximum(F["gof"][s] - 1, 0)]
    ok = (e <= ie) & (e > s) & (a > 0)                                       # outcome must be known before the cursor
    s, e, a = s[ok], e[ok], a[ok]
    if len(s) == 0:
        return None
    en = d.o[s]
    L = int(min((e - s).max(), 4500))
    fav = np.full((len(s), L), -np.inf, np.float32)
    adv = np.full((len(s), L), -np.inf, np.float32)
    ar = np.arange(L)
    for c0 in range(0, len(s), 400):                                         # chunked to keep memory low
        sl_ = slice(c0, c0 + 400)
        idx = np.minimum(s[sl_, None] + ar[None, :], d.n - 1)
        live = ar[None, :] < (e[sl_] - s[sl_])[:, None]
        up = (d.h[idx] - en[sl_, None]) / a[sl_, None]
        dn = (en[sl_, None] - d.l[idx]) / a[sl_, None]
        fv, av = (up, dn) if side == 1 else (dn, up)
        fav[sl_] = np.where(live, fv, -np.inf); adv[sl_] = np.where(live, av, -np.inf)
    close_atr = (d.c[e - 1] - en) * side / a
    # context features (1 = aligned, 0 = not, -1 = unknown)
    f = {}
    gh = d.tf["1H"]["gof"][s] - 1
    tr = _h1_trend(d)
    f["h1_trend"] = np.where(gh > 5, (tr[np.maximum(gh, 0)] == side).astype(int), -1)
    g = D["gof"][s]
    gp = np.maximum(g - 1, 0)
    mid = (D["h"][gp] + D["l"][gp]) / 2
    f["discount_premium"] = np.where(g > 0, ((en < mid) if side == 1 else (en > mid)).astype(int), -1)
    f["prev_day_candle"] = np.where(g > 0, ((D["c"][gp] > D["o"][gp]) == (side == 1)).astype(int), -1)
    mo = _midnight_opens(d)[g]
    has = ~np.isnan(mo) & (d.t[s] >= D["t"][g])
    f["po3_midnight"] = np.where(has, ((en < mo) if side == 1 else (en > mo)).astype(int), -1)
    out = dict(s=s, fav=fav, adv=adv, close_atr=close_atr, f=f)
    if len(_HCACHE) >= 4:
        _HCACHE.clear()
    _HCACHE[key] = out
    return out


def insight(d, T, side, entry, sl, tp, expire="session", lookback=250, window=60, trades=None, step=300, etf="5m"):
    ie = d.end_idx(T)
    if ie < 3000:
        raise ValueError("Not enough history before this time.")
    side = 1 if side in ("long", "buy", 1) else -1
    price = float(d.c[ie - 1])
    entry = float(entry) if entry not in (None, "") else price
    sl, tp = float(sl), float(tp)
    if (sl - entry) * side >= 0:
        raise ValueError("Stop loss is on the wrong side of entry")
    if (tp - entry) * side <= 0:
        raise ValueError("Take profit is on the wrong side of entry")
    sl_d, tp_d = abs(entry - sl), abs(tp - entry)
    rr = tp_d / sl_d
    etf = etf if etf in TFS and etf != "D" else "5m"
    F = d.tf[etf]
    atr_now = float(F["atr"][int(F["gof"][ie - 1]) - 1])
    sl_k, tp_k = sl_d / atr_now, tp_d / atr_now

    # ---------- 1. historical analogues: same direction, same time of day, same stop/target in ATR units
    cur = _features(d, ie - 1, side, entry)
    Hm = _hist_matrix(d, T, ie, side, expire, lookback, window, step, etf)
    if Hm is None or len(Hm["s"]) < 30:
        raise ValueError("Not enough comparable history – move later in the data or reduce the look-back.")
    big = 10 ** 9
    hit_sl, hit_tp = Hm["adv"] >= sl_k, Hm["fav"] >= tp_k
    i_sl = np.where(hit_sl.any(1), hit_sl.argmax(1), big)
    i_tp = np.where(hit_tp.any(1), hit_tp.argmax(1), big)
    res = np.where(i_tp < i_sl, 1, np.where(i_sl < big, -1, 0))          # 1 = TP first, -1 = SL first, 0 = neither by expiry
    Rv = np.where(res == 1, tp_k / sl_k, np.where(res == -1, -1.0, Hm["close_atr"] / sl_k))

    def summ(m):
        n = int(m.sum())
        if not n:
            return None
        r_ = res[m]
        return dict(n=n, p_tp=float((r_ == 1).mean()), p_sl=float((r_ == -1).mean()), p_open=float((r_ == 0).mean()), avg_r=float(Rv[m].mean()))
    allm = np.ones(len(res), bool)
    base = summ(allm)
    keys = [k for k in ("h1_trend", "discount_premium", "po3_midnight", "prev_day_candle") if k in cur]
    match_keys = list(keys)

    def mask_for(ks):
        m = allm.copy()
        for k in ks:
            m &= Hm["f"][k] == int(cur[k])
        return m
    m = mask_for(match_keys)
    while m.sum() < 30 and match_keys:
        match_keys.pop()                         # relax the least important feature
        m = mask_for(match_keys)
    simS = summ(m) or base
    prior = 25
    p_hist = (simS["p_tp"] * simS["n"] + base["p_tp"] * prior) / (simS["n"] + prior)

    # ---------- 2. ICT / SMC / AMT checklist at the cursor (only data up to now)
    lv = d.levels(T)
    D = d.tf["D"]
    g = int(D["gof"][ie - 1])
    i_day = int(D["starts"][g])
    hi_today, lo_today = float(d.h[i_day:ie].max()), float(d.l[i_day:ie].min())
    chk = []

    grp = ["Higher-timeframe context"]

    def add(name, status, detail, w=0.0, in_hist=False):
        chk.append(dict(name=name, status=status, detail=detail, weight=round(w, 2), in_hist=in_hist, group=grp[0]))

    names = {"h1_trend": "1H trend (EMA50) aligned", "discount_premium": "Prior-day range: buying discount / selling premium",
             "po3_midnight": "Power of Three: long below / short above midnight open", "prev_day_candle": "Prior daily candle in trade direction"}
    for k in ("h1_trend", "discount_premium", "po3_midnight", "prev_day_candle"):
        if k in cur:
            add(names[k], "pass" if cur[k] else "fail", "used to pick the historical matches" if k in match_keys else "not enough matches – shown only", 0, True)
        else:
            add(names[k], "na", "not available yet at this time of day", 0, True)
    # ---- shared bar arrays on the entry timeframe (complete bars only)
    tfm = TFS[etf]
    gf = int(F["gof"][ie - 1])
    n0 = max(0, gf - 80)
    o5, h5, l5, c5, a5 = (F[k][n0:gf] for k in ("o", "h", "l", "c", "atr"))
    m5 = len(c5)
    tol = 0.25 * atr_now

    def pivots(arr, hi_side):
        return [p for p in range(2, len(arr) - 2) if (arr[p] == arr[p - 2:p + 3].max() if hi_side else arr[p] == arr[p - 2:p + 3].min())]
    ph, pl = pivots(h5, True), pivots(l5, False)
    sname = "SSL" if side == 1 else "BSL"

    # ================= HIGHER-TIMEFRAME CONTEXT
    grp[0] = "Higher-timeframe context"
    htf = []
    for tf_ in ("4H", "D"):
        htf += [x for x in _fvgs(d, tf_, ie) if x["dir"] == side and x["bottom"] - tol <= entry <= x["top"] + tol]
        htf += [x for x in _obs(d, tf_, ie, 120) if x["dir"] == side and x["bottom"] - tol <= entry <= x["top"] + tol]
    add("Entry inside a 4H / Daily PD array", "pass" if htf else "info",
        ", ".join(f"{x['tf']} {x.get('kind', 'FVG')} {fp_(x['bottom'], d)}–{fp_(x['top'], d)}" for x in htf[:3]) if htf else "no 4H/Daily FVG or order block at the entry",
        0.2 if htf else 0)
    H = d.tf["1H"]
    gh = int(H["gof"][ie - 1])
    rh, rl = float(H["h"][max(0, gh - 48):gh].max()), float(H["l"][max(0, gh - 48):gh].min())
    pos = (entry - rl) / (rh - rl) if rh > rl else 0.5
    good = pos <= 0.5 if side == 1 else pos >= 0.5
    add("1H dealing range: " + ("discount" if pos < 0.5 else "premium") + f" ({pos:.0%})", "pass" if good else "fail",
        f"48-bar range {fp_(rl, d)}–{fp_(rh, d)}", 0.15 if good else -0.15)

    # ================= LIQUIDITY
    grp[0] = "Liquidity"
    pools_side = [(k, lv[k]) for k in (("PDL", "Asia L", "London L") if side == 1 else ("PDH", "Asia H", "London H")) if k in lv]
    W = max(3, min(18, int(90 / tfm)))                         # about the last 90 minutes of entry-TF candles
    ext_piv = [p for p in (pl if side == 1 else ph) if p < m5 - W and p >= 20 and
               (l5[p] <= l5[p - 20:p].min() if side == 1 else h5[p] >= h5[p - 20:p].max())]   # external swings only
    swing_pools = [(f"{etf} swing {'low' if side == 1 else 'high'}", float(l5[p] if side == 1 else h5[p])) for p in ext_piv]
    fresh = None
    for j in range(m5 - 1, max(m5 - W - 1, 0), -1):
        for k_, v_ in pools_side + swing_pools[-4:]:
            if side == 1:
                hit = l5[j] < v_ < c5[j] and (c5[j + 1:] > v_).all()
            else:
                hit = h5[j] > v_ > c5[j] and (c5[j + 1:] < v_).all()
            if hit:
                fresh = (k_, v_, (m5 - j) * tfm)
                break
        if fresh:
            break
    add(f"Fresh {sname} sweep & reclaim", "pass" if fresh else "fail",
        f"{fresh[0]} {fp_(fresh[1], d)} raided and reclaimed {fresh[2]} min ago" if fresh else f"no {etf} candle swept a pool and closed back inside in the last ~{W * tfm} min",
        0.3 if fresh else -0.05)
    if side == 1:
        taken = [k for k in ("PDL", "Asia L", "London L") if k in lv and lo_today < lv[k]]
    else:
        taken = [k for k in ("PDH", "Asia H", "London H") if k in lv and hi_today > lv[k]]
    add(f"Opposing liquidity taken earlier today ({sname})", "pass" if taken else "fail",
        ", ".join(taken) + " taken" if taken else "no session low raided yet – you may be early" if side == 1 else "no session high raided yet – you may be early",
        0.1 if taken else -0.1)

    def eq_pools(hi_side):
        arr = h5 if hi_side else l5
        piv = ph if hi_side else pl
        out = []
        for a_ in range(len(piv)):
            for b_ in range(a_ + 1, len(piv)):
                if abs(arr[piv[a_]] - arr[piv[b_]]) <= 0.1 * atr_now:
                    lvl_ = max(arr[piv[a_]], arr[piv[b_]]) if hi_side else min(arr[piv[a_]], arr[piv[b_]])
                    after = arr[piv[b_] + 1:]
                    if (hi_side and (len(after) == 0 or after.max() < lvl_)) or (not hi_side and (len(after) == 0 or after.min() > lvl_)):
                        out.append((f"{etf} equal " + ("highs" if hi_side else "lows"), float(lvl_)))
        return list({round(v, 2): (k, v) for k, v in out}.values())     # one entry per price level
    lows = [(k, v) for k, v in lv.items() if k in ("PDL", "Asia L", "London L") and lo_today > v] + eq_pools(False)
    highs = [(k, v) for k, v in lv.items() if k in ("PDH", "Asia H", "London H") and hi_today < v] + eq_pools(True)
    stop_pools, tgt_pools = (lows, highs) if side == 1 else (highs, lows)

    # ================= ENTRY PD ARRAY
    grp[0] = "Entry PD array"
    fv = []
    for tf_ in dict.fromkeys((etf, "5m", "15m", "1H")):
        fv += _cached(d, ("fvg", tf_, int(d.tf[tf_]["gof"][ie - 1])), lambda tf_=tf_: _fvgs(d, tf_, ie))
    in_fvg = [x for x in fv if x["dir"] == side and x["bottom"] - tol <= entry <= x["top"] + tol]
    add("Entry at an unmitigated FVG", "pass" if in_fvg else "fail",
        ", ".join(f"{x['tf']} FVG {fp_(x['bottom'], d)}–{fp_(x['top'], d)} (CE {fp_((x['bottom'] + x['top']) / 2, d)})" for x in in_fvg[:3]) if in_fvg else "entry is not at a fair value gap",
        0.15 if in_fvg else -0.05)
    obl = []
    for tf_ in dict.fromkeys((etf, "5m", "15m", "1H")):
        obl += _obs(d, tf_, ie)
    in_ob = [x for x in obl if x["dir"] == side and x["kind"] == "OB" and x["bottom"] - tol <= entry <= x["top"] + tol]
    fresh_ob = [x for x in in_ob if x["fresh"]]
    add(f"Entry at a {'bullish' if side == 1 else 'bearish'} order block", "pass" if in_ob else "fail",
        ", ".join(f"{x['tf']} OB {fp_(x['bottom'], d)}–{fp_(x['top'], d)}{' (first touch)' if x['fresh'] else ''}" for x in in_ob[:3]) if in_ob else "entry is not at an order block",
        (0.25 if fresh_ob else 0.15) if in_ob else -0.05)
    in_br = [x for x in obl if x["dir"] == side and x["kind"] == "Breaker" and x["bottom"] <= entry <= x["top"]]
    add("Entry at a breaker block", "pass" if in_br else "info",
        ", ".join(f"{x['tf']} breaker {fp_(x['bottom'], d)}–{fp_(x['top'], d)}" for x in in_br[:3]) if in_br else "none at the entry", 0.15 if in_br else 0)
    ifv = []
    for tf_ in dict.fromkeys((etf, "5m", "15m")):
        ifv += _ifvgs(d, tf_, ie)
    in_ifv = [x for x in ifv if x["dir"] == side and x["bottom"] <= entry <= x["top"]]
    add("Entry at an inverse FVG", "pass" if in_ifv else "info",
        ", ".join(f"{x['tf']} IFVG {fp_(x['bottom'], d)}–{fp_(x['top'], d)}" for x in in_ifv[:2]) if in_ifv else "none at the entry", 0.1 if in_ifv else 0)
    # OTE of the latest impulse leg on the entry timeframe
    ote = None
    piv_ext = ph if side == 1 else pl
    if piv_ext:
        pe = piv_ext[-1]
        ext_ = h5[pe] if side == 1 else l5[pe]
        start = l5[max(0, pe - 30):pe + 1].min() if side == 1 else h5[max(0, pe - 30):pe + 1].max()
        leg = abs(ext_ - start)
        if leg > 1.5 * atr_now:
            ote = (ext_ - entry) / (ext_ - start)              # 0 = at the extreme, 1 = back at the leg start
    if ote is None:
        add("Optimal trade entry (62–79% retracement)", "na", f"no clear {etf} impulse leg to measure", 0)
    elif 0.62 <= ote <= 0.79:
        add("Optimal trade entry (62–79% retracement)", "pass", f"entry is at {ote:.0%} of the last {etf} leg", 0.15)
    elif 0.5 <= ote < 0.62 or 0.79 < ote <= 1.0:
        add("Optimal trade entry (62–79% retracement)", "info", f"entry is at {ote:.0%} of the last {etf} leg – discount but not OTE" if side == 1 else f"entry is at {ote:.0%} of the last {etf} leg – premium but not OTE", 0.05)
    elif ote < 0.38:
        add("Optimal trade entry (62–79% retracement)", "fail", f"entry is only {max(ote, 0):.0%} into the retracement – chasing near the leg extreme", -0.1)
    else:
        add("Optimal trade entry (62–79% retracement)", "info", f"entry is at {ote:.0%} of the last {etf} leg", 0)
    stack = sum(bool(x) for x in (in_fvg, in_ob, in_br, in_ifv, htf)) + (1 if ote is not None and 0.62 <= ote <= 0.79 else 0)
    add("Stacked confluence at the entry", "pass" if stack >= 2 else "info", f"{stack} PD arrays overlap at the entry", 0.1 if stack >= 2 else 0)

    # ================= CONFIRMATION
    grp[0] = "Confirmation"
    mss = None
    for j in range(m5 - 1, max(m5 - 13, 5), -1):
        piv = [p for p in (ph if side == 1 else pl) if p <= j - 3]
        if not piv:
            continue
        lvl = h5[piv[-1]] if side == 1 else l5[piv[-1]]
        body = (c5[j] - o5[j]) * side
        if (c5[j] - lvl) * side > 0 and (c5[j - 1] - lvl) * side <= 0 and body >= 1.2 * a5[j]:
            mss = (m5 - j) * tfm
            break
    add(f"{etf} market-structure shift with displacement", "pass" if mss else "fail",
        f"{'bullish' if side == 1 else 'bearish'} MSS {mss} min ago" if mss else f"no recent displacement through a {etf} swing", 0.25 if mss else -0.1)
    if fresh and mss:
        add("Sweep → MSS sequence (ICT model)", "pass", "liquidity was raided, then structure shifted your way", 0.15)
    if m5:
        rng = h5[-1] - l5[-1]
        wick = (min(o5[-1], c5[-1]) - l5[-1]) if side == 1 else (h5[-1] - max(o5[-1], c5[-1]))
        closes_well = (c5[-1] - l5[-1]) >= 0.5 * rng if side == 1 else (h5[-1] - c5[-1]) >= 0.5 * rng
        rej = rng > 0 and wick >= 0.4 * rng and closes_well
        add("Rejection candle at entry", "pass" if rej else "info", f"last {etf} candle shows a {'lower' if side == 1 else 'upper'} wick rejection" if rej else "no rejection wick on the last candle", 0.05 if rej else 0)
    ema20 = float(pd.Series(c5).ewm(span=20, adjust=False).mean().iloc[-1]) if m5 else price
    ext = (entry - ema20) * side / atr_now
    if ext > 2:
        add("Not chasing an extended move", "fail", f"entry is {ext:.1f} ATR beyond the {etf} EMA20", -0.15)
    else:
        add("Not chasing an extended move", "pass", f"entry is {ext:+.1f} ATR from the {etf} EMA20", 0.05 if ext < 0.5 else 0)

    # ================= TIMING
    grp[0] = "Timing"
    ses = session_of(int(T))
    kz_w = {"London KZ": 0.1, "NY AM KZ": 0.1, "NY Lunch": -0.2, "NY PM": 0, "Asia": -0.05, "Off-KZ": -0.1}[ses]
    add("Killzone timing", "pass" if kz_w > 0 else "fail" if kz_w < 0 else "info", ses + " (time of day is also matched in the history)", 0, True)
    mins = (int(T) % 86400) // 60
    if 510 <= mins < 516 or 570 <= mins < 576:
        add("Not entering on the 08:30 / 09:30 print", "fail", "entry is inside the first minutes after a news/open print – spreads and spikes", -0.15)
    sb = 180 <= mins < 240 or 600 <= mins < 660 or 840 <= mins < 900
    if sb:
        add("Silver Bullet window", "pass" if in_fvg else "info", "inside a Silver Bullet hour" + (" with an FVG entry" if in_fvg else " – the model wants an FVG entry"), 0.1 if in_fvg else 0)

    # ================= RISK & TARGET
    grp[0] = "Risk & target"
    prot = [p for p in (pl if side == 1 else ph)]
    if prot:
        sw = l5[prot[-1]] if side == 1 else h5[prot[-1]]
        beyond = (sl - sw) * side < 0
        add("Stop beyond the protective swing", "pass" if beyond else "fail",
            f"stop {fp_(sl, d)} vs last {etf} swing {'low' if side == 1 else 'high'} {fp_(sw, d)}" + ("" if beyond else " – stop is inside structure"), 0.05 if beyond else -0.15)
    near_stop = [(k, v) for k, v in stop_pools if abs(v - sl) <= 0.6 * atr_now or (min(sl, entry) < v < max(sl, entry))]
    add("Stop is not resting at obvious liquidity", "pass" if not near_stop else "fail",
        "stop is beyond nearby pools" if not near_stop else ", ".join(f"{k} {fp_(v, d)}" for k, v in near_stop[:3]) + " – likely to be run",
        0.05 if not near_stop else -0.3)
    ahead = sorted([(k, v) for k, v in tgt_pools if (v - entry) * side > 0], key=lambda kv: abs(kv[1] - entry))
    if ahead:
        k0, v0 = ahead[0]
        if (tp - v0) * side <= 0.25 * atr_now:
            add("Target at / before the draw on liquidity", "pass", f"next pool {k0} {fp_(v0, d)} is at or beyond your TP", 0.2)
        else:
            add("Target at / before the draw on liquidity", "fail", f"TP is past the nearest pool {k0} {fp_(v0, d)} – price often reacts there first", -0.15)
    else:
        add("Target at / before the draw on liquidity", "info", "no untaken pool between entry and target", 0)
    lo_, hi_ = sorted((entry, tp))
    opp = [x for x in fv if x["dir"] == -side and x["tf"] in ("15m", "1H") and lo_ < (x["bottom"] + x["top"]) / 2 < hi_]
    opp += [x for x in obl if x["dir"] == -side and x["kind"] == "OB" and x["tf"] in ("15m", "1H") and lo_ < (x["bottom"] + x["top"]) / 2 < hi_]
    add("No opposing HTF FVG / order block before target", "pass" if not opp else "fail",
        "clear path" if not opp else ", ".join(f"{x['tf']} {x.get('kind', 'FVG')} {fp_(x['bottom'], d)}–{fp_(x['top'], d)}" for x in opp[:3]),
        0.05 if not opp else -0.2)
    rngs = (D["h"][max(0, g - 5):g] - D["l"][max(0, g - 5):g])
    adr = float(rngs.mean()) if len(rngs) else 0
    remaining = adr - (hi_today - lo_today)
    room_ok = tp_d <= max(remaining, 0) + 0.25 * adr
    add("Target fits the remaining daily range (ADR)", "pass" if room_ok else "fail",
        f"ADR(5) {adr:.{d.dec}f}, used today {hi_today - lo_today:.{d.dec}f}, TP needs {tp_d:.{d.dec}f}", 0.1 if room_ok else -0.25)

    # ================= AUCTION MARKET THEORY
    grp[0] = "Auction (AMT)"
    # AMT: prior-day value area (time-at-price profile)
    va = _tpo_value_area(d, int(D["starts"][g - 1]), int(D["ends"][g - 1])) if g > 0 else None
    if va:
        loc = "above value" if price > va["vah"] else "below value" if price < va["val"] else "inside value"
        recent = d.c[max(i_day, ie - 30):ie]
        acc_up, acc_dn = (recent > va["vah"]).all(), (recent < va["val"]).all()
        if (side == 1 and acc_up) or (side == -1 and acc_dn):
            st_, txt, w_ = "pass", "accepted outside value in your direction – trend/initiative auction", 0.15
        elif (side == 1 and price < va["val"] and tp <= va["poc"] + 0.25 * atr_now) or (side == -1 and price > va["vah"] and tp >= va["poc"] - 0.25 * atr_now):
            st_, txt, w_ = "pass", "rejection from outside value – rotation back toward POC", 0.15
        elif (side == 1 and acc_dn) or (side == -1 and acc_up):
            st_, txt, w_ = "fail", "market is accepting value against you", -0.2
        elif loc == "inside value" and ((side == 1 and tp > va["vah"]) or (side == -1 and tp < va["val"])):
            st_, txt, w_ = "fail", "inside value but target needs a break out of value", -0.1
        else:
            st_, txt, w_ = "info", "no strong auction signal", 0
        add(f"AMT: price {loc}", st_, f"prior day POC {fp_(va['poc'], d)}, VAH {fp_(va['vah'], d)}, VAL {fp_(va['val'], d)} – {txt}", w_)
    grp[0] = "SMT"
    add("SMT divergence", "na", "needs a second correlated index (e.g. NQ/YM) – not in this data", 0)

    adj = max(-1.0, min(1.0, sum(c_["weight"] for c_ in chk)))
    p = min(0.95, max(0.05, _sig(_logit(p_hist) + adj)))
    be = 1 / (1 + rr)
    ev = p * rr - (1 - p) * 1 if True else 0
    grade = "A" if ev >= 0.5 else "B" if ev >= 0.15 else "C" if ev >= -0.05 else "D"
    out = dict(probability=round(p, 3), p_hist=round(p_hist, 3), adjust=round(adj, 2), rr=round(rr, 2), breakeven=round(be, 3),
               ev_r=round(ev, 2), grade=grade, base=base, similar=simS, matched_on=[names[k] for k in match_keys],
               sl_atr=round(sl_k, 2), tp_atr=round(tp_k, 2), atr5=round(atr_now, d.dec), etf=etf, checklist=chk,
               entry=entry, sl=sl, tp=tp, side="long" if side == 1 else "short", expiry=expire, session=ses,
               levels=dict(lv, **({"POC": va["poc"], "VAH": va["vah"], "VAL": va["val"]} if va else {})))
    if trades:
        mine = [t_ for t_ in trades if t_.get("side") == out["side"] and t_.get("session") == ses]
        if mine:
            out["journal"] = dict(n=len(mine), win=round(sum(t_["pnl"] > 0 for t_ in mine) / len(mine), 3))
    return out


def _candidates(d, T, side, min_rr, tf="5m", spread=0.0):
    """Structure-based trade ideas at cursor T: market entry, stop beyond the recent 5m swing or ATR-based, TP at min R:R or the next pool."""
    ie = d.end_idx(T)
    F = d.tf[tf]
    gf = int(F["gof"][ie - 1])
    atr = float(F["atr"][gf - 1])
    if not atr:
        return []
    bid = float(d.c[ie - 1])
    lv = d.levels(T)
    out = []
    for s in ((1, -1) if side == "both" else ((1,) if side == "long" else (-1,))):
        e = bid + (spread if s == 1 else 0.0)                   # a market buy fills at the ask
        sw = float(F["l"][max(0, gf - 12):gf].min()) if s == 1 else float(F["h"][max(0, gf - 12):gf].max())
        stops = {round(sw - s * 0.2 * atr, 4), round(e - s * 1.0 * atr, 4), round(e - s * 1.5 * atr, 4)}
        pools = [v for k, v in lv.items() if (k.endswith(" H") or k == "PDH") and s == 1 and v > e] + \
                [v for k, v in lv.items() if (k.endswith(" L") or k == "PDL") and s == -1 and v < e]
        for sl in stops:
            risk = (e - sl) * s
            if risk <= 0.3 * atr or risk > 6 * atr:
                continue
            tps = {round(e + s * risk * min_rr, 4)}
            for p in pools:
                if abs(p - e) / risk >= min_rr:
                    tps.add(round(p - s * 0.1 * atr, 4))
            for tp in tps:
                out.append((s, e, sl, tp))
    return out


def find_setup(d, T0, min_p=0.6, min_rr=1.0, side="both", max_days=5, sessions=None, step_min=15, expire="session",
               lookback=250, budget_s=45, tf="5m", spread=0.0):
    """Walk forward from T0 and return the first moment whose best candidate meets probability and R:R.
    Each moment is judged only with data available at that moment."""
    t_start = time.time()
    ANY = ["1H", "30m", "15m", "5m", "3m", "2m", "1m"]                # "Any": every TF that closes at this minute, higher TFs first
    step_min = 1 if tf == "Any" else TFS.get(tf, 5) if tf != "D" else 60   # check at every close of the setup timeframe
    T = (int(T0) // (step_min * 60)) * step_min * 60
    stop_at = T + int(max_days * 86400)
    best = None
    checked = 0
    while T < stop_at and T + step_min * 60 <= d.t[-1] + 60:
        T += step_min * 60
        ie = d.end_idx(T)
        if ie == 0 or d.t[ie - 1] < T - 600:              # market closed / no fresh bar
            continue
        ses = session_of(int(T))
        if sessions and ses not in sessions:
            continue
        tfs_now = [x for x in ANY if T % (TFS[x] * 60) == 0] if tf == "Any" else [tf]
        for s, e, sl, tp, ctf in [c_ + (x,) for x in tfs_now for c_ in _candidates(d, T, side, min_rr, x, spread)]:
            try:
                r = insight(d, T, s, e, sl, tp, expire, lookback, 30, None, step=900, etf=ctf)
            except ValueError:
                continue
            checked += 1
            if r["rr"] + 1e-9 < min_rr:
                continue
            if best is None or r["probability"] > best["result"]["probability"]:
                best = dict(T=T, result=r)
            # the history alone must nearly agree, so the checklist nudge can't carry a weak idea on its own
            if r["probability"] >= min_p and r["p_hist"] >= min_p - 0.10:
                full = insight(d, T, s, e, sl, tp, expire, lookback, 60, None, etf=ctf)     # confirm with the full sample
                if full["probability"] >= min_p and full["p_hist"] >= min_p - 0.10 and full["similar"]["n"] >= 40:
                    return dict(found=True, T=T, result=full, checked=checked, searched_until=T)
        if time.time() - t_start > budget_s:
            return dict(found=False, reason="time", searched_until=T, checked=checked, best=best)
    return dict(found=False, reason="horizon", searched_until=min(T, stop_at), checked=checked, best=best)


def fp_(x, d):
    return f"{x:.{d.dec}f}"


# ============================================================ statistics
def _grp(df, col):
    if col not in df or df[col].isna().all():
        return []
    g = df.groupby(col, dropna=True)
    out = []
    for k, x in g:
        r = x["r"].dropna()
        out.append(dict(value=str(k), trades=len(x), win_rate=round((x.pnl > 0).mean(), 3),
                        avg_r=round(r.mean(), 3) if len(r) else None, total_r=round(r.sum(), 2) if len(r) else None,
                        pnl=round(x.pnl.sum(), 2)))
    return sorted(out, key=lambda z: (z["avg_r"] if z["avg_r"] is not None else -99), reverse=True)


def compute_stats(trades, start_balance, equity_pts):
    if not trades:
        return dict(empty=True)
    df = pd.DataFrame(trades)
    df["win"] = df.pnl > 0
    r = df["r"].dropna()
    wins, losses = df[df.pnl > 0], df[df.pnl < 0]
    gp, gl = wins.pnl.sum(), -losses.pnl.sum()
    bal = start_balance + df.pnl.cumsum()
    peak = np.maximum.accumulate(np.r_[start_balance, bal.values])
    dd = (np.r_[start_balance, bal.values] - peak)
    dd_pct = (dd / peak).min()
    streak_w = streak_l = cw = cl = 0
    for w in df.win:
        cw, cl = (cw + 1, 0) if w else (0, cl + 1)
        streak_w, streak_l = max(streak_w, cw), max(streak_l, cl)
    df["exit_day"] = pd.to_datetime(df.exit_time, unit="s").dt.date
    daily = df.groupby("exit_day").pnl.sum()
    sharpe = daily.mean() / daily.std() * math.sqrt(252) if len(daily) > 4 and daily.std() > 0 else None
    S = {
        "Trades": len(df), "Win rate": f"{df.win.mean():.1%}", "Net P&L": f"${df.pnl.sum():,.2f}",
        "Return": f"{df.pnl.sum() / start_balance:+.2%}", "Ending balance": f"${start_balance + df.pnl.sum():,.2f}",
        "Profit factor": f"{gp / gl:.2f}" if gl else "∞", "Expectancy (R)": f"{r.mean():+.2f}" if len(r) else "n/a",
        "Total R": f"{r.sum():+.2f}" if len(r) else "n/a",
        "Avg win (R)": f"{wins.r.mean():+.2f}" if wins.r.notna().any() else "n/a",
        "Avg loss (R)": f"{losses.r.mean():+.2f}" if losses.r.notna().any() else "n/a",
        "Avg win $": f"${wins.pnl.mean():,.2f}" if len(wins) else "n/a", "Avg loss $": f"${losses.pnl.mean():,.2f}" if len(losses) else "n/a",
        "Largest win": f"${df.pnl.max():,.2f}", "Largest loss": f"${df.pnl.min():,.2f}",
        "Max drawdown": f"${dd.min():,.2f} ({dd_pct:.2%})", "Max win streak": streak_w, "Max loss streak": streak_l,
        "Avg hold (min)": f"{df.duration_min.mean():.0f}", "Avg planned R:R": f"{df.planned_rr.mean():.2f}" if df.planned_rr.notna().any() else "n/a",
        "Sharpe (daily, ann.)": f"{sharpe:.2f}" if sharpe is not None else "n/a", "Trading days": int(daily.size),
        "Long / Short": f"{(df.side == 'long').sum()} / {(df.side == 'short').sum()}",
    }
    # buckets
    if df.planned_rr.notna().any():
        df["rr_bucket"] = pd.cut(df.planned_rr, [0, 1, 1.5, 2, 3, 5, 100], labels=["<1", "1-1.5", "1.5-2", "2-3", "3-5", "5+"]).astype(str)
    if "risk_atr" in df and df.risk_atr.notna().any():
        df["stop_atr_bucket"] = pd.cut(df.risk_atr, [0, 0.5, 1, 2, 3, 100], labels=["<0.5", "0.5-1", "1-2", "2-3", "3+"]).astype(str)
    df["confluence_count"] = df.n_confluences.clip(upper=5).astype(int).astype(str)
    feats = ["session", "silver_bullet", "weekday", "hour", "side", "type", "source", "tag", "confluence_count", "liquidity_swept",
             "sweep_before_entry", "po3_aligned", "vs_midnight_open", "pd_range_zone", "zone_aligned", "daily_aligned",
             "prev_day_candle", "h1_trend", "h1_aligned", "rr_bucket", "stop_atr_bucket", "trade_of_day", "after", "exit_reason",
             "grade", "followed_plan", "emotion"]
    tables = {f: _grp(df, f) for f in feats if f in df and df[f].astype(str).replace({"": None, "nan": None}).notna().any()}
    conf = {}
    allc = sorted({c for s in df.confluences.fillna("") for c in s.split("|") if c})
    for c in allc:
        has = df.confluences.fillna("").str.split("|").apply(lambda xs: c in xs)
        for flag, x in ((True, df[has]), (False, df[~has])):
            rr = x.r.dropna()
            conf.setdefault(c, {})["with" if flag else "without"] = dict(trades=len(x), win_rate=round((x.pnl > 0).mean(), 3) if len(x) else None,
                                                                          avg_r=round(rr.mean(), 3) if len(rr) else None)
    # insights
    ins = []
    n = len(df)
    if n < 30:
        ins.append(f"Sample is {n} trades – treat every pattern below as provisional; 50–100+ trades per setup are needed for confidence.")
    best_rows = []
    for f, rows in tables.items():
        if f in ("exit_reason",):
            continue
        for row in rows:
            if row["trades"] >= max(3, n * 0.08) and row["avg_r"] is not None:
                best_rows.append((f, row))
    if best_rows:
        b = max(best_rows, key=lambda x: x[1]["avg_r"])
        w = min(best_rows, key=lambda x: x[1]["avg_r"])
        ins.append(f"Best context: **{b[0]} = {b[1]['value']}** – {b[1]['trades']} trades, {b[1]['win_rate']:.0%} win, {b[1]['avg_r']:+.2f}R avg.")
        if w[1]["avg_r"] < 0:
            ins.append(f"Weakest context: **{w[0]} = {w[1]['value']}** – {w[1]['trades']} trades, {w[1]['avg_r']:+.2f}R avg. Consider filtering it out.")
    for f, label in (("sweep_before_entry", "a liquidity sweep before entry"), ("po3_aligned", "Power-of-Three alignment (buy below / sell above midnight open)"),
                     ("zone_aligned", "premium/discount alignment"), ("h1_aligned", "1H trend alignment"), ("daily_aligned", "prior-day candle alignment")):
        t = {row["value"]: row for row in tables.get(f, [])}
        if "yes" in t and "no" in t and t["yes"]["avg_r"] is not None and t["no"]["avg_r"] is not None and min(t["yes"]["trades"], t["no"]["trades"]) >= 2:
            diff = t["yes"]["avg_r"] - t["no"]["avg_r"]
            ins.append(f"With {label}: {t['yes']['avg_r']:+.2f}R ({t['yes']['trades']} tr) vs without: {t['no']['avg_r']:+.2f}R ({t['no']['trades']} tr) → "
                       + ("keep it as a filter." if diff > 0.2 else "no clear edge yet." if abs(diff) <= 0.2 else "your edge is NOT coming from this."))
    for c, v in conf.items():
        if v["with"]["avg_r"] is not None and v["without"]["avg_r"] is not None and v["with"]["trades"] >= 3 and v["without"]["trades"] >= 3:
            d_ = v["with"]["avg_r"] - v["without"]["avg_r"]
            if abs(d_) > 0.3:
                ins.append(f"Confluence **{c}**: {v['with']['avg_r']:+.2f}R with vs {v['without']['avg_r']:+.2f}R without – "
                           + ("strong contributor." if d_ > 0 else "hurts results; re-examine how you define it."))
    if df.mfe_r.notna().any():
        lo = losses[losses.mfe_r.notna()]
        if len(lo) >= 3:
            pct = (lo.mfe_r >= 1).mean()
            if pct >= 0.25:
                ins.append(f"{pct:.0%} of losing trades were +1R in profit first → a breakeven/partial rule at +1R would have saved them.")
        wi = wins[wins.mfe_r.notna()]
        if len(wi) >= 3:
            left = (wi.mfe_r - wi.r).mean()
            if left > 0.75:
                ins.append(f"Winners ran on average {wi.mfe_r.mean():.2f}R but you banked {wi.r.mean():.2f}R → targets/exits may be too tight (consider external liquidity for TP2).")
            mae_w = wi.mae_r.mean()
            if mae_w < 0.4:
                ins.append(f"Winners only drew down {mae_w:.2f}R on average → stops could be tighter (or entries are well timed).")
            elif mae_w > 0.8:
                ins.append(f"Winners typically went {mae_w:.2f}R against you first → entries are early; wait for LTF confirmation (MSS/FVG) before entering.")
    t = {row["value"]: row for row in tables.get("after", [])}
    if "loss" in t and "win" in t and t["loss"]["avg_r"] is not None and t["win"]["avg_r"] is not None and t["loss"]["avg_r"] < t["win"]["avg_r"] - 0.3:
        ins.append(f"Trades taken after a loss average {t['loss']['avg_r']:+.2f}R vs {t['win']['avg_r']:+.2f}R after a win → possible revenge trading; stop after a loss.")
    tod = {row["value"]: row for row in tables.get("trade_of_day", [])}
    if "1" in tod and any(k != "1" for k in tod):
        later = [v for k, v in tod.items() if k != "1" and v["avg_r"] is not None]
        if later and tod["1"]["avg_r"] is not None:
            lr = sum(v["avg_r"] * v["trades"] for v in later) / sum(v["trades"] for v in later)
            if lr < tod["1"]["avg_r"] - 0.3:
                ins.append(f"First trade of the day: {tod['1']['avg_r']:+.2f}R; later trades: {lr:+.2f}R → limit to one trade per day.")
    sess = tables.get("session", [])
    if len(sess) >= 2:
        ins.append("Session ranking (avg R): " + ", ".join(f"{s['value']} {s['avg_r']:+.2f}" for s in sess if s["avg_r"] is not None) + ".")
    if df.planned_rr.notna().any() and len(r):
        be_wr = 1 / (1 + df.planned_rr.mean())
        ins.append(f"At your average planned R:R of {df.planned_rr.mean():.2f}, break-even win rate is {be_wr:.0%}; actual {df.win.mean():.0%}.")
    hist = np.histogram(r.clip(-3, 6), bins=np.arange(-3, 6.5, 0.5)) if len(r) else ([], [])
    eq = [[int(a), float(b)] for a, b in equity_pts]
    return dict(summary=S, tables=tables, confluences=conf, insights=ins,
                r_hist=dict(counts=list(map(int, hist[0])), edges=list(map(float, hist[1]))), equity=eq,
                drawdown=[[int(t), float(v)] for t, v in zip(np.r_[df.entry_time.iloc[0], df.exit_time.values], dd)])


# ============================================================ Tradier (sandbox) live trading
TR = dict(token=None, account=None, accounts=[], base=os.environ.get("TRADIER_BASE", "https://sandbox.tradier.com/v1/"),
          data_token=None, data_base="https://api.tradier.com/v1/")     # optional production token = real-time market data only
TR_FILE = os.path.join(HERE if os.access(HERE, os.W_OK) else os.getcwd(), "tradier_config.json")
TR_ORDER_KEYS = {"class", "symbol", "side", "quantity", "type", "duration", "price", "stop", "option_symbol", "preview", "tag"}


def tr_load():
    try:
        if os.path.exists(TR_FILE):
            js = json.load(open(TR_FILE))
            TR.update(token=js.get("token"), account=js.get("account"), data_token=js.get("data_token"))
    except Exception:
        pass
    # Environment variables (e.g. Replit Secrets) win over the saved file
    env_tok = os.environ.get("TRADIER_TOKEN", "").strip()
    if env_tok:
        if env_tok != TR.get("token"):
            TR["account"] = None                    # the saved account belonged to another token – look it up again
        TR["token"] = env_tok
    if os.environ.get("TRADIER_DATA_BASE", "").strip():           # testing: point real-time market data at a mock server
        TR["data_base"] = os.environ["TRADIER_DATA_BASE"].strip()
    if os.environ.get("TRADIER_DATA_TOKEN", "").strip():
        TR["data_token"] = os.environ["TRADIER_DATA_TOKEN"].strip()
    if os.environ.get("TRADIER_ACCOUNT", "").strip():
        TR["account"] = os.environ["TRADIER_ACCOUNT"].strip()
    if TR["token"] and not TR["account"]:
        try:
            js = tr_req("GET", "user/profile")
            TR["accounts"] = [a.get("account_number") for a in _arr((js.get("profile") or {}).get("account"))]
            TR["account"] = TR["accounts"][0] if TR["accounts"] else None
        except Exception as ex:
            print(f"  ! Tradier: could not look up the account for TRADIER_TOKEN ({ex})")


def tr_req(method, path, params=None):
    from urllib.parse import urlencode
    from urllib.request import Request, urlopen
    from urllib.error import HTTPError, URLError
    if not TR["token"]:
        raise ValueError("Not connected – click 🔑 Connect and paste your Tradier sandbox token.")
    rt = bool(TR.get("data_token")) and method == "GET" and path.lstrip("/").startswith("markets/")
    url = (TR["data_base"] if rt else TR["base"]).rstrip("/") + "/" + path.lstrip("/")
    data = None
    params = {k: v for k, v in (params or {}).items() if v not in (None, "")}
    if method in ("GET", "DELETE") and params:
        url += "?" + urlencode(params, doseq=True)
    elif params:
        data = urlencode(params, doseq=True).encode()
    req = Request(url, data=data, method=method, headers={"Authorization": "Bearer " + (TR["data_token"] if rt else TR["token"]), "Accept": "application/json",
                                                        "User-Agent": "replay-sim"})
    body = None
    for attempt in range(2):                    # one quick retry for a transient DNS / network blip
        try:
            with urlopen(req, timeout=20) as r:
                body = r.read()
            break
        except HTTPError as e:
            msg = e.read()[:400].decode("utf-8", "ignore")
            if "Unauthorized Account" in msg:
                msg += (" – Tradier accepts the token but won't let it read this account. Regenerate the sandbox token "
                        "(Tradier → API Access) and connect again; if it keeps happening, it's on Tradier's side – contact Tradier support.")
            raise ValueError(f"Tradier {e.code}: {msg or e.reason}") from None
        except (URLError, OSError) as e:
            if attempt == 0:
                time.sleep(1.0)
                continue
            why = str(getattr(e, "reason", e))
            if "getaddrinfo" in why or "11001" in why or "Name or service" in why:
                why = "can't look up sandbox.tradier.com – check the internet connection, VPN or firewall (DNS lookup failed)"
            raise ValueError(f"Cannot reach Tradier: {why}") from None
    try:
        return json.loads(body or b"{}")
    except ValueError:
        raise ValueError("Tradier returned a non-JSON reply: " + body[:200].decode("utf-8", "ignore"))


def _arr(x):
    return x if isinstance(x, list) else [x] if x else []


def tr_connect(token, account=None, data_token=None):
    TR["token"] = token.strip()
    if data_token is not None:
        TR["data_token"] = data_token.strip() or None
    js = tr_req("GET", "user/profile")
    accts = [a.get("account_number") for a in _arr((js.get("profile") or {}).get("account"))]
    if not accts:
        raise ValueError("Token works but no accounts were returned.")
    TR["accounts"] = accts
    TR["account"] = account if account in accts else accts[0]
    try:
        with open(TR_FILE, "w") as f:
            json.dump(dict(token=TR["token"], account=TR["account"], data_token=TR["data_token"]), f)
    except Exception:
        pass
    return dict(accounts=accts, account=TR["account"])


def tr_path_ok(path):
    p = path.lstrip("/")
    return p.startswith("markets/") or p == "user/profile" or (TR["account"] and p.startswith(f"accounts/{TR['account']}/"))


def tr_bars(symbol, interval="5min", days=5):
    now = pd.Timestamp.now(tz=ET).tz_localize(None)
    out = dict(t=[], o=[], h=[], l=[], c=[], v=[])
    if interval in ("1min", "5min", "15min", "tick"):
        start = (now - pd.Timedelta(days=float(days))).strftime("%Y-%m-%d %H:%M")
        js = tr_req("GET", "markets/timesales", dict(symbol=symbol, interval=interval, start=start,
                                                     end=now.strftime("%Y-%m-%d %H:%M"), session_filter="all"))
        rows = _arr(((js or {}).get("series") or {}).get("data"))
        if not rows:                                         # some symbols (indexes) only return regular-session data
            js = tr_req("GET", "markets/timesales", dict(symbol=symbol, interval=interval, start=start,
                                                         end=now.strftime("%Y-%m-%d %H:%M"), session_filter="open"))
            rows = _arr(((js or {}).get("series") or {}).get("data"))
        if not rows:
            out = tr_bars(symbol, "daily")
            out["note"] = f"No {interval} data from Tradier for {symbol} – showing daily candles."
            return out
        key = "time"
    else:
        span = {"daily": 400, "weekly": 365 * 4, "monthly": 365 * 12}.get(interval, 400)
        js = tr_req("GET", "markets/history", dict(symbol=symbol, interval=interval,
                                                   start=(now - pd.Timedelta(days=span)).strftime("%Y-%m-%d"), end=now.strftime("%Y-%m-%d")))
        rows = _arr(((js or {}).get("history") or {}).get("day"))
        key = "date"
    seen = set()
    for r in rows:
        try:
            t = int(pd.Timestamp(r[key]).tz_localize(None).value // 10 ** 9)          # ET wall clock (same convention as the replay)
        except Exception:
            continue
        if t in seen:
            continue
        seen.add(t)
        px = r.get("price", r.get("close"))
        out["t"].append(t)
        for k_, src in (("o", "open"), ("h", "high"), ("l", "low"), ("c", "close")):
            out[k_].append(float(r.get(src, px) or px or 0))
        out["v"].append(float(r.get("volume") or 0))
    return out


TR_TF = {"1m": ("1min", 1, 5), "2m": ("1min", 2, 5), "3m": ("1min", 3, 5), "5m": ("5min", 5, 15), "10m": ("5min", 10, 15),
         "15m": ("15min", 15, 35), "30m": ("15min", 30, 35), "1H": ("15min", 60, 35), "2H": ("15min", 120, 35), "4H": ("15min", 240, 35),
         "D": ("daily", 0, 0), "W": ("weekly", 0, 0)}


def tr_bars_tf(symbol, tf):
    """Tradier candles for a replay-style timeframe (1m … 4H, D, W). Bigger intraday frames are built from 1/5/15-minute data."""
    iv, mins, days = TR_TF.get(tf, TR_TF["5m"])
    b = tr_bars(symbol, iv, days) if days else tr_bars(symbol, iv)
    base = {"1min": 1, "5min": 5, "15min": 15}.get(iv, 0)
    if not b["t"] or not base or mins <= base or b.get("note"):
        return b
    sec, off = mins * 60, (6 * 3600 if mins >= 60 else 0)        # hourly+ candles line up with the 18:00 ET trading day
    out, cur = dict(t=[], o=[], h=[], l=[], c=[], v=[]), None
    for i, t in enumerate(b["t"]):
        k = (t + off) // sec * sec - off
        if k != cur:
            cur = k
            out["t"].append(k); out["o"].append(b["o"][i]); out["h"].append(b["h"][i]); out["l"].append(b["l"][i]); out["c"].append(b["c"][i]); out["v"].append(b["v"][i])
        else:
            out["h"][-1] = max(out["h"][-1], b["h"][i]); out["l"][-1] = min(out["l"][-1], b["l"][i]); out["c"][-1] = b["c"][i]; out["v"][-1] += b["v"][i]
    return out


# ============================================================ Tradier close rules (checked on the server, so they work with the browser closed)
RULES_FILE = os.path.join(HERE if os.access(HERE, os.W_OK) else os.getcwd(), "tradier_rules.json")
RULES = dict(list=[], lock=threading.Lock(), last_check=None, last_error="")
OCC_RE = re.compile(r"\d{6}[CP]\d{8}$")


def _occ_root(sym):
    return OCC_RE.sub("", sym) if OCC_RE.search(sym or "") else sym


def rules_load():
    try:
        if os.path.exists(RULES_FILE):
            RULES["list"] = json.load(open(RULES_FILE)).get("rules", [])
    except Exception as ex:
        print("  ! could not read", RULES_FILE, ex)


def rules_save():
    try:
        tmp = RULES_FILE + ".tmp"
        with open(tmp, "w") as f:
            json.dump(dict(rules=RULES["list"]), f, indent=1)
        os.replace(tmp, RULES_FILE)
    except Exception as ex:
        print("  ! could not save", RULES_FILE, ex)


def _now_et():
    return pd.Timestamp.now(tz=ET).tz_localize(None)


def rule_upsert(b):
    legs = [dict(sym=str(l["sym"]).upper(), q=float(l["q"])) for l in (b.get("legs") or [])]
    if not legs:
        raise ValueError("A rule needs at least one position.")
    if len(legs) > 4:
        raise ValueError("Tradier closes at most 4 legs in one order.")
    if len(legs) > 1 and (any(not OCC_RE.search(l["sym"]) for l in legs) or len({_occ_root(l["sym"]) for l in legs}) > 1):
        raise ValueError("Multileg rules are for option legs on one underlying.")
    num = lambda k: (None if b.get(k) in (None, "") else float(b[k]))
    c = dict(tp=num("tp"), sl=num("sl"), und_above=num("und_above"), und_below=num("und_below"), close_at=None)
    if c["sl"] is not None:
        c["sl"] = abs(c["sl"])
    if b.get("hold_min") not in (None, ""):
        c["close_at"] = (_now_et() + pd.Timedelta(minutes=float(b["hold_min"]))).strftime("%Y-%m-%dT%H:%M")
    elif b.get("close_at"):
        c["close_at"] = pd.Timestamp(b["close_at"]).strftime("%Y-%m-%dT%H:%M")
    if all(v is None for v in c.values()):
        raise ValueError("Set at least one condition.")
    o = dict(type=b.get("order_type") or "market", price=num("price"), cd=b.get("cd") or "credit")
    if o["type"] == "limit" and not (o["price"] or 0) > 0:
        raise ValueError("Enter a limit price above $0.00, or choose Market.")
    with RULES["lock"]:
        r = next((x for x in RULES["list"] if x["id"] == b.get("id")), None)
        if r is None:
            r = dict(id=f"r{int(time.time() * 1000)}", created=_now_et().strftime("%Y-%m-%dT%H:%M"))
            RULES["list"].append(r)
        r.update(account=TR["account"], legs=legs, root=_occ_root(legs[0]["sym"]), cond=c, order=o, status="active", msg="", fired=None, order_id=None)
        rules_save()
    return r


def rule_delete(rid):
    with RULES["lock"]:
        RULES["list"] = [x for x in RULES["list"] if x["id"] != rid]
        rules_save()


def _close_body(legs, o):
    """legs: [{sym, q}] signed quantities to close."""
    if len(legs) == 1:
        l = legs[0]; opt = bool(OCC_RE.search(l["sym"])); n = int(abs(l["q"]))
        b = dict(**{"class": "option" if opt else "equity"}, symbol=_occ_root(l["sym"]), quantity=n, duration="day")
        if opt:
            b.update(option_symbol=l["sym"], side="sell_to_close" if l["q"] > 0 else "buy_to_close")
        else:
            b.update(side="sell" if l["q"] > 0 else "buy_to_cover")
        b["type"] = "limit" if o["type"] == "limit" else "market"
        if b["type"] == "limit":
            b["price"] = f"{o['price']:.2f}"
        return b
    b = {"class": "multileg", "symbol": _occ_root(legs[0]["sym"]), "duration": "day",
         "type": (o.get("cd") or "credit") if o["type"] == "limit" else "market"}
    if o["type"] == "limit":
        b["price"] = f"{o['price']:.2f}"
    for i, l in enumerate(legs):
        b[f"option_symbol[{i}]"] = l["sym"]; b[f"side[{i}]"] = "sell_to_close" if l["q"] > 0 else "buy_to_close"; b[f"quantity[{i}]"] = int(abs(l["q"]))
    return b


def rules_fills():
    """Fetch Tradier's (sandbox) fill for rules that sent a close order, to compare with the real-time price at the trigger."""
    for r in [x for x in RULES["list"] if x.get("status") == "sent" and x.get("order_id") and x.get("account") == TR["account"] and not x.get("fill_done")]:
        o = (tr_req("GET", f"accounts/{TR['account']}/orders/{r['order_id']}") or {}).get("order") or {}
        st = o.get("status")
        if st in ("filled", "partially_filled", "canceled", "rejected", "expired"):
            px = float(o.get("avg_fill_price") or 0) or None
            if px is not None and len(r["legs"]) > 1:
                px = abs(px)                                      # spreads: compare the net price per spread
            with RULES["lock"]:
                r["fill"] = dict(status=st, price=px, time=o.get("transaction_date"))
                rt = r.get("rt") or {}
                if px is not None and rt.get("unit") is not None:
                    # per share / per spread, + = better than the real-time price for you
                    r["fill"]["diff_unit"] = round((px - rt["unit"]) * (1 if rt["credit"] else -1), 4)
                    r["fill"]["diff_usd"] = round(r["fill"]["diff_unit"] * rt["units"] * rt["mult"], 2)
                r["fill_done"] = st != "partially_filled"
                rules_save()


def rules_check():
    try:
        rules_fills()
    except Exception as ex:
        print(f"  ! Close rules: could not read fills ({ex})")
    act = [r for r in RULES["list"] if r["status"] == "active" and r.get("account") == TR["account"]]
    if not act or not TR["token"] or not TR["account"]:
        return
    pos = {p["symbol"]: p for p in _arr(((tr_req("GET", f"accounts/{TR['account']}/positions") or {}).get("positions") or {}).get("position"))}
    syms = sorted({l["sym"] for r in act for l in r["legs"]} | {r["root"] for r in act})
    Q = {q.get("symbol"): q for q in _arr(((tr_req("GET", "markets/quotes", dict(symbols=",".join(syms))) or {}).get("quotes") or {}).get("quote"))}
    mid = lambda q: ((float(q["bid"]) + float(q["ask"])) / 2) if q.get("bid") and q.get("ask") else float(q.get("last") or 0)
    now = _now_et()
    for r in act:
        live = []
        for l in r["legs"]:
            p = pos.get(l["sym"])
            if not p or float(p["quantity"]) * l["q"] <= 0:
                continue
            live.append(dict(sym=l["sym"], q=(1 if l["q"] > 0 else -1) * min(abs(float(p["quantity"])), abs(l["q"])), cost=float(p["cost_basis"]) * min(1, abs(l["q"]) / abs(float(p["quantity"])))))
        if len(live) < len(r["legs"]):
            with RULES["lock"]:
                r.update(status="done", msg="Position no longer open – rule switched off.", fired=now.strftime("%Y-%m-%dT%H:%M")); rules_save()
            continue
        pl = sum(mid(Q.get(l["sym"], {})) * l["q"] * (100 if OCC_RE.search(l["sym"]) else 1) - l["cost"] for l in live)
        und = float((Q.get(r["root"]) or {}).get("last") or 0)
        c, why = r["cond"], []
        if c.get("tp") is not None and pl >= c["tp"]: why.append(f"take profit (P&L ${pl:,.2f} ≥ ${c['tp']:,.2f})")
        if c.get("sl") is not None and pl <= -c["sl"]: why.append(f"stop loss (P&L ${pl:,.2f} ≤ -${c['sl']:,.2f})")
        if c.get("und_above") is not None and und and und >= c["und_above"]: why.append(f"{r['root']} {und:g} ≥ {c['und_above']:g}")
        if c.get("und_below") is not None and und and und <= c["und_below"]: why.append(f"{r['root']} {und:g} ≤ {c['und_below']:g}")
        if c.get("close_at") and now >= pd.Timestamp(c["close_at"]): why.append(f"time reached ({c['close_at'].replace('T', ' ')} ET)")
        r["pl"], r["und"] = round(pl, 2), und
        if not why:
            continue
        # what the close would have cost at this moment's quotes: sells at the bid, buys at the ask (+ = you receive)
        n_units = 0
        for l in live:
            n_units = math.gcd(n_units, int(abs(l["q"])))
        n_units = n_units or 1
        legs_rt, net = [], 0.0
        for l in live:
            q_ = Q.get(l["sym"], {}); bid, ask = float(q_.get("bid") or 0), float(q_.get("ask") or 0)
            px = (bid if l["q"] > 0 else ask) or float(q_.get("last") or 0)
            legs_rt.append(dict(sym=l["sym"], side="sell" if l["q"] > 0 else "buy", px=px, bid=bid, ask=ask, last=float(q_.get("last") or 0)))
            net += (1 if l["q"] > 0 else -1) * px * abs(l["q"]) / n_units
        mult = 100 if any(OCC_RE.search(l["sym"]) for l in live) else 1
        multi = len(live) > 1
        rt = dict(time=now.strftime("%Y-%m-%d %H:%M:%S"), source="real-time" if TR.get("data_token") else "sandbox (delayed)", legs=legs_rt,
                  units=n_units, mult=mult, credit=(net >= 0) if multi else (live[0]["q"] > 0),
                  unit=round(abs(net), 4) if multi else legs_rt[0]["px"],
                  pl=round(sum((lr["px"] * l["q"] * (100 if OCC_RE.search(l["sym"]) else 1)) - l["cost"] for lr, l in zip(legs_rt, live)), 2))
        with RULES["lock"]:
            r.update(status="sending", fired=now.strftime("%Y-%m-%dT%H:%M"), msg="Triggered: " + "; ".join(why), rt=rt, fill=None, fill_done=False); rules_save()
        try:
            js = tr_req("POST", f"accounts/{TR['account']}/orders", _close_body(live, r["order"]))
            o = js.get("order") or {}
            with RULES["lock"]:
                r.update(status="sent", order_id=o.get("id"), msg=r["msg"] + f" → close order #{o.get('id')} {o.get('status', '')}"); rules_save()
            print(f"  ✓ Close rule {r['id']} fired: {r['msg']}")
        except Exception as ex:
            with RULES["lock"]:
                r.update(status="failed", msg=r["msg"] + f" → order failed: {ex}"); rules_save()
            print(f"  ! Close rule {r['id']} failed: {ex}")


def rules_loop():
    while True:
        time.sleep(5 if TR.get("data_token") else 10)
        try:
            rules_check()
            RULES["last_check"], RULES["last_error"] = _now_et().strftime("%Y-%m-%d %H:%M:%S"), ""
        except Exception as ex:
            if str(ex) != RULES["last_error"]:
                print(f"  ! Close rules check: {ex}")
            RULES["last_error"] = str(ex)


_TR1M = {}


def candles_1m(pairs, T=None, sym=None, rsym=None):
    """For each (a, b): the last 1-minute candle that opened before a and the first one at/after b.
    Replay data respects the cursor T (no look-ahead); with sym, Tradier 1-minute bars are used."""
    if sym:
        hit = _TR1M.get(sym)
        if not hit or time.time() - hit[0] > 30:
            hit = _TR1M[sym] = (time.time(), tr_bars_tf(sym, "1m"))
        B = hit[1]; t = np.asarray(B["t"], dtype=np.int64); o, h, l, c = (np.asarray(B[k], dtype=float) for k in "ohlc"); ie = len(t)
    else:
        d = data_for(rsym); t, o, h, l, c = d.t, d.o, d.h, d.l, d.c
        ie = d.end_idx(T) if T else d.n
    out = []
    for a, b in pairs:
        i0 = int(np.searchsorted(t, a, "left")) - 1; i1 = int(np.searchsorted(t, b, "left"))
        if i0 < 0 or i1 >= ie or i0 >= ie:
            out.append(None); continue
        out.append(dict(t0=int(t[i0]), o0=float(o[i0]), h0=float(h[i0]), l0=float(l[i0]), c0=float(c[i0]),
                        t1=int(t[i1]), o1=float(o[i1]), h1=float(h[i1]), l1=float(l[i1]), c1=float(c[i1])))
    return out


# ============================================================ Dukascopy 1-minute downloader (uses the dukascopy-node CLI)
DL = dict(state="idle", log=[], proc=None, target=None, msg="", rows_new=0, rows_total=0, overwritten=0)


def _dl_log(line):
    line = line.strip()
    if line:
        DL["log"].append(line[:300])
        del DL["log"][:-40]


def merge_into_csv(new_csv, target):
    """Merge new 1m bars into target CSV. Rows whose timestamp already exists are replaced by the new ones."""
    def to_ms(col):                                # store every timestamp as epoch milliseconds (UTC)
        v = col.astype("int64")
        x = int(v.iloc[0]) if len(v) else 0
        return v // 10 ** 6 if x > 1e17 else v // 1000 if x > 1e14 else v if x > 1e11 else v * 1000
    new = pd.read_csv(new_csv)
    new.columns = [c.strip().lower() for c in new.columns]
    if "timestamp" not in new.columns or new.empty:
        raise ValueError("Download produced no data (market closed for those dates, or wrong instrument).")
    new["timestamp"] = to_ms(new["timestamp"])
    old_n, overlap = 0, 0
    if os.path.exists(target):
        old = pd.read_csv(target)
        old.columns = [c.strip().lower() for c in old.columns]
        if "timestamp" not in old.columns:
            raise ValueError(f"{os.path.basename(target)} has no 'timestamp' column – pick another target file.")
        if not np.issubdtype(old["timestamp"].dtype, np.number):
            raise ValueError("Target CSV uses text dates; choose a new target file for Dukascopy data.")
        old["timestamp"] = to_ms(old["timestamp"])
        if {"close"} <= set(old.columns) and len(old) and len(new):          # price-level sanity check: a different symbol?
            a_, b_ = float(old["close"].iloc[-1]), float(new["close"].iloc[0])
            if a_ > 0 and b_ > 0 and max(a_, b_) / min(a_, b_) > 1.5:
                raise ValueError(f"New prices (~{b_:g}) don't match the file's prices (~{a_:g}) – looks like a different symbol. Nothing was changed.")
        old_n = len(old)
        overlap = int(old["timestamp"].isin(new["timestamp"]).sum())
        allc = list(dict.fromkeys(list(old.columns) + list(new.columns)))
        both = pd.concat([old.reindex(columns=allc), new.reindex(columns=allc)], ignore_index=True)
    else:
        both = new
    both = both.drop_duplicates("timestamp", keep="last").sort_values("timestamp")   # new rows overwrite existing time points
    tmp = target + ".tmp"
    both.to_csv(tmp, index=False)
    os.replace(tmp, target)
    return dict(rows_new=len(new), rows_total=len(both), overwritten=overlap, added=len(both) - old_n)


def _dl_fetch(npx, instrument, d0, d1, side, tmpdir):
    """Run dukascopy-node for one price side (bid/ask). Returns the CSV path, or None if cancelled."""
    import subprocess
    out = os.path.join(tmpdir, side)
    os.makedirs(out, exist_ok=True)
    args = [npx, "-y", "dukascopy-node", "-i", instrument, "-from", d0, "-to", d1, "-t", "m1", "-p", side,
            "-f", "csv", "-v", "-dir", out, "-fn", "chunk", "-r", "3", "-re", "-fr"]   # -fr: weekends/holidays come back empty – skip them instead of failing
    if os.name == "nt":
        args = ["cmd", "/c"] + args
    _dl_log("$ " + " ".join(args[2 if os.name == "nt" else 0:]))
    DL["proc"] = p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0)
    buf = b""
    while True:
        ch = p.stdout.read(256)
        if not ch:
            break
        buf += ch
        parts = re.split(rb"[\r\n]", buf)
        buf = parts.pop()
        for ln in parts:
            _dl_log(ln.decode("utf-8", "ignore"))
    _dl_log(buf.decode("utf-8", "ignore"))
    rc = p.wait()
    if DL["state"] == "cancelled":
        return None
    files = [os.path.join(out, f) for f in os.listdir(out) if f.endswith(".csv")]
    if rc != 0 or not files:
        tail = " ".join(DL["log"][-3:])
        hint = " If it mentions a WAF/browser challenge, run once:  npx dukascopy-node --install-browser" if "waf" in tail.lower() or "browser" in tail.lower() else ""
        raise ValueError(f"dukascopy-node failed (exit {rc}). {tail[:240]}{hint}")
    return files[0]


def make_mid_csv(bid_csv, ask_csv, out_csv):
    """Mid bars = average of bid and ask bars at the same minute (o, h, l, c each averaged; volume = bid + ask)."""
    b = pd.read_csv(bid_csv); a = pd.read_csv(ask_csv)
    b.columns = [c.strip().lower() for c in b.columns]; a.columns = [c.strip().lower() for c in a.columns]
    m = b.merge(a, on="timestamp", suffixes=("_b", "_a"))
    if m.empty:
        raise ValueError("Bid and ask downloads have no matching minutes – nothing to average.")
    mid = pd.DataFrame({"timestamp": m["timestamp"]})
    for c in ("open", "high", "low", "close"):
        mid[c] = (m[c + "_b"] + m[c + "_a"]) / 2
    mid["high"] = mid[["open", "high", "close"]].max(axis=1)      # keep every bar a valid OHLC
    mid["low"] = mid[["open", "low", "close"]].min(axis=1)
    if "volume_b" in m and "volume_a" in m:
        mid["volume"] = m["volume_b"] + m["volume_a"]
    mid.to_csv(out_csv, index=False)
    dropped = max(len(b), len(a)) - len(mid)
    if dropped:
        _dl_log(f"Mid: {dropped:,} minutes had only a bid or only an ask bar and were skipped.")
    return out_csv


def dl_run(instrument, d0, d1, price, target):
    import shutil, tempfile
    try:
        npx = shutil.which("npx") or shutil.which("npx.cmd")
        if not npx:
            raise ValueError("Node.js (npx) not found. Install Node.js 20+ from nodejs.org, reopen PowerShell, then try again.")
        tmpdir = tempfile.mkdtemp(prefix="duka_")
        if price == "mid":
            _dl_log("Mid price: downloading bid, then ask, then averaging them.")
            bid = _dl_fetch(npx, instrument, d0, d1, "bid", tmpdir)
            if bid is None:
                return
            ask = _dl_fetch(npx, instrument, d0, d1, "ask", tmpdir)
            if ask is None:
                return
            src = make_mid_csv(bid, ask, os.path.join(tmpdir, "mid.csv"))
        else:
            src = _dl_fetch(npx, instrument, d0, d1, price, tmpdir)
            if src is None:
                return
        DL["state"] = "merging"
        _dl_log(f"Merging into {target} …")
        res = merge_into_csv(src, target)
        DL.update(res, state="done", msg=f"Saved {os.path.basename(target)}: {res['rows_new']:,} bars downloaded, "
                                         f"{res['overwritten']:,} existing time points rewritten, {res['added']:,} new · {res['rows_total']:,} total.")
        _dl_log(DL["msg"])
        shutil.rmtree(tmpdir, ignore_errors=True)
    except Exception as ex:
        DL.update(state="error", msg=str(ex))
        _dl_log("ERROR: " + str(ex))
    finally:
        DL["proc"] = None


def dl_start(b):
    if DL["state"] in ("running", "merging"):
        raise ValueError("A download is already running.")
    inst = re.sub(r"[^a-z0-9]", "", (b.get("instrument") or "usa500idxusd").lower())
    d0, d1 = b.get("from"), b.get("to") or "now"
    if not re.match(r"^\d{4}-\d{2}-\d{2}$", d0 or "") or not (d1 == "now" or re.match(r"^\d{4}-\d{2}-\d{2}$", d1)):
        raise ValueError("Dates must be YYYY-MM-DD.")
    price = b.get("price") if b.get("price") in ("bid", "ask", "mid") else "mid"
    target = (b.get("target") or "").strip().strip('"')
    if not target:
        base = os.path.dirname(APP["csv"]) if APP.get("csv") else os.getcwd()
        target = os.path.join(base, f"{inst}-m1-{price}.csv")
    target = os.path.abspath(os.path.expanduser(target))
    if not target.lower().endswith(".csv"):
        raise ValueError("Target must be a .csv file.")
    m = re.match(r"^([a-z0-9]+)-m1-(bid|ask|mid)", os.path.basename(target).lower())
    if m and (m.group(1) != inst or m.group(2) != price):     # never mix symbols (or bid/ask) in one file
        raise ValueError(f"{os.path.basename(target)} holds {m.group(1)} {m.group(2)} data – choose another file for {inst} {price} "
                         f"(e.g. {inst}-m1-{price}.csv).")
    DL.update(state="running", log=[], target=target, msg="", rows_new=0, rows_total=0, overwritten=0)
    threading.Thread(target=dl_run, args=(inst, d0, d1, price, target), daemon=True).start()
    return dict(ok=True, target=target)


def _edge_ts(path):
    """First/last timestamp of a CSV without reading it all (ET wall clock seconds, or None)."""
    def conv(cell):
        try:
            v = float(cell)
        except ValueError:
            return None
        ms = v / 1e6 if v > 1e17 else v / 1e3 if v > 1e14 else v if v > 1e11 else v * 1000
        return int(pd.Timestamp(int(ms), unit="ms", tz="UTC").tz_convert(ET).tz_localize(None).value // 10 ** 9)
    try:
        with open(path, "rb") as f:
            f.readline()
            first = f.readline().decode("utf-8", "ignore").split(",")[0]
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 4096))
            last = [x for x in f.read().decode("utf-8", "ignore").splitlines() if x.strip()][-1].split(",")[0]
        return conv(first), conv(last)
    except Exception:
        return None, None


def data_files():
    dirs = []
    for d_ in (os.path.dirname(os.path.abspath(APP["csv"])) if APP.get("csv") else None, HERE, os.getcwd()):
        if d_ and d_ not in dirs and os.path.isdir(d_):
            dirs.append(d_)
    out = []
    for d_ in dirs:
        for f in sorted(os.listdir(d_)):
            p = os.path.join(d_, f)
            if not f.lower().endswith(".csv") or "trade" in f.lower() or "stats" in f.lower() or os.path.getsize(p) < 50_000:
                continue
            m = re.match(r"^([a-z0-9]+)-m1-(bid|ask|mid)", f.lower())
            a, b = _edge_ts(p)
            out.append(dict(path=os.path.abspath(p), name=f, symbol=(m.group(1) if m else os.path.splitext(f)[0]).upper(),
                            price=m.group(2) if m else "", mb=round(os.path.getsize(p) / 1e6, 1), first=a, last=b,
                            current=os.path.abspath(p) == os.path.abspath(APP.get("csv") or "")))
    return out


def dl_reload(path):
    path = os.path.abspath(path or DL.get("target") or "")
    if not os.path.exists(path):
        raise ValueError("File not found: " + path)
    d = Data(load_csv(path))
    APP["data"], APP["csv"] = d, path
    CMP.pop(cmp_key(path), None)            # it's the trading symbol now, not a compare symbol
    if APP.get("eng"):
        APP["eng"].d = d                     # keep the running session; it now reads the refreshed data
    return dict(ok=True, bars=d.n, first=int(d.t[0]), last=int(d.t[-1]), csv=os.path.basename(path))


# ============================================================ distance from an indicator (Go to → distance, and the dist* indicators)
def ind_values(kind, n, t, h, l, c):
    """EMA / SMA of the close, or VWAP (typical price weighted by the bar's range; n = 0 → daily VWAP from 18:00 ET, n > 0 → rolling n bars)."""
    n = int(n or 0)
    if kind == "ema":
        return pd.Series(c).ewm(span=max(n, 1), adjust=False).mean().values
    if kind == "sma":
        return pd.Series(c).rolling(max(n, 1)).mean().values
    tp, w = (h + l + c) / 3, np.maximum(h - l, 1e-9)
    if n > 0:
        return pd.Series(tp * w).rolling(n).sum().values / pd.Series(w).rolling(n).sum().values
    day = (t + 6 * 3600) // 86400
    df = pd.DataFrame(dict(day=day, pv=tp * w, w=w))
    return (df.groupby("day")["pv"].cumsum() / df.groupby("day")["w"].cumsum()).values


def find_dist(d, T, tf, kind, n, pct, cross=True, sess="eth"):
    """First bar of timeframe tf that closes after T with close/indicator - 1 at or beyond pct (a fraction; negative = below).
    Returns the replay time right after that bar closed."""
    if tf not in TFS:
        raise ValueError("Unknown timeframe " + tf)
    if sess == "rth":
        R = d.rth(); A = R["tf"][tf]; t1 = R["t"]
    else:
        A = d.tf[tf]; t1 = d.t
    t, h, l, c = A["t"], A["h"], A["l"], A["c"]
    ind = ind_values(kind, n, t, h, l, c)
    dist = c / ind - 1
    close_t = t1[A["ends"] - 1] + 60                         # the bar is complete one minute after its last 1m candle opened
    ok = (dist >= pct) if pct >= 0 else (dist <= pct)
    ok &= np.isfinite(dist)
    if cross:
        ok &= ~np.r_[False, ok[:-1]]                         # a new crossing, not a bar that was already beyond the level
    start = int(np.searchsorted(close_t, T, "right"))
    hit = np.flatnonzero(ok[start:])
    if not len(hit):
        raise ValueError(f"No {tf} bar after {pd.Timestamp(int(T), unit='s'):%Y-%m-%d %H:%M} reaches {pct * 100:+.2f}% from {kind.upper()} before the data ends.")
    i = start + int(hit[0])
    return dict(T=int(close_t[i]), bar=int(t[i]), close=float(c[i]), ind=float(ind[i]), dist=float(dist[i]))


# ============================================================ compare symbols (view-only data on the same replay clock, e.g. for SMT)
CMP = {}                                    # key (file name without .csv) -> dict(data, csv, name)
NICE = {"usa500idxusd": "US500", "usatechidxusd": "NAS100", "usa30idxusd": "US30", "ussc2000idxusd": "US2000", "deuidxeur": "DAX",
        "gbridxgbp": "FTSE", "dollaridxusd": "DXY", "xauusd": "XAUUSD", "xagusd": "XAGUSD", "lightcmdusd": "WTI", "btcusd": "BTCUSD"}


def sym_name(path):
    tok = re.split(r"[-_.]", os.path.basename(path or "").lower())[0]
    return NICE.get(tok, tok.upper() or "SYMBOL")


def cmp_key(path):
    return os.path.splitext(os.path.basename(path))[0]


def cmp_list():
    return dict(trade=dict(key=cmp_key(APP["csv"] or ""), name=sym_name(APP["csv"]), csv=os.path.basename(APP["csv"] or "")),
                compare=[dict(key=k, name=v["name"], csv=os.path.basename(v["csv"]), first=int(v["data"].t[0]), last=int(v["data"].t[-1]), bars=v["data"].n)
                         for k, v in CMP.items()])


def cmp_load(path):
    path = os.path.abspath(path or "")
    if not os.path.exists(path):
        raise ValueError("File not found: " + path)
    if path == os.path.abspath(APP["csv"] or ""):
        raise ValueError("That file is the trading symbol already.")
    k = cmp_key(path)
    if k not in CMP:
        CMP[k] = dict(data=Data(load_csv(path)), csv=path, name=sym_name(path))
    return cmp_list()


def data_for(key):
    """The trading symbol's data, or a loaded compare symbol's."""
    if not key or key == cmp_key(APP["csv"] or ""):
        return APP["data"]
    if key not in CMP:
        raise ValueError(f"Compare symbol {key} isn't loaded.")
    return CMP[key]["data"]


# ============================================================ HTTP server
APP = dict(data=None, eng=None, csv=None)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    return str(o)


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json", extra=None):
        if not isinstance(body, (bytes, bytearray)):
            body = json.dumps(body, default=_json_default, allow_nan=False if False else True).replace("NaN", "null").encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        try:
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass        # the browser gave up on this request (tab closed / app paused) – harmless

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        d, e = APP["data"], APP["eng"]
        try:
            if u.path == "/":
                return self._send(200, HTML.encode(), "text/html; charset=utf-8")
            if u.path == "/lwc.js":
                local = os.path.join(HERE, "lightweight-charts.standalone.production.js")
                if os.path.exists(local):
                    return self._send(200, open(local, "rb").read(), "application/javascript")
                self.send_response(302); self.send_header("Location", LWC_URL); self.end_headers(); return
            if u.path == "/api/ping":
                return self._send(200, dict(ok=True))
            if u.path == "/api/meta":
                saved = None
                if os.path.exists(SESSION_FILE):
                    try:
                        js = json.load(open(SESSION_FILE))
                        saved = dict(T=js["T"], balance=js["balance"], trades=len(js["trades"]), csv=os.path.basename(js.get("csv") or APP["csv"]))
                    except Exception:
                        saved = None
                return self._send(200, dict(first=int(d.t[0]), last=int(d.t[-1]), tfs=list(TFS), csv=os.path.basename(APP["csv"]), csv_path=os.path.abspath(APP["csv"]),
                                            bars=d.n, saved=saved, active=e is not None, dec=d.dec,
                                            default_start=int(d.t[min(d.n - 1, int(np.searchsorted(d.t, d.t[0] + 45 * 86400)))])))
            if u.path == "/api/candles1m":
                pairs = [tuple(int(x) for x in p.split(":")) for p in q.get("pairs", "").split(",") if ":" in p][:200]
                return self._send(200, dict(c=candles_1m(pairs, int(q["T"]) if q.get("T") else None, (q.get("sym") or "").upper() or None, q.get("rsym"))))
            if u.path == "/api/compare":
                return self._send(200, cmp_list())
            if u.path == "/api/bars":
                T = int(q.get("T", e.T if e else d.t[-1]))
                d = data_for(q.get("sym"))
                return self._send(200, d.bars(q["tf"], T, int(q.get("n", 1500)),
                                              before=int(q["before"]) if "before" in q else None, sess=q.get("sess", "eth")))
            if u.path == "/api/state":
                return self._send(200, dict(state=e.state(), drawings=e.drawings) if e else {})
            if u.path.startswith("/api/export/"):
                what = u.path.rsplit("/", 1)[-1]
                if what == "trades.csv":
                    df = pd.DataFrame(e.trades)
                    if len(df):
                        for col in ("entry_time", "exit_time"):
                            df[col] = df[col].map(fmt_t)
                    body = df.to_csv(index=False).encode()
                else:
                    st = compute_stats(e.trades, e.start_balance, e.equity)
                    buf = io.StringIO(); w = csv.writer(buf)
                    w.writerow(["section", "metric/feature", "value", "trades", "win_rate", "avg_r", "total_r", "pnl"])
                    for k, v in st.get("summary", {}).items():
                        w.writerow(["summary", k, v])
                    for f, rows in st.get("tables", {}).items():
                        for row in rows:
                            w.writerow(["by " + f, f, row["value"], row["trades"], row["win_rate"], row["avg_r"], row["total_r"], row["pnl"]])
                    for i in st.get("insights", []):
                        w.writerow(["insight", "", i.replace("**", "")])
                    body = buf.getvalue().encode()
                return self._send(200, body, "text/csv", {"Content-Disposition": f'attachment; filename="{what}"'})
            if u.path == "/api/data/files":
                return self._send(200, dict(files=data_files()))
            if u.path == "/api/data/status":
                return self._send(200, {k: DL[k] for k in ("state", "log", "target", "msg", "rows_new", "rows_total", "overwritten")})
            if u.path == "/api/tr/rules":
                return self._send(200, dict(rules=RULES["list"], last_check=RULES["last_check"], last_error=RULES["last_error"]))
            if u.path == "/api/tr/status":
                return self._send(200, dict(connected=bool(TR["token"]), account=TR["account"], accounts=TR["accounts"] or ([TR["account"]] if TR["account"] else []),
                                            sandbox="sandbox" in TR["base"], realtime=bool(TR.get("data_token"))))
            if u.path == "/api/tr/get":
                path = q.pop("path", "")
                if not tr_path_ok(path):
                    raise ValueError("Path not allowed")
                return self._send(200, tr_req("GET", path, q))
            if u.path == "/api/tr/bars":
                if q.get("tf"):
                    return self._send(200, tr_bars_tf(q["symbol"].upper(), q["tf"]))
                return self._send(200, tr_bars(q["symbol"].upper(), q.get("interval", "5min"), float(q.get("days", 5) or 5)))
            return self._send(404, dict(error="not found"))
        except Exception as ex:
            if isinstance(ex, ValueError):           # expected problems (bad input, Tradier offline): one short line, not a traceback
                now = time.time()
                if str(ex) != getattr(H, "_last_err", "") or now - getattr(H, "_last_err_t", 0) > 60:
                    print("  !", str(ex)[:200]); H._last_err, H._last_err_t = str(ex), now
            else:
                import traceback; traceback.print_exc()
            return self._send(400, dict(error=str(ex)))

    def do_POST(self):
        u = urlparse(self.path)
        n = int(self.headers.get("Content-Length") or 0)
        b = json.loads(self.rfile.read(n) or b"{}")
        d, e = APP["data"], APP["eng"]
        try:
            if u.path == "/api/start":
                if b.get("resume") and os.path.exists(SESSION_FILE):
                    js = json.load(open(SESSION_FILE))
                    if js.get("csv") and os.path.exists(js["csv"]) and os.path.abspath(js["csv"]) != os.path.abspath(APP["csv"]):
                        dl_reload(js["csv"])                    # resume on the symbol the session was using
                        d = APP["data"]
                    APP["eng"] = Engine.from_json(d, js)
                    APP["eng"].csv = os.path.abspath(APP["csv"])
                else:
                    if b.get("csv") and os.path.abspath(b["csv"]) != os.path.abspath(APP["csv"]):
                        dl_reload(b["csv"])                     # user picked another symbol / data file
                        d = APP["data"]
                    if os.path.exists(SESSION_FILE):          # keep the previous session instead of overwriting it
                        import shutil
                        shutil.copy2(SESSION_FILE, SESSION_FILE.replace(".json", time.strftime("-%Y%m%d-%H%M%S.json")))
                    T = int(b["T"])
                    T = max(T, int(d.t[0]) + 60)
                    APP["eng"] = Engine(d, b.get("balance", 100000), b.get("spread", 0), b.get("commission", 0), b.get("pv", 1), T)
                    APP["eng"].csv = os.path.abspath(APP["csv"])
                    APP["eng"].save()
                return self._send(200, dict(ok=True, state=APP["eng"].state(), drawings=APP["eng"].drawings, ui=APP["eng"].ui))
            if u.path == "/api/compare/load":
                return self._send(200, cmp_load(b.get("path")))
            if u.path == "/api/compare/unload":
                CMP.pop(b.get("key"), None)
                return self._send(200, cmp_list())
            if u.path == "/api/data/fetch":
                return self._send(200, dl_start(b))
            if u.path == "/api/data/cancel":
                if DL.get("proc"):
                    DL["state"] = "cancelled"
                    DL["proc"].kill()
                return self._send(200, dict(ok=True))
            if u.path == "/api/data/reload":
                return self._send(200, dl_reload(b.get("path")))
            if u.path == "/api/tr/connect":
                return self._send(200, tr_connect(b.get("token") or TR["token"] or "", b.get("account"), b.get("data_token")))
            if u.path == "/api/tr/disconnect":
                TR.update(token=None, account=None, accounts=[], data_token=None)
                if os.path.exists(TR_FILE):
                    os.remove(TR_FILE)
                return self._send(200, dict(ok=True))
            if u.path == "/api/tr/order":
                import re as _re
                if not TR["account"]:
                    raise ValueError("Not connected")
                prm = {k: v for k, v in b.items() if (k in TR_ORDER_KEYS or _re.match(r"^(option_symbol|side|quantity)\[\d\]$", k)) and v not in (None, "")}
                return self._send(200, tr_req("POST", f"accounts/{TR['account']}/orders", prm))
            if u.path == "/api/tr/modify":
                if not TR["account"]:
                    raise ValueError("Not connected")
                prm = {k: b.get(k) for k in ("type", "duration", "price", "stop") if b.get(k) not in (None, "")}
                return self._send(200, tr_req("PUT", f"accounts/{TR['account']}/orders/{int(b['id'])}", prm))
            if u.path == "/api/tr/rules/save":
                if not TR["account"]:
                    raise ValueError("Not connected")
                return self._send(200, dict(rule=rule_upsert(b)))
            if u.path == "/api/tr/rules/delete":
                rule_delete(b.get("id"))
                return self._send(200, dict(ok=True))
            if u.path == "/api/tr/cancel":
                if not TR["account"]:
                    raise ValueError("Not connected")
                return self._send(200, tr_req("DELETE", f"accounts/{TR['account']}/orders/{int(b['id'])}"))
            if e is None:
                return self._send(400, dict(error="Start a session first"))
            if u.path == "/api/move":
                m = b["mode"]
                if m == "step":
                    newT = d.step(e.T, b["tf"], int(b["dir"]), b.get("sess", "eth"))
                elif m == "goto":
                    newT = d.goto(e.T, b["preset"]) if b.get("preset") else int(b["T"])
                elif m == "live":
                    newT = e.head
                else:
                    newT = e.T
                e.advance(newT)
                out = dict(state=e.state(), bars={})
                for c in b.get("charts", []):
                    out["bars"][c["key"]] = data_for(c.get("sym")).bars(c["tf"], e.T, int(c.get("n", 1500)), since=c.get("since") if newT >= c.get("prevT", 0) else None,
                                                   sess=b.get("sess", "eth"))
                if time.time() - getattr(e, "_saved_at", 0) > 20:
                    e._saved_at = time.time()
                    e.save()
                return self._send(200, out)
            if u.path == "/api/find_dist":
                return self._send(200, find_dist(data_for(b.get("sym")), e.T, b["tf"], b["kind"], b.get("n") or 0, float(b["pct"]) / 100,
                                                 bool(b.get("cross", True)), b.get("sess", "eth")))
            if u.path == "/api/random":
                # random trading day inside the data (and inside every loaded compare symbol), at the chosen ET time of day
                lo, hi = int(d.t[0]) + 15 * 86400, int(d.t[-1]) - 3 * 86400          # room for chart history and for trading forward
                for v in CMP.values():
                    lo, hi = max(lo, int(v["data"].t[0]) + 15 * 86400), min(hi, int(v["data"].t[-1]) - 3 * 86400)
                if b.get("from"):
                    lo = max(lo, int(pd.Timestamp(b["from"]).value // 10**9))
                if b.get("to"):
                    hi = min(hi, int(pd.Timestamp(b["to"]).value // 10**9) + 86400)
                if hi <= lo:
                    raise ValueError("Not enough data in that range (the symbols' dates must overlap).")
                i0, i1 = np.searchsorted(d.t, lo), np.searchsorted(d.t, hi)
                days = np.unique(d.t[i0:i1] // 86400)
                days = days[pd.to_datetime(days * 86400, unit="s").dayofweek < 5]       # Mon–Fri sessions
                tod = int(b.get("tod", e.T % 86400)) % 86400
                rng = np.random.default_rng()
                for _ in range(50):
                    k = int(rng.choice(days)); target = k * 86400 + tod
                    j = int(np.searchsorted(d.t, target))
                    if j < d.n and d.t[j] - target < 6 * 3600:                         # data near that time (skip holidays)
                        break
                newT = max(target, int(d.t[j]))                                       # the candle at that time hasn't printed yet
                e.jump(newT)
                return self._send(200, dict(state=e.state(), T=newT))
            if u.path == "/api/order":
                oid = e.place(b)
                return self._send(200, dict(ok=True, id=oid, state=e.state()))
            if u.path == "/api/journal":
                e.journal(int(b["id"]), b.get("notes"), b.get("grade"), b.get("followed_plan"), b.get("emotion"))
                return self._send(200, dict(ok=True, state=e.state()))
            if u.path == "/api/modify":
                e.modify(int(b["id"]), b.get("sl"), b.get("tp"), b.get("price"))
                return self._send(200, dict(ok=True, state=e.state()))
            if u.path == "/api/close":
                e.close(b.get("id"), float(b.get("frac", 1)))
                return self._send(200, dict(ok=True, state=e.state()))
            if u.path == "/api/cancel":
                e.cancel(b.get("id"))
                return self._send(200, dict(ok=True, state=e.state()))
            if u.path == "/api/be":
                e.breakeven(int(b["id"]))
                return self._send(200, dict(ok=True, state=e.state()))
            if u.path == "/api/drawings":
                e.drawings = b.get("drawings", e.drawings)
                if "ui" in b:
                    e.ui = b["ui"]
                e.save()
                return self._send(200, dict(ok=True))
            if u.path == "/api/findsetup":
                r = find_setup(d, e.T, float(b.get("min_p", 0.6)), float(b.get("min_rr", 1)), b.get("side", "both"),
                               float(b.get("max_days", 5)), b.get("sessions"), 15, b.get("expire", "session"), int(b.get("lookback", 250)),
                               tf=b.get("tf", "5m"), spread=e.spread)
                return self._send(200, r)
            if u.path == "/api/insight":
                r = insight(d, e.T, b["side"], b.get("entry"), b["sl"], b["tp"], b.get("expire", "session"),
                            int(b.get("lookback", 250)), int(b.get("window", 60)), e.trades, etf=b.get("tf", "5m"))
                return self._send(200, r)
            if u.path == "/api/finalize":
                if b.get("close_all"):
                    if e.T < e.head:
                        e.advance(e.head)
                    e.close(None)
                    e.cancel(None)
                e.save()
                return self._send(200, dict(stats=compute_stats(e.trades, e.start_balance, e.equity), trades=e.trades))
            if u.path == "/api/reset":
                APP["eng"] = None
                if os.path.exists(SESSION_FILE):
                    os.rename(SESSION_FILE, SESSION_FILE.replace(".json", f"_{int(time.time())}.json"))
                return self._send(200, dict(ok=True))
            return self._send(404, dict(error="not found"))
        except Exception as ex:
            if not isinstance(ex, ValueError):
                import traceback; traceback.print_exc()
            return self._send(400, dict(error=str(ex)))


# ============================================================ front-end
HTML = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>Replay Simulator</title>
<meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1, viewport-fit=cover">
<meta name="apple-mobile-web-app-capable" content="yes"><meta name="mobile-web-app-capable" content="yes"><meta name="theme-color" content="#131722">
<script src="/lwc.js"></script>
<style>
:root{--bg:#0f1115;--panel:#161a20;--panel2:#1d222a;--line:#2a313b;--txt:#d6dbe1;--mut:#8b95a3;--acc:#2962ff;--up:#26a69a;--dn:#ef5350}
*{box-sizing:border-box}html,body{margin:0;height:100%;background:var(--bg);color:var(--txt);font:13px/1.35 -apple-system,Segoe UI,Roboto,sans-serif;overflow:hidden}
button,select,input{font:inherit;color:var(--txt);background:var(--panel2);border:1px solid var(--line);border-radius:4px;padding:3px 7px}
button{cursor:pointer}button:hover{border-color:#4a5563}button.on{background:var(--acc);border-color:var(--acc)}
button.buy{background:#1b5e57;border-color:var(--up);color:#fff}button.sell{background:#6b2523;border-color:var(--dn);color:#fff}button.on{color:#fff}
body.light{--bg:#ffffff;--panel:#f5f6f8;--panel2:#eceff3;--line:#d6dbe2;--txt:#1d2530;--mut:#667385}
body.light button:hover{border-color:#9aa4b1}body.light .modal{background:#0005}
.menu div.mrow{cursor:default;display:flex;gap:6px;align-items:center;padding:3px 10px}.menu div.mrow:hover{background:none}
.menu .mh{color:var(--mut);font-size:11px;text-transform:uppercase;letter-spacing:.05em;padding:6px 10px 2px;cursor:default}.menu .mh:hover{background:none}
.menu input[type=time]{width:92px;padding:1px 4px}.eye{border:none;background:none;padding:0 4px;opacity:.85}
input[type=number]{width:72px}input[type=color]{padding:0;width:28px;height:22px}
#top{height:42px;display:flex;align-items:center;gap:6px;padding:0 8px;border-bottom:1px solid var(--line);background:var(--panel);white-space:nowrap;overflow-x:auto}
#top .sep{width:1px;height:24px;background:var(--line);margin:0 4px}
#clock{font-weight:600;min-width:150px}#live{font-size:11px;padding:2px 6px;border-radius:3px}
#main{display:flex;height:calc(100% - 42px)}
#tools{width:40px;border-right:1px solid var(--line);background:var(--panel);display:flex;flex-direction:column;align-items:center;padding-top:6px;gap:3px}
#tools button{width:32px;height:30px;padding:0;font-size:15px}
#center{flex:1;display:flex;flex-direction:column;min-width:0}
#grid{flex:1;display:grid;gap:2px;background:var(--line);min-height:0}
.cell{position:relative;background:var(--bg);min-width:0;min-height:0;display:flex;flex-direction:column}
.cell.active{outline:1px solid var(--acc);outline-offset:-1px;z-index:1}
.chead{height:26px;display:flex;align-items:center;gap:4px;padding:0 6px;font-size:12px;border-bottom:1px solid var(--line)}
.chead select{padding:1px 4px}.chead .ohlc{color:var(--mut);margin-left:6px;overflow:hidden;text-overflow:ellipsis}
.cbody{position:relative;flex:1;min-height:0}.cbody canvas.ov{position:absolute;left:0;top:0;pointer-events:none;z-index:3}
#bottom{height:190px;border-top:1px solid var(--line);background:var(--panel);display:flex;flex-direction:column}
#bottom .tabs{display:flex;gap:2px;padding:4px 6px;border-bottom:1px solid var(--line);align-items:center}
#bottom .tabs button{border:none;background:none}#bottom .tabs button.on{border-bottom:2px solid var(--acc);border-radius:0;color:var(--txt)}
#acct{margin-left:auto;display:flex;gap:16px;font-size:12px}#acct b{font-size:13px}
#tabbody{flex:1;overflow:auto}
table{border-collapse:collapse;width:100%;font-size:12px}th,td{padding:4px 8px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th{position:sticky;top:0;background:var(--panel2);color:var(--mut);font-weight:500}th:first-child,td:first-child{text-align:left}
.pos{color:var(--up)}.neg{color:var(--dn)}
#side{width:300px;border-left:1px solid var(--line);background:var(--panel);overflow:auto;padding:8px}
#side h4{margin:10px 0 6px;color:var(--mut);font-weight:500;text-transform:uppercase;font-size:11px;letter-spacing:.05em}
.row{display:flex;gap:6px;align-items:center;margin:4px 0}.row label{width:70px;color:var(--mut)}.row input,.row select{flex:1;min-width:0}
.seg{display:flex}.seg button{flex:1;border-radius:0}.seg button:first-child{border-radius:4px 0 0 4px}.seg button:last-child{border-radius:0 4px 4px 0}
.chips{display:flex;flex-wrap:wrap;gap:4px}.chips label{background:var(--panel2);border:1px solid var(--line);border-radius:12px;padding:2px 8px;cursor:pointer;font-size:11px}
.chips input{display:none}.chips input:checked+span{color:#fff}.chips label:has(input:checked){background:var(--acc);border-color:var(--acc)}
.big{width:100%;padding:8px;font-weight:600;margin-top:6px}
.qrow{display:flex;gap:6px}.qrow button{flex:1;padding:10px 4px;font-weight:700;font-size:14px}
.qrow small{display:block;font-weight:400;font-size:11px;opacity:.85}
.modal{position:fixed;inset:0;background:#000a;display:flex;align-items:center;justify-content:center;z-index:50}
.insTop{display:grid;grid-template-columns:1fr 1.3fr;gap:14px;align-items:center;margin:8px 0}
.insTop .big{font-size:40px;font-weight:700;line-height:1.1}.insTop .k,.k{color:var(--mut);font-size:11px}
.insTop .bar{position:relative;height:8px;background:var(--panel2);border-radius:4px;margin:6px 0;overflow:visible}.insTop .bar div{height:100%;border-radius:4px}
.insTop .bar span{position:absolute;top:-4px;width:2px;height:16px;background:var(--txt)}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:6px 14px}.grid2 div{display:flex;justify-content:space-between;gap:6px;border-bottom:1px solid var(--line);padding:2px 0}
.insTbl td{font-size:12px}
.insList{margin-top:8px;border-top:1px solid var(--line)}.insList .cg{margin-top:8px;padding:4px 0 2px;color:var(--acc);font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.05em}.insList .ci{padding:5px 0;border-bottom:1px solid var(--line)}.insList .cn{display:flex;gap:6px;align-items:baseline}.insList .cn b{flex:1;font-weight:500}.insList .cn em{font-style:normal;color:var(--mut);font-size:11px;white-space:nowrap}.insList .cd{color:var(--mut);font-size:11.5px;margin-left:22px}
.fpanel{position:fixed;top:50px;left:48px;width:430px;max-height:calc(100% - 60px);overflow:auto;background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:12px 14px;z-index:35;box-shadow:0 8px 30px #0007}
.fpanel .insTop{grid-template-columns:1fr}.fpanel .insTop .big{font-size:34px}
@media (max-width: 900px){.fpanel{left:4px!important;right:4px;width:auto;top:auto!important;bottom:4px;max-height:55vh}}
.modal .box{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:18px 22px;min-width:380px;max-width:92vw;max-height:90vh;overflow:auto}
.modal h2{margin:0 0 12px;font-size:18px}.hidden{display:none!important}
.menu{position:absolute;background:var(--panel2);border:1px solid var(--line);border-radius:6px;padding:4px;z-index:40;min-width:200px;box-shadow:0 6px 20px #0008}
.menu div{padding:5px 10px;border-radius:4px;cursor:pointer}.menu div:hover{background:var(--acc)}
.menu hr{border:none;border-top:1px solid var(--line);margin:4px 0}
#toast{position:fixed;bottom:210px;left:50%;transform:translateX(-50%);background:#333d;color:#fff;padding:8px 14px;border-radius:6px;z-index:60;display:none}
#results{position:fixed;inset:0;background:var(--bg);z-index:45;overflow:auto;padding:16px 22px}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:8px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:8px 10px}.card .k{color:var(--mut);font-size:11px}.card .v{font-size:16px;font-weight:600;margin-top:2px}
.rgrid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(360px,100%),1fr));gap:12px;margin-top:12px}
.rbox{background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:8px}.rbox h3{margin:2px 0 8px;font-size:13px;color:var(--mut);font-weight:500}
#insights li{margin:5px 0}
.sel-tools{display:flex;gap:4px;align-items:center}
button{touch-action:manipulation}.menu{max-width:calc(100vw - 8px);overflow:auto}
#fab,#selFloat,#sideClose{display:none}
/* ---------- TradingView look ---------- */
:root{--bg:#131722;--panel:#131722;--panel2:#1e222d;--line:#2a2e39;--txt:#d1d4dc;--mut:#787b86;--acc:#2962ff;--up:#089981;--dn:#f23645;--hov:#2a2e39}
body.light{--bg:#ffffff;--panel:#ffffff;--panel2:#f0f3fa;--line:#e0e3eb;--txt:#131722;--mut:#787b86;--hov:#f0f3fa}
html,body{font:13px/1.4 -apple-system,BlinkMacSystemFont,"Trebuchet MS",Roboto,Ubuntu,sans-serif}
button{background:transparent;border:1px solid transparent;border-radius:4px;padding:4px 8px;color:var(--txt)}
button:hover{background:var(--hov);border-color:transparent}
body.light button:hover{border-color:transparent}
select,input{background:var(--panel2);border:1px solid var(--line);border-radius:4px}
select:hover,input:hover{border-color:var(--mut)}
button.on{background:var(--acc);border-color:var(--acc);color:#fff}button.on:hover{background:#1e53e5}
button.buy{background:#2962ff;border-color:#2962ff;color:#fff}button.buy:hover{background:#1e53e5}
button.sell{background:#f23645;border-color:#f23645;color:#fff}button.sell:hover{background:#d42e3b}
#top{height:40px;gap:2px;background:var(--panel);border-bottom:1px solid var(--line);padding:0 6px}
#top button,#top select{height:30px;padding:0 8px}
#top select{background:transparent;border-color:transparent;cursor:pointer}#top select:hover{background:var(--hov)}
#top .sep{height:22px;margin:0 6px;background:var(--line)}
#clock{font-weight:600;padding:0 6px}
#live{font-weight:600;font-size:10px;letter-spacing:.04em}
#main{height:calc(100% - 40px)}
#tools{width:48px;gap:2px;padding-top:6px;background:var(--panel)}
#tools button{width:38px;height:38px;padding:0;display:flex;align-items:center;justify-content:center;color:var(--txt);border-radius:4px}
#tools button svg{width:28px;height:28px;display:block}
#tools button.on{background:rgba(41,98,255,.16);color:var(--acc);border-color:transparent}
#tools hr{width:30px;border:none;border-top:1px solid var(--line);margin:4px 0}
#tools .tgrp{position:relative}#tools .tgrp:after{content:"";position:absolute;right:3px;bottom:3px;border:3px solid transparent;border-right-color:var(--mut);border-bottom-color:var(--mut)}
#grid{gap:1px;background:var(--line)}
.cell.active{outline:1px solid var(--acc);outline-offset:-1px}
.chead{position:absolute;left:6px;top:4px;z-index:5;height:auto;border:none;background:transparent;gap:6px;pointer-events:auto;max-width:calc(100% - 80px)}
.chead .sym{font-weight:600;font-size:13px;color:var(--txt)}
.chead select{background:transparent;border:none;font-weight:600;font-size:13px;color:var(--txt);padding:1px 2px;cursor:pointer}
.chead select:hover{background:var(--hov)}
.chead .ohlc{color:var(--mut);font-size:12px;white-space:nowrap}.chead .ohlc b{font-weight:500}
#bottom{background:var(--panel)}
#bottom .tabs{padding:0 6px;height:36px}#bottom .tabs button{height:36px;border-radius:0;color:var(--mut);font-weight:500}
#bottom .tabs button.on{color:var(--txt);background:transparent;border:none;border-bottom:2px solid var(--acc)}
th{background:var(--panel);color:var(--mut);font-weight:400}
#side{background:var(--panel)}#side h4{color:var(--mut);font-weight:600}
.seg button{border:1px solid var(--line);background:var(--panel2)}.seg button.on{background:var(--acc);border-color:var(--acc)}
.chips label{background:var(--panel2)}
.menu{background:var(--panel);border:1px solid var(--line);box-shadow:0 2px 12px rgba(0,0,0,.35);border-radius:6px}
.menu div:hover{background:var(--hov)}
.menu .sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:8px;vertical-align:-1px}
.modal .box,.fpanel{background:var(--panel);border-color:var(--line)}
.card,.rbox{background:var(--panel2);border-color:var(--line)}
#bSess{font-weight:600;min-width:46px}
#liveView{display:none!important}
/* Tradier (live) mode reuses the main screen: same charts, drawing tools, indicators, markers and chart settings */
body.live .replayOnly,body.live #top>.sep,body.live #bottom,body.live #side,body.live #fab,body:not(.live) .liveOnly{display:none!important}
body.live #lvSug{position:fixed}   /* the top bar scrolls sideways on small screens; keep the list outside it */
#top .lvTop{height:auto;border:none;padding:0;background:none;flex:0 1 auto;overflow:visible}
#lvInt{display:none!important}
body.live #top .lvTitle{display:none}body.live #top #lvSym{width:110px}body.live #top .lvQuote .k:first-of-type{display:none}
body.live #top #lvConn{max-width:150px;overflow:hidden;text-overflow:ellipsis}
#lcLegs table{width:100%;border-collapse:collapse;font-size:12px}#lcLegs td,#lcLegs th{padding:3px 6px;border-bottom:1px solid var(--line);text-align:right}#lcLegs td:first-child,#lcLegs th:first-child,#lcLegs td:nth-child(2),#lcLegs th:nth-child(2){text-align:left}
tr.lvGrp td{background:var(--panel2);font-weight:600}tr.lvInGrp td:first-child{padding-left:18px}
.chead .symSel{background:transparent;border:none;color:var(--txt);font-weight:700;font-size:inherit;padding:0 2px;max-width:150px}.chead .symSel option{color:#000}
.chead .cnote{color:var(--mut);font-size:11px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
body.live .chead .sym{cursor:pointer;text-decoration:underline dotted}
.lvTop{height:44px;display:flex;align-items:center;gap:6px;padding:0 8px;border-bottom:1px solid var(--line);background:var(--panel);white-space:nowrap;overflow-x:auto}
.lvTop .sep{width:1px;height:22px;background:var(--line);margin:0 4px}.lvTitle{font-size:14px}
.lvBadge{font-size:11px;padding:2px 8px;border-radius:10px;background:var(--panel2);color:var(--mut)}.lvBadge.ok{background:#08998133;color:#089981}
.lvSymBox{position:relative}#lvSym{width:230px;font-weight:600;text-transform:uppercase}
#lvSug{position:absolute;left:0;top:30px;min-width:340px;max-height:320px;overflow:auto;background:var(--panel);border:1px solid var(--line);border-radius:6px;box-shadow:0 2px 12px rgba(0,0,0,.35);padding:4px;z-index:46}
#lvSug div{padding:5px 10px;border-radius:4px;cursor:pointer}#lvSug div:hover{background:var(--hov)}
.lvQuote{font-size:13px}.lvQuote b{font-size:15px}
.lvMain{flex:1;display:flex;min-height:0}
.lvLeft{flex:1;display:flex;flex-direction:column;min-width:0}#lvChart{flex:1;min-height:0;position:relative}
#lvNote{position:absolute;left:50%;top:40%;transform:translate(-50%,-50%);z-index:5;color:var(--mut);text-align:center;pointer-events:none}
.lvAcct{height:210px;border-top:1px solid var(--line);display:flex;flex-direction:column}
.lvAcct .tabs{display:flex;gap:2px;padding:0 6px;height:34px;align-items:center;border-bottom:1px solid var(--line)}
.lvAcct .tabs button{border-radius:0;color:var(--mut)}.lvAcct .tabs button.on{background:transparent;color:var(--txt);border:none;border-bottom:2px solid var(--acc)}
#lvTab{flex:1;overflow:auto}
/* chart reset / latest buttons (replay + live) */
.chartBtns{position:absolute;right:70px;bottom:34px;z-index:6;display:flex;gap:4px;opacity:.55;transition:opacity .15s}
.chartBtns:hover{opacity:1}.chartBtns button{width:28px;height:28px;padding:0;border-radius:50%;background:var(--panel2);border:1px solid var(--line);font-size:14px}
/* OptionAlpha-style New Position panel */
#ocTable th{background:var(--panel)!important}#ocTable tr.h1 th{position:sticky;top:0;z-index:2}#ocTable tr.h2 th{position:sticky;top:27px;z-index:2}
.lvSide.oa{width:460px;border-left:1px solid var(--line);background:var(--panel);overflow:auto;padding:12px 14px}
.oaHead{display:flex;align-items:center;gap:8px;margin-bottom:10px}.oaHead b{font-size:15px;flex:1}
.oaChip{border:1px solid var(--line);border-radius:4px;padding:3px 8px;font-size:12px;background:var(--panel2)}
.oaRow3{display:grid;grid-template-columns:70px 1fr 1.15fr;gap:8px;align-items:end;margin-bottom:10px}
.oaL{font-size:11px;color:var(--mut);margin-bottom:3px}.oaSym{border:1px solid var(--line);border-radius:4px;padding:5px 8px;font-weight:600}
.oaRow3 select{width:100%}
.oaExp{display:flex;align-items:center;border:1px solid var(--line);border-radius:4px}.oaExp select{border:none;flex:1;min-width:0;background:transparent}
.oaExp button{padding:2px 6px;border-radius:0}
.oaLegs{display:flex;flex-wrap:wrap;gap:8px 14px;padding-bottom:10px;border-bottom:1px solid var(--line)}
.oaLeg .oaL{text-transform:uppercase;letter-spacing:.03em}
.oaStep{display:flex;align-items:center;border:1px solid var(--line);border-radius:4px;overflow:hidden}
.oaStep button{padding:3px 8px;border-radius:0;color:var(--mut)}.oaStep input,.oaStep select{border:none;width:72px;text-align:center;background:transparent;font-weight:600}
.oaLeg.short select{color:#f23645}.oaLeg.long select{color:#089981}
.oaStats{display:grid;grid-template-columns:1fr 1fr;gap:4px 18px;padding:10px 0;font-size:12.5px}
.oaStats div{display:flex;justify-content:space-between;gap:6px}.oaStats span{color:var(--mut)}
.oaStats .pill{padding:0 5px;border-radius:3px;font-weight:600}.pill.g{background:#08998122;color:#089981}.pill.r{background:#f2364522;color:#f23645}
.oaPay{height:190px;position:relative;border-bottom:1px solid var(--line);margin-bottom:8px}#oaCanvas{width:100%;height:100%;display:block}
.oaSec{font-weight:700;margin:6px 0 8px}
.oaGo{display:block;margin:6px auto 4px;width:60%;padding:9px;background:var(--acc);color:#fff;font-weight:600;border-radius:4px}.oaGo:hover{background:#1e53e5}
.oaGo:disabled{opacity:.5}.oaLink{color:var(--acc);font-size:12px}
/* chain modal */
.box.oc{width:min(980px,96vw);padding:10px 14px}.ocHead{display:flex;align-items:center;gap:10px;margin-bottom:6px}
#ocTable{max-height:62vh;overflow:auto}#ocTable table td,#ocTable table th{text-align:center;padding:6px 8px;font-size:12.5px}
#ocTable th.grp{font-size:13px;color:var(--txt);font-weight:600}#ocTable td.k{font-weight:600;background:var(--panel2)}
#ocTable td.q{cursor:pointer}#ocTable td.q:hover{outline:1px solid var(--acc)}#ocTable td.itm{color:var(--mut)}
#ocTable tr.lp td{text-align:center;font-weight:600;color:var(--mut);background:var(--panel)}#ocTable tr.lp b{color:#089981}
#ocTable .badge{display:inline-block;border:1px solid #089981;color:#089981;border-radius:3px;padding:0 4px;font-size:11px;margin-right:3px}
#ocTable .badge.s{border-color:#f23645;color:#f23645}
@media (max-width: 820px){.lvMain{flex-direction:column}.lvSide.oa{width:auto;border-left:none;border-top:1px solid var(--line);max-height:55dvh}.lvAcct{height:150px}#lvSym{width:150px}}
/* collapsible panels (order panel, positions panel, Tradier panels) */
.colBtn{border:none!important;background:none!important;color:var(--mut)!important;cursor:pointer;padding:0 8px!important;font-size:14px;line-height:1;flex:none}
.colBtn:hover{color:var(--txt)!important}
#bottom.col,.lvAcct.col{height:auto!important}
#bottom.col>:not(.tabs),.lvAcct.col>:not(.tabs){display:none!important}
@media (min-width: 821px){
  #side,.lvSide.oa{position:relative}
  #side>.colBtn,.lvSide.oa>.colBtn{position:absolute;top:8px;right:6px;z-index:2}
  #side.col,.lvSide.oa.col{width:30px!important;min-width:30px;padding:0!important;overflow:hidden}
  #side.col>:not(.colBtn),.lvSide.oa.col>:not(.colBtn){display:none!important}
  #side.col>.colBtn,.lvSide.oa.col>.colBtn{position:static;width:30px;height:100%;padding:10px 0!important;writing-mode:vertical-rl;display:block}
}
@media (max-width: 820px){
  #side>.colBtn{display:none}
  .lvSide.oa{position:relative}.lvSide.oa>.colBtn{position:absolute;top:10px;right:8px}
  .lvSide.oa.col{max-height:none;height:auto;padding:6px 12px}
  .lvSide.oa.col>:not(.colBtn){display:none!important}.lvSide.oa.col>.colBtn{position:static;width:100%;text-align:left}
}
@media (max-width: 820px){
  html,body{height:100dvh}
  button,select,input{font-size:14px}
  #top{height:46px;gap:4px;padding:0 4px}#top .sep{margin:0 1px}#clock{min-width:auto;font-size:12px}
  #main{flex-direction:column;height:calc(100% - 46px)}
  #tools{width:100%;height:44px;flex:none;flex-direction:row;padding:4px;gap:4px;border-right:none;border-bottom:1px solid var(--line);overflow-x:auto}
  #tools hr{display:none}#tools button{flex:none;width:38px;height:34px}#tools input[type=color]{flex:none}
  #center{flex:1;min-height:0;position:relative}
  #bottom{height:150px}#bottom .tabs{overflow-x:auto;white-space:nowrap}#acct{gap:10px;font-size:11px}
  #side{position:fixed;left:0;right:0;bottom:0;width:auto;max-height:80dvh;z-index:30;border-left:none;border-top:1px solid var(--line);
        border-radius:14px 14px 0 0;transform:translateY(105%);transition:transform .2s;box-shadow:0 -8px 24px #0006;padding:10px 12px 24px}
  #side.open{transform:none}
  #sideClose{display:block;position:absolute;right:10px;top:8px}
  #fab{display:flex;position:absolute;right:62px;bottom:196px;z-index:29;gap:6px}
  #fab button{padding:10px 14px;font-weight:700;border-radius:22px;box-shadow:0 4px 12px #0007}
  #selFloat.show{display:flex;position:absolute;left:8px;top:40px;z-index:29;gap:6px}
  #selFloat button{padding:10px 12px;border-radius:22px;box-shadow:0 4px 12px #0007}
  .modal .box{min-width:0;width:94vw;padding:14px}.row label{width:64px}
  #toast{bottom:auto;top:100px}
  .chead{height:30px}
}
</style></head><body>
<div id="top">
  <span id="clock">—</span><span id="live"></span><span class="sep"></span>
  <button id="bBack" title="Back one candle (←)">◀</button>
  <button id="bPlay" title="Play / pause (Space)">▶</button>
  <button id="bFwd" title="Forward one candle (→)">▶|</button>
  <select id="stepTf" title="Step size"><option value="chart">step: active chart</option></select>
  <select id="speed" title="Play speed"><option value="1000">1x</option><option value="500" selected>2x</option><option value="250">4x</option><option value="100">10x</option><option value="30">max</option></select>
  <button id="bLive" title="Return to latest replay time">⏭ Live</button>
  <span class="sep"></span>
  <button id="bGoto">Go to ▾</button>
  <button id="bRand" title="Jump to a random trading day – backtest across different market conditions">🎲 Random</button>
  <span class="sep"></span>
  <button id="bSess" title="Session: ETH = extended (all hours), RTH = regular 09:30–16:00 ET">ETH</button>
  <select id="layout" title="Layout"><option value="1">▣ 1 chart</option><option value="2h">◫ 2 side</option><option value="2v">⊟ 2 stacked</option><option value="3">◧ 1+2</option><option value="4">⊞ 4 grid</option></select>
  <button id="bInd">Indicators ▾</button>
  <button id="bDays" title="Daily separators + high/low lines on/off">Day H/L</button>
  <button id="bMarkers">Markers ▾</button>
  <button id="bCmp" title="Load other symbols to compare with (e.g. ES vs NQ for SMT)">⇄ Compare</button>
  <button id="bTheme" title="Light / dark mode">☀</button>
  <button id="bMag" title="HTF candle magnifier – big higher-timeframe candles on the right of the chart">🔍 HTF</button>
  <button id="bSettings">⚙ Chart</button>
  <span class="sep"></span>
  <button id="bData" title="Download new 1-minute data from Dukascopy and save it to CSV">📥 Data</button>
  <button id="bLiveTr" title="Live trading on the Tradier sandbox (paper money)">📡 Tradier</button>
  <button id="bInsight" title="Evaluate a trade idea">💡 Insight</button>
  <button id="bFinal" class="on">🏁 Finalize</button>
</div>
<div id="main">
  <div id="tools">
    <button data-tool="cursor" class="on" title="Select / move (Esc)">➤</button>
    <button data-tool="hline" title="Horizontal line (H)">―</button>
    <button data-tool="hray" title="Horizontal ray (R)">⟶</button>
    <button data-tool="trend" title="Trend line (T)">╱</button>
    <button data-tool="ray" title="Ray">↗</button>
    <button data-tool="vline" title="Vertical line">│</button>
    <button data-tool="rect" title="Rectangle (B)">▭</button>
    <button data-tool="fib" title="Fibonacci retracement (F)">ƒ</button>
    <button data-tool="long" title="Long position (L)" style="color:var(--up)">⬆</button>
    <button data-tool="short" title="Short position (S)" style="color:var(--dn)">⬇</button>
    <button data-tool="text" title="Text">T</button>
    <button data-tool="ict" title="ICT / SMC tools: BOS, iBOS, MSS, CHoCH, liquidity, FVG, order block, breaker…">ICT</button>
    <hr style="width:26px;border-color:var(--line)">
    <button id="bMagnet" title="Magnet: snap to OHLC">🧲</button>
    <input type="color" id="drawColor" value="#2962ff" title="Drawing color">
    <button id="bDelAll" title="Delete all drawings">🗑</button>
  </div>
  <div id="center">
    <div id="grid"></div>
    <div id="fab"><button class="sell" id="fSell">SELL</button><button class="buy" id="fBuy">BUY</button><button class="on" id="fTrade">☰ Trade</button></div>
    <div id="selFloat"></div>
    <div id="bottom">
      <div class="tabs">
        <button data-tab="pos" class="on">Positions</button><button data-tab="ord">Orders</button><button data-tab="hist">History</button><button data-tab="log">Log</button>
        <div id="acct"></div>
        <button class="colBtn" data-col="bottom" data-name="Positions panel"></button>
      </div>
      <div id="tabbody"></div>
    </div>
  </div>
  <div id="side">
    <button class="colBtn" data-col="side" data-name="Order panel"></button>
    <button id="sideClose">✕</button>
    <h4>Quick order <span class="k" id="tradeSym" style="font-weight:400"></span></h4>
    <div class="row"><label>Risk %</label><input id="qRisk" type="number" step="0.1" value="1"><label style="width:auto">SL pts</label><input id="qSl" type="number" step="0.5" value="10"></div>
    <div class="row"><label>R:R</label><input id="qRR" type="number" step="0.1" value="2"><label style="width:auto">Tag</label><input id="qTag" placeholder="setup"></div>
    <div class="qrow"><button class="sell" id="qSell">SELL<small id="qBid">—</small></button><button class="buy" id="qBuy">BUY<small id="qAsk">—</small></button></div>
    <h4>Order ticket</h4>
    <div class="seg" id="tSide"><button data-v="buy" class="on">Buy</button><button data-v="sell">Sell</button></div>
    <div class="seg" id="tType" style="margin-top:4px"><button data-v="market" class="on">Market</button><button data-v="limit">Limit</button><button data-v="stop">Stop</button></div>
    <div class="row" id="tPriceRow"><label>Price</label><input id="tPrice" type="number" step="0.01"></div>
    <div class="row"><label>Size by</label><select id="tSizeMode"><option value="risk">Risk %</option><option value="units">Units</option></select><input id="tSize" type="number" step="0.1" value="1"></div>
    <div class="row"><label>Stop loss</label><input id="tSl" type="number" step="0.01" placeholder="price"><input id="tSlPts" type="number" step="0.5" placeholder="pts"></div>
    <div class="row"><label>Take profit</label><input id="tTp" type="number" step="0.01" placeholder="price"><input id="tTpPts" type="number" step="0.5" placeholder="pts"></div>
    <div class="row"><label>Setup tag</label><input id="tTag" placeholder="e.g. Silver Bullet FVG"></div>
    <div class="chips" id="tConf"></div>
    <div class="row"><label>Notes</label><input id="tNotes"></div>
    <div id="tInfo" style="color:var(--mut);font-size:12px;margin-top:4px"></div>
    <button class="big buy" id="tPlace">Place order</button>
    <h4>Selected drawing</h4>
    <div id="selInfo" style="color:var(--mut);font-size:12px">Click a drawing to select it. Del = delete.</div>
  </div>
</div>
<div id="toast"></div>
<div id="offline" style="display:none;position:fixed;top:0;left:0;right:0;z-index:70;background:#b71c1c;color:#fff;padding:10px 14px;font-weight:600;text-align:center">
  ⚠ The simulator isn't responding. On a phone: switch back to Pydroid and check the script is still running (tap ▶ again if it stopped, then Resume). Buttons work again as soon as it's back.</div>
<div id="startModal" class="modal"><div class="box">
  <h2>Start replay session</h2>
  <div id="dataInfo" style="color:var(--mut);margin-bottom:8px"></div>
  <div class="row"><label>Symbol</label><select id="sFile" title="1-minute CSV files found next to your data / the script"></select></div>
  <div class="row"><label>Timeframe</label><select id="sTf"></select><span class="k" style="flex:1">main chart (others keep theirs)</span></div>
  <div class="row"><label>Start (ET)</label><input id="sDate" type="datetime-local"></div>
  <div class="row"><label>Balance $</label><input id="sBal" type="number" value="100000"></div>
  <div class="row"><label>Spread pts</label><input id="sSpread" type="number" step="0.1" value="0.4"><label>$ / point</label><input id="sPv" type="number" step="0.1" value="1"></div>
  <div class="row"><label>Commission</label><input id="sComm" type="number" step="0.01" value="0"><span style="color:var(--mut);font-size:11px">$ per unit per side</span></div>
  <button class="big on" id="sGo">Start</button>
  <button class="big hidden" id="sResume"></button>
</div></div>
<div id="insightModal" class="fpanel hidden"><div>
  <div id="insHead" style="display:flex;align-items:center;cursor:move"><h2 style="flex:1;margin:0;font-size:16px">💡 Trade insight</h2><button id="insClose">✕</button></div>
  <div class="k" style="margin:4px 0 8px">Drag the <b>entry</b>, <b>stop</b> and <b>target</b> handles of the position box on the chart, or type values below. Drag this panel by its title.</div>
  <div class="seg" id="insSide"><button data-v="long" class="on">Long</button><button data-v="short">Short</button></div>
  <div class="row"><label>Entry</label><input id="insEntry" type="number" step="0.01"></div>
  <div class="row"><label>Stop loss</label><input id="insSl" type="number" step="0.01"><input id="insSlPts" type="number" step="0.5" placeholder="pts"></div>
  <div class="row"><label>Take profit</label><input id="insTp" type="number" step="0.01"><input id="insTpPts" type="number" step="0.5" placeholder="pts"></div>
  <div class="row"><label>Setup TF</label><select id="insTf"><option>1m</option><option>2m</option><option>3m</option><option selected>5m</option><option>15m</option><option>30m</option><option>1H</option></select><span class="k" style="flex:2">stop/target scaled to this TF's ATR; Find setup checks every candle close</span></div>
  <div class="row"><label>Expires</label><select id="insExp"><option value="session">16:00 ET (NY close)</option><option value="day">End of trading day (18:00)</option><option value="3d">3 days</option></select></div>
  <div class="row"><label>History</label><input id="insLb" type="number" value="250"><span class="k">days back</span><input id="insWin" type="number" value="60"><span class="k">± min</span></div>
  <div class="row"><span id="insRR" class="k" style="flex:1"></span><label class="k" style="width:auto"><input type="checkbox" id="insLive" checked> auto-update</label><button class="on" id="insGo">Evaluate</button></div>
  <details id="fsBox" style="margin:6px 0;border:1px solid var(--line);border-radius:6px;padding:6px 8px"><summary style="cursor:pointer;font-weight:600">🔎 Find setup</summary>
    <div class="k" style="margin:4px 0">Walks forward from the current replay time and stops at the first moment where a trade idea meets your criteria. Each moment is judged only with data available then.</div>
    <div class="row"><label>Prob. ≥</label><input id="fsP" type="number" value="60" min="5" max="95"><span class="k">%</span><label style="width:auto">R:R ≥</label><input id="fsRR" type="number" step="0.1" value="1"></div>
    <div class="row"><label>Setup TF</label><select id="fsTf"><option value="Any">Any (all TFs)</option><option>1m</option><option>2m</option><option>3m</option><option selected>5m</option><option>15m</option><option>30m</option><option>1H</option></select><span class="k" style="flex:2">checks every candle close of this TF</span></div>
    <div class="row"><label>Direction</label><select id="fsSide"><option value="both">Long or short</option><option value="long">Long only</option><option value="short">Short only</option></select><label style="width:auto">Days</label><input id="fsDays" type="number" value="5"></div>
    <div class="row"><label class="k" style="width:auto"><input type="checkbox" id="fsKZ" checked> Killzones only (London, NY AM, NY PM)</label><span style="flex:1"></span><button class="on" id="fsGo">Find next setup</button></div>
    <div id="fsStatus" class="k"></div>
  </details>
  <div id="insRes"></div>
</div></div>
<div id="settingsModal" class="modal hidden"><div class="box">
  <h2>Chart appearance</h2>
  <div id="setRows"></div>
  <div class="row" style="margin-top:10px"><button id="setDefault">Reset defaults</button><span style="flex:1"></span><button class="on" id="setClose">Done</button></div>
</div></div>
<div id="results" class="hidden"></div>
<div id="liveView" class="hidden">
  <div class="lvTop">
    <b class="lvTitle">📡 Live · Tradier sandbox</b><span id="lvConn" class="lvBadge">not connected</span>
    <span class="sep"></span>
    <div class="lvSymBox"><input id="lvSym" placeholder="Symbol – AAPL, SPY, SPX, QQQ…" autocomplete="off"><div id="lvSug" class="hidden"></div></div>
    <select id="lvInt" title="Interval"><option value="1min">1m</option><option value="5min" selected>5m</option><option value="15min">15m</option><option value="daily">D</option><option value="weekly">W</option></select>
    <span id="lvQuote" class="lvQuote"></span>
    <span style="flex:1"></span>
    <button id="lvRefresh" title="Refresh now">⟳</button>
    <button id="lvKey">🔑 Connect</button>
    <button id="lvBack">← Replay</button>
  </div>
  <div class="lvMain">
    <div class="lvLeft">
      <div id="lvChart"><div class="chartBtns"><button class="cbReset" title="Reset chart: auto-scale and jump to latest (Alt+R)">⟲</button><button class="cbLatest" title="Scroll to latest bar">»</button></div><div id="lvNote"></div></div>
      <div class="lvAcct">
        <div class="tabs"><button data-lt="bal" class="on">Balances</button><button data-lt="pos">Positions</button><button data-lt="ord">Orders</button><button data-lt="rules">Close rules</button>
          <span class="k" style="margin-left:auto">Sandbox = paper money · Tradier sandbox data is 15-min delayed (real-time needs a production token)</span><button class="colBtn" data-col="lvacct" data-name="Account panel"></button></div>
        <div id="lvTab"></div>
      </div>
    </div>
    <div class="lvSide oa">
      <button class="colBtn" data-col="lvside" data-name="New position panel"></button>
      <div class="oaHead"><b>New Position</b><span class="oaChip" id="oaChip">—</span></div>
      <div class="oaRow3">
        <div><div class="oaL">Symbol</div><div class="oaSym" id="oaSym">—</div></div>
        <div><div class="oaL">Strategy</div><select id="oaStrat"></select></div>
        <div id="oaExpBox"><div class="oaL">Expiration</div><div class="oaExp"><button id="oaExpPrev">◂</button><select id="oaExp"></select><button id="oaExpNext">▸</button><button id="oaChainBtn" title="Option chain">▦</button></div></div>
      </div>
      <div id="oaLegs" class="oaLegs"></div>
      <div id="oaStats" class="oaStats"></div>
      <div id="oaPay" class="oaPay"><canvas id="oaCanvas"></canvas></div>
      <div class="oaSec">Order Details</div>
      <div class="oaRow3">
        <div><div class="oaL" id="oaQtyL">Quantity</div><div class="oaStep"><button data-st="qty" data-d="-1">−</button><input id="oaQty" value="1"><button data-st="qty" data-d="1">+</button></div></div>
        <div id="oaPxBox"><div class="oaL" id="oaPxL">Final Price</div><div class="oaStep"><button data-st="px" data-d="-1">−</button><input id="oaPx" value=""><button data-st="px" data-d="1">+</button></div></div>
        <div><div class="oaL" title="SmartPricing walks a limit order from your price toward the natural price in steps">SmartPricing ⓘ</div>
          <select id="oaSmart"><option value="normal" title="up to 4 prices, 10 s each">Normal</option><option value="fast" title="up to 3 prices, 5 s each">Fast</option><option value="patient" title="up to 5 prices, 20 s each">Patient</option>
            <option value="off" title="1 limit price">Off</option><option value="market" title="send a market order">Market</option><option value="day" title="1 limit price, good till end of day">Day</option></select></div>
      </div>
      <button id="oaGo" class="oaGo">Place Trade</button>
      <div class="row" style="justify-content:center"><button id="oaPrev" class="oaLink">Preview with Tradier</button></div>
      <div id="lvMsg" class="k" style="margin-top:6px;white-space:pre-wrap"></div>
      <div class="k" style="margin-top:10px">Tradier's API covers US stocks, ETFs and equity/index options (SPX, XSP, NDX…). Futures, forex and metals aren't available through it – use proxies such as GLD/SLV, UUP/FXE or SPY/QQQ/IWM.</div>
    </div>
  </div>
</div>
<div id="ocModal" class="modal hidden"><div class="box oc">
  <div class="ocHead"><button id="ocUp" class="oaLink">▴ higher strikes</button><b id="ocTitle"></b><span style="flex:1"></span><button id="ocClose">✕</button></div>
  <div id="ocTable"></div>
  <button id="ocDown" class="oaLink">▾ lower strikes</button>
  <div class="k">Click an <b>ask</b> to buy or a <b>bid</b> to sell – it fills the matching leg of the strategy (or adds a leg in Custom).</div>
</div></div>
<div id="dlModal" class="modal hidden"><div class="box" style="width:620px">
  <h2>📥 Download 1-minute data (Dukascopy)</h2>
  <div class="k" style="margin-bottom:8px">Runs <code>npx dukascopy-node</code> on this computer (needs Node.js 20+) and merges the bars into the CSV below. Time points that already exist are <b>rewritten</b> with the new data; everything else is kept.</div>
  <div class="row"><label>Instrument</label><input id="dlInst" list="dlSyms" placeholder="usa500idxusd or e.g. nasdaq 100"><datalist id="dlSyms"></datalist><label style="width:auto">Price</label><select id="dlPrice" style="flex:0 0 80px" title="mid = average of bid and ask (Dukascopy serves only bid/ask, so both are downloaded)"><option>mid</option><option>bid</option><option>ask</option></select></div>
  <div class="row"><label>From</label><input id="dlFrom" type="date"><label style="width:auto">To</label><input id="dlTo" type="date"></div>
  <div class="row"><label>Save to</label><input id="dlTarget" placeholder="CSV path (blank = <instrument>-m1-bid.csv next to the current file)"></div>
  <div class="row"><label class="k" style="width:auto"><input type="checkbox" id="dlAuto" checked> Load into the simulator when finished</label></div>
  <div class="row"><span id="dlState" class="k" style="flex:1"></span><button id="dlStop" class="hidden">Stop</button><button id="dlLoad" class="hidden">Load now</button><button id="dlClose">Close</button><button class="on" id="dlGo">Download</button></div>
  <pre id="dlLog" style="height:180px;overflow:auto;background:var(--panel2);border:1px solid var(--line);border-radius:4px;padding:6px;font-size:11px;white-space:pre-wrap;margin:6px 0 0"></pre>
  <div class="k">Examples: usa500idxusd (S&amp;P 500), usatechidxusd (Nasdaq 100), usa30idxusd (Dow), xauusd (gold), eurusd. Times are saved in UTC (epoch ms) – the simulator converts to ET.</div>
</div></div>
<div id="lcModal" class="modal hidden"><div class="box" style="width:600px;max-width:96vw">
  <h2 id="lcTitle">Close position</h2>
  <div id="lcLegs"></div>
  <div class="row" style="margin-top:8px"><label id="lcQtyL">Quantity</label><input id="lcQty" type="number" min="1" step="1" style="width:90px"><span class="k" id="lcQtyMax"></span></div>
  <div class="row"><label>Order</label><div class="seg" id="lcType" style="width:200px"><button data-v="market" class="on">Market</button><button data-v="limit">Limit</button></div></div>
  <div class="row hidden" id="lcPxRow"><label>Limit price</label><input id="lcPx" type="number" step="0.01" min="0" style="width:90px"><select id="lcCD" style="width:auto"><option value="credit">credit – you receive</option><option value="debit">debit – you pay</option></select></div>
  <div class="k" id="lcEst" style="margin:6px 0"></div>
  <div class="k" id="lcMsg" style="white-space:pre-wrap;min-height:16px"></div>
  <div class="row" style="margin-top:8px"><button id="lcRule" title="Close automatically on take profit, stop loss, a price level or after a set time">⏱ Close on a condition…</button><span style="flex:1"></span></div>
  <div class="row" style="margin-top:4px"><button id="lcPreview">Preview with Tradier</button><span style="flex:1"></span><button id="lcCancel">Cancel</button><button class="on" id="lcSend">Send close order</button></div>
</div></div>
<div id="rlModal" class="modal hidden"><div class="box" style="width:560px;max-width:96vw">
  <h2 id="rlTitle">Close rule</h2>
  <div class="k" id="rlNow" style="margin-bottom:8px"></div>
  <div class="k" style="margin-bottom:6px">Fill in any conditions you want – the position is closed as soon as <b>one</b> of them is met. Leave a box empty to skip it.</div>
  <div class="row"><label style="width:190px">Take profit when P&amp;L ≥ $</label><input id="rlTp" type="number" step="1" min="0" style="width:110px"></div>
  <div class="row"><label style="width:190px">Stop loss when P&amp;L ≤ −$</label><input id="rlSl" type="number" step="1" min="0" style="width:110px"></div>
  <div class="row"><label style="width:190px" id="rlUaL">Close if price rises to ≥</label><input id="rlUa" type="number" step="0.01" style="width:110px"></div>
  <div class="row"><label style="width:190px" id="rlUbL">Close if price falls to ≤</label><input id="rlUb" type="number" step="0.01" style="width:110px"></div>
  <div class="row"><label style="width:190px">Time</label><select id="rlTime" style="width:auto"><option value="">no time limit</option><option value="hold">hold for …</option><option value="at">close at date/time (ET)</option></select>
    <span id="rlHoldBox" class="hidden"><input id="rlHoldN" type="number" min="1" step="1" style="width:70px"><select id="rlHoldU" style="width:auto"><option value="1">minutes</option><option value="60" selected>hours</option><option value="1440">days</option></select></span>
    <input id="rlAt" type="datetime-local" class="hidden" style="width:auto"></div>
  <div class="row"><label style="width:190px">Close with</label><div class="seg" id="rlType" style="width:180px"><button data-v="market" class="on">Market</button><button data-v="limit">Limit</button></div></div>
  <div class="row hidden" id="rlPxRow"><label style="width:190px">Limit price</label><input id="rlPx" type="number" step="0.01" min="0" style="width:110px"><select id="rlCD" style="width:auto"><option value="credit">credit – you receive</option><option value="debit">debit – you pay</option></select></div>
  <div class="k" style="margin-top:6px">Checked by the app's server every 5–10 s while it is running (also with this page closed). Orders are day orders, so a rule that fires while the market is closed may be rejected or wait for the open.</div>
  <div class="k neg" id="rlMsg" style="min-height:16px;margin-top:6px"></div>
  <div class="row" style="margin-top:8px"><button id="rlDel" class="hidden">Delete rule</button><span style="flex:1"></span><button id="rlCancel">Cancel</button><button class="on" id="rlSave">Save rule</button></div>
</div></div>
<div id="jrModal" class="modal hidden"><div class="box" style="width:560px;max-width:96vw">
  <h2 id="jrTitle">Trade journal</h2>
  <div class="k" id="jrInfo" style="margin-bottom:8px"></div>
  <textarea id="jrNotes" rows="8" style="width:100%;box-sizing:border-box;resize:vertical" placeholder="Why did you take it? What did you see (sweep, MSS, FVG…)? How did you manage it? What would you do differently?"></textarea>
  <div class="row" style="margin-top:8px;flex-wrap:wrap;gap:8px">
    <label style="width:auto">Grade</label><select id="jrGrade" style="width:auto"><option value="">—</option><option>A+</option><option>A</option><option>B</option><option>C</option><option>D</option></select>
    <label style="width:auto">Followed my plan</label><select id="jrPlan" style="width:auto"><option value="">—</option><option>yes</option><option>partly</option><option>no</option></select>
    <label style="width:auto">Emotion</label><select id="jrEmo" style="width:auto"><option value="">—</option><option>calm</option><option>confident</option><option>hesitant</option><option>fomo</option><option>revenge</option><option>fearful</option><option>greedy</option><option>tired</option></select>
  </div>
  <div class="k" style="margin-top:6px">Saved with the trade: shown in History, included in the trades CSV, and grade / plan / emotion get their own breakdowns in 🏁 Finalize.</div>
  <div class="row" style="margin-top:10px"><span style="flex:1"></span><button id="jrCancel">Cancel</button><button class="on" id="jrSave">Save</button></div>
</div></div>
<div id="lvKeyModal" class="modal hidden"><div class="box">
  <h2>Connect Tradier sandbox</h2>
  <div class="k" style="margin-bottom:8px">Paste your <b>sandbox</b> access token (Tradier → API Access → Sandbox). It is saved only on this computer in tradier_config.json next to the script and never shown in the browser again. Orders go to the paper-trading sandbox, not a real account.</div>
  <div class="row"><label>Token</label><input id="lvTok" type="password" autocomplete="off" placeholder="sandbox access token"></div>
  <div class="row"><label>Real-time</label><input id="lvTokRT" type="password" autocomplete="off" placeholder="optional: production token – real-time quotes/charts only"></div>
  <div class="k">The sandbox only serves 15-minute-delayed data. If you have a Tradier brokerage account, paste its <b>production</b> token here: it is used <b>only to read market data</b>; orders still go to the sandbox.</div>
  <div class="row"><label>Account</label><select id="lvAcctSel"></select></div>
  <div class="row"><button id="lvDisc">Disconnect</button><span style="flex:1"></span><button id="lvKeyClose">Close</button><button class="on" id="lvKeyGo">Connect</button></div>
</div></div>

<script>
"use strict";
const LW = LightweightCharts;
const $ = s => document.querySelector(s), $$ = s => [...document.querySelectorAll(s)];
let OFFLINE = false;
function setOffline(on) {
  if (on === OFFLINE) return; OFFLINE = on; $('#offline').style.display = on ? 'block' : 'none';
  if (!on) { try { busy = false; } catch (e) {} }
}
const api = async (path, body, ms = 15000) => {
  const ctl = new AbortController(), tm = setTimeout(() => ctl.abort(), ms);
  let r;
  try { r = await fetch(path, Object.assign({signal: ctl.signal}, body === undefined ? {} : {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)})); }
  catch (e) { setOffline(true); throw new Error('Simulator not responding'); }
  finally { clearTimeout(tm); }
  setOffline(false);
  const j = await r.json(); if (!r.ok) { toast(j.error || 'Error'); throw new Error(j.error); } return j;
};
setInterval(() => { const c = new AbortController(), t = setTimeout(() => c.abort(), 3000);
  fetch('/api/ping', {cache: 'no-store', signal: c.signal}).then(r => setOffline(!r.ok)).catch(() => setOffline(true)).finally(() => clearTimeout(t)); }, 4000);
let CMPL = {trade: {key: '', name: ''}, compare: []};      // trading symbol + loaded compare symbols (replay)
const toast = (m, ms = 2600) => { const t = $('#toast'); t.textContent = m; t.style.display = 'block'; clearTimeout(t._h); t._h = setTimeout(() => t.style.display = 'none', ms); };
const ls = (k, v) => { try { if (v === undefined) return JSON.parse(localStorage.getItem('rs_' + k)); localStorage.setItem('rs_' + k, JSON.stringify(v)); } catch (e) { return null; } };
let SESS = ls('sess') || 'eth', SYMBOL = 'US500', START_FILES = [];
const fmtT = s => { const d = new Date(s * 1000); return d.toISOString().slice(0, 16).replace('T', ' '); };
let HT = 6;     // hit-test tolerance in px (bigger on touch screens)
const MOBILE = () => innerWidth <= 820;
const DOW = ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat'];
let META, DEC = 2;
const fp = x => x == null ? '—' : Number(x).toFixed(DEC);
const money = x => (x < 0 ? '-$' : '$') + Math.abs(x).toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2});
const TFMIN = {'1m': 1, '2m': 2, '3m': 3, '5m': 5, '10m': 10, '15m': 15, '30m': 30, '1H': 60, '2H': 120, '4H': 240, 'D': 1440};

// ---------------------------------------------------------------- appearance
const DEF_STYLE = {bg: '#131722', text: '#b2b5be', grid: '#1e222d', gridOn: true, up: '#089981', down: '#f23645', wickUp: '#089981', wickDown: '#f23645',
  borderUp: '#089981', borderDown: '#f23645', crosshair: '#9598a1', sessions: true, sessAsia: '#7e57c2', sessLondon: '#2962ff', sessNY: '#ff9800', fontSize: 11};
let STYLE = Object.assign({}, DEF_STYLE, ls('styleTV') || {});
const THEMES = {dark: {bg: '#131722', text: '#b2b5be', grid: '#1e222d', crosshair: '#9598a1'}, light: {bg: '#ffffff', text: '#131722', grid: '#f0f3fa', crosshair: '#9598a1'}};
let THEME = ls('theme') || 'dark';
const lightBg = () => { const h = (STYLE.bg || '#000').replace('#', ''); const n = parseInt(h.length === 3 ? h.split('').map(x => x + x).join('') : h.slice(0, 6), 16);
  return (0.299 * (n >> 16 & 255) + 0.587 * (n >> 8 & 255) + 0.114 * (n & 255)) / 255 > 0.5; };
const ink = () => lightBg() ? '#333' : '#ddd';
function setTheme(t, chartToo = true) {
  THEME = t; document.body.classList.toggle('light', t === 'light'); $('#bTheme').textContent = t === 'light' ? '🌙' : '☀'; ls('theme', t);
  if (chartToo) { Object.assign(STYLE, THEMES[t]); if (charts.length) applyStyle(); else ls('styleTV', STYLE); }
}
// session / day markers + trade visibility (global, saved per browser)
const DEF_MK = {daySep: false, dayHL: false, dayStart: '00:00', dayLabels: false, showOpen: true, showClosed: false,
  mno: false, ndog: false, ndogN: 3, nwog: false, nwogN: 3, weekHL: false, dowLabels: false, rthGap: false, gapEdge: 'wick', smt: false, smtRef: 'auto', smtK: 3,
  sess: {asia: {name: 'Asia', start: '20:00', end: '00:00', v: false, hl: false}, london: {name: 'London', start: '02:00', end: '05:00', v: false, hl: false},
         ny: {name: 'New York', start: '09:30', end: '16:00', v: false, hl: false}}};
let MK = Object.assign({}, DEF_MK, ls('markers3') || {}); MK.showClosed = false;   // closed trades always start hidden MK.sess = Object.assign({}, DEF_MK.sess, MK.sess || {});
let UI = {hidden: []};
const isHidden = id => UI.hidden.includes(id);

// ---------------------------------------------------------------- global state
let S = null;             // server state
let T = 0;                // cursor
let charts = [];          // chart objects
let activeIdx = 0;
let drawings = [];
let LIVE = false, RP = null;   // LIVE = Tradier mode on the main screen; RP = replay state kept while it is on
let tool = 'cursor', magnet = false, selected = null, playing = false, busy = false;
let lineDrag = null;      // dragging SL/TP/order price
const CONF = ['Liquidity sweep', 'FVG', 'Order block', 'Breaker', 'MSS / CHoCH', 'Displacement', 'PO3', 'HTF bias', 'Killzone', 'Premium/Discount', 'SMT', 'OTE'];

// ---------------------------------------------------------------- indicators
const IND_DEFS = {
  ema: {name: 'EMA', p: {len: 20}, pane: 0}, sma: {name: 'SMA', p: {len: 50}, pane: 0}, vwap: {name: 'VWAP (daily)', p: {}, pane: 0},
  bb: {name: 'Bollinger', p: {len: 20, mult: 2}, pane: 0}, rsi: {name: 'RSI', p: {len: 14}, pane: 1}, atr: {name: 'ATR', p: {len: 14}, pane: 1},
  macd: {name: 'MACD', p: {fast: 12, slow: 26, sig: 9}, pane: 1}, levels: {name: 'ICT levels (PDH/PDL, Asia, London, Midnight open)', p: {}, pane: -1},
  sessions: {name: 'Session / killzone shading', p: {}, pane: -1},
  distvwap: {name: 'Dist VWAP % (price vs VWAP)', p: {len: 0, tf: ''}, pane: 1}, distema: {name: 'Dist EMA % (price vs EMA)', p: {len: 20, tf: ''}, pane: 1},
  distsma: {name: 'Dist SMA % (price vs SMA)', p: {len: 50, tf: ''}, pane: 1},
};
function indSeries(kind, n, b) {                                   // same maths as the server's Go to search
  const c = b.c, len = +n || 0;
  if (kind === 'ema') return ema(c, Math.max(len, 1));
  if (kind === 'sma') return sma(c, Math.max(len, 1));
  const o = []; let pv = 0, vv = 0, day = null; const tp = [], w = [];
  for (let i = 0; i < c.length; i++) { tp.push((b.h[i] + b.l[i] + c[i]) / 3); w.push(Math.max(b.h[i] - b.l[i], 1e-9)); }
  if (len > 0) { let a = 0, z = 0; for (let i = 0; i < c.length; i++) { a += tp[i] * w[i]; z += w[i]; if (i >= len) { a -= tp[i - len] * w[i - len]; z -= w[i - len]; } o.push(i >= len - 1 ? a / z : null); } return o; }
  for (let i = 0; i < c.length; i++) { const d = Math.floor((b.t[i] + 6 * 3600) / 86400); if (d !== day) { day = d; pv = 0; vv = 0; } pv += tp[i] * w[i]; vv += w[i]; o.push(pv / vv); }
  return o;
}
const distPct = (kind, n, b) => indSeries(kind, n, b).map((v, i) => v ? (b.c[i] / v - 1) * 100 : null);
function distFrame(c, ind) {                                       // dist% on another timeframe, mapped onto this chart's candles
  const tf = ind.p.tf, key = LIVE ? `L|${c.sym}|${tf}|${Math.floor(Date.now() / 15000)}` : `R|${c.sym || ''}|${tf}|${T}|${SESS}`;
  if (!ind.src || ind.src.key !== key) {
    if (!ind.srcPending) {
      ind.srcPending = true;
      const url = LIVE ? `/api/tr/bars?symbol=${encodeURIComponent(c.sym)}&tf=${tf}` : `/api/bars?tf=${tf}&T=${T}&n=1500&sess=${SESS}&sym=${encodeURIComponent(c.sym || '')}`;
      api(url).then(b => { ind.src = {key, b}; refreshInd(c); }).catch(() => {}).finally(() => { ind.srcPending = false; });
    }
    if (!ind.src) return c.bars.t.map(() => null);
  }
  const F = ind.src.b, v = distPct(ind.type.slice(4), ind.p.len, F), fs = (TFMIN[tf] || 1) * 60, cs = (TFMIN[c.tf] || 1) * 60, out = [];
  let j = -1;
  for (let i = 0; i < c.bars.t.length; i++) {                      // a frame candle counts once it has closed by the end of this candle
    const end = c.bars.t[i] + cs;
    while (j + 1 < F.t.length && F.t[j + 1] + fs <= end) j++;
    const last = i === c.bars.t.length - 1 && F.t.length && F.t.at(-1) < end;   // newest candle: use the frame's forming candle
    out.push(last ? v.at(-1) : (j >= 0 ? v[j] : null));
  }
  return out;
}
const ema = (a, n) => { const k = 2 / (n + 1); let o = [], e = null; for (const v of a) { e = e == null ? v : v * k + e * (1 - k); o.push(e); } return o; };
const sma = (a, n) => { let o = [], s = 0; for (let i = 0; i < a.length; i++) { s += a[i]; if (i >= n) s -= a[i - n]; o.push(i >= n - 1 ? s / n : null); } return o; };
function calcInd(ind, b) {
  const c = b.c, n = c.length, out = [];
  const L = (vals, color, w = 1) => out.push({type: 'line', color, w, vals});
  const p = ind.p, col = ind.color;
  if (ind.type === 'ema') L(ema(c, +p.len), col);
  if (ind.type === 'sma') L(sma(c, +p.len), col);
  if (ind.type === 'bb') { const m = sma(c, +p.len), up = [], dn = [];
    for (let i = 0; i < n; i++) { if (m[i] == null) { up.push(null); dn.push(null); continue; } let s = 0; for (let j = i - p.len + 1; j <= i; j++) s += (c[j] - m[i]) ** 2; const sd = Math.sqrt(s / p.len); up.push(m[i] + p.mult * sd); dn.push(m[i] - p.mult * sd); }
    L(m, col); L(up, col); L(dn, col); }
  if (ind.type === 'vwap') { let pv = 0, vv = 0, day = null; const o = [];
    for (let i = 0; i < n; i++) { const d = Math.floor((b.t[i] + 6 * 3600) / 86400); if (d !== day) { day = d; pv = 0; vv = 0; } const tp = (b.h[i] + b.l[i] + c[i]) / 3, v = (b.h[i] - b.l[i]) || 1e-9; pv += tp * v; vv += v; o.push(pv / vv); }
    L(o, col, 2); }
  if (ind.type === 'rsi') { const o = []; let ag = 0, al = 0; const len = +p.len;
    for (let i = 0; i < n; i++) { if (i === 0) { o.push(null); continue; } const ch = c[i] - c[i - 1], g = Math.max(ch, 0), l = Math.max(-ch, 0);
      if (i <= len) { ag += g / len; al += l / len; o.push(i === len ? 100 - 100 / (1 + ag / (al || 1e-9)) : null); } else { ag = (ag * (len - 1) + g) / len; al = (al * (len - 1) + l) / len; o.push(100 - 100 / (1 + ag / (al || 1e-9))); } }
    L(o, col); out.push({type: 'hl', vals: [70, 30]}); }
  if (ind.type === 'atr') { const tr = c.map((x, i) => i ? Math.max(b.h[i] - b.l[i], Math.abs(b.h[i] - c[i - 1]), Math.abs(b.l[i] - c[i - 1])) : b.h[i] - b.l[i]); L(sma(tr, +p.len), col); }
  if (ind.type.startsWith('dist')) { L(ind._vals || distPct(ind.type.slice(4), p.len, b), col, 2); out.push({type: 'hl', vals: [0]}); }
  if (ind.type === 'macd') { const f = ema(c, +p.fast), s = ema(c, +p.slow), m = f.map((x, i) => x - s[i]), sg = ema(m, +p.sig);
    out.push({type: 'hist', vals: m.map((x, i) => x - sg[i])}); L(m, '#2962ff'); L(sg, '#ff6d00'); }
  return out;
}

// ---------------------------------------------------------------- chart creation
function chartOpts() {
  const ln = lightBg() ? '#e0e3eb' : '#2a2e39', lab = lightBg() ? '#131722' : '#363a45';
  return {autoSize: true, layout: {background: {type: 'solid', color: STYLE.bg}, textColor: STYLE.text, fontSize: +STYLE.fontSize, fontFamily: '-apple-system, BlinkMacSystemFont, "Trebuchet MS", Roboto, Ubuntu, sans-serif', panes: {separatorColor: ln}, attributionLogo: false},
    grid: {vertLines: {color: STYLE.grid, visible: STYLE.gridOn}, horzLines: {color: STYLE.grid, visible: STYLE.gridOn}},
    crosshair: {mode: 0, vertLine: {color: STYLE.crosshair, style: 3, labelBackgroundColor: lab}, horzLine: {color: STYLE.crosshair, style: 3, labelBackgroundColor: lab}},
    rightPriceScale: {borderColor: ln}, timeScale: {borderColor: ln, timeVisible: true, secondsVisible: false, rightOffset: 12, barSpacing: 7},
    localization: {priceFormatter: p => p.toFixed(DEC)}};
}
function candleOpts() {
  return {upColor: STYLE.up, downColor: STYLE.down, wickUpColor: STYLE.wickUp, wickDownColor: STYLE.wickDown, borderUpColor: STYLE.borderUp, borderDownColor: STYLE.borderDown,
    priceFormat: {type: 'price', precision: DEC, minMove: 1 / 10 ** DEC}};
}
const LAYOUTS = {'1': [1, 1, 1], '2h': [2, 2, 1], '2v': [2, 1, 2], '3': [3, 2, 2], '4': [4, 2, 2]};
function buildLayout(lay) {
  const prev = LIVE ? (ls('lvCharts') || [{tf: '5m', sym: LV.sym, inds: []}, {tf: '5m', sym: 'QQQ', inds: []}, {tf: '15m', sym: 'IWM', inds: []}, {tf: 'D', sym: 'DIA', inds: []}])
                    : (ls('charts') || [{tf: '15m', inds: []}, {tf: '1H', inds: []}, {tf: '5m', inds: []}, {tf: '4H', inds: []}]);
  charts.forEach(c => { c.cleanup.forEach(f => f()); c.chart.remove(); });
  charts = [];
  const g = $('#grid'); g.innerHTML = '';
  const [n, cols, rows] = LAYOUTS[lay];
  g.style.gridTemplateColumns = `repeat(${cols}, 1fr)`; g.style.gridTemplateRows = `repeat(${rows}, 1fr)`;
  for (let i = 0; i < n; i++) {
    const cfg = prev[i] || {tf: ['15m', '1H', '5m', '4H'][i], inds: []};
    const sym = LIVE ? (cfg.sym || ['SPY', 'QQQ', 'IWM', 'DIA'][i]) : null;
    const cell = document.createElement('div'); cell.className = 'cell';
    if (lay === '3' && i === 0) cell.style.gridRow = '1 / span 2';
    cell.innerHTML = `<div class="chead"><span class="sym" ${LIVE ? 'title="Click, then type a symbol in the search box at the top"' : ''}>${LIVE ? sym : SYMBOL}</span><select class="symSel hidden" title="Symbol shown on this chart (orders always go to the trading symbol)"></select><select class="tfSel">${Object.keys(TFMIN).map(t => `<option ${t === cfg.tf ? 'selected' : ''}>${t}</option>`).join('')}</select><span class="ohlc"></span><span class="cnote"></span></div><div class="cbody"></div>`;
    g.appendChild(cell);
    const body = cell.querySelector('.cbody');
    const chart = LW.createChart(body, chartOpts());
    const cs = chart.addSeries(LW.CandlestickSeries, candleOpts());
    const ov = document.createElement('canvas'); ov.className = 'ov'; body.appendChild(ov);
    const cbx = document.createElement('div'); cbx.className = 'chartBtns'; cbx.innerHTML = '<button class="cbReset" title="Reset chart: auto-scale and jump to latest (Alt+R)">⟲</button><button class="cbLatest" title="Scroll to latest bar">»</button>'; body.appendChild(cbx);
    const c = {i, sym, tf: cfg.tf, cell, body, chart, cs, ov, ctx: ov.getContext('2d'), bars: {t: [], o: [], h: [], l: [], c: []}, inds: [], priceLines: [], loadingOlder: false, prevT: 0, cleanup: []};
    cbx.querySelector('.cbReset').onclick = () => resetChart(c); cbx.querySelector('.cbLatest').onclick = () => c.chart.timeScale().scrollToRealTime();
    charts.push(c);
    (cfg.inds || []).forEach(d => addIndicator(c, d.type, d.p, d.color, false));
    cell.querySelector('.tfSel').onchange = e => { c.tf = e.target.value; saveChartCfg(); loadChart(c); };
    cell.addEventListener('mousedown', () => setActive(i), true);
    chart.subscribeCrosshairMove(prm => onCross(c, prm));
    chart.timeScale().subscribeVisibleLogicalRangeChange(r => { if (r && r.from < 30) loadOlder(c); });
    if (LIVE) cell.querySelector('.sym').onclick = () => { setActive(i); $('#lvSym').select(); };
    else { c.sym = CMPL.compare.some(x => x.key === cfg.csym) ? cfg.csym : null;
      cell.querySelector('.symSel').onchange = ev => { c.sym = ev.target.value || null; c.ref = null; saveChartCfg(); symHeads(); loadChart(c); }; }
    attachMouse(c);
  }
  activeIdx = Math.min(activeIdx, n - 1); setActive(activeIdx);
  if (!LIVE) symHeads();
  ls(LIVE ? 'lvLayout' : 'layout', lay);
}
function saveChartCfg() {
  const key = LIVE ? 'lvCharts' : 'charts', prev = ls(key) || [];
  charts.forEach(c => prev[c.i] = Object.assign({tf: c.tf, inds: c.inds.map(d => ({type: d.type, p: d.p, color: d.color}))}, LIVE ? {sym: c.sym} : {csym: c.sym || null}));
  ls(key, prev);
}
function setActive(i) {
  activeIdx = i; charts.forEach((c, k) => c.cell.classList.toggle('active', k === i && charts.length > 1));
  if (LIVE && charts[i] && charts[i].sym !== LV.sym) lvFocusSym(charts[i].sym);     // order panel follows the active chart
}
function applyStyle() {
  charts.forEach(c => { c.chart.applyOptions(chartOpts()); c.cs.applyOptions(candleOpts()); });
  ls('styleTV', STYLE);
}

// ---------------------------------------------------------------- data loading
function toLW(b) { const a = []; for (let i = 0; i < b.t.length; i++) a.push({time: b.t[i], open: b.o[i], high: b.h[i], low: b.l[i], close: b.c[i]}); return a; }
function setBars(c, b) {
  c.bars = {t: b.t.slice(), o: b.o.slice(), h: b.h.slice(), l: b.l.slice(), c: b.c.slice()};
  c.cs.setData(toLW(c.bars)); refreshInd(c);
}
function mergeBars(c, b) {
  if (b.full) return setBars(c, b);
  const B = c.bars;
  for (let i = 0; i < b.t.length; i++) {
    const t = b.t[i];
    if (B.t.length && B.t[B.t.length - 1] === t) { B.o[B.t.length - 1] = b.o[i]; B.h[B.t.length - 1] = b.h[i]; B.l[B.t.length - 1] = b.l[i]; B.c[B.t.length - 1] = b.c[i]; }
    else if (!B.t.length || t > B.t[B.t.length - 1]) { B.t.push(t); B.o.push(b.o[i]); B.h.push(b.h[i]); B.l.push(b.l[i]); B.c.push(b.c[i]); }
    else continue;
    c.cs.update({time: t, open: b.o[i], high: b.h[i], low: b.l[i], close: b.c[i]});
  }
  refreshInd(c);
}
async function loadChart(c) {
  if (LIVE) return lvLoadChart(c);
  const gen = c.gen = (c.gen || 0) + 1;                  // newer loads (e.g. another TF change) win
  c.loading = true; c.noMore = false;
  try {
    const tReq = T, b = await api(`/api/bars?tf=${c.tf}&T=${T}&n=1500&sess=${SESS}&sym=${encodeURIComponent(c.sym || '')}`);
    if (gen !== c.gen) return;
    if (tReq !== T) { c.loading = false; return loadChart(c); }   // replay moved while loading
    setBars(c, b); c.prevT = T;
    cmpNote(c);
    const n = c.bars.t.length;                            // show the latest ~150 candles of the new timeframe
    if (n) resetChart(c);
    updatePriceLines();
  } finally { if (gen === c.gen) setTimeout(() => { if (gen === c.gen) c.loading = false; }, 300); }
}
async function loadOlder(c) {
  if (LIVE || c.loading || c.loadingOlder || !c.bars.t.length || c.noMore) return;
  c.loadingOlder = true;
  const gen = c.gen, tf = c.tf, first = c.bars.t[0];
  try {
    const b = await api(`/api/bars?tf=${tf}&T=${T}&n=1500&before=${first}&sess=${SESS}&sym=${encodeURIComponent(c.sym || '')}`);
    if (gen !== c.gen || tf !== c.tf || c.bars.t[0] !== first) return;   // timeframe/session changed meanwhile – drop it
    if (!b.t.length) { c.noMore = true; return; }
    const r = c.chart.timeScale().getVisibleLogicalRange();
    const B = c.bars; ['t', 'o', 'h', 'l', 'c'].forEach(k => B[k] = b[k].concat(B[k]));
    c.cs.setData(toLW(B)); refreshInd(c);
    if (r) c.chart.timeScale().setVisibleLogicalRange({from: r.from + b.t.length, to: r.to + b.t.length});
  } finally { c.loadingOlder = false; }
}
async function move(body) {
  if (busy || LIVE) return; busy = true;
  try {
    body.sess = SESS;
    body.charts = charts.filter(c => !c.loading).map(c => ({key: c.i, sym: c.sym || null, tf: c.tf, since: c.bars.t.length ? c.bars.t[c.bars.t.length - 1] : null, prevT: c.prevT}));
    const prevT = T;
    const r = await api('/api/move', body);
    S = r.state; T = S.T;
    charts.forEach(c => { const b = r.bars[c.i]; if (!b || c.loading) return; if (T < prevT || b.full) { c.noMore = false; setBars(c, b); } else mergeBars(c, b); c.prevT = T; });
    if (body.mode === 'goto' || body.mode === 'live') charts.forEach(c => resetChart(c));
    else if (T < prevT) charts.forEach(c => c.chart.timeScale().scrollToRealTime());
    renderState();
  } finally { busy = false; }
}
function stepTf() { const v = $('#stepTf').value; return v === 'chart' ? charts[activeIdx].tf : v; }

// ---------------------------------------------------------------- indicators on chart
function addIndicator(c, type, p, color, save = true) {
  const def = IND_DEFS[type];
  const ind = {type, p: Object.assign({}, def.p, p || {}), color: color || ['#f5c542', '#42a5f5', '#ab47bc', '#ef6c00', '#66bb6a'][c.inds.length % 5], series: [], pane: def.pane};
  if (def.pane === 1) ind.pane = Math.max(1, ...c.inds.filter(x => x.pane >= 1).map(x => x.pane + 1), 1);
  c.inds.push(ind);
  if (c.bars.t.length) refreshInd(c);
  if (save) saveChartCfg();
}
function removeIndicator(c, k) {
  const ind = c.inds[k]; ind.series.forEach(s => c.chart.removeSeries(s)); c.inds.splice(k, 1);
  try { const panes = c.chart.panes(); for (let i = panes.length - 1; i >= 1; i--) if (!panes[i].getSeries().length) c.chart.removePane(i); } catch (e) {}
  c.inds.filter(x => x.pane >= 1).forEach((x, j) => { if (x.pane !== j + 1) { x.pane = j + 1; x.series.forEach(s => { try { s.moveToPane(j + 1); } catch (e) {} }); } });
  saveChartCfg();
}
function refreshInd(c) {
  for (const ind of c.inds) {
    if (ind.pane < 0) continue;
    ind._vals = ind.type.startsWith('dist') && ind.p.tf && ind.p.tf !== c.tf ? distFrame(c, ind) : null;
    const outs = calcInd(ind, c.bars);
    let si = 0;
    for (const o of outs) {
      if (o.type === 'hl') { const s = ind.series[0]; if (s && !ind.hl) { ind.hl = o.vals.map(v => s.createPriceLine({price: v, color: '#555', lineWidth: 1, lineStyle: 2, axisLabelVisible: false})); } continue; }
      let s = ind.series[si];
      if (!s) {
        s = o.type === 'hist' ? c.chart.addSeries(LW.HistogramSeries, {priceLineVisible: false, lastValueVisible: false}, ind.pane)
                              : c.chart.addSeries(LW.LineSeries, {color: o.color, lineWidth: o.w, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false}, ind.pane);
        ind.series.push(s);
      }
      const d = [];
      for (let i = 0; i < c.bars.t.length; i++) { const v = o.vals[i]; if (v == null || !isFinite(v)) d.push({time: c.bars.t[i]}); else d.push(o.type === 'hist' ? {time: c.bars.t[i], value: v, color: v >= 0 ? '#26a69a88' : '#ef535088'} : {time: c.bars.t[i], value: v}); }
      s.setData(d); si++;
    }
  }
}

// ---------------------------------------------------------------- coordinate helpers
function lastIdx(c) { return c.bars.t.length - 1; }
function tfSec(c) { return TFMIN[c.tf] * 60; }
function timeToLogical(c, t) {
  const a = c.bars.t, n = a.length; if (!n) return null;
  if (t >= a[n - 1]) return n - 1 + (t - a[n - 1]) / tfSec(c);
  if (t <= a[0]) return (t - a[0]) / tfSec(c);
  let lo = 0, hi = n - 1; while (hi - lo > 1) { const m = (lo + hi) >> 1; if (a[m] <= t) lo = m; else hi = m; }
  return lo + Math.min(1, (t - a[lo]) / tfSec(c));
}
function logicalToTime(c, L) {
  const a = c.bars.t, n = a.length; if (!n) return 0;
  if (L >= n - 1) return Math.round(a[n - 1] + (L - (n - 1)) * tfSec(c));
  if (L <= 0) return Math.round(a[0] + L * tfSec(c));
  const i = Math.floor(L); return Math.round(a[i] + (L - i) * Math.min(tfSec(c), a[i + 1] - a[i]));
}
const X = (c, t) => { const L = timeToLogical(c, t); if (L == null) return null; const ts = c.chart.timeScale(), f = Math.floor(L), a = ts.logicalToCoordinate(f);
  if (a == null) return null; if (L === f) return a; const b = ts.logicalToCoordinate(f + 1); return b == null ? a : a + (b - a) * (L - f); };
const Y = (c, p) => c.cs.priceToCoordinate(p);
function pt(c, x, y, snap = true) {
  let L = c.chart.timeScale().coordinateToLogical(x); if (L == null) return null;
  const n = c.bars.t.length; let li = Math.round(L);
  let t = (li >= 0 && li < n) ? c.bars.t[li] : logicalToTime(c, li);
  let p = c.cs.coordinateToPrice(y);
  if (snap && magnet && li >= 0 && li < n) {
    const cands = [c.bars.o[li], c.bars.h[li], c.bars.l[li], c.bars.c[li]];
    const best = cands.reduce((a, b) => Math.abs(Y(c, b) - y) < Math.abs(Y(c, a) - y) ? b : a);
    if (Math.abs(Y(c, best) - y) < 25) p = best;
  }
  return {t, p};
}
function paneDims(c) { const s = c.chart.paneSize(0); return {w: s.width, h: s.height}; }

// ---------------------------------------------------------------- drawings
let drawSaveTimer;
window.addEventListener('beforeunload', () => { if (LIVE) lvSaveDrawings(); if (S) navigator.sendBeacon('/api/drawings', JSON.stringify({drawings: LIVE ? RP.drawings : drawings, ui: UI})); });
function lvSaveDrawings() { ls('lvDrawings', drawings.filter(d => !d.insight)); }
function saveDrawings() { clearTimeout(drawSaveTimer); if (LIVE) { drawSaveTimer = setTimeout(lvSaveDrawings, 300); return; } drawSaveTimer = setTimeout(() => api('/api/drawings', {drawings, ui: UI}).catch(() => {}), 600); }
const FIB_DEF = [0, 0.236, 0.382, 0.5, 0.618, 0.705, 0.786, 1, -0.272, -0.618, -1];
const FIB_COL = r => r === 0 || r === 1 ? '#9e9e9e' : r < 0 ? '#ab47bc' : r === 0.5 ? '#42a5f5' : r >= 0.618 && r <= 0.79 ? '#f5a623' : '#26a69a';
const NEED = {hline: 1, hray: 1, vline: 1, text: 1, trend: 2, ray: 2, rect: 2, fib: 2, long: 2, short: 2};
let pending = null;   // drawing being created
// ---------------------------------------------------------------- toolbar icons (TradingView style) + ICT drawing tools
const SVG = p => `<svg viewBox="0 0 28 28" fill="none" stroke="currentColor" stroke-width="1.2" stroke-linecap="round">${p}</svg>`;
const ICONS = {
  cursor: SVG('<path d="M14 5v18M5 14h18"/>'),
  hline: SVG('<path d="M4 14h20"/><circle cx="14" cy="14" r="1.8" fill="currentColor"/>'),
  hray: SVG('<circle cx="7" cy="14" r="1.8" fill="currentColor"/><path d="M9 14h15"/>'),
  trend: SVG('<path d="M7.5 20.5L20.5 7.5"/><circle cx="6.5" cy="21.5" r="1.8"/><circle cx="21.5" cy="6.5" r="1.8"/>'),
  ray: SVG('<circle cx="6.5" cy="21.5" r="1.8"/><path d="M8 20L23 5M18 5h5v5"/>'),
  vline: SVG('<path d="M14 4v20"/><circle cx="14" cy="14" r="1.8" fill="currentColor"/>'),
  rect: SVG('<rect x="6" y="8" width="16" height="12" rx="1"/><circle cx="6" cy="8" r="1.6" fill="currentColor"/><circle cx="22" cy="20" r="1.6" fill="currentColor"/>'),
  fib: SVG('<path d="M5 7h18M5 11.5h18M5 16h18M5 20.5h18" opacity=".9"/><path d="M5 23L23 5" stroke-dasharray="2 2"/>'),
  long: SVG('<rect x="6" y="5" width="16" height="9" fill="#089981" fill-opacity=".35" stroke="#089981"/><rect x="6" y="14" width="16" height="9" fill="#f23645" fill-opacity=".25" stroke="#f23645"/>'),
  short: SVG('<rect x="6" y="5" width="16" height="9" fill="#f23645" fill-opacity=".25" stroke="#f23645"/><rect x="6" y="14" width="16" height="9" fill="#089981" fill-opacity=".35" stroke="#089981"/>'),
  text: SVG('<path d="M8 8h12M14 8v13M11 21h6"/>'),
  ict: SVG('<path d="M4 21l5-7 4 4 6-10 5 6"/><path d="M8 11h13" stroke-dasharray="2.5 2"/><text x="10" y="9" font-size="5.5" fill="currentColor" stroke="none" font-family="sans-serif">BOS</text>'),
  magnet: SVG('<path d="M8 6v8a6 6 0 0 0 12 0V6M8 9.5h4M16 9.5h4M12 6v8a2 2 0 0 0 4 0V6"/>'),
  trash: SVG('<path d="M7 9h14M11 9V6h6v3M9 9l1 13h8l1-13M12.5 12v7M15.5 12v7"/>'),
};
const ICT_KINDS = {
  // structure / liquidity lines (horizontal, label on the line)
  BOS: {fam: 'line', label: 'BOS', color: '#b2b5be', name: 'Break of structure (BOS)'},
  iBOS: {fam: 'line', label: 'iBOS', color: '#9598a1', dash: [4, 3], w: 1, name: 'Internal BOS (iBOS)'},
  MSS: {fam: 'line', label: 'MSS', color: '#f7c948', name: 'Market structure shift (MSS)'},
  CHoCH: {fam: 'line', label: 'CHoCH', color: '#ff9800', name: 'Change of character (CHoCH)'},
  BSL: {fam: 'line', label: 'BSL $$$', color: '#2962ff', dash: [2, 3], name: 'Buy-side liquidity (BSL)'},
  SSL: {fam: 'line', label: 'SSL $$$', color: '#2962ff', dash: [2, 3], name: 'Sell-side liquidity (SSL)'},
  EQH: {fam: 'line', label: 'EQH', color: '#e040fb', dash: [1, 3], name: 'Equal highs (EQH)'},
  EQL: {fam: 'line', label: 'EQL', color: '#e040fb', dash: [1, 3], name: 'Equal lows (EQL)'},
  SWEEP: {fam: 'line', label: '✕ Sweep', color: '#ff5252', dash: [2, 2], name: 'Liquidity sweep'},
  // PD-array boxes
  FVGb: {fam: 'box', label: 'Bullish FVG', color: '#089981', ce: true, name: 'Bullish fair value gap'},
  FVGs: {fam: 'box', label: 'Bearish FVG', color: '#f23645', ce: true, name: 'Bearish fair value gap'},
  OBb: {fam: 'box', label: 'Bullish OB', color: '#26a69a', mt: true, border: true, name: 'Bullish order block'},
  OBs: {fam: 'box', label: 'Bearish OB', color: '#ef5350', mt: true, border: true, name: 'Bearish order block'},
  BBb: {fam: 'box', label: 'Bullish Breaker', color: '#2962ff', mt: true, border: true, name: 'Bullish breaker block'},
  BBs: {fam: 'box', label: 'Bearish Breaker', color: '#ab47bc', mt: true, border: true, name: 'Bearish breaker block'},
  IFVGb: {fam: 'box', label: 'Bullish IFVG', color: '#00bcd4', ce: true, name: 'Bullish inverse FVG'},
  IFVGs: {fam: 'box', label: 'Bearish IFVG', color: '#ff7043', ce: true, name: 'Bearish inverse FVG'},
  MB: {fam: 'box', label: 'Mitigation block', color: '#8d6e63', mt: true, border: true, name: 'Mitigation block'},
  VI: {fam: 'box', label: 'Volume imbalance', color: '#90a4ae', ce: true, name: 'Volume imbalance'},
};
let ictKind = ls('ictKind') || 'BOS';
NEED.ictline = 2; NEED.ictbox = 2;
function ictSpec(d) { return ICT_KINDS[d.kind] || ICT_KINDS.BOS; }
function drawIct(c, g, d, w, sel, handles) {
  const sp = ictSpec(d), a = d.pts[0], b = d.pts[1], x1 = X(c, a.t), x2 = X(c, b.t);
  if (x1 == null || x2 == null) return;
  const xl = Math.min(x1, x2), xr = d.extend ? w : Math.max(x1, x2);
  g.font = 'bold 10px -apple-system, "Trebuchet MS", sans-serif';
  if (d.type === 'ictline') {
    const y = Y(c, a.p); if (y == null) return;
    g.strokeStyle = d.color; g.lineWidth = (sp.w || 1.5) + (sel ? 0.8 : 0); g.setLineDash(sp.dash || []);
    g.beginPath(); g.moveTo(xl, y); g.lineTo(xr, y); g.stroke(); g.setLineDash([]);
    const txt = d.text || sp.label, tw = g.measureText(txt).width, mid = (xl + Math.min(xr, w)) / 2;
    g.fillStyle = d.color; g.fillText(txt, Math.max(xl, mid - tw / 2), y - 4);
    handles.push([x1, y], [x2, y]);
  } else {
    const ya = Y(c, a.p), yb = Y(c, b.p); if (ya == null || yb == null) return;
    const yt = Math.min(ya, yb), yb2 = Math.max(ya, yb);
    g.globalAlpha = 0.18; g.fillStyle = d.color; g.fillRect(xl, yt, xr - xl, yb2 - yt); g.globalAlpha = 1;
    g.strokeStyle = d.color; g.lineWidth = sel ? 1.5 : 1;
    if (sp.border) g.strokeRect(xl, yt, xr - xl, yb2 - yt);
    const ym = (yt + yb2) / 2;
    if (sp.ce || sp.mt) { g.setLineDash(sp.ce ? [5, 4] : [1, 3]); g.beginPath(); g.moveTo(xl, ym); g.lineTo(xr, ym); g.stroke(); g.setLineDash([]); }
    g.fillStyle = d.color; g.fillText(d.text || sp.label, xl + 4, yt + 11);
    if (sp.ce || sp.mt) { g.font = '9px sans-serif'; g.fillText(sp.ce ? 'CE' : '50%', xr - 22 > xl ? Math.min(xr, w) - 24 : xl + 4, ym - 3); }
    handles.push([x1, ya], [x2, yb]);
  }
}
function hitIct(c, d, x, y, w) {
  const a = d.pts[0], b = d.pts[1], x1 = X(c, a.t), x2 = X(c, b.t); if (x1 == null || x2 == null) return null;
  const xl = Math.min(x1, x2), xr = d.extend ? w : Math.max(x1, x2), near = (hx, hy) => Math.hypot(x - hx, y - hy) < HT * 1.5;
  if (d.type === 'ictline') {
    const yy = Y(c, a.p); if (yy == null) return null;
    if (near(x1, yy)) return {d, handle: 0}; if (near(x2, yy)) return {d, handle: 1};
    return x >= xl - 4 && x <= xr + 4 && Math.abs(y - yy) < HT ? {d, handle: null} : null;
  }
  const ya = Y(c, a.p), yb = Y(c, b.p); if (ya == null || yb == null) return null;
  if (near(x1, ya)) return {d, handle: 0}; if (near(x2, yb)) return {d, handle: 1};
  return x >= xl - 4 && x <= xr + 4 && y >= Math.min(ya, yb) - 4 && y <= Math.max(ya, yb) + 4 ? {d, handle: null} : null;
}
function ictMenu(btn) {
  closeMenus(); const m = document.createElement('div'); m.className = 'menu'; const r = btn.getBoundingClientRect();
  m.style.left = r.right + 4 + 'px'; m.style.top = Math.max(4, r.top - 40) + 'px';
  const item = ([k, s]) => `<div data-k="${k}"><span class="sw" style="background:${s.color}"></span>${s.name}</div>`;
  const E = Object.entries(ICT_KINDS);
  m.innerHTML = '<div class="mh">Structure & liquidity lines</div>' + E.filter(([, s]) => s.fam === 'line').map(item).join('') +
    '<hr><div class="mh">PD arrays (boxes)</div>' + E.filter(([, s]) => s.fam === 'box').map(item).join('');
  document.body.appendChild(m);
  m.onclick = ev => { const k = ev.target.closest('[data-k]')?.dataset.k; if (!k) return; ictKind = k; ls('ictKind', k); closeMenus(); setTool(ICT_KINDS[k].fam === 'line' ? 'ictline' : 'ictbox'); toast(ICT_KINDS[k].name + ': click-drag on the chart'); };
}
function initToolbarIcons() {
  $$('#tools [data-tool]').forEach(b => { const ic = ICONS[b.dataset.tool]; if (ic) { b.innerHTML = ic; b.style.color = ''; } });
  if ($('#bMagnet')) $('#bMagnet').innerHTML = ICONS.magnet;
  if ($('#bDelAll')) $('#bDelAll').innerHTML = ICONS.trash;
  const ib = $('#tools [data-tool=ict]'); if (ib) { ib.classList.add('tgrp'); ib.onclick = () => ictMenu(ib); }
}
function newDrawing(type, p0) {
  const d = {id: Date.now() + Math.random(), type, color: $('#drawColor').value, pts: [{...p0}, {...p0}]};
  if (type === 'long' || type === 'short') { d.color = type === 'long' ? '#26a69a' : '#ef5350'; d.rr = +$('#qRR').value || 2; }
  if (type === 'text') { const tx = prompt('Text:'); if (!tx) return null; d.text = tx; }
  if (type === 'ictline' || type === 'ictbox') { d.kind = ictKind; d.color = ICT_KINDS[ictKind].color; if (lightBg() && /^#(b2b5be|9598a1)$/i.test(d.color)) d.color = '#5d606b'; }
  return d;
}
function posLevels(d) {
  const e = d.pts[0].p, s = d.pts[1].p, dir = d.type === 'long' ? 1 : -1;
  const risk = Math.abs(e - s) || 1e-9; const tgt = d.tgt != null ? d.tgt : e + dir * risk * d.rr;
  return {entry: e, stop: s, target: tgt, rr: Math.abs(tgt - e) / risk, dir};
}
function drawAll() {
  for (const c of charts) {
    const dpr = window.devicePixelRatio || 1, {w, h} = paneDims(c);
    if (c.ov.width !== Math.round(w * dpr) || c.ov.height !== Math.round(h * dpr)) { c.ov.width = Math.round(w * dpr); c.ov.height = Math.round(h * dpr); c.ov.style.width = w + 'px'; c.ov.style.height = h + 'px'; }
    const g = c.ctx; g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, w, h);
    if (!c.bars.t.length) continue;
    g.save(); g.beginPath(); g.rect(0, 0, w, h); g.clip();
    if (c.inds.some(x => x.type === 'sessions')) drawSessions(c, g, w, h);
    if (c.inds.some(x => x.type === 'levels')) drawLevels(c, g, w);
    drawMarkers(c, g, w, h);
    drawTrades(c, g, w);
    for (const d of drawings.concat(pending ? [pending] : [])) { if (LIVE ? (d.sym && d.sym !== c.sym) : ((d.sym || null) !== (c.sym || null))) continue; drawOne(c, g, d, w, h, d === selected); }
    if (MAG.n > 0 && (MAG.where === 'all' || c.i === activeIdx || charts.length === 1)) drawMag(c, g, w, h);
    g.restore();
  }
  requestAnimationFrame(drawAll);
}
// ---- 🎲 random date (replay): random trading day at a chosen time of day; open trades are closed first
const RND = Object.assign({tod: 'keep', from: '', to: ''}, ls('rnd') || {});
$('#bRand').onclick = e => {
  closeMenus(); const m = document.createElement('div'); m.className = 'menu'; const r = e.target.getBoundingClientRect(); m.style.left = r.left + 'px'; m.style.top = r.bottom + 4 + 'px';
  const hm = s => `${String(Math.floor(s / 3600)).padStart(2, '0')}:${String(Math.floor(s % 3600 / 60)).padStart(2, '0')}`;
  const opts = [['keep', `keep current time (${hm(T % 86400)})`], [18 * 3600, '18:00 – new trading day'], [20 * 3600, '20:00 – Asia open'], [0, '00:00 – midnight'], [2 * 3600, '02:00 – London killzone'],
    [7 * 3600, '07:00 – NY killzone'], [8.5 * 3600, '08:30 – data'], [9.5 * 3600, '09:30 – NY open'], [10 * 3600, '10:00 – Silver Bullet'], [13.5 * 3600, '13:30 – PM session']];
  m.innerHTML = `<div class="mh">Random date</div>
    <div class="mrow">Start at <select id="rndTod">${opts.map(([v, l]) => `<option value="${v}" ${String(v) === String(RND.tod) ? 'selected' : ''}>${l}</option>`).join('')}</select></div>
    <div class="mrow">Between <input id="rndFrom" type="date" value="${RND.from}" style="width:auto"> and <input id="rndTo" type="date" value="${RND.to}" style="width:auto"> <span class="k">(blank = all data)</span></div>
    <div class="mrow" style="color:var(--mut);font-size:11px;max-width:420px">Picks a random weekday in your data (and in any ⇄ Compare symbols). Trading continues from there in this session, so your stats mix many different markets. Open positions are closed at market and pending orders cancelled first.</div>
    <div class="mrow"><button class="on" id="rndGo">🎲 Jump to a random date</button></div>`;
  document.body.appendChild(m); clampMenu(m);
  $('#rndGo').onclick = async () => {
    RND.tod = $('#rndTod').value; RND.from = $('#rndFrom').value; RND.to = $('#rndTo').value; ls('rnd', RND);
    const nP = S.positions.length, nO = S.orders.length;
    if ((nP || nO) && !confirm(`Jumping closes ${nP} open position(s) at the current price and cancels ${nO} pending order(s). Continue?`)) return;
    if (playing) $('#bPlay').click();
    closeMenus();
    try {
      const r = await api('/api/random', {tod: RND.tod === 'keep' ? T % 86400 : +RND.tod, from: RND.from, to: RND.to});
      S = r.state; T = S.T;
      for (const c of charts) { c.prevT = 0; c.noMore = false; c.ref = null; await loadChart(c); resetChart(c); }
      renderState(); toast(`🎲 ${DOW[new Date(T * 1000).getUTCDay()]} ${fmtT(T)} ET`, 3500);
    } catch (err) { toast(err.message, 5000); }
  };
};

// ---- 🔍 HTF candle magnifier: the last 1–6 higher-timeframe candles drawn large on the right of the chart, updating with it
const MAG = Object.assign({n: 0, tf: '1H', where: 'active'}, ls('mag') || {});
$('#bMag').onclick = e => {
  closeMenus(); const m = document.createElement('div'); m.className = 'menu'; const r = e.target.getBoundingClientRect(); m.style.left = Math.max(8, r.right - 300) + 'px'; m.style.top = r.bottom + 4 + 'px';
  const tfs = LIVE ? ['15m', '30m', '1H', '2H', '4H', 'D', 'W'] : ['10m', '15m', '30m', '1H', '2H', '4H', 'D'];
  m.innerHTML = `<div class="mh">HTF candle magnifier</div>
    <div class="mrow">Candles <select id="magN"><option value="0">off</option>${[1, 2, 3, 4, 5, 6].map(n => `<option ${n === MAG.n ? 'selected' : ''}>${n}</option>`).join('')}</select>
      &nbsp;Timeframe <select id="magTf">${tfs.map(t => `<option ${t === MAG.tf ? 'selected' : ''}>${t}</option>`).join('')}</select></div>
    <div class="mrow">Show on <select id="magWhere"><option value="active" ${MAG.where !== 'all' ? 'selected' : ''}>the active chart</option><option value="all" ${MAG.where === 'all' ? 'selected' : ''}>every chart</option></select></div>
    <div class="mrow" style="color:var(--mut);font-size:11px;max-width:300px">The last candle is the one still forming; it grows as the chart plays. Gaps between candles (FVGs) are shaded.</div>`;
  document.body.appendChild(m); clampMenu(m);
  const upd = () => { MAG.n = +$('#magN').value; MAG.tf = $('#magTf').value; MAG.where = $('#magWhere').value; ls('mag', MAG); charts.forEach(c => c.mag = null); };
  ['#magN', '#magTf', '#magWhere'].forEach(id => $(id).onchange = upd);
};
function magData(c) {
  const key = LIVE ? `L|${c.sym}|${MAG.tf}|${Math.floor(Date.now() / 15000)}` : `R|${c.sym || ''}|${MAG.tf}|${T}|${SESS}`;
  const M = c.mag;
  if (M && M.key === key) return M.b;
  if (!c.magPending) {
    c.magPending = true;
    const url = LIVE ? `/api/tr/bars?symbol=${encodeURIComponent(c.sym)}&tf=${MAG.tf}` : `/api/bars?tf=${MAG.tf}&T=${T}&n=12&sess=${SESS}&sym=${encodeURIComponent(c.sym || '')}`;
    api(url).then(b => { c.mag = {key, b}; }).catch(() => {}).finally(() => { c.magPending = false; });
  }
  return M && M.key.split('|').slice(0, 3).join('|') === key.split('|').slice(0, 3).join('|') ? M.b : null;   // previous step while the new one loads
}
function drawMag(c, g, w, h) {
  const B = magData(c); if (!B || !B.t || !B.t.length) return;
  const n = Math.min(MAG.n, B.t.length), i0 = B.t.length - n;
  const pw = Math.min(70 + n * 46, w * 0.42), ph = Math.min(h * 0.62, 360), x0 = w - pw - 8, y0 = 34;
  let hi = -Infinity, lo = Infinity; for (let i = i0; i < B.t.length; i++) { hi = Math.max(hi, B.h[i]); lo = Math.min(lo, B.l[i]); }
  if (!(hi > lo)) hi = lo + 1;
  const top = y0 + 22, bot = y0 + ph - 26, py = p => top + (hi - p) / (hi - lo) * (bot - top);
  const light = THEME === 'light', ink = light ? '#131722' : '#d1d4dc';
  g.save();
  g.fillStyle = light ? 'rgba(255,255,255,0.92)' : 'rgba(19,23,34,0.9)'; g.strokeStyle = light ? '#c9ccd4' : '#363a45'; g.lineWidth = 1;
  g.fillRect(x0, y0, pw, ph); g.strokeRect(x0 + 0.5, y0 + 0.5, pw - 1, ph - 1);
  g.font = 'bold 12px sans-serif'; g.fillStyle = ink; g.textAlign = 'left';
  g.fillText(`🔍 ${MAG.tf} · last ${n}`, x0 + 8, y0 + 15);
  g.font = '10px sans-serif'; g.fillStyle = light ? '#787b86' : '#8c8f99'; g.textAlign = 'right';
  g.fillText(fp(hi), x0 + pw - 6, top + 3); g.fillText(fp(lo), x0 + pw - 6, bot + 3);
  const slot = (pw - 62) / n, bw = Math.max(6, Math.min(34, slot * 0.55)), cx = k => x0 + 10 + slot * (k + 0.5);
  for (let i = i0 + 2; i < B.t.length; i++) {                     // FVGs among the shown candles (gap between candle 1 and 3)
    const up = B.l[i] > B.h[i - 2], dn = B.h[i] < B.l[i - 2]; if (!up && !dn) continue;
    const a = up ? B.h[i - 2] : B.l[i], b = up ? B.l[i] : B.h[i - 2], k = i - i0;
    g.fillStyle = up ? 'rgba(38,166,154,0.22)' : 'rgba(239,83,80,0.22)';
    g.fillRect(cx(k - 2) - bw / 2, py(b), (cx(k) + bw / 2) - (cx(k - 2) - bw / 2), py(a) - py(b));
  }
  for (let i = i0; i < B.t.length; i++) {
    const k = i - i0, x = cx(k), up = B.c[i] >= B.o[i], col = up ? '#26a69a' : '#ef5350', forming = i === B.t.length - 1;
    g.strokeStyle = col; g.lineWidth = 2; g.beginPath(); g.moveTo(x, py(B.h[i])); g.lineTo(x, py(B.l[i])); g.stroke();
    const yt = py(Math.max(B.o[i], B.c[i])), yb = py(Math.min(B.o[i], B.c[i]));
    g.fillStyle = col; g.globalAlpha = forming ? 0.55 : 1; g.fillRect(x - bw / 2, yt, bw, Math.max(2, yb - yt)); g.globalAlpha = 1;
    if (forming) { g.setLineDash([3, 2]); g.strokeRect(x - bw / 2, yt, bw, Math.max(2, yb - yt)); g.setLineDash([]); }
    g.font = '10px sans-serif'; g.fillStyle = light ? '#787b86' : '#8c8f99'; g.textAlign = 'center';
    const ts = fmtT(B.t[i]); g.fillText(MAG.tf === 'D' || MAG.tf === 'W' ? DOW[new Date(B.t[i] * 1000).getUTCDay()] + ' ' + ts.slice(5, 10) : ts.slice(11, 16), x, bot + 16);
  }
  const last = B.c[B.t.length - 1], yl = py(last);                 // current price
  g.strokeStyle = ink; g.globalAlpha = 0.5; g.setLineDash([2, 3]); g.beginPath(); g.moveTo(x0 + 6, yl); g.lineTo(x0 + pw - 50, yl); g.stroke(); g.setLineDash([]); g.globalAlpha = 1;
  g.textAlign = 'right'; g.font = 'bold 10px sans-serif'; g.fillStyle = ink; g.fillText(fp(last), x0 + pw - 6, yl + 3);
  g.restore(); g.textAlign = 'left';
}
function label(g, x, y, txt, color, bg) {
  g.font = '11px sans-serif'; const tw = g.measureText(txt).width;
  if (bg) { g.fillStyle = bg; g.fillRect(x - 2, y - 11, tw + 6, 15); }
  g.fillStyle = color; g.fillText(txt, x + 1, y);
}
function drawOne(c, g, d, w, h, sel) {
  const a = d.pts[0], b = d.pts[1];
  const x1 = X(c, a.t), y1 = Y(c, a.p), x2 = X(c, b.t), y2 = Y(c, b.p);
  g.strokeStyle = d.color; g.fillStyle = d.color; g.lineWidth = sel ? 2.5 : 2; g.setLineDash([]);
  const handles = [];
  const line = (ax, ay, bx, by) => { g.beginPath(); g.moveTo(ax, ay); g.lineTo(bx, by); g.stroke(); };
  switch (d.type) {
    case 'ictline': case 'ictbox': drawIct(c, g, d, w, sel, handles); break;
    case 'hline': if (y1 == null) return; line(0, y1, w, y1); label(g, w - 70, y1 - 3, fp(a.p), d.color); handles.push([w / 2, y1]); break;
    case 'hray': if (y1 == null || x1 == null) return; line(x1, y1, w, y1); label(g, w - 70, y1 - 3, fp(a.p), d.color); handles.push([x1, y1]); break;
    case 'vline': if (x1 == null) return; line(x1, 0, x1, h); handles.push([x1, h / 2]); break;
    case 'text': if (x1 == null || y1 == null) return; g.font = '13px sans-serif'; g.fillText(d.text, x1, y1); handles.push([x1, y1]); break;
    case 'trend': if ([x1, y1, x2, y2].includes(null)) return; line(x1, y1, x2, y2); handles.push([x1, y1], [x2, y2]); break;
    case 'ray': { if ([x1, y1, x2, y2].includes(null)) return; const dx = x2 - x1, dy = y2 - y1, k = dx === 0 ? 0 : (dx > 0 ? (w - x1) / dx : -x1 / dx);
      line(x1, y1, dx === 0 ? x1 : x1 + dx * Math.max(k, 1), dx === 0 ? (dy > 0 ? h : 0) : y1 + dy * Math.max(k, 1)); handles.push([x1, y1], [x2, y2]); break; }
    case 'rect': if ([x1, y1, x2, y2].includes(null)) return; g.globalAlpha = .15; g.fillRect(Math.min(x1, x2), Math.min(y1, y2), Math.abs(x2 - x1), Math.abs(y2 - y1)); g.globalAlpha = 1;
      g.lineWidth = 1; g.strokeRect(Math.min(x1, x2), Math.min(y1, y2), Math.abs(x2 - x1), Math.abs(y2 - y1)); handles.push([x1, y1], [x2, y2]); break;
    case 'fib': { if ([x1, y1, x2, y2].includes(null)) return;
      const lv = (d.levels || FIB_DEF).slice().sort((p, q) => p - q), xl = Math.min(x1, x2), xr = d.extend ? w : Math.max(x1, x2);
      const P = r => b.p + (a.p - b.p) * r;                       // 0 = end point, 1 = start point
      for (let k = 0; k < lv.length - 1; k++) {                    // shaded bands, OTE highlighted
        const ya = Y(c, P(lv[k])), yb = Y(c, P(lv[k + 1])); if (ya == null || yb == null) continue;
        const ote = lv[k] >= 0.618 && lv[k + 1] <= 0.79;
        g.globalAlpha = ote ? 0.2 : 0.06; g.fillStyle = ote ? '#f5a623' : FIB_COL(lv[k]); g.fillRect(xl, Math.min(ya, yb), xr - xl, Math.abs(yb - ya));
      }
      g.globalAlpha = 1; g.lineWidth = 1;
      for (const r of lv) { const p = P(r), y = Y(c, p); if (y == null) continue; g.strokeStyle = FIB_COL(r); line(xl, y, xr, y);
        label(g, xl - 4 - g.measureText(`${r} (${fp(p)})`).width - 4, y + 4, `${r} (${fp(p)})`, FIB_COL(r)); }
      g.strokeStyle = d.color; g.setLineDash([4, 4]); line(x1, y1, x2, y2); g.setLineDash([]); handles.push([x1, y1], [x2, y2]); break; }
    case 'long': case 'short': {
      const L = posLevels(d); const ye = Y(c, L.entry), ys = Y(c, L.stop), yt = Y(c, L.target);
      if ([x1, x2, ye, ys, yt].includes(null)) return;
      const xl = Math.min(x1, x2), xr = Math.max(x1, x2) + (x2 === x1 ? 80 : 0);
      g.globalAlpha = .22; g.fillStyle = '#26a69a'; g.fillRect(xl, Math.min(ye, yt), xr - xl, Math.abs(yt - ye)); g.fillStyle = '#ef5350'; g.fillRect(xl, Math.min(ye, ys), xr - xl, Math.abs(ys - ye)); g.globalAlpha = 1;
      g.lineWidth = 1; g.strokeStyle = ink(); line(xl, ye, xr, ye);
      const risk = Math.abs(L.entry - L.stop), units = S ? (S.balance * (+$('#qRisk').value || 1) / 100 / (risk * (S.pv || 1))) : 0;
      label(g, xl + 4, yt + (L.dir === 1 ? 14 : -4), `Target ${fp(L.target)}  (${(Math.abs(L.target - L.entry)).toFixed(DEC)} pts)  R:R ${L.rr.toFixed(2)}`, '#fff', '#26a69acc');
      label(g, xl + 4, ys + (L.dir === 1 ? -4 : 14), `Stop ${fp(L.stop)}  (${risk.toFixed(DEC)} pts)`, '#fff', '#ef5350cc');
      label(g, xl + 4, ye - 4, `${d.type.toUpperCase()} ${fp(L.entry)}` + (LIVE ? '' : `  ·  ${units.toFixed(2)} u @ ${$('#qRisk').value}%`), '#fff', '#333c');
      handles.push([xl, ye], [xl, ys], [xl, yt], [xr, ye]); d._h = {entry: [xl, ye], stop: [xl, ys], target: [xl, yt], right: [xr, ye]}; break; }
  }
  if (sel) { g.fillStyle = '#fff'; g.strokeStyle = d.color; g.lineWidth = 1.5; for (const [x, y] of handles) { g.beginPath(); g.arc(x, y, 4.5, 0, 6.3); g.fill(); g.stroke(); } }
}
function distSeg(px, py, ax, ay, bx, by) { const dx = bx - ax, dy = by - ay, L = dx * dx + dy * dy; let t = L ? ((px - ax) * dx + (py - ay) * dy) / L : 0; t = Math.max(0, Math.min(1, t)); return Math.hypot(px - ax - t * dx, py - ay - t * dy); }
function hitTest(c, x, y) {
  const {w, h} = paneDims(c);
  for (let k = drawings.length - 1; k >= 0; k--) {
    const d = drawings[k], a = d.pts[0], b = d.pts[1];
    if (LIVE ? (d.sym && d.sym !== c.sym) : ((d.sym || null) !== (c.sym || null))) continue;   // each symbol keeps its own drawings
    const x1 = X(c, a.t), y1 = Y(c, a.p), x2 = X(c, b.t), y2 = Y(c, b.p);
    const near = (hx, hy) => hx != null && hy != null && Math.hypot(x - hx, y - hy) < HT * 1.5;
    if (d.type === 'ictline' || d.type === 'ictbox') { const r_ = hitIct(c, d, x, y, w); if (r_) return r_; continue; }
    if (d.type === 'long' || d.type === 'short') {
      if (d._h) for (const [nm, [hx, hy]] of Object.entries(d._h)) if (near(hx, hy)) return {d, handle: nm};
      const L = posLevels(d), ys = [Y(c, L.stop), Y(c, L.target)], xl = Math.min(x1, x2), xr = Math.max(x1, x2) + (x1 === x2 ? 80 : 0);
      if (x >= xl && x <= xr && y >= Math.min(...ys) && y <= Math.max(...ys)) return {d, handle: null};
      continue;
    }
    if (near(x1, y1)) return {d, handle: 0}; if (NEED[d.type] === 2 && near(x2, y2)) return {d, handle: 1};
    let dist = 1e9;
    if (d.type === 'hline' && y1 != null) dist = Math.abs(y - y1);
    if (d.type === 'hray' && y1 != null && x >= x1 - 4) dist = Math.abs(y - y1);
    if (d.type === 'vline' && x1 != null) dist = Math.abs(x - x1);
    if (d.type === 'text' && x1 != null) dist = (x >= x1 - 4 && x <= x1 + 8 * d.text.length && y <= y1 + 4 && y >= y1 - 16) ? 0 : 1e9;
    if ((d.type === 'trend' || d.type === 'fib') && x2 != null) dist = distSeg(x, y, x1, y1, x2, y2);
    if (d.type === 'ray' && x2 != null) dist = distSeg(x, y, x1, y1, x1 + (x2 - x1) * 50, y1 + (y2 - y1) * 50);
    if (d.type === 'rect' && x2 != null) { const inX = x >= Math.min(x1, x2) - 4 && x <= Math.max(x1, x2) + 4, inY = y >= Math.min(y1, y2) - 4 && y <= Math.max(y1, y2) + 4; dist = inX && inY ? 0 : 1e9; }
    if (d.type === 'fib' && x2 != null && x >= Math.min(x1, x2) && x <= (d.extend ? w : Math.max(x1, x2)) && y >= Math.min(y1, y2) && y <= Math.max(y1, y2)) dist = 0;
    if (dist < HT) return {d, handle: null};
  }
  return null;
}
function priceLineHit(c, x, y) {
  if (!S || !MK.showOpen) return null;
  for (const p of S.positions) for (const k of ['sl', 'tp']) if (!isHidden(p.id) && p[k] != null && Math.abs(Y(c, p[k]) - y) < HT) return {id: p.id, k, kind: 'pos'};
  for (const o of S.orders) for (const k of ['price', 'sl', 'tp']) if (!isHidden(o.id) && o[k] != null && Math.abs(Y(c, o[k]) - y) < HT) return {id: o.id, k, kind: 'ord'};
  return null;
}
function attachMouse(c) {
  const el = c.body; let drag = null;
  const rel = e => { const r = el.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
  const inPane = (x, y) => { const {w, h} = paneDims(c); return x >= 0 && y >= 0 && x < w && y < h; };
  const lock = on => c.chart.applyOptions({handleScroll: !on, handleScale: !on});
  // returns true when the press was used by a drawing tool / drawing / SL-TP line (so the chart must not pan)
  const down = (x, y) => {
    if (!inPane(x, y)) return false;
    if (tool !== 'cursor') {
      const p = pt(c, x, y); if (!p) return true;
      if (pending) {                                   // second tap of a two-point tool
        pending.pts[1] = p; drawings.push(pending); selected = pending; pending = null; showSel(); finishTool(); return true;
      }
      const d = newDrawing(tool, p); if (!d) return true; if (LIVE || c.sym) d.sym = c.sym; pending = d;
      if (NEED[tool] === 1) { drawings.push(d); pending = null; selected = d; showSel(); finishTool(); }
      else { lock(true); drag = {mode: 'create', d}; }
      return true;
    }
    const lh = priceLineHit(c, x, y);
    if (lh) { lock(true); lineDrag = Object.assign(lh, {c}); return true; }
    const hit = hitTest(c, x, y);
    if (hit) { selected = hit.d; showSel(); lock(true); drag = {mode: 'move', hit, start: pt(c, x, y, false), orig: JSON.parse(JSON.stringify(hit.d))}; return true; }
    if (selected) { selected = null; showSel(); }
    return false;
  };
  el.addEventListener('mousedown', e => {
    if (e.button !== 0 || e.target.closest('.chartBtns')) return;
    const [x, y] = rel(e);
    if (down(x, y)) { e.stopPropagation(); e.preventDefault(); }
  }, true);
  const onMove = e => {
    const [x, y] = rel(e);
    if (lineDrag && lineDrag.c === c) { lineDrag.price = c.cs.coordinateToPrice(y); drawDragLine(); return; }
    if (!drag) {
      if (pending && inPane(x, y)) { const p = pt(c, x, y); if (p) pending.pts[1] = p; }   // preview for click-click drawing
      el.style.cursor = tool !== 'cursor' ? 'crosshair' : (inPane(x, y) && (priceLineHit(c, x, y)) ? 'ns-resize' : inPane(x, y) && hitTest(c, x, y) ? 'move' : '');
      return;
    }
    const p = pt(c, x, y, drag.mode === 'create' || drag.hit?.handle != null); if (!p) return;
    if (drag.mode === 'create') { drag.d.pts[1] = p; drag.moved = true; return; }
    const {hit, start, orig} = drag, d = hit.d;
    if (d.type === 'long' || d.type === 'short') {
      if (hit.handle === 'entry') { d.pts[0].p = p.p; }
      else if (hit.handle === 'stop') d.pts[1].p = p.p;
      else if (hit.handle === 'target') d.tgt = p.p;
      else if (hit.handle === 'right') d.pts[1].t = p.t;
      else { const dt = p.t - start.t, dp = p.p - start.p; d.pts = orig.pts.map(q => ({t: q.t + dt, p: q.p + dp})); if (orig.tgt != null) d.tgt = orig.tgt + dp; }
    } else if (hit.handle != null) { d.pts[hit.handle] = p; if (NEED[d.type] === 1) d.pts[1] = {...p}; }
    else { const dt = p.t - start.t, dp = p.p - start.p; d.pts = orig.pts.map(q => ({t: q.t + dt, p: q.p + dp})); }
    showSel();
  };
  const onUp = async () => {
    if (lineDrag && lineDrag.c === c) {
      const L = lineDrag; lineDrag = null; lock(false); clearDragLine();
      if (L.price != null) { const body = {id: L.id}; body[L.k] = +L.price.toFixed(DEC); try { const r = await api('/api/modify', body); S = r.state; renderState(); } catch (err) { renderState(); } }
      return;
    }
    if (!drag) return;
    lock(false);
    if (drag.mode === 'create') {
      const d = drag.d;
      if (drag.moved && (d.pts[0].t !== d.pts[1].t || d.pts[0].p !== d.pts[1].p)) { pending = null; drawings.push(d); selected = d; showSel(); finishTool(); }
      // else: no drag -> keep `pending`; the next tap/click sets the second point
    }
    if (drag.hit && drag.hit.d === insD) insAuto();
    drag = null; saveDrawings();
  };
  window.addEventListener('mousemove', onMove); window.addEventListener('mouseup', onUp);
  c.cleanup.push(() => { window.removeEventListener('mousemove', onMove); window.removeEventListener('mouseup', onUp); });
  // ---- touch (phones / tablets)
  const active = () => drag || (lineDrag && lineDrag.c === c);
  el.addEventListener('touchstart', e => {
    HT = 14;
    if (e.touches.length !== 1) return;
    const [x, y] = rel(e.touches[0]);
    if (down(x, y)) { e.preventDefault(); e.stopPropagation(); }
  }, {capture: true, passive: false});
  el.addEventListener('touchmove', e => { if (!active()) return; e.preventDefault(); e.stopPropagation(); onMove(e.touches[0]); }, {capture: true, passive: false});
  el.addEventListener('touchend', e => { if (!active()) return; e.preventDefault(); e.stopPropagation(); onUp(); }, {capture: true, passive: false});
  el.addEventListener('dblclick', e => { const [x, y] = rel(e); const hit = hitTest(c, x, y); if (hit && hit.d.type === 'text') { const t = prompt('Text:', hit.d.text); if (t) { hit.d.text = t; saveDrawings(); } } });
  el.addEventListener('contextmenu', e => { const [x, y] = rel(e); const hit = hitTest(c, x, y); if (hit) { e.preventDefault(); selected = hit.d; showSel(); ctxMenu(e.clientX, e.clientY, hit.d); } });
}
let dragLines = [];
function drawDragLine() { clearDragLine(); if (lineDrag?.price == null) return; charts.forEach(c => dragLines.push([c, c.cs.createPriceLine({price: lineDrag.price, color: '#ffeb3b', lineWidth: 1, lineStyle: 0, title: lineDrag.k.toUpperCase()})])); }
function clearDragLine() { dragLines.forEach(([c, l]) => c.cs.removePriceLine(l)); dragLines = []; }
function finishTool() { if (!$('#bKeep')?.classList.contains('on')) setTool('cursor'); saveDrawings(); }
function setTool(t) { tool = t; pending = null; $$('#tools [data-tool]').forEach(b => b.classList.toggle('on', b.dataset.tool === t || (b.dataset.tool === 'ict' && t.startsWith('ict')))); }
function showSel() {
  if (insD && !$('#insightModal').classList.contains('hidden')) {
    if (selected && selected !== insD && (selected.type === 'long' || selected.type === 'short')) {   // another position box picked
      if (insD.insight) drawings = drawings.filter(x => x !== insD);
      insD = selected; insFromDrawing(); insAuto();
    } else if (selected === insD) insFromDrawing();
  }
  const box = $('#selInfo');
  const f = $('#selFloat'); f.classList.toggle('show', !!selected);
  if (selected) {
    const pos = selected.type === 'long' || selected.type === 'short';
    f.innerHTML = `<button id="sfDel">🗑 Delete</button>${pos && !LIVE && !selected.sym ? `<button class="${selected.type === 'long' ? 'buy' : 'sell'}" id="sfSend">Send order</button>` : ''}<button id="sfX">✕</button>`;
    $('#sfDel').onclick = deleteSel; $('#sfX').onclick = () => { selected = null; showSel(); };
    if ($('#sfSend')) $('#sfSend').onclick = () => sendPosition(selected, 'auto');
  }
  if (!selected) { box.innerHTML = 'Click a drawing to select it. Del = delete.'; return; }
  const d = selected;
  let h = `<div class="sel-tools"><b>${d.kind ? ictSpec(d).name : d.type}</b><input type="color" id="selColor" value="${d.color}"><button id="selDel">Delete</button></div>`;
  if (d.type === 'long' || d.type === 'short') {
    const L = posLevels(d);
    h += `<div style="margin-top:6px">Entry ${fp(L.entry)} · Stop ${fp(L.stop)} · Target ${fp(L.target)} · R:R ${L.rr.toFixed(2)}</div>
      <div class="row"><select id="selOrdType"><option value="auto">auto (limit/stop)</option><option value="market">market now</option></select><button class="${L.dir === 1 ? 'buy' : 'sell'}" id="selSend">Send as order</button></div>`;
  } else if (d.pts) h += `<div style="margin-top:6px">${d.pts.slice(0, NEED[d.type]).map(p => fp(p.p)).join(' → ')}</div>`;
  if (d.type === 'ictline' || d.type === 'ictbox') {
    const fam = d.type === 'ictline' ? 'line' : 'box';
    h += `<div class="row"><label>Type</label><select id="ictKindSel">${Object.entries(ICT_KINDS).filter(([, s]) => s.fam === fam).map(([k, s]) => `<option value="${k}" ${k === d.kind ? 'selected' : ''}>${s.name}</option>`).join('')}</select></div>
      <div class="row"><label>Label</label><input id="ictText" value="${(d.text || ictSpec(d).label).replace(/"/g, '&quot;')}"></div>
      <div class="row"><label><input type="checkbox" id="ictExt" ${d.extend ? 'checked' : ''}> Extend right</label></div>`;
  }
  if (d.type === 'fib') h += `<div class="row"><label>Levels</label><input id="fibLv" value="${(d.levels || FIB_DEF).join(', ')}"></div>
    <div class="row"><label><input type="checkbox" id="fibExt" ${d.extend ? 'checked' : ''}> Extend right</label><button id="fibRev">⇅ Reverse</button><button id="fibDef">Default</button></div>`;
  box.innerHTML = h;
  if (d.type === 'ictline' || d.type === 'ictbox') {
    $('#ictKindSel').onchange = e => { d.kind = e.target.value; d.color = ICT_KINDS[d.kind].color; delete d.text; showSel(); saveDrawings(); };
    $('#ictText').onchange = e => { d.text = e.target.value || undefined; saveDrawings(); };
    $('#ictExt').onchange = e => { d.extend = e.target.checked; saveDrawings(); };
  }
  if (d.type === 'fib') {
    $('#fibLv').onchange = e => { const v = e.target.value.split(',').map(Number).filter(x => isFinite(x)); if (v.length) { d.levels = v; saveDrawings(); } };
    $('#fibExt').onchange = e => { d.extend = e.target.checked; saveDrawings(); };
    $('#fibRev').onclick = () => { d.pts.reverse(); saveDrawings(); };
    $('#fibDef').onclick = () => { delete d.levels; showSel(); saveDrawings(); };
  }
  $('#selColor').oninput = e => { d.color = e.target.value; saveDrawings(); };
  $('#selDel').onclick = () => { deleteSel(); };
  if ($('#selSend')) $('#selSend').onclick = () => sendPosition(d, $('#selOrdType').value);
}
function deleteSel() { if (!selected) return; if (selected === insD) { insD = null; $('#insightModal').classList.add('hidden'); } drawings = drawings.filter(x => x !== selected); selected = null; showSel(); saveDrawings(); }
async function sendPosition(d, how) {
  const L = posLevels(d), side = L.dir === 1 ? 'buy' : 'sell';
  let type = 'market';
  if (how === 'auto') type = (L.entry - (side === 'buy' ? S.ask : S.bid)) * L.dir < 0 ? 'limit' : 'stop';
  const r = await api('/api/order', {side, type, price: L.entry, sl: L.stop, tp: L.target, risk_pct: +$('#qRisk').value, tag: $('#qTag').value || ($('#tTag').value || ''), source: 'position tool', confluences: confList()});
  S = r.state; renderState(); toast(`${side.toUpperCase()} ${type} sent`);
}
function ctxMenu(x, y, d) {
  closeMenus(); const m = document.createElement('div'); m.className = 'menu'; m.style.left = x + 'px'; m.style.top = y + 'px';
  const items = [['Delete', deleteSel], ['Clone', () => { const k = JSON.parse(JSON.stringify(d)); k.id = Math.random(); drawings.push(k); selected = k; saveDrawings(); }]];
  if ((d.type === 'long' || d.type === 'short') && !LIVE && !d.sym) items.unshift(['Send as order', () => sendPosition(d, 'auto')]);
  items.forEach(([t, f]) => { const it = document.createElement('div'); it.textContent = t; it.onclick = () => { closeMenus(); f(); }; m.appendChild(it); });
  document.body.appendChild(m); clampMenu(m);
}
function clampMenu(m) {
  const r = m.getBoundingClientRect();
  m.style.left = Math.max(4, Math.min(r.left, innerWidth - r.width - 4)) + 'px';
  const top = Math.max(4, Math.min(r.top, innerHeight - 60)); m.style.top = top + 'px'; m.style.maxHeight = (innerHeight - top - 8) + 'px';
}
function closeMenus() { $$('.menu').forEach(m => m.remove()); }
document.addEventListener('mousedown', e => { if (!e.target.closest('.menu') && !e.target.closest('#bGoto') && !e.target.closest('#bInd') && !e.target.closest('#bMarkers') && !e.target.closest('#bCmp') && !e.target.closest('#bRand') && !e.target.closest('#bMag') && !e.target.closest('#tools [data-tool=ict]')) closeMenus(); });

// overlay extras
function drawTrades(c, g, w) {
  if (!S || LIVE || c.sym) return;
  for (const tr of (MK.showClosed ? S.trades : [])) {
    if (isHidden(tr.id)) continue;
    const x1 = X(c, tr.entry_time), x2 = X(c, tr.exit_time), y1 = Y(c, tr.entry), y2 = Y(c, tr.exit);
    if ([x1, x2, y1, y2].includes(null) || (x2 < 0 && x1 < 0)) continue;
    const col = tr.pnl >= 0 ? '#26a69a' : '#ef5350';
    g.strokeStyle = col; g.lineWidth = 1.5; g.setLineDash([5, 4]); g.beginPath(); g.moveTo(x1, y1); g.lineTo(x2, y2); g.stroke(); g.setLineDash([]);
    g.fillStyle = tr.side === 'long' ? '#26a69a' : '#ef5350';
    g.beginPath(); const s = tr.side === 'long' ? 1 : -1; g.moveTo(x1, y1); g.lineTo(x1 - 5, y1 + 9 * s); g.lineTo(x1 + 5, y1 + 9 * s); g.fill();
    g.fillStyle = col; g.beginPath(); g.arc(x2, y2, 3.5, 0, 6.3); g.fill();
    label(g, x2 + 5, y2 - 4, (tr.r != null ? (tr.r >= 0 ? '+' : '') + tr.r.toFixed(2) + 'R' : money(tr.pnl)), col);
  }
  for (const p of (MK.showOpen ? S.positions : [])) {
    if (isHidden(p.id)) continue;
    const x1 = X(c, p.entry_time), ye = Y(c, p.entry); if (x1 == null || ye == null) continue;
    const xr = w;
    g.globalAlpha = .12;
    if (p.tp != null) { const yt = Y(c, p.tp); g.fillStyle = '#26a69a'; g.fillRect(x1, Math.min(ye, yt), xr - x1, Math.abs(yt - ye)); }
    if (p.sl != null) { const ys = Y(c, p.sl); g.fillStyle = '#ef5350'; g.fillRect(x1, Math.min(ye, ys), xr - x1, Math.abs(ys - ye)); }
    g.globalAlpha = 1;
  }
}
function drawLevels(c, g, w) {
  if (!S || !S.levels || LIVE || c.sym) return;
  const colors = {PDH: '#e91e63', PDL: '#e91e63', 'Asia H': STYLE.sessAsia, 'Asia L': STYLE.sessAsia, 'London H': STYLE.sessLondon, 'London L': STYLE.sessLondon,
    'Midnight open': '#bdbdbd', 'Day open (18:00)': '#757575', 'NY open 09:30': STYLE.sessNY};
  for (const [k, v] of Object.entries(S.levels)) {
    const y = Y(c, v); if (y == null) continue;
    g.strokeStyle = colors[k] || '#999'; g.lineWidth = 1; g.setLineDash(k.includes('open') ? [6, 4] : [2, 3]);
    g.beginPath(); g.moveTo(w * 0.55, y); g.lineTo(w, y); g.stroke(); g.setLineDash([]);
    label(g, w * 0.55 + 2, y - 3, `${k} ${fp(v)}`, colors[k] || '#999');
  }
}
function drawSessions(c, g, w, h) {
  if (TFMIN[c.tf] > 60) return;
  const B = c.bars; if (!B.t.length) return;
  const r = c.chart.timeScale().getVisibleLogicalRange(); if (!r) return;
  const t0 = logicalToTime(c, Math.max(0, Math.floor(r.from))), t1 = logicalToTime(c, Math.ceil(r.to));
  const segs = [['Asia', 20 * 60, 24 * 60, STYLE.sessAsia], ['London KZ', 120, 300, STYLE.sessLondon], ['NY AM KZ', 420, 600, STYLE.sessNY], ['NY PM', 810, 960, STYLE.sessNY]];
  for (let day = Math.floor(t0 / 86400) - 1; day <= Math.floor(t1 / 86400); day++) {
    for (const [nm, a, b, col] of segs) {
      const xa = X(c, day * 86400 + a * 60), xb = X(c, day * 86400 + b * 60);
      if (xa == null || xb == null || xb < 0 || xa > w) continue;
      g.globalAlpha = .07; g.fillStyle = col; g.fillRect(xa, 0, xb - xa, h); g.globalAlpha = .9; label(g, xa + 2, 12, nm, col); g.globalAlpha = 1;
    }
  }
}

// ---------------------------------------------------------------- day / session markers
const hm = s => { const [h, m] = s.split(':').map(Number); return h * 3600 + m * 60; };
function lb(a, t) { let lo = 0, hi = a.length; while (lo < hi) { const m = (lo + hi) >> 1; if (a[m] < t) lo = m + 1; else hi = m; } return lo; }
function rangeHL(c, t0, t1) {     // high/low of loaded bars with time in [t0, t1)
  const B = c.bars, i0 = lb(B.t, t0), i1 = lb(B.t, t1); if (i1 <= i0) return null;
  let h = -Infinity, l = Infinity; for (let i = i0; i < i1; i++) { if (B.h[i] > h) h = B.h[i]; if (B.l[i] < l) l = B.l[i]; } return {h, l};
}
function vline(g, x, h, col, txt) { g.strokeStyle = col; g.lineWidth = 1; g.setLineDash([4, 4]); g.beginPath(); g.moveTo(x, 0); g.lineTo(x, h); g.stroke(); g.setLineDash([]); if (txt) label(g, x + 3, h - 6, txt, col); }
function hseg(g, xa, xb, y, col, txt, lw = 1.5) { if (y == null) return; g.strokeStyle = col; g.lineWidth = lw; g.setLineDash([]); g.beginPath(); g.moveTo(xa, y); g.lineTo(xb, y); g.stroke(); if (txt) label(g, xb + 3, y + 4, txt, col); }
// ---- ICT opens & gaps (MNO, NDOG, NWOG) and week high/low – built only from bars already on the chart (no look-ahead)
const WK = 7 * 86400, WK_OFF = 3 * 86400;                    // epoch day 0 was a Thursday; +3 days lines weeks up on Monday 00:00
const weekStart = (t, off) => Math.floor((t + WK_OFF + off) / WK) * WK - WK_OFF - off;
// gaps are measured on the 1-minute candles either side (e.g. 15:59 and 09:30), whatever the chart's timeframe
const G1 = new Map(); let G1q = new Map(), G1timer = null;
const g1Stamp = () => LIVE ? Math.floor(Date.now() / 60000) : T;
function g1(c, a, b) {                                         // → {t0,o0,h0,l0,c0, t1,o1,h1,l1,c1} or null while loading / not available
  const src = LIVE ? 'L:' + c.sym : 'R:' + (c.sym || ''), key = `${src}|${a}|${b}`, v = G1.get(key);
  if (v && v.ok) return v.d;
  if (v && (v.pending || v.at === g1Stamp())) return null;
  G1.set(key, {pending: true});
  if (!G1q.has(src)) G1q.set(src, new Set()); G1q.get(src).add(`${a}:${b}`);
  clearTimeout(G1timer); G1timer = setTimeout(g1Flush, 30);
  return null;
}
async function g1Flush() {
  const q = G1q; G1q = new Map();
  for (const [src, set] of q) {
    const pairs = [...set];
    try {
      for (let k = 0; k < pairs.length; k += 150) {
        const ch = pairs.slice(k, k + 150);
        const r = await api(`/api/candles1m?pairs=${ch.join(',')}` + (src.startsWith('R:') ? `&T=${T}&rsym=${encodeURIComponent(src.slice(2))}` : `&sym=${encodeURIComponent(src.slice(2))}`));
        ch.forEach((p, i) => G1.set(`${src}|${p.replace(':', '|')}`, r.c[i] ? {ok: true, d: r.c[i]} : {at: g1Stamp()}));
      }
    } catch (e) { pairs.forEach(p => G1.set(`${src}|${p.replace(':', '|')}`, {at: g1Stamp()})); }
  }
  drawAll();
}
function gap1m(c, a, b) {                                      // 1-minute candle before a and at/after b, as gap edges
  const d = g1(c, a, b); if (!d) return null;
  return {c: d.c0, o: d.o1, t0: d.t0, t1: d.t1, h0: d.h0, l0: d.l0, h1: d.h1, l1: d.l1};
}
function gapAt(c, t) {                                         // last 1m candle before boundary t, first 1m candle of the next session
  const B = c.bars, i = lb(B.t, t); if (i <= 0 || i >= B.t.length) return null;
  if (B.t[i] - t > 4 * 86400 || t - B.t[i - 1] > 4 * 86400) return null;   // long holiday / data hole
  return gap1m(c, Math.min(t, B.t[i]), B.t[i]);
}
function gapBox(c, g, w, t, gp, col, name, lastT) {
  const xs = X(c, gp.t0 ?? t), xe = X(c, lastT) ?? w; if (xs == null || xs > w || xe < 0) return;   // starts at the prior session's closing candle
  let e1 = gp.c, e2 = gp.o;
  if (MK.gapEdge !== 'co' && gp.h0 != null) {                // full range of both 1m candles: gap up = 15:59 low → 09:30 high, gap down = 15:59 high → 09:30 low
    const up = gp.o >= gp.c; e1 = up ? Math.min(gp.l0, gp.l1) : Math.max(gp.h0, gp.h1); e2 = up ? Math.max(gp.h0, gp.h1) : Math.min(gp.l0, gp.l1);
  }
  gp = Object.assign({}, gp, {c: e1, o: e2});
  const y1 = Y(c, gp.c), y2 = Y(c, gp.o); if (y1 == null || y2 == null) return;
  const xa = Math.max(xs, 0), xb = Math.min(xe, w), top = Math.min(y1, y2), ht = Math.max(Math.abs(y2 - y1), 1);
  g.globalAlpha = 0.16; g.fillStyle = col; g.fillRect(xa, top, xb - xa, ht); g.globalAlpha = 1;
  hseg(g, xa, xb, y1, col, '', 1); hseg(g, xa, xb, y2, col, '', 1);
  g.strokeStyle = col; g.lineWidth = 1; g.setLineDash([2, 3]); g.beginPath(); g.moveTo(xa, (y1 + y2) / 2); g.lineTo(xb, (y1 + y2) / 2); g.stroke(); g.setLineDash([]);
  label(g, xa + 3, top - 3, `${name} ${fmtT(t).slice(5, 10)} · CE ${fp((gp.c + gp.o) / 2)}`, col);
}
// ---- SMT divergence: swing highs/lows of this chart vs another symbol on the same timeframe and replay time
function smtRefKey(c) {
  if (LIVE || !CMPL.compare.length) return null;
  const own = c.sym || '', auto = own === '' ? CMPL.compare[0].key : '';
  let k = MK.smtRef === '_trade' ? '' : (MK.smtRef && MK.smtRef !== 'auto' ? MK.smtRef : auto);
  if (k !== '' && !CMPL.compare.some(x => x.key === k)) k = auto;
  return k === own ? auto : k;
}
function smtRef(c) {
  const k = smtRefKey(c); if (k === null) return null;
  const R = c.ref;
  if (R && R.key === k && R.tf === c.tf && R.T === T && R.sess === SESS) return R.b;
  if (!c.refPending) {
    c.refPending = true; const want = {key: k, tf: c.tf, T, sess: SESS};
    api(`/api/bars?tf=${c.tf}&T=${T}&n=1500&sess=${SESS}&sym=${encodeURIComponent(k)}`).then(b => { c.ref = Object.assign(want, {b}); })
      .catch(() => {}).finally(() => { c.refPending = false; drawAll(); });
  }
  return R && R.key === k && R.tf === c.tf ? R.b : null;          // previous step's data while the new one loads
}
function drawSMT(c, g, w) {
  const B = smtRef(c), A = c.bars; if (!B || !B.t.length || A.t.length < 12) return;
  const k = MK.smtK || 3, n = A.t.length, rk = smtRefKey(c), name = rk === '' ? SYMBOL : (CMPL.compare.find(x => x.key === rk)?.name || rk);
  const win = (t0, t1, hi) => { let v = hi ? -Infinity : Infinity; for (let i = lb(B.t, t0); i < B.t.length && B.t[i] <= t1; i++) v = hi ? Math.max(v, B.h[i]) : Math.min(v, B.l[i]); return isFinite(v) ? v : null; };
  const piv = hi => { const out = []; for (let i = Math.max(k, n - 400); i < n - 1 - k; i++) {   // confirmed by k closed candles on each side
      let ok = true; for (let j = 1; j <= k && ok; j++) ok = hi ? (A.h[i] > A.h[i - j] && A.h[i] >= A.h[i + j]) : (A.l[i] < A.l[i - j] && A.l[i] <= A.l[i + j]);
      if (ok) out.push(i); } return out; };
  for (const hi of [true, false]) {
    const P = piv(hi);
    for (let q = 1; q < P.length; q++) {
      const i1 = P[q - 1], i2 = P[q], a1 = hi ? A.h[i1] : A.l[i1], a2 = hi ? A.h[i2] : A.l[i2];
      const b1 = win(A.t[i1 - k], A.t[i1 + k], hi), b2 = win(A.t[i2 - k], A.t[i2 + k], hi); if (b1 == null || b2 == null) continue;
      if ((hi ? a2 > a1 : a2 < a1) === (hi ? b2 > b1 : b2 < b1)) continue;      // both made (or both failed) the new extreme – no divergence
      const x1 = X(c, A.t[i1]), x2 = X(c, A.t[i2]); if (x1 == null || x2 == null || x2 < 0 || x1 > w) continue;
      const y1 = Y(c, a1), y2 = Y(c, a2), col = hi ? '#ef5350' : '#26a69a';
      g.strokeStyle = col; g.lineWidth = 2; g.setLineDash([]); g.beginPath(); g.moveTo(x1, y1); g.lineTo(x2, y2); g.stroke();
      label(g, x2 + 4, hi ? y2 - 4 : y2 + 12, `SMT ${hi ? '▼' : '▲'} vs ${name}`, col);
    }
  }
}
function drawIctOpens(c, g, w, h, tfs, tA, tB, lastT) {
  const B = c.bars, now = B.t.at(-1);
  if (MK.smt) drawSMT(c, g, w);
  if (MK.nwog) {                                               // Friday close → Sunday 18:00 ET open, last N weeks, extended right
    let ws = weekStart(now, 6 * 3600), n = 0;
    for (let k = 0; k < 12 && n < (MK.nwogN || 3); k++, ws -= WK) { const gp = gapAt(c, ws); if (!gp) continue; n++; gapBox(c, g, w, ws, gp, '#ab47bc', 'NWOG', lastT); }
  }
  if (MK.ndog && tfs < 86400 && !(SESS === 'rth' && !LIVE)) {   // on RTH charts the 18:00 open isn't there, so NDOG would just repeat the RTH gap                                // 17:00 close → 18:00 ET open (Mon–Thu evenings), last N days, extended right
    let d = Math.floor((now + 6 * 3600) / 86400) * 86400 - 6 * 3600, n = 0;
    for (let k = 0; k < 15 && n < (MK.ndogN || 3); k++, d -= 86400) {
      if (d === weekStart(d, 6 * 3600)) continue;            // Sunday 18:00 is the week's open (NWOG), not an NDOG
      const gp = gapAt(c, d); if (!gp || gp.t1 - gp.t0 > 86400) continue; n++; gapBox(c, g, w, d, gp, '#29b6f6', 'NDOG', lastT);
    }
  }
  if (MK.rthGap && tfs < 86400) {                             // regular-hours gap: prior session's 16:00 close → today's 09:30 open
    const tod = t => ((t % 86400) + 86400) % 86400;
    for (let d = Math.floor(tA / 86400) * 86400 - 86400; d <= tB; d += 86400) {
      const o = d + 34200, i = lb(B.t, o); if (i <= 0 || i >= B.t.length || B.t[i] !== o) continue;   // needs a candle that starts at 09:30
      let k = i - 1; while (k >= 0 && B.t[k] > o - 5 * 86400 && (tod(B.t[k]) >= 57600 || tod(B.t[k]) < 34200)) k--;
      if (k < 0 || B.t[k] <= o - 5 * 86400) continue;
      const xe = Math.min(d + 57600, lastT); if ((X(c, xe) ?? -1) < 0) continue;
      const end = Math.min(B.t[k] + tfs, Math.floor(B.t[k] / 86400) * 86400 + 57600);   // 16:00 of that session
      const gp = gap1m(c, end, o); if (gp) gapBox(c, g, w, o, gp, '#66bb6a', 'RTH gap', xe);
    }
  }
  if (MK.mno && tfs < 86400) {                                 // New York midnight open, drawn across that day
    for (let d = Math.floor(tA / 86400) * 86400; d <= tB; d += 86400) {
      const i = lb(B.t, d); if (i >= B.t.length || B.t[i] !== d) continue;   // needs a candle that starts at 00:00
      const xs = X(c, d), xe = X(c, Math.min(d + 86400, lastT)); if (xs == null || xe == null || xe < 0 || xs > w) continue;
      const y = Y(c, B.o[i]); g.setLineDash([6, 3]); hseg(g, Math.max(xs, 0), Math.min(xe, w), y, '#ffa726', '', 1.5); g.setLineDash([]);
      label(g, Math.max(xs, 0) + 3, y - 3, 'MNO ' + fp(B.o[i]), '#ffa726');
    }
  }
  if (MK.weekHL) {                                             // each week's high/low; last finished week extended right as PWH / PWL
    const off = MK.dayStart === '18:00' ? 6 * 3600 : 0, col = '#ff7043', curW = weekStart(now, off);
    for (let ws = weekStart(tA, off); ws <= tB; ws += WK) {
      if (ws >= curW) break;
      const hl = rangeHL(c, ws, ws + WK); if (!hl) continue;
      const xs = X(c, ws), xe = X(c, ws + WK); if (xs == null || xe == null || xe < 0 || xs > w) continue;
      hseg(g, Math.max(xs, 0), Math.min(xe, w), Y(c, hl.h), col, '', 2); hseg(g, Math.max(xs, 0), Math.min(xe, w), Y(c, hl.l), col, '', 2);
    }
    const pw = rangeHL(c, curW - WK, curW);
    if (pw) { const xs = Math.max(X(c, curW) ?? 0, 0), xe = Math.min(X(c, lastT) ?? w, w);
      if (xe > xs) { g.setLineDash([6, 3]); hseg(g, xs, xe, Y(c, pw.h), col, '', 1.5); hseg(g, xs, xe, Y(c, pw.l), col, '', 1.5); g.setLineDash([]);
        label(g, xs + 3, Y(c, pw.h) - 3, 'PWH ' + fp(pw.h), col); label(g, xs + 3, Y(c, pw.l) + 12, 'PWL ' + fp(pw.l), col); } }
  }
}
function drawMarkers(c, g, w, h) {
  const tfs = TFMIN[c.tf] * 60, B = c.bars; if (!B.t.length) return;
  if (tfs >= 86400) {                                          // daily charts: only the weekly items
    const r = c.chart.timeScale().getVisibleLogicalRange(); if (!r) return;
    const lastT = B.t.at(-1) + tfs; drawIctOpens(c, g, w, h, tfs, logicalToTime(c, Math.max(0, Math.floor(r.from))), Math.min(logicalToTime(c, Math.ceil(r.to)), lastT), lastT); return;
  }
  const r = c.chart.timeScale().getVisibleLogicalRange(); if (!r) return;
  const lastT = B.t.at(-1) + tfs;
  const tA = logicalToTime(c, Math.max(0, Math.floor(r.from))), tB = Math.min(logicalToTime(c, Math.ceil(r.to)), lastT);
  const dayCol = THEME === 'light' ? '#78909c' : '#90a4ae';
  drawIctOpens(c, g, w, h, tfs, tA, tB, lastT);
  if (MK.dowLabels) {                                          // weekday name centred over each day
    const off = MK.dayStart === '18:00' ? 6 * 3600 : 0;
    g.font = 'bold 12px sans-serif'; g.textAlign = 'center';
    for (let k = Math.floor((tA + off) / 86400); k <= Math.floor((tB + off) / 86400); k++) {
      const ds = k * 86400 - off, de = ds + 86400; if (!rangeHL(c, ds, de)) continue;
      const xs = Math.max(X(c, ds) ?? 0, 0), xe = Math.min(X(c, Math.min(de, lastT)) ?? w, w); if (xe - xs < 34) continue;
      g.fillStyle = dayCol; g.globalAlpha = 0.85; g.fillText(DOW[new Date(k * 86400 * 1000).getUTCDay()] + (xe - xs > 90 ? ' ' + fmtT(k * 86400).slice(5, 10) : ''), (xs + xe) / 2, 36); g.globalAlpha = 1;
    }
    g.textAlign = 'left';
  }
  if (MK.daySep || MK.dayHL) {
    const off = MK.dayStart === '18:00' ? 6 * 3600 : 0, ink2 = lightBg() ? '#000' : '#cfd8dc';
    for (let k = Math.floor((tA + off) / 86400); k <= Math.floor((tB + off) / 86400); k++) {
      const ds = k * 86400 - off, de = ds + 86400;
      const hl = rangeHL(c, ds, de); if (!hl) continue;
      const xs = X(c, ds), xe = X(c, Math.min(de, lastT));
      const lab = MK.dayLabels && (X(c, de) ?? w) - (xs ?? 0) > 90;
      if (MK.daySep && xs != null && xs >= 0 && xs <= w) {               // dotted day separator (ICT style)
        g.strokeStyle = ink2; g.globalAlpha = 1; g.lineWidth = 1; g.setLineDash([3, 3]); g.beginPath(); g.moveTo(xs, 0); g.lineTo(xs, h); g.stroke(); g.setLineDash([]); g.globalAlpha = 1;
        if (lab) label(g, xs + 3, h - 6, DOW[new Date(k * 86400 * 1000).getUTCDay()] + ' ' + fmtT(k * 86400).slice(5, 10), dayCol);
      }
      if (MK.dayHL && de <= (LIVE ? lastT - tfs : T) && xe != null && xe >= 0) {                  // only once the day has closed                              // solid high / low spanning the day
        const xa = Math.max(xs ?? 0, 0);
        hseg(g, xa, xe, Y(c, hl.h), ink2, lab ? 'H ' + fp(hl.h) : '', 2); hseg(g, xa, xe, Y(c, hl.l), ink2, lab ? 'L ' + fp(hl.l) : '', 2);
      }
    }
  }
  if (tfs > 3600) return;                             // sessions are too short for 2H/4H candles
  const cols = {asia: STYLE.sessAsia, london: STYLE.sessLondon, ny: STYLE.sessNY};
  for (const [k, s] of Object.entries(MK.sess)) {
    if (!s.v && !s.hl) continue;
    let a = hm(s.start), b = hm(s.end); if (b <= a) b += 86400;
    for (let d = Math.floor(tA / 86400) - 1; d <= Math.floor(tB / 86400); d++) {
      const ws = d * 86400 + a, we = d * 86400 + b; if (ws >= lastT || we < tA) continue;
      const hl = rangeHL(c, ws, we); if (!hl) continue;
      const xs = X(c, ws), xe = X(c, Math.min(we, lastT)), col = cols[k];
      const roomy = xs != null && xe != null && xe - xs > 70;      // only label when there is space
      if (s.v) { if (xs != null) vline(g, xs, h, col, roomy ? s.name + ' open' : ''); if (we <= lastT) { const x2 = X(c, we); if (x2 != null) vline(g, x2, h, col, ''); } }
      if (s.hl && xe != null && xe >= 0) {
        const xa = Math.max(xs ?? 0, 0);
        hseg(g, xa, xe, Y(c, hl.h), col, roomy || we > lastT ? `${s.name} H ${fp(hl.h)}` : ''); hseg(g, xa, xe, Y(c, hl.l), col, roomy || we > lastT ? `${s.name} L ${fp(hl.l)}` : '');
      }
    }
  }
}
function cmpNote(c) {                                          // compare chart outside its file's dates -> say so instead of a blank chart
  const e = c.cell.querySelector('.cnote'); if (!e || LIVE) return;
  const x = c.sym && CMPL.compare.find(k => k.key === c.sym), day = t => fmtT(t).slice(0, 10);
  if (!x) { e.textContent = ''; return; }
  e.textContent = T < x.first ? `⚠ ${x.name} data starts ${day(x.first)} – replay is at ${day(T)}. Start a session in that range to compare.`
    : (T - 86400 * 4 > x.last ? `⚠ ${x.name} data ends ${day(x.last)}.` : '');
  if (!c.bars.t.length) c.cell.querySelector('.ohlc').textContent = '';
}
function symHeads() {                                          // symbol pickers in chart titles + order-panel label
  const many = CMPL.compare.length > 0;
  charts.forEach(c => {
    if (LIVE) return;
    const sp = c.cell.querySelector('.sym'), sel = c.cell.querySelector('.symSel'); if (!sel) return;
    sel.innerHTML = `<option value="">${SYMBOL} ✓</option>` + CMPL.compare.map(x => `<option value="${x.key}">${x.name}</option>`).join('');
    sel.value = c.sym || ''; sel.classList.toggle('hidden', !many); sp.classList.toggle('hidden', many);
  });
  $('#tradeSym').textContent = many ? `· orders go to ${SYMBOL}` : '';
}
async function cmpRefresh() { try { CMPL = await api('/api/compare'); } catch (e) {} if (CMPL.trade.name) SYMBOL = CMPL.trade.name; symHeads(); }
async function cmpRestore() {                                   // reload last session's compare files, put them back on their charts
  for (const p of ls('cmpFiles') || []) { try { await api('/api/compare/load', {path: p}, 120000); } catch (e) {} }
  await cmpRefresh();
  const cfg = ls('charts') || [];
  for (const c of charts) { const k = cfg[c.i]?.csym; if (k && CMPL.compare.some(x => x.key === k) && c.sym !== k) { c.sym = k; symHeads(); loadChart(c); } }
}
$('#bCmp').onclick = async e => {
  closeMenus(); const m = document.createElement('div'); m.className = 'menu'; const r = e.target.getBoundingClientRect(); m.style.left = r.left + 'px'; m.style.top = r.bottom + 4 + 'px';
  m.innerHTML = '<div class="mrow">Loading…</div>'; document.body.appendChild(m);
  const [L, F] = await Promise.all([api('/api/compare'), api('/api/data/files')]); CMPL = L;
  const stem = p => p.split(/[\\/]/).pop().replace(/\.csv$/i, ''), day = t => fmtT(t).slice(0, 10);
  const others = (F.files || []).filter(f => !f.current);
  m.innerHTML = `<div class="mh">Trading symbol</div><div class="mrow"><b>${L.trade.name}</b>&nbsp;<span class="k">${L.trade.csv}</span></div>
    <div class="mrow" style="color:var(--mut);font-size:11px;max-width:420px">Orders, positions and stats use this symbol. To trade a different one, choose it under <b>Symbol</b> when you start or resume a session.</div>
    <div class="mh">Compare with (view only, same replay clock)</div>` +
    (others.length ? others.map(f => `<div class="mrow"><label><input type="checkbox" data-cmp="${f.path}" ${L.compare.some(x => x.key === stem(f.path)) ? 'checked' : ''}> ${f.symbol} ${f.price} <span class="k">${f.first ? day(f.first) + ' → ' + day(f.last) : ''} · ${f.mb} MB</span></label></div>`).join('')
      : '<div class="mrow k">No other data files – download one with 📥 Data.</div>') +
    `<div class="mrow" style="color:var(--mut);font-size:11px;max-width:420px">Then choose the symbol in a chart's title. For divergences turn on <b>SMT</b> in Markers. Loading a large file takes a few seconds.</div>`;
  clampMenu(m);
  m.querySelectorAll('[data-cmp]').forEach(cb => cb.onchange = async () => {
    const path = cb.dataset.cmp; cb.disabled = true;
    try {
      CMPL = cb.checked ? await api('/api/compare/load', {path}, 180000) : await api('/api/compare/unload', {key: stem(path)});
      ls('cmpFiles', CMPL.compare.map(x => others.find(f => stem(f.path) === x.key)?.path).filter(Boolean));
      charts.forEach(c => { if (c.sym && !CMPL.compare.some(x => x.key === c.sym)) { c.sym = null; loadChart(c); } });
      symHeads(); saveChartCfg(); toast(cb.checked ? 'Loaded – pick it in a chart title.' : 'Removed.');
    } catch (err) { cb.checked = !cb.checked; toast(err.message, 5000); }
    cb.disabled = false;
  });
};
$('#bMarkers').onclick = e => {
  closeMenus(); const m = document.createElement('div'); m.className = 'menu'; const r = e.target.getBoundingClientRect(); m.style.left = r.left + 'px'; m.style.top = r.bottom + 4 + 'px';
  const cb = (k, txt, v) => `<label><input type="checkbox" data-mk="${k}" ${v ? 'checked' : ''}> ${txt}</label>`;
  m.innerHTML = `<div class="mh">Daily</div><div class="mrow">${cb('daySep', 'Day separator lines (dotted)', MK.daySep)}</div><div class="mrow">${cb('dayHL', 'Day high / low lines', MK.dayHL)}</div>
    <div class="mrow">Day starts <select data-ds><option value="00:00" ${MK.dayStart === '00:00' ? 'selected' : ''}>00:00 midnight ET</option><option value="18:00" ${MK.dayStart === '18:00' ? 'selected' : ''}>18:00 ET (futures)</option></select></div>
    <div class="mrow">${cb('dayLabels', 'Show date / price labels', MK.dayLabels)}</div>
    <div class="mrow">${cb('dowLabels', 'Day-of-week labels (Mon, Tue …) at the top of each day', MK.dowLabels)}</div>
    <div class="mh">Weekly</div><div class="mrow">${cb('weekHL', 'Week high / low lines (+ previous week PWH / PWL extended)', MK.weekHL)}</div>
    <div class="mh">ICT opens &amp; gaps</div>
    <div class="mrow">${cb('mno', 'Midnight Open (MNO) – 00:00 ET', MK.mno)}</div>
    <div class="mrow">${cb('ndog', 'NDOG – new day opening gap (17:00 close → 18:00 open; ETH charts only)', MK.ndog)} <select data-mkn="ndogN">${[1, 2, 3, 4, 5].map(n => `<option ${n === (MK.ndogN || 3) ? 'selected' : ''}>${n}</option>`).join('')}</select></div>
    <div class="mrow">${cb('nwog', 'NWOG – new week opening gap (Fri close → Sun 18:00 open)', MK.nwog)} <select data-mkn="nwogN">${[1, 2, 3, 4, 5].map(n => `<option ${n === (MK.nwogN || 3) ? 'selected' : ''}>${n}</option>`).join('')}</select></div>
    <div class="mrow">${cb('rthGap', 'RTH gap – prior 16:00 close → 09:30 open (shown for each session)', MK.rthGap)}</div>
    <div class="mrow">Gap edges <select data-mkv="gapEdge"><option value="wick" ${MK.gapEdge !== 'co' ? 'selected' : ''}>full 1m candles – gap up: close candle low → open candle high (down: high → low)</option><option value="co" ${MK.gapEdge === 'co' ? 'selected' : ''}>close → open of the 1m candles (classic ICT)</option></select></div>
    <div class="mrow" style="color:var(--mut);font-size:11px">Gaps show the most recent ones (number on the right), boxed with their CE (midpoint), extended to the latest candle.</div>
    <div class="mh">SMT divergence (replay · load a symbol with ⇄ Compare)</div>
    <div class="mrow">${cb('smt', 'Mark SMT divergences between swing highs / lows', MK.smt)}</div>
    <div class="mrow">Compare against <select data-mkv="smtRef"><option value="auto" ${!MK.smtRef || MK.smtRef === 'auto' ? 'selected' : ''}>auto – the other symbol</option><option value="_trade" ${MK.smtRef === '_trade' ? 'selected' : ''}>${SYMBOL} (trading)</option>${CMPL.compare.map(x => `<option value="${x.key}" ${MK.smtRef === x.key ? 'selected' : ''}>${x.name}</option>`).join('')}</select>
      &nbsp;Swing size <select data-mkn="smtK">${[2, 3, 4, 5].map(n => `<option ${n === (MK.smtK || 3) ? 'selected' : ''}>${n}</option>`).join('')}</select></div>
    <div class="mrow" style="color:var(--mut);font-size:11px;max-width:420px">Red ▼ = one symbol made a higher high, the other didn't (bearish). Green ▲ = one made a lower low, the other didn't (bullish). Swings are confirmed by that many closed candles on each side, so nothing uses future candles.</div>
    <div class="mh">Sessions (ET · charts 1H and below)</div>` +
    Object.entries(MK.sess).map(([k, s]) => `<div class="mrow"><b style="width:74px">${s.name}</b><input type="time" data-st="${k}.start" value="${s.start}">–<input type="time" data-st="${k}.end" value="${s.end}"></div>
      <div class="mrow" style="padding-left:88px">${cb(k + '.v', 'Open/close lines', s.v)} ${cb(k + '.hl', 'High / low', s.hl)}</div>`).join('') +
    `<div class="mh">Trades on chart</div><div class="mrow">${cb('showOpen', 'Show open positions & orders', MK.showOpen)}</div><div class="mrow">${cb('showClosed', 'Show closed trades', MK.showClosed)}</div>
     <div class="mrow" style="color:var(--mut);font-size:11px">Hide single trades with 👁 in the Positions / Orders / History tabs.</div>`;
  document.body.appendChild(m); clampMenu(m);
  m.onchange = ev => {
    const t = ev.target;
    if (t.dataset.mk) { const [a, b] = t.dataset.mk.split('.'); if (b) MK.sess[a][b] = t.checked; else MK[a] = t.checked; }
    if (t.dataset.ds !== undefined) MK.dayStart = t.value;
    if (t.dataset.mkn) MK[t.dataset.mkn] = +t.value;
    if (t.dataset.mkv) MK[t.dataset.mkv] = t.value;
    if (t.dataset.st && t.value) { const [a, b] = t.dataset.st.split('.'); MK.sess[a][b] = t.value; }
    ls('markers3', MK); updatePriceLines(); syncDayBtn();
  };
};
function syncDayBtn() { $('#bDays').classList.toggle('on', MK.daySep && MK.dayHL); }
$('#bDays').onclick = () => { const on = !(MK.daySep && MK.dayHL); MK.daySep = MK.dayHL = on; ls('markers3', MK); syncDayBtn(); };
syncDayBtn();
$('#bTheme').onclick = () => setTheme(THEME === 'light' ? 'dark' : 'light');

// ---------------------------------------------------------------- price lines (positions/orders)

function updatePriceLines() {
  for (const c of charts) {
    c.priceLines.forEach(l => c.cs.removePriceLine(l)); c.priceLines = [];
    if (!S || LIVE || c.sym) continue;
    const add = (price, color, title, style = 0) => c.priceLines.push(c.cs.createPriceLine({price, color, lineWidth: 1, lineStyle: style, axisLabelVisible: true, title}));
    if (!MK.showOpen) continue;
    for (const p of S.positions) {
      if (isHidden(p.id)) continue;
      add(p.entry, '#90a4ae', `#${p.id} ${p.side} ${p.units} ${money(p.upnl)}`, 2);
      if (p.sl != null) add(p.sl, '#ef5350', `SL #${p.id}`);
      if (p.tp != null) add(p.tp, '#26a69a', `TP #${p.id}`);
    }
    for (const o of S.orders) {
      if (isHidden(o.id)) continue;
      add(o.price, '#ffb300', `#${o.id} ${o.side} ${o.type} ${o.units}`, 2);
      if (o.sl != null) add(o.sl, '#ef535099', `SL #${o.id}`, 1);
      if (o.tp != null) add(o.tp, '#26a69a99', `TP #${o.id}`, 1);
    }
  }
}

// ---------------------------------------------------------------- account UI
let tab = 'pos';
function renderState() {
  if (!S) return;
  const d = new Date(T * 1000);
  $('#clock').textContent = `${DOW[d.getUTCDay()]} ${fmtT(T)} ET`;
  $('#live').textContent = S.live ? 'LIVE' : 'REVIEWING PAST'; $('#live').style.background = S.live ? '#1b5e20' : '#8d6e00';
  $('#qBid').textContent = fp(S.bid); $('#qAsk').textContent = fp(S.ask);
  const cls = v => v > 0 ? 'pos' : v < 0 ? 'neg' : '';
  $('#acct').innerHTML = `<span>Balance <b>${money(S.balance)}</b></span><span>Equity <b class="${cls(S.upnl)}">${money(S.equity)}</b></span>
    <span>Open P&L <b class="${cls(S.upnl)}">${money(S.upnl)}</b></span><span>Realized <b class="${cls(S.realized)}">${money(S.realized)}</b></span>
    <span>Trades <b>${S.n_trades}</b></span><span>Win <b>${S.win_rate == null ? '—' : (S.win_rate * 100).toFixed(0) + '%'}</b></span>`;
  renderTab(); updatePriceLines(); updateTicketInfo();
  $('#bPlay').textContent = playing ? '⏸' : '▶';
}
const esc = x => String(x ?? '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
function jrBtn(t) {                                             // 📝 button + short preview of the journal entry
  const has = t.notes || t.grade || t.followed_plan || t.emotion;
  const tags = [t.grade && `<b>${esc(t.grade)}</b>`, t.followed_plan && `plan: ${esc(t.followed_plan)}`, t.emotion && esc(t.emotion)].filter(Boolean).join(' · ');
  return `<button data-jr="${t.id}" title="${has ? esc(t.notes).slice(0, 300) : 'Add a journal note'}">📝${has ? '' : ' add'}</button>` +
    (has ? ` <span class="k" style="white-space:nowrap;overflow:hidden;text-overflow:ellipsis;display:inline-block;max-width:200px;vertical-align:middle">${tags}${tags && t.notes ? ' · ' : ''}${esc(t.notes).slice(0, 60)}</span>` : '');
}
let JR = null;
function jrOpen(id) {
  const t = S.positions.find(x => x.id === id) || S.trades.find(x => x.id === id); if (!t) return;
  if (playing) $('#bPlay').click();                                // pause while you write
  JR = id;
  $('#jrTitle').textContent = `Trade #${id} journal`;
  $('#jrInfo').innerHTML = t.exit_time ? `${t.side} ${t.units} @ ${fp(t.entry)} (${fmtT(t.entry_time)}) → ${fp(t.exit)} (${fmtT(t.exit_time)}) · ${t.exit_reason} · <b class="${t.pnl >= 0 ? 'pos' : 'neg'}">${money(t.pnl)}</b>${t.r != null ? ` · ${t.r}R` : ''}${t.tag ? ` · ${esc(t.tag)}` : ''}`
    : `Open ${t.side} ${t.units} @ ${fp(t.entry)} (${fmtT(t.entry_time)}) · P&L <b class="${t.upnl >= 0 ? 'pos' : 'neg'}">${money(t.upnl)}</b>${t.tag ? ` · ${esc(t.tag)}` : ''}`;
  $('#jrNotes').value = t.notes || ''; $('#jrGrade').value = t.grade || ''; $('#jrPlan').value = t.followed_plan || ''; $('#jrEmo').value = t.emotion || '';
  $('#jrModal').classList.remove('hidden'); $('#jrNotes').focus();
}
$('#jrCancel').onclick = () => $('#jrModal').classList.add('hidden');
$('#jrSave').onclick = async () => {
  try {
    const r = await api('/api/journal', {id: JR, notes: $('#jrNotes').value, grade: $('#jrGrade').value, followed_plan: $('#jrPlan').value, emotion: $('#jrEmo').value});
    S = r.state; renderState(); $('#jrModal').classList.add('hidden'); toast('Journal saved');
  } catch (e) { toast(e.message, 4000); }
};
function renderTab() {
  const b = $('#tabbody'); const cls = v => v > 0 ? 'pos' : v < 0 ? 'neg' : '';
  if (tab === 'pos') {
    if (!S.positions.length) { b.innerHTML = '<div style="padding:10px;color:var(--mut)">No open positions. Drag SL/TP lines on the chart to modify.</div>'; return; }
    b.innerHTML = `<table><tr><th>#</th><th>Side</th><th>Units</th><th>Entry</th><th>Opened</th><th>SL</th><th>TP</th><th>P&L</th><th>R</th><th>Tag</th><th>Journal</th><th></th><th>Chart</th></tr>${S.positions.map(p =>
      `<tr><td>${p.id}</td><td class="${p.side === 'long' ? 'pos' : 'neg'}">${p.side}</td><td>${p.units}</td><td>${fp(p.entry)}</td><td>${fmtT(p.entry_time)}</td>
      <td><input data-m="sl" data-id="${p.id}" type="number" step="0.25" value="${p.sl ?? ''}" style="width:86px"></td><td><input data-m="tp" data-id="${p.id}" type="number" step="0.25" value="${p.tp ?? ''}" style="width:86px"></td>
      <td class="${cls(p.upnl)}">${money(p.upnl)}</td><td class="${cls(p.r)}">${p.r ?? '—'}</td><td>${p.tag || ''}</td><td>${jrBtn(p)}</td>
      <td><button data-be="${p.id}">BE</button> <button data-half="${p.id}">½</button> <button data-close="${p.id}">Close</button></td><td><button class="eye" data-eye="${p.id}" title="Show / hide on chart">${isHidden(p.id) ? '🙈' : '👁'}</button></td></tr>`).join('')}</table>
      <div style="padding:6px"><button id="closeAll">Close all</button></div>`;
  } else if (tab === 'ord') {
    if (!S.orders.length) { b.innerHTML = '<div style="padding:10px;color:var(--mut)">No pending orders.</div>'; return; }
    b.innerHTML = `<table><tr><th>#</th><th>Side</th><th>Type</th><th>Price</th><th>Units</th><th>SL</th><th>TP</th><th>Tag</th><th></th><th>Chart</th></tr>${S.orders.map(o =>
      `<tr><td>${o.id}</td><td>${o.side}</td><td>${o.type}</td><td>${fp(o.price)}</td><td>${o.units}</td><td>${fp(o.sl)}</td><td>${fp(o.tp)}</td><td>${o.tag || ''}</td><td><button data-cancel="${o.id}">Cancel</button></td><td><button class="eye" data-eye="${o.id}" title="Show / hide on chart">${isHidden(o.id) ? '🙈' : '👁'}</button></td></tr>`).join('')}</table>`;
  } else if (tab === 'hist') {
    const tr = S.trades.slice().reverse();
    b.innerHTML = !tr.length ? '<div style="padding:10px;color:var(--mut)">No closed trades yet.</div>' : `<table><tr><th>#</th><th>Side</th><th>Entry time</th><th>Entry</th><th>Exit time</th><th>Exit</th><th>Reason</th><th>P&L</th><th>R</th><th>MFE R</th><th>MAE R</th><th>Session</th><th>Tag</th><th>Journal</th><th>Chart</th></tr>${tr.map(t =>
      `<tr><td>${t.id}</td><td>${t.side}</td><td>${fmtT(t.entry_time)}</td><td>${fp(t.entry)}</td><td>${fmtT(t.exit_time)}</td><td>${fp(t.exit)}</td><td>${t.exit_reason}</td><td class="${cls(t.pnl)}">${money(t.pnl)}</td><td class="${cls(t.r)}">${t.r ?? '—'}</td><td>${t.mfe_r ?? '—'}</td><td>${t.mae_r ?? '—'}</td><td>${t.session}</td><td>${t.tag || ''}</td><td style="text-align:left;max-width:260px">${jrBtn(t)}</td><td><button class="eye" data-eye="${t.id}" title="Show / hide on chart">${isHidden(t.id) ? '🙈' : '👁'}</button></td></tr>`).join('')}</table>`;
  } else {
    b.innerHTML = `<table><tr><th>Time</th><th>Event</th><th>Detail</th></tr>${S.events.slice().reverse().map(e => `<tr><td>${fmtT(e.t)}</td><td>${e.kind}</td><td style="text-align:left">${e.text}</td></tr>`).join('')}</table>`;
  }
}
$('#tabbody').addEventListener('click', async e => {
  const t = e.target; let r;
  if (t.dataset.jr) return jrOpen(+t.dataset.jr);
  if (t.dataset.close) r = await api('/api/close', {id: +t.dataset.close});
  if (t.dataset.half) r = await api('/api/close', {id: +t.dataset.half, frac: 0.5});
  if (t.dataset.be) r = await api('/api/be', {id: +t.dataset.be});
  if (t.dataset.cancel) r = await api('/api/cancel', {id: +t.dataset.cancel});
  if (t.id === 'closeAll') r = await api('/api/close', {});
  if (t.dataset.eye) { const id = +t.dataset.eye; UI.hidden = isHidden(id) ? UI.hidden.filter(x => x !== id) : UI.hidden.concat(id); saveDrawings(); renderState(); return; }
  if (r) { S = r.state; renderState(); }
});
$('#tabbody').addEventListener('change', async e => {
  const t = e.target; if (!t.dataset.m) return; const body = {id: +t.dataset.id}; body[t.dataset.m] = t.value === '' ? '' : +t.value;
  try { const r = await api('/api/modify', body); S = r.state; } catch (err) {} renderState();
});
$$('#bottom .tabs [data-tab]').forEach(b => b.onclick = () => { tab = b.dataset.tab; $$('#bottom .tabs [data-tab]').forEach(x => x.classList.toggle('on', x === b)); renderTab(); });

// ---------------------------------------------------------------- order ticket
const seg = id => $(`#${id} .on`).dataset.v;
$$('.seg').forEach(s => s.addEventListener('click', e => { if (e.target.dataset.v) { s.querySelectorAll('button').forEach(b => b.classList.toggle('on', b === e.target)); ticketChanged(); } }));
$('#tConf').innerHTML = CONF.map(c => `<label><input type="checkbox" value="${c}"><span>${c}</span></label>`).join('');
const confList = () => $$('#tConf input:checked').map(x => x.value);
function ticketEntry() { const side = seg('tSide'), type = seg('tType'); return type === 'market' ? (side === 'buy' ? S?.ask : S?.bid) : +$('#tPrice').value; }
function ticketChanged(src) {
  const side = seg('tSide'), dir = side === 'buy' ? 1 : -1, e = ticketEntry();
  $('#tPriceRow').style.display = seg('tType') === 'market' ? 'none' : '';
  $('#tPlace').className = 'big ' + (side === 'buy' ? 'buy' : 'sell');
  if (e && src === 'slpts' && $('#tSlPts').value) $('#tSl').value = (e - dir * +$('#tSlPts').value).toFixed(DEC);
  if (e && src === 'tppts' && $('#tTpPts').value) $('#tTp').value = (e + dir * +$('#tTpPts').value).toFixed(DEC);
  if (e && src === 'sl' && $('#tSl').value) $('#tSlPts').value = Math.abs(e - +$('#tSl').value).toFixed(DEC);
  if (e && src === 'tp' && $('#tTp').value) $('#tTpPts').value = Math.abs(e - +$('#tTp').value).toFixed(DEC);
  updateTicketInfo();
}
function updateTicketInfo() {
  if (!S) return; const e = ticketEntry(), sl = +$('#tSl').value, tp = +$('#tTp').value;
  let s = '';
  if (e && sl) { const risk = Math.abs(e - sl); const units = $('#tSizeMode').value === 'risk' ? S.balance * (+$('#tSize').value) / 100 / (risk * S.pv) : +$('#tSize').value;
    s = `Units ${units.toFixed(2)} · Risk ${money(units * risk * S.pv)}`; if (tp) s += ` · R:R ${(Math.abs(tp - e) / risk).toFixed(2)}`; }
  $('#tInfo').textContent = s;
}
[['tSlPts', 'slpts'], ['tTpPts', 'tppts'], ['tSl', 'sl'], ['tTp', 'tp'], ['tPrice', 'price'], ['tSize', ''], ['tSizeMode', '']].forEach(([id, s]) => $('#' + id).addEventListener('input', () => ticketChanged(s)));
$('#tPlace').onclick = async () => {
  const body = {side: seg('tSide'), type: seg('tType'), price: +$('#tPrice').value, sl: $('#tSl').value, tp: $('#tTp').value, tag: $('#tTag').value, notes: $('#tNotes').value, confluences: confList(), source: 'ticket'};
  if ($('#tSizeMode').value === 'risk') body.risk_pct = +$('#tSize').value; else body.units = +$('#tSize').value;
  if (body.type === 'market' && $('#tSlPts').value) body.sl = (ticketEntry() - (body.side === 'buy' ? 1 : -1) * +$('#tSlPts').value).toFixed(DEC);
  if (body.type === 'market' && $('#tTpPts').value) body.tp = (ticketEntry() + (body.side === 'buy' ? 1 : -1) * +$('#tTpPts').value).toFixed(DEC);
  const r = await api('/api/order', body); S = r.state; renderState(); toast(`Order #${r.id} placed`); if (MOBILE()) $('#side').classList.remove('open');
};
async function quick(side) {
  const dir = side === 'buy' ? 1 : -1, e = side === 'buy' ? S.ask : S.bid, sl = +$('#qSl').value, rr = +$('#qRR').value;
  const r = await api('/api/order', {side, type: 'market', sl: (e - dir * sl).toFixed(DEC), tp: rr ? (e + dir * sl * rr).toFixed(DEC) : '', risk_pct: +$('#qRisk').value, tag: $('#qTag').value, confluences: confList(), source: 'quick'});
  S = r.state; renderState(); toast(`${side.toUpperCase()} market filled`);
}
$('#qBuy').onclick = () => quick('buy'); $('#qSell').onclick = () => quick('sell');

// ---------------------------------------------------------------- crosshair OHLC + sync
function onCross(c, prm) {
  const el = c.cell.querySelector('.ohlc');
  const d = prm && prm.seriesData ? prm.seriesData.get(c.cs) : null;
  const b = d || (c.bars.t.length ? {open: c.bars.o.at(-1), high: c.bars.h.at(-1), low: c.bars.l.at(-1), close: c.bars.c.at(-1)} : null);
  if (b) { const ch = b.close - b.open; el.innerHTML = `O <b>${fp(b.open)}</b> H <b>${fp(b.high)}</b> L <b>${fp(b.low)}</b> C <b class="${ch >= 0 ? 'pos' : 'neg'}">${fp(b.close)}</b> ${prm?.time ? '· ' + fmtT(prm.time) : ''}`; }
}

// ---------------------------------------------------------------- navigation
$('#bFwd').onclick = () => move({mode: 'step', tf: stepTf(), dir: 1});
$('#bBack').onclick = () => move({mode: 'step', tf: stepTf(), dir: -1});
$('#bLive').onclick = () => move({mode: 'live'});
$('#bPlay').onclick = () => { playing = !playing; renderState(); if (playing) playLoop(); };
async function playLoop() {
  while (playing) {
    const t0 = T; try { await move({mode: 'step', tf: stepTf(), dir: 1}); } catch (e) { playing = false; }
    if (T === t0) { playing = false; toast('End of data'); }
    await new Promise(r => setTimeout(r, +$('#speed').value));
  }
  renderState();
}
Object.keys(TFMIN).forEach(t => $('#stepTf').insertAdjacentHTML('beforeend', `<option value="${t}">step: ${t}</option>`));
$('#bGoto').onclick = e => {
  closeMenus(); const m = document.createElement('div'); m.className = 'menu'; const r = e.target.getBoundingClientRect(); m.style.left = r.left + 'px'; m.style.top = r.bottom + 4 + 'px';
  const items = [['Next Asian open (20:00 ET)', 'asia'], ['Next London open (03:00 ET)', 'london'], ['Next London killzone (02:00)', 'london_kz'], ['Next NY killzone (07:00)', 'ny_kz'],
    ['Next NY open (09:30 ET)', 'ny'], ['Next Silver Bullet (03:00 / 10:00 / 14:00)', 'sb'], ['Next NY PM (13:30)', 'pm'], ['Next midnight open (00:00)', 'midnight'], ['Next trading day (18:00)', 'day']];
  m.innerHTML = items.map(([t, k]) => `<div data-p="${k}">${t}</div>`).join('') + `<hr><div style="cursor:default;background:none"><input id="gotoDt" type="datetime-local" style="width:100%"><button id="gotoGo" style="margin-top:4px;width:100%">Go to date/time (ET)</button></div>`;
  const DG = Object.assign({kind: 'vwap', n: 14, tf: '5m', pct: 0.5, cross: true}, ls('distGoto') || {});
  m.insertAdjacentHTML('beforeend', `<hr><div style="cursor:default;background:none">
    <div style="font-weight:600;margin-bottom:4px">Distance from indicator</div>
    <div class="row" style="gap:6px;flex-wrap:wrap"><select id="dgKind" style="width:auto">${[['vwap', 'VWAP'], ['ema', 'EMA'], ['sma', 'SMA']].map(([v, l]) => `<option value="${v}" ${v === DG.kind ? 'selected' : ''}>${l}</option>`).join('')}</select>
      <label style="width:auto">Parameter</label><input id="dgN" type="number" min="0" step="1" value="${DG.n}" style="width:60px">
      <label style="width:auto">Frame</label><select id="dgTf" style="width:auto">${Object.keys(TFMIN).map(t => `<option ${t === DG.tf ? 'selected' : ''}>${t}</option>`).join('')}</select></div>
    <div class="row" style="gap:6px;margin-top:4px"><label style="width:auto">Distance %</label><input id="dgPct" type="number" step="0.1" value="${DG.pct}" style="width:70px">
      <label style="width:auto"><input id="dgCross" type="checkbox" ${DG.cross ? 'checked' : ''}> new crossing only</label></div>
    <div style="color:var(--mut);font-size:11px;margin:4px 0;max-width:330px">Finds the next ${'<b>closed</b>'} candle on that frame where (close ÷ indicator) − 1 reaches the distance. Use a negative % for below the indicator. VWAP parameter = number of bars (0 = daily VWAP from 18:00).</div>
    <button id="dgGo" style="width:100%">Find next</button></div>`);
  document.body.appendChild(m); clampMenu(m);
  m.querySelector('#dgGo').onclick = async () => {
    const q = {kind: $('#dgKind').value, n: +$('#dgN').value || 0, tf: $('#dgTf').value, pct: +$('#dgPct').value, cross: $('#dgCross').checked};
    if (!q.pct) return toast('Enter a distance, e.g. 7 or -7');
    ls('distGoto', q); closeMenus();
    try {
      const r = await api('/api/find_dist', Object.assign({sess: SESS, sym: charts[activeIdx]?.sym || ''}, q), 120000);
      await move({mode: 'goto', T: r.T});
      toast(`${q.tf} candle ${fmtT(r.bar).slice(5)}: close ${fp(r.close)} is ${(r.dist * 100).toFixed(2)}% from ${q.kind.toUpperCase()}${q.n ? '(' + q.n + ')' : ''} ${fp(r.ind)}`, 6000);
    } catch (err) { toast(err.message, 6000); }
  };
  m.querySelector('#gotoDt').value = fmtT(T).replace(' ', 'T');
  m.onclick = ev => { const p = ev.target.dataset.p; if (p) { closeMenus(); move({mode: 'goto', preset: p}); } };
  m.querySelector('#gotoGo').onclick = () => { const v = m.querySelector('#gotoDt').value; if (!v) return; const t = Date.parse(v + ':00Z') / 1000; closeMenus();
    if (t < T) toast('Going back: view only – trading resumes at ⏭ Live'); move({mode: 'goto', T: t}); };
};
$('#bInd').onclick = e => {
  closeMenus(); const c = charts[activeIdx]; const m = document.createElement('div'); m.className = 'menu'; const r = e.target.getBoundingClientRect(); m.style.left = r.left + 'px'; m.style.top = r.bottom + 4 + 'px';
  m.innerHTML = `<div style="cursor:default;background:none;color:var(--mut)">Active chart: ${c.tf} (chart ${c.i + 1})</div>` +
    c.inds.map((d, k) => `<div data-rm="${k}">✕ ${IND_DEFS[d.type].name} ${Object.values(d.p).filter(v => v !== '').join(',')}</div>`).join('') + '<hr>' +
    Object.entries(IND_DEFS).map(([k, d]) => `<div data-add="${k}">＋ ${d.name}</div>`).join('');
  document.body.appendChild(m); clampMenu(m);
  m.onclick = ev => {
    const a = ev.target.dataset.add, rm = ev.target.dataset.rm;
    if (a) { const def = IND_DEFS[a]; let p = Object.assign({}, def.p);
      if (Object.keys(p).length) {
        const hint = a.startsWith('dist') ? `\n\nlen = ${a === 'distvwap' ? 'VWAP bars (0 = daily VWAP from 18:00)' : 'period'}; tf = frame, e.g. 5m or 1H (blank = this chart's timeframe).\nShows (close ÷ indicator − 1) in %.` : '';
        const s = prompt(`${def.name} parameters (${Object.keys(p).join(', ')})${hint}`, Object.values(p).join(',')); if (s === null) return;
        s.split(',').forEach((v, i) => { const k = Object.keys(p)[i]; if (k) p[k] = typeof def.p[k] === 'string' ? v.trim() : +v; });
        if (p.tf && !TFMIN[p.tf]) { toast('Unknown timeframe ' + p.tf); return; } }
      addIndicator(c, a, p); }
    if (rm != null) removeIndicator(c, +rm);
    closeMenus();
  };
};
$('#fBuy').onclick = () => quick('buy'); $('#fSell').onclick = () => quick('sell');
$('#fTrade').onclick = () => $('#side').classList.toggle('open');
// ---------------------------------------------------------------- collapsible panels (remembered in this browser)
const COL_EL = {side: '#side', bottom: '#bottom', lvacct: '.lvAcct', lvside: '.lvSide.oa'};
$$('.colBtn').forEach(b => {
  const k = b.dataset.col, el = $(COL_EL[k]), nm = b.dataset.name, vert = k === 'bottom' || k === 'lvacct';
  const set = (on, save) => {
    el.classList.toggle('col', on);
    b.textContent = vert ? (on ? '▴' : '▾') : (on ? '« ' + nm : '»');
    b.title = (on ? 'Show ' : 'Hide ') + nm.toLowerCase();
    if (save) { try { localStorage.setItem('col_' + k, on ? '1' : ''); } catch (e) {} }
    requestAnimationFrame(() => window.dispatchEvent(new Event('resize')));      // charts / canvases refit
  };
  let saved = false; try { saved = localStorage.getItem('col_' + k) === '1'; } catch (e) {}
  set(saved, false);
  b.onclick = e => { e.stopPropagation(); set(!el.classList.contains('col'), true); };
});
$('#sideClose').onclick = () => $('#side').classList.remove('open');
$('#layout').onchange = async e => { buildLayout(e.target.value); for (const c of charts) await loadChart(c); };

// tools
$$('#tools [data-tool]').forEach(b => b.onclick = () => setTool(b.dataset.tool));
$('#bMagnet').onclick = () => { magnet = !magnet; $('#bMagnet').classList.toggle('on', magnet); };
$('#bDelAll').onclick = () => { if (confirm('Delete all drawings?')) { drawings = []; selected = null; showSel(); saveDrawings(); } };
function resetChart(c) {
  c.chart.priceScale('right').applyOptions({autoScale: true});
  const n = c.bars.t.length; if (n) c.chart.timeScale().setVisibleLogicalRange({from: Math.max(0, n - 150), to: n + 8});
}
document.addEventListener('keydown', e => {
  if (e.altKey && (e.key === 'r' || e.key === 'R')) { e.preventDefault(); charts.forEach(resetChart); }
}, true);
document.addEventListener('keydown', e => {
  const tg = e.target, tn = tg.tagName;                          // typing anywhere (notes, journal, fields) never drives the replay
  if (tn === 'INPUT' || tn === 'SELECT' || tn === 'TEXTAREA' || tg.isContentEditable || $$('.modal:not(.hidden)').length) return;
  const k = e.key;
  if (LIVE && (k === 'ArrowRight' || k === 'ArrowLeft' || k === ' ')) return;     // no replay stepping on live charts
  if (k === 'ArrowRight') { e.preventDefault(); $('#bFwd').click(); }
  else if (k === 'ArrowLeft') { e.preventDefault(); $('#bBack').click(); }
  else if (k === ' ') { e.preventDefault(); $('#bPlay').click(); }
  else if (k === 'Delete' || k === 'Backspace') deleteSel();
  else if (k === 'Escape') { setTool('cursor'); selected = null; showSel(); }
  else if (!e.ctrlKey && !e.metaKey) { const m = {h: 'hline', r: 'hray', t: 'trend', b: 'rect', l: 'long', s: 'short', f: 'fib', v: 'vline'}[k.toLowerCase()]; if (m) setTool(m); }
});

// settings
function syncSess() { $('#bSess').textContent = SESS.toUpperCase(); $('#bSess').classList.toggle('on', SESS === 'rth'); }
async function setSess(v) {
  SESS = v; ls('sess', v); syncSess(); if (!S) return;
  for (const c of charts) { c.noMore = false; await loadChart(c); }
  toast(v === 'rth' ? 'RTH: regular hours 09:30–16:00 ET only' : 'ETH: extended hours (all sessions)');
}
$('#bSess').onclick = () => setSess(SESS === 'eth' ? 'rth' : 'eth');
function renderSettings() {
  const rows = [['bg', 'Background'], ['text', 'Text'], ['grid', 'Grid'], ['up', 'Up body'], ['down', 'Down body'], ['borderUp', 'Up border'], ['borderDown', 'Down border'],
    ['wickUp', 'Up wick'], ['wickDown', 'Down wick'], ['crosshair', 'Crosshair'], ['sessAsia', 'Asia session'], ['sessLondon', 'London session'], ['sessNY', 'NY session']];
  $('#setRows').innerHTML = rows.map(([k, l]) => `<div class="row"><label style="width:120px">${l}</label><input type="color" data-k="${k}" value="${STYLE[k]}"></div>`).join('') +
    `<div class="row"><label style="width:120px">Grid lines</label><input type="checkbox" data-k="gridOn" ${STYLE.gridOn ? 'checked' : ''}></div>
     <div class="row"><label style="width:120px">Font size</label><input type="number" data-k="fontSize" value="${STYLE.fontSize}"></div>
     <div class="row"><label style="width:120px">Trading hours</label><select id="setSess"><option value="eth" ${SESS === 'eth' ? 'selected' : ''}>ETH – extended (all hours)</option><option value="rth" ${SESS === 'rth' ? 'selected' : ''}>RTH – regular 09:30–16:00 ET</option></select></div>
     <div class="row"><label style="width:120px">Presets</label><button data-pre="dark">Dark</button><button data-pre="light">Light</button><button data-pre="mono">Mono</button></div>`;
  $('#setSess').onchange = e => setSess(e.target.value);
  $$('#setRows [data-k]').forEach(i => i.oninput = () => { STYLE[i.dataset.k] = i.type === 'checkbox' ? i.checked : i.value; applyStyle(); });
  $$('#setRows [data-pre]').forEach(b => b.onclick = () => {
    const P = {dark: DEF_STYLE, light: {...DEF_STYLE, bg: '#ffffff', text: '#333333', grid: '#eeeeee', crosshair: '#999999'},
      mono: {...DEF_STYLE, up: '#ffffff', down: '#000000', borderUp: '#bbbbbb', borderDown: '#bbbbbb', wickUp: '#bbbbbb', wickDown: '#bbbbbb', bg: '#131722'}}[b.dataset.pre];
    STYLE = Object.assign({}, P); setTheme(b.dataset.pre === 'light' ? 'light' : 'dark', false); applyStyle(); renderSettings(); });
}
$('#bSettings').onclick = () => { renderSettings(); $('#settingsModal').classList.remove('hidden'); };
$('#setClose').onclick = () => $('#settingsModal').classList.add('hidden');
$('#setDefault').onclick = () => { STYLE = Object.assign({}, DEF_STYLE); applyStyle(); renderSettings(); };

// ---------------------------------------------------------------- insight (probability of profit)
let insLast = null;
let insD = null, insTimer = null;
function insOpen() {
  if (!S) return toast('Start a session first');
  $('#insightModal').classList.remove('hidden'); $('#insRes').innerHTML = '';
  let d = selected && (selected.type === 'long' || selected.type === 'short') ? selected : null;
  if (!d) {                                            // create a temporary position box to drag
    const dir = insDir(), e = dir === 1 ? S.ask : S.bid, sl = +$('#qSl').value || 10, rr = +$('#qRR').value || 2, bar = TFMIN[charts[activeIdx].tf] * 60;
    d = {id: Math.random(), type: dir === 1 ? 'long' : 'short', color: dir === 1 ? '#26a69a' : '#ef5350', rr, insight: true,
         pts: [{t: T - 8 * bar, p: e}, {t: T + 30 * bar, p: e - dir * sl}], tgt: e + dir * sl * rr};
    drawings.push(d);
  }
  insD = d; selected = d; showSel(); insFromDrawing(); insRun();
}
function insFromDrawing() {
  if (!insD) return; const L = posLevels(insD);
  insSide(L.dir === 1 ? 'long' : 'short');
  $('#insEntry').value = L.entry.toFixed(DEC); $('#insSl').value = L.stop.toFixed(DEC); $('#insTp').value = L.target.toFixed(DEC); insPts();
}
function insToDrawing() {
  if (!insD) return; const dir = insDir();
  insD.type = dir === 1 ? 'long' : 'short'; insD.color = dir === 1 ? '#26a69a' : '#ef5350';
  if ($('#insEntry').value) insD.pts[0].p = +$('#insEntry').value;
  if ($('#insSl').value) insD.pts[1].p = +$('#insSl').value;
  if ($('#insTp').value) insD.tgt = +$('#insTp').value;
}
function insAuto() {
  if ($('#insightModal').classList.contains('hidden') || !$('#insLive').checked) return;
  clearTimeout(insTimer); insTimer = setTimeout(insRun, 350);
}
function insCloseAll(keep) {
  $('#insightModal').classList.add('hidden');
  if (insD && insD.insight && !keep) { drawings = drawings.filter(x => x !== insD); if (selected === insD) selected = null; showSel(); saveDrawings(); }
  insD = null;
}
const insDir = () => $('#insSide .on').dataset.v === 'long' ? 1 : -1;
function insSide(v) { $$('#insSide button').forEach(b => b.classList.toggle('on', b.dataset.v === v)); }
const insEntry = () => $('#insEntry').value ? +$('#insEntry').value : (insDir() === 1 ? S.ask : S.bid);
function insPts(src) {
  const e = insEntry(), dir = insDir();
  if (src === 'slpts' && $('#insSlPts').value) $('#insSl').value = (e - dir * +$('#insSlPts').value).toFixed(DEC);
  else if (src === 'tppts' && $('#insTpPts').value) $('#insTp').value = (e + dir * +$('#insTpPts').value).toFixed(DEC);
  if (src !== 'slpts' && $('#insSl').value) $('#insSlPts').value = Math.abs(e - +$('#insSl').value).toFixed(DEC);
  if (src !== 'tppts' && $('#insTp').value) $('#insTpPts').value = Math.abs(e - +$('#insTp').value).toFixed(DEC);
  const sl = Math.abs(e - +$('#insSl').value), tp = Math.abs(e - +$('#insTp').value);
  $('#insRR').textContent = sl ? `R:R ${(tp / sl).toFixed(2)} · entry ${fp(e)}${$('#insEntry').value ? '' : ' (market)'}` : '';
}
let insSeq = 0;                                          // newest request wins; stale answers are dropped
async function insRun() {
  const my = ++insSeq;
  $('#insRes').innerHTML = '<div style="padding:14px;color:var(--mut)">Scanning history up to the replay time…</div>';
  try {
    const r = await api('/api/insight', {side: insDir() === 1 ? 'long' : 'short', entry: $('#insEntry').value ? +$('#insEntry').value : insEntry(),
      sl: +$('#insSl').value, tp: +$('#insTp').value, expire: $('#insExp').value, lookback: +$('#insLb').value, window: +$('#insWin').value, tf: $('#insTf').value}, 30000);
    if (my !== insSeq) return;
    insLast = r; insRender(r);
  } catch (e) { if (my === insSeq) $('#insRes').innerHTML = ''; }
}
function insToTicket(r) {                                // mirror the evaluated trade into the order ticket + quick order
  if (!S || !r) return;
  const side = r.side === 'long' ? 'buy' : 'sell', mk = side === 'buy' ? S.ask : S.bid;
  const type = Math.abs(r.entry - mk) <= Math.max(S.spread, 1 / 10 ** DEC) ? 'market' : ((r.entry - mk) * (side === 'buy' ? 1 : -1) < 0 ? 'limit' : 'stop');
  $$('#tSide button').forEach(x => x.classList.toggle('on', x.dataset.v === side));
  $$('#tType button').forEach(x => x.classList.toggle('on', x.dataset.v === type));
  $('#tPrice').value = r.entry.toFixed(DEC);
  $('#tSl').value = r.sl.toFixed(DEC); $('#tTp').value = r.tp.toFixed(DEC);
  $('#tSlPts').value = Math.abs(r.entry - r.sl).toFixed(DEC); $('#tTpPts').value = Math.abs(r.tp - r.entry).toFixed(DEC);
  if (!$('#tTag').value) $('#tTag').value = (r.etf || '') + ' insight';
  $('#qSl').value = Math.abs(r.entry - r.sl).toFixed(DEC); $('#qRR').value = (+r.rr).toFixed(2);
  ticketChanged();
}
function insRender(r) {
  insToTicket(r);
  const pct = x => (x * 100).toFixed(0) + '%';
  const col = r.probability >= r.breakeven + 0.05 ? 'var(--up)' : r.probability <= r.breakeven - 0.05 ? 'var(--dn)' : '#f5a623';
  const icon = s => ({pass: '✅', fail: '❌', na: '➖', info: 'ℹ️'})[s];
  $('#insRes').innerHTML = `
  <div class="insTop">
    <div><div class="k">Probability TP before SL</div><div class="big" style="color:${col}">${pct(r.probability)}</div>
      <div class="bar"><div style="width:${r.probability * 100}%;background:${col}"></div><span style="left:${r.breakeven * 100}%" title="break-even"></span></div>
      <div class="k">break-even at R:R ${r.rr}: ${pct(r.breakeven)}</div></div>
    <div class="grid2">
      <div><span class="k">Expected value</span><b class="${r.ev_r >= 0 ? 'pos' : 'neg'}">${r.ev_r >= 0 ? '+' : ''}${r.ev_r}R</b></div>
      <div><span class="k">Grade</span><b>${r.grade}</b></div>
      <div><span class="k">History (all, n=${r.base.n})</span><b>${pct(r.base.p_tp)}</b></div>
      <div><span class="k">Similar context (n=${r.similar.n})</span><b>${pct(r.similar.p_tp)}</b></div>
      <div><span class="k">Neither hit by expiry</span><b>${pct(r.similar.p_open)}</b></div>
      <div><span class="k">ICT/AMT adjustment</span><b>${r.adjust >= 0 ? '+' : ''}${r.adjust}</b></div>
      <div><span class="k">Stop / target</span><b>${r.sl_atr} / ${r.tp_atr} ATR</b></div>
      ${r.journal ? `<div><span class="k">Your ${r.side}s in ${r.session}</span><b>${pct(r.journal.win)} (${r.journal.n})</b></div>` : ''}
    </div>
  </div>
  <div class="insList">${r.checklist.map((c, i) =>
    (c.group && (i === 0 || r.checklist[i - 1].group !== c.group) ? `<div class="cg">${c.group}</div>` : '') +
    `<div class="ci"><div class="cn"><span>${icon(c.status)}</span><b>${c.name}</b><em>${c.in_hist ? 'in history' : c.weight ? (c.weight > 0 ? '+' : '') + c.weight : ''}</em></div><div class="cd">${c.detail}</div></div>`).join('')}</div>
  <div class="k" style="margin-top:6px">History = every past day (up to now) with the same direction, same time of day ±${$('#insWin').value} min, and the same stop/target in ${r.etf}-ATR units.
   Similar context also matches: ${r.matched_on.join(', ') || '—'}. The ICT/AMT checklist then nudges that rate (heuristic weights). Not a guarantee.</div>
  <div class="row" style="margin-top:8px;flex-wrap:wrap"><button id="insDraw">Keep box on chart</button><button class="${r.side === 'long' ? 'buy' : 'sell'}" id="insOrder">Place order</button><button id="insCopy">📋 Copy summary</button></div>`;
  $('#insDraw').onclick = () => {
    const c = charts[activeIdx], tEnd = T + 40 * TFMIN[c.tf] * 60;
    if (insD) { insD.insight = false; saveDrawings(); toast('Position box kept on the chart'); } void c; void tEnd;
  };
  $('#insOrder').onclick = async () => {
    const side = r.side === 'long' ? 'buy' : 'sell', mkt = !$('#insEntry').value || Math.abs(r.entry - (side === 'buy' ? S.ask : S.bid)) <= Math.max(S.spread, 1 / 10 ** DEC);
    const type = mkt ? 'market' : ((r.entry - (side === 'buy' ? S.ask : S.bid)) * (side === 'buy' ? 1 : -1) < 0 ? 'limit' : 'stop');
    const o = await api('/api/order', {side, type, price: r.entry, sl: r.sl, tp: r.tp, risk_pct: +$('#qRisk').value, tag: $('#qTag').value || 'insight', source: 'insight',
      notes: `Insight ${pct(r.probability)} / EV ${r.ev_r}R`, confluences: r.checklist.filter(c => c.status === 'pass').map(c => c.name).slice(0, 8)});
    S = o.state; renderState(); toast(`${side.toUpperCase()} ${type} placed`); insCloseAll(false);
  };
  $('#insCopy').onclick = () => {
    const txt = `Trade idea ${fmtT(T)} ET: ${r.side.toUpperCase()} entry ${fp(r.entry)}, SL ${fp(r.sl)}, TP ${fp(r.tp)} (R:R ${r.rr})\n` +
      `Probability TP first ${pct(r.probability)} (history ${pct(r.base.p_tp)} n=${r.base.n}; similar ${pct(r.similar.p_tp)} n=${r.similar.n}); EV ${r.ev_r}R; grade ${r.grade}\n` +
      r.checklist.map(c => `- [${c.status}] ${c.name}: ${c.detail}`).join('\n') + '\nLevels: ' + Object.entries(r.levels).map(([k, v]) => `${k} ${fp(v)}`).join(', ');
    navigator.clipboard.writeText(txt).then(() => toast('Copied – paste into Claude for a second opinion'), () => toast('Copy failed'));
  };
}
$('#bInsight').onclick = () => charts[activeIdx]?.sym ? toast(`Insight works on the trading symbol – click a ${SYMBOL} chart first.`) : insOpen();
$('#insClose').onclick = () => insCloseAll(false);
$('#insGo').onclick = insRun;
$('#insSide').onclick = e => { if (e.target.dataset.v) { insSide(e.target.dataset.v); const s = $('#insSl').value, t = $('#insTp').value; if (s && t) { const en = insEntry(); $('#insSl').value = (2 * en - +s).toFixed(DEC); $('#insTp').value = (2 * en - +t).toFixed(DEC); } insPts(); insToDrawing(); insAuto(); } };
[['insSl', ''], ['insTp', ''], ['insSlPts', 'slpts'], ['insTpPts', 'tppts'], ['insEntry', '']].forEach(([id, s]) => $('#' + id).addEventListener('input', () => { insPts(s); insToDrawing(); insAuto(); }));
['insExp', 'insLb', 'insWin', 'insTf'].forEach(id => $('#' + id).addEventListener('change', insAuto));
(() => {                                                 // drag the panel by its title
  const P = $('#insightModal'); let st = null;
  $('#insHead').addEventListener('mousedown', e => { if (e.target.tagName === 'BUTTON') return; const r = P.getBoundingClientRect(); st = {dx: e.clientX - r.left, dy: e.clientY - r.top}; e.preventDefault(); });
  window.addEventListener('mousemove', e => { if (!st) return; P.style.left = Math.max(0, e.clientX - st.dx) + 'px'; P.style.top = Math.max(0, e.clientY - st.dy) + 'px'; P.style.right = 'auto'; });
  window.addEventListener('mouseup', () => st = null);
})();

// ---------------------------------------------------------------- find setup (forward scan)
let fsRun = false;
async function insFind() {
  if (!S) return;
  const st = $('#fsStatus'), btn = $('#fsGo');
  if (fsRun) { fsRun = false; btn.textContent = 'Stopping…'; return; }      // second press = stop
  const deadline = T + (+$('#fsDays').value || 5) * 86400;
  const base = {min_p: (+$('#fsP').value || 60) / 100, min_rr: +$('#fsRR').value || 1, side: $('#fsSide').value,
    sessions: $('#fsKZ').checked ? ['London KZ', 'NY AM KZ', 'NY PM'] : null, expire: $('#insExp').value, lookback: +$('#insLb').value, tf: $('#fsTf').value};
  clearTimeout(insTimer); insSeq++;                       // cancel any pending auto-evaluation of the old box
  fsRun = true; btn.textContent = '■ Stop';
  let checked = 0, best = null;
  const bestHtml = () => best ? `<br>Best seen: ${(best.result.probability * 100).toFixed(0)}% ${best.result.etf} ${best.result.side} at ${fmtT(best.T)} (R:R ${best.result.rr}). <a href="#" id="fsBest">Show it</a>` : '';
  const bindBest = () => { if (best) $('#fsBest').onclick = ev => { ev.preventDefault(); insShowFound(best.T, best.result); }; };
  try {
    while (fsRun) {
      st.textContent = `Scanning forward from ${fmtT(T)} ET (${base.tf === 'Any' ? 'all timeframes' : base.tf})… ${checked} ideas checked so far`;
      const r = await api('/api/findsetup', Object.assign({max_days: Math.max(0.01, (deadline - T) / 86400)}, base), 90000);
      checked += r.checked;
      if (r.best && (!best || r.best.result.probability > best.result.probability)) best = r.best;
      if (r.found) { st.textContent = `Found a ${r.result.etf} setup at ${fmtT(r.T)} ET after ${checked} ideas.`; await insShowFound(r.T, r.result); return; }
      if (r.reason !== 'time' || r.searched_until >= deadline) {
        st.innerHTML = `No setup ≥ ${(base.min_p * 100).toFixed(0)}% with R:R ≥ ${base.min_rr} up to ${fmtT(r.searched_until)} ET (${checked} ideas checked).` + bestHtml(); bindBest(); return;
      }
      await move({mode: 'goto', T: r.searched_until});    // keep going automatically from where this chunk stopped
    }
    st.innerHTML = `Stopped at ${fmtT(T)} ET after ${checked} ideas.` + bestHtml(); bindBest();
  } catch (e) { st.textContent = 'Search interrupted: ' + e.message; }
  finally { fsRun = false; btn.textContent = 'Find next setup'; btn.disabled = false; }
}
async function insShowFound(t, res) {
  await move({mode: 'goto', T: t});                      // replay jumps to the setup moment (nothing after it is shown)
  const dir = res.side === 'long' ? 1 : -1, bar = TFMIN[charts[activeIdx].tf] * 60;
  if (insD && insD.insight) drawings = drawings.filter(x => x !== insD);
  const d = {id: Math.random(), type: res.side, color: dir === 1 ? '#26a69a' : '#ef5350', rr: res.rr, insight: true,
    pts: [{t: T - 8 * bar, p: res.entry}, {t: T + 30 * bar, p: res.sl}], tgt: res.tp};
  drawings.push(d); insD = d; selected = d; showSel(); insFromDrawing();
  if (res.etf) $('#insTf').value = res.etf;               // evaluate further edits on the TF that produced the setup
  clearTimeout(insTimer); insSeq++; insLast = res; insRender(res);
}
$('#fsGo').onclick = insFind;
$('#fsTf').onchange = () => { if ($('#fsTf').value !== 'Any') { $('#insTf').value = $('#fsTf').value; insAuto(); } };   // one setting, shown in both places
$('#insTf').addEventListener('change', () => { if ($('#fsTf').value !== 'Any') $('#fsTf').value = $('#insTf').value; });

// ---------------------------------------------------------------- 📡 Live trading (Tradier sandbox) – OptionAlpha-style New Position
// Tradier mode lives on the main screen: its bar joins the top bar, account + order panels sit around the shared charts
['clock', 'live', 'bBack', 'bPlay', 'bFwd', 'stepTf', 'speed', 'bLive', 'bGoto', 'bSess', 'bData', 'bLiveTr', 'bInsight', 'bFinal', 'bCmp', 'bRand'].forEach(id => $('#' + id)?.classList.add('replayOnly'));
(() => {
  const top = $('#top'), lt = $('.lvTop'), acct = $('.lvAcct'), side = $('.lvSide.oa'), back = $('#lvBack');
  [lt, acct, side, back].forEach(e => e.classList.add('liveOnly'));
  top.insertBefore(lt, top.firstChild); top.appendChild(back);
  $('#center').appendChild(acct); $('#main').appendChild(side);
})();
const LV = {sym: ls('lvSym') || 'SPY', chart: null, cs: null, vs: null, quote: null, exps: [], chain: [], byK: {}, strikes: [], strat: ls('lvStrat') || 'long_put_spread',
            legs: [], eqSide: 'buy', timer: null, tab: 'bal', acct: null, connected: false, ocN: 8, hoverX: null, M: null, working: false};
const arr = x => Array.isArray(x) ? x : x ? [x] : [];
const lvMsg = (m, err) => { const e = $('#lvMsg'); e.textContent = m || ''; e.style.color = err ? 'var(--dn)' : 'var(--mut)'; };
const tr = (path, params = {}) => api('/api/tr/get?' + new URLSearchParams(Object.assign({path}, params)), undefined, 30000);
const $f = (v, d = 2) => v == null || !isFinite(v) ? '—' : (v < 0 ? '-$' : '$') + Math.abs(v).toLocaleString(undefined, {minimumFractionDigits: d, maximumFractionDigits: d});
const STRATS = {
  equity: {name: 'Equity'},
  long_call: {name: 'Long call', legs: [['buy', 'call', 0]]},
  short_call: {name: 'Short call', legs: [['sell', 'call', 1]]},
  long_call_spread: {name: 'Long call spread', legs: [['buy', 'call', 0], ['sell', 'call', 1]]},
  short_call_spread: {name: 'Short call spread', legs: [['sell', 'call', 1], ['buy', 'call', 2]]},
  long_put: {name: 'Long put', legs: [['buy', 'put', 0]]},
  short_put: {name: 'Short put', legs: [['sell', 'put', -1]]},
  long_put_spread: {name: 'Long put spread', legs: [['sell', 'put', -1], ['buy', 'put', 0]]},
  short_put_spread: {name: 'Short put spread', legs: [['buy', 'put', -2], ['sell', 'put', -1]]},
  iron_fly: {name: 'Iron butterfly', legs: [['buy', 'put', -2], ['sell', 'put', 0], ['sell', 'call', 0], ['buy', 'call', 2]]},
  iron_condor: {name: 'Iron condor', legs: [['buy', 'put', -3], ['sell', 'put', -2], ['sell', 'call', 2], ['buy', 'call', 3]]},
  rev_iron_condor: {name: 'Reverse iron condor', legs: [['sell', 'put', -3], ['buy', 'put', -2], ['buy', 'call', 2], ['sell', 'call', 3]]},
  rev_iron_fly: {name: 'Reverse iron fly', legs: [['sell', 'put', -2], ['buy', 'put', 0], ['buy', 'call', 0], ['sell', 'call', 2]]},
  long_strangle: {name: 'Long strangle', legs: [['buy', 'put', -1], ['buy', 'call', 1]]},
  long_straddle: {name: 'Long straddle', legs: [['buy', 'put', 0], ['buy', 'call', 0]]},
  short_strangle: {name: 'Short strangle', legs: [['sell', 'put', -1], ['sell', 'call', 1]]},
  short_straddle: {name: 'Short straddle', legs: [['sell', 'put', 0], ['sell', 'call', 0]]},
  custom: {name: 'Custom (pick from chain)', legs: []},
};
$('#oaStrat').innerHTML = Object.entries(STRATS).map(([k, s]) => `<option value="${k}">${s.name}</option>`).join('');
$('#oaStrat').value = LV.strat in STRATS ? LV.strat : 'long_put_spread';

// ---------- status / open / close
async function lvStatus() {
  const s = await api('/api/tr/status');
  LV.connected = s.connected; LV.acct = s.account; LV.rt = !!s.realtime;
  const b = $('#lvConn'); b.textContent = s.connected ? `connected · ${s.account} · ${s.realtime ? 'real-time data' : 'delayed 15 min'}` : 'not connected'; b.classList.toggle('ok', !!s.connected);
  return s;
}
async function lvOpen() {
  if (!LIVE) {                                         // switch the main screen to live charts
    playing = false;
    RP = {drawings, layout: $('#layout').value, dec: DEC};
    LIVE = true; document.body.classList.add('live');
    drawings = ls('lvDrawings') || []; selected = null; pending = null; showSel(); setTool('cursor'); DEC = 2;
    const lay = ls('lvLayout') || '1'; $('#layout').value = lay; buildLayout(lay);
    requestAnimationFrame(() => window.dispatchEvent(new Event('resize')));
  }
  LV.sym = charts[activeIdx]?.sym || LV.sym;
  $('#lvSym').value = LV.sym; $('#oaSym').textContent = LV.sym;
  const s = await lvStatus().catch(() => ({}));
  if (!s.connected) { charts.forEach(c => lvNote(c, 'Connect Tradier (🔑) to load charts')); lvKeyOpen(); return; }
  await lvLoadAll(); lvTimer();
}
function lvTimer() { clearInterval(LV.timer); LV.timer = setInterval(() => { if (LIVE && !LV.working) lvRefresh(); }, LV.rt ? 3000 : 15000); }
function lvClose() {
  clearInterval(LV.timer);
  if (!LIVE) return;
  lvSaveDrawings();
  LIVE = false; document.body.classList.remove('live');
  drawings = RP.drawings; selected = null; pending = null; showSel(); setTool('cursor'); DEC = RP.dec;
  const lay = ls('layout') || RP.layout; $('#layout').value = lay; buildLayout(lay);
  if (S) charts.forEach(c => loadChart(c));
  requestAnimationFrame(() => window.dispatchEvent(new Event('resize')));
}
function lvRecenter() { charts.forEach(resetChart); }
const lvNote = (c, m) => { const e = c.cell.querySelector('.cnote'); if (e) e.textContent = m || ''; };
async function lvLoadChart(c, keepView) {
  const gen = c.gen = (c.gen || 0) + 1, sym = c.sym, tf = c.tf;
  c.loading = true;
  try {
    const b = await api(`/api/tr/bars?symbol=${encodeURIComponent(sym)}&tf=${tf}`, undefined, 30000);
    if (gen !== c.gen || !LIVE || !charts.includes(c)) return;
    const had = c.bars.t.length;
    setBars(c, b);
    if (!c.vs) { c.vs = c.chart.addSeries(LW.HistogramSeries, {priceScaleId: 'vol', priceFormat: {type: 'volume'}, lastValueVisible: false, priceLineVisible: false}); c.chart.priceScale('vol').applyOptions({scaleMargins: {top: 0.85, bottom: 0}}); }
    c.vs.setData(b.t.map((t, i) => ({time: t, value: b.v[i] || 0, color: b.c[i] >= b.o[i] ? '#08998155' : '#f2364555'})));
    lvNote(c, b.note || (b.t.length ? '' : `No ${tf} data from Tradier for ${sym}`));
    if (!keepView || !had) resetChart(c);
    onCross(c, null);
  } catch (e) { if (gen === c.gen) lvNote(c, e.message); }
  finally { if (gen === c.gen) c.loading = false; }
}
async function lvLoadAll() {
  LV.barsAt = Date.now();
  await Promise.allSettled([lvQuote(), lvAccount(), ...charts.map(c => lvLoadChart(c))]);
  await lvExpiries().catch(e => lvMsg(e.message, true));
}
async function lvRefresh() {
  const bars = Date.now() - (LV.barsAt || 0) > 14000;           // candles at most every ~15 s (stays inside Tradier's rate limits)
  if (bars) LV.barsAt = Date.now();
  await Promise.allSettled([lvQuote(), lvAccount(), lvChainRefresh(), ...(bars ? charts.map(c => lvLoadChart(c, true)) : [])]);
}

// ---------- quote + chart
async function lvQuote() {
  const j = await tr('markets/quotes', {symbols: LV.sym, greeks: 'false'});
  const q = arr(j.quotes && j.quotes.quote)[0]; LV.quote = q && q.symbol ? q : null;
  if (!LV.quote) { $('#lvQuote').innerHTML = `<span class="neg">Unknown symbol ${LV.sym}</span>`; $('#oaChip').textContent = '—'; return; }
  const ch = +q.change || 0, pc = +q.change_percentage || 0, cl = ch >= 0 ? 'pos' : 'neg';
  $('#lvQuote').innerHTML = `<b>${q.symbol}</b> <span class="k">${(q.description || '').slice(0, 32)}</span> &nbsp;<b>${(+q.last || 0).toFixed(2)}</b> <span class="${cl}">${ch >= 0 ? '+' : ''}${ch.toFixed(2)} (${pc.toFixed(2)}%)</span>
    &nbsp;<span class="k">bid</span> ${q.bid ?? '—'} <span class="k">ask</span> ${q.ask ?? '—'} <span class="k">vol</span> ${(+q.volume || 0).toLocaleString()}`;
  $('#oaChip').textContent = `${q.symbol} ${$f(+q.last)}`;
  oaRender();
}
// ---------- account
async function lvAccount(force) {        // one request at a time; after a Tradier 503/timeout wait a minute before polling again
  if (!LV.acct || LV.acctBusy || (!force && Date.now() < (LV.acctPause || 0))) return;
  LV.acctBusy = true;
  try { await lvAccountRaw(); LV.acctPause = 0; }
  catch (e) {
    if (/\b50[234]\b|Upstream|DEADLINE|Cannot reach/.test(e.message)) {
      LV.acctPause = Date.now() + 60000;
      $('#lvTab').innerHTML = `<div style="padding:10px;color:var(--mut)">Tradier's paper-trading (sandbox) service isn't responding right now – ${e.message.slice(0, 120)}.<br>Charts and quotes still work. Retrying in 1 minute, or click a tab to try now.</div>`;
    } else throw e;
  } finally { LV.acctBusy = false; }
}
async function lvAccountRaw() {
  const A = `accounts/${LV.acct}`, cls = v => v > 0 ? 'pos' : v < 0 ? 'neg' : '';
  if (LV.tab === 'bal') {
    const b = (await tr(`${A}/balances`)).balances || {}, m = b.margin || b.cash || b.pdt || {};
    const rows = [['Total equity', b.total_equity], ['Total cash', b.total_cash], ['Market value', b.market_value], ['Open P&L', b.open_pl], ['Closed P&L (today)', b.close_pl],
      ['Stock buying power', m.stock_buying_power], ['Option buying power', m.option_buying_power], ['Pending orders', b.pending_orders_count]];
    $('#lvTab').innerHTML = `<table>${rows.map(([k, v]) => `<tr><td>${k}</td><td class="${/P&L/.test(k) ? cls(+v) : ''}">${k === 'Pending orders' ? (v ?? 0) : $f(v == null ? null : +v)}</td></tr>`).join('')}</table>`;
  } else if (LV.tab === 'pos') {
    const ps = arr(((await tr(`${A}/positions`)).positions || {}).position);
    if (!ps.length) { LV.pos = {}; $('#lvTab').innerHTML = '<div style="padding:10px;color:var(--mut)">No positions.</div>'; return; }
    const [qj, oj, rj] = await Promise.all([tr('markets/quotes', {symbols: ps.map(p => p.symbol).join(',')}), tr(`${A}/orders`).catch(() => ({})), api('/api/tr/rules').catch(() => ({rules: []}))]);
    LV.rules = rj.rules || [];
    const Q = Object.fromEntries(arr((qj.quotes || {}).quote).map(q => [q.symbol, q]));
    LV.pos = Object.fromEntries(ps.map(p => [p.symbol, {sym: p.symbol, q: +p.quantity, opt: isOcc(p.symbol), root: occRoot(p.symbol),
      bid: +(Q[p.symbol] || {}).bid || 0, ask: +(Q[p.symbol] || {}).ask || 0, last: +(Q[p.symbol] || {}).last || 0, cost: +p.cost_basis}]));
    // multileg groups: legs opened together by a filled multileg order first, then other option legs on the same underlying
    const left = new Set(ps.filter(p => isOcc(p.symbol)).map(p => p.symbol)), groups = [];
    for (const o of arr((oj.orders || {}).order).filter(o => o.class === 'multileg' && o.status === 'filled').sort((a, b) => b.id - a.id)) {
      const legs = arr(o.leg).filter(l => /_to_open$/.test(l.side || '')).map(l => l.option_symbol);
      if (legs.length >= 2 && legs.every(x => left.has(x))) { legs.forEach(x => left.delete(x)); groups.push({legs, label: `opened together · order #${o.id}`}); }
    }
    const byRoot = {}; [...left].forEach(x => (byRoot[occRoot(x)] = byRoot[occRoot(x)] || []).push(x));
    Object.values(byRoot).filter(a => a.length >= 2).forEach(a => { a.forEach(x => left.delete(x)); groups.push({legs: a, label: 'same underlying'}); });
    LV.groups = groups;
    const mv_ = P => (P.last || 0) * P.q * (P.opt ? 100 : 1), pl_ = P => mv_(P) - P.cost;
    const row = (P, inGrp) => `<tr class="${inGrp ? 'lvInGrp' : ''}"><td>${P.sym}</td><td>${P.q}</td><td>${$f(P.cost)}</td><td>${P.last || '—'}</td><td>${$f(mv_(P))}</td><td class="${cls(pl_(P))}">${$f(pl_(P))}</td>
      <td style="white-space:nowrap">${rlBtn([P.sym])}<button data-flat="${P.sym}">Close</button></td></tr>`;
    let html = '';
    groups.forEach((g, k) => { const Ps = g.legs.map(x => LV.pos[x]), pl = Ps.reduce((a, P) => a + pl_(P), 0);
      html += `<tr class="lvGrp"><td>⧉ ${Ps[0].root} · ${g.legs.length}-leg position <span class="k">(${g.label})</span></td><td></td><td></td><td></td><td>${$f(Ps.reduce((a, P) => a + mv_(P), 0))}</td><td class="${cls(pl)}">${$f(pl)}</td>
        <td style="white-space:nowrap">${rlBtn(g.legs)}<button data-grp="${k}">Close all legs</button></td></tr>` + Ps.map(P => row(P, true)).join(''); });
    ps.filter(p => !groups.some(g => g.legs.includes(p.symbol))).forEach(p => html += row(LV.pos[p.symbol], false));
    $('#lvTab').innerHTML = `<table><tr><th>Symbol</th><th>Qty</th><th>Cost basis</th><th>Last</th><th>Mkt value</th><th>P&L</th><th></th></tr>${html}</table>`;
  } else if (LV.tab === 'rules') {
    const j = await api('/api/tr/rules'); LV.rules = j.rules || [];
    const R = LV.rules.filter(r => r.account === LV.acct).slice().reverse();
    if (!R.length) { $('#lvTab').innerHTML = '<div style="padding:10px;color:var(--mut)">No close rules yet. Add one with ⏱ on the Positions tab.</div>'; return; }
    const cond = r => { const c = r.cond, o = []; if (c.tp != null) o.push(`TP P&L ≥ $${c.tp}`); if (c.sl != null) o.push(`SL P&L ≤ −$${c.sl}`);
      if (c.und_above != null) o.push(`${r.root} ≥ ${c.und_above}`); if (c.und_below != null) o.push(`${r.root} ≤ ${c.und_below}`); if (c.close_at) o.push(`at ${c.close_at.replace('T', ' ')} ET`); return o.join(' · '); };
    const cmp = r => { const rt = r.rt; if (!rt) return '';
      const m = rt.legs.length > 1, unit = v => m ? `$${(+v).toFixed(2)} ${rt.credit ? 'credit' : 'debit'}` : (+v).toFixed(2);
      let t = `<div class="k">At trigger (${rt.source}, ${rt.time.slice(11)}): ${rt.legs.map(l => `${l.side} ${l.sym} ${l.px} <span style="opacity:.7">(bid ${l.bid} / ask ${l.ask})</span>`).join(' · ')}${m ? ` → ${unit(rt.unit)} per spread` : ''} · P&L ${$f(rt.pl)}</div>`;
      const f = r.fill;
      if (!f) t += `<div class="k">Tradier fill: waiting…</div>`;
      else if (f.price == null) t += `<div class="k">Tradier order ${f.status}.</div>`;
      else t += `<div class="k">Tradier fill: ${unit(f.price)} (${f.status})${f.diff_usd != null ? ` · <b class="${f.diff_usd >= 0 ? 'pos' : 'neg'}">${f.diff_usd >= 0 ? '+' : ''}${$f(f.diff_usd)}</b> vs the price at trigger` : ''}</div>`;
      return t; };
    $('#lvTab').innerHTML = `<div class="k" style="padding:4px 8px">Server check: ${j.last_check ? 'last ' + j.last_check + ' ET' : 'waiting…'}${j.last_error ? ` · <span class="neg">${j.last_error}</span>` : ''}</div>
      <table><tr><th>Position</th><th>Conditions</th><th>Close with</th><th>Status</th><th>P&L now</th><th></th></tr>${R.map(r => `<tr><td style="text-align:left">${r.legs.map(l => `${l.q} ${l.sym}`).join('<br>')}</td>
      <td style="text-align:left">${cond(r)}</td><td>${r.order.type === 'limit' ? `limit ${r.order.price}${r.legs.length > 1 ? ' ' + r.order.cd : ''}` : 'market'}</td>
      <td style="text-align:left;white-space:normal;max-width:280px"><b class="${r.status === 'failed' ? 'neg' : r.status === 'active' ? 'pos' : ''}">${r.status}</b>${r.msg ? `<div class="k">${r.msg}</div>` : ''}${cmp(r)}</td>
      <td>${r.pl != null ? $f(r.pl) : '—'}</td><td style="white-space:nowrap">${r.status === 'active' ? `<button data-rledit="${r.id}">Edit</button>` : ''}<button data-rldel="${r.id}">Delete</button></td></tr>`).join('')}</table>`;
  } else {
    const os = arr(((await tr(`${A}/orders`, {includeTags: 'true'})).orders || {}).order).sort((a, b) => b.id - a.id).slice(0, 60);
    if (!os.length) { $('#lvTab').innerHTML = '<div style="padding:10px;color:var(--mut)">No orders today.</div>'; return; }
    const live = s => ['open', 'pending', 'partially_filled', 'calculated', 'accepted_for_bidding'].includes(s);
    $('#lvTab').innerHTML = `<table><tr><th>ID</th><th>Class</th><th>Symbol / legs</th><th>Side</th><th>Qty</th><th>Type</th><th>Price</th><th>Status</th><th>Filled @</th><th>Time</th><th></th></tr>${os.map(o => {
      const legs = arr(o.leg), sym = legs.length ? legs.map(l => `${l.side.replace(/_/g, ' ')} ${l.quantity} ${l.option_symbol || l.symbol}`).join('<br>') : (o.option_symbol || o.symbol);
      return `<tr><td>${o.id}</td><td>${o.class}</td><td style="text-align:left">${sym}</td><td>${legs.length ? '' : (o.side || '').replace(/_/g, ' ')}</td><td>${o.quantity ?? ''}</td><td>${o.type}</td><td>${o.price ?? ''}</td>
        <td title="${(o.reason_description || '').replace(/"/g, '&quot;')}">${o.status}${o.status === 'rejected' && o.reason_description ? `<div class="k" style="white-space:normal;max-width:260px;color:var(--dn)">${o.reason_description}</div>` : ''}</td><td>${o.avg_fill_price || ''}</td><td>${(o.create_date || '').slice(5, 16).replace('T', ' ')}</td><td>${live(o.status) ? `<button data-cx="${o.id}">Cancel</button>` : ''}</td></tr>`; }).join('')}</table>`;
  }
}
$('#lvTab').addEventListener('click', async e => {
  const t = e.target;
  if (t.dataset.cx) { try { await api('/api/tr/cancel', {id: t.dataset.cx}); lvMsg(`Order ${t.dataset.cx} cancel sent.`); } catch (err) { lvMsg(err.message, true); } lvAccount(true); }
  if (t.dataset.rule) rlOpen(JSON.parse(t.dataset.rule));
  if (t.dataset.rledit) { const r = LV.rules.find(x => x.id === t.dataset.rledit); if (r) rlOpen(r.legs.map(l => l.sym), r); }
  if (t.dataset.rldel) { if (confirm('Delete this close rule?')) { await api('/api/tr/rules/delete', {id: t.dataset.rldel}); lvAccount(true); } }
  if (t.dataset.flat) lcOpen([t.dataset.flat]);
  if (t.dataset.grp) lcOpen(LV.groups[+t.dataset.grp].legs);
});

// ---------- close dialog: one leg, or several option legs as one multileg order; market or limit
// ---------- close rules (take profit / stop loss / price level / time) – stored and checked on the server
const rlKey = syms => syms.slice().sort().join(',');
const rlFind = syms => (LV.rules || []).find(r => r.status === 'active' && r.account === LV.acct && rlKey(r.legs.map(l => l.sym)) === rlKey(syms));
const rlBtn = syms => { const r = rlFind(syms); return `<button data-rule='${JSON.stringify(syms)}' title="${r ? 'Active close rule – click to edit' : 'Add a close rule (take profit, stop loss, price level, time)'}"${r ? ' class="on"' : ''}>⏱${r ? ' rule' : ''}</button>`; };
let RL = null;
function rlOpen(syms, rule) {
  rule = rule || rlFind(syms);
  const P = syms.map(x => LV.pos[x]).filter(Boolean); if (!P.length) return toast('Position not loaded – open the Positions tab first.');
  RL = {syms, rule, P, multi: P.length > 1};
  const root = P[0].root, mid = l => l.bid && l.ask ? (l.bid + l.ask) / 2 : l.last;
  const pl = P.reduce((a, l) => a + mid(l) * l.q * (l.opt ? 100 : 1) - l.cost, 0);
  $('#rlTitle').textContent = `Close rule · ${RL.multi ? `${root} ${P.length}-leg position` : P[0].sym}`;
  $('#rlNow').innerHTML = `${P.map(l => `${l.q} ${l.sym}`).join(' · ')}<br>P&L now (at mid): <b class="${pl >= 0 ? 'pos' : 'neg'}">${$f(pl)}</b>` + (LV.quote && LV.quote.symbol === root ? ` · ${root} last ${LV.quote.last}` : '');
  $('#rlUaL').textContent = `Close if ${root} rises to ≥`; $('#rlUbL').textContent = `Close if ${root} falls to ≤`;
  const c = rule ? rule.cond : {}, o = rule ? rule.order : {type: 'market'};
  $('#rlTp').value = c.tp ?? ''; $('#rlSl').value = c.sl ?? ''; $('#rlUa').value = c.und_above ?? ''; $('#rlUb').value = c.und_below ?? '';
  $('#rlTime').value = c.close_at ? 'at' : ''; $('#rlAt').value = c.close_at || ''; $('#rlHoldN').value = '';
  $$('#rlType button').forEach(b => b.classList.toggle('on', b.dataset.v === (o.type || 'market'))); $('#rlPx').value = o.price ?? ''; $('#rlCD').value = o.cd || 'credit';
  $('#rlDel').classList.toggle('hidden', !rule); $('#rlMsg').textContent = '';
  rlSync(); $('#rlModal').classList.remove('hidden');
}
function rlSync() {
  const tm = $('#rlTime').value; $('#rlHoldBox').classList.toggle('hidden', tm !== 'hold'); $('#rlAt').classList.toggle('hidden', tm !== 'at');
  const lim = seg('rlType') === 'limit'; $('#rlPxRow').classList.toggle('hidden', !lim); $('#rlCD').classList.toggle('hidden', !RL?.multi);
}
$('#rlTime').onchange = rlSync;
$$('#rlType button').forEach(b => b.onclick = () => { $$('#rlType button').forEach(x => x.classList.toggle('on', x === b)); rlSync(); });
$('#rlCancel').onclick = () => $('#rlModal').classList.add('hidden');
$('#rlDel').onclick = async () => { await api('/api/tr/rules/delete', {id: RL.rule.id}); $('#rlModal').classList.add('hidden'); lvAccount(true); };
$('#rlSave').onclick = async () => {
  const tm = $('#rlTime').value, b = {id: RL.rule?.id, legs: RL.P.map(l => ({sym: l.sym, q: l.q})), tp: $('#rlTp').value, sl: $('#rlSl').value,
    und_above: $('#rlUa').value, und_below: $('#rlUb').value, order_type: seg('rlType'), price: $('#rlPx').value, cd: $('#rlCD').value};
  if (tm === 'hold') { const n = +$('#rlHoldN').value; if (!(n > 0)) return ($('#rlMsg').textContent = 'Enter how long to hold.'); b.hold_min = n * +$('#rlHoldU').value; }
  if (tm === 'at') { if (!$('#rlAt').value) return ($('#rlMsg').textContent = 'Pick the date and time.'); b.close_at = $('#rlAt').value; }
  try { await api('/api/tr/rules/save', b); $('#rlModal').classList.add('hidden'); toast('Close rule saved – the server is watching it.'); lvAccount(true); }
  catch (e) { $('#rlMsg').textContent = e.message; }
};
const isOcc = x => /\d{6}[CP]\d{8}$/.test(x || ''), occRoot = x => isOcc(x) ? x.replace(/\d{6}[CP]\d{8}$/, '') : x;
const gcd = (a, b) => b ? gcd(b, a % b) : a;
let LC = null;
function lcOpen(syms) {
  LC = {legs: syms.map(x => Object.assign({on: true}, LV.pos[x])), pxSet: false};
  $('#lcQty').value = ''; $('#lcPx').value = ''; $('#lcMsg').textContent = '';
  $$('#lcType button').forEach(b => b.classList.toggle('on', b.dataset.v === 'market'));
  $('#lcModal').classList.remove('hidden'); lcRender();
}
const lcSel = () => LC.legs.filter(l => l.on);
function lcCalc() {
  const L = lcSel(), N = L.length ? L.map(l => Math.abs(l.q)).reduce(gcd) : 0, qty = Math.min(N, Math.max(1, Math.floor(+$('#lcQty').value || N)));
  const mid = l => l.bid && l.ask ? (l.bid + l.ask) / 2 : l.last;
  // per 1 unit (spread): + = you receive (credit), - = you pay (debit). Long legs are sold, short legs are bought back.
  const net = L.reduce((a, l) => a + l.q / N * mid(l), 0), nat = L.reduce((a, l) => a + (l.q > 0 ? l.q / N * l.bid : l.q / N * l.ask), 0);
  return {L, N, qty, net, nat, multi: L.length > 1, mult: L.some(l => l.opt) ? 100 : 1};
}
function lcRender() {
  $('#lcMsg').textContent = '';
  const C = lcCalc(), {L, N, multi} = C, lim = seg('lcType') === 'limit';
  $('#lcTitle').textContent = LC.legs.length > 1 ? `Close ${occRoot(LC.legs[0].sym)} multileg position` : `Close ${LC.legs[0].sym}`;
  $('#lcLegs').innerHTML = `<table><tr>${LC.legs.length > 1 ? '<th></th>' : ''}<th>Leg</th><th>Position</th><th>Closing order</th><th>Bid</th><th>Ask</th></tr>${LC.legs.map((l, i) =>
    `<tr>${LC.legs.length > 1 ? `<td><input type="checkbox" data-lc="${i}" ${l.on ? 'checked' : ''}></td>` : ''}<td>${l.sym}</td><td>${l.q}</td>
     <td>${l.on ? `${l.opt ? (l.q > 0 ? 'sell to close' : 'buy to close') : (l.q > 0 ? 'sell' : 'buy to cover')} ${N ? Math.abs(l.q) / N * C.qty : ''}` : '—'}</td><td>${l.bid || '—'}</td><td>${l.ask || '—'}</td></tr>`).join('')}</table>`;
  $$('#lcLegs [data-lc]').forEach(b => b.onchange = () => { LC.legs[+b.dataset.lc].on = b.checked; LC.pxSet = false; lcRender(); });
  $('#lcQtyL').textContent = multi ? 'Spreads' : (L[0]?.opt ? 'Contracts' : 'Shares');
  $('#lcQty').max = N; if (!$('#lcQty').value || +$('#lcQty').value > N) $('#lcQty').value = N || '';
  $('#lcQtyMax').textContent = N ? `of ${N}` + (multi ? ` (legs closed in ratio ${L.map(l => Math.abs(l.q) / N).join(':')})` : '') : '';
  $('#lcPxRow').classList.toggle('hidden', !lim); $('#lcCD').classList.toggle('hidden', !multi);
  if (lim && !LC.pxSet && L.length) { $('#lcPx').value = Math.abs(multi ? C.net : (C.net / (L[0].q / N))).toFixed(2); $('#lcCD').value = C.net >= 0 ? 'credit' : 'debit'; LC.pxSet = true; }
  const err = !L.length ? 'Pick at least one leg.' : L.length > 4 ? 'Tradier allows at most 4 legs in one multileg order – untick some legs.'
    : multi && L.some(l => !l.opt) ? 'Multileg closes are for option legs only.' : multi && new Set(L.map(l => occRoot(l.sym))).size > 1 ? 'All legs must be on the same underlying.' : '';
  const cd = v => `$${Math.abs(v).toFixed(2)} ${v >= 0 ? 'credit' : 'debit'}`;
  $('#lcEst').innerHTML = err ? `<span class="neg">${err}</span>` : multi
    ? `Per spread: mid ${cd(C.net)} · natural ${cd(C.nat)}. Total at mid ≈ ${$f(C.net * C.mult * C.qty)} (${C.net >= 0 ? 'you receive' : 'you pay'}).`
    : `Mid ${(C.net / (L[0].q / N)).toFixed(2)} · bid ${L[0].bid || '—'} · ask ${L[0].ask || '—'}`;
  $('#lcSend').disabled = $('#lcPreview').disabled = !!err;
}
function lcBody() {
  const C = lcCalc(), {L, N, qty, multi} = C, lim = seg('lcType') === 'limit', px = +$('#lcPx').value;
  if (lim && !(px > 0)) throw new Error('Enter a limit price above $0.00, or choose Market.');
  if (!multi) {
    const l = L[0], n = Math.abs(l.q) / N * qty, t = lim ? 'limit' : 'market', price = lim ? px.toFixed(2) : '';
    return l.opt ? {class: 'option', symbol: l.root, option_symbol: l.sym, side: l.q > 0 ? 'sell_to_close' : 'buy_to_close', quantity: n, type: t, duration: 'day', price}
                 : {class: 'equity', symbol: l.sym, side: l.q > 0 ? 'sell' : 'buy_to_cover', quantity: n, type: t, duration: 'day', price};
  }
  const b = {class: 'multileg', symbol: L[0].root, type: lim ? $('#lcCD').value : 'market', duration: 'day', price: lim ? px.toFixed(2) : ''};
  L.forEach((l, i) => { b[`option_symbol[${i}]`] = l.sym; b[`side[${i}]`] = l.q > 0 ? 'sell_to_close' : 'buy_to_close'; b[`quantity[${i}]`] = Math.abs(l.q) / N * qty; });
  return b;
}
async function lcSend(preview) {
  let body; try { body = lcBody(); } catch (e) { $('#lcMsg').textContent = e.message; return; }
  if (!preview) {
    const C = lcCalc(), what = C.multi ? `${C.qty} × ${C.L.length}-leg ${C.L[0].root} spread` : `${body.quantity} ${C.L[0].sym}`;
    if (!confirm(`Send to the Tradier sandbox: close ${what} at ${body.type === 'market' ? 'market' : `${body.type} ${body.price}`}?`)) return;
  }
  $('#lcMsg').textContent = preview ? 'Previewing…' : 'Sending…';
  try {
    const o = await lvSend(body, preview);
    if (preview) $('#lcMsg').textContent = $('#lvMsg').textContent; else $('#lcModal').classList.add('hidden');
  } catch (e) { $('#lcMsg').textContent = e.message; }
}
$$('#lcType button').forEach(b => b.onclick = () => { $$('#lcType button').forEach(x => x.classList.toggle('on', x === b)); lcRender(); });
$('#lcQty').oninput = lcRender; $('#lcPx').oninput = () => { LC.pxSet = true; };
$('#lcPreview').onclick = () => lcSend(true); $('#lcSend').onclick = () => lcSend(false);
$('#lcCancel').onclick = () => $('#lcModal').classList.add('hidden');
$('#lcRule').onclick = () => { const syms = lcSel().map(l => l.sym); if (!syms.length) return; $('#lcModal').classList.add('hidden'); rlOpen(syms); };
$$('.lvAcct .tabs [data-lt]').forEach(b => b.onclick = () => { LV.tab = b.dataset.lt; $$('.lvAcct .tabs [data-lt]').forEach(x => x.classList.toggle('on', x === b)); lvAccount(true).catch(e => lvMsg(e.message, true)); });

// ---------- symbol search
let lvSugT;
$('#lvSym').addEventListener('input', e => {
  clearTimeout(lvSugT); const q = e.target.value.trim(); if (!q) { $('#lvSug').classList.add('hidden'); return; }
  lvSugT = setTimeout(async () => {
    try {
      const S_ = arr(((await tr('markets/search', {q, indexes: 'true'})).securities || {}).security).slice(0, 25);
      const box = $('#lvSug'); if (!S_.length) { box.classList.add('hidden'); return; }
      box.innerHTML = S_.map(s => `<div data-s="${s.symbol}"><b>${s.symbol}</b> <span class="k">${s.type || ''}</span> ${(s.description || '').slice(0, 40)}</div>`).join(''); box.classList.remove('hidden');
      const r = $('#lvSym').getBoundingClientRect(); box.style.left = r.left + 'px'; box.style.top = (r.bottom + 2) + 'px';
    } catch (err) {}
  }, 250);
});
$('#lvSug').onclick = e => { const d = e.target.closest('[data-s]'); if (d) lvSetSym(d.dataset.s); };
$('#lvSym').addEventListener('keydown', e => { if (e.key === 'Enter') lvSetSym(e.target.value); });
document.addEventListener('mousedown', e => { if (!e.target.closest('.lvSymBox')) $('#lvSug').classList.add('hidden'); });
async function lvSetSym(s) {                         // search box: put a symbol on the active chart
  s = (s || '').trim().toUpperCase(); if (!s) return;
  $('#lvSug').classList.add('hidden');
  const c = charts[activeIdx];
  if (LIVE && c) { c.sym = s; c.cell.querySelector('.sym').textContent = s; saveChartCfg(); lvLoadChart(c); }
  await lvFocusSym(s);
}
async function lvFocusSym(s) {                       // quote, order panel and option chain follow the active chart's symbol
  LV.sym = s; ls('lvSym', s); $('#lvSym').value = s; $('#oaSym').textContent = s;
  LV.chain = []; LV.byK = {}; LV.strikes = []; LV.legs = [];
  if (!LV.connected) return;
  await lvQuote().catch(() => {});
  await lvExpiries().catch(e => lvMsg(e.message, true));
}
$('#lvRefresh').onclick = () => lvLoadAll();

// ---------- expirations & chain
const fmtD = d => { const x = new Date(d + 'T12:00:00Z'); return x.toLocaleDateString('en-US', {month: 'short', day: 'numeric', year: 'numeric', timeZone: 'UTC'}); };
const fmtDs = d => { const x = new Date(d + 'T12:00:00Z'); return x.toLocaleDateString('en-US', {month: 'short', day: 'numeric', timeZone: 'UTC'}) + " '" + d.slice(2, 4); };
async function lvExpiries() {
  if (LV.strat === 'equity') { oaRender(); return; }
  const ex = arr(((await tr('markets/options/expirations', {symbol: LV.sym, includeAllRoots: 'true'})).expirations || {}).date);
  LV.exps = ex; const cur = $('#oaExp').value;
  $('#oaExp').innerHTML = ex.map(d => `<option value="${d}">${fmtDs(d)}</option>`).join('') || '<option value="">no options</option>';
  if (ex.includes(cur)) $('#oaExp').value = cur;
  if (ex.length) await lvChain(true); else { LV.chain = []; oaRender(); lvMsg(`${LV.sym} has no listed options – choose Equity.`); }
}
async function lvChain(reset) {
  const exp = $('#oaExp').value; if (!exp) return;
  const j = await tr('markets/options/chains', {symbol: LV.sym, expiration: exp, greeks: 'true'});
  LV.chain = arr((j.options || {}).option); LV.byK = {};
  LV.chain.forEach(o => { (LV.byK[+o.strike] = LV.byK[+o.strike] || {})[o.option_type] = o; });
  LV.strikes = Object.keys(LV.byK).map(Number).sort((a, b) => a - b);
  if (reset || !LV.legs.length || LV.legs.some(l => !LV.byK[l.k])) oaBuildLegs(); else oaRender();
  if (!$('#ocModal').classList.contains('hidden')) ocRender();
}
async function lvChainRefresh() { if (LV.strat !== 'equity' && $('#oaExp').value) await lvChain(false); }
function atmIdx() { const px = +(LV.quote && LV.quote.last) || 0, S_ = LV.strikes; let b = 0; S_.forEach((k, i) => { if (Math.abs(k - px) < Math.abs(S_[b] - px)) b = i; }); return b; }
function oaBuildLegs() {
  const st = STRATS[LV.strat]; LV.legs = [];
  if (st.legs && LV.strikes.length) {
    const a = atmIdx();
    LV.legs = st.legs.map(([act, type, off]) => ({act, type, k: LV.strikes[Math.min(LV.strikes.length - 1, Math.max(0, a + off))], ratio: 1}));
  }
  oaSetPriceFromMid(); oaRender();
}
$('#oaExp').onchange = () => lvChain(false).catch(e => lvMsg(e.message, true));
$('#oaExpPrev').onclick = () => { const s = $('#oaExp'); if (s.selectedIndex > 0) { s.selectedIndex--; s.onchange(); } };
$('#oaExpNext').onclick = () => { const s = $('#oaExp'); if (s.selectedIndex < s.options.length - 1) { s.selectedIndex++; s.onchange(); } };
$('#oaStrat').onchange = e => { LV.strat = e.target.value; ls('lvStrat', LV.strat);
  if (LV.strat === 'equity') { oaSetPriceFromMid(); oaRender(); return; }
  if (!LV.chain.length) lvExpiries().catch(err => lvMsg(err.message, true)); else oaBuildLegs(); };

// ---------- legs UI
const legName = l => (l.act === 'buy' ? 'Long ' : 'Short ') + l.type;
const optOf = l => (LV.byK[l.k] || {})[l.type];
function oaLegsHtml() {
  if (LV.strat === 'equity') {
    return `<div class="oaLeg"><div class="oaL">Side</div><div class="oaStep"><select id="oaEqSide" style="width:150px">${[['buy', 'Buy'], ['sell', 'Sell'], ['sell_short', 'Sell short'], ['buy_to_cover', 'Buy to cover']]
      .map(([v, t]) => `<option value="${v}" ${v === LV.eqSide ? 'selected' : ''}>${t}</option>`).join('')}</select></div></div>`;
  }
  if (!LV.legs.length) return `<div class="k">${LV.strat === 'custom' ? 'Open the chain ▦ and click bids / asks to add legs.' : 'Loading chain…'}</div>`;
  return LV.legs.map((l, i) => `<div class="oaLeg ${l.act === 'buy' ? 'long' : 'short'}"><div class="oaL">${legName(l)}${LV.strat === 'custom' ? ` <a href="#" data-rmleg="${i}">✕</a>` : ''}</div>
    <div class="oaStep"><button data-lk="${i}" data-d="-1">−</button><select data-lks="${i}">${LV.strikes.map(k => `<option ${k === l.k ? 'selected' : ''}>${k}</option>`).join('')}</select><button data-lk="${i}" data-d="1">+</button></div></div>`).join('');
}
$('#oaLegs').addEventListener('click', e => {
  const t = e.target;
  if (t.dataset.lk != null) { const l = LV.legs[+t.dataset.lk], i = LV.strikes.indexOf(l.k) + +t.dataset.d; if (i >= 0 && i < LV.strikes.length) { l.k = LV.strikes[i]; oaSetPriceFromMid(); oaRender(); } }
  if (t.dataset.rmleg != null) { e.preventDefault(); LV.legs.splice(+t.dataset.rmleg, 1); oaSetPriceFromMid(); oaRender(); }
});
$('#oaLegs').addEventListener('change', e => {
  const t = e.target;
  if (t.dataset.lks != null) { LV.legs[+t.dataset.lks].k = +t.value; oaSetPriceFromMid(); oaRender(); }
  if (t.id === 'oaEqSide') { LV.eqSide = t.value; oaRender(); }
});

// ---------- pricing / metrics
const normCdf = x => { const t = 1 / (1 + 0.2316419 * Math.abs(x)), d = 0.3989423 * Math.exp(-x * x / 2);
  const p = d * t * (0.3193815 + t * (-0.3565638 + t * (1.781478 + t * (-1.821256 + t * 1.330274)))); return x > 0 ? 1 - p : p; };
function oaPrices() {     // signed net per 1 spread: + = debit
  let mid = 0, nat = 0, best = 0;
  for (const l of LV.legs) {
    const o = optOf(l); if (!o) return null;
    const s = l.act === 'buy' ? 1 : -1, b = +o.bid || 0, a = +o.ask || 0;
    mid += s * (a + b) / 2 * l.ratio; nat += (s > 0 ? a : -b) * l.ratio; best += (s > 0 ? b : -a) * l.ratio;
  }
  return {mid, nat, best};
}
const tick = p => Math.abs(p) >= 3 ? 0.05 : 0.01;
const roundT = p => { const t = tick(p); return Math.round(p / t) * t; };
function oaSetPriceFromMid() {
  if (LV.strat === 'equity') { $('#oaPx').value = LV.quote ? (+LV.quote.last).toFixed(2) : ''; return; }
  const P = oaPrices(); $('#oaPx').value = P ? Math.abs(roundT(P.mid)).toFixed(2) : '';
}
function oaMetrics() {
  if (LV.strat === 'equity' || !LV.legs.length) return null;
  const P = oaPrices(); if (!P || !LV.quote) return null;
  const S0 = +LV.quote.last, qty = Math.max(1, +$('#oaQty').value || 1);
  const debit = P.mid >= 0, px = Math.abs(+$('#oaPx').value || Math.abs(P.mid)), cost = (debit ? 1 : -1) * px;
  const ivs = LV.legs.map(l => { const g = (optOf(l) || {}).greeks || {}; return +(g.mid_iv || g.smv_vol || 0); }).filter(v => v > 0);
  const iv = ivs.length ? ivs.reduce((a, b) => a + b) / ivs.length : 0.2;
  const exp = $('#oaExp').value, now = new Date(), expEnd = new Date(exp + 'T21:00:00Z');                 // ~16:00 ET close
  const dte = Math.max(0, Math.round((new Date(exp + 'T12:00:00Z') - new Date(now.toISOString().slice(0, 10) + 'T12:00:00Z')) / 864e5));
  const T = Math.max((expEnd - now) / (365 * 864e5), 1 / (365 * 24 * 4));
  const pay = S => { let v = 0; for (const l of LV.legs) { const s = l.act === 'buy' ? 1 : -1; v += s * l.ratio * (l.type === 'call' ? Math.max(0, S - l.k) : Math.max(0, l.k - S)); } return (v - cost) * 100 * qty; };
  const Ks = LV.legs.map(l => l.k), kLo = Math.min(...Ks, S0), kHi = Math.max(...Ks, S0), sd = S0 * iv * Math.sqrt(T);
  const lo = Math.max(0.01, Math.min(kLo - (kHi - kLo) * 0.6, S0 - 3.5 * sd)), hi = Math.max(kHi + (kHi - kLo) * 0.6, S0 + 3.5 * sd);
  const N = 600, xs = [], ys = [];
  for (let i = 0; i <= N; i++) { const x = lo + (hi - lo) * i / N; xs.push(x); ys.push(pay(x)); }
  const slopeL = pay(lo) - pay(lo + 1), slopeR = pay(hi + 1) - pay(hi);       // payoff still growing beyond the window?
  const maxP = slopeR > 1e-6 || slopeL > 1e-6 ? Infinity : Math.max(...ys), maxL = slopeR < -1e-6 || slopeL < -1e-6 ? -Infinity : Math.min(...ys);
  const be = []; for (let i = 1; i <= N; i++) if ((ys[i - 1] < 0) !== (ys[i] < 0)) be.push(xs[i - 1] + (xs[i] - xs[i - 1]) * (0 - ys[i - 1]) / (ys[i] - ys[i - 1]));
  const F = x => x <= 0 ? 0 : normCdf((Math.log(x / S0) + 0.5 * iv * iv * T) / (iv * Math.sqrt(T)));
  let pop = 0, pMax = 0, pMin = 0, ev = 0;
  const yMax = Math.max(...ys), yMin = Math.min(...ys), tol = Math.max(1, (yMax - yMin) * 0.002);
  for (let i = 0; i <= N; i++) {
    const a = i === 0 ? 0 : (xs[i - 1] + xs[i]) / 2, b = i === N ? Infinity : (xs[i] + xs[i + 1]) / 2;
    const p = (b === Infinity ? 1 : F(b)) - F(a), y = ys[i];
    ev += p * y; if (y > 0) pop += p; if (y >= yMax - tol) pMax += p; if (y <= yMin + tol) pMin += p;
  }
  return {S0, qty, iv, dte, T, P, debit, px, xs, ys, maxP, maxL, be, pop, pMax: isFinite(maxP) ? pMax : null, pMin: isFinite(maxL) ? pMin : null, ev,
          rr: isFinite(maxP) && isFinite(maxL) && maxL < 0 ? maxP / -maxL : null, alpha: isFinite(maxL) && maxL < 0 ? ev / -maxL : null, pay};
}
function oaRender() {
  const eq = LV.strat === 'equity';
  $('#oaExpBox').style.visibility = eq ? 'hidden' : '';
  $('#oaLegs').innerHTML = oaLegsHtml();
  $('#oaQtyL').textContent = eq ? 'Shares' : 'Quantity'; $('#oaPxL').textContent = $('#oaSmart').value === 'off' || $('#oaSmart').value === 'day' ? 'Limit Price' : 'Final Price';
  $('#oaPxBox').style.visibility = $('#oaSmart').value === 'market' ? 'hidden' : '';
  if (eq) {
    const q = LV.quote, n = +$('#oaQty').value || 0, px = +$('#oaPx').value || (q ? +q.last : 0);
    $('#oaStats').innerHTML = q ? `<div><span>Last</span>${$f(+q.last)}</div><div><span>Bid / Ask</span>${q.bid ?? '—'} / ${q.ask ?? '—'}</div>
      <div><span>Est. ${/buy/.test(LV.eqSide) ? 'cost' : 'proceeds'}</span>${$f(n * px)}</div><div><span>Shares</span>${n}</div>` : '';
    $('#oaPay').style.display = 'none'; LV.M = null; return;
  }
  const M = LV.M = oaMetrics();
  $('#oaPay').style.display = M ? '' : 'none';
  if (!M) { $('#oaStats').innerHTML = ''; return; }
  const pct = v => v == null ? 'N/A' : (v * 100).toFixed(v < 0.1 && v > -0.1 ? 1 : 0) + '%', pill = (v, good) => `<b class="pill ${good ? 'g' : 'r'}">${v}</b>`;
  const lab = M.debit ? 'Debit' : 'Credit', rng = M.debit ? `${$f(M.P.best)} → ${$f(M.P.nat)}` : `${$f(-M.P.nat)} → ${$f(-M.P.best)}`;
  const inf = v => v === Infinity ? 'Unlimited' : v === -Infinity ? '-Unlimited' : $f(v, 0);
  $('#oaStats').innerHTML = `
    <div><span>${lab}</span>${rng}</div><div><span>Reward/Risk</span>${M.rr == null ? 'N/A' : pill(pct(M.rr), M.rr >= 1)}</div>
    <div><span>Mid Price</span>${$f(Math.abs(M.P.mid))}</div><div><span title="Expected value ÷ max loss">Alpha ⓘ</span>${M.alpha == null ? 'N/A' : pill(pct(M.alpha), M.alpha >= 0)}</div>
    <div><span>DTE</span>${M.dte} days</div><div><span title="Expected P&L at expiration under a lognormal model using the legs' implied volatility">EV ⓘ</span>${$f(M.ev)}</div>
    <div><span>Breakeven</span>${M.be.length ? M.be.map(x => x.toFixed(2)).join(', ') : '—'}</div><div><span>Prob Of Profit</span>${pill(pct(M.pop), M.pop >= 0.5)}</div>
    <div><span>Max Profit</span><b class="pos">${inf(M.maxP)}</b></div><div><span>Prob Of Max Profit</span>${M.pMax == null ? 'N/A' : pill(pct(M.pMax), M.pMax >= 0.5)}</div>
    <div><span>Max Loss</span><b class="neg">${inf(M.maxL)}</b></div><div><span>Prob Of Max Loss</span>${M.pMin == null ? 'N/A' : pill(pct(M.pMin), M.pMin < 0.5)}</div>
    <div><span>Implied vol</span>${(M.iv * 100).toFixed(1)}%</div><div><span>Contracts</span>${M.qty}</div>`;
  oaDrawPay();
}
function oaDrawPay(hx) {
  const M = LV.M, cv = $('#oaCanvas'); if (!M) return;
  const dpr = devicePixelRatio || 1, W = cv.clientWidth, H = cv.clientHeight; if (!W || !H) return;
  cv.width = W * dpr; cv.height = H * dpr; const g = cv.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
  const L = 46, R = 8, Tp = 10, B = 22, xs = M.xs, ys = M.ys;
  // zoom the x-range around strikes and price like OptionAlpha
  const Ks = LV.legs.map(l => l.k), span = Math.max(Math.max(...Ks, M.S0) - Math.min(...Ks, M.S0), M.S0 * 0.002);
  const x0 = Math.min(...Ks, M.S0) - span * 0.5, x1 = Math.max(...Ks, M.S0) + span * 0.5;
  const pts = xs.map((x, i) => [x, ys[i]]).filter(([x]) => x >= x0 && x <= x1);
  const yv = pts.map(p => p[1]), yHi = Math.max(...yv, 0), yLo = Math.min(...yv, 0), pad = (yHi - yLo) * 0.08 || 1;
  const X_ = x => L + (x - x0) / (x1 - x0) * (W - L - R), Y_ = y => Tp + (yHi + pad - y) / (yHi - yLo + 2 * pad) * (H - Tp - B);
  const ink = lightBg() ? '#787b86' : '#9598a1'; g.font = '10px sans-serif'; g.fillStyle = ink; g.strokeStyle = lightBg() ? '#e0e3eb' : '#2a2e39';
  const rawStep = (yHi - yLo + 2 * pad) / 5, mag = 10 ** Math.floor(Math.log10(rawStep || 1)), step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(m => m >= rawStep) || rawStep;
  for (let v = Math.ceil((yLo - pad) / step) * step; v <= yHi + pad; v += step) { const y = Y_(v); g.beginPath(); g.moveTo(L, y); g.lineTo(W - R, y); g.stroke(); g.fillText($f(v, 0), 2, y + 3); }
  [...new Set(Ks)].forEach(k => { const x = X_(k); g.fillText(k, x - 12, H - 6); });
  // fills
  const y0 = Y_(0);
  g.beginPath(); g.moveTo(X_(pts[0][0]), y0); pts.forEach(([x, y]) => g.lineTo(X_(x), Y_(Math.max(y, 0)))); g.lineTo(X_(pts.at(-1)[0]), y0); g.fillStyle = 'rgba(8,153,129,.18)'; g.fill();
  g.beginPath(); g.moveTo(X_(pts[0][0]), y0); pts.forEach(([x, y]) => g.lineTo(X_(x), Y_(Math.min(y, 0)))); g.lineTo(X_(pts.at(-1)[0]), y0); g.fillStyle = 'rgba(242,54,69,.14)'; g.fill();
  g.lineWidth = 2;
  for (let i = 1; i < pts.length; i++) { g.strokeStyle = pts[i][1] >= 0 ? '#089981' : '#f23645'; g.beginPath(); g.moveTo(X_(pts[i - 1][0]), Y_(pts[i - 1][1])); g.lineTo(X_(pts[i][0]), Y_(pts[i][1])); g.stroke(); }
  g.lineWidth = 1; g.setLineDash([4, 3]);
  M.be.filter(b => b >= x0 && b <= x1).forEach(b => { g.strokeStyle = ink; g.beginPath(); g.moveTo(X_(b), Tp); g.lineTo(X_(b), H - B); g.stroke(); g.fillStyle = ink; g.fillText(b.toFixed(2), X_(b) - 18, H - B - 4); });
  const xs0 = X_(M.S0); g.strokeStyle = '#2962ff'; g.beginPath(); g.moveTo(xs0, Tp); g.lineTo(xs0, H - B); g.stroke(); g.setLineDash([]);
  const chip = (x, y, txt, bg) => { g.font = 'bold 10px sans-serif'; const w = g.measureText(txt).width + 8; const xx = Math.min(Math.max(x - w / 2, L), W - R - w); g.fillStyle = bg; g.fillRect(xx, y, w, 14); g.fillStyle = '#fff'; g.fillText(txt, xx + 4, y + 10); };
  chip(xs0, 0, M.S0.toFixed(2), '#2962ff');
  if (hx != null && hx >= L && hx <= W - R) {
    const S = x0 + (hx - L) / (W - L - R) * (x1 - x0), v = M.pay(S);
    g.strokeStyle = ink; g.setLineDash([2, 2]); g.beginPath(); g.moveTo(hx, Tp); g.lineTo(hx, H - B); g.stroke(); g.setLineDash([]);
    chip(hx, Math.min(Math.max(Y_(v) - 7, Tp), H - B - 14), `${v >= 0 ? '+' : ''}${$f(v, 0)} @ ${S.toFixed(2)}`, v >= 0 ? '#089981' : '#f23645');
  }
}
$('#oaCanvas').addEventListener('mousemove', e => oaDrawPay(e.offsetX));
$('#oaCanvas').addEventListener('mouseleave', () => oaDrawPay());
window.addEventListener('resize', () => { if (LIVE) oaDrawPay(); });

// ---------- steppers
document.addEventListener('click', e => {
  const b = e.target.closest('.lvSide [data-st]'); if (!b) return;
  const d = +b.dataset.d;
  if (b.dataset.st === 'qty') { $('#oaQty').value = Math.max(1, (+$('#oaQty').value || 1) + d); }
  else { const v = +$('#oaPx').value || 0, t = LV.strat === 'equity' ? 0.01 : tick(v); $('#oaPx').value = Math.max(0, roundT(v + d * t)).toFixed(2); }
  oaRender();
});
['oaQty', 'oaPx'].forEach(id => $('#' + id).addEventListener('change', oaRender));
$('#oaSmart').onchange = oaRender;

// ---------- option chain modal (OptionAlpha layout)
$('#oaChainBtn').onclick = () => { if (!LV.chain.length) return toast('No chain loaded'); LV.ocN = 8; $('#ocModal').classList.remove('hidden'); ocRender(true); };
$('#ocClose').onclick = () => $('#ocModal').classList.add('hidden');
$('#ocUp').onclick = () => { LV.ocN += 8; ocRender(); };
$('#ocDown').onclick = () => { LV.ocN += 8; ocRender(); };
function ocRender(scroll) {
  const S0 = +(LV.quote && LV.quote.last) || 0, a = atmIdx(), ks = LV.strikes.slice(Math.max(0, a - LV.ocN), a + LV.ocN + 1).reverse();
  $('#ocTitle').textContent = `${LV.sym} · ${fmtD($('#oaExp').value)}`;
  const f = v => v == null ? '–' : '$' + (+v).toFixed(2), dl = o => o && o.greeks && o.greeks.delta != null ? (+o.greeks.delta).toFixed(2).replace(/^(-?)0\./, '$1.') : '–';
  const oi = v => v == null ? '–' : v >= 1000 ? (v / 1000).toFixed(1) + 'K' : v;
  const badge = (o, side) => { const l = LV.legs.find(x => optOf(x) === o && (side === 'ask' ? x.act === 'buy' : x.act === 'sell')); if (!l) return '';
    return `<span class="badge ${l.act === 'sell' ? 's' : ''}">${l.act === 'buy' ? 'L' : 'S'}${l.type === 'call' ? 'C' : 'P'}</span>`; };
  let rows = '', done = false;
  for (const k of ks) {
    if (!done && k < S0) { rows += `<tr class="lp"><td colspan="11">Last price <b>${S0.toFixed(2)}</b></td></tr>`; done = true; }
    const c = LV.byK[k].call, p = LV.byK[k].put, ci = k < S0 ? 'itm' : '', pi = k > S0 ? 'itm' : '';
    rows += `<tr><td>${(((k - S0) / S0) * 100).toFixed(2)}%</td><td>${oi(c?.open_interest)}</td><td>${dl(c)}</td>
      <td class="q ${ci}" data-o="${c?.symbol || ''}" data-sd="bid">${badge(c, 'bid')}${f(c?.bid)}</td><td class="q ${ci}" data-o="${c?.symbol || ''}" data-sd="ask">${badge(c, 'ask')}${f(c?.ask)}</td>
      <td class="k">${k.toLocaleString()}</td>
      <td class="q ${pi}" data-o="${p?.symbol || ''}" data-sd="bid">${badge(p, 'bid')}${f(p?.bid)}</td><td class="q ${pi}" data-o="${p?.symbol || ''}" data-sd="ask">${badge(p, 'ask')}${f(p?.ask)}</td>
      <td>${dl(p)}</td><td>${oi(p?.open_interest)}</td><td>${(((S0 - k) / S0) * 100).toFixed(2)}%</td></tr>`;
  }
  if (!done) rows += `<tr class="lp"><td colspan="11">Last price <b>${S0.toFixed(2)}</b></td></tr>`;
  $('#ocTable').innerHTML = `<table><tr class="h1"><th class="grp" colspan="5">Calls</th><th></th><th class="grp" colspan="5">Puts</th></tr>
    <tr class="h2"><th>OTM %</th><th>OI</th><th>Delta</th><th>Bid</th><th>Ask</th><th>Strike</th><th>Bid</th><th>Ask</th><th>Delta</th><th>OI</th><th>OTM %</th></tr>${rows}</table>`;
  { const h1 = $('#ocTable tr.h1'); if (h1) $$('#ocTable tr.h2 th').forEach(t => t.style.top = h1.offsetHeight + 'px'); }
  if (scroll) { const lp = $('#ocTable tr.lp'); if (lp) lp.scrollIntoView({block: 'center'}); }
}
$('#ocTable').addEventListener('click', e => {
  const td = e.target.closest('td.q'); if (!td || !td.dataset.o) return;
  const o = LV.chain.find(x => x.symbol === td.dataset.o); if (!o) return;
  const act = td.dataset.sd === 'ask' ? 'buy' : 'sell', type = o.option_type;
  let l = LV.strat === 'custom' ? null : LV.legs.find(x => x.act === act && x.type === type);
  if (l) l.k = +o.strike;
  else {
    if (LV.legs.length >= 4) return toast('Tradier multileg orders allow up to 4 legs');
    if (LV.strat !== 'custom') { LV.strat = 'custom'; $('#oaStrat').value = 'custom'; }
    LV.legs.push({act, type, k: +o.strike, ratio: 1});
  }
  oaSetPriceFromMid(); oaRender(); ocRender();
});

// ---------- orders: Tradier body + SmartPricing
function oaBody(price, typeOverride) {
  const qty = Math.max(1, +$('#oaQty').value || 1), dur = 'day';
  if (LV.strat === 'equity') {
    const t = typeOverride || 'limit';
    return {class: 'equity', symbol: LV.sym, side: LV.eqSide, quantity: qty, type: t, duration: dur, price: t === 'limit' ? price.toFixed(2) : ''};
  }
  const L = LV.legs; if (!L.length) throw new Error('Add at least one leg.');
  const sym = l => (optOf(l) || {}).symbol; if (L.some(l => !sym(l))) throw new Error('A leg has no contract at that strike.');
  const side = l => l.act === 'buy' ? 'buy_to_open' : 'sell_to_open';
  if (L.length === 1) {
    const t = typeOverride || 'limit';
    if (t === 'limit' && !(Math.abs(price) > 0)) throw new Error('Set a limit price above $0.00 (or choose Market).');
    return {class: 'option', symbol: LV.sym, option_symbol: sym(L[0]), side: side(L[0]), quantity: qty, type: t, duration: dur, price: t === 'limit' ? Math.abs(price).toFixed(2) : ''};
  }
  const t = typeOverride || (price >= 0 ? 'debit' : 'credit');
  if (/debit|credit/.test(t) && !(Math.abs(price) > 0)) throw new Error('Set a net price above $0.00 (or choose Market).');
  const b = {class: 'multileg', symbol: LV.sym, type: t, duration: dur, price: /debit|credit/.test(t) ? Math.abs(price).toFixed(2) : ''};
  L.forEach((l, i) => { b[`option_symbol[${i}]`] = sym(l); b[`side[${i}]`] = side(l); b[`quantity[${i}]`] = qty * l.ratio; });
  return b;
}
function oaSignedPrice() {        // + = debit / pay, - = credit / receive
  const v = Math.abs(+$('#oaPx').value || 0);
  if (LV.strat === 'equity') return v;
  const P = oaPrices(); return (P && P.mid < 0 ? -1 : 1) * v;
}
async function lvSend(body, preview) {
  lvMsg(preview ? 'Previewing…' : 'Sending…');
  try {
    const r = await api('/api/tr/order', Object.assign({}, body, {preview: preview ? 'true' : ''}), 30000), o = r.order || {};
    if (preview) {
      const keys = ['result', 'cost', 'commission', 'fees', 'order_cost', 'margin_change', 'buying_power', 'strategy', 'day_trades'];
      lvMsg('Preview: ' + keys.filter(k => o[k] != null).map(k => `${k.replace(/_/g, ' ')} ${o[k]}`).join(' · ') + (o.status ? ` · ${o.status}` : ''));
    } else { lvMsg(`Order sent · id ${o.id ?? '?'} · ${o.status ?? ''}`); oaShowOrders(); }
    return o;
  } catch (e) { lvMsg(e.message, true); throw e; }
}
function oaShowOrders() { LV.tab = 'ord'; $$('.lvAcct .tabs [data-lt]').forEach(x => x.classList.toggle('on', x.dataset.lt === 'ord')); setTimeout(() => lvAccount(true).catch(() => {}), 800); }
const sleep = ms => new Promise(r => setTimeout(r, ms));
async function oaSmartPlace() {
  const mode = $('#oaSmart').value, cfg = {normal: [4, 10], fast: [3, 5], patient: [5, 20], off: [1, 0], day: [1, 0]}[mode];
  if (mode === 'market') return lvSend(oaBody(0, 'market'), false);
  const start = oaSignedPrice();
  let worst = start;
  if (LV.strat === 'equity') { const q = LV.quote || {}; worst = /buy/.test(LV.eqSide) ? +q.ask || start : +q.bid || start; }
  else { const P = oaPrices(); if (P) worst = P.nat; }
  const n = cfg[0], prices = Array.from({length: n}, (_, i) => n === 1 ? start : start + (worst - start) * i / (n - 1)).map(p => LV.strat === 'equity' ? Math.round(p * 100) / 100 : roundT(p));
  const o = await lvSend(oaBody(prices[0]), false); if (!o || !o.id || n === 1) return;
  LV.working = true; $('#oaGo').disabled = true;
  try {
    for (let i = 1; i <= n; i++) {
      for (let s = cfg[1]; s > 0; s--) { lvMsg(`SmartPricing ${mode}: price ${i}/${n} @ ${Math.abs(prices[i - 1]).toFixed(2)} · next step in ${s}s`); await sleep(1000); }
      const st = ((await tr(`accounts/${LV.acct}/orders/${o.id}`)).order || {}).status;
      if (st === 'filled') { lvMsg(`Filled @ ${Math.abs(prices[i - 1]).toFixed(2)} (order ${o.id}).`); break; }
      if (!['open', 'pending', 'partially_filled'].includes(st)) { lvMsg(`Order ${o.id} is ${st}.`); break; }
      if (i === n) { lvMsg(`Not filled after ${n} prices – left working @ ${Math.abs(prices[n - 1]).toFixed(2)} (order ${o.id}). Cancel it in Orders if you like.`); break; }
      const nb = oaBody(prices[i]);
      await api('/api/tr/modify', {id: o.id, type: nb.type, price: nb.price, duration: 'day'}, 30000);
    }
  } catch (e) { lvMsg(e.message, true); }
  finally { LV.working = false; $('#oaGo').disabled = false; oaShowOrders(); }
}
$('#oaPrev').onclick = () => { try { const m = $('#oaSmart').value; lvSend(m === 'market' ? oaBody(0, 'market') : oaBody(oaSignedPrice()), true).catch(() => {}); } catch (e) { lvMsg(e.message, true); } };
$('#oaGo').onclick = () => {
  try {
    const desc = LV.strat === 'equity' ? `${LV.eqSide.replace(/_/g, ' ')} ${$('#oaQty').value} ${LV.sym}`
      : `${STRATS[LV.strat].name} ×${$('#oaQty').value}: ` + LV.legs.map(l => `${l.act} ${l.k} ${l.type}`).join(', ');
    const m = $('#oaSmart').value;
    if (m === 'market' && LV.strat !== 'equity' && LV.legs.length > 1 && !confirm('Market orders on multi-leg spreads are often REJECTED by the broker (no protection against wide bid/ask on each leg). A debit/credit limit via SmartPricing is safer.\n\nSend as market anyway?')) return;
    if (!confirm(`Send to the Tradier SANDBOX (paper):\n${desc}\n${m === 'market' ? 'Market order' : `${m === 'off' || m === 'day' ? 'Limit' : 'SmartPricing ' + m + ' from'} ${$('#oaPx').value}`}`)) return;
    oaSmartPlace().catch(() => {});
  } catch (e) { lvMsg(e.message, true); }
};

// ---------- connect dialog
function lvKeyOpen() { $('#lvKeyModal').classList.remove('hidden'); lvStatus().then(s => { $('#lvAcctSel').innerHTML = (s.accounts || []).map(a => `<option ${a === s.account ? 'selected' : ''}>${a}</option>`).join(''); }).catch(() => {}); }
$('#lvKey').onclick = lvKeyOpen;
$('#lvKeyClose').onclick = () => $('#lvKeyModal').classList.add('hidden');
$('#lvKeyGo').onclick = async () => {
  try {
    const r = await api('/api/tr/connect', {token: $('#lvTok').value.trim(), account: $('#lvAcctSel').value, data_token: $('#lvTokRT').value.trim() || undefined}, 30000); $('#lvTokRT').value = '';
    $('#lvTok').value = ''; $('#lvAcctSel').innerHTML = r.accounts.map(a => `<option ${a === r.account ? 'selected' : ''}>${a}</option>`).join('');
    $('#lvKeyModal').classList.add('hidden'); await lvStatus(); await lvLoadAll(); lvTimer();
  } catch (e) { toast(e.message, 5000); }
};
$('#lvDisc').onclick = async () => { await api('/api/tr/disconnect', {}); await lvStatus(); $('#lvKeyModal').classList.add('hidden'); lvMsg('Disconnected.'); };
$('#bLiveTr').onclick = () => lvOpen().catch(e => toast(e.message, 5000));
$('#lvBack').onclick = lvClose;

// ---------------------------------------------------------------- 📥 Dukascopy data download
let dlTimer = null;
// 15 common ICT instruments: [Dukascopy code, label, other names people type]
const DL_SYMS = [
  ['usatechidxusd', 'Nasdaq 100 (NQ)', 'nasdaq nasdaq100 nq us100 nas100 ustec'],
  ['usa500idxusd', 'S&P 500 (ES)', 'sp500 sandp500 spx es us500 spx500'],
  ['usa30idxusd', 'Dow Jones (YM)', 'dow dowjones ym us30 dji'],
  ['ussc2000idxusd', 'Russell 2000 (RTY)', 'russell russell2000 rty us2000'],
  ['deuidxeur', 'DAX 40', 'dax dax40 ger40 de40'],
  ['gbridxgbp', 'FTSE 100', 'ftse ftse100 uk100'],
  ['dollaridxusd', 'US Dollar Index (DXY)', 'dxy dollar dollarindex usdx'],
  ['eurusd', 'EUR/USD', 'eu fiber euro'],
  ['gbpusd', 'GBP/USD', 'gu cable pound'],
  ['usdjpy', 'USD/JPY', 'uj yen'],
  ['audusd', 'AUD/USD', 'au aussie'],
  ['xauusd', 'Gold (XAU/USD)', 'gold xau gc'],
  ['xagusd', 'Silver (XAG/USD)', 'silver xag si'],
  ['lightcmdusd', 'WTI Crude Oil (CL)', 'oil crude wti cl usoil'],
  ['btcusd', 'Bitcoin (BTC/USD)', 'bitcoin btc'],
];
$('#dlSyms').innerHTML = DL_SYMS.map(([c, l]) => `<option value="${c}">${l}</option>`).join('');
function dlResolve(v) {               // "Nasdaq 100", "NQ", "gold" -> Dukascopy code; unknown text is passed through
  const k = (v || '').toLowerCase().replace(/[^a-z0-9]/g, '');
  for (const [c, l, al] of DL_SYMS)
    if (k === c || k === l.toLowerCase().replace(/[^a-z0-9]/g, '') || al.split(' ').includes(k)) return c;
  return k;
}
function dlOpen() {
  const m = $('#dlModal'); m.classList.remove('hidden');
  const inst = (META.csv.match(/^([a-z0-9]+)-m1/i) || [])[1] || 'usa500idxusd';
  if (!$('#dlInst').value) $('#dlInst').value = inst.toLowerCase();
  const nextDay = fmtT(META.last + 86400).slice(0, 10);
  if (!$('#dlFrom').value) $('#dlFrom').value = nextDay;
  if (!$('#dlTo').value) $('#dlTo').value = new Date().toISOString().slice(0, 10);
  if (!$('#dlTarget').value) dlAutoTarget();          // file name follows instrument + price (e.g. …-m1-mid.csv)
  dlPoll();
}
async function dlPoll() {
  const s = await api('/api/data/status').catch(() => null); if (!s) return;
  $('#dlLog').textContent = s.log.join('\n'); $('#dlLog').scrollTop = 1e9;
  $('#dlState').textContent = {idle: '', running: '⏳ downloading…', merging: '⏳ merging…', done: '✅ ' + s.msg, error: '⚠ ' + s.msg, cancelled: 'cancelled'}[s.state] || s.state;
  $('#dlState').style.color = s.state === 'error' ? 'var(--dn)' : s.state === 'done' ? 'var(--up)' : 'var(--mut)';
  $('#dlGo').disabled = s.state === 'running' || s.state === 'merging';
  $('#dlStop').classList.toggle('hidden', !(s.state === 'running'));
  $('#dlLoad').classList.toggle('hidden', s.state !== 'done');
  clearTimeout(dlTimer);
  if (s.state === 'running' || s.state === 'merging') dlTimer = setTimeout(dlPoll, 1000);
  else if (s.state === 'done' && $('#dlAuto').checked && !dlPoll.loaded) { dlPoll.loaded = true; dlLoad(); }
}
async function dlLoad() {
  const r = await api('/api/data/reload', {path: $('#dlTarget').value || ''}, 120000);
  META = await api('/api/meta');
  toast(`Loaded ${r.csv}: ${r.bars.toLocaleString()} bars to ${fmtT(r.last)} ET`, 5000);
  if (S) for (const c of charts) { c.noMore = false; await loadChart(c); }
}
$('#bData').onclick = dlOpen;
function dlAutoTarget() {             // a different instrument/price -> its own file in the same folder
  const inst = $('#dlInst').value = dlResolve($('#dlInst').value), pr = $('#dlPrice').value, cur = META.csv_path || '';
  const m = (META.csv || '').toLowerCase().match(/^([a-z0-9]+)-m1-(bid|ask|mid)/);
  const dir = cur.replace(/[\\/][^\\/]*$/, ''), sep = cur.includes('\\') ? '\\' : '/';
  $('#dlTarget').value = m && m[1] === inst && m[2] === pr ? cur : `${dir}${sep}${inst}-m1-${pr}.csv`;
}
$('#dlInst').addEventListener('change', dlAutoTarget); $('#dlPrice').addEventListener('change', dlAutoTarget);
$('#dlClose').onclick = () => { $('#dlModal').classList.add('hidden'); clearTimeout(dlTimer); };
$('#dlGo').onclick = async () => {
  try {
    if (dlResolve($('#dlInst').value) !== $('#dlInst').value) dlAutoTarget();   // typed a name like "nasdaq 100" without leaving the box
    const r = await api('/api/data/fetch', {instrument: dlResolve($('#dlInst').value), from: $('#dlFrom').value, to: $('#dlTo').value,
      price: $('#dlPrice').value, target: $('#dlTarget').value.trim()});
    $('#dlTarget').value = r.target; dlPoll.loaded = false; dlPoll();
  } catch (e) {}
};
$('#dlStop').onclick = async () => { await api('/api/data/cancel', {}); dlPoll(); };
$('#dlLoad').onclick = dlLoad;

// ---------------------------------------------------------------- results
$('#bFinal').onclick = async () => {
  const closeAll = S && (S.positions.length || S.orders.length) ? confirm('Close open positions and cancel pending orders at the current price before finalizing?') : false;
  playing = false;
  const r = await api('/api/finalize', {close_all: closeAll});
  const st = await api('/api/state'); S = st.state; renderState();
  showResults(r.stats);
};
function tableHtml(rows) {
  return `<table><tr><th>Value</th><th>Trades</th><th>Win %</th><th>Avg R</th><th>Total R</th><th>P&L</th></tr>${rows.map(r =>
    `<tr><td>${r.value}</td><td>${r.trades}</td><td>${(r.win_rate * 100).toFixed(0)}%</td><td class="${r.avg_r > 0 ? 'pos' : r.avg_r < 0 ? 'neg' : ''}">${r.avg_r ?? '—'}</td><td>${r.total_r ?? '—'}</td><td>${money(r.pnl)}</td></tr>`).join('')}</table>`;
}
const FEAT_NAMES = {session: 'Session / killzone', silver_bullet: 'Silver Bullet window', weekday: 'Day of week', hour: 'Hour (ET)', side: 'Direction', type: 'Order type', source: 'Order source',
  tag: 'Setup tag', confluence_count: 'Number of confluences', liquidity_swept: 'Liquidity swept before entry', sweep_before_entry: 'Sweep before entry', po3_aligned: 'PO3 aligned (vs midnight open)',
  vs_midnight_open: 'Entry vs midnight open', pd_range_zone: 'Prev-day range zone', zone_aligned: 'Premium/discount aligned', daily_aligned: 'Prior daily candle aligned', prev_day_candle: 'Prior daily candle',
  h1_trend: '1H trend (EMA50)', h1_aligned: '1H trend aligned', rr_bucket: 'Planned R:R', stop_atr_bucket: 'Stop size (× 5m ATR)', trade_of_day: 'Trade # of the day', after: 'Previous trade result', exit_reason: 'Exit reason'};
function showResults(st) {
  const R = $('#results'); R.classList.remove('hidden');
  if (st.empty) { R.innerHTML = `<h2>Results</h2><p>No closed trades yet.</p><button id="rBack">← Back to replay</button>`; $('#rBack').onclick = () => R.classList.add('hidden'); return; }
  R.innerHTML = `<div style="display:flex;gap:8px;align-items:center"><h2 style="margin:0;flex:1">Backtest results</h2>
     <a href="/api/export/trades.csv" download><button class="on">⬇ Trades CSV</button></a><a href="/api/export/summary.csv" download><button>⬇ Stats CSV</button></a>
     <button id="rBack">← Back to replay</button><button id="rNew">New session</button></div>
    <div class="cards" style="margin-top:12px">${Object.entries(st.summary).map(([k, v]) => `<div class="card"><div class="k">${k}</div><div class="v">${v}</div></div>`).join('')}</div>
    <div class="rgrid"><div class="rbox" style="grid-column:1/-1"><h3>Insights – entry criteria & market context</h3><ul id="insights">${st.insights.map(i => `<li>${i.replace(/\*\*(.+?)\*\*/g, '<b>$1</b>')}</li>`).join('')}</ul></div>
    <div class="rbox"><h3>Equity curve</h3><div id="eqChart" style="height:240px"></div></div>
    <div class="rbox"><h3>R-multiple distribution</h3><canvas id="rHist" style="width:100%;height:240px"></canvas></div>
    ${Object.keys(st.confluences).length ? `<div class="rbox"><h3>Confluence impact (with vs without)</h3><table><tr><th>Confluence</th><th>With: n / win / avg R</th><th>Without: n / win / avg R</th></tr>${Object.entries(st.confluences).map(([k, v]) =>
      `<tr><td>${k}</td><td>${v.with.trades} / ${v.with.win_rate == null ? '—' : (v.with.win_rate * 100).toFixed(0) + '%'} / ${v.with.avg_r ?? '—'}</td><td>${v.without.trades} / ${v.without.win_rate == null ? '—' : (v.without.win_rate * 100).toFixed(0) + '%'} / ${v.without.avg_r ?? '—'}</td></tr>`).join('')}</table></div>` : ''}
    ${Object.entries(st.tables).map(([k, rows]) => `<div class="rbox"><h3>${FEAT_NAMES[k] || k}</h3>${tableHtml(rows)}</div>`).join('')}
    </div>`;
  $('#rBack').onclick = () => R.classList.add('hidden');
  $('#rNew').onclick = async () => { if (!confirm('Archive this session and start a new one?')) return; await api('/api/reset', {}); location.reload(); };
  const cssv = k => getComputedStyle(document.body).getPropertyValue(k).trim();
  const ec = LW.createChart($('#eqChart'), {autoSize: true, layout: {background: {type: 'solid', color: cssv('--panel')}, textColor: cssv('--mut')}, grid: {vertLines: {visible: false}, horzLines: {color: cssv('--line')}}, timeScale: {timeVisible: true}});
  const es = ec.addSeries(LW.AreaSeries, {lineColor: '#2962ff', topColor: '#2962ff55', bottomColor: '#2962ff05'});
  const seen = new Map(); st.equity.forEach(([t, v]) => seen.set(t, v)); es.setData([...seen].sort((a, b) => a[0] - b[0]).map(([t, v]) => ({time: t, value: v}))); ec.timeScale().fitContent();
  const cv = $('#rHist'), g = cv.getContext('2d'); const dpr = devicePixelRatio || 1; cv.width = cv.clientWidth * dpr; cv.height = cv.clientHeight * dpr; g.scale(dpr, dpr);
  const W = cv.clientWidth, Hh = cv.clientHeight, cnt = st.r_hist.counts, ed = st.r_hist.edges, mx = Math.max(1, ...cnt), bw = (W - 30) / cnt.length;
  g.font = '10px sans-serif';
  cnt.forEach((n, i) => { const h = (Hh - 30) * n / mx; g.fillStyle = ed[i] < 0 ? '#ef5350' : '#26a69a'; g.fillRect(20 + i * bw + 1, Hh - 18 - h, bw - 2, h); if (n) { g.fillStyle = ink(); g.fillText(n, 20 + i * bw + bw / 2 - 3, Hh - 22 - h); }
    if (i % 2 === 0) { g.fillStyle = '#888'; g.fillText(ed[i] + 'R', 20 + i * bw, Hh - 4); } });
}

// ---------------------------------------------------------------- start
async function init() {
  META = await api('/api/meta'); DEC = META.dec;
  SYMBOL = /usa?500|spx|sp500|es[_\-]?/i.test(META.csv) ? 'US500' : (META.csv.split(/[-_.]/)[0] || 'Symbol').toUpperCase();
  initToolbarIcons(); syncSess();
  $('#dataInfo').textContent = `${META.csv}: ${META.bars.toLocaleString()} 1-minute bars, ${fmtT(META.first)} → ${fmtT(META.last)} ET`;
  const ds = $('#sDate'); ds.value = fmtT(META.default_start).slice(0, 10) + 'T02:00'; ds.min = fmtT(META.first).replace(' ', 'T'); ds.max = fmtT(META.last).replace(' ', 'T');
  if (META.saved) { const b = $('#sResume'); b.classList.remove('hidden'); b.textContent = `Resume saved session – ${META.saved.csv ? META.saved.csv.split(/[-_.]/)[0].toUpperCase() + ', ' : ''}${fmtT(META.saved.T)}, ${money(META.saved.balance)}, ${META.saved.trades} trades`; }
  $('#sTf').innerHTML = Object.keys(TFMIN).map(t => `<option>${t}</option>`).join('');
  $('#sTf').value = ((ls('charts') || [])[0] || {}).tf || '15m';
  try {
    const fl = (await api('/api/data/files')).files; START_FILES = fl;
    $('#sFile').innerHTML = fl.map((f, i) => `<option value="${i}" ${f.current ? 'selected' : ''}>${f.symbol}${f.price ? ' ' + f.price : ''} · ${f.first ? fmtT(f.first).slice(0, 10) : '?'} → ${f.last ? fmtT(f.last).slice(0, 10) : '?'} · ${f.name}</option>`).join('');
    $('#sFile').onchange = () => { const f = START_FILES[+$('#sFile').value]; if (!f || !f.first) return;
      const ds = $('#sDate'); ds.min = fmtT(f.first).replace(' ', 'T'); ds.max = fmtT(f.last).replace(' ', 'T');
      const v = Date.parse(ds.value + ':00Z') / 1000; if (!(v >= f.first + 45 * 86400 && v <= f.last)) ds.value = fmtT(Math.min(f.last - 86400, f.first + 45 * 86400)).slice(0, 10) + 'T02:00';
      $('#dataInfo').textContent = `${f.name}: ${f.mb} MB, ${fmtT(f.first)} → ${fmtT(f.last)} ET`; };
  } catch (e) {}
  setTheme(THEME, STYLE.bg === THEMES[THEME === 'light' ? 'dark' : 'light'].bg);
  $('#layout').value = ls('layout') || (MOBILE() ? '1' : '2h');
  buildLayout($('#layout').value);
  requestAnimationFrame(drawAll);
}
async function start(body) {
  const r = await api('/api/start', body, 120000);
  META = await api('/api/meta'); DEC = META.dec;                    // the data file may have changed
  SYMBOL = /usa?500|spx|sp500|es[_\-]?/i.test(META.csv) ? 'US500' : (META.csv.split(/[-_.]/)[0] || 'Symbol').toUpperCase();
  $$('.chead .sym').forEach(e => e.textContent = SYMBOL); applyStyle();
  if (!body.resume && $('#sTf').value && charts[0]) { charts[0].tf = $('#sTf').value; const sel = charts[0].cell.querySelector('.tfSel'); if (sel) sel.value = charts[0].tf; saveChartCfg(); }
  S = r.state; T = S.T; drawings = (r.drawings || []).filter(d => !d.insight); UI = Object.assign({hidden: []}, r.ui || {});
  $('#startModal').classList.add('hidden');
  await cmpRefresh(); $$('.chead .sym').forEach(e => e.textContent = SYMBOL);
  for (const c of charts) await loadChart(c);
  renderState(); ticketChanged();
  cmpRestore();
}
$('#sGo').onclick = () => { const v = $('#sDate').value; if (!v) return toast('Pick a start date'); const f = START_FILES[+$('#sFile').value]; start({csv: f ? f.path : undefined, T: Date.parse(v + ':00Z') / 1000, balance: +$('#sBal').value, spread: +$('#sSpread').value, pv: +$('#sPv').value, commission: +$('#sComm').value}); };
$('#sResume').onclick = () => start({resume: true});
init();
</script></body></html>
"""


def find_csv():
    """No --csv given (e.g. a phone IDE). A CSV next to the script wins; otherwise list likely 1-minute files."""
    def csvs(d):
        try:
            return [os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(".csv") and "trade" not in f.lower()]
        except OSError:
            return []
    here = csvs(HERE)
    if len(here) == 1:
        return here[0]
    home = os.path.expanduser("~")
    dirs = [HERE, os.getcwd(), os.path.join(home, "Downloads"), os.path.join(home, "Documents"),
            "/storage/emulated/0/Documents", "/storage/emulated/0/Download", os.path.join(home, "storage", "shared", "Download")]
    found, seen = [], set()
    for d in dirs:
        for p in csvs(d):
            rp = os.path.realpath(p)
            if rp in seen:
                continue
            seen.add(rp)
            name = os.path.basename(p).lower()
            try:
                size = os.path.getsize(p)
            except OSError:
                continue
            if size > 2_000_000 or any(k in name for k in ("m1", "1m", "min", "usa500", "spx")):
                found.append((os.path.getmtime(p), size, p))
    found.sort(reverse=True)                                   # newest first
    found = [p for _, _, p in found[:15]]
    if len(found) == 1:
        return found[0]
    if found:
        print("CSV files found (newest first):")
        for i, p in enumerate(found, 1):
            print(f"  {i}. {os.path.basename(p)}   ({os.path.dirname(p)}, {os.path.getsize(p) / 1e6:.0f} MB)")
        k = input("Which CSV? Enter number (or paste a path): ").strip().strip('"')
        return found[int(k) - 1] if k.isdigit() and 0 < int(k) <= len(found) else k
    return input("Path to 1-minute CSV: ").strip().strip('"')


def main():
    ap = argparse.ArgumentParser(description="FX-Replay style backtest simulator")
    ap.add_argument("--csv", help="path to 1-minute OHLC CSV")
    ap.add_argument("--tz", default="UTC", help="timezone of text timestamps without offset (default UTC; epoch = UTC)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--lan", action="store_true", help="allow phones/tablets on your Wi-Fi to connect")
    a = ap.parse_args()
    tr_load()
    rules_load()
    threading.Thread(target=rules_loop, daemon=True).start()
    path = a.csv or CSV_PATH or find_csv()
    if not os.path.exists(path):
        sys.exit(f"File not found: {path}")
    print("Loading", path, "…")
    t0 = time.time()
    APP["data"], APP["csv"] = Data(load_csv(path, a.tz)), path
    d = APP["data"]
    print(f"{d.n:,} bars  {fmt_t(d.t[0])} → {fmt_t(d.t[-1])} ET  ({time.time() - t0:.1f}s)")
    class Server(ThreadingHTTPServer):
        daemon_threads = True
        def handle_error(self, request, client_address):          # hide harmless disconnect noise
            if isinstance(sys.exc_info()[1], (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)):
                return
            super().handle_error(request, client_address)
    srv = Server(("0.0.0.0" if a.lan else "127.0.0.1", a.port), H)
    url = f"http://localhost:{a.port}"
    if a.lan:
        import socket
        try:
            sk = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); sk.connect(("10.255.255.255", 1)); ip = sk.getsockname()[0]; sk.close()
        except Exception:
            ip = socket.gethostbyname(socket.gethostname())
        print(f"\n  On your phone (same Wi-Fi) open:  http://{ip}:{a.port}\n  If Windows Firewall asks, allow access on Private networks.\n")
    print(f"Simulator running at {url}   (Ctrl+C to stop)")
    if not a.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        if APP["eng"]:
            APP["eng"].save()
        print("\nSession saved to", SESSION_FILE)


if __name__ == "__main__":
    main()
