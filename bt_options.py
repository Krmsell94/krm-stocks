"""Options study on real historical option bars (Alpaca). Read-only; writes OUT/*.json|csv.gz."""
import os, json, math, time, threading, urllib.request, urllib.parse, urllib.error
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
import numpy as np, pandas as pd, yfinance as yf
import engine as E

OUT = os.environ.get("OUT", "research"); os.makedirs(OUT, exist_ok=True)
HDR = {"APCA-API-KEY-ID": os.environ["ALPACA_KEY"], "APCA-API-SECRET-KEY": os.environ["ALPACA_SECRET"]}
START, SPLIT = date(2024, 2, 5), "2025-10-01"      # train < SPLIT <= test
FEE, SLIP, MINVOL = 2.2885, 0.025, 10              # per contract per side; per leg per side
SYMS = E.OPTION_SYMBOLS
PURGE = "2025-08-25"                                # train ends early so no trade crosses the split
buy = lambda p: p + max(.03, SLIP*p)
sell = lambda p: max(0.0, p - max(.03, SLIP*p))
_lock, _next = threading.Lock(), [0.0]
FAIL = [0]

def get(url):
    for a in range(6):
        with _lock:
            w = max(0, _next[0] - time.time()); _next[0] = max(time.time(), _next[0]) + 0.33
        time.sleep(w)
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HDR), timeout=40) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code in (400, 403, 404, 422):
                if FAIL[0] < 5: print("HTTP", e.code, e.read()[:200])
                FAIL[0] += 1; return {}
            time.sleep(3 * (a + 1))
        except Exception:
            time.sleep(3 * (a + 1))
    FAIL[0] += 1
    return {}

def steps(p):
    return [0.5] if p < 40 else [1.0] if p < 110 else [2.5, 1.0] if p < 220 else [5.0, 2.5] if p < 600 else [10.0, 5.0]

def grid(lo, hi):
    s = set()
    for st in steps((lo + hi) / 2):
        k = math.ceil(lo * .93 / st) * st
        while k <= hi * 1.07:
            s.add(round(k, 2)); k += st
    return sorted(s)

def occ(sym, exp, side, k):
    return f"{sym}{exp:%y%m%d}{side.upper()}{int(round(k*1000)):08d}"

def bars(sym, exp, ks, a, b):
    names = {occ(sym, exp, s, k): (s, k) for k in ks for s in "cp"}
    keys, res = list(names), {}
    for i in range(0, len(keys), 100):
        tok = None
        while True:
            q = {"symbols": ",".join(keys[i:i+100]), "timeframe": "1Day", "start": str(a), "end": str(b), "limit": 10000}
            if tok: q["page_token"] = tok
            d = get("https://data.alpaca.markets/v1beta1/options/bars?" + urllib.parse.urlencode(q))
            for o, L in (d.get("bars") or {}).items():
                m = res.setdefault(names[o], {})
                for x in L: m[x["t"][:10]] = (x["h"], x["c"], x["vw"], x["v"])
            tok = d.get("next_page_token")
            if not tok: break
    return res

def iv_of(px, S, K, T, call):
    lo, hi = .03, 4.0
    if px <= E.bs_price(S, K, T, lo, call) or px >= E.bs_price(S, K, T, hi, call): return None
    for _ in range(40):
        m = (lo + hi) / 2
        if E.bs_price(S, K, T, m, call) > px: hi = m
        else: lo = m
    return (lo + hi) / 2

EXITS = {"hold": (None, None), "tp25": (25, None), "tp50_sl50": (50, 50), "tp100_sl50": (100, 50), "tp50": (50, None)}

def run_sym(sym):
    h = yf.Ticker(sym).history(period="10y", auto_adjust=False, actions=True).dropna(subset=["Close"])
    h.index = pd.to_datetime([d.date() for d in h.index])
    sp = h["Stock Splits"].replace(0, 1.0).values
    fac = np.append(np.cumprod(sp[::-1])[::-1][1:], 1.0)           # splits strictly after each day
    raw = h["Close"].values * fac
    days = [d.date() for d in h.index]; pos = {str(d): i for i, d in enumerate(days)}
    splitdays = [days[i] for i in range(len(days)) if sp[i] != 1.0]
    setup, base = {}, []
    c = h["Close"].values; op = h["Open"].values
    for t in range(260, len(h) - 1):
        st = E.tech_state(h.iloc[t-259:t+1]); s = E._setup_raw(st) if st and st["rsi"] is not None else None
        setup[t] = (s[0], s[1]) if s else None
        fw = [(c[t+n]/op[t+1]-1)*100 if t+n < len(c) else None for n in (1, 3, 5, 10, 20)]
        base.append((sym, str(days[t]), s[1] if s else "", s[0] if s else "", c[t] > np.mean(c[t-199:t+1]), *fw))
    trades = []
    i0 = next(i for i, d in enumerate(days) if d >= START)
    exps, d = [], START
    while d.weekday() != 4: d += timedelta(1)
    while d <= days[-1]:
        exps.append(d); d += timedelta(7)
    B = {}
    def load(x):
        a = max(START, x - timedelta(38))
        if any(a <= s <= x for s in splitdays): return
        idx = [i for i, dd in enumerate(days) if a <= dd <= x]
        if idx: B[x] = bars(sym, x, grid(min(raw[i] for i in idx), max(raw[i] for i in idx)), a, x)
    with ThreadPoolExecutor(6) as ex: list(ex.map(load, exps))
    for t in range(max(i0, 260), len(days) - 1):
        S, ent = raw[t], str(days[t+1]); s = setup.get(t)
        sd3 = E.tue_fri_sigma(h.iloc[max(0, t-755):t+1]) if t % 5 == 0 or t == max(i0, 260) else sd3
        for bucket, lo, hi in (("2-5", 2, 6), ("10-17", 10, 17), ("25-35", 25, 35)):
            xs = [x for x in exps if lo <= (x - days[t+1]).days <= hi and x in B and str(x) in pos]
            if not xs: continue
            x = xs[0]; b = B[x]; te = pos[str(x)]; path = [str(days[i]) for i in range(t+1, te+1)]
            Sx = raw[te]; intr = lambda sd, k: max(0.0, Sx-k) if sd == "c" else max(0.0, k-Sx)
            for sd in "cp":
                sg = 1 if sd == "c" else -1; other = "p" if sd == "c" else "c"
                ok = lambda ss: [k for (z, k), m in b.items() if z == ss and ent in m and m[ent][3] >= MINVOL]
                L = ok(sd)
                near = [k for k in L if abs(k/S-1) <= .02]
                tag = (sym, str(days[t]), sd, s[1] if s and s[0] == sd else "", bucket)
                if near:
                    k = min(near, key=lambda q: abs(q-S)); m = b[(sd, k)]; p0 = buy(m[ent][2])
                    if p0 >= .10:
                        risk = p0*100 + FEE
                        d0 = str(days[t]); iv = iv_of(m[d0][1], S, k, max((x-days[t]).days, 1)/365, sd == "c") if d0 in m else None
                        ratio = round(sd3/(iv*100*math.sqrt(3/252)), 2) if iv and sd3 else None
                        net = lambda px, fee=True: ((px*100 - (FEE if fee else 0)) - risk)/risk*100
                        r = {}
                        for nm, (tp, sl) in EXITS.items():
                            res = None
                            for q in path[1:-1]:
                                if q not in m: continue
                                if tp and net(sell(m[q][0]/1.05)) >= tp: res = tp; break
                                if sl and net(sell(m[q][1])) <= -sl: res = net(sell(m[q][1])); break
                            if res is None:
                                f = intr(sd, k); res = net(sell(f), f > 0)
                            r[nm] = round(res, 1)
                        trades.append((*tag, "long", ratio, round(risk, 1), r))
                    sh = [q for q in L if .03 <= sg*(q/S-1) <= .07]
                    if sh:
                        k2 = min(sh, key=lambda q: abs(abs(q/S-1)-.05)); m2 = b[(sd, k2)]
                        db = buy(m[ent][2]) - sell(m2[ent][2]); wd = abs(k2-k)
                        if .10 <= db < wd:
                            risk = db*100 + 2*FEE; r = {}
                            for nm, (tp, sl) in EXITS.items():
                                res = None
                                val = lambda q, z: (min(wd, max(0, sell(m[q][z]) - buy(m2[q][z])))*100 - 2*FEE - risk)/risk*100
                                both = [q for q in path[1:-1] if q in m and q in m2 and min(m[q][3], m2[q][3]) >= MINVOL]
                                for q, nx in zip(both, both[1:]):
                                    n = val(q, 1)
                                    if (tp and n >= tp) or (sl and n <= -sl): res = val(nx, 2); break
                                if res is None:
                                    v = min(wd, max(0, intr(sd, k)-intr(sd, k2))); res = (v*100 - (2*FEE if v else 0) - risk)/risk*100
                                r[nm] = round(res, 1)
                            trades.append((*tag, "debit", None, round(risk, 1), r))
                P = ok(other)                                       # bullish -> sell puts below; bearish -> sell calls above
                a1 = [q for q in P if .015 <= -sg*(q/S-1) <= .04]
                if a1:
                    k1 = min(a1, key=lambda q: abs(abs(q/S-1)-.025))
                    a2 = [q for q in P if .02 <= -sg*(q-k1)/S <= .055]
                    if a2:
                        k2 = min(a2, key=lambda q: abs(abs(q-k1)/S-.03)); m1, m2 = b[(other, k1)], b[(other, k2)]; wd = abs(k1-k2)
                        cr = sell(m1[ent][2]) - buy(m2[ent][2])
                        if .05 <= cr <= .5*wd:
                            risk = (wd-cr)*100 + 2*FEE; r = {}
                            for nm, take in (("hold", None), ("half", .5)):
                                res = None
                                deb = lambda q, z: min(wd, max(0, buy(m1[q][z]) - sell(m2[q][z])))
                                both = [q for q in path[1:-1] if q in m1 and q in m2 and min(m1[q][3], m2[q][3]) >= MINVOL]
                                for q, nx in zip(both, both[1:]):
                                    if take is not None and deb(q, 1) <= cr*(1-take): res = ((cr-deb(nx, 2))*100 - 4*FEE)/risk*100; break
                                if res is None:
                                    v = min(wd, max(0, intr(other, k1)-intr(other, k2))); res = ((cr-v)*100 - (4 if v else 2)*FEE)/risk*100
                                r[nm] = round(res, 1)
                            trades.append((*tag, "credit", None, round(risk, 1), r))
    print(sym, len(trades), "trades", len(base), "base days", "fails", FAIL[0], flush=True)
    return trades, base

rng = np.random.default_rng(7)
def summ(df, col):
    v = df[col].values; o = {"n": len(v)}
    if not len(v): return o
    wk = pd.to_datetime(df.day).dt.strftime("%Y-%m").values
    g = pd.DataFrame({"w": wk, "v": v}).groupby("w").v.agg(["sum", "count"]).values
    ix = rng.integers(0, len(g), (1000, len(g))); bs = g[ix, 0].sum(1)/g[ix, 1].sum(1)
    o.update(mean=round(v.mean(), 2), med=round(float(np.median(v)), 1), win=round((v > 0).mean()*100, 1), weeks=len(g),
             lo=round(np.percentile(bs, 2.5), 2), hi=round(np.percentile(bs, 97.5), 2))
    return o

T, BASE = [], []
for s in SYMS:
    try:
        a, b = run_sym(s); T += a; BASE += b
    except Exception as e:
        print("ERR", s, repr(e)[:200], flush=True)
bd = pd.DataFrame(BASE, columns=["sym", "day", "setup", "side", "up200", "d1", "d3", "d5", "d10", "d20"])
bd.to_csv(f"{OUT}/opt_underlying.csv.gz", index=False)
rows = []
for (sym, day, sd, st, bk, kind, ratio, risk, r) in T:
    for ex, v in r.items(): rows.append((sym, day, sd, st, bk, kind, ratio, risk, ex, v))
D = pd.DataFrame(rows, columns=["sym", "day", "side", "setup", "dte", "kind", "ratio", "risk", "exit", "net"])
D.to_csv(f"{OUT}/opt_trades.csv.gz", index=False)
res = []
for (kind, bk, ex, sd), g in D.groupby(["kind", "dte", "exit", "side"]):
    groups = [("ALL", g)] + [(n, x) for n, x in g[g.setup != ""].groupby("setup")]
    if kind == "long": groups += [("ratio>=1", g[g.ratio >= 1]), ("ratio<1", g[g.ratio < 1])]
    for n, x in groups:
        res.append(dict(kind=kind, dte=bk, exit=ex, side=sd, group=n, train=summ(x[x.day < PURGE], "net"), test=summ(x[x.day >= SPLIT], "net")))
und = []
mm = bd[bd.day < "2023-01-01"].groupby("sym")[["d3", "d5", "d10", "d20"]].mean(); m = bd[["sym"]].join(mm, on="sym")
for n, x in bd[bd.setup != ""].groupby("setup"):
    for c in ("d3", "d5", "d10", "d20"):
        y = pd.DataFrame({"day": x.day, "e": x[c]-m.loc[x.index, c]}).dropna()
        und.append(dict(setup=n, h=c, train=summ(y[y.day < "2023-01-01"], "e"), test=summ(y[y.day >= "2023-01-01"], "e")))
json.dump({"configs": len(res), "fails": FAIL[0], "res": res, "underlying_excess": und}, open(f"{OUT}/opt_summary.json", "w"), ensure_ascii=False)
print("DONE configs", len(res), "rows", len(D), "fails", FAIL[0])
