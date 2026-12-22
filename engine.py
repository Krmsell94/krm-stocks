"""
KRM Stocks — محرّك السوق
========================
النصف العام من الحارس: سوق العقود وحده. لا يقرأ محفظة أحد ولا يرسل
إشعاراً، فلا يحتاج مفتاح Firebase، فلا سرّ فيه يُحمى.

ولهذا نُقل إلى المستودع العام: دقائق GitHub هناك مجانية بلا حدّ،
فيستطيع أن يبقى حيّاً طوال الجلسة ويحدّث نفسه كل عشر دقائق — بدل أن
ينتظر جدولةً مجانية أسقطت خمس عشرة فتحة من خمس عشرة يوم الاثنين.

يكتب نتائجه ملفّاتِ JSON في مجلّد data، ويدفعها سير العمل إلى فرع
البيانات، فيقرأها الموقع مباشرة. وما يخصّ عبدالكريم وحده — مراكزه
وتنبيهاته — باقٍ في المستودع الخاص كما هو.
"""

import json
import math
import os
from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

import urllib.error
import urllib.request

import numpy as np
import pandas as pd
import yfinance as yf

OUT_DIR = os.environ.get("OUT_DIR", "data")

# ── مصدر أسعار العقود ──
# ياهو تعطي سعر السهم طازجاً وسعر العقد متأخّراً ١٥–٢٢ دقيقة. قياس
# ٩ ديسمبر على عقدين في نفس الدقيقة مقابل IBKR الرسمي:
#   ياهو   : +14.5% و +16.0%
#   ألباكا : +0.9% و +1.9%
# والتأخّر ليس انحيازاً ثابتاً بل خطأ في اتجاه آخر حركة — ولأن
# المحرّك يُطلق إشارته بعد حركة طازجة، يكون الخطأ ضدّ المشتري دائماً.
# فأسعار العقود من ألباكا وحدها. وياهو تبقى لما هي دقيقة فيه: سعر
# السهم وتاريخه، وعليه يقوم كشف السِتَب.
ALPACA_KEY = os.environ.get("ALPACA_KEY", "")
ALPACA_SECRET = os.environ.get("ALPACA_SECRET", "")
ALPACA_FEED = os.environ.get("ALPACA_FEED", "indicative")
ALPACA_BASE = "https://data.alpaca.markets/v1beta1/options/snapshots/"


class _Chain:
    """سلسلة بشكل سلسلة yfinance: calls و puts كجدولين."""

    def __init__(self, calls, puts):
        self.calls, self.puts = calls, puts


_CHAIN_COLS = ["strike", "bid", "ask", "lastPrice",
               "lastTradeDate", "impliedVolatility", "openInterest"]


def _occ_parse(occ, root):
    """TSLA261211P00352500 ← (تاريخ, جهة, سترايك)."""
    tail = occ[len(root):]
    if len(tail) < 15:
        return None
    try:
        exp = f"20{tail[0:2]}-{tail[2:4]}-{tail[4:6]}"
        side = tail[6].lower()
        strike = int(tail[7:15]) / 1000.0
    except (ValueError, IndexError):
        return None
    if side not in ("c", "p"):
        return None
    return exp, side, strike


def _alpaca_chain(sym, exp):
    """سلسلة ألباكا الحيّة لانتهاء واحد، بأعمدة ياهو نفسها.

    تُعيد None عند أي إخفاق — ولا تسقط إلى ياهو. سعرٌ غائب أأمن من
    سعرٍ كاذب: الكذب الصامت هو العطل الذي كُتب هذا من أجله.
    """
    if not (ALPACA_KEY and ALPACA_SECRET):
        return None
    url = (f"{ALPACA_BASE}{sym}?feed={ALPACA_FEED}&limit=1000"
           f"&expiration_date={exp}")
    hdr = {"APCA-API-KEY-ID": ALPACA_KEY,
           "APCA-API-SECRET-KEY": ALPACA_SECRET,
           "User-Agent": "krm-engine"}
    snaps = {}
    for _ in range(6):
        try:
            req = urllib.request.Request(url, headers=hdr)
            with urllib.request.urlopen(req, timeout=20) as r:
                body = json.loads(r.read().decode())
        except Exception as e:
            print(f"  !! ألباكا {sym} {exp}: {str(e)[:120]}")
            return None
        snaps.update(body.get("snapshots") or {})
        tok = body.get("next_page_token")
        if not tok:
            break
        url = (f"{ALPACA_BASE}{sym}?feed={ALPACA_FEED}&limit=1000"
               f"&expiration_date={exp}&page_token={tok}")

    rows = {"c": [], "p": []}
    for occ, s in snaps.items():
        got = _occ_parse(occ, sym)
        if not got:
            continue
        _, side, strike = got
        q = s.get("latestQuote") or {}
        t = s.get("latestTrade") or {}
        bid, ask = q.get("bp"), q.get("ap")
        if bid is None and ask is None:
            continue
        rows[side].append({
            "strike": strike,
            "bid": bid,
            "ask": ask,
            "lastPrice": t.get("p"),
            "lastTradeDate": t.get("t"),
            "impliedVolatility": s.get("impliedVolatility"),
            "openInterest": 0,          # ليست في اللقطة، ولا يُفلتر عليها
        })
    if not rows["c"] and not rows["p"]:
        return None

    def _df(lst):
        if not lst:
            return pd.DataFrame(columns=_CHAIN_COLS)
        return pd.DataFrame(lst).sort_values("strike").reset_index(drop=True)

    return _Chain(_df(rows["c"]), _df(rows["p"]))

# قائمة الأوبشن — مستقلّة عن أسهم الفرز تماماً، وهي قائمة عبدالكريم
# نفسها في OpenMarket. أسهم كبرى عقودها عميقة، لا علاقة لها بفرز
# الدولار إلى التسعة.
OPTION_SYMBOLS = [
    "QQQ", "META", "TSLA", "NVDA", "ORCL", "CRM", "CRWD", "ABBV", "JNJ",
    "FSLR", "AAPL", "INTU", "MSFT", "LLY", "GOOG", "SCCO", "DIS", "PANW",
    "AMD", "ARM", "SBUX", "MSTR", "NKE", "UBER", "BBY", "LEN", "AVGO",
]


# ── هل السوق مفتوح فعلاً؟ ──
# قبل الفتح يسحب صانعو السوق أوامرهم، فتتّسع الفجوة بين العرض
# والطلب بلا معنى: سبريد TSLA يقفز من 1.5% إلى 6%، وآخر تنفيذ
# يصير عمره ستّ عشرة ساعة. سعرٌ معروض ولا أحد عنده ليس سعراً،
# والتسجيل عنده يلوّث القياس ويغري بدخولٍ لا يُنفَّذ.
#
# والتوقيت بمنطقة نيويورك لا بإزاحة ثابتة، لأن الفتح ينتقل بين
# 14:30 و13:30 بتوقيت UTC مع التوقيت الصيفي.
_NY = ZoneInfo("America/New_York")


def _easter(y):
    a, b, c = y % 19, y // 100, y % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    n = h + l - 7 * m + 114
    return date(y, n // 31, (n % 31) + 1)


def _nth_dow(y, mo, dow, n):
    d = date(y, mo, 1)
    d += timedelta(days=(dow - d.weekday()) % 7)
    return d + timedelta(weeks=n - 1)


def _last_dow(y, mo, dow):
    d = date(y, mo + 1, 1) - timedelta(days=1) if mo < 12 else date(y, 12, 31)
    return d - timedelta(days=(d.weekday() - dow) % 7)


def _observed(d):
    """السبت يُرحَّل للجمعة قبله، والأحد للاثنين بعده."""
    if d.weekday() == 5:
        return d - timedelta(days=1)
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d


def _holidays(y):
    out = {_nth_dow(y, 1, 0, 3), _nth_dow(y, 2, 0, 3), _last_dow(y, 5, 0),
           _nth_dow(y, 9, 0, 1), _nth_dow(y, 11, 3, 4),
           _easter(y) - timedelta(days=2)}
    # رأس السنة إن وقع سبتاً لا يُرحَّل إلى ٣١ ديسمبر — السوق يعمل
    ny = date(y, 1, 1)
    out.add(ny if ny.weekday() != 5 else ny)
    for d in (date(y, 6, 19), date(y, 7, 4), date(y, 12, 25)):
        out.add(_observed(d))
    return {d for d in out if d.weekday() < 5}


def _half_days(y):
    out = {_nth_dow(y, 11, 3, 4) + timedelta(days=1)}        # جمعة الشكر
    for d in (date(y, 7, 3), date(y, 12, 24)):
        if d.weekday() < 5:
            out.add(d)
    return out


def market_open(when=None):
    """هل بورصة نيويورك مفتوحة في هذه اللحظة؟"""
    t = (when or datetime.now(timezone.utc)).astimezone(_NY)
    d = t.date()
    if d.weekday() > 4 or d in _holidays(d.year):
        return False
    close = time(13, 0) if d in _half_days(d.year) else time(16, 0)
    return time(9, 30) <= t.time() < close


def _stamp_in_session(s):
    """هل هذا الطابع (…UTC) واقعٌ داخل جلسة تداول؟"""
    try:
        m = str(s).split(" UTC")[0]
        return market_open(datetime.strptime(m, "%Y-%m-%d %H:%M")
                           .replace(tzinfo=timezone.utc))
    except Exception:
        return False


def _save(name, payload):
    """يحفظ وثيقة واحدة ملفَّ JSON باسمها — بديل الكتابة في Firestore."""
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"{name}.json")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
    os.replace(tmp, path)


def _mid(bid, ask):
    try:
        b, a = float(bid), float(ask)
    except (TypeError, ValueError):
        return None
    if not (np.isfinite(b) and np.isfinite(a)) or a <= 0:
        return None
    return (b + a) / 2 if b > 0 else a


def _spread_pct(bid, ask):
    try:
        b, a = float(bid), float(ask)
    except (TypeError, ValueError):
        return None
    if not (np.isfinite(b) and np.isfinite(a)) or a <= 0 or b <= 0:
        return None
    # وقت الإغلاق يصير العرض أعلى من الطلب أحياناً، فيخرج سبريد
    # سالب. رقمٌ بلا معنى، وعرضه أسوأ من عدمه.
    if a <= b:
        return None
    m = (a + b) / 2
    return round((a - b) / m * 100, 1) if m > 0 else None


def _atm(df, spot):
    if df is None or df.empty or "strike" not in df:
        return None
    d = df.copy()
    d["dist"] = (d["strike"] - spot).abs()
    return d.sort_values("dist").iloc[0]


def _earn_days(t):
    try:
        df = t.get_earnings_dates(limit=8)
    except Exception:
        return None
    if df is None or len(df) == 0:
        return None
    now = pd.Timestamp.now(tz="UTC")
    try:
        idx = df.index.tz_convert("UTC")
    except Exception:
        try:
            idx = df.index.tz_localize("UTC")
        except Exception:
            return None
    nxt = [d for d in idx if d > now]
    return int((min(nxt) - now).days) if nxt else None


CHAIN_BAND = 0.16        # السترايكات ضمن ±16% من السعر، وما بعدها حلمٌ لا صفقة


def _chain_rows(ch, spot, exp, dte):
    """صفوف السلسلة المفيدة: حول السعر، ولها سعر حقيقي."""
    rows = []
    for side, df in (("c", ch.calls), ("p", ch.puts)):
        if df is None or df.empty or "strike" not in df:
            continue
        for _, r in df.iterrows():
            try:
                k = float(r["strike"])
            except (TypeError, ValueError):
                continue
            if spot <= 0 or abs(k - spot) / spot > CHAIN_BAND:
                continue
            m = _mid(r.get("bid"), r.get("ask"))
            if m is None or m <= 0.01:
                continue
            try:
                iv = float(r.get("impliedVolatility"))
                iv = round(iv * 100, 1) if np.isfinite(iv) else None
            except (TypeError, ValueError):
                iv = None
            try:
                oi = int(r.get("openInterest") or 0)
            except (TypeError, ValueError):
                oi = 0
            # العرض والطلب وآخر تنفيذ، كلٌّ على حدة. المنتصف سعرٌ لا
            # يُنفَّذ عنده أحد: تشتري بالعرض وتبيع بالطلب، فقياس
            # الربح بالمنتصف يجمّل الطرفين معاً. وآخر تنفيذ صادق
            # حين يكون طازجاً، وكاذب على عقدٍ نائم — ولذلك يُحفظ
            # عمره معه لا وحده.
            for row in _chain_rows_one(r, side, exp, dte):
                row["k"] = round(k, 2)
                row["iv"], row["oi"] = iv, oi
                rows.append(row)
    return rows


def _one_option(sym):
    """صورة عقد واحد عند السعر لأقرب انتهاء معقول."""
    t = yf.Ticker(sym)
    try:
        h = t.history(period="2y", interval="1d", auto_adjust=True)
        spot = float(h["Close"].dropna().iloc[-1])
    except Exception:
        return None
    try:
        exps = list(t.options or [])
    except Exception:
        return None
    if not exps:
        return None

    # العقد الذي ينتهي غداً سعره كله وقتٌ ضائع، فنتخطّاه
    # الجمعة أولاً: بعض الرموز لها انتهاءات اثنين وأربعاء، وأسلوبك
    # أسبوعي ينتهي الجمعة، فلا معنى لأن نرشّح لك عقد يوم الاثنين.
    today = datetime.now(timezone.utc).date()
    cands = []
    for e in exps:
        try:
            d = datetime.strptime(e, "%Y-%m-%d").date()
        except ValueError:
            continue
        n = (d - today).days
        if n >= 2:
            # حين تقع الجمعة عطلةً (الكريسماس، رأس السنة) تُرحَّل
            # عقودها إلى الخميس الذي قبلها. اشتراط الجمعة وحدها كان
            # يتخطّى ذلك الخميس ويقفز إلى الجمعة التالية — ففي ١٨
            # ديسمبر ٢٠٢٦ قفز من ٦ أيام إلى ٢١، وضاعف الكلفة معه.
            nx = d + timedelta(days=1)
            wk = d.weekday() == 4 or (
                 d.weekday() == 3 and nx in _holidays(nx.year))
            cands.append((e, n, wk))
    if not cands:
        return None
    fri = [c for c in cands if c[2]]
    exp, dte = (fri[0][0], fri[0][1]) if fri else (cands[0][0], cands[0][1])

    ch = _alpaca_chain(sym, exp)
    if ch is None:
        return None
    c, p = _atm(ch.calls, spot), _atm(ch.puts, spot)
    if c is None or p is None:
        return None

    # السلسلة كاملة حول السعر، لانتهاءين: بها يحسب الموقع أي عقد
    # تختاره لحظياً — نقطة تعادله واحتماله — بلا طلب جديد ولا انتظار.
    chain = _chain_rows(ch, spot, exp, dte)
    for e2 in exps:
        if e2 <= exp:
            continue
        try:
            d2 = (datetime.strptime(e2, "%Y-%m-%d").date() - today).days
        except ValueError:
            break
        ch2 = _alpaca_chain(sym, e2)
        if ch2 is None:
            break
        chain += _chain_rows(ch2, spot, e2, d2)
        break

    rec = {
        "sym": sym, "spot": round(spot, 2), "exp": exp, "dte": dte,
        "strike": float(c["strike"]), "spread": _spread_pct(c.get("bid"), c.get("ask")),
    }
    try:
        rec["oi"] = int(c.get("openInterest") or 0)
    except (TypeError, ValueError):
        rec["oi"] = 0
    try:
        iv = float(c.get("impliedVolatility"))
        rec["iv"] = round(iv * 100, 1) if np.isfinite(iv) else None
    except (TypeError, ValueError):
        rec["iv"] = None

    cm, pm = _mid(c.get("bid"), c.get("ask")), _mid(p.get("bid"), p.get("ask"))
    if cm is not None and pm is not None and spot > 0:
        rec["straddle"] = round(cm + pm, 2)
        rec["move"] = round((cm + pm) / spot * 100, 1)

    try:
        r = np.log(h["Close"].dropna()).diff().dropna()
        if len(r) >= 15:
            rec["hv"] = round(float(r.std() * np.sqrt(252) * 100), 1)
    except Exception:
        pass

    # الكلفة: حركة السهم الفعلية ثلاثاء→جمعة مقابل ما يسعّره السوق
    # لثلاثة أيام. تُحسب كل تشغيلة، فالقائمة تتبع التسعير ولا تجمد.
    try:
        sd3 = tue_fri_sigma(h)
        if sd3 and rec.get("iv"):
            imp3 = rec["iv"] * math.sqrt(3 / 252)
            if imp3 > 0:
                rec["sd3"]   = round(sd3, 2)
                rec["imp3"]  = round(imp3, 2)
                rec["ratio"] = round(sd3 / imp3, 2)
    except Exception:
        pass

    try:
        rec["_tech"] = tech_state(h)
    except Exception:
        rec["_tech"] = None

    # مدى اليوم: يحتاجه السجل ليقيس أعلى ما بلغه السهم في الأيام
    # التالية لظهور الفرصة — وهناك يكون اليوم كلّه بعدها، فالقمة
    # اليومية قياس تامّ لا عيّنة.
    try:
        last = h.dropna(subset=["Close"]).iloc[-1]
        rec["hi"] = round(float(last["High"]), 2)
        rec["lo"] = round(float(last["Low"]), 2)
    except Exception:
        pass

    rec["earn"] = _earn_days(t)
    rec["_chain"] = chain
    return rec


# ════════════════════════════════════════════════════════
#  «عقود اليوم» — ربط السهم بالعقد مع السبب
#  ────────────────────────────────────────────────────
#  ثلاث طبقات، ومرتبة ثقتها مختلفة، ومكتوبٌ ذلك في الواجهة:
#   ① الكلفة — نسبة الحركة الفعلية إلى المسعّرة. تُحسب كل تشغيلة،
#      فالقائمة تتغيّر مع تغيّر التسعير ولا تصدأ.
#   ② قواعد الخروج — مقيسة على 4077 ملاحظة: الهدف عند اللمس لا
#      الإغلاق، والخروج الخميس إن كان سالباً.
#   ③ السبب الفني — غير مُثبت بعد. نقطة بداية لفحصك على الشارت،
#      وكل اقتراح يُسجَّل ليُحاسَب لاحقاً.
# ════════════════════════════════════════════════════════
import bisect as _bisect
import math as _math

RATIO_MIN  = 1.00      # تحتها الثمن ضدّك
MAX_PICKS  = 8
TARGET_PCT = 3.0       # الهدف المقيس: يُؤخذ عند اللمس
MAX_STRIKE_DIST = 0.03  # أبعد سترايك مقبول عن السعر: ±3%
MAX_COST   = 1500      # دولار للعقد الواحد: فوقه يُعلَّم ولا يُحذف


def _norm_cdf(x):
    return 0.5 * (1 + _math.erf(x / _math.sqrt(2)))


def bs_price(S, K, T, sigma, call=True):
    """سعر بلاك-شولز بفائدة صفر — لتقدير قيمة العقد عند الوقف."""
    if S <= 0 or K <= 0 or T <= 0 or sigma <= 0:
        return max(0.0, (S - K) if call else (K - S))
    d1 = (_math.log(S / K) + 0.5 * sigma * sigma * T) / (sigma * _math.sqrt(T))
    d2 = d1 - sigma * _math.sqrt(T)
    if call:
        return S * _norm_cdf(d1) - K * _norm_cdf(d2)
    return K * _norm_cdf(-d2) - S * _norm_cdf(-d1)


def _rsi(close, n=14):
    d = np.diff(close)
    if len(d) < n + 1:
        return None
    up = np.where(d > 0, d, 0.0)
    dn = np.where(d < 0, -d, 0.0)
    au, ad = up[:n].mean(), dn[:n].mean()
    for i in range(n, len(d)):
        au = (au * (n - 1) + up[i]) / n
        ad = (ad * (n - 1) + dn[i]) / n
    if ad == 0:
        return 100.0
    return float(100 - 100 / (1 + au / ad))


def tue_fri_sigma(h):
    """انحراف عوائد الثلاثاء→الجمعة الفعلية، بالنسبة المئوية."""
    idx, rets = h.index, []
    for i in range(len(h) - 1):
        if idx[i].weekday() != 1:
            continue
        j = None
        for k in range(i + 1, min(i + 5, len(h))):
            if idx[k].weekday() == 4:
                j = k
                break
            if idx[k].weekday() < idx[i].weekday():
                break
        if j is None:
            continue
        c0, c1 = float(h["Close"].iloc[i]), float(h["Close"].iloc[j])
        if c0 > 0 and np.isfinite(c0) and np.isfinite(c1):
            rets.append((c1 - c0) / c0 * 100)
    if len(rets) < 30:
        return None
    return float(np.std(rets, ddof=1))


def tech_state(h):
    """حالة السهم على الشارت — أرقام تُقال كما هي، لا تفسير."""
    c = h["Close"].dropna().values
    if len(c) < 60:
        return None
    hi = h["High"].dropna().values
    lo = h["Low"].dropna().values
    st = {
        "close": float(c[-1]), "prev": float(c[-2]),
        "ma20": float(np.mean(c[-20:])), "ma50": float(np.mean(c[-50:])),
        "rsi": _rsi(c[-120:] if len(c) > 120 else c),
        "hi20": float(np.max(hi[-20:])), "lo20": float(np.min(lo[-20:])),
        "hi5":  float(np.max(hi[-6:-1])), "lo5": float(np.min(lo[-6:-1])),
        "lo3":  float(np.min(lo[-3:])),   "hi3": float(np.max(hi[-3:])),
    }
    st["mom3"] = (st["close"] - float(c[-4])) / float(c[-4]) * 100 if len(c) > 4 else 0.0
    return st


# ستب موقوف مؤقتاً. قياس ٣٠ نوفمبر – ٩ ديسمبر على ثمانية أيام
# مستقلّة و٢٤ رمزاً: «استمرار صاعد» بلغ هدفه مرّتين من ثمانية عشر
# (١١٪)، مقابل ٣٨٪ لـ«استمرار هابط». العيّنة صغيرة وكلها في سوق
# هابط، فقد لا يصمد الحكم في سوقٍ آخر — ولذلك هو إيقاف لا حذف:
# احذف الاسم من المجموعة ليعود كما كان.
PAUSED_SETUPS = {"استمرار صاعد"}


def setup_of(st):
    """هل في السهم وضعٌ يستحق النظر؟ (اتجاه، اسم، سبب)

    غلافٌ يطبّق الإيقاف على كل نداء، فلا يعتمد الأمر على أن يتذكّر
    كلُّ موضعٍ استدعاءٍ أن يفحص القائمة.
    """
    s = _setup_raw(st)
    if s and s[1] in PAUSED_SETUPS:
        return None
    return s


def _setup_raw(st):
    if not st or st["rsi"] is None:
        return None
    c, r = st["close"], st["rsi"]
    up_trend = c > st["ma20"] and c > st["ma50"]
    dn_trend = c < st["ma20"] and c < st["ma50"]
    if up_trend and 50 <= r <= 72 and c >= st["hi5"] * 0.995:
        return ("c", "استمرار صاعد",
                f"فوق متوسط ٢٠ ({st['ma20']:.2f}) ومتوسط ٥٠، وRSI {r:.0f}، "
                f"وأغلق عند قمة آخر خمسة أيام ({st['hi5']:.2f}). حركة ٣ أيام {st['mom3']:+.1f}%.")
    if r <= 35 and c <= st["lo20"] * 1.03 and c > st["prev"]:
        return ("c", "ارتداد من قاع",
                f"RSI {r:.0f} وقريب من قاع عشرين يوماً ({st['lo20']:.2f})، "
                f"وأغلق اليوم أعلى من أمس. حركة ٣ أيام {st['mom3']:+.1f}%.")
    if dn_trend and 28 <= r <= 50 and c <= st["lo5"] * 1.005:
        return ("p", "استمرار هابط",
                f"تحت متوسط ٢٠ ({st['ma20']:.2f}) ومتوسط ٥٠، وRSI {r:.0f}، "
                f"وأغلق عند قاع آخر خمسة أيام ({st['lo5']:.2f}). حركة ٣ أيام {st['mom3']:+.1f}%.")
    if r >= 70 and c >= st["hi20"] * 0.97 and c < st["prev"]:
        return ("p", "ارتداد من قمة",
                f"RSI {r:.0f} وقريب من قمة عشرين يوماً ({st['hi20']:.2f})، "
                f"وأغلق اليوم أدنى من أمس. حركة ٣ أيام {st['mom3']:+.1f}%.")
    return None


def pick_today(recs, chains):
    """يبني مرشّحي اليوم ويحفظهم في meta/today_options."""
    cand = []
    for r in recs:
        sym = r.get("sym")
        st, ratio = r.get("_tech"), r.get("ratio")
        rows = chains.get(sym) or []
        if not st or ratio is None or not rows:
            continue
        s = setup_of(st)
        if not s:
            continue
        side, name, why = s
        # فخّ الأرباح قاطع
        if r.get("earn") is not None and r.get("dte") is not None and r["earn"] <= r["dte"]:
            continue
        spot = float(r["spot"])
        same = [x for x in rows if x["s"] == side and x["e"] == r["exp"]]
        if not same:
            continue
        # عقدٌ بلا عرض ليس «عقداً سبريده مجهول»، بل عقدٌ لا أحد يشتريه
        # منك بأي سعر. و_spread_pct تُرجع None في هذه الحالة، فكان
        # الشرط القديم (sp is not None and sp > 10) يمرّره — يفشل
        # مفتوحاً على أسوأ سيولة ممكنة. وأسوأ من ذلك أن _mid ترتدّ إلى
        # الطلب وحده، فيُعرض بالطلب كاملاً وكأنه سعر سوق.
        # نرشّح السلسلة أولاً ثم نأخذ الأقرب ممّا له سوق من جهتيه،
        # فلا نخسر السهم كلّه لأن أقرب سترايك وحده كان نائماً.
        live = [x for x in same
                if x.get("sp") is not None and x["sp"] <= 10
                and abs(float(x["k"]) - spot) / spot <= MAX_STRIKE_DIST]
        if not live:
            continue
        pick = min(live, key=lambda x: abs(x["k"] - spot))
        dte  = max(int(r.get("dte") or 1), 1)
        prem = float(pick["m"])
        iv   = (pick.get("iv") or r.get("iv") or 40) / 100.0
        k    = float(pick["k"])
        tgt  = spot * (1 + TARGET_PCT / 100) if side == "c" else spot * (1 - TARGET_PCT / 100)
        # قاع ثلاثة أيام قد يبعد 10% عن السعر، وعقدٌ عمره ثلاثة أيام
        # يُصفّر قبل أن يصله. نأخذ الأقرب: المستوى الفني أو 2.5%.
        CAP = 0.025
        if side == "c":
            stop = max(float(st["lo3"]), spot * (1 - CAP))
        else:
            stop = min(float(st["hi3"]), spot * (1 + CAP))
        # قيمة العقد عند الوقف، بعد يوم واحد — تقدير بلاك-شولز
        at_stop = bs_price(stop, k, max(dte - 1, 1) / 365, iv, side == "c")
        loss = round((1 - at_stop / prem) * 100, 0) if prem > 0 else None
        be   = k + prem if side == "c" else k - prem
        # نسبة العقد نفسه: تذبذبه قد يكون أغلى من تذبذب عقد السعر
        cratio = None
        if pick.get("iv") and r.get("sd3"):
            cratio = round(r["sd3"] / (pick["iv"] * math.sqrt(3 / 252)), 2)
        # وقفٌ في الجهة الخطأ من السعر مكسورٌ قبل الدخول
        stop_ok = stop < spot if side == "c" else stop > spot
        # الكلفة بالعرض لأنه ما يُدفع فعلاً، لا بالمنتصف
        paid = float(pick["a"] if pick.get("a") is not None else prem) * 100
        cand.append({
            "sym": sym, "side": side, "setup": name, "why": why,
            "spot": round(spot, 2), "ratio": round(ratio, 2),
            "exp": r["exp"], "dte": dte, "strike": k,
            "prem": round(prem, 2), "cost": round(prem * 100),
            # العرض هو ما تدفعه فعلاً، والمنتصف سعرٌ لا يُنفَّذ عنده
            # أحد. وعرضُهما معاً يفسّر الفرق بدل أن يبدو خطأً.
            # و«lmin» عمر آخر تنفيذ: على عقدٍ نائم يكون العرض
            # معروضاً ولا أحد عنده.
            "ask": pick.get("a"), "bid": pick.get("b"),
            "lmin": pick.get("lmin"),
            "spread": pick.get("sp"), "iv": pick.get("iv"),
            "target": round(tgt, 2), "target_pct": TARGET_PCT,
            "stop": round(float(stop), 2),
            "stop_pct": round((stop - spot) / spot * 100, 1),
            "prem_loss": loss, "be": round(be, 2),
            "need": round((be - spot) / spot * 100, 2),
            "ratio_contract": cratio,
            "over_cost": bool(paid > MAX_COST),
            "eligible": bool(ratio >= RATIO_MIN and stop_ok
                             and (cratio is None or cratio >= RATIO_MIN)),
        })

    # المؤهّل أولاً، ثم الأعلى نسبةً
    cand.sort(key=lambda x: (not x["eligible"], -x["ratio"]))
    picks = cand[:MAX_PICKS]
    # الرتبة كما يراها المحرّك قبل أي ترتيب في الموقع. بها يبقى
    # القياس قابلاً للمقارنة مع ما قبل التوسعة: rank<=3 هي العيّنة
    # نفسها التي كانت تُسجَّل وحدها.
    for i, p in enumerate(picks):
        p["rank"] = i + 1
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    payload = {
        "updated": stamp,
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "picks": picks,
        "scanned": len(recs),
        "with_setup": len(cand),
        "eligible": sum(1 for r in recs if (r.get("ratio") or 0) >= RATIO_MIN),
    }
    try:
        _save("today_options", payload)
        print(f"  🗓️  عقود اليوم: {len(picks)} مرشّح من {len(cand)} وضع "
              f"| مؤهّل بالكلفة {payload['eligible']} من {len(recs)}")
    except Exception as e:
        print(f"  ⚠️  تعذّر حفظ عقود اليوم: {str(e)[:60]}")
    return picks


# ════════════════════════════════════════════════════════
#  السجل — الموقع يحاسب نفسه
#  ────────────────────────────────────────────────────
#  كل بطاقة تظهر في «عقود اليوم» تُسجَّل أول ظهورها كما ظهرت:
#  سعرها وعلاوتها وسببها ووقتها. ثم تُتابَع كل دورة حتى الانتهاء،
#  فيُحفظ أعلى ما بلغته — علاوةً وسهماً — وهل لمست الهدف أو كسرت
#  الوقف. لا يُسأل المستخدم شيئاً ولا يُسجّل بيده.
#
#  الغاية ليست التباهي بالرابح. الغاية أن يكون الجواب بعد شهرين
#  محسوباً لا مُستذكَراً: هل كانت هذه البطاقات تستحق الشراء؟
#
#  وأمانة القياس: قمّة يوم الظهور **عيّنة** كل عشر دقائق، لأننا
#  لا نرى ما بين الدورتين. أما الأيام التالية فقمّتها اليومية
#  كاملة، لأن اليوم كلّه جاء بعد الظهور.
# ════════════════════════════════════════════════════════
LOG_MAX = 400

# عمولة العقد الواحد عند وسيطه، ذهاباً وإياباً. رُصدت من تنفيذاته
# الفعلية: ٢.٢٨٨٥ دولار في كل جهة. وهي ليست هامشاً يُهمَل — على
# عقدٍ بـ٣٩ دولاراً هي ١٢٪، تأكل الحركة قبل أن تبدأ. فالسجل الذي
# يتجاهلها يُجمّل النتيجة بنقاطٍ ليست في حسابه.
FEE = 2.2885


def _net_pct(ask0, exit_px):
    """الربح كما يصل جيبه: تدفع الطلب + عمولة، وتقبض العرض − عمولة."""
    try:
        a, x = float(ask0), float(exit_px)
    except (TypeError, ValueError):
        return None
    if a <= 0:
        return None
    paid = a * 100 + FEE
    got  = x * 100 - FEE
    return round((got / paid - 1) * 100, 1)


def _load_log():
    # كان أي إخفاق هنا يُرجع [] فيُعاد بناء الملف من صفوف اليوم وحدها
    # — أي يُمحى القياس كلّه بصمت لأن كتابةً سابقة انقطعت أو تلف سطر.
    # «غير موجود» شيء، و«موجودٌ لا يُقرأ» شيء آخر: الأول بداية طبيعية،
    # والثاني يجب أن يُسقط الحفظ لا أن يستبدل البيانات بالفراغ.
    # و track ملفوفة عند مناديها، فالفشل هنا لا يمسّ البطاقات.
    path = os.path.join(OUT_DIR, "log.json")
    try:
        with open(path, encoding="utf-8") as f:
            rows = json.load(f).get("rows") or []
    except FileNotFoundError:
        return []
    except Exception as e:
        print(f"  ⛔ السجل موجود ولا يُقرأ ({str(e)[:50]}) — "
              f"أُوقف الحفظ حمايةً لما فيه")
        raise
    # صفوف ما قبل حساب العرض/الطلب قيست بمنتصف السعر، فأرقامها
    # أحسن من الواقع بنقاط. خلطها بما بعدها يفسد الوسيط ويعطي
    # بعد شهرين جواباً أجمل من الحقيقة — وحذفها أصدق من بقائها.
    #
    # وكذلك ما سُجّل والسوق مغلق: سعره معروضٌ ولا أحد عنده.
    return [r for r in rows
            if r.get("ask0") is not None and _stamp_in_session(r.get("seen"))]


def _chain_map(sym, exp):
    """أسعار انتهاءٍ بعينه — لمتابعة عقدٍ خرج من دائرة الترشيح.

    يوم الخميس يتدحرّج المحرّك إلى جمعة الأسبوع القادم، فتختفي
    سلسلة العقد المسجَّل يوم الاثنين. ولولا هذا الطلب لانقطع
    القياس في آخر يومين — وهما أهمّ يومين في أسلوبه.
    """
    ch = _alpaca_chain(sym, exp)
    if ch is None:
        return {}
    out = {}
    for side, df in (("c", ch.calls), ("p", ch.puts)):
        if df is None or df.empty or "strike" not in df:
            continue
        for _, r in df.iterrows():
            try:
                k = round(float(r["strike"]), 2)
            except (TypeError, ValueError):
                continue
            for row in _chain_rows_one(r, side, exp, 0):
                row["k"] = k
                out[(side, k)] = row
    return out


def _chain_rows_one(r, side, exp, dte):
    """صفّ واحد بصيغة السلسلة — يُعيد قائمة فارغة إن لم يصلح.

    العقد المحتضر يجب أن يبقى في السلسلة. كان يُحذف عند m <= 0.01،
    فيختفي من التتبّع ويتجمّد صفّه في السجلّ على آخر سعرٍ غير صفري —
    فتُسجَّل الخسارة الكاملة −0.9% بدل −100%. وعلى هذا السجلّ تُعاير
    قواعد الوقف، فالخلل يفسد القياس لا العرض.
    ولا خطر على الاختيار: مرشّح السبريد يرفض بلا عرضٍ أصلاً.
    """
    m = _mid(r.get("bid"), r.get("ask"))
    if m is None:
        return []

    def _f(x):
        """الصفر سعرٌ صحيح هنا ومعناه: لا مشتريَ بأي ثمن.
        كان `v > 0` يحوّله إلى None فيُعامَل كغياب بيانات."""
        try:
            v = float(x)
            return round(v, 2) if np.isfinite(v) and v >= 0 else None
        except (TypeError, ValueError):
            return None

    row = {"e": exp, "d": dte, "s": side, "m": round(m, 2),
           "sp": _spread_pct(r.get("bid"), r.get("ask")),
           "b": _f(r.get("bid")), "a": _f(r.get("ask")), "l": _f(r.get("lastPrice"))}
    try:
        ts = pd.Timestamp(r.get("lastTradeDate"))
        if pd.notna(ts):
            if ts.tz is None:
                ts = ts.tz_localize("UTC")
            mins = (pd.Timestamp.now(tz="UTC") - ts).total_seconds() / 60
            if 0 <= mins < 60 * 24 * 30:
                row["lmin"] = int(mins)
    except Exception:
        pass
    return [row]


def _find_row(chains, extra, sym, exp, side, strike):
    """صفّ العقد من السلسلة الحيّة، وإلا من سلسلة مجلوبة خصيصاً."""
    for c in chains.get(sym, []):
        if c.get("e") == exp and c.get("s") == side \
                and abs(float(c.get("k", 0)) - float(strike)) < 0.01:
            return c
    return (extra.get((sym, exp)) or {}).get((side, round(float(strike), 2)))


def track(picks, recs, chains):
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    today = datetime.now(timezone.utc).date()
    rows  = _load_log()
    by_id = {r.get("id"): r for r in rows}
    recof = {r["sym"]: r for r in recs}

    # ① كل مرشّح جديد يُسجَّل بسعره ساعةَ ظهر، لا بسعرٍ لاحق
    fresh = 0
    for p in picks:
        # فكرة واحدة لكل سهم في اليوم: السترايك يتحرّك مع السعر،
        # فكان السهم الواحد يفتح ثلاثة صفوف في ساعة، فينتفخ العدد
        # ويميل الوسيط لمن تكرّر. أول سترايك يُسجَّل، وما بعده
        # اختلافُ لحظةٍ لا فكرةٌ جديدة.
        rid = f"{today}:{p['sym']}:{p['side']}"
        if rid in by_id:
            continue
        c = _find_row(chains, {}, p["sym"], p["exp"], p["side"], p["strike"]) or {}
        # `or` يبتلع الصفر، فعرضٌ صفريّ كان يُسجَّل بقيمة العلاوة —
        # أي يُقيَّد دخولٌ بسعرٍ لا وجود له.
        ask0 = c["a"] if c.get("a") is not None else p["prem"]
        bid0 = c["b"] if c.get("b") is not None else p["prem"]
        row = {
            "id": rid, "day": str(today), "seen": stamp,
            # من أين جاء سعر هذا الصفّ. الصفوف المسجّلة قبل ٩ ديسمبر
            # ٢٠٢٦ لا تحمل الحقل، وهي كلها من ياهو — متأخّرة ١٥–٢٢
            # دقيقة. بغير هذا الحقل يصير وسيط السجلّ خليط مصدرين،
            # ورقماً لا يعني شيئاً.
            "src": "alpaca",
            "sym": p["sym"], "side": p["side"], "strike": p["strike"],
            "exp": p["exp"], "setup": p.get("setup"),
            "spot0": p["spot"], "prem0": p["prem"], "cost0": p.get("cost"),
            "ratio0": p.get("ratio"), "eligible0": p.get("eligible"),
            "target": p.get("target"), "stop": p.get("stop"), "need": p.get("need"),
            # ما تدفعه فعلاً، وما تقبضه فعلاً — لا منتصفٌ بينهما
            "ask0": ask0, "spread0": c.get("sp"),
            "last0": c.get("l"), "lmin0": c.get("lmin"),
            # القمّة والقاع معاً. كان السجلّ يحفظ القمّة وحدها، فكان
            # يُرى كم صعد العقد ولا يُرى كم نزل. وقاعدة الخروج نصفان —
            # «بِع عند +X%» و«بِع عند -Y%» — فبغير القاع لا يُختبر
            # نصفها الثاني. واختُبرت ثماني قواعد ربحٍ بلا وقف فخسرت
            # كلّها، لأنها تقصّ الرابح وتترك الخاسر يجري. فهذا الحقل
            # هو ما يجعل الوقف قابلاً للقياس أصلاً.
            "bid": bid0, "peak_bid": bid0, "peak_at": stamp,
            "dip_bid": bid0, "dip_at": stamp,
            "last": c.get("l"), "peak_last": c.get("l"),
            "spot": p["spot"], "prem": p["prem"],
            "peak_spot": p["spot"], "dip_spot": p["spot"],
            "peak_prem": p["prem"],
            "hit_target": False, "hit_stop": False, "closed": False, "n": 0,
            "fee": FEE,
            "best_net": _net_pct(ask0, bid0), "now_net": _net_pct(ask0, bid0),
        }
        rows.append(row)
        by_id[rid] = row
        fresh += 1

    # ② ما انتهى يُغلق، وما بقي يُتابَع
    missing = []
    for r in rows:
        if r.get("closed"):
            continue
        try:
            if datetime.strptime(r["exp"], "%Y-%m-%d").date() < today:
                r["closed"] = True
                continue
        except Exception:
            r["closed"] = True
            continue
        if not any(c.get("e") == r["exp"] for c in chains.get(r["sym"], [])):
            key = (r["sym"], r["exp"])
            if key not in missing:
                missing.append(key)

    extra = {k: _chain_map(*k) for k in missing[:8]}

    live = 0
    for r in rows:
        if r.get("closed"):
            continue
        rec = recof.get(r["sym"])
        if not rec or rec.get("spot") is None:
            continue
        live += 1
        spot = float(rec["spot"])

        # السهم: عيّنة يوم الظهور، ومدى كامل في الأيام التالية
        hi, lo = spot, spot
        if r.get("day") != str(today):
            hi = max(hi, float(rec.get("hi") or spot))
            lo = min(lo, float(rec.get("lo") or spot))
        r["spot"] = round(spot, 2)
        r["peak_spot"] = round(max(float(r.get("peak_spot") or spot), hi), 2)
        r["dip_spot"]  = round(min(float(r.get("dip_spot")  or spot), lo), 2)

        # البوت معكوس: هدفه تحت السعر ووقفه فوقه. ولولا التفريق
        # لعُدّ كل بوت لامساً لوقفه ساعةَ صدق ظنّه.
        up, dn = r["peak_spot"], r["dip_spot"]
        tg, st = r.get("target"), r.get("stop")
        had_t, had_s = bool(r.get("hit_target")), bool(r.get("hit_stop"))
        if r["side"] == "c":
            if tg and up >= float(tg):
                r["hit_target"] = True
            if st and dn <= float(st):
                r["hit_stop"] = True
        else:
            if tg and dn <= float(tg):
                r["hit_target"] = True
            if st and up >= float(st):
                r["hit_stop"] = True

        # وقت أول لمسٍ رصدناه، ومن سبق. ما لُمس قبل هذا الحقل يبقى
        # بلا وقت: لا نخترع له طابعاً.
        new_t = bool(r.get("hit_target")) and not had_t
        new_s = bool(r.get("hit_stop")) and not had_s
        if new_t:
            r["target_at"] = stamp
        if new_s:
            r["stop_at"] = stamp
        if (new_t or new_s) and not r.get("first_hit"):
            if new_t and new_s:
                r["first_hit"] = "same"
            elif new_t:
                r["first_hit"] = "stop" if had_s else "target"
            else:
                r["first_hit"] = "target" if had_t else "stop"

        # الربح يُقاس كما يقع: دخلتَ بالعرض، فتخرج بالطلب. والمنتصف
        # يبقى للعرض فقط، وآخر تنفيذ بجانبه ليُحكم على صدقه بعمره.
        c = _find_row(chains, extra, r["sym"], r["exp"], r["side"], r["strike"]) or {}
        if c.get("m"):
            r["prem"] = c["m"]
            if float(c["m"]) > float(r.get("peak_prem") or 0):
                r["peak_prem"] = c["m"]
        if c.get("b") is not None:
            bid = float(c["b"])
            r["bid"] = round(bid, 2)
            if bid > float(r.get("peak_bid") or 0):
                r["peak_bid"], r["peak_at"] = round(bid, 2), stamp
            # القاع: الصفوف القديمة لا تحمل الحقل، فأوّل قراءةٍ لها
            # تؤسّسه بدل أن تقارن بصفرٍ لا يُكسَر أبداً.
            if r.get("dip_bid") is None or bid < float(r["dip_bid"]):
                r["dip_bid"], r["dip_at"] = round(bid, 2), stamp
            ask0 = float(r.get("ask0") or 0)
            if ask0 > 0:
                r["best_pct"] = round((float(r["peak_bid"]) / ask0 - 1) * 100, 1)
                r["now_pct"]  = round((bid / ask0 - 1) * 100, 1)
                # وأسوأ نقطة بلغها — بها وحدها يُعرف هل كان وقفٌ
                # بنسبة معيّنة سيُضرب قبل أن يصل العقد إلى قمّته.
                r["worst_pct"] = round((float(r["dip_bid"]) / ask0 - 1) * 100, 1)
                r["worst_net"] = _net_pct(ask0, r["dip_bid"])
                # والصافي بجانبه: العمولة في الجهتين. الفرق بينهما
                # هو ما يأخذه الوسيط منك، ويكبر كلما صغر العقد.
                r["best_net"] = _net_pct(ask0, r["peak_bid"])
                r["now_net"]  = _net_pct(ask0, bid)
                r["fee"] = FEE
        if c.get("l"):
            last = float(c["l"])
            r["last"], r["lmin"] = round(last, 2), c.get("lmin")
            if last > float(r.get("peak_last") or 0):
                r["peak_last"] = round(last, 2)
            if r.get("last0"):
                r["best_last_pct"] = round(
                    (float(r["peak_last"]) / float(r["last0"]) - 1) * 100, 1)
        r["n"] = int(r.get("n") or 0) + 1
        r["seen_last"] = stamp

    rows = rows[-LOG_MAX:]
    done = [r for r in rows if r.get("closed")]
    # الحكم بالصافي لا بالإجمالي: «ربح ٥٠٪» قبل العمولة قد يكون
    # ٣٨٪ بعدها على عقدٍ صغير، والعدّاد الذي يحسبه رابحاً يكذب.
    won  = [r for r in done
            if (r.get("best_net") if r.get("best_net") is not None
                else r.get("best_pct") or 0) >= 50]
    try:
        _save("log", {
            "updated": stamp, "rows": rows,
            "open": live, "closed": len(done),
            "won50": len(won),
        })
        print(f"  📒 السجل: +{fresh} جديد | {live} مفتوح | {len(done)} منتهٍ")
    except Exception as e:
        print(f"  ⚠️  تعذّر حفظ السجل: {str(e)[:60]}")


def refresh_options():
    """يحفظ صورة سوق العقود في meta/options ليقرأها الموقع.

    يعمل في تشغيلة رأس الساعة فقط: السبريد والتذبذب يتحرّكان خلال
    اليوم، لكن لا بسرعة تستأهل كل نصف ساعة، والحصّة المجانية ليست
    بلا قاع.
    """
    out, fail, rows_total, chains = [], [], 0, {}
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    for s in OPTION_SYMBOLS:
        try:
            r = _one_option(s)
        except Exception:
            r = None
        if not r:
            fail.append(s)
            continue
        chain = r.pop("_chain", []) or []
        chains[s] = chain
        # السلسلة في وثيقة لكل رمز: الموقع يقرأ ما اختاره المستخدم
        # وحده، فلا يحمّل جوالُه ثلاثة آلاف صفّ ليعرض عشرين.
        if chain:
            rows_total += len(chain)
            try:
                _save("chain_" + s, {
                    "sym": s, "spot": r.get("spot"), "updated": stamp,
                    "earn": r.get("earn"), "hv": r.get("hv"), "rows": chain,
                })
            except Exception as e:
                print(f"  ⚠️  سلسلة {s}: {str(e)[:50]}")
        out.append(r)
    if not out:
        print("  ⚠️  لا بيانات عقود")
        return
    try:
        picks = pick_today(out, chains)
        try:
            track(picks or [], out, chains)
        except Exception as e:
            print(f"  ⚠️  السجل فشل ولم يؤثّر على البطاقات: {str(e)[:70]}")
    except Exception as e:
        print(f"  ⚠️  عقود اليوم فشلت: {str(e)[:70]}")
    for r in out:
        r.pop("_tech", None)
    payload = {"updated": stamp, "list": out, "failed": fail}
    try:
        _save("options", payload)
        print(f"  📄 عقود محفوظة: {len(out)} رمزاً | {rows_total} صفّ سلسلة"
              + (f" | تعذّر {len(fail)}: {', '.join(fail)}" if fail else ""))
    except Exception as e:
        print(f"  ⚠️  تعذّر حفظ العقود: {str(e)[:70]}")

# ─────────────────────── نقطة التشغيل ───────────────────────
def main():
    t0 = datetime.now(timezone.utc)
    print(f"⚙️  محرّك السوق — {t0:%Y-%m-%d %H:%M UTC}")

    # خارج الجلسة لا نلمس شيئاً: تبقى أرقام آخر إغلاق كما هي،
    # وهو أصدق من تحديثها بعروضٍ لا تُنفَّذ.
    if not market_open(t0):
        ny = t0.astimezone(_NY)
        print(f"   ⏸️  السوق مغلق ({ny:%a %H:%M} نيويورك) — لا ترشيح ولا تسجيل")
        return

    refresh_options()
    _save("heartbeat", {
        "updated": t0.strftime("%Y-%m-%d %H:%M UTC"),
        "took": round((datetime.now(timezone.utc) - t0).total_seconds()),
    })
    print(f"   انتهى في {(datetime.now(timezone.utc) - t0).total_seconds():.0f}s")


if __name__ == "__main__":
    main()
