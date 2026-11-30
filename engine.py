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
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import yfinance as yf

OUT_DIR = os.environ.get("OUT_DIR", "data")

# قائمة الأوبشن — مستقلّة عن أسهم الفرز تماماً، وهي قائمة عبدالكريم
# نفسها في OpenMarket. أسهم كبرى عقودها عميقة، لا علاقة لها بفرز
# الدولار إلى التسعة.
OPTION_SYMBOLS = [
    "QQQ", "META", "TSLA", "NVDA", "ORCL", "CRM", "CRWD", "ABBV", "JNJ",
    "FSLR", "AAPL", "INTU", "MSFT", "LLY", "GOOG", "SCCO", "DIS", "PANW",
    "AMD", "ARM", "SBUX", "MSTR", "NKE", "UBER", "BBY", "LEN", "AVGO",
]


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
            rows.append({
                "e": exp, "d": dte, "s": side, "k": round(k, 2),
                "m": round(m, 2), "sp": _spread_pct(r.get("bid"), r.get("ask")),
                "iv": iv, "oi": oi,
            })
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
            cands.append((e, n, d.weekday() == 4))
    if not cands:
        return None
    fri = [c for c in cands if c[2]]
    exp, dte = (fri[0][0], fri[0][1]) if fri else (cands[0][0], cands[0][1])

    try:
        ch = t.option_chain(exp)
    except Exception:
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
            ch2 = t.option_chain(e2)
        except Exception:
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
MAX_PICKS  = 3
TARGET_PCT = 3.0       # الهدف المقيس: يُؤخذ عند اللمس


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


def setup_of(st):
    """هل في السهم وضعٌ يستحق النظر؟ (اتجاه، اسم، سبب)"""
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
        pick = min(same, key=lambda x: abs(x["k"] - spot))
        if pick.get("sp") is not None and pick["sp"] > 10:
            continue                       # سبريد يأكل الصفقة قبل أن تبدأ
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
        cand.append({
            "sym": sym, "side": side, "setup": name, "why": why,
            "spot": round(spot, 2), "ratio": round(ratio, 2),
            "exp": r["exp"], "dte": dte, "strike": k,
            "prem": round(prem, 2), "cost": round(prem * 100),
            "spread": pick.get("sp"), "iv": pick.get("iv"),
            "target": round(tgt, 2), "target_pct": TARGET_PCT,
            "stop": round(float(stop), 2),
            "stop_pct": round((stop - spot) / spot * 100, 1),
            "prem_loss": loss, "be": round(be, 2),
            "need": round((be - spot) / spot * 100, 2),
            "eligible": ratio >= RATIO_MIN,
        })

    # المؤهّل أولاً، ثم الأعلى نسبةً
    cand.sort(key=lambda x: (not x["eligible"], -x["ratio"]))
    picks = cand[:MAX_PICKS]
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
        pick_today(out, chains)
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
    refresh_options()
    _save("heartbeat", {
        "updated": t0.strftime("%Y-%m-%d %H:%M UTC"),
        "took": round((datetime.now(timezone.utc) - t0).total_seconds()),
    })
    print(f"   انتهى في {(datetime.now(timezone.utc) - t0).total_seconds():.0f}s")


if __name__ == "__main__":
    main()
