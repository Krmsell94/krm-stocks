"""
KRM Stocks — محدّث الأسعار
==========================
ملفٌّ مستقلّ تماماً عن محرّك العقود. لا يستورد منه شيئاً ولا يكتب
في ملفّاته، فلا يستطيع أن يؤثّر عليه مهما أخطأ.

لماذا وُجد؟ لأن الحارس في المستودع الخاص لم تُسلّم له جدولة واحدة
أثناء السوق منذ ٣٠ نوفمبر، فبقيت أسعار «محفظتي» متأخرة ساعتين
وأكثر — وتنبيه الوقف المبنيّ على سعرٍ عمره ساعتان أسوأ من لا
تنبيه، لأنك تتّكل عليه. والمستودع العام يسلّم جدولته بانتظام، فهنا
تُحدَّث الأسعار.

ولا مفتاح هنا: قائمة الرموز تُقرأ من Firestore بقراءة عامة تسمح
بها قواعد الموقع نفسها، والنتيجة تُكتب ملفَّ JSON يدفعه سير العمل
إلى فرع البيانات. فلا سرّ ينتقل ولا خطوة تُطلب.

وما يبقى للحارس وحده: محفظة عبدالكريم وإشعاراته — فتلك تحتاج
مفتاحاً، ولا تخرج من المستودع الخاص.
"""

import json
import os
import urllib.request
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import yfinance as yf

OUT_DIR = os.environ.get("OUT_DIR", "data")
PROJECT = "krm-stocks"
META_URL = (f"https://firestore.googleapis.com/v1/projects/{PROJECT}"
            "/databases/(default)/documents/meta/prices")
CHUNK = 180
MAX_SYMBOLS = 1400


def _save(name, payload):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"{name}.json")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
    os.replace(tmp, path)


def universe():
    """الرموز التي يعرفها الموقع، من meta/prices نفسه.

    نقرأ المفاتيح لا القيم: القيم قديمة وهي سبب وجودنا، أما
    المفاتيح فهي قائمة ما يحتاج الموقع سعره — أسهم الفرص
    والمحفظة معاً. وقراءتها عامة بقواعد الموقع، فلا مفتاح.
    """
    try:
        with urllib.request.urlopen(META_URL, timeout=25) as r:
            doc = json.loads(r.read().decode("utf-8"))
    except Exception as e:
        print(f"⚠️  تعذّرت قراءة قائمة الرموز: {str(e)[:70]}")
        return {}, {}

    out = {}
    for mk, node in (doc.get("fields") or {}).items():
        inner = ((node.get("mapValue") or {}).get("fields")) or {}
        syms = [s for s in inner if s and not s.startswith("_")]
        if syms:
            out[mk] = syms
    for mk, syms in out.items():
        print(f"   {mk}: {len(syms)} رمزاً")
    return out, doc


def yahoo_symbol(sym, market):
    """تداول عند ياهو برمزٍ رقمي ولاحقة .SR."""
    return f"{sym}.SR" if market == "sa" else sym


def fetch(symbols, market):
    """آخر سعر لكل رمز، على دفعات حتى لا نُثقل ياهو."""
    out, miss = {}, 0
    for i in range(0, len(symbols), CHUNK):
        part = symbols[i:i + CHUNK]
        tickers = [yahoo_symbol(s, market) for s in part]
        try:
            df = yf.download(" ".join(tickers), period="5d", interval="1d",
                             auto_adjust=True, progress=False,
                             group_by="ticker", threads=True)
        except Exception as e:
            print(f"   ⚠️  دفعة {i // CHUNK + 1} فشلت: {str(e)[:60]}")
            continue
        for sym, tk in zip(part, tickers):
            try:
                col = df[tk]["Close"] if isinstance(df.columns, pd.MultiIndex) else df["Close"]
                col = col.dropna()
                if len(col):
                    v = float(col.iloc[-1])
                    if np.isfinite(v) and v > 0:
                        out[sym] = round(v, 2)
                        continue
            except Exception:
                pass
            miss += 1
    print(f"   {market}: {len(out)} سعراً · تعذّر {miss}")
    return out


def main():
    t0 = datetime.now(timezone.utc)
    stamp = t0.strftime("%Y-%m-%d %H:%M UTC")
    print(f"💵 محدّث الأسعار — {stamp}")

    uni, _ = universe()
    if not uni:
        print("   لا رموز — لا شيء يُكتب")
        return

    payload = {"updated": stamp, "source": "market-prices"}
    total = 0
    for mk, syms in uni.items():
        if len(syms) > MAX_SYMBOLS:
            syms = syms[:MAX_SYMBOLS]
        got = fetch(syms, mk)
        if got:
            payload[mk] = got
            total += len(got)

    if not total:
        print("   لم يُجلب سعر واحد — نُبقي القديم كما هو")
        return

    _save("prices", payload)
    took = (datetime.now(timezone.utc) - t0).total_seconds()
    print(f"✅ {total} سعراً في {took:.0f}s")


if __name__ == "__main__":
    main()
