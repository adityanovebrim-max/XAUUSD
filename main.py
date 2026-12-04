"""XAU/USD sentiment signal bot - berita minyak (50%) + kebijakan US Fed (50%)."""
import os, sys, re, json, math, datetime as dt
import requests, feedparser, pandas as pd, yfinance as yf

WIB = dt.timezone(dt.timedelta(hours=7))
UTC = dt.timezone.utc
GAS_URL = os.environ["GAS_URL"]
GAS_SECRET = os.environ["GAS_SECRET"]
TG_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
GEMINI_KEY = os.getenv("GEMINI_API_KEY", "")

GOLD = "GC=F"                    # proxy XAU/USD (futures emas) di Yahoo Finance
SLOTS = [7, 12, 18]              # jam WIB
# sesi minyak: (jam mulai UTC, jam akhir UTC, bobot, ticker acuan)
SESSIONS = {
    "ASIA":    (23, 7,  0.10, ["CL=F", "BZ=F"]),   # 06-14 WIB
    "EROPA":   (7,  12, 0.20, ["BZ=F"]),           # 14-19 WIB (Brent)
    "AMERIKA": (12, 21, 0.70, ["CL=F"]),           # 19-04 WIB (WTI, EIA Rabu)
}
OIL_FULL_MOVE = 2.0   # perubahan harian minyak (%) yang dianggap "maksimal"
SL_ADR_MULT = 0.35    # jarak SL = 35% rata-rata range harian (14 hari)
RR = {"Weak": 1.0, "Medium": 1.5, "Strong": 2.0}

# ---------- util ----------
def gas(action, **payload):
    r = requests.post(GAS_URL, json={"secret": GAS_SECRET, "action": action, **payload}, timeout=60)
    r.raise_for_status()
    return r.json()

def tg_send(text):
    subs = gas("get_subscribers").get("rows", [])
    print(f"Jumlah subscriber: {len(subs)}")
    for s in subs:
        if str(s.get("aktif")).upper() not in ("TRUE", "1", "YA"):
            print("Dilewati (tidak aktif):", s.get("chat_id"))
            continue
        r = requests.post(f"https://api.telegram.org/bot{TG_TOKEN}/sendMessage",
                          json={"chat_id": s["chat_id"], "text": text, "parse_mode": "HTML"}, timeout=30)
        print("Telegram", s["chat_id"], r.status_code, r.text[:200])

def fetch(ticker, period, interval):
    df = yf.download(ticker, period=period, interval=interval, progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    idx = pd.to_datetime(df.index)
    df.index = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    return df.dropna()

def in_session(h, s, e):
    return (s <= h < e) if s < e else (h >= s or h < e)

# ---------- 1) komponen minyak (maks +-50) ----------
def oil_component(now):
    hourly = {t: fetch(t, "7d", "60m") for t in ("CL=F", "BZ=F")}
    daily = {t: fetch(t, "10d", "1d") for t in ("CL=F", "BZ=F")}
    total, detail = 0.0, []
    for name, (s, e, w, tickers) in SESSIONS.items():
        pcts = []
        for t in tickers:
            h = hourly[t]
            h = h[(h.index <= now) & (h.index >= now - dt.timedelta(hours=26))]
            h = h[[in_session(x.hour, s, e) for x in h.index]]
            if h.empty:
                continue
            ts, last = h.index[-1], float(h["Close"].iloc[-1])
            d = daily[t]
            prev = d[d.index.normalize() < ts.normalize()]
            if prev.empty:
                continue
            pcts.append((last / float(prev["Close"].iloc[-1]) - 1) * 100)
        pct = sum(pcts) / len(pcts) if pcts else 0.0
        mag = min(abs(pct) / OIL_FULL_MOVE, 1.0)
        contrib = (-math.copysign(mag, pct) * w) if pct else 0.0   # relasi berlawanan
        total += contrib
        detail.append(f"{name} {pct:+.2f}% -> {contrib*50:+.1f}")
    return total * 50, detail      # +: bullish emas, -: bearish emas

# ---------- 2) komponen Fed (maks +-50) ----------
FEEDS = [
    "https://www.federalreserve.gov/feeds/press_all.xml",
    "https://news.google.com/rss/search?q=Federal+Reserve+interest+rate+inflation+labor&hl=en-US&gl=US&ceid=US:en",
]
HAWK = ["rate hike", "hawkish", "higher for longer", "inflation rises", "tightening", "strong jobs", "hot inflation"]
DOVE = ["rate cut", "dovish", "easing", "weak jobs", "unemployment rises", "inflation cools", "pause"]

def fed_headlines(n=8):
    items = []
    for u in FEEDS:
        try:
            items += [e.get("title", "") for e in feedparser.parse(u).entries[:n]]
        except Exception:
            pass
    return [t for t in items if t]

def gemini_models():
    """Urutan model yang dicoba: override manual -> Flash stabil versi tertinggi -> alias latest."""
    models = []
    if os.getenv("GEMINI_MODEL"):                      # opsional, untuk memaksa model tertentu
        models.append(os.environ["GEMINI_MODEL"])
    try:
        r = requests.get("https://generativelanguage.googleapis.com/v1beta/models",
                         params={"key": GEMINI_KEY, "pageSize": 200}, timeout=30)
        found = []
        for m in r.json().get("models", []):
            n = m["name"].split("/")[-1]
            if "generateContent" not in m.get("supportedGenerationMethods", []):
                continue
            mt = re.fullmatch(r"gemini-(\d+(?:\.\d+)?)-flash", n)   # hanya stabil, tanpa lite/preview/exp
            if mt:
                found.append((float(mt.group(1)), n))
        models += [n for _, n in sorted(found, reverse=True)]
    except Exception as ex:
        print("List model gagal:", ex)
    models.append("gemini-flash-latest")               # alias cadangan
    return list(dict.fromkeys(models))[:4]

def fed_component(headlines):
    """return (skor -100..100, ringkasan). + = bullish XAU/USD (dovish)."""
    if not headlines:
        return 0.0, "Tidak ada berita Fed"
    if GEMINI_KEY:
        prompt = (
            "Kamu analis makro. Nilai headline kebijakan US Fed berikut terhadap XAU/USD. "
            "Dovish/suku bunga turun/inflasi mereda/tenaga kerja melemah = bullish emas (positif). "
            "Hawkish/suku bunga naik/inflasi panas/tenaga kerja kuat = bearish emas (negatif). "
            "Makin signifikan dampak, makin besar nilai absolut. Jika tidak relevan, 0. "
            'Balas JSON saja: {"score": -100..100, "summary": "maks 25 kata, bahasa Indonesia"}\n\n'
            + "\n".join(f"- {h}" for h in headlines))
        for model in gemini_models():
            r = None
            try:
                r = requests.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                    params={"key": GEMINI_KEY},
                    json={"contents": [{"parts": [{"text": prompt}]}],
                          "generationConfig": {"responseMimeType": "application/json", "temperature": 0.1}},
                    timeout=60)
                r.raise_for_status()
                j = json.loads(r.json()["candidates"][0]["content"]["parts"][0]["text"])
                print("Gemini model dipakai:", model)
                return max(-100.0, min(100.0, float(j["score"]))), str(j.get("summary", ""))[:200]
            except Exception as ex:
                print(f"Gemini {model} gagal:", ex, (r.text[:200] if r is not None else ""))
    else:
        print("GEMINI_API_KEY kosong, pakai fallback kata kunci")
    txt = " ".join(headlines).lower()
    sc = (sum(k in txt for k in DOVE) - sum(k in txt for k in HAWK)) * 25
    return float(max(-100, min(100, sc))), "Fallback kata kunci (tanpa Gemini)"

# ---------- 3) bangun sinyal ----------
def gold_price_and_adr():
    h = fetch(GOLD, "5d", "60m")
    d = fetch(GOLD, "30d", "1d").tail(14)
    return float(h["Close"].iloc[-1]), float((d["High"] - d["Low"]).mean())

def nearest_slot(now_wib):
    x = now_wib.hour + now_wib.minute / 60
    return min(SLOTS, key=lambda s: abs(s - x))

def build_signal():
    now = dt.datetime.now(UTC)
    now_wib = now.astimezone(WIB)
    slot = nearest_slot(now_wib)
    oil, oil_detail = oil_component(now)
    fed_raw, fed_sum = fed_component(fed_headlines())
    fed = fed_raw / 100 * 50
    total = oil + fed
    score = abs(total)
    price, adr = gold_price_and_adr()
    sig = {
        "id": f"{now_wib:%Y%m%d}-{slot:02d}", "tanggal": f"{now_wib:%Y-%m-%d}",
        "slot": f"{slot:02d}:00", "waktu_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "skor": round(score, 1), "skor_minyak": round(oil, 1), "skor_fed": round(fed, 1),
        "harga": round(price, 2), "ringkasan_fed": fed_sum, "arah": "NO TRADE",
        "kekuatan": "-", "sl": "", "tp": "", "rr": "",
    }
    if score > 50:
        strength = "Weak" if score <= 70 else "Medium" if score <= 90 else "Strong"
        d = 1 if total > 0 else -1
        sl_dist = SL_ADR_MULT * adr
        sig.update(arah="BUY" if d > 0 else "SELL", kekuatan=strength, rr=RR[strength],
                   sl=round(price - d * sl_dist, 2), tp=round(price + d * sl_dist * RR[strength], 2))
    sig["_oil_detail"] = oil_detail
    return sig

def fmt_signal(s):
    head = {"BUY": "🟢 BUY", "SELL": "🔴 SELL"}.get(s["arah"], "⚪ NO TRADE")
    msg = (f"<b>XAU/USD - Sinyal {s['slot']} WIB</b>\n{head}"
           + (f" | <b>{s['kekuatan']}</b>" if s["kekuatan"] != "-" else "")
           + f"\nSkor gabungan: <b>{s['skor']}%</b> (Minyak {s['skor_minyak']:+} | Fed {s['skor_fed']:+})\n"
           f"Harga: {s['harga']}\n")
    if s["arah"] != "NO TRADE":
        msg += f"SL: {s['sl']} | TP: {s['tp']} (RR 1:{s['rr']})\n"
    msg += f"\nMinyak: {'; '.join(s['_oil_detail'])}\nFed: {s['ringkasan_fed']}\n<i>Bukan saran finansial.</i>"
    return msg

def run_signal():
    s = build_signal()
    msg = fmt_signal(s)
    s.pop("_oil_detail")
    gas("upsert", sheet="Sinyal", row=s)
    tg_send(msg)
    print(msg)

# ---------- 4) evaluasi (23:30 WIB) ----------
def run_evaluate():
    today = (dt.datetime.now(WIB) - dt.timedelta(hours=3)).strftime("%Y-%m-%d")
    sigs = gas("query", sheet="Sinyal", tanggal=today).get("rows", [])
    h = fetch(GOLD, "5d", "60m")
    actual = float(h["Close"].iloc[-1])
    evals = []
    for s in sigs:
        row = {"id": s["id"], "tanggal": today, "slot": s["slot"], "arah": s["arah"],
               "kekuatan": s["kekuatan"], "skor": s["skor"], "harga_entry": s["harga"],
               "sl": s["sl"], "tp": s["tp"], "harga_aktual": round(actual, 2),
               "hasil": "NO TRADE", "benar": "", "pnl_r": "", "terbaik": 0}
        if s["arah"] in ("BUY", "SELL"):
            d = 1 if s["arah"] == "BUY" else -1
            entry, sl, tp = float(s["harga"]), float(s["sl"]), float(s["tp"])
            risk = abs(entry - sl)
            t0 = pd.Timestamp(s["waktu_utc"])
            bars = h[h.index >= t0.floor("h")]
            result, pnl = None, None
            for _, b in bars.iterrows():
                hit_sl = (b["Low"] <= sl) if d > 0 else (b["High"] >= sl)
                hit_tp = (b["High"] >= tp) if d > 0 else (b["Low"] <= tp)
                if hit_sl:                       # konservatif: SL dulu jika satu bar kena keduanya
                    result, pnl = "SL", -1.0; break
                if hit_tp:
                    result, pnl = "TP", abs(tp - entry) / risk; break
            if result is None:
                pnl = (actual - entry) * d / risk
                result = "OPEN-PROFIT" if pnl > 0 else "OPEN-LOSS"
            row.update(hasil=result, benar=1 if (actual - entry) * d > 0 or result == "TP" else 0,
                       pnl_r=round(pnl, 2))
        evals.append(row)
    traded = [e for e in evals if e["pnl_r"] != ""]
    if traded:
        best = max(traded, key=lambda e: e["pnl_r"])
        if best["pnl_r"] > 0:
            best["terbaik"] = 1
    for e in evals:
        gas("upsert", sheet="Evaluasi", row=e)
    lines = [f"<b>XAU/USD - Evaluasi {today}</b>\nHarga aktual: {round(actual,2)}\n"]
    for e in evals:
        mark = "⭐" if e["terbaik"] else ""
        if e["arah"] == "NO TRADE":
            lines.append(f"{e['slot']} NO TRADE (skor {e['skor']}%)")
        else:
            ok = "✅" if e["benar"] == 1 else "❌"
            lines.append(f"{e['slot']} {e['arah']} {e['kekuatan']} @ {e['harga_entry']} -> {e['hasil']} "
                         f"{ok} {e['pnl_r']:+}R {mark}")
    best = next((e for e in evals if e["terbaik"]), None)
    lines.append(f"\nPaling sesuai aktual: <b>{best['slot']} WIB</b>" if best else "\nTidak ada sinyal yang sesuai aktual.")
    tg_send("\n".join(lines))
    print("\n".join(lines))

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "auto"
    if mode == "auto":
        mode = "evaluate" if dt.datetime.now(WIB).hour >= 22 else "signal"
    run_evaluate() if mode == "evaluate" else run_signal()
