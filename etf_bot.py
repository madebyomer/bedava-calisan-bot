import os
import re
import json
import time
import requests
import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, timezone

# ==========================================
# 1. ETF LİSTELERİ
# ==========================================
KISA_VADE_ETFLER = [
    "SPY", "QQQ", "IWM", "DIA", "XLK", "XLF", "XLE",
    "XLV", "SMH", "GLD", "TLT", "SOXX", "XBI"
]

UZUN_VADE_ETFLER = [
    "VOO", "VTI", "SCHD", "QQQ", "SPY", "DIA", "VIG", "VXUS"
]

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
GEMINI_API_KEY = (os.getenv("GEMINI_API_KEY") or "").strip()
GEMINI_MODEL = "gemini-3.5-flash-lite"
SIGNALS_FILE = "signals.json"


# ==========================================
# 2. ESKİ SİNYALLERİ OKUMA
# ==========================================
def eski_sinyalleri_yukle():
    if not os.path.exists(SIGNALS_FILE):
        return {}, {}
    try:
        with open(SIGNALS_FILE, "r", encoding="utf-8") as f:
            eski = json.load(f)
        eski_kisa = {x["symbol"]: x["signal"] for x in eski.get("short_term", [])}
        eski_uzun = {x["symbol"]: x["action"] for x in eski.get("long_term", [])}
        return eski_kisa, eski_uzun
    except Exception as e:
        print(f"Eski signals.json okunamadı: {e}")
        return {}, {}


# ==========================================
# 3. VIX PİYASA HAVASI ANALİZİ
# ==========================================
def vix_analiz():
    try:
        df = yf.Ticker("^VIX").history(period="5d", interval="1d")
        if df.empty or len(df) < 2:
            return None
        vix = float(df["Close"].iloc[-1])
        onceki = float(df["Close"].iloc[-2])
        degisim = ((vix - onceki) / onceki) * 100

        if vix < 15:
            durum = "Sakin ve İyimser"
            seviye = "low"
            yorum = "Piyasa sakin. Kısa vadeli trendler düzenli işler, uzun vadede büyük indirimler nadirdir."
        elif vix < 25:
            durum = "Normal Dalgalanma"
            seviye = "normal"
            yorum = "Standart piyasa koşulu. Hem kısa vadeli al-sat hem düzenli kademeli alım (DCA) için uygun."
        elif vix < 35:
            durum = "Korku ve Gerginlik"
            seviye = "high"
            yorum = "Dalgalanma arttı. Kısa vadede dikkatli ol, uzun vade kartopu için indirim fırsatlarını kolla."
        else:
            durum = "Panik / Kriz Bölgesi"
            seviye = "extreme"
            yorum = "Yüksek panik! Kısa vadeli al-sat riskli; uzun vadeli kartopu biriktirme için güçlü fırsat bölgesi."

        return {
            "vix": round(vix, 2),
            "change_pct": round(degisim, 2),
            "status": durum,
            "level": seviye,
            "advice": yorum
        }
    except Exception as e:
        print(f"VIX verisi alınamadı: {e}")
        return None


# ==========================================
# 4. TEKNİK GÖSTERGE FONKSİYONLARI
# ==========================================
def hesapla_rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def hesapla_atr(df, period=14):
    high_low = df["High"] - df["Low"]
    high_close = (df["High"] - df["Close"].shift()).abs()
    low_close = (df["Low"] - df["Close"].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def veri_cek(symbol):
    ticker = yf.Ticker(symbol)
    df_d = ticker.history(period="2y", interval="1d")
    df_w = ticker.history(period="3y", interval="1wk")
    if df_d.empty or len(df_d) < 200 or df_w.empty or len(df_w) < 30:
        return None, None
    return df_d, df_w


# ==========================================
# 5. KISA VE UZUN VADE ANALİZLERİ
# ==========================================
def kisa_vade_analiz(symbol, df_d, df_w):
    close = df_d["Close"]
    ema20 = close.ewm(span=20, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    rsi_d = hesapla_rsi(close, 14)
    rsi_w = hesapla_rsi(df_w["Close"], 14)

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    macd_sig = macd.ewm(span=9, adjust=False).mean()

    sma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    bb_alt = sma20 - 2 * std20
    bb_ust = sma20 + 2 * std20

    atr = hesapla_atr(df_d, 14).iloc[-1]
    hacim_ort = df_d["Volume"].rolling(20).mean().iloc[-1]
    hacim_orani = (df_d["Volume"].iloc[-1] / hacim_ort) if hacim_ort > 0 else 1.0

    fiyat = float(close.iloc[-1])
    gunluk_degisim = float(((close.iloc[-1] - close.iloc[-2]) / close.iloc[-2]) * 100)
    son_rsi_d = float(rsi_d.iloc[-1])
    son_rsi_w = float(rsi_w.iloc[-1])

    puan = 0
    nedenler = []

    if ema20.iloc[-1] > ema50.iloc[-1]:
        puan += 1
        nedenler.append("Kısa vadeli trend yukarı (EMA20 > EMA50)")
    else:
        puan -= 1
        nedenler.append("Kısa vadeli trend zayıf (EMA20 < EMA50)")

    if son_rsi_d < 35:
        puan += 2
        nedenler.append(f"Günlük RSI aşırı satımda ({son_rsi_d:.1f})")
    elif son_rsi_d > 70:
        puan -= 2
        nedenler.append(f"Günlük RSI aşırı alımda ({son_rsi_d:.1f})")

    if son_rsi_w < 45:
        puan += 1
    elif son_rsi_w > 72:
        puan -= 1
        nedenler.append(f"Haftalık RSI şişmiş ({son_rsi_w:.1f})")

    if macd.iloc[-1] > macd_sig.iloc[-1]:
        puan += 1
        nedenler.append("MACD pozitif bölgede")
    else:
        puan -= 1
        nedenler.append("MACD negatif kesmiş")

    if fiyat <= bb_alt.iloc[-1]:
        puan += 1
        nedenler.append("Bollinger alt bandına temas etti")
    elif fiyat >= bb_ust.iloc[-1]:
        puan -= 1
        nedenler.append("Bollinger üst bandında dirençte")

    if hacim_orani >= 1.3:
        nedenler.append(f"Hacim ortalamanın {hacim_orani:.1f}x üzerinde")

    sinyal = "AL" if puan >= 3 else ("SAT" if puan <= -3 else "BEKLE")

    return {
        "symbol": symbol,
        "price": round(fiyat, 2),
        "change_pct": round(gunluk_degisim, 2),
        "signal": sinyal,
        "score": puan,
        "rsi_daily": round(son_rsi_d, 1),
        "rsi_weekly": round(son_rsi_w, 1),
        "volume_ratio": round(float(hacim_orani), 2),
        "stop_loss": round(fiyat - (1.5 * float(atr)), 2),
        "take_profit": round(fiyat + (2.5 * float(atr)), 2),
        "reasons": nedenler,
        "ai_comment": ""
    }


def uzun_vade_analiz(symbol, df_d, df_w):
    close = df_d["Close"]
    fiyat = float(close.iloc[-1])
    gunluk_degisim = float(((close.iloc[-1] - close.iloc[-2]) / close.iloc[-2]) * 100)

    ema200 = float(close.ewm(span=200, adjust=False).mean().iloc[-1])
    ema200_fark_pct = ((fiyat - ema200) / ema200) * 100

    zirve_52h = float(df_d["High"].tail(252).max())
    zirveden_dusus_pct = ((fiyat - zirve_52h) / zirve_52h) * 100
    rsi_w = float(hesapla_rsi(df_w["Close"], 14).iloc[-1])

    firsat_skoru = 5
    nedenler = []

    if zirveden_dusus_pct <= -15:
        firsat_skoru += 3
        nedenler.append(f"52 haftalık zirvesinden %{abs(zirveden_dusus_pct):.1f} indirimli")
    elif zirveden_dusus_pct <= -8:
        firsat_skoru += 2
        nedenler.append(f"Zirveden %{abs(zirveden_dusus_pct):.1f} geri çekilmiş")
    elif zirveden_dusus_pct <= -4:
        firsat_skoru += 1
        nedenler.append(f"Zirveden %{abs(zirveden_dusus_pct):.1f} aşağıda")
    else:
        firsat_skoru -= 1
        nedenler.append("52 haftalık zirvesine çok yakın")

    if ema200_fark_pct <= 0:
        firsat_skoru += 2
        nedenler.append(f"200 günlük ortalamanın %{abs(ema200_fark_pct):.1f} altında (ucuz bölge)")
    elif ema200_fark_pct <= 3:
        firsat_skoru += 1
        nedenler.append("200 günlük ortalamaya yakın destek bölgesinde")
    elif ema200_fark_pct >= 12:
        firsat_skoru -= 1
        nedenler.append(f"200 günlük ortalamadan %{ema200_fark_pct:.1f} yukarıda (primli)")

    if rsi_w <= 40:
        firsat_skoru += 2
        nedenler.append(f"Haftalık RSI düşük ({rsi_w:.1f}), güçlü toplama bölgesi")
    elif rsi_w >= 70:
        firsat_skoru -= 2
        nedenler.append(f"Haftalık RSI yüksek ({rsi_w:.1f}), acele etme")

    firsat_skoru = max(1, min(10, firsat_skoru))
    aksiyon = "GÜÇLÜ FIRSAT" if firsat_skoru >= 8 else ("KADEMELİ AL (DCA)" if firsat_skoru >= 5 else "PAHALI / BEKLE")

    return {
        "symbol": symbol,
        "price": round(fiyat, 2),
        "change_pct": round(gunluk_degisim, 2),
        "action": aksiyon,
        "opportunity_score": firsat_skoru,
        "drawdown_52w_pct": round(zirveden_dusus_pct, 2),
        "ema200": round(ema200, 2),
        "ema200_diff_pct": round(ema200_fark_pct, 2),
        "rsi_weekly": round(rsi_w, 1),
        "reasons": nedenler,
        "ai_comment": ""
    }


# ==========================================
# 6. GEMINI API İLE İNSAN DİLİNE ÇEVİRME
# ==========================================
def _sozluk_normalize(bolum):
    sonuc = {}
    if isinstance(bolum, dict):
        for k, v in bolum.items():
            sembol = str(k).upper().strip()
            if isinstance(v, str):
                sonuc[sembol] = v.strip()
            elif isinstance(v, dict):
                yorum = v.get("comment") or v.get("yorum") or v.get("ai_comment") or v.get("text") or ""
                if isinstance(yorum, str):
                    sonuc[sembol] = yorum.strip()
    elif isinstance(bolum, list):
        for item in bolum:
            if isinstance(item, dict) and item.get("symbol"):
                sembol = str(item["symbol"]).upper().strip()
                yorum = item.get("comment") or item.get("yorum") or item.get("ai_comment") or item.get("text") or ""
                if isinstance(yorum, str):
                    sonuc[sembol] = yorum.strip()
    return sonuc


def gemini_yorumlari_ekle(kisa_sonuclar, uzun_sonuclar):
    if not GEMINI_API_KEY:
        print("[HATA] GEMINI_API_KEY bulunamadı! GitHub Secrets ve workflow .yml içindeki env ayarını kontrol et.")
        return

    if not kisa_sonuclar and not uzun_sonuclar:
        print("[UYARI] Analiz sonucu olmadığı için Gemini çağrısı atlandı.")
        return

    kisa_semboller = list(dict.fromkeys(x["symbol"] for x in kisa_sonuclar))
    uzun_semboller = list(dict.fromkeys(x["symbol"] for x in uzun_sonuclar))

    ozet_veri = {
        "short_term": [
            {
                "symbol": x["symbol"], "signal": x["signal"],
                "rsi_d": x["rsi_daily"], "rsi_w": x["rsi_weekly"],
                "vol": x["volume_ratio"], "reasons": x["reasons"]
            } for x in kisa_sonuclar
        ],
        "long_term": [
            {
                "symbol": x["symbol"], "action": x["action"],
                "score": x["opportunity_score"], "drawdown": x["drawdown_52w_pct"],
                "ema200_diff": x["ema200_diff_pct"], "rsi_w": x["rsi_weekly"]
            } for x in uzun_sonuclar
        ]
    }

    prompt = (
        "Sen sade ve net konuşan bir ABD ETF analistisin. "
        "Aşağıdaki teknik verileri incele ve her ETF için yatırımcıya hitap eden, "
        "teknik jargona boğmayan, TAM OLARAK 2 CÜMLELİK akıcı Türkçe yorum yaz. "
        "Kısa vadede al-sat fırsatını/riskini, uzun vadede ise kartopu/biriktirme için fiyatın ucuz mu pahalı mı olduğunu anlat. "
        "Her sembolü mutlaka doldur ve sadece şu JSON formatında cevap ver:\n"
        '{"short_term": {"SPY": "2 cümlelik yorum..."}, "long_term": {"VOO": "2 cümlelik yorum..."}}\n\n'
        f"Veriler:\n{json.dumps(ozet_veri, ensure_ascii=False)}"
    )

    schema_props = {}
    schema_req = []
    if kisa_semboller:
        schema_props["short_term"] = {
            "type": "OBJECT",
            "properties": {s: {"type": "STRING"} for s in kisa_semboller},
            "required": kisa_semboller
        }
        schema_req.append("short_term")
    if uzun_semboller:
        schema_props["long_term"] = {
            "type": "OBJECT",
            "properties": {s: {"type": "STRING"} for s in uzun_semboller},
            "required": uzun_semboller
        }
        schema_req.append("long_term")

    response_schema = {
        "type": "OBJECT",
        "properties": schema_props,
        "required": schema_req
    }

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseSchema": response_schema,
            "temperature": 0.4,
            "maxOutputTokens": 4096
        }
    }

    try:
        res = None
        for attempt in range(1, 4):
            res = requests.post(url, json=payload, timeout=60)
            if res.status_code == 429 and attempt < 3:
                bekleme = 20 * attempt
                print(f"[UYARI] Gemini kota sınırına (429) takıldı. {bekleme} sn bekleniyor... (Deneme {attempt}/3)")
                time.sleep(bekleme)
                continue
            if res.status_code == 400 and "schema" in res.text.lower() and "responseSchema" in payload["generationConfig"]:
                print("[UYARI] responseSchema reddedildi, şemasız JSON modunda tekrar deneniyor...")
                payload["generationConfig"].pop("responseSchema", None)
                continue
            break

        if res is None or res.status_code != 200:
            durum = res.status_code if res is not None else "yok"
            detay = res.text[:500] if res is not None else ""
            print(f"[HATA] Gemini HTTP {durum}: {detay}")
            return

        data = res.json()
        candidates = data.get("candidates") or []
        if not candidates:
            print(f"[HATA] Gemini boş candidate döndürdü: {json.dumps(data, ensure_ascii=False)[:500]}")
            return

        parts = (candidates[0].get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts).strip()
        if not text:
            print(f"[HATA] Gemini metin içeriği boş: {json.dumps(candidates[0], ensure_ascii=False)[:500]}")
            return

        cleaned = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()
        yorumlar = json.loads(cleaned)

        if not isinstance(yorumlar, dict):
            print(f"[HATA] Beklenmeyen JSON tipi ({type(yorumlar).__name__}): {text[:500]}")
            return

        if "short_term" not in yorumlar and "long_term" not in yorumlar:
            for val in yorumlar.values():
                if isinstance(val, dict) and ("short_term" in val or "long_term" in val):
                    yorumlar = val
                    break

        kisa_map = _sozluk_normalize(yorumlar.get("short_term") or yorumlar.get("kisa_vade"))
        uzun_map = _sozluk_normalize(yorumlar.get("long_term") or yorumlar.get("uzun_vade"))

        if not kisa_map and not uzun_map:
            duz_map = _sozluk_normalize(yorumlar)
            kisa_map = duz_map
            uzun_map = duz_map

        kisa_dolu = 0
        for x in kisa_sonuclar:
            yorum = kisa_map.get(x["symbol"].upper().strip(), "")
            x["ai_comment"] = yorum
            if yorum:
                kisa_dolu += 1

        uzun_dolu = 0
        for x in uzun_sonuclar:
            yorum = uzun_map.get(x["symbol"].upper().strip(), "")
            x["ai_comment"] = yorum
            if yorum:
                uzun_dolu += 1

        print(f"Gemini yorumları eklendi -> Kısa vade: {kisa_dolu}/{len(kisa_sonuclar)}, Uzun vade: {uzun_dolu}/{len(uzun_sonuclar)}")
        if kisa_dolu < len(kisa_sonuclar) or uzun_dolu < len(uzun_sonuclar):
            print(f"[UYARI] Eksik yorum var. Ham Gemini yanıtı: {text[:600]}")
    except Exception as e:
        print(f"[HATA] Gemini API hatası (bot çalışmaya devam edecek): {e}")


# ==========================================
# 7. TELEGRAM BİLDİRİMİ
# ==========================================
def telegram_gonder(mesaj):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    requests.post(url, json={"chat_id": TELEGRAM_CHAT_ID, "text": mesaj, "parse_mode": "HTML"})


# ==========================================
# 8. ANA ÇALIŞTIRMA
# ==========================================
def main():
    eski_kisa, eski_uzun = eski_sinyalleri_yukle()
    piyasa_havasi = vix_analiz()

    tum_semboller = list(set(KISA_VADE_ETFLER + UZUN_VADE_ETFLER))
    veri_havuzu = {}

    for sym in tum_semboller:
        try:
            df_d, df_w = veri_cek(sym)
            if df_d is not None:
                veri_havuzu[sym] = (df_d, df_w)
        except Exception as e:
            print(f"{sym} verisi alınamadı: {e}")

    kisa_sonuclar = [kisa_vade_analiz(s, *veri_havuzu[s]) for s in KISA_VADE_ETFLER if s in veri_havuzu]
    uzun_sonuclar = [uzun_vade_analiz(s, *veri_havuzu[s]) for s in UZUN_VADE_ETFLER if s in veri_havuzu]
    uzun_sonuclar.sort(key=lambda x: x["opportunity_score"], reverse=True)

    gemini_yorumlari_ekle(kisa_sonuclar, uzun_sonuclar)

    cikti = {
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "market_mood": piyasa_havasi,
        "short_term": kisa_sonuclar,
        "long_term": uzun_sonuclar
    }

    with open(SIGNALS_FILE, "w", encoding="utf-8") as f:
        json.dump(cikti, f, ensure_ascii=False, indent=2)

    yeni_kisa_mesaj = []
    for x in kisa_sonuclar:
        onceki = eski_kisa.get(x["symbol"], "BEKLE")
        if x["signal"] in ("AL", "SAT") and x["signal"] != onceki:
            yorum = x["ai_comment"] or x["reasons"][0]
            yeni_kisa_mesaj.append(f"• <b>{x['symbol']}</b> (${x['price']}) → {onceki} ➡️ <b>{x['signal']}</b>\n  ✨ {yorum}")

    yeni_uzun_mesaj = []
    for x in uzun_sonuclar:
        onceki = eski_uzun.get(x["symbol"], "KADEMELİ AL (DCA)")
        if x["action"] == "GÜÇLÜ FIRSAT" and onceki != "GÜÇLÜ FIRSAT":
            yorum = x["ai_comment"] or f"Zirveden %{abs(x['drawdown_52w_pct'])} aşağıda"
            yeni_uzun_mesaj.append(f"• <b>{x['symbol']}</b> (${x['price']}) → Skor {x['opportunity_score']}/10\n  ✨ {yorum}")

    if yeni_kisa_mesaj or yeni_uzun_mesaj:
        metin = "🚨 <b>Yeni ETF Sinyal Değişikliği</b>\n"
        if piyasa_havasi:
            metin += f"🌡️ Piyasa Havası (VIX): <b>{piyasa_havasi['vix']}</b> ({piyasa_havasi['status']})\n\n"
        if yeni_kisa_mesaj:
            metin += "⚡ <b>Kısa Vade (Al-Sat):</b>\n" + "\n".join(yeni_kisa_mesaj) + "\n\n"
        if yeni_uzun_mesaj:
            metin += "❄️ <b>Uzun Vade (Yeni Kartopu Fırsatı):</b>\n" + "\n".join(yeni_uzun_mesaj)
        telegram_gonder(metin)
        print("Yeni sinyal değişiklikleri Telegram'a gönderildi.")
    else:
        print("Yeni sinyal değişikliği yok, sadece web sitesi güncellendi.")


if __name__ == "__main__":
    main()
