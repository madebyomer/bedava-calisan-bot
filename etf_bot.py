import os
import json
import requests
import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, timezone

# ==========================================
# 1. ETF LİSTELERİ (İstediğin gibi ekle/çıkar)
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
SIGNALS_FILE = "signals.json"


# ==========================================
# 2. ESKİ SİNYALLERİ OKUMA (Fark Kontrolü İçin)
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
# 3. TEKNİK GÖSTERGE FONKSİYONLARI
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
# 4. KISA VADE (AL-SAT / SWING) ANALİZİ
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

    if puan >= 3:
        sinyal = "AL"
    elif puan <= -3:
        sinyal = "SAT"
    else:
        sinyal = "BEKLE"

    stop_loss = round(fiyat - (1.5 * float(atr)), 2)
    kar_al = round(fiyat + (2.5 * float(atr)), 2)

    return {
        "symbol": symbol,
        "price": round(fiyat, 2),
        "change_pct": round(gunluk_degisim, 2),
        "signal": sinyal,
        "score": puan,
        "rsi_daily": round(son_rsi_d, 1),
        "rsi_weekly": round(son_rsi_w, 1),
        "volume_ratio": round(float(hacim_orani), 2),
        "stop_loss": stop_loss,
        "take_profit": kar_al,
        "reasons": nedenler
    }


# ==========================================
# 5. UZUN VADE (KARTOPU / BİRİKTİRME) ANALİZİ
# ==========================================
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

    if firsat_skoru >= 8:
        aksiyon = "GÜÇLÜ FIRSAT"
    elif firsat_skoru >= 5:
        aksiyon = "KADEMELİ AL (DCA)"
    else:
        aksiyon = "PAHALI / BEKLE"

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
        "reasons": nedenler
    }


# ==========================================
# 6. TELEGRAM BİLDİRİMİ
# ==========================================
def telegram_gonder(mesaj):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("Telegram bilgileri eksik, bildirim atlandı.")
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    requests.post(url, json={"chat_id": TELEGRAM_CHAT_ID, "text": mesaj, "parse_mode": "HTML"})


# ==========================================
# 7. ANA ÇALIŞTIRMA
# ==========================================
def main():
    eski_kisa, eski_uzun = eski_sinyalleri_yukle()

    tum_semboller = list(set(KISA_VADE_ETFLER + UZUN_VADE_ETFLER))
    veri_havuzu = {}

    for sym in tum_semboller:
        try:
            df_d, df_w = veri_cek(sym)
            if df_d is not None:
                veri_havuzu[sym] = (df_d, df_w)
        except Exception as e:
            print(f"{sym} verisi alınamadı: {e}")

    kisa_sonuclar = []
    for sym in KISA_VADE_ETFLER:
        if sym in veri_havuzu:
            kisa_sonuclar.append(kisa_vade_analiz(sym, *veri_havuzu[sym]))

    uzun_sonuclar = []
    for sym in UZUN_VADE_ETFLER:
        if sym in veri_havuzu:
            uzun_sonuclar.append(uzun_vade_analiz(sym, *veri_havuzu[sym]))

    uzun_sonuclar.sort(key=lambda x: x["opportunity_score"], reverse=True)

    cikti = {
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "short_term": kisa_sonuclar,
        "long_term": uzun_sonuclar
    }

    with open(SIGNALS_FILE, "w", encoding="utf-8") as f:
        json.dump(cikti, f, ensure_ascii=False, indent=2)

    # Sadece YENİ veya DEĞİŞEN sinyalleri filtrele
    yeni_kisa_mesaj = []
    for x in kisa_sonuclar:
        onceki = eski_kisa.get(x["symbol"], "BEKLE")
        if x["signal"] in ("AL", "SAT") and x["signal"] != onceki:
            yeni_kisa_mesaj.append(
                f"• <b>{x['symbol']}</b> (${x['price']}) → {onceki} ➡️ <b>{x['signal']}</b>\n  <i>{x['reasons'][0]}</i>"
            )

    yeni_uzun_mesaj = []
    for x in uzun_sonuclar:
        onceki = eski_uzun.get(x["symbol"], "KADEMELİ AL (DCA)")
        if x["action"] == "GÜÇLÜ FIRSAT" and onceki != "GÜÇLÜ FIRSAT":
            yeni_uzun_mesaj.append(
                f"• <b>{x['symbol']}</b> (${x['price']}) → Skor {x['opportunity_score']}/10 (Zirveden %{abs(x['drawdown_52w_pct'])})"
            )

    if yeni_kisa_mesaj or yeni_uzun_mesaj:
        metin = "🚨 <b>Yeni ETF Sinyal Değişikliği</b>\n\n"
        if yeni_kisa_mesaj:
            metin += "⚡ <b>Kısa Vade (Al-Sat):</b>\n" + "\n".join(yeni_kisa_mesaj) + "\n\n"
        if yeni_uzun_mesaj:
            metin += "❄️ <b>Uzun Vade (Yeni Kartopu Fırsatı):</b>\n" + "\n".join(yeni_uzun_mesaj)
        telegram_gonder(metin)
        print("Yeni sinyal değişiklikleri Telegram'a gönderildi.")
    else:
        print("Yeni sinyal değişikliği yok, sadece web sitesi (signals.json) güncellendi.")


if __name__ == "__main__":
    main()
