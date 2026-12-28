import os
import json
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
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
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
    son_rsi_w = float(
