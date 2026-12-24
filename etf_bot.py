import os
import requests
import numpy as np
import pandas as pd
import yfinance as yf

# 14 En Büyük ve Likit ABD ETF'si
ETFS = [
    "SPY", "QQQ", "VOO", "VTI", "IWM", "DIA",
    "XLK", "XLF", "XLE", "XLV", "SMH", "GLD", "TLT", "SCHD"
]

TELEGRAM_TOKEN = (os.environ.get("TELEGRAM_TOKEN") or "").strip()
TELEGRAM_CHAT_ID = (os.environ.get("TELEGRAM_CHAT_ID") or "").strip()
# Sadece bu eşiklerin dışındaki sinyalleri bildir (Gürültüyü önler)
BUY_THRESHOLD = 65
SELL_THRESHOLD = 38


def calc_ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def calc_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def calc_macd(series: pd.Series):
    ema12 = calc_ema(series, 12)
    ema26 = calc_ema(series, 26)
    macd = ema12 - ema26
    signal = calc_ema(macd, 9)
    hist = macd - signal
    return macd, signal, hist


def calc_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high_low = df["High"] - df["Low"]
    high_close = (df["High"] - df["Close"].shift()).abs()
    low_close = (df["Low"] - df["Close"].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()


def analyze_etf(ticker: str):
    # Günlük (2 yıl) ve Haftalık (5 yıl) veri çekimi
    daily = yf.download(ticker, period="2y", interval="1d", progress=False, auto_adjust=True)
    weekly = yf.download(ticker, period="5y", interval="1wk", progress=False, auto_adjust=True)

    if daily.empty or weekly.empty or len(daily) < 200 or len(weekly) < 50:
        return None

    # MultiIndex sütun koruması
    if isinstance(daily.columns, pd.MultiIndex):
        daily.columns = daily.columns.get_level_values(0)
    if isinstance(weekly.columns, pd.MultiIndex):
        weekly.columns = weekly.columns.get_level_values(0)

    close_d = daily["Close"]
    vol_d = daily["Volume"]
    close_w = weekly["Close"]

    price = float(close_d.iloc[-1])
    prev_price = float(close_d.iloc[-2])
    change_pct = ((price - prev_price) / prev_price) * 100

    # Günlük indikatörler
    ema20_d = float(calc_ema(close_d, 20).iloc[-1])
    ema50_d = float(calc_ema(close_d, 50).iloc[-1])
    ema200_d = float(calc_ema(close_d, 200).iloc[-1])
    rsi_d = float(calc_rsi(close_d, 14).iloc[-1])
    macd_d, sig_d, hist_d = calc_macd(close_d)
    macd_val, sig_val = float(macd_d.iloc[-1]), float(sig_d.iloc[-1])
    atr_d = float(calc_atr(daily, 14).iloc[-1])

    # Bollinger (20, 2)
    bb_mid = close_d.rolling(20).mean().iloc[-1]
    bb_std = close_d.rolling(20).std().iloc[-1]
    bb_upper = float(bb_mid + 2 * bb_std)
    bb_lower = float(bb_mid - 2 * bb_std)

    # Hacim oranı (Son gün / 20G ortalama)
    vol_avg20 = float(vol_d.rolling(20).mean().iloc[-1])
    vol_ratio = float(vol_d.iloc[-1]) / vol_avg20 if vol_avg20 > 0 else 1.0

    # Haftalık indikatörler
    ema20_w = float(calc_ema(close_w, 20).iloc[-1])
    ema50_w = float(calc_ema(close_w, 50).iloc[-1])
    rsi_w = float(calc_rsi(close_w, 14).iloc[-1])

    # --- KISA VADE SKORU (0 - 100) ---
    short_score = 50
    reasons = []

    if price > ema20_d:
        short_score += 12
        reasons.append("Günlük fiyat EMA 20 üzerinde (kısa vadeli momentum pozitif).")
    else:
        short_score -= 12
        reasons.append("Günlük fiyat EMA 20 altında (kısa vadeli baskı var).")

    if 45 <= rsi_d <= 68:
        short_score += 10
        reasons.append(f"Günlük RSI ({rsi_d:.1f}) sağlıklı yükseliş bölgesinde.")
    elif rsi_d < 35:
        short_score += 8
        reasons.append(f"Günlük RSI ({rsi_d:.1f}) aşırı satım bölgesinde (tepki potansiyeli).")
    elif rsi_d > 72:
        short_score -= 12
        reasons.append(f"Günlük RSI ({rsi_d:.1f}) aşırı alımda (kâr realizasyonu riski).")

    if macd_val > sig_val:
        short_score += 10
        reasons.append("MACD sinyal çizgisinin üzerinde (pozitif kesişim/ivme).")
    else:
        short_score -= 10
        reasons.append("MACD sinyal çizgisinin altında (zayıflayan momentum).")

    if vol_ratio >= 1.25 and change_pct > 0:
        short_score += 8
        reasons.append(f"Hacim 20G ortalamanın {vol_ratio:.1f}x katı ile yükselişi destekliyor.")
    elif vol_ratio >= 1.25 and change_pct < 0:
        short_score -= 8
        reasons.append(f"Hacimli satış baskısı ({vol_ratio:.1f}x ortalama hacim).")

    if price <= bb_lower * 1.01:
        short_score += 6
        reasons.append("Fiyat alt Bollinger bandına yakın (destek tepkisi bölgesi).")
    elif price >= bb_upper * 0.99:
        short_score -= 6
        reasons.append("Fiyat üst Bollinger bandına dayandı (direnç/aşırı uzama).")

    short_score = max(0, min(100, short_score))

    # --- UZUN VADE SKORU (0 - 100) ---
    long_score = 50
    if price > ema200_d:
        long_score += 18
        reasons.append("Fiyat günlük EMA 200 üzerinde (ana trend boğa).")
    else:
        long_score -= 18
        reasons.append("Fiyat günlük EMA 200 altında (ana trend zayıf).")

    if ema50_d > ema200_d:
        long_score += 10
    else:
        long_score -= 10

    if price > ema20_w and price > ema50_w:
        long_score += 15
        reasons.append("Haftalık grafikte EMA 20 ve EMA 50 üzerinde güçlü trend.")
    elif price < ema50_w:
        long_score -= 15
        reasons.append("Haftalık grafikte EMA 50 altında (orta-uzun vade zayıflık).")

    if 45 <= rsi_w <= 70:
        long_score += 7
    elif rsi_w > 75:
        long_score -= 7

    long_score = max(0, min(100, long_score))

    # --- GENEL SKOR (%50 Kısa + %50 Uzun) ---
    overall = round((short_score * 0.5) + (long_score * 0.5))

    # MTF (Günlük + Haftalık) Uyumu
    daily_bull = price > ema20_d
    weekly_bull = price > ema20_w
    if daily_bull and weekly_bull:
        mtf_status = "✅ Günlük & Haftalık Uyumlu (Yükseliş)"
    elif not daily_bull and not weekly_bull:
        mtf_status = "🔻 Günlük & Haftalık Uyumlu (Düşüş)"
    else:
        mtf_status = "⚠️ Zaman Dilimi Çelişkisi (Kısa/Uzun Ayrışması)"

    # Destek, Direnç ve 1.5x ATR Stop
    support = float(daily["Low"].tail(20).min())
    resistance = float(daily["High"].tail(20).max())
    stop_loss = price - (1.5 * atr_d)

    if overall >= 75:
        signal_label = "🟢 GÜÇLÜ AL"
    elif overall >= 60:
        signal_label = "🟩 AL / POZİTİF"
    elif overall >= 45:
        signal_label = "🟨 NÖTR / İZLE"
    elif overall >= 30:
        signal_label = "🟧 TEMKİNLİ / SAT"
    else:
        signal_label = "🔴 GÜÇLÜ SAT"

    return {
        "ticker": ticker,
        "price": price,
        "change_pct": change_pct,
        "short_score": short_score,
        "long_score": long_score,
        "overall": overall,
        "signal_label": signal_label,
        "mtf_status": mtf_status,
        "rsi_d": rsi_d,
        "rsi_w": rsi_w,
        "support": support,
        "resistance": resistance,
        "stop_loss": stop_loss,
        "reasons": reasons[:4],  # En önemli 4 açıklama
    }


def send_telegram(text: str):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("Telegram bilgileri eksik! Mesaj konsola yazdırılıyor:\n", text)
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": text,
        "parse_mode": "Markdown",
    }
    resp = requests.post(url, json=payload, timeout=15)
    resp.raise_for_status()


def main():
    alerts = []
    for ticker in ETFS:
        try:
            res = analyze_etf(ticker)
            if not res:
                continue
            if res["overall"] >= BUY_THRESHOLD or res["overall"] <= SELL_THRESHOLD:
                alerts.append(res)
        except Exception as e:
            print(f"{ticker} analiz hatası: {e}")

    if not alerts:
        print("Kritik eşiği geçen yeni sinyal yok.")
        return

    # Skora göre sırala (en yüksekten en düşüğe)
    alerts.sort(key=lambda x: x["overall"], reverse=True)

    for a in alerts:
        reasons_md = "\n".join([f"• {r}" for r in a["reasons"]])
        msg = (
            f"🔔 *ABD ETF SİNYALİ: {a['ticker']}* — {a['signal_label']}\n"
            f"💲 *Fiyat:* ${a['price']:.2f} ({a['change_pct']:+.2f}%)\n"
            f"📊 *Genel Skor:* {a['overall']}/100 _(Kısa: {a['short_score']} | Uzun: {a['long_score']})_\n"
            f"🧭 *MTF:* {a['mtf_status']}\n\n"
            f"💡 *Neden Sinyal Verdi?*\n{reasons_md}\n\n"
            f"🛡 *Referanslar:*\n"
            f"• Destek (20G): ${a['support']:.2f} | Direnç (20G): ${a['resistance']:.2f}\n"
            f"• 1.5x ATR Stop Ref: ${a['stop_loss']:.2f} | RSI(1G/1H): {a['rsi_d']:.0f}/{a['rsi_w']:.0f}"
        )
        send_telegram(msg)


if __name__ == "__main__":
    main()
