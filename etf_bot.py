import json
import os
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import requests
import yfinance as yf

ETFS = {
    "SPY": ("S&P 500", "Genel Piyasa"),
    "QQQ": ("Nasdaq 100", "Teknoloji"),
    "VOO": ("Vanguard S&P 500", "Genel Piyasa"),
    "VTI": ("Total US Stock", "Genel Piyasa"),
    "IWM": ("Russell 2000", "Küçük Ölçek"),
    "DIA": ("Dow Jones 30", "Sanayi/Devler"),
    "XLK": ("Technology Select", "Teknoloji"),
    "XLF": ("Financial Select", "Finans"),
    "XLE": ("Energy Select", "Enerji"),
    "XLV": ("Health Care Select", "Sağlık"),
    "SMH": ("Semiconductor", "Yarı İletken"),
    "GLD": ("SPDR Gold Shares", "Altın"),
    "TLT": ("20+ Year Treasury", "Tahvil"),
    "SCHD": ("US Dividend Equity", "Temettü"),
}

TELEGRAM_TOKEN = (os.environ.get("TELEGRAM_TOKEN") or "").strip()
TELEGRAM_CHAT_ID = (os.environ.get("TELEGRAM_CHAT_ID") or "").strip()
BUY_THRESHOLD = 65
SELL_THRESHOLD = 38


def safe_float(val, default=0.0):
    try:
        f = float(val)
        return default if (np.isnan(f) or np.isinf(f)) else round(f, 2)
    except Exception:
        return default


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
    return macd, signal


def calc_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high_low = df["High"] - df["Low"]
    high_close = (df["High"] - df["Close"].shift()).abs()
    low_close = (df["Low"] - df["Close"].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()


def analyze_etf(ticker: str, name: str, category: str):
    daily = yf.download(ticker, period="2y", interval="1d", progress=False, auto_adjust=True)
    weekly = yf.download(ticker, period="5y", interval="1wk", progress=False, auto_adjust=True)

    if daily.empty or weekly.empty or len(daily) < 200 or len(weekly) < 50:
        return None

    if isinstance(daily.columns, pd.MultiIndex):
        daily.columns = daily.columns.get_level_values(0)
    if isinstance(weekly.columns, pd.MultiIndex):
        weekly.columns = weekly.columns.get_level_values(0)

    close_d = daily["Close"]
    vol_d = daily["Volume"]
    close_w = weekly["Close"]

    price = safe_float(close_d.iloc[-1])
    prev_price = safe_float(close_d.iloc[-2], price)
    change_pct = safe_float(((price - prev_price) / prev_price) * 100 if prev_price else 0)

    ema20_d_s = calc_ema(close_d, 20)
    ema50_d_s = calc_ema(close_d, 50)
    ema200_d_s = calc_ema(close_d, 200)

    ema20_d = safe_float(ema20_d_s.iloc[-1])
    ema50_d = safe_float(ema50_d_s.iloc[-1])
    ema200_d = safe_float(ema200_d_s.iloc[-1])
    rsi_d = safe_float(calc_rsi(close_d, 14).iloc[-1], 50)
    macd_d, sig_d = calc_macd(close_d)
    macd_val, sig_val = safe_float(macd_d.iloc[-1]), safe_float(sig_d.iloc[-1])
    atr_d = safe_float(calc_atr(daily, 14).iloc[-1], price * 0.02)

    bb_mid = close_d.rolling(20).mean().iloc[-1]
    bb_std = close_d.rolling(20).std().iloc[-1]
    bb_upper = safe_float(bb_mid + 2 * bb_std)
    bb_lower = safe_float(bb_mid - 2 * bb_std)

    vol_avg20 = safe_float(vol_d.rolling(20).mean().iloc[-1], 1)
    vol_ratio = safe_float(float(vol_d.iloc[-1]) / vol_avg20 if vol_avg20 > 0 else 1.0, 1.0)

    ema20_w = safe_float(calc_ema(close_w, 20).iloc[-1])
    ema50_w = safe_float(calc_ema(close_w, 50).iloc[-1])
    rsi_w = safe_float(calc_rsi(close_w, 14).iloc[-1], 50)

    # KISA VADE SKORU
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
        reasons.append("MACD sinyal çizgisinin üzerinde (pozitif ivme).")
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

    # UZUN VADE SKORU
    long_score = 50
    if price > ema200_d:
        long_score += 18
        reasons.append("Fiyat günlük EMA 200 üzerinde (ana trend boğa).")
    else:
        long_score -= 18
        reasons.append("Fiyat günlük EMA 200 altında (ana trend zayıf).")

    long_score += 10 if ema50_d > ema200_d else -10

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
    overall = round((short_score * 0.5) + (long_score * 0.5))

    daily_bull = price > ema20_d
    weekly_bull = price > ema20_w
    if daily_bull and weekly_bull:
        mtf_status = "Günlük & Haftalık Uyumlu (Yükseliş)"
        mtf_type = "bull"
    elif not daily_bull and not weekly_bull:
        mtf_status = "Günlük & Haftalık Uyumlu (Düşüş)"
        mtf_type = "bear"
    else:
        mtf_status = "Zaman Dilimi Çelişkisi"
        mtf_type = "mixed"

    support = safe_float(daily["Low"].tail(20).min())
    resistance = safe_float(daily["High"].tail(20).max())
    stop_loss = safe_float(price - (1.5 * atr_d))

    if overall >= 75:
        signal_label, signal_code = "GÜÇLÜ AL", "strong_buy"
    elif overall >= 60:
        signal_label, signal_code = "AL / POZİTİF", "buy"
    elif overall >= 45:
        signal_label, signal_code = "NÖTR / İZLE", "neutral"
    elif overall >= 30:
        signal_label, signal_code = "TEMKİNLİ / SAT", "sell"
    else:
        signal_label, signal_code = "GÜÇLÜ SAT", "strong_sell"

    # Grafik için son 90 gün ve son 52 hafta
    d_tail = daily.tail(90)
    w_tail = weekly.tail(52)

    chart_daily = {
        "dates": [d.strftime("%d %b") for d in d_tail.index],
        "close": [safe_float(x) for x in d_tail["Close"]],
        "ema20": [safe_float(x) for x in ema20_d_s.tail(90)],
        "ema50": [safe_float(x) for x in ema50_d_s.tail(90)],
    }
    chart_weekly = {
        "dates": [d.strftime("%b %y") for d in w_tail.index],
        "close": [safe_float(x) for x in w_tail["Close"]],
        "ema20": [safe_float(x) for x in calc_ema(close_w, 20).tail(52)],
    }

    return {
        "ticker": ticker,
        "name": name,
        "category": category,
        "price": price,
        "change_pct": change_pct,
        "short_score": short_score,
        "long_score": long_score,
        "overall": overall,
        "signal_label": signal_label,
        "signal_code": signal_code,
        "mtf_status": mtf_status,
        "mtf_type": mtf_type,
        "rsi_d": rsi_d,
        "rsi_w": rsi_w,
        "ema20_d": ema20_d,
        "ema50_d": ema50_d,
        "ema200_d": ema200_d,
        "vol_ratio": vol_ratio,
        "support": support,
        "resistance": resistance,
        "stop_loss": stop_loss,
        "reasons": reasons[:5],
        "chart_daily": chart_daily,
        "chart_weekly": chart_weekly,
    }


def send_telegram(text: str):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    resp = requests.post(
        url,
        json={"chat_id": TELEGRAM_CHAT_ID, "text": text, "parse_mode": "Markdown"},
        timeout=15,
    )
    resp.raise_for_status()


def main():
    all_results = []
    alerts = []

    for ticker, (name, cat) in ETFS.items():
        try:
            res = analyze_etf(ticker, name, cat)
            if not res:
                continue
            all_results.append(res)
            if res["overall"] >= BUY_THRESHOLD or res["overall"] <= SELL_THRESHOLD:
                alerts.append(res)
        except Exception as e:
            print(f"{ticker} analiz hatası: {e}")

    all_results.sort(key=lambda x: x["overall"], reverse=True)

    # Web uygulaması için data.json dosyasını kaydet
    payload = {
        "updated_at": datetime.now(timezone.utc).strftime("%d.%m.%Y %H:%M UTC"),
        "etfs": all_results,
    }
    with open("data.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
    print(f"data.json kaydedildi ({len(all_results)} ETF).")

    alerts.sort(key=lambda x: x["overall"], reverse=True)
    for a in alerts:
        reasons_md = "\n".join([f"• {r}" for r in a["reasons"][:4]])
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
