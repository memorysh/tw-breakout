"""
類股 / 自訂族群 的指數與起漲、起跌指標 (只算數值；門檻與判斷在網頁端)

每個族群 = 官方產業別 或 config.json 的 themes。成員只取網頁可篩選範圍內的股票
(股價、成交值過最低門檻)，至少 MIN_MEMBERS 檔才計算。

類股指數: 成員每日報酬的等權平均 (單日報酬截在 ±11%，避免壞資料)，起點 100。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MIN_MEMBERS = 3
SERIES_DAYS = 160          # 給網頁畫圖的指數天數 (日期另存一份 sector_dates)


def _r(x, d=4):
    return None if x is None or not np.isfinite(x) else round(float(x), d)


def sector_stats(stocks: list[dict], data: dict[str, pd.DataFrame], themes: dict | None = None) -> list[dict]:
    if not stocks:
        return []
    ref = max(data.values(), key=len).index[-260:]
    close = pd.DataFrame({c: data[c]["Close"] for c in data}).reindex(ref)
    value = pd.DataFrame({c: data[c]["Close"] * data[c]["Volume"] for c in data}).reindex(ref)
    market_value = value.sum(axis=1, min_count=1)
    ret = close.pct_change(fill_method=None).clip(-0.11, 0.11)
    ma20 = close.rolling(20, min_periods=20).mean()
    ma50 = close.rolling(50, min_periods=50).mean()
    above20, above50 = close > ma20, close > ma50

    by_code = {m["code"]: m for m in stocks}
    groups: dict[str, tuple[str, list[str]]] = {}
    for m in stocks:
        ind = m.get("industry") or "其他"
        groups.setdefault(ind, ("產業", []))[1].append(m["code"])
    for name, codes in (themes or {}).items():
        mem = [str(c) for c in codes if str(c) in by_code]
        groups[name] = ("題材", mem)

    out = []
    for name, (kind, codes) in groups.items():
        codes = [c for c in codes if c in close.columns]
        if len(codes) < MIN_MEMBERS:
            continue
        r = ret[codes].mean(axis=1, skipna=True).fillna(0.0)
        idx = 100 * (1 + r).cumprod()
        n = len(idx)

        def back(k):  # 指數 k 天前的值
            return float(idx.iloc[-1 - k]) if n > k else None

        def ma(k, shift=0):
            return float(idx.iloc[n - k - shift:n - shift].mean()) if n >= k + shift else None

        last = float(idx.iloc[-1])
        prev_mas = [ma(k, 1) for k in (5, 10, 20, 60)]
        share = value[codes].sum(axis=1, min_count=1) / market_value
        sh5, sh20 = float(share.iloc[-5:].mean()), float(share.iloc[-20:].mean())
        ms = [by_code[c] for c in codes]
        tr = [m.get("trust_lots") for m in ms if m.get("trust_lots") is not None]
        fo = [m.get("foreign_lots") for m in ms if m.get("foreign_lots") is not None]
        out.append({
            "name": name, "kind": kind, "n": len(codes), "codes": codes,
            "chg": _r(last / back(1) - 1),
            "ret5": _r(last / back(5) - 1), "ret20": _r(last / back(20) - 1), "ret60": _r(last / back(60) - 1),
            "ret20_prev": _r(back(5) / back(25) - 1) if back(25) else None,     # 5 天前的 20 日報酬 (RS 排名變化用)
            "ret60_prev": _r(back(5) / back(65) - 1) if back(65) else None,
            "d_ma20": _r(last / ma(20) - 1), "d_ma60": _r(last / ma(60) - 1),
            "hi20": bool(last >= float(idx.iloc[-21:-1].max())), "lo20": bool(last <= float(idx.iloc[-21:-1].min())),
            "hi60": bool(last >= float(idx.iloc[-61:-1].max())), "lo60": bool(last <= float(idx.iloc[-61:-1].min())),
            "ma_spread_prev": _r((max(prev_mas) - min(prev_mas)) / back(1)) if None not in prev_mas else None,
            "breadth20": _r(float(above20[codes].iloc[-1].mean())), "breadth20_prev": _r(float(above20[codes].iloc[-6].mean())),
            "breadth50": _r(float(above50[codes].iloc[-1].mean())), "breadth50_prev": _r(float(above50[codes].iloc[-6].mean())),
            "flow": _r(sh5 / sh20) if sh20 else None,                           # 成交值比重 5日/20日
            "share": _r(sh5, 5),
            "trust_lots": int(sum(tr)) if tr else None, "foreign_lots": int(sum(fo)) if fo else None,
            "trust_buyers": sum((m.get("trust_streak") or 0) >= 2 for m in ms),
            "trust_sellers": sum((m.get("trust_streak") or 0) <= -2 for m in ms),
            "series": [round(float(v), 2) for v in idx.iloc[-SERIES_DAYS:]],
        })
    out.sort(key=lambda g: -(g["ret20"] or -9))
    return out


def sector_dates(data: dict[str, pd.DataFrame]) -> list[str]:
    ref = max(data.values(), key=len).index[-260:]
    return [str(d.date()) for d in ref[-SERIES_DAYS:]]
