#!/usr/bin/env python3
"""
台股「突破交易 (Breakout)」掃描器 — 依 Kristjan Kullamägi (Qullamaggie) 的突破型態規則

流程（每天收盤後跑一次）:
  1. 取得台股上市/上櫃普通股清單 (FinMind TaiwanStockInfo，失敗則用 TWSE/TPEx OpenAPI)
  2. 用 yfinance 批次下載近 1 年日K (xxxx.TW / xxxx.TWO)
  3. 對每檔股票檢查:
       a. 流動性      : 20日平均成交值 >= MIN_TURNOVER
       b. 波動度      : ADR% (20日平均 高/低-1) >= MIN_ADR
       c. 先前大漲    : 盤整前 3 個月內，從低點漲幅 >= PRIOR_MOVE
       d. 高檔盤整    : 盤整 5~40 天、深度 <= MAX_DEPTH
       e. 波動收斂    : 近5日 ADR / 盤整前段 ADR <= CONTRACTION
       f. 均線支撐    : 收盤 > MA20 且 MA10 >= MA20 (沿 10/20 日均線上漲)
       g. 量縮        : 近5日均量 / 50日均量 (加分項)
       h. 相對強度    : 1M/3M/6M 漲幅在全市場排名前 RS_TOP %
  4. 分兩類輸出:
       TRIGGERED : 今天收盤突破盤整高點且量 >= VOL_MULT 倍均量
       WATCH     : 距盤整高點 PIVOT_NEAR % 以內，明天可設「到價提醒」
  5. 附建議停損 (當日低點 / 近3日低點) 與依風險金額計算的張數

用法:
  pip install yfinance pandas requests
  python breakout_scanner.py                      # 全市場
  python breakout_scanner.py --tickers 2330 8299 3363
  python breakout_scanner.py --account 2000000 --risk 0.005
輸出: ./scan_output/breakout_YYYYMMDD.csv 與 .html

本程式只是篩選工具，不構成投資建議。
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import re
import sys
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd
import requests


# ----------------------------------------------------------------------------
# 參數 (可依台股特性自行調整)
# ----------------------------------------------------------------------------
@dataclass
class Params:
    min_price: float = 10.0          # 排除雞蛋水餃股
    min_turnover: float = 5e7        # 20日平均成交值 (NT$)，5000萬
    min_adr: float = 3.5             # ADR% 門檻 (台股有 10% 漲跌停，比美股 5% 略低)
    prior_move: float = 0.50         # 盤整前漲幅 >= 50% (心智圖寫 75%，可用 --prior-move 0.75)
    prior_lookback: int = 63         # 往前找低點的天數 (~3個月)
    base_min: int = 5                # 盤整最少天數
    base_max: int = 40               # 盤整最多天數 (~2個月)
    max_depth: float = 0.25          # 盤整區最大回檔深度 25%
    contraction: float = 0.80        # 近5日 ADR 需 <= 盤整前段 ADR * 0.8
    pivot_near: float = 0.05         # 距盤整高點 5% 內列入觀察
    vol_mult: float = 1.5            # 突破日量 >= 50日均量 1.5 倍
    rs_top: float = 0.10             # 1M/3M/6M 任一漲幅排名前 10%
    max_risk_vs_adr: float = 1.0     # 停損距離 > 1 倍 ADR 視為風險過大 (標註)


# ----------------------------------------------------------------------------
# 1. 股票清單
# ----------------------------------------------------------------------------
COMMON_STOCK = re.compile(r"^[1-9]\d{3}$")   # 4 位數、非 0 開頭 → 排除 ETF / 權證 / 特別股


GENERIC_INDUSTRY = {"電子工業", "其他", "化學生技醫療", "創新板股票", "創新版股票", "所有證券", "大盤"}
INDUSTRY_ALIAS = {"其他電子類": "其他電子業", "數位雲端類": "數位雲端", "電子通路類": "電子通路業",
                  "創新版股票": "創新板股票", "金融業": "金融保險", "生技醫療類": "生技醫療業",
                  "電子零組件": "電子零組件業", "電腦及週邊設備": "電腦及週邊設備業"}


def get_universe() -> pd.DataFrame:
    """回傳 columns: code, name, market('TW'/'TWO'), industry"""
    try:
        r = requests.get(
            "https://api.finmindtrade.com/api/v4/data",
            params={"dataset": "TaiwanStockInfo"},
            headers={"Authorization": f"Bearer {os.getenv('FINMIND_TOKEN', '')}"} if os.getenv("FINMIND_TOKEN") else None,
            timeout=30,
        )
        df = pd.DataFrame(r.json()["data"])
        df = df[df["stock_id"].str.match(COMMON_STOCK)]
        df = df[df["type"].isin(["twse", "tpex"])]
        df = df[~df["industry_category"].str.contains("ETF|ETN|指數|存託憑證|受益證券", na=False)]
        # 同一檔常有多個產業別 (例如 半導體業 + 電子工業)：優先留具體的，籠統的排最後
        df = df.assign(_generic=df["industry_category"].isin(GENERIC_INDUSTRY)).sort_values("_generic")
        df = df.drop_duplicates("stock_id")
        df["industry_category"] = df["industry_category"].replace(INDUSTRY_ALIAS)
        return pd.DataFrame({
            "code": df["stock_id"],
            "name": df["stock_name"],
            "market": df["type"].map({"twse": "TW", "tpex": "TWO"}),
            "industry": df["industry_category"],
        }).reset_index(drop=True)
    except Exception as e:  # noqa: BLE001
        print(f"[warn] FinMind 清單失敗 ({e})，改用 TWSE/TPEx OpenAPI", file=sys.stderr)

    rows = []
    for url, mkt in [
        ("https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL", "TW"),
        ("https://www.tpex.org.tw/openapi/v1/tpex_mainboard_daily_close_quotes", "TWO"),
    ]:
        try:
            data = requests.get(url, timeout=30).json()
            for d in data:
                code_key = next(k for k in d if "Code" in k)
                name_key = next((k for k in d if "Name" in k), code_key)
                if COMMON_STOCK.match(str(d[code_key])):
                    rows.append({"code": d[code_key], "name": d[name_key], "market": mkt, "industry": ""})
        except Exception as e:  # noqa: BLE001
            print(f"[warn] {url} 失敗: {e}", file=sys.stderr)
    return pd.DataFrame(rows).drop_duplicates("code").reset_index(drop=True)


# ----------------------------------------------------------------------------
# 2. 下載日K
# ----------------------------------------------------------------------------
DATA_QUALITY = {"fixed_bars": 0, "dropped_bars": 0, "stocks_fixed": 0}


def clean_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    """修正 Yahoo 台股日K常見的壞資料:
    - O/H/L/C 任一 <= 0 的列 → 刪除
    - High/Low 不包住 Open/Close → 修正
    - 單日 High/Low > 1.25 (台股漲跌停 ±10%，最大振幅約 1.22) → High/Low 改用實體 K 棒
    """
    df = df.copy()
    px = ["Open", "High", "Low", "Close"]
    bad = (df[px] <= 0).any(axis=1)
    DATA_QUALITY["dropped_bars"] += int(bad.sum())
    df = df[~bad]
    body_hi = df[["Open", "Close"]].max(axis=1)
    body_lo = df[["Open", "Close"]].min(axis=1)
    df["High"] = df[["High", "Open", "Close"]].max(axis=1)
    df["Low"] = df[["Low", "Open", "Close"]].min(axis=1)
    spike = (df["High"] / df["Low"]) > 1.25
    n = int(spike.sum())
    if n:
        df.loc[spike, "High"] = body_hi[spike]
        df.loc[spike, "Low"] = body_lo[spike]
        DATA_QUALITY["fixed_bars"] += n
        DATA_QUALITY["stocks_fixed"] += 1
    return df


def download_history(universe: pd.DataFrame, years: float = 3, chunk: int = 150,
                     progress_cb=None) -> dict[str, pd.DataFrame]:
    import yfinance as yf

    symbols = [f"{c}.{m}" for c, m in zip(universe["code"], universe["market"])]
    out: dict[str, pd.DataFrame] = {}
    for i in range(0, len(symbols), chunk):
        batch = symbols[i:i + chunk]
        print(f"  下載 {i + 1}-{i + len(batch)} / {len(symbols)}", file=sys.stderr)
        if progress_cb:
            progress_cb(i, len(symbols))
        # 注意: 用 start= 下載時 Yahoo 常常漏掉「今天」那根 K 棒 (12/9 實際發生)，
        # 所以照舊用 period 下載 (沒有 3y，抓 5y 再裁成 years 年)
        raw = yf.download(batch, period="5y", group_by="ticker", auto_adjust=True,
                          threads=True, progress=False)
        start = pd.Timestamp(dt.date.today() - dt.timedelta(days=int(365 * years) + 10))
        for s in batch:
            try:
                df = raw[s] if len(batch) > 1 else raw
                df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
                df = df[df["Volume"] > 0]
                df = df[df.index >= start]
                df = clean_ohlc(df)
                if len(df) >= 130:
                    out[s.split(".")[0]] = df
            except Exception:  # noqa: BLE001
                continue
    return out


# ----------------------------------------------------------------------------
# 3. 單檔分析
# ----------------------------------------------------------------------------
def adr_pct(df: pd.DataFrame) -> float:
    return float(((df["High"] / df["Low"]).mean() - 1) * 100)


STAGES = ["資料不足", "股價太低", "成交值不足", "ADR不足", "盤整天數不足", "盤整太深", "先前漲幅不足",
          "均線不符", "未突破/未接近高點或未收斂", "RS不足"]


def metrics(df: pd.DataFrame, p: Params) -> dict | None:
    """計算單檔所有指標 (不做篩選)。base_max / prior_lookback 會影響盤整區定義，所以要傳 p。"""
    if len(df) < 130:
        return None
    c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"]
    close = float(c.iloc[-1])
    ma10, ma20, ma50 = (c.rolling(n).mean() for n in (10, 20, 50))
    vol50 = float(v.iloc[-51:-1].mean())
    adr20 = adr_pct(df.iloc[-20:])

    # 盤整區: 以「昨天以前」近 base_max 天的最高點為盤整起點
    hist = df.iloc[:-1]
    window = hist.iloc[-p.base_max:]
    hi_pos = int(np.argmax(window["High"].values))
    base = window.iloc[hi_pos:]
    base_len = len(base)
    pivot = float(base["High"].max())
    base_low = float(base["Low"].min())
    lo_i = int(np.argmin(base["Low"].values))

    # 先前漲幅: 盤整高點前 prior_lookback 天的最低點 → 盤整高點
    hi_idx = len(hist) - len(window) + hi_pos
    pre = hist.iloc[max(0, hi_idx - p.prior_lookback):hi_idx + 1]
    prior_gain = pivot / float(pre["Low"].min()) - 1

    # 波動收斂
    recent_adr = adr_pct(hist.iloc[-5:])
    early = base.iloc[: max(3, base_len // 2)]
    early_adr = adr_pct(early) if len(early) >= 3 else adr20
    contraction = recent_adr / early_adr if early_adr > 0 else 1.0

    half = base_len // 2
    higher_lows = bool(half >= 2 and float(base["Low"].iloc[half:].min()) >= float(base["Low"].iloc[:half].min()))

    r2 = lambda x, n=2: round(float(x), n)  # noqa: E731
    return {
        "close": r2(close), "pivot": r2(pivot), "base_low": r2(base_low),
        "pivot_date": str(base.index[0].date()), "low_date": str(base.index[lo_i].date()),
        "dist": r2(pivot / close - 1, 4),                 # >0 代表還在 pivot 下方
        "base_days": base_len, "depth": r2((pivot - base_low) / pivot, 4),
        "prior_gain": r2(prior_gain, 4), "adr": r2(adr20), "turnover20": round(float((c * v).iloc[-20:].mean())),
        "contraction": r2(contraction), "higher_lows": higher_lows,
        "ma_ok": bool(close > ma20.iloc[-1] and ma10.iloc[-1] >= ma20.iloc[-1]),
        "above_ma50": bool(close > ma50.iloc[-1]),
        "vol_dryup": r2(float(v.iloc[-6:-1].mean()) / vol50) if vol50 else None,
        "vol_x": r2(float(v.iloc[-1]) / vol50) if vol50 else None,
        "low_today": r2(l.iloc[-1]), "low3": r2(l.iloc[-3:].min()),
        "ret_1m": r2(c.iloc[-1] / c.iloc[-22] - 1, 4),
        "ret_3m": r2(c.iloc[-1] / c.iloc[-64] - 1, 4),
        "ret_6m": r2(c.iloc[-1] / c.iloc[-127] - 1, 4),
    }


def extra_metrics(df: pd.DataFrame) -> dict:
    """其他起漲/起跌策略用的指標 (只算數值不做篩選，門檻在網頁端)。
    資料不夠長的欄位給 None。比率一律相對收盤價或前值，方便跨股票比較。"""
    c, o, h, l, v = df["Close"], df["Open"], df["High"], df["Low"], df["Volume"]
    n = len(df)
    close, prev = float(c.iloc[-1]), float(c.iloc[-2])

    def ma(k, shift=0):
        if n < k + shift:
            return None
        return float(c.iloc[n - k - shift:n - shift].mean())

    def r(x, d=4):
        return None if x is None or not np.isfinite(x) else round(float(x), d)

    def ratio(a, b):
        return None if a is None or b is None or b == 0 else a / b - 1

    mas = {k: ma(k) for k in (5, 10, 20, 50, 60, 150, 200)}
    vol20 = float(v.iloc[-21:-1].mean())
    vol50 = float(v.iloc[-51:-1].mean())
    out = {
        "chg": r(close / prev - 1),                                   # 今日漲跌幅
        "body": r(close / float(o.iloc[-1]) - 1),                     # 實體 (收/開-1)，>0 紅K
        "vol_x20": r(float(v.iloc[-1]) / vol20, 2) if vol20 else None,
        "vol_up": bool(v.iloc[-1] > v.iloc[-2]),
        "high_today": r(h.iloc[-1], 2),
        "high3": r(h.iloc[-3:].max(), 2),                              # 近 3 日高點 (放空停損用)
    }
    # 連續收在 50 日線之下幾天 (0 = 今天在線上)；用來判斷「剛跌破」
    if n >= 60:
        below = (c < c.rolling(50).mean()).iloc[-60:].values[::-1]
        out["below50_days"] = int(next((i for i, b in enumerate(below) if not b), len(below)))
    else:
        out["below50_days"] = None
    # --- 均線位置 (收盤相對均線) 與斜率 ---
    for k in (10, 20, 50, 60, 150, 200):
        out[f"d_ma{k}"] = r(ratio(close, mas[k]))
    out["ma50_gt_150"] = None if mas[50] is None or mas[150] is None else bool(mas[50] > mas[150])
    out["ma150_gt_200"] = None if mas[150] is None or mas[200] is None else bool(mas[150] > mas[200])
    out["ma200_slope"] = r(ratio(mas[200], ma(200, 22)))             # 200MA 近 1 個月變化
    out["ma50_slope"] = r(ratio(mas[50], ma(50, 10)))                # 50MA 近 2 週變化
    # --- 52 週高低 ---
    w = df.iloc[-250:]
    out["from_52w_low"] = r(close / float(w["Low"].min()) - 1)
    out["from_52w_high"] = r(close / float(w["High"].max()) - 1)     # <=0
    # --- Weinstein (日線近似: 150 日均線 ≈ 30 週均線；盤整區 = 前 100 天，不含今天) ---
    if n >= 192:
        rng = df.iloc[-101:-1]
        rh, rl = float(rng["High"].max()), float(rng["Low"].min())
        out["rng100_hi"] = r(rh, 2)
        out["rng100_lo"] = r(rl, 2)
        out["rng100_depth"] = r((rh - rl) / rh)
        out["d_rng100_hi"] = r(close / rh - 1)                        # >0 = 突破盤整上緣
        out["d_rng100_lo"] = r(close / rl - 1)                        # <0 = 跌破盤整下緣
        out["ma150_slope"] = r(ratio(mas[150], ma(150, 20)))          # 近 20 天
        out["ma150_slope_prev"] = r(ratio(ma(150, 20), ma(150, 40)))  # 再前 20 天
    else:
        for k in ("rng100_hi", "rng100_lo", "rng100_depth", "d_rng100_hi", "d_rng100_lo", "ma150_slope", "ma150_slope_prev"):
            out[k] = None
    out["vol_x50"] = r(float(v.iloc[-1]) / vol50, 2) if vol50 else None
    # --- O'Neil 口袋支點: 今天上漲，量 > 前 10 天下跌日的最大量 ---
    prev10 = df.iloc[-11:-1]
    down = prev10[prev10["Close"] < prev10["Close"].shift(1).fillna(prev10["Open"])]
    max_down = float(down["Volume"].max()) if len(down) else 0.0
    out["pp_vol_ratio"] = r(float(v.iloc[-1]) / max_down, 2) if max_down else 99.0
    # --- NR7 (昨天是近 7 天振幅最小) / 近 5 天平均振幅 ---
    rngs = (h - l) / c.shift(1)
    out["nr7_prev"] = bool(rngs.iloc[-2] <= rngs.iloc[-8:-1].min()) if n > 9 else None
    out["range5_prev"] = r(float(rngs.iloc[-6:-1].mean()))
    # --- TTM Squeeze: 布林(20,2) 在肯特納(20,1.5ATR) 內 ---
    def squeeze_at(end):
        cc, hh, ll = c.iloc[end - 20:end], h.iloc[end - 20:end], l.iloc[end - 20:end]
        m, sd = cc.mean(), cc.std(ddof=0)
        tr = pd.concat([hh - ll, (hh - c.shift(1).iloc[end - 20:end]).abs(), (ll - c.shift(1).iloc[end - 20:end]).abs()], axis=1).max(axis=1)
        atr = tr.mean()
        return bool(m + 2 * sd < m + 1.5 * atr and m - 2 * sd > m - 1.5 * atr)
    if n >= 30:
        out["sq_now"] = squeeze_at(n)
        out["sq_prev"] = squeeze_at(n - 1)
        out["sq_days"] = int(sum(squeeze_at(n - 1 - i) for i in range(10)))   # 前 10 天有幾天在擠壓
        mid = (float(h.iloc[-20:].max()) + float(l.iloc[-20:].min())) / 2
        out["sq_mom"] = r(close / ((mid + mas[20]) / 2) - 1)                    # 動能 >0 偏多
    else:
        out["sq_now"] = out["sq_prev"] = out["sq_mom"] = None
        out["sq_days"] = 0
    # --- 均線糾結 (昨天 5/10/20/60 均線的最大最小差 / 收盤) ---
    if n >= 62:
        prev_mas = [ma(k, 1) for k in (5, 10, 20, 60)]
        out["ma_spread_prev"] = r((max(prev_mas) - min(prev_mas)) / prev)
        out["above_all_ma"] = bool(close > max(mas[5], mas[10], mas[20], mas[60]))
    else:
        out["ma_spread_prev"], out["above_all_ma"] = None, None
    # --- 拋物線: 昨天以前 10 天的漲幅；今天是否跌破昨低 ---
    out["runup10"] = r(float(c.iloc[-2]) / float(l.iloc[-12:-2].min()) - 1)
    out["break_prev_low"] = bool(close < float(l.iloc[-2]))
    out["first_break"] = bool(close < float(l.iloc[-2]) and all(c.iloc[-6 + i] >= l.iloc[-7 + i] for i in range(5)))
    # --- 台股常見起跌: 5MA 在近 3 天內跌破 20MA、跌破季線、跌破 20 日低點 ---
    if n >= 64:
        ma5_3, ma20_3 = ma(5, 3), ma(20, 3)
        out["death_cross"] = bool(mas[5] < mas[20] and ma5_3 >= ma20_3)
        out["break_low20"] = bool(close < float(l.iloc[-21:-1].min()))
    else:
        out["death_cross"] = out["break_low20"] = None
    return out


def classify(m: dict, p: Params) -> tuple[str | None, str | None]:
    """依參數判斷: 回傳 (狀態, None) 或 (None, 被刷掉的關卡)。不含 RS (由 scan 處理)。
    docs/index.html 的 classify() 是同一套邏輯，修改時兩邊要一起改。"""
    if m["close"] < p.min_price: return None, "股價太低"                      # noqa: E701
    if m["turnover20"] < p.min_turnover: return None, "成交值不足"            # noqa: E701
    if m["adr"] < p.min_adr: return None, "ADR不足"                           # noqa: E701
    if m["base_days"] < p.base_min: return None, "盤整天數不足"               # noqa: E701
    if m["depth"] > p.max_depth: return None, "盤整太深"                       # noqa: E701
    if m["prior_gain"] < p.prior_move: return None, "先前漲幅不足"             # noqa: E701
    if not m["ma_ok"]: return None, "均線不符"                                 # noqa: E701
    if m["close"] > m["pivot"] and (m["vol_x"] or 0) >= p.vol_mult:
        return "TRIGGERED", None
    if 0 <= m["dist"] <= p.pivot_near and m["contraction"] <= p.contraction:
        return "WATCH", None
    return None, "未突破/未接近高點或未收斂"


def trade_plan(m: dict, status: str, p: Params) -> dict:
    if status == "TRIGGERED":
        entry, stop = m["close"], m["low_today"]          # 當日低點
    else:
        entry, stop = m["pivot"] * 1.001, m["low3"]       # 突破 pivot 一檔進場，近3日低點
    risk_pct = (entry - stop) / entry * 100
    return {"entry": round(entry, 2), "stop": round(stop, 2), "risk_%": round(risk_pct, 2),
            "risk_ok": bool(risk_pct <= m["adr"] * p.max_risk_vs_adr)}


def analyze(df: pd.DataFrame, p: Params, diag: dict | None = None) -> dict | None:
    """回傳分析結果 dict；不符合條件回傳 None。diag 會記錄被哪一關刷掉"""
    m = metrics(df, p)
    stage = "資料不足" if m is None else None
    status = None
    if m is not None:
        status, stage = classify(m, p)
    if stage:
        if diag is not None:
            diag[stage] = diag.get(stage, 0) + 1
            if stage == "盤整太深":
                diag["_ctx"] = {k: m[k] for k in ("close", "pivot", "pivot_date", "base_low", "low_date", "depth")}
        return None
    plan = trade_plan(m, status, p)
    return {
        "status": status, "close": m["close"], "pivot": m["pivot"],
        "dist_to_pivot_%": round(m["dist"] * 100, 2), **plan,
        "ADR_%": m["adr"], "prior_gain_%": round(m["prior_gain"] * 100, 1),
        "base_days": m["base_days"], "base_depth_%": round(m["depth"] * 100, 1),
        "contraction": m["contraction"], "higher_lows": m["higher_lows"],
        "vol_dryup": m["vol_dryup"], "vol_today_x": m["vol_x"], "above_ma50": m["above_ma50"],
        "turnover20_億": round(m["turnover20"] / 1e8, 2),
        "ret_1m": m["ret_1m"], "ret_3m": m["ret_3m"], "ret_6m": m["ret_6m"],
    }


def rs_table(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """全市場 1M/3M/6M 漲幅百分位 (0~1，越大越強)"""
    rows = {}
    for code, df in data.items():
        c = df["Close"]
        if len(c) >= 127:
            rows[code] = {"r1": c.iloc[-1] / c.iloc[-22] - 1,
                          "r3": c.iloc[-1] / c.iloc[-64] - 1,
                          "r6": c.iloc[-1] / c.iloc[-127] - 1}
    t = pd.DataFrame.from_dict(rows, orient="index")
    return t.rank(pct=True)


# ----------------------------------------------------------------------------
# 4. 主流程
# ----------------------------------------------------------------------------
def scan(universe: pd.DataFrame, data: dict[str, pd.DataFrame], p: Params,
         account: float, risk: float, diag: dict | None = None) -> pd.DataFrame:
    rs = rs_table(data)
    info = universe.set_index("code")
    results = []
    for code, df in data.items():
        before = dict(diag) if diag is not None else None
        r = analyze(df, p, diag)
        if diag is not None and r is None and diag.get("盤整太深", 0) > (before or {}).get("盤整太深", 0):
            samples = diag.setdefault("_depth_samples", [])
            if len(samples) < 15:
                samples.append({"code": code, **diag.get("_ctx", {})})
        if r is None:
            continue
        if code in rs.index:
            best_rs = float(rs.loc[code].max())
            if best_rs < 1 - p.rs_top:
                if diag is not None:
                    diag["RS不足"] = diag.get("RS不足", 0) + 1
                continue
            r["RS_pct"] = round(best_rs * 100, 1)
        r["code"] = code
        r["name"] = info.loc[code, "name"] if code in info.index else ""
        r["industry"] = info.loc[code, "industry"] if code in info.index else ""
        # 部位大小: 每筆最多虧 account*risk
        per_share_risk = r["entry"] - r["stop"]
        shares = int(account * risk / per_share_risk) if per_share_risk > 0 else 0
        shares = min(shares, int(account * 0.25 / r["entry"]))   # 單檔上限 25% 資金
        r["shares"] = shares
        r["張"] = round(shares / 1000, 2)
        results.append(r)

    if not results:
        return pd.DataFrame()
    out = pd.DataFrame(results)
    # 排序: 已觸發優先，其次收斂程度越好、距 pivot 越近
    out["_s"] = (out["status"] == "TRIGGERED").astype(int)
    out = out.sort_values(["_s", "contraction", "dist_to_pivot_%"], ascending=[False, True, True]).drop(columns="_s")
    front = ["status", "code", "name", "industry", "close", "pivot", "dist_to_pivot_%", "entry", "stop",
             "risk_%", "risk_ok", "張", "ADR_%", "prior_gain_%", "base_days", "base_depth_%",
             "contraction", "higher_lows", "vol_dryup", "vol_today_x", "RS_pct", "turnover20_億"]
    return out[[c for c in front if c in out.columns]]


def write_html(df: pd.DataFrame, path: str, date: str) -> None:
    def link(code):
        return f'<a href="https://tw.tradingview.com/chart/?symbol=TWSE:{code}" target="_blank">{code}</a>'
    d = df.copy()
    d["code"] = d["code"].map(link)
    html = d.to_html(index=False, escape=False, border=0)
    page = f"""<!doctype html><html lang="zh-Hant"><meta charset="utf-8">
<title>突破掃描 {date}</title>
<style>body{{font-family:-apple-system,'PingFang TC',sans-serif;margin:24px}}
table{{border-collapse:collapse;font-size:13px}}th,td{{padding:4px 8px;border-bottom:1px solid #ddd;text-align:right}}
th{{background:#f4f4f4;position:sticky;top:0}}</style>
<h2>台股突破型態掃描 — {date}</h2>
<p>TRIGGERED = 今日放量突破盤整高點；WATCH = 距高點 5% 內且波動收斂，可設到價提醒。僅供篩選，非投資建議。</p>
{html}</html>"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(page)


def notify_telegram(df: pd.DataFrame, date: str) -> None:
    """選用: 設定環境變數 TG_BOT_TOKEN / TG_CHAT_ID 即推播 (LINE Notify 已於 2025/3 停止服務)"""
    token, chat = os.getenv("TG_BOT_TOKEN"), os.getenv("TG_CHAT_ID")
    if not (token and chat) or df.empty:
        return
    lines = [f"📈 突破掃描 {date}"]
    for _, r in df.head(20).iterrows():
        lines.append(f"{r['status'][:4]} {r['code']} {r['name']} 收{r['close']} 高點{r['pivot']} "
                     f"停損{r['stop']}({r['risk_%']}%)")
    requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                  data={"chat_id": chat, "text": "\n".join(lines)}, timeout=15)


def main() -> None:
    ap = argparse.ArgumentParser(description="台股 Qullamaggie 突破型態掃描")
    ap.add_argument("--tickers", nargs="*", help="只掃指定代號 (預設全市場)")
    ap.add_argument("--account", type=float, default=1_000_000, help="帳戶資金 NT$")
    ap.add_argument("--risk", type=float, default=0.005, help="每筆最大虧損佔資金比例 (預設 0.5%%)")
    ap.add_argument("--prior-move", type=float, help="先前漲幅門檻，例 0.75")
    ap.add_argument("--min-adr", type=float, help="ADR%% 門檻")
    ap.add_argument("--outdir", default="scan_output")
    a = ap.parse_args()

    p = Params()
    if a.prior_move is not None:
        p.prior_move = a.prior_move
    if a.min_adr is not None:
        p.min_adr = a.min_adr

    print("取得股票清單...", file=sys.stderr)
    uni = get_universe()
    if a.tickers:
        uni = uni[uni["code"].isin(a.tickers)]
    print(f"共 {len(uni)} 檔，下載日K...", file=sys.stderr)
    data = download_history(uni)
    print(f"有效資料 {len(data)} 檔，分析中...", file=sys.stderr)

    res = scan(uni, data, p, a.account, a.risk)
    date = dt.date.today().strftime("%Y%m%d")
    os.makedirs(a.outdir, exist_ok=True)
    if res.empty:
        print("今天沒有符合條件的標的。")
        return
    csv = os.path.join(a.outdir, f"breakout_{date}.csv")
    res.to_csv(csv, index=False, encoding="utf-8-sig")
    write_html(res, os.path.join(a.outdir, f"breakout_{date}.html"), date)
    notify_telegram(res, date)
    with pd.option_context("display.max_rows", 100, "display.width", 200):
        print(res[["status", "code", "name", "close", "pivot", "dist_to_pivot_%", "stop", "risk_%", "張",
                   "prior_gain_%", "base_days", "contraction"]].to_string(index=False))
    print(f"\n輸出: {csv}")


if __name__ == "__main__":
    main()
