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
        df = df.drop_duplicates("stock_id")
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


def download_history(universe: pd.DataFrame, period: str = "1y", chunk: int = 150,
                     progress_cb=None) -> dict[str, pd.DataFrame]:
    import yfinance as yf

    symbols = [f"{c}.{m}" for c, m in zip(universe["code"], universe["market"])]
    out: dict[str, pd.DataFrame] = {}
    for i in range(0, len(symbols), chunk):
        batch = symbols[i:i + chunk]
        print(f"  下載 {i + 1}-{i + len(batch)} / {len(symbols)}", file=sys.stderr)
        if progress_cb:
            progress_cb(i, len(symbols))
        raw = yf.download(batch, period=period, group_by="ticker", auto_adjust=True,
                          threads=True, progress=False)
        for s in batch:
            try:
                df = raw[s] if len(batch) > 1 else raw
                df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
                df = df[df["Volume"] > 0]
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
