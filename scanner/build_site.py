#!/usr/bin/env python3
"""
GitHub Actions 每日執行: 掃描全市場 → 產生 docs/data/*.json 給 GitHub Pages 靜態網頁讀取

輸出:
  docs/data/latest.json            今日結果 (同 history/YYYYMMDD.json)
  docs/data/history/YYYYMMDD.json  每日結果存檔
  docs/data/index.json             可選日期清單
  docs/data/charts/<code>.json     入選股票近 140 天日K + 均線 (每天覆蓋)

環境變數:
  FORCE=1   非交易日 (最新K棒不是今天) 也照樣輸出
"""
from __future__ import annotations

import datetime as dt
import json
import os
import shutil
import sys
from dataclasses import asdict, fields
from zoneinfo import ZoneInfo

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import breakout_scanner as bs  # noqa: E402
import tw_data  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.path.join(ROOT, "docs", "data")
TZ = ZoneInfo("Asia/Taipei")
MIN_VALID = int(os.getenv("MIN_VALID", 300))
FLOOR_PRICE = 5            # 網頁可篩選範圍的最低股價
FLOOR_TURNOVER = 1e7       # 網頁可篩選範圍的最低 20 日均成交值 (1000 萬)
INSTI_DAYS = 5              # 抓近幾個交易日的法人買賣超
MAX_CHARTS = 80
MAX_EXTRA_CHARTS = 120     # 其他策略訊號股再多產生幾檔 K 線圖
FULL_DAYS = 20             # 最近幾天的歷史保留全部股票指標 (網頁可改條件)            # 每天最多產生幾檔 K 線圖 (其餘連到 TradingView)   # 有效下載檔數低於此值視為 Yahoo 被擋，不覆蓋結果


def load_params() -> tuple[bs.Params, dict]:
    with open(os.path.join(ROOT, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    p = bs.Params()
    for fld in fields(bs.Params):
        if fld.name in cfg:
            setattr(p, fld.name, type(getattr(p, fld.name))(cfg[fld.name]))
    return p, cfg


def chart_json(df: pd.DataFrame) -> dict:
    d = df.copy()
    for n in (10, 20, 50):
        d[f"ma{n}"] = d["Close"].rolling(n).mean()
    d = d.iloc[-140:]
    t = [i.strftime("%Y-%m-%d") for i in d.index]
    r2 = lambda x: round(float(x), 2)  # noqa: E731
    return {
        "bars": [[t[k], r2(r.Open), r2(r.High), r2(r.Low), r2(r.Close), int(r.Volume)]
                 for k, r in enumerate(d.itertuples())],
        "ma": {f"ma{n}": [[t[k], r2(x)] for k, x in enumerate(d[f"ma{n}"]) if pd.notna(x)] for n in (10, 20, 50)},
    }


def market_index() -> dict:
    """加權指數 ^TWII、櫃買指數 ^TWOII 的位置 (相對 20/50/200 日線)。失敗回傳 {}，不影響掃描。"""
    if os.getenv("SKIP_TW_DATA") == "1":
        return {}
    out = {}
    try:
        import yfinance as yf
        raw = yf.download(["^TWII", "^TWOII"], period="1y", group_by="ticker", auto_adjust=True, progress=False)
        for sym, name in (("^TWII", "加權"), ("^TWOII", "櫃買")):
            try:
                c = raw[sym]["Close"].dropna()
                if len(c) < 60:
                    continue
                ma = lambda n, k=0: float(c.iloc[len(c) - n - k:len(c) - k].mean())  # noqa: E731
                last = float(c.iloc[-1])
                out[name] = {
                    "date": str(c.index[-1].date()), "close": round(last, 2),
                    "chg": round(last / float(c.iloc[-2]) - 1, 4),
                    "d_ma20": round(last / ma(20) - 1, 4), "d_ma50": round(last / ma(50) - 1, 4),
                    "d_ma200": round(last / ma(200) - 1, 4) if len(c) >= 200 else None,
                    "ma20_up": bool(ma(20) > ma(20, 5)), "ma50_up": bool(ma(50) > ma(50, 5)),
                }
            except Exception as e:  # noqa: BLE001
                print(f"  [index] {sym} 失敗: {e}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"  [index] 指數下載失敗: {e}", flush=True)
    print(f"  大盤指數: {list(out)}", flush=True)
    return out


def write_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))


def main() -> int:
    p, cfg = load_params()
    now = dt.datetime.now(TZ)

    print("取得股票清單…", flush=True)
    uni = bs.get_universe()
    print(f"  {len(uni)} 檔；下載日K…", flush=True)
    data = bs.download_history(uni)
    print(f"  有效 {len(data)} 檔", flush=True)
    if len(data) < MIN_VALID:
        print(f"::error::有效資料只有 {len(data)} 檔 (< {MIN_VALID})，可能被 Yahoo 限流，保留舊結果", flush=True)
        return 1

    last_bar = max(df.index[-1] for df in data.values()).date()
    if last_bar != now.date() and os.getenv("FORCE") != "1":
        print(f"最新K棒是 {last_bar}，今天 {now.date()} 非交易日或資料未更新，略過。", flush=True)
        return 0

    diag: dict = {}
    res = bs.scan(uni, data, p, account=1e9, risk=0.01, diag=diag)   # 張數改在網頁端依個人資金計算
    funnel = [{"stage": k, "dropped": diag.get(k, 0)} for k in bs.STAGES]
    print("資料修正:", bs.DATA_QUALITY, flush=True)
    print("篩選漏斗:", ", ".join(f"{f['stage']} -{f['dropped']}" for f in funnel), flush=True)
    res = res.drop(columns=[c for c in ("張", "shares") if c in res.columns], errors="ignore")
    rows = [] if res.empty else res.astype(object).where(res.notna(), None).to_dict("records")

    # --- 給網頁即時篩選用: 所有「基本流動性」股票的指標 (欄位式存放以縮小檔案) ---
    rs = bs.rs_table(data)
    info = uni.set_index("code")
    stocks = []
    for code, df in data.items():
        m = bs.metrics(df, p)
        if m is None or m["close"] < FLOOR_PRICE or m["turnover20"] < FLOOR_TURNOVER:
            continue
        m.update(bs.extra_metrics(df))
        m["rs"] = round(float(rs.loc[code].max()), 4) if code in rs.index else 0.0
        m["code"] = code
        m["name"] = str(info.loc[code, "name"]) if code in info.index else ""
        m["industry"] = str(info.loc[code, "industry"]) if code in info.index else ""
        m["market"] = str(info.loc[code, "market"]) if code in info.index else ""
        stocks.append(m)
    # --- 籌碼與營收 (best-effort) ---
    if os.getenv("SKIP_TW_DATA") != "1":
        ref = max(data.values(), key=len)
        dates = [d.date() for d in ref.index[-INSTI_DAYS:]]
        insti = tw_data.institutional(dates)
        rev = tw_data.monthly_revenue()
    else:
        insti, rev = {}, {}
        tw_data.STATUS.update(institutional="略過", revenue="略過")
    for m in stocks:
        it = insti.get(m["code"])
        shares20 = m["turnover20"] / m["close"] if m["close"] else 0      # 20 日均量 (股)
        if it:
            tr = [x for x in it["trust"] if x is not None]
            m["trust_streak"] = tw_data.streak(it["trust"])
            m["trust_lots"] = round((it["trust"][-1] or 0) / 1000)        # 今日投信買賣超 (張)
            m["trust5_pct"] = round(sum(tr) / (shares20 * len(tr)), 4) if tr and shares20 else None
            m["foreign_streak"] = tw_data.streak(it["foreign"])
            m["foreign_lots"] = round((it["foreign"][-1] or 0) / 1000)
        else:
            m["trust_streak"] = m["trust_lots"] = m["trust5_pct"] = m["foreign_streak"] = m["foreign_lots"] = None
        rv = rev.get(m["code"], {})
        m["rev_yoy"], m["rev_mom"] = rv.get("rev_yoy"), rv.get("rev_mom")
    rev_month = next((v["rev_month"] for v in rev.values() if v.get("rev_month")), None)

    cols = list(stocks[0].keys()) if stocks else []
    print(f"  網頁可篩選股票 {len(stocks)} 檔", flush=True)

    day = last_bar.strftime("%Y%m%d")
    payload = {
        "date": last_bar.isoformat(),
        "generated_at": now.strftime("%Y-%m-%d %H:%M"),
        "universe": len(uni), "valid": len(data),
        "params": asdict(p),
        "funnel": funnel,
        "market": market_index(),
        "tw_data": {**tw_data.STATUS, "rev_month": rev_month, "insti_days": INSTI_DAYS},
        "data_quality": dict(bs.DATA_QUALITY),
        "depth_samples": diag.get("_depth_samples", []),
        "rows": rows,
        "stock_cols": cols,
        "stocks": [[m[c] for c in cols] for m in stocks],
    }
    write_json(os.path.join(DATA, "history", f"{day}.json"), payload)
    write_json(os.path.join(DATA, "latest.json"), payload)

    # 日K圖: 每天覆蓋
    cdir = os.path.join(DATA, "charts")
    shutil.rmtree(cdir, ignore_errors=True)
    chart_codes = {r["code"] for r in rows}
    loose = sorted((m for m in stocks if m["adr"] >= 2 and m["base_days"] >= 1 and m["depth"] <= 0.45
                    and m["prior_gain"] >= 0.25 and m["ma_ok"] and m["dist"] <= 0.15),
                   key=lambda m: -m["rs"])
    for m in loose:
        if len(chart_codes) >= MAX_CHARTS:
            break
        chart_codes.add(m["code"])
    # 其他策略常見的訊號股: 放量大漲大跌、突破/跌破 100 日盤整、擠壓剛釋放、均線糾結
    def notable(m):
        g = lambda k: m.get(k)  # noqa: E731
        return ((g("vol_x20") or 0) >= 2 and abs(g("chg") or 0) >= 0.04) \
            or (g("d_rng100_hi") or -1) > 0 or (g("d_rng100_lo") or 1) < 0 \
            or (g("sq_prev") and not g("sq_now")) or (g("ma_spread_prev") or 1) <= 0.03 \
            or (g("pp_vol_ratio") or 0) >= 1 and (g("chg") or 0) > 0 and abs(g("d_ma10") or 1) <= 0.03 \
            or (g("trust_streak") or 0) >= 3
    extra = sorted((m for m in stocks if m["code"] not in chart_codes and notable(m)), key=lambda m: -m["turnover20"])
    for m in extra[:MAX_EXTRA_CHARTS]:
        chart_codes.add(m["code"])
    for code in chart_codes:
        write_json(os.path.join(cdir, f"{code}.json"), chart_json(data[code]))
    print(f"  K線圖 {len(chart_codes)} 檔", flush=True)

    # 歷史清單 + 清除過舊
    hdir = os.path.join(DATA, "history")
    files = sorted(f for f in os.listdir(hdir) if f.endswith(".json"))
    keep = int(cfg.get("keep_history_days", 120))
    for f in files[:-keep]:
        os.remove(os.path.join(hdir, f))
    files = files[-keep:]
    # 超過 FULL_DAYS 天的歷史只留預設結果，拿掉全部股票的指標以控制 repo 大小
    for f in files[:-FULL_DAYS]:
        fp = os.path.join(hdir, f)
        with open(fp, encoding="utf-8") as fh:
            j = json.load(fh)
        if "stocks" in j:
            j.pop("stocks"); j.pop("stock_cols", None)
            write_json(fp, j)
    idx = []
    for f in reversed(files):
        with open(os.path.join(hdir, f), encoding="utf-8") as fh:
            j = json.load(fh)
        idx.append({"date": j["date"], "file": f,
                    "triggered": sum(r["status"] == "TRIGGERED" for r in j["rows"]),
                    "watch": sum(r["status"] == "WATCH" for r in j["rows"])})
    write_json(os.path.join(DATA, "index.json"), idx)

    t = sum(r["status"] == "TRIGGERED" for r in rows)
    print(f"完成 {last_bar}: 突破 {t} 檔、觀察 {len(rows) - t} 檔", flush=True)
    bs.notify_telegram(res, day)
    return 0


if __name__ == "__main__":
    sys.exit(main())
