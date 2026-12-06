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

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.path.join(ROOT, "docs", "data")
TZ = ZoneInfo("Asia/Taipei")
MIN_VALID = int(os.getenv("MIN_VALID", 300))   # 有效下載檔數低於此值視為 Yahoo 被擋，不覆蓋結果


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
    order = ["資料不足", "股價太低", "成交值不足", "ADR不足", "盤整天數不足", "盤整太深", "先前漲幅不足",
             "均線不符", "未突破/未接近高點或未收斂", "RS不足"]
    funnel = [{"stage": k, "dropped": diag.get(k, 0)} for k in order]
    print("篩選漏斗:", ", ".join(f"{f['stage']} -{f['dropped']}" for f in funnel), flush=True)
    res = res.drop(columns=[c for c in ("張", "shares") if c in res.columns], errors="ignore")
    rows = [] if res.empty else res.astype(object).where(res.notna(), None).to_dict("records")

    day = last_bar.strftime("%Y%m%d")
    payload = {
        "date": last_bar.isoformat(),
        "generated_at": now.strftime("%Y-%m-%d %H:%M"),
        "universe": len(uni), "valid": len(data),
        "params": asdict(p),
        "funnel": funnel,
        "rows": rows,
    }
    write_json(os.path.join(DATA, "history", f"{day}.json"), payload)
    write_json(os.path.join(DATA, "latest.json"), payload)

    # 日K圖: 每天覆蓋
    cdir = os.path.join(DATA, "charts")
    shutil.rmtree(cdir, ignore_errors=True)
    for r in rows:
        write_json(os.path.join(cdir, f"{r['code']}.json"), chart_json(data[r["code"]]))

    # 歷史清單 + 清除過舊
    hdir = os.path.join(DATA, "history")
    files = sorted(f for f in os.listdir(hdir) if f.endswith(".json"))
    keep = int(cfg.get("keep_history_days", 120))
    for f in files[:-keep]:
        os.remove(os.path.join(hdir, f))
    files = files[-keep:]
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
