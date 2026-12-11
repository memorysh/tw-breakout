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
import sectors  # noqa: E402
import replay  # noqa: E402
import notify  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.path.join(ROOT, "docs", "data")
TZ = ZoneInfo("Asia/Taipei")
MIN_VALID = int(os.getenv("MIN_VALID", 300))
FLOOR_PRICE = 5            # 網頁可篩選範圍的最低股價
FLOOR_TURNOVER = 1e7       # 網頁可篩選範圍的最低 20 日均成交值 (1000 萬)
INSTI_DAYS = 5              # 抓近幾個交易日的法人買賣超
CHART_DIR = os.getenv("CHART_DIR", os.path.join(ROOT, "chart_out"))   # 全部個股 K 線圖 (推到 charts 分支)
FULL_DAYS = 20             # 最近幾天的歷史保留全部股票指標 (網頁可改條件)            # 每天最多產生幾檔 K 線圖 (其餘連到 TradingView)   # 有效下載檔數低於此值視為 Yahoo 被擋，不覆蓋結果


def load_params() -> tuple[bs.Params, dict]:
    with open(os.path.join(ROOT, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    p = bs.Params()
    for fld in fields(bs.Params):
        if fld.name in cfg:
            setattr(p, fld.name, type(getattr(p, fld.name))(cfg[fld.name]))
    return p, cfg


SIG_SHORT = {"qm": "卡", "minervini": "M", "wein_up": "W↑", "pocket": "口", "burst": "爆", "squeeze": "擠",
             "maconv": "糾", "wein_down": "W↓", "min_fail": "破50", "parabolic": "拋", "tw_down": "跌"}


def chart_json(df: pd.DataFrame, sig: list | None = None) -> dict:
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
        # 歷史回放: 圖上範圍內出現過的策略訊號 [日期, 策略, 狀態]
        "sig": [[x[0].strftime("%Y-%m-%d"), x[1], x[2]] for x in (sig or []) if x[0] >= d.index[0]],
    }


def market_index(data: dict | None = None, uni: pd.DataFrame | None = None) -> dict:
    """加權指數 ^TWII、櫃買指數 ^TWOII 的位置 (相對 20/50/200 日線)。失敗回傳 {}，不影響掃描。"""
    out = {}
    try:
        if os.getenv("SKIP_TW_DATA") == "1":
            raise RuntimeError("測試模式略過下載")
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
    # 備援: Yahoo 沒有櫃買指數時，用上櫃股票自己算等權指數 (名稱標明「等權」)
    if "櫃買" not in out and data and uni is not None:
        try:
            codes = [c for c in uni.loc[uni["market"] == "TWO", "code"] if c in data]
            ref = max(data.values(), key=len).index[-260:]
            ret = pd.DataFrame({c: data[c]["Close"] for c in codes}).reindex(ref).pct_change(fill_method=None).clip(-0.11, 0.11)
            c = 100 * (1 + ret.mean(axis=1, skipna=True).fillna(0)).cumprod()
            ma = lambda n, k=0: float(c.iloc[len(c) - n - k:len(c) - k].mean())  # noqa: E731
            last = float(c.iloc[-1])
            out["櫃買(等權)"] = {"date": str(c.index[-1].date()), "close": round(last, 2), "chg": round(last / float(c.iloc[-2]) - 1, 4),
                               "d_ma20": round(last / ma(20) - 1, 4), "d_ma50": round(last / ma(50) - 1, 4), "d_ma200": None,
                               "ma20_up": bool(ma(20) > ma(20, 5)), "ma50_up": bool(ma(50) > ma(50, 5))}
        except Exception as e:  # noqa: BLE001
            print(f"  [index] 櫃買等權備援失敗: {e}", flush=True)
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

    # 資料日 = 「最多股票」的最後一根 K 棒日期 (不能用 max：少數幾檔先有新K棒會讓整份被誤標成新日期)
    from collections import Counter
    ends = Counter(df.index[-1].date() for df in data.values())
    newest = max(ends)
    last_bar, n_last = ends.most_common(1)[0]
    if newest != last_bar:
        print(f"::warning::只有 {ends[newest]} 檔有 {newest} 的K棒，多數 ({n_last} 檔) 停在 {last_bar}，以 {last_bar} 為資料日", flush=True)
    # 只保留最後一根到資料日的股票，避免同一份結果混到不同日期
    data = {c: (df[df.index.date <= last_bar] if df.index[-1].date() > last_bar else df) for c, df in data.items()}
    # 防呆: Yahoo 半夜常常暫時拿掉最新一天的K棒 (12/10、12/12 凌晨手動重掃都發生)，
    # 抓到的資料比網站上已有的還舊時，不覆蓋任何東西 (FORCE 也一樣)
    hdir0 = os.path.join(DATA, "history")
    have = sorted(f[:8] for f in os.listdir(hdir0) if f[:8].isdigit()) if os.path.isdir(hdir0) else []
    if have and last_bar.strftime("%Y%m%d") < have[-1] and os.getenv("ALLOW_OLDER") != "1":
        print(f"::warning::這次抓到的資料只到 {last_bar}，比網站上已有的 {have[-1]} 還舊 (Yahoo 暫時缺資料)，"
              f"不覆蓋，請晚點再重新掃描。", flush=True)
        return 0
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

    sector_list = sectors.sector_stats(stocks, data, cfg.get("themes"))
    print(f"  類股/族群 {len(sector_list)} 個", flush=True)

    cols = list(stocks[0].keys()) if stocks else []
    print(f"  網頁可篩選股票 {len(stocks)} 檔", flush=True)

    # --- 歷史回放: 用預設參數把每天的策略訊號重算一遍 (best-effort，失敗不影響掃描) ---
    rp = {"signals": {}, "today": {}}
    replay_info = {"ok": False}
    if os.getenv("SKIP_REPLAY") != "1":
        try:
            t0 = dt.datetime.now()
            rp = replay.replay_all(data, asdict(p))
            n = sum(len(v) for v in rp["signals"].values())
            first = min((x[0] for v in rp["signals"].values() for x in v), default=None)
            replay_info = {"ok": True, "signals": n, "stocks": len(rp["signals"]),
                           "from": first.strftime("%Y-%m-%d") if first is not None else None,
                           "dedup_days": replay.DEDUP_DAYS, "seconds": round((dt.datetime.now() - t0).total_seconds())}
            print(f"  歷史回放 {n} 筆訊號 ({replay_info['seconds']} 秒)", flush=True)
        except Exception as e:  # noqa: BLE001
            replay_info = {"ok": False, "error": str(e)[:200]}
            print(f"::warning::歷史回放失敗: {e}", flush=True)

    day = last_bar.strftime("%Y%m%d")
    payload = {
        "date": last_bar.isoformat(),
        "generated_at": now.strftime("%Y-%m-%d %H:%M"),
        "universe": len(uni), "valid": len(data),
        "params": asdict(p),
        "funnel": funnel,
        "market": market_index(data, uni),
        "sectors": sector_list,
        "sector_dates": sectors.sector_dates(data),
        "tw_data": {**tw_data.STATUS, "rev_month": rev_month, "insti_days": INSTI_DAYS},
        "data_quality": dict(bs.DATA_QUALITY),
        "depth_samples": diag.get("_depth_samples", []),
        "rows": rows,
        "replay": replay_info,
        "replay_today": rp.get("today", {}),
        "stock_cols": cols,
        "stocks": [[m[c] for c in cols] for m in stocks],
    }
    write_json(os.path.join(DATA, "history", f"{day}.json"), payload)
    write_json(os.path.join(DATA, "latest.json"), payload)

    # 日K圖: 每天覆蓋
    # K 線圖: 網頁上所有可篩選的股票都產生，寫到 CHART_DIR (不進 main 分支)，
    # 由 workflow 推到獨立的 charts 分支 (每天覆蓋、不留歷史)，網頁從 raw.githubusercontent.com 讀取。
    shutil.rmtree(os.path.join(DATA, "charts"), ignore_errors=True)    # 舊版放在 docs 的圖一併清掉
    shutil.rmtree(CHART_DIR, ignore_errors=True)
    os.makedirs(CHART_DIR, exist_ok=True)
    chart_codes = {m["code"] for m in stocks} | {r["code"] for r in rows}
    # 今天成立的訊號一定標在圖上 (去重會把「連續好幾天都成立」的後面幾天拿掉)
    last_ts = pd.Timestamp(last_bar)
    for sid, codes in rp.get("today", {}).items():
        for c in codes:
            lst = rp["signals"].setdefault(c, [])
            if not any(x[0] == last_ts and x[1] == sid for x in lst):
                lst.append((last_ts, sid, "CONT"))      # CONT = 延續中的訊號 (前幾天已出現過)
    for code in chart_codes:
        write_json(os.path.join(CHART_DIR, f"{code}.json"), chart_json(data[code], rp["signals"].get(code)))
    write_json(os.path.join(CHART_DIR, "_meta.json"), {"date": last_bar.isoformat(), "count": len(chart_codes)})
    print(f"  K線圖 {len(chart_codes)} 檔 → {CHART_DIR}", flush=True)
    if rp["signals"]:   # 完整訊號清單 (3 年) 給之後的成效統計用
        write_json(os.path.join(CHART_DIR, "_signals.json"), {
            "date": last_bar.isoformat(), "dedup_days": replay.DEDUP_DAYS, "defaults": replay.DEFAULTS,
            "signals": {c: [[x[0].strftime("%Y-%m-%d"), x[1], x[2]] for x in v if x[2] != "CONT"] for c, v in rp["signals"].items()}})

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
            for g in j.get("sectors", []):
                g.pop("series", None)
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
    # 手機推播: 今天各策略訊號 + 進場/停損/張數 (Telegram)
    try:
        ncfg = {**cfg.get("notify", {}), "vol_mult": p.vol_mult}
        msg = notify.build_message(last_bar.isoformat(), rp.get("today", {}), stocks, payload["market"], ncfg)
        if os.getenv("NOTIFY_PREVIEW"):
            print(msg)
        notify.send(msg)
    except Exception as e:  # noqa: BLE001
        print(f"::warning::推播訊息產生失敗: {e}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
