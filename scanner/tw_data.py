"""
台股籌碼與營收資料 (best-effort：任何來源失敗都只記錄，不中斷掃描)

  institutional(dates) → {code: {"trust": [近N日投信買賣超(股)...], "foreign": [...]}}
  monthly_revenue()    → {code: {"rev_yoy": %, "rev_mom": %, "rev_month": "11510"}}

來源:
  上市 投信/外資  TWSE T86          https://www.twse.com.tw/rwd/zh/fund/T86
  上櫃 投信/外資  TPEx 三大法人日報  https://www.tpex.org.tw/www/zh-tw/insti/dailyTrade
  上市 月營收     TWSE OpenAPI       https://openapi.twse.com.tw/v1/opendata/t187ap05_L
  上櫃 月營收     TPEx OpenAPI       https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap05_O
欄位一律用名稱關鍵字找，避免交易所改欄位順序就壞掉。
"""
from __future__ import annotations

import datetime as dt
import re
import sys
import time

import requests

UA = {"User-Agent": "Mozilla/5.0 (tw-breakout scanner; +https://github.com)"}
STATUS: dict = {"institutional": "未執行", "revenue": "未執行"}


def _log(msg: str) -> None:
    print(f"  [tw_data] {msg}", file=sys.stderr, flush=True)


def _num(x) -> float | None:
    if x is None:
        return None
    s = str(x).replace(",", "").replace("%", "").strip()
    if s in ("", "-", "--", "N/A"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _find(fields: list[str], *must: str, avoid: str | None = None) -> int | None:
    for i, f in enumerate(fields):
        if all(m in f for m in must) and (avoid is None or avoid not in f):
            return i
    return None


def _table(j: dict) -> tuple[list[str], list[list]]:
    """從交易所 JSON 找出 (欄位, 資料列)。TWSE: fields/data；TPEx 新版: tables[0]."""
    if isinstance(j, dict):
        if "fields" in j and "data" in j:
            return j["fields"], j["data"]
        for t in j.get("tables", []) or []:
            if t.get("fields") and t.get("data"):
                return t["fields"], t["data"]
    return [], []


def _parse_insti(fields, rows) -> dict:
    ic = _find(fields, "代號")
    it = _find(fields, "投信", "買賣超")
    ifo = _find(fields, "外陸資", "買賣超") or _find(fields, "外資", "買賣超", avoid="自營商買")
    out = {}
    if ic is None or it is None:
        return out
    for r in rows:
        code = str(r[ic]).strip()
        if re.fullmatch(r"[1-9]\d{3}", code):
            out[code] = (_num(r[it]) or 0.0, _num(r[ifo]) if ifo is not None else None)
    return out


def _twse_day(d: dt.date) -> dict:
    r = requests.get("https://www.twse.com.tw/rwd/zh/fund/T86",
                     params={"date": d.strftime("%Y%m%d"), "selectType": "ALLBUT0999", "response": "json"},
                     headers=UA, timeout=30)
    return _parse_insti(*_table(r.json()))


def _tpex_day(d: dt.date) -> dict:
    r = requests.get("https://www.tpex.org.tw/www/zh-tw/insti/dailyTrade",
                     params={"type": "Daily", "sect": "EW", "date": d.strftime("%Y/%m/%d"), "response": "json"},
                     headers=UA, timeout=30)
    return _parse_insti(*_table(r.json()))


def institutional(dates: list[dt.date]) -> dict:
    """dates: 由舊到新的交易日。回傳每檔股票在這些日子的投信/外資買賣超(股)。"""
    days: list[dict] = []
    ok_twse = ok_tpex = 0
    for d in dates:
        merged: dict = {}
        for name, fn in (("TWSE", _twse_day), ("TPEx", _tpex_day)):
            try:
                part = fn(d)
                merged.update(part)
                if part:
                    ok_twse += name == "TWSE"
                    ok_tpex += name == "TPEx"
                else:
                    _log(f"{name} {d} 沒有資料")
            except Exception as e:  # noqa: BLE001
                _log(f"{name} {d} 失敗: {e}")
            time.sleep(2.5)                                  # TWSE 有頻率限制
        days.append(merged)
    STATUS["institutional"] = f"上市 {ok_twse}/{len(dates)} 天、上櫃 {ok_tpex}/{len(dates)} 天"
    _log("法人資料 " + STATUS["institutional"])
    codes = set().union(*days) if days else set()
    out = {}
    for code in codes:
        out[code] = {"trust": [day.get(code, (None, None))[0] for day in days],
                     "foreign": [day.get(code, (None, None))[1] for day in days]}
    return out


def streak(vals: list) -> int:
    """從最新一天往回數連續買超(正)或賣超(負)的天數；缺資料就停。"""
    n = 0
    for x in reversed(vals):
        if x is None or x == 0:
            break
        if n == 0:
            n = 1 if x > 0 else -1
        elif (x > 0) == (n > 0):
            n += 1 if n > 0 else -1
        else:
            break
    return n


def monthly_revenue() -> dict:
    out = {}
    ok = []
    for name, url in (("上市", "https://openapi.twse.com.tw/v1/opendata/t187ap05_L"),
                      ("上櫃", "https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap05_O")):
        try:
            rows = requests.get(url, headers=UA, timeout=60).json()
            keys = list(rows[0].keys())
            kc = next(k for k in keys if "公司代號" in k)
            ky = next(k for k in keys if "去年同月增減" in k)
            km = next(k for k in keys if "上月比較增減" in k)
            kmon = next((k for k in keys if "資料年月" in k), None)
            n = 0
            for r in rows:
                code = str(r[kc]).strip()
                if re.fullmatch(r"[1-9]\d{3}", code):
                    out[code] = {"rev_yoy": _num(r[ky]), "rev_mom": _num(r[km]),
                                 "rev_month": str(r[kmon]) if kmon else None}
                    n += 1
            ok.append(f"{name} {n} 檔")
        except Exception as e:  # noqa: BLE001
            _log(f"{name}月營收失敗: {e}")
            ok.append(f"{name} 失敗")
    STATUS["revenue"] = "、".join(ok)
    _log("月營收 " + STATUS["revenue"])
    return out
