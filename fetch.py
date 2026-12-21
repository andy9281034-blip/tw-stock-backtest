"""Fetch 80 Taiwan stocks' history from FinMind (no key needed; optional FINMIND_TOKEN secret).
Saves month-end PER/PBR, month-end price, monthly revenue, quarterly financial statements, dividends.
"""
import os, time, json, requests, pandas as pd

STOCKS = {
 "成長": "2330 2454 3034 2379 3661 3443 6669 2382 3231 2345 3017 3324 2383 3653 6223 3131 2449 6515 4979 3081 3008 2308 2059 5274",
 "景氣循環": "2408 2344 2337 3037 8046 3189 2327 2492 3026 2603 2609 2615 2002 2014 1301 1303 1326 6505 2409 3481 1101 1102 2618 9958",
 "存股": "2412 3045 4904 2912 1216 2207 9910 9904 1476 2105 8454 2915 1402 9921 1229 2801",
 "金融": "2881 2882 2886 2891 2884 2892 2880 2885 2887 2883 2890 5880 2834 5876 2812 2838",
}
DATASETS = ["TaiwanStockPER", "TaiwanStockPrice", "TaiwanStockMonthRevenue",
            "TaiwanStockFinancialStatements", "TaiwanStockDividend"]
URL = "https://api.finmindtrade.com/api/v4/data"
TOKEN = os.environ.get("FINMIND_TOKEN", "")
START = "2012-01-01"
os.makedirs("data", exist_ok=True)

def get(dataset, code):
    params = {"dataset": dataset, "data_id": code, "start_date": START}
    headers = {"Authorization": f"Bearer {TOKEN}"} if TOKEN else {}
    for attempt in range(8):
        try:
            r = requests.get(URL, params=params, headers=headers, timeout=60)
            j = r.json()
        except Exception as e:
            print("error", dataset, code, e); time.sleep(30); continue
        if r.status_code == 200 and j.get("status") == 200:
            return pd.DataFrame(j.get("data", []))
        print("limit/err", dataset, code, r.status_code, str(j.get("msg"))[:80])
        time.sleep(600)          # hourly quota reached: wait and retry
    return pd.DataFrame()

def month_end(df, cols):
    if df.empty: return df
    df["date"] = pd.to_datetime(df["date"])
    df["ym"] = df["date"].dt.to_period("M").astype(str)
    return df.sort_values("date").groupby("ym").tail(1)[["ym"] + cols]

SHARD = int(os.environ.get("SHARD", "0")); NSHARDS = int(os.environ.get("NSHARDS", "1"))
ALL = [(cat, code) for cat, codes in STOCKS.items() for code in codes.split()]
MINE = ALL[SHARD::NSHARDS]
out = {d: [] for d in DATASETS}
cats = []
pause = 1 if TOKEN else 12.5      # ~300 requests/hour per runner without a token
for cat, code in MINE:
    if True:
        cats.append({"code": code, "category": cat})
        for d in DATASETS:
            df = get(d, code)
            if not df.empty:
                if d == "TaiwanStockPER":
                    df = month_end(df, ["PER", "PBR", "dividend_yield"])
                elif d == "TaiwanStockPrice":
                    df = month_end(df, ["close"])
                df["code"] = code
                out[d].append(df)
            print(cat, code, d, len(df), flush=True)
            time.sleep(pause)

names = {"TaiwanStockPER": "per_month", "TaiwanStockPrice": "price_month",
         "TaiwanStockMonthRevenue": "revenue_month", "TaiwanStockFinancialStatements": "financials_quarter",
         "TaiwanStockDividend": "dividends"}
for d, frames in out.items():
    if frames:
        pd.concat(frames).to_csv(f"data/{names[d]}_{SHARD}.csv", index=False, encoding="utf-8")
pd.DataFrame(cats).to_csv(f"data/stocks_{SHARD}.csv", index=False, encoding="utf-8")
print("done")
