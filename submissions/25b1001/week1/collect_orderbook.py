"""Optional: replace the synthetic order books in Part C with real Binance data.

    python collect_orderbook.py            # about 12 minutes

Public market data, no account or key. Writes two files that week1_report.ipynb
picks up automatically the next time it runs:
    data/live_books.json       one deep snapshot of each pair
    data/live_snapshots.csv    one top-5 snapshot of BTCUSDT per second
"""
import json
import time

import pandas as pd
import requests

ENDPOINTS = ["https://api.binance.com/api/v3/depth",
             "https://data-api.binance.vision/api/v3/depth"]
PAIRS = ["BTCUSDT", "ETHUSDT", "DOGEUSDT"]
SECONDS = 660


def get_depth(symbol, limit):
    error = None
    for url in ENDPOINTS:
        try:
            r = requests.get(url, params={"symbol": symbol, "limit": limit}, timeout=5)
            r.raise_for_status()
            return r.json()
        except requests.RequestException as e:
            error = e
    raise error


def main():
    books = {s: get_depth(s, 5000) for s in PAIRS}
    with open("data/live_books.json", "w") as f:
        json.dump(books, f)
    print("saved data/live_books.json")

    rows, start = [], time.time()
    for i in range(SECONDS):
        try:
            j = get_depth("BTCUSDT", 5)
            bid, ask = float(j["bids"][0][0]), float(j["asks"][0][0])
            vb = sum(float(q) for _, q in j["bids"])
            va = sum(float(q) for _, q in j["asks"])
            rows.append({"t": i, "mid": (bid + ask) / 2, "spread": ask - bid,
                         "imbalance": (vb - va) / (vb + va)})
        except requests.RequestException as e:
            print("skipped second", i, repr(e))
        time.sleep(max(0, start + i + 1 - time.time()))
        if i % 60 == 0:
            print(f"{i}/{SECONDS} seconds")
    pd.DataFrame(rows).to_csv("data/live_snapshots.csv", index=False)
    print("saved data/live_snapshots.csv - now re-run week1_report.ipynb")


if __name__ == "__main__":
    main()
