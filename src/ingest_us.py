import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
import yfinance as yf
import pandas as pd

DB_PATH = Path("data/triage_history.db")


def init_db() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS daily_scores (
            run_date TEXT,
            market TEXT,
            ticker TEXT,
            source_group TEXT,
            close_usd REAL,
            score INTEGER,
            tier TEXT,
            reasons TEXT,
            PRIMARY KEY (run_date, market, ticker)
        )
    """)
    conn.commit()
    return conn


def download_bulk_ohlcv(all_tickers: list[str], benchmark: str, fx_pair: str, chunk_size: int = 100) -> dict:
    symbols = list(dict.fromkeys(all_tickers + [benchmark, fx_pair]))
    print(f"[1/4] Bulk downloading 1Y OHLCV for {len(symbols)} INDmoney US symbols...")

    frames = []
    for i in range(0, len(symbols), chunk_size):
        batch = symbols[i : i + chunk_size]
        df_part = yf.download(
            tickers=batch,
            period="1y",
            interval="1d",
            group_by="ticker",
            auto_adjust=True,
            threads=True,
            progress=False,
        )
        if not df_part.empty:
            frames.append(df_part)

    hist_df = pd.concat(frames, axis=1) if len(frames) > 1 else frames[0]

    fx_rate = 92.98
    if fx_pair in hist_df.columns.get_level_values(0):
        fx_series = hist_df[fx_pair]["Close"].dropna()
        if not fx_series.empty:
            fx_rate = float(fx_series.iloc[-1])

    return {"history": hist_df, "fx_rate": fx_rate}


def fetch_ticker_catalysts(target_tickers: list[str]) -> dict:
    print(f"[3/4] Fetching news, earnings & fundamentals for {len(target_tickers)} priority candidates...")
    meta = {}
    now_ts = datetime.now(timezone.utc).timestamp()

    for sym in target_tickers:
        try:
            t_obj = yf.Ticker(sym)
            raw_news = t_obj.news or []
            fresh_titles = []
            for item in raw_news[:6]:
                content = item.get("content", item)
                title = content.get("title", "")
                if title:
                    fresh_titles.append({"title": title})

            days_to_earnings = None
            cal = t_obj.calendar
            if isinstance(cal, dict) and "Earnings Date" in cal and cal["Earnings Date"]:
                next_ed = cal["Earnings Date"][0]
                ed_dt = datetime.combine(next_ed, datetime.min.time(), tzinfo=timezone.utc)
                days_to_earnings = int((ed_dt.timestamp() - now_ts) / 86400)

            info = t_obj.info or {}
            rev_growth = info.get("revenueGrowth")
            fwd_pe = info.get("forwardPE")

            meta[sym] = {
                "news": fresh_titles,
                "days_to_earnings": days_to_earnings,
                "rev_growth_pct": round(rev_growth * 100, 1) if isinstance(rev_growth, (int, float)) else None,
                "forward_pe": round(fwd_pe, 1) if isinstance(fwd_pe, (int, float)) else None,
            }
            time.sleep(0.12)
        except Exception:
            meta[sym] = {
                "news": [],
                "days_to_earnings": None,
                "rev_growth_pct": None,
                "forward_pe": None,
            }

    return meta