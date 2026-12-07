import logging
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
import yfinance as yf
import pandas as pd

try:
    from paths import DATA_DIR
    DB_PATH = DATA_DIR / "triage_history.db"
except ImportError:
    DB_PATH = Path("data/triage_history.db")

# Silence yfinance's noisy per-ticker 401/404 stderr prints during batch runs
logging.getLogger("yfinance").setLevel(logging.CRITICAL)


def _reset_yf_crumb_cache() -> None:
    """Clear cached crumbless cookie state in yfinance after heavy bulk downloads."""
    try:
        from yfinance.data import YfData
        yf_data = YfData()
        yf_data._crumb = None
        yf_data._cookie = None
    except Exception:
        pass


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
    conn.execute("""
        CREATE TABLE IF NOT EXISTS watchlist (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            added_date TEXT,
            market TEXT,
            ticker TEXT,
            company TEXT,
            entry_price REAL,
            entry_fx REAL,
            shares REAL,
            entry_score INTEGER,
            notes TEXT,
            UNIQUE(market, ticker)
        )
    """)
    conn.commit()
    return conn


def download_bulk_ohlcv(all_tickers: list[str], benchmark: str, fx_pair: str, chunk_size: int = 100) -> dict:
    symbols = list(dict.fromkeys(all_tickers + [benchmark, fx_pair]))
    print(f"[1/4] Bulk downloading 1Y OHLCV for {len(symbols)} symbols...")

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

    hist_df = pd.concat(frames, axis=1) if len(frames) > 1 else (frames[0] if frames else pd.DataFrame())

    fx_rate = 92.98
    if not hist_df.empty and fx_pair in hist_df.columns.get_level_values(0):
        fx_series = hist_df[fx_pair]["Close"].dropna()
        if not fx_series.empty:
            fx_rate = float(fx_series.iloc[-1])

    return {"history": hist_df, "fx_rate": fx_rate}


def fetch_ticker_catalysts(target_tickers: list[str]) -> dict:
    print(f"[3/4] Fetching news, earnings & fundamentals for {len(target_tickers)} priority candidates...")
    meta = {}
    now_ts = datetime.now(timezone.utc).timestamp()

    # Give Yahoo a brief breather and clear any crumbless session left over from bulk download
    time.sleep(1.5)
    _reset_yf_crumb_cache()
    crumb_blocked = False

    for sym in target_tickers:
        fresh_titles = []
        days_to_earnings = None
        rev_growth_pct = None
        forward_pe = None

        t_obj = yf.Ticker(sym)

        # 1. News endpoint (does NOT require a crumb—always fetch first)
        try:
            raw_news = t_obj.news or []
            for item in raw_news[:6]:
                content = item.get("content", item)
                title = content.get("title", "")
                if title:
                    fresh_titles.append({"title": title})
        except Exception:
            pass

        # 2. Earnings calendar & fundamentals (requires crumb; skip cleanly if Yahoo rate-limits)
        if not crumb_blocked:
            try:
                cal = t_obj.calendar
                if isinstance(cal, dict) and "Earnings Date" in cal and cal["Earnings Date"]:
                    next_ed = cal["Earnings Date"][0]
                    ed_dt = datetime.combine(next_ed, datetime.min.time(), tzinfo=timezone.utc)
                    days_to_earnings = int((ed_dt.timestamp() - now_ts) / 86400)
            except Exception as exc:
                msg = str(exc)
                if "401" in msg or "Crumb" in msg or "429" in msg:
                    crumb_blocked = True

        if not crumb_blocked:
            try:
                info = t_obj.info or {}
                rev_growth = info.get("revenueGrowth")
                fwd_pe = info.get("forwardPE")
                if isinstance(rev_growth, (int, float)):
                    rev_growth_pct = round(rev_growth * 100, 1)
                if isinstance(fwd_pe, (int, float)):
                    forward_pe = round(fwd_pe, 1)
            except Exception as exc:
                msg = str(exc)
                if "401" in msg or "Crumb" in msg or "429" in msg:
                    crumb_blocked = True

        meta[sym] = {
            "news": fresh_titles,
            "days_to_earnings": days_to_earnings,
            "rev_growth_pct": rev_growth_pct,
            "forward_pe": forward_pe,
        }
        time.sleep(0.25)

    if crumb_blocked:
        print("      [i] Yahoo temporarily rate-limited fundamentals crumb; news & technicals kept intact.")

    return meta

def add_to_watchlist(
    conn: sqlite3.Connection,
    market: str,
    ticker: str,
    company: str,
    entry_price: float,
    entry_fx: float,
    shares: float,
    entry_score: int,
    notes: str = "",
) -> None:
    added_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    conn.execute(
        """
        INSERT INTO watchlist (added_date, market, ticker, company, entry_price, entry_fx, shares, entry_score, notes)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(market, ticker) DO UPDATE SET
            added_date = excluded.added_date,
            entry_price = excluded.entry_price,
            entry_fx = excluded.entry_fx,
            shares = excluded.shares,
            entry_score = excluded.entry_score,
            notes = excluded.notes
        """,
        (added_date, market, ticker, company, entry_price, entry_fx, shares, entry_score, notes),
    )
    conn.commit()


def get_watchlist(conn: sqlite3.Connection) -> pd.DataFrame:
    return pd.read_sql_query("SELECT * FROM watchlist ORDER BY added_date DESC, id DESC", conn)


def remove_from_watchlist(conn: sqlite3.Connection, item_id: int) -> None:
    conn.execute("DELETE FROM watchlist WHERE id = ?", (item_id,))
    conn.commit()