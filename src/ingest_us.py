import logging
import re
import sqlite3
import time
from datetime import datetime, timezone, timedelta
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

WATCHLIST_MIGRATION_COLS: dict[str, str] = {
    "status": "TEXT DEFAULT 'WATCHING'",            # WATCHING | INVESTED | CLOSED
    "sleeve_horizon": "TEXT DEFAULT 'SHORT_TERM'", # SHORT_TERM | CORE_LONG
    "stop_price": "REAL DEFAULT 0.0",
    "peak_price": "REAL DEFAULT 0.0",
    "breakeven_pct": "REAL DEFAULT 0.24",
    "next_review_date": "TEXT DEFAULT ''",
    "target_exit_date": "TEXT DEFAULT ''",
    "exit_price": "REAL DEFAULT 0.0",
    "exit_fx": "REAL DEFAULT 1.0",
    "exit_date": "TEXT DEFAULT ''",
    "realized_pnl_inr": "REAL DEFAULT 0.0",
    "last_checked": "TEXT DEFAULT ''",
    "alert_status": "TEXT DEFAULT 'OK'",           # OK | REVIEW_DUE | STOP_BREACHED | TARGET_HIT | TIME_DECAY | TREND_BREAK
    "alert_message": "TEXT DEFAULT ''",
}


def _reset_yf_crumb_cache() -> None:
    """Clear cached crumbless cookie state in yfinance after heavy bulk downloads."""
    try:
        from yfinance.data import YfData
        yf_data = YfData()
        yf_data._crumb = None
        yf_data._cookie = None
    except Exception:
        pass


def init_limiters_table(conn: sqlite3.Connection) -> None:
    """Ensures the active_limiters table exists for tracking GTC / 3-month sell stop-limits."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS active_limiters (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ticker TEXT NOT NULL,
            market TEXT DEFAULT 'US',
            order_type TEXT DEFAULT 'STOP_LIMIT',
            shares REAL,
            trigger_price REAL NOT NULL,
            limit_price REAL,
            start_date TEXT NOT NULL,
            end_date TEXT NOT NULL,
            status TEXT DEFAULT 'ACTIVE',
            notes TEXT DEFAULT '',
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    conn.commit()


def add_limiter(
    conn: sqlite3.Connection,
    ticker: str,
    trigger_price: float,
    limit_price: float | None = None,
    shares: float | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    days: int = 90,
    order_type: str = "STOP_LIMIT",
    notes: str = "",
) -> int:
    init_limiters_table(conn)
    clean_tkr = ticker.strip().upper().replace(".NS", "")
    is_in = ticker.strip().upper().endswith(".NS")
    db_tkr = f"{clean_tkr}.NS" if is_in else clean_tkr
    sd = start_date if (start_date and len(start_date) == 10) else datetime.now().date().isoformat()
    if end_date and len(end_date) == 10:
        ed = end_date
    else:
        ed = (datetime.fromisoformat(sd).date() + timedelta(days=int(days))).isoformat()

    cur = conn.execute(
        """
        INSERT INTO active_limiters (
            ticker, market, order_type, shares, trigger_price, limit_price,
            start_date, end_date, status, notes
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'ACTIVE', ?)
        """,
        (
            db_tkr,
            "IN" if is_in else "US",
            order_type.upper(),
            shares,
            float(trigger_price),
            limit_price,
            sd,
            ed,
            notes,
        ),
    )
    conn.commit()
    return int(cur.lastrowid)


def get_active_limiters(conn: sqlite3.Connection) -> list[dict]:
    init_limiters_table(conn)
    today_iso = datetime.now().date().isoformat()
    conn.execute(
        "UPDATE active_limiters SET status = 'EXPIRED' WHERE status = 'ACTIVE' AND end_date < ?",
        (today_iso,),
    )
    conn.commit()
    rows = conn.execute(
        """
        SELECT id, ticker, market, order_type, shares, trigger_price, limit_price, start_date, end_date, notes
        FROM active_limiters
        WHERE status = 'ACTIVE'
        ORDER BY end_date ASC
        """
    ).fetchall()
    return [
        {
            "id": r[0],
            "ticker": r[1],
            "market": r[2],
            "order_type": r[3],
            "shares": r[4],
            "trigger_price": r[5],
            "limit_price": r[6],
            "start_date": r[7],
            "end_date": r[8],
            "notes": r[9],
        }
        for r in rows
    ]


def cancel_limiter(conn: sqlite3.Connection, ticker_or_id: str) -> int:
    init_limiters_table(conn)
    raw = str(ticker_or_id).strip().upper()
    if raw.isdigit():
        cur = conn.execute(
            "UPDATE active_limiters SET status = 'CANCELLED' WHERE id = ? AND status = 'ACTIVE'",
            (int(raw),),
        )
    else:
        clean = raw.replace(".NS", "")
        cur = conn.execute(
            "UPDATE active_limiters SET status = 'CANCELLED' WHERE UPPER(REPLACE(ticker, '.NS', '')) = ? AND status = 'ACTIVE'",
            (clean,),
        )
    conn.commit()
    return cur.rowcount


def migrate_watchlist_schema(conn: sqlite3.Connection) -> None:
    """
    Safely upgrades an existing watchlist table with lifecycle, stop-loss, and reminder columns,
    and ensures the FIFO trade_lots and active_limiters tables exist.
    """
    cur = conn.cursor()
    cur.execute(
        """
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
            notes TEXT
        )
        """
    )

    cur.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='watchlist'")
    ddl_row = cur.fetchone()
    table_ddl = (ddl_row[0] or "").upper() if ddl_row else ""

    cur.execute("PRAGMA table_info(watchlist)")
    existing_cols = [row[1] for row in cur.fetchall()]
    existing_set = set(existing_cols)

    if "UNIQUE" in table_ddl:
        all_col_defs = [
            "id INTEGER PRIMARY KEY AUTOINCREMENT",
            "added_date TEXT",
            "market TEXT",
            "ticker TEXT",
            "company TEXT",
            "entry_price REAL",
            "entry_fx REAL",
            "shares REAL",
            "entry_score INTEGER",
            "notes TEXT",
        ] + [f"{col} {col_def}" for col, col_def in WATCHLIST_MIGRATION_COLS.items()]

        cur.execute(f"CREATE TABLE watchlist_migrated ({', '.join(all_col_defs)})")
        copy_cols = [c for c in existing_cols if c in (
            {"id", "added_date", "market", "ticker", "company", "entry_price", "entry_fx", "shares", "entry_score", "notes"}
            | set(WATCHLIST_MIGRATION_COLS.keys())
        )]
        cols_csv = ", ".join(copy_cols)
        cur.execute(f"INSERT INTO watchlist_migrated ({cols_csv}) SELECT {cols_csv} FROM watchlist")
        cur.execute("DROP TABLE watchlist")
        cur.execute("ALTER TABLE watchlist_migrated RENAME TO watchlist")
        existing_set = set(copy_cols) | set(WATCHLIST_MIGRATION_COLS.keys())

    for col_name, col_def in WATCHLIST_MIGRATION_COLS.items():
        if col_name not in existing_set:
            cur.execute(f"ALTER TABLE watchlist ADD COLUMN {col_name} {col_def}")

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS trade_lots (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            watchlist_id INTEGER NOT NULL,
            market TEXT NOT NULL,
            ticker TEXT NOT NULL,
            buy_date TEXT NOT NULL,
            buy_price REAL NOT NULL,
            buy_fx REAL NOT NULL,
            initial_qty REAL NOT NULL,
            remaining_qty REAL NOT NULL,
            notes TEXT DEFAULT ''
        )
        """
    )

    init_limiters_table(conn)

    today = datetime.now().date()
    default_rev = (today + timedelta(days=7)).isoformat()
    cur.execute("UPDATE watchlist SET peak_price = entry_price WHERE peak_price IS NULL OR peak_price <= 0")
    cur.execute("UPDATE watchlist SET status = 'WATCHING' WHERE status IS NULL OR status = ''")
    cur.execute("UPDATE watchlist SET sleeve_horizon = 'SHORT_TERM' WHERE sleeve_horizon IS NULL OR sleeve_horizon = ''")
    cur.execute("UPDATE watchlist SET alert_status = 'OK' WHERE alert_status IS NULL OR alert_status = ''")
    cur.execute(
        "UPDATE watchlist SET next_review_date = ? WHERE next_review_date IS NULL OR next_review_date = ''",
        (default_rev,),
    )
    conn.commit()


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
    migrate_watchlist_schema(conn)
    return conn


def download_bulk_ohlcv(
    all_tickers: list[str],
    benchmark: str,
    fx_pair: str,
    chunk_size: int = 120,
    progress_cb=None,
) -> dict:
    symbols = list(dict.fromkeys(all_tickers + [benchmark, fx_pair]))
    total_batches = max(1, (len(symbols) + chunk_size - 1) // chunk_size)
    msg_start = f"[1/4] Downloading 1Y OHLCV for {len(symbols):,} symbols across {total_batches} batch(es)..."
    print(msg_start)
    if progress_cb:
        progress_cb(msg_start)

    frames = []
    empty_batches = 0
    for b_idx, i in enumerate(range(0, len(symbols), chunk_size), start=1):
        batch = symbols[i : i + chunk_size]
        df_part = pd.DataFrame()
        for attempt in range(2):
            try:
                df_part = yf.download(
                    tickers=batch,
                    period="1y",
                    interval="1d",
                    group_by="ticker",
                    auto_adjust=True,
                    threads=True,
                    progress=False,
                )
            except Exception:
                df_part = pd.DataFrame()

            if not df_part.empty:
                break
            if attempt == 0:
                if progress_cb:
                    progress_cb(f"⚠️ Batch {b_idx}/{total_batches} returned empty (Yahoo throttle) — cooling down 2.5s & retrying...")
                _reset_yf_crumb_cache()
                time.sleep(2.5)

        if not df_part.empty:
            frames.append(df_part)
            if progress_cb and (b_idx == 1 or b_idx == total_batches or b_idx % 4 == 0):
                got_syms = len(set(df_part.columns.get_level_values(0))) if isinstance(df_part.columns, pd.MultiIndex) else 1
                progress_cb(f"• Batch {b_idx}/{total_batches} complete ({got_syms} symbols received)")
        else:
            empty_batches += 1
            if progress_cb:
                progress_cb(f"❌ Batch {b_idx}/{total_batches} skipped after retry (Yahoo returned no data)")

        if b_idx < total_batches:
            time.sleep(0.35)

    hist_df = pd.concat(frames, axis=1) if len(frames) > 1 else (frames[0] if frames else pd.DataFrame())

    fx_rate = 92.98
    if not hist_df.empty and isinstance(hist_df.columns, pd.MultiIndex) and fx_pair in hist_df.columns.get_level_values(0):
        fx_series = hist_df[fx_pair]["Close"].dropna()
        if not fx_series.empty:
            fx_rate = float(fx_series.iloc[-1])

    return {
        "history": hist_df,
        "fx_rate": fx_rate,
        "total_batches": total_batches,
        "empty_batches": empty_batches,
    }


def fetch_usd_normalized_quotes(tickers: list[str]) -> tuple[dict[str, float], float]:
    """
    Fetches latest Close prices and normalizes all non-.NS/.BO tickers into USD.
    """
    clean_syms = list(dict.fromkeys([t.strip().upper() for t in tickers if t.strip()]))
    fx_pairs = ["USDINR=X", "CADUSD=X", "GBPUSD=X", "EURUSD=X"]
    all_syms = list(dict.fromkeys(clean_syms + fx_pairs))

    prices_usd: dict[str, float] = {}
    spot_usdinr = 92.98
    fx_to_usd: dict[str, float] = {"USD": 1.0}

    if not all_syms:
        return prices_usd, spot_usdinr

    try:
        df = yf.download(
            tickers=all_syms,
            period="5d",
            interval="1d",
            group_by="ticker",
            auto_adjust=True,
            threads=True,
            progress=False,
        )
    except Exception:
        return prices_usd, spot_usdinr

    if df.empty:
        return prices_usd, spot_usdinr

    is_multi = isinstance(df.columns, pd.MultiIndex)
    avail = set(df.columns.get_level_values(0)) if is_multi else {all_syms[0]}

    def _last_close(sym: str) -> float | None:
        if sym not in avail:
            return None
        s = df[sym]["Close"].dropna() if is_multi else df["Close"].dropna()
        return float(s.iloc[-1]) if not s.empty else None

    usdinr_px = _last_close("USDINR=X")
    if usdinr_px and usdinr_px > 50:
        spot_usdinr = usdinr_px

    for pair, code in (("CADUSD=X", "CAD"), ("GBPUSD=X", "GBP"), ("EURUSD=X", "EUR")):
        rate = _last_close(pair)
        if rate and rate > 0:
            fx_to_usd[code] = rate

    for sym in clean_syms:
        raw_px = _last_close(sym)
        if raw_px is None or raw_px <= 0:
            continue

        if sym.endswith(".NS") or sym.endswith(".BO"):
            prices_usd[sym] = round(raw_px, 4)
            continue

        quote_curr = "USD"
        try:
            f_info = yf.Ticker(sym).fast_info
            quote_curr = str(getattr(f_info, "currency", None) or f_info.get("currency") or "USD").strip()
        except Exception:
            quote_curr = "USD"

        if quote_curr == "GBp":
            prices_usd[sym] = round((raw_px / 100.0) * fx_to_usd.get("GBP", 1.27), 4)
        elif quote_curr in fx_to_usd:
            prices_usd[sym] = round(raw_px * fx_to_usd[quote_curr], 4)
        else:
            prices_usd[sym] = round(raw_px, 4)

    return prices_usd, spot_usdinr


def fetch_ticker_catalysts(target_tickers: list[str]) -> dict:
    print(f"[3/4] Fetching news, earnings & fundamentals for {len(target_tickers)} priority candidates...")
    meta = {}
    now_ts = datetime.now(timezone.utc).timestamp()

    time.sleep(1.5)
    _reset_yf_crumb_cache()
    crumb_blocked = False

    for sym in target_tickers:
        fresh_titles = []
        days_to_earnings = None
        rev_growth_pct = None
        forward_pe = None

        t_obj = yf.Ticker(sym)

        try:
            raw_news = t_obj.news or []
            for item in raw_news[:6]:
                content = item.get("content", item)
                title = content.get("title", "")
                if title:
                    fresh_titles.append({"title": title})
        except Exception:
            pass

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


def _default_schedule(sleeve_horizon: str, base_date: datetime | None = None) -> tuple[str, str]:
    dt = (base_date or datetime.now()).date()
    if sleeve_horizon == "CORE_LONG":
        return (dt + timedelta(days=30)).isoformat(), ""
    return (dt + timedelta(days=7)).isoformat(), (dt + timedelta(days=42)).isoformat()


def _sanitize_trade_date(raw_date: str | None) -> tuple[str, bool]:
    today_date = datetime.now().date()
    today_iso = today_date.isoformat()
    s = str(raw_date or "").strip()[:10]
    if re.match(r"^\d{4}-\d{2}-\d{2}$", s):
        try:
            dt = datetime.fromisoformat(s).date()
            if datetime(2025, 1, 1).date() <= dt <= today_date:
                return s, True
        except Exception:
            pass
    return today_iso, False


def _ensure_initial_lot(conn: sqlite3.Connection, row_id: int) -> None:
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM trade_lots WHERE watchlist_id = ?", (int(row_id),))
    if int(cur.fetchone()[0] or 0) > 0:
        return

    cur.execute(
        "SELECT market, ticker, added_date, entry_price, entry_fx, shares, notes, status "
        "FROM watchlist WHERE id = ?",
        (int(row_id),),
    )
    row = cur.fetchone()
    if not row or str(row[7] or "").upper() != "INVESTED":
        return

    mkt, tkr, dt_str, px, fx, qty, notes, _ = row
    qty_f = float(qty or 0.0)
    if qty_f <= 0:
        return
    is_in = str(mkt).upper() == "IN" or str(tkr).upper().endswith(".NS")
    cur.execute(
        """
        INSERT INTO trade_lots (
            watchlist_id, market, ticker, buy_date, buy_price, buy_fx,
            initial_qty, remaining_qty, notes
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            int(row_id),
            str(mkt).upper(),
            str(tkr).upper(),
            str(dt_str or datetime.now().strftime("%Y-%m-%d"))[:10],
            float(px or 0.0),
            1.0 if is_in else max(1.0, float(fx or 1.0)),
            qty_f,
            qty_f,
            str(notes or "Initial lot"),
        ),
    )
    conn.commit()


def get_position_lots(conn: sqlite3.Connection, watchlist_id: int) -> list[dict]:
    migrate_watchlist_schema(conn)
    _ensure_initial_lot(conn, watchlist_id)
    cur = conn.cursor()
    cur.execute(
        """
        SELECT id, buy_date, buy_price, buy_fx, initial_qty, remaining_qty, notes
        FROM trade_lots
        WHERE watchlist_id = ? AND remaining_qty > 1e-8
        ORDER BY buy_date ASC, id ASC
        """,
        (int(watchlist_id),),
    )
    return [
        {
            "lot_id": int(r[0]),
            "buy_date": str(r[1]),
            "buy_price": float(r[2]),
            "buy_fx": float(r[3]),
            "initial_qty": float(r[4]),
            "remaining_qty": float(r[5]),
            "notes": str(r[6] or ""),
        }
        for r in cur.fetchall()
    ]


def get_fifo_ltcg_breakdown(
    conn: sqlite3.Connection,
    watchlist_id: int,
    is_india: bool,
    sleeve_raw: str = "SHORT_TERM",
) -> dict:
    migrate_watchlist_schema(conn)
    _ensure_initial_lot(conn, watchlist_id)
    target_days = 365 if is_india else 730
    label_win = "12m NSE" if is_india else "24m US/UCITS"
    today = datetime.now().date()

    cur = conn.cursor()
    cur.execute(
        """
        SELECT buy_date, remaining_qty, buy_price, buy_fx
        FROM trade_lots
        WHERE watchlist_id = ? AND remaining_qty > 1e-8
        ORDER BY buy_date ASC, id ASC
        """,
        (int(watchlist_id),),
    )
    lots = cur.fetchall()
    if not lots:
        return {"status_text": "—", "ltcg_qty": 0.0, "stcg_qty": 0.0, "lot_count": 0}

    ltcg_qty = 0.0
    stcg_qty = 0.0
    oldest_held = 0
    next_unlock_rem: int | None = None
    next_unlock_qty = 0.0

    for idx, (b_date, rem_q, _, _) in enumerate(lots):
        q = float(rem_q or 0.0)
        try:
            held_d = max(0, (today - datetime.fromisoformat(str(b_date)[:10]).date()).days)
        except Exception:
            held_d = 0
        if idx == 0:
            oldest_held = held_d

        rem_d = target_days - held_d
        if rem_d <= 0:
            ltcg_qty += q
        else:
            stcg_qty += q
            if next_unlock_rem is None or rem_d < next_unlock_rem:
                next_unlock_rem = rem_d
                next_unlock_qty = q
            elif rem_d == next_unlock_rem:
                next_unlock_qty += q

    fmt_q = (lambda v: f"{int(round(v))}") if is_india else (lambda v: f"{v:.2f}")

    if stcg_qty <= 1e-8 and ltcg_qty > 0:
        status_text = f"✅ LTCG Unlocked ({fmt_q(ltcg_qty)} qty • {oldest_held}d)"
    elif ltcg_qty > 0 and stcg_qty > 0:
        status_text = (
            f"⚖️ {fmt_q(ltcg_qty)} LTCG / {fmt_q(stcg_qty)} STCG "
            f"(+{fmt_q(next_unlock_qty)} in {next_unlock_rem}d)"
        )
    else:
        rem = next_unlock_rem or target_days
        if sleeve_raw == "CORE_LONG" and rem <= 45:
            status_text = f"⏳ {rem}d to {label_win} LTCG!"
        else:
            status_text = f"{oldest_held}d / {target_days}d ({rem}d left)"

    return {
        "status_text": status_text,
        "ltcg_qty": round(ltcg_qty, 6),
        "stcg_qty": round(stcg_qty, 6),
        "lot_count": len(lots),
        "next_unlock_days": next_unlock_rem,
    }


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
    status: str = "WATCHING",
    sleeve_horizon: str = "SHORT_TERM",
    stop_price: float = 0.0,
    breakeven_pct: float = 0.24,
    added_date: str | None = None,
) -> int:
    migrate_watchlist_schema(conn)
    clean_mkt = market.strip().upper()
    clean_tkr = ticker.strip().upper()
    clean_status = status.strip().upper()
    is_in = clean_mkt == "IN" or clean_tkr.endswith(".NS")
    lot_fx = 1.0 if is_in else max(1.0, float(entry_fx or 1.0))
    lot_px = max(0.0001, float(entry_price))
    lot_qty = max(0.0, float(shares))
    lot_date = (added_date or datetime.now().strftime("%Y-%m-%d"))[:10]

    cur = conn.cursor()
    cur.execute(
        """
        SELECT id, company, entry_price, entry_fx, shares, entry_score,
               added_date, stop_price, peak_price, breakeven_pct, notes
        FROM watchlist
        WHERE market = ? AND ticker = ? AND status = ?
        ORDER BY id ASC
        LIMIT 1
        """,
        (clean_mkt, clean_tkr, clean_status),
    )
    existing = cur.fetchone()

    if existing and lot_qty > 0:
        (
            row_id,
            old_comp,
            old_px,
            old_fx,
            old_qty,
            old_score,
            old_date,
            old_stop,
            old_peak,
            old_be,
            old_notes,
        ) = existing

        row_id_int = int(row_id)
        if clean_status == "INVESTED":
            _ensure_initial_lot(conn, row_id_int)

        old_px_f = float(old_px or lot_px)
        old_qty_f = float(old_qty or 0.0)
        old_fx_f = 1.0 if is_in else max(1.0, float(old_fx or lot_fx))
        total_qty = old_qty_f + lot_qty

        if total_qty > 0:
            merged_px = ((old_px_f * old_qty_f) + (lot_px * lot_qty)) / total_qty
            old_notional = old_px_f * old_qty_f
            new_notional = lot_px * lot_qty
            tot_notional = old_notional + new_notional
            merged_fx = (
                1.0
                if is_in
                else (
                    ((old_notional * old_fx_f) + (new_notional * lot_fx)) / tot_notional
                    if tot_notional > 0
                    else lot_fx
                )
            )
            merged_be = (
                ((old_notional * float(old_be or breakeven_pct)) + (new_notional * float(breakeven_pct)))
                / tot_notional
                if tot_notional > 0
                else float(breakeven_pct)
            )
        else:
            merged_px = lot_px
            merged_fx = lot_fx
            merged_be = float(breakeven_pct)

        valid_dates = [d for d in (str(old_date or "")[:10], lot_date) if len(d) == 10]
        earliest_date = min(valid_dates) if valid_dates else lot_date
        merged_stop = max(float(old_stop or 0.0), float(stop_price or 0.0))
        merged_peak = max(float(old_peak or old_px_f), old_px_f, lot_px)
        merged_score = max(int(old_score or 0), int(entry_score or 0))
        merged_comp = (old_comp or company or clean_tkr.replace(".NS", "")).strip()

        lot_tag = f"+{lot_qty:g} @ {lot_px:.2f} ({lot_date})"
        combined_notes = f"{(old_notes or '').strip()} | Merged {lot_tag}".strip(" |")
        if notes and notes.strip() and notes.strip() not in combined_notes:
            combined_notes = f"{combined_notes} ({notes.strip()})"

        cur.execute(
            """
            UPDATE watchlist
            SET company = ?,
                entry_price = ?,
                entry_fx = ?,
                shares = ?,
                entry_score = ?,
                added_date = ?,
                stop_price = ?,
                peak_price = ?,
                breakeven_pct = ?,
                notes = ?,
                alert_status = 'OK',
                alert_message = ?
            WHERE id = ?
            """,
            (
                merged_comp,
                round(merged_px, 4),
                round(merged_fx, 4),
                round(total_qty, 6),
                merged_score,
                earliest_date,
                round(merged_stop, 2),
                round(merged_peak, 2),
                round(merged_be, 2),
                combined_notes,
                f"Merged lot {lot_tag} → Avg {merged_px:.2f}",
                row_id_int,
            ),
        )
        if clean_status == "INVESTED":
            cur.execute(
                """
                INSERT INTO trade_lots (
                    watchlist_id, market, ticker, buy_date, buy_price, buy_fx,
                    initial_qty, remaining_qty, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row_id_int,
                    clean_mkt,
                    clean_tkr,
                    lot_date,
                    round(lot_px, 4),
                    round(lot_fx, 4),
                    round(lot_qty, 6),
                    round(lot_qty, 6),
                    notes.strip() or f"Merged lot ({lot_date})",
                ),
            )
        conn.commit()
        return row_id_int

    next_rev, target_exit = _default_schedule(sleeve_horizon)
    clean_stop = round(float(stop_price), 2) if stop_price > 0 else round(lot_px * 0.92, 2)

    cur.execute(
        """
        INSERT INTO watchlist (
            market, ticker, company, entry_price, entry_fx, shares, entry_score,
            added_date, status, sleeve_horizon, stop_price, peak_price,
            breakeven_pct, next_review_date, target_exit_date, alert_status, notes
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'OK', ?)
        """,
        (
            clean_mkt,
            clean_tkr,
            company,
            round(lot_px, 4),
            round(lot_fx, 4),
            round(lot_qty, 6),
            int(entry_score),
            lot_date,
            clean_status,
            sleeve_horizon,
            clean_stop,
            round(lot_px, 4),
            round(float(breakeven_pct), 2),
            next_rev,
            target_exit,
            notes,
        ),
    )
    new_id = int(cur.lastrowid)
    if clean_status == "INVESTED" and lot_qty > 0:
        cur.execute(
            """
            INSERT INTO trade_lots (
                watchlist_id, market, ticker, buy_date, buy_price, buy_fx,
                initial_qty, remaining_qty, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                new_id,
                clean_mkt,
                clean_tkr,
                lot_date,
                round(lot_px, 4),
                round(lot_fx, 4),
                round(lot_qty, 6),
                round(lot_qty, 6),
                notes.strip() or f"Initial lot ({lot_date})",
            ),
        )
    conn.commit()
    return new_id


def undo_last_lot(conn: sqlite3.Connection, watchlist_id: int) -> tuple[bool, str]:
    migrate_watchlist_schema(conn)
    row_id = int(watchlist_id)
    _ensure_initial_lot(conn, row_id)

    cur = conn.cursor()
    cur.execute(
        "SELECT market, ticker, status, notes FROM watchlist WHERE id = ?",
        (row_id,),
    )
    parent = cur.fetchone()
    if not parent:
        return False, "Position not found."

    mkt, tkr, st_flag, old_notes = parent
    is_in = str(mkt).upper() == "IN" or str(tkr).upper().endswith(".NS")

    cur.execute(
        """
        SELECT id, buy_date, buy_price, buy_fx, remaining_qty
        FROM trade_lots
        WHERE watchlist_id = ? AND remaining_qty > 1e-8
        ORDER BY id ASC
        """,
        (row_id,),
    )
    lots = cur.fetchall()
    if len(lots) <= 1:
        return (
            False,
            f"Only 1 entry exists for {str(tkr).replace('.NS', '')} (nothing merged to undo). Use Edit or Delete below.",
        )

    last_lot_id, last_dt, last_px, last_fx, last_qty = lots[-1]
    remaining_lots = lots[:-1]

    cur.execute("DELETE FROM trade_lots WHERE id = ?", (int(last_lot_id),))

    tot_qty = sum(float(x[4]) for x in remaining_lots)
    tot_notional = sum(float(x[2]) * float(x[4]) for x in remaining_lots)
    recalc_px = (tot_notional / tot_qty) if tot_qty > 0 else float(remaining_lots[0][2])
    recalc_fx = (
        1.0
        if is_in
        else (
            sum(float(x[2]) * float(x[3]) * float(x[4]) for x in remaining_lots) / tot_notional
            if tot_notional > 0
            else float(remaining_lots[0][3])
        )
    )
    earliest_dt = min(str(x[1])[:10] for x in remaining_lots)
    cleaned_notes = re.sub(r"\s*\|\s*Merged\s+\+[^|]+$", "", str(old_notes or "")).strip()

    cur.execute(
        """
        UPDATE watchlist
        SET entry_price = ?,
            entry_fx = ?,
            shares = ?,
            added_date = ?,
            notes = ?,
            alert_status = 'OK',
            alert_message = ?
        WHERE id = ?
        """,
        (
            round(recalc_px, 4),
            round(recalc_fx, 4),
            round(tot_qty, 6),
            earliest_dt,
            cleaned_notes,
            f"Undid last lot (+{float(last_qty):g} @ {float(last_px):.2f})",
            row_id,
        ),
    )
    conn.commit()
    clean_sym = str(tkr).replace(".NS", "")
    return (
        True,
        f"Removed last entry (+{float(last_qty):g} @ {float(last_px):.2f} on {last_dt}) from {clean_sym} — "
        f"reverted to {tot_qty:g} qty @ avg {recalc_px:.2f}.",
    )


def edit_watchlist_position(
    conn: sqlite3.Connection,
    row_id: int,
    market: str,
    ticker: str,
    company: str,
    entry_price: float,
    entry_fx: float,
    shares: float,
    sleeve_horizon: str,
    added_date: str,
    notes: str,
    stop_price: float | None = None,
) -> None:
    migrate_watchlist_schema(conn)
    clean_mkt = market.strip().upper()
    raw_tkr = ticker.strip().upper()
    is_in = clean_mkt == "IN"
    clean_tkr = (raw_tkr if raw_tkr.endswith(".NS") else f"{raw_tkr}.NS") if is_in else (
        raw_tkr[:-3] if raw_tkr.endswith(".NS") else raw_tkr
    )
    clean_fx = 1.0 if is_in else max(1.0, float(entry_fx))
    clean_px = max(0.0001, float(entry_price))
    clean_qty = max(0.0001, float(shares))
    clean_dt = added_date.strip()[:10]
    new_stop = (
        round(float(stop_price), 2)
        if (stop_price is not None and float(stop_price) > 0)
        else round(clean_px * (0.94 if sleeve_horizon == "SHORT_TERM" else 0.85), 2)
    )

    cur = conn.cursor()
    cur.execute(
        """
        UPDATE watchlist
        SET market = ?,
            ticker = ?,
            company = ?,
            entry_price = ?,
            entry_fx = ?,
            shares = ?,
            sleeve_horizon = ?,
            added_date = ?,
            stop_price = ?,
            peak_price = MAX(COALESCE(peak_price, 0), ?),
            alert_status = 'OK',
            alert_message = '',
            notes = ?
        WHERE id = ?
        """,
        (
            clean_mkt,
            clean_tkr,
            company.strip() or clean_tkr.replace(".NS", ""),
            round(clean_px, 4),
            round(clean_fx, 4),
            round(clean_qty, 6),
            sleeve_horizon,
            clean_dt,
            new_stop,
            round(clean_px, 4),
            notes.strip(),
            int(row_id),
        ),
    )

    cur.execute("SELECT id FROM trade_lots WHERE watchlist_id = ? ORDER BY id ASC", (int(row_id),))
    lot_rows = cur.fetchall()
    if len(lot_rows) == 1:
        cur.execute(
            """
            UPDATE trade_lots
            SET market = ?, ticker = ?, buy_date = ?, buy_price = ?, buy_fx = ?,
                initial_qty = ?, remaining_qty = ?, notes = ?
            WHERE id = ?
            """,
            (
                clean_mkt,
                clean_tkr,
                clean_dt,
                round(clean_px, 4),
                round(clean_fx, 4),
                round(clean_qty, 6),
                round(clean_qty, 6),
                notes.strip(),
                int(lot_rows[0][0]),
            ),
        )
    elif len(lot_rows) > 1:
        cur.execute(
            "UPDATE trade_lots SET market = ?, ticker = ? WHERE watchlist_id = ?",
            (clean_mkt, clean_tkr, int(row_id)),
        )

    conn.commit()


def reconcile_position_from_snapshot(
    conn: sqlite3.Connection,
    market: str,
    ticker: str,
    company: str,
    true_shares: float,
    true_avg_price: float,
    entry_fx: float = 1.0,
    sleeve_horizon: str = "SHORT_TERM",
    breakeven_pct: float = 0.24,
    notes: str = "",
    trade_date: str = "",
    has_explicit_date: bool = False,
) -> tuple[str, str]:
    migrate_watchlist_schema(conn)
    clean_mkt = market.strip().upper()
    raw_tkr = ticker.strip().upper()
    is_in = clean_mkt == "IN"
    clean_tkr = (raw_tkr if raw_tkr.endswith(".NS") else f"{raw_tkr}.NS") if is_in else (
        raw_tkr[:-3] if raw_tkr.endswith(".NS") else raw_tkr
    )
    sym_disp = clean_tkr.replace(".NS", "")
    unit = "₹" if is_in else "$"
    clean_qty = max(0.0001, float(true_shares))
    clean_px = max(0.0001, float(true_avg_price))
    clean_fx = 1.0 if is_in else max(1.0, float(entry_fx or 1.0))
    eff_date, explicit_ok = _sanitize_trade_date(trade_date if has_explicit_date else "")

    cur = conn.cursor()
    cur.execute(
        """
        SELECT id, company, entry_price, entry_fx, shares, sleeve_horizon, added_date, notes
        FROM watchlist
        WHERE market = ? AND ticker = ? AND status = 'INVESTED'
        ORDER BY id ASC
        LIMIT 1
        """,
        (clean_mkt, clean_tkr),
    )
    row = cur.fetchone()
    if not row:
        add_to_watchlist(
            conn=conn,
            market=clean_mkt,
            ticker=clean_tkr,
            company=company.strip() or sym_disp,
            entry_price=clean_px,
            entry_fx=clean_fx,
            shares=clean_qty,
            entry_score=50,
            notes=notes.strip() or ("Synced from broker holdings snapshot" if explicit_ok else "Holdings snapshot (date unverified)"),
            status="INVESTED",
            sleeve_horizon=sleeve_horizon,
            stop_price=round(clean_px * (0.85 if sleeve_horizon == "CORE_LONG" else 0.94), 2),
            breakeven_pct=breakeven_pct,
            added_date=eff_date,
        )
        return "CREATED", f"🆕 Added <b>{sym_disp}</b> ({clean_qty:g} @ {unit}{clean_px:.2f}, {eff_date})"

    row_id, old_comp, old_px, old_fx, old_qty, old_slv, old_dt, old_notes = row
    old_qty_f = float(old_qty or 0.0)
    old_px_f = float(old_px or 0.0)
    old_dt_clean, old_dt_valid = _sanitize_trade_date(str(old_dt or ""))

    target_date = eff_date if explicit_ok else (old_dt_clean if old_dt_valid else datetime.now().strftime("%Y-%m-%d"))
    date_changed = target_date != str(old_dt or "")[:10]
    comp_changed = bool(company.strip()) and (not old_comp or old_comp.strip().upper() == sym_disp.upper()) and company.strip() != old_comp

    if (
        abs(old_qty_f - clean_qty) <= 1e-4
        and abs(old_px_f - clean_px) <= 0.02
        and not date_changed
        and not comp_changed
    ):
        return "UNCHANGED", f"✅ <b>{sym_disp}</b> already matches broker ({clean_qty:g} @ {unit}{clean_px:.2f})"

    keep_fx = 1.0 if is_in else (float(old_fx) if float(old_fx or 0.0) > 50 else clean_fx)
    merged_note = (old_notes or "").strip()
    if explicit_ok:
        merged_note = merged_note.replace("Holdings snapshot (date unverified)", "").strip(" |")
    if notes.strip() and notes.strip() not in merged_note:
        merged_note = f"{merged_note} | {notes.strip()}".strip(" |")

    best_comp = company.strip() if comp_changed else (old_comp or company or sym_disp).strip()

    edit_watchlist_position(
        conn=conn,
        row_id=int(row_id),
        market=clean_mkt,
        ticker=clean_tkr,
        company=best_comp,
        entry_price=clean_px,
        entry_fx=keep_fx,
        shares=clean_qty,
        sleeve_horizon=str(old_slv or sleeve_horizon),
        added_date=target_date,
        notes=merged_note,
    )
    return (
        "UPDATED",
        f"🔄 Cross-checked <b>{sym_disp}</b>: {old_qty_f:g} @ {unit}{old_px_f:.2f} ({str(old_dt)[:10]}) → {clean_qty:g} @ {unit}{clean_px:.2f} ({target_date})",
    )


def reconcile_order_by_date(
    conn: sqlite3.Connection,
    market: str,
    ticker: str,
    company: str,
    trade_date: str,
    shares: float,
    avg_price: float,
    entry_fx: float = 1.0,
    sleeve_horizon: str = "SHORT_TERM",
    breakeven_pct: float = 0.24,
    notes: str = "",
    has_explicit_date: bool = True,
) -> tuple[str, str]:
    migrate_watchlist_schema(conn)
    clean_mkt = market.strip().upper()
    raw_tkr = ticker.strip().upper()
    is_in = clean_mkt == "IN"
    clean_tkr = (raw_tkr if raw_tkr.endswith(".NS") else f"{raw_tkr}.NS") if is_in else (
        raw_tkr[:-3] if raw_tkr.endswith(".NS") else raw_tkr
    )
    sym_disp = clean_tkr.replace(".NS", "")
    unit = "₹" if is_in else "$"
    clean_qty = max(0.0001, float(shares))
    clean_px = max(0.0001, float(avg_price))
    clean_fx = 1.0 if is_in else max(1.0, float(entry_fx or 1.0))
    dt_clean, explicit_ok = _sanitize_trade_date(trade_date)

    cur = conn.cursor()
    cur.execute(
        "SELECT id, company FROM watchlist WHERE market = ? AND ticker = ? AND status = 'INVESTED' ORDER BY id ASC LIMIT 1",
        (clean_mkt, clean_tkr),
    )
    parent = cur.fetchone()
    if parent:
        pid = int(parent[0])
        old_comp = str(parent[1] or "")
        _ensure_initial_lot(conn, pid)
        cur.execute(
            "SELECT id, buy_date, buy_price, remaining_qty, notes FROM trade_lots WHERE watchlist_id = ? AND remaining_qty > 1e-8 ORDER BY id ASC",
            (pid,),
        )
        existing_lots = cur.fetchall()

        matched_lot_id = None
        match_reason = ""
        for lot_id, b_dt, b_px, rem_q, l_notes in existing_lots:
            same_qty = abs(float(rem_q) - clean_qty) <= max(1e-4, clean_qty * 0.005)
            b_dt_clean, b_dt_valid = _sanitize_trade_date(str(b_dt or ""))
            try:
                day_diff = abs((datetime.fromisoformat(b_dt_clean).date() - datetime.fromisoformat(dt_clean).date()).days)
            except Exception:
                day_diff = 0 if b_dt_clean == dt_clean else 99

            is_placeholder = (
                "holdings snapshot" in str(l_notes or "").lower()
                or "date unverified" in str(l_notes or "").lower()
                or not b_dt_valid
            )

            if same_qty and (day_diff <= 1 or (explicit_ok and is_placeholder)):
                matched_lot_id = int(lot_id)
                match_reason = "date_backfill" if day_diff > 1 else "exact_match"
                if (
                    match_reason == "exact_match"
                    and abs(float(b_px) - clean_px) <= 0.02
                    and str(b_dt)[:10] == dt_clean
                ):
                    return "DUPLICATE_SKIPPED", f"⏭️ Verified <b>{sym_disp}</b> ({clean_qty:g} @ {unit}{clean_px:.2f} on {dt_clean}) — already up to date"
                break

        if matched_lot_id is not None:
            new_lot_note = notes.strip() or f"Verified order ({dt_clean})"
            cur.execute(
                "UPDATE trade_lots SET buy_price = ?, buy_fx = ?, buy_date = ?, notes = ? WHERE id = ?",
                (round(clean_px, 4), round(clean_fx, 4), dt_clean, new_lot_note, matched_lot_id),
            )
            cur.execute(
                "SELECT buy_price, buy_fx, remaining_qty, buy_date FROM trade_lots WHERE watchlist_id = ? AND remaining_qty > 1e-8",
                (pid,),
            )
            all_l = cur.fetchall()
            tot_q = sum(float(x[2]) for x in all_l)
            tot_not = sum(float(x[0]) * float(x[2]) for x in all_l)
            avg_p = tot_not / tot_q if tot_q > 0 else clean_px
            avg_f = 1.0 if is_in else (sum(float(x[0]) * float(x[1]) * float(x[2]) for x in all_l) / tot_not if tot_not > 0 else clean_fx)
            best_comp = company.strip() if (company.strip() and (not old_comp or old_comp.upper() == sym_disp.upper())) else (old_comp or sym_disp)
            cur.execute(
                "UPDATE watchlist SET company = ?, entry_price = ?, entry_fx = ?, shares = ?, added_date = ? WHERE id = ?",
                (best_comp, round(avg_p, 4), round(avg_f, 4), round(tot_q, 6), min(str(x[3])[:10] for x in all_l), pid),
            )
            conn.commit()
            if match_reason == "date_backfill":
                return "DATE_VERIFIED", f"🗓️ Cross-referenced <b>{sym_disp}</b>: updated buy date to <code>{dt_clean}</code> &amp; price to <code>{unit}{clean_px:.2f}</code>"
            return "LOT_UPDATED", f"✏️ Updated <b>{sym_disp}</b> lot ({dt_clean}) to {clean_qty:g} @ {unit}{clean_px:.2f}"

    add_to_watchlist(
        conn=conn,
        market=clean_mkt,
        ticker=clean_tkr,
        company=company.strip() or sym_disp,
        entry_price=clean_px,
        entry_fx=clean_fx,
        shares=clean_qty,
        entry_score=50,
        notes=notes.strip() or f"Order receipt ({dt_clean})",
        status="INVESTED",
        sleeve_horizon=sleeve_horizon,
        stop_price=round(clean_px * (0.85 if sleeve_horizon == "CORE_LONG" else 0.94), 2),
        breakeven_pct=breakeven_pct,
        added_date=dt_clean,
    )
    return "LOT_ADDED", f"➕ Added <b>{sym_disp}</b> ({clean_qty:g} @ {unit}{clean_px:.2f} on {dt_clean})"


def promote_to_invested(
    conn: sqlite3.Connection,
    row_id: int,
    fill_price: float,
    fill_fx: float,
    shares: float,
    sleeve_horizon: str,
    stop_price: float,
    breakeven_pct: float,
    buy_date: str | None = None,
) -> None:
    migrate_watchlist_schema(conn)
    next_rev, target_exit = _default_schedule(sleeve_horizon)
    today_str = (buy_date or datetime.now().strftime("%Y-%m-%d"))[:10]
    clean_stop = round(float(stop_price), 2) if stop_price > 0 else round(float(fill_price) * 0.92, 2)
    clean_px = round(float(fill_price), 4)
    clean_fx = round(float(fill_fx), 4)
    clean_qty = round(float(shares), 6)

    cur = conn.cursor()
    cur.execute("SELECT market, ticker, notes FROM watchlist WHERE id = ?", (int(row_id),))
    meta_row = cur.fetchone()

    cur.execute(
        """
        UPDATE watchlist
        SET status = 'INVESTED',
            entry_price = ?,
            entry_fx = ?,
            shares = ?,
            added_date = ?,
            sleeve_horizon = ?,
            stop_price = ?,
            peak_price = ?,
            breakeven_pct = ?,
            next_review_date = ?,
            target_exit_date = ?,
            alert_status = 'OK',
            alert_message = ''
        WHERE id = ?
        """,
        (
            clean_px,
            clean_fx,
            clean_qty,
            today_str,
            sleeve_horizon,
            clean_stop,
            clean_px,
            round(float(breakeven_pct), 2),
            next_rev,
            target_exit,
            int(row_id),
        ),
    )

    if meta_row and clean_qty > 0:
        mkt, tkr, notes = meta_row
        is_in = str(mkt).upper() == "IN" or str(tkr).upper().endswith(".NS")
        cur.execute("DELETE FROM trade_lots WHERE watchlist_id = ?", (int(row_id),))
        cur.execute(
            """
            INSERT INTO trade_lots (
                watchlist_id, market, ticker, buy_date, buy_price, buy_fx,
                initial_qty, remaining_qty, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                int(row_id),
                str(mkt).upper(),
                str(tkr).upper(),
                today_str,
                clean_px,
                1.0 if is_in else max(1.0, clean_fx),
                clean_qty,
                clean_qty,
                str(notes or f"Bought ({today_str})"),
            ),
        )
    conn.commit()


def close_watchlist_position(
    conn: sqlite3.Connection,
    row_id: int,
    exit_price: float,
    exit_fx: float,
    close_note: str = "",
    sell_qty: float | None = None,
    exit_date: str | None = None,
) -> float:
    """
    Logs a full or partial FIFO exit, deducts oldest lots first, computes realized P&L in INR,
    and either marks the position CLOSED (treating rounding dust <=0.001 or <=0.2% as a full close)
    or leaves remaining lots INVESTED.
    """
    migrate_watchlist_schema(conn)
    row_id_int = int(row_id)
    _ensure_initial_lot(conn, row_id_int)

    cur = conn.cursor()
    cur.execute(
        """
        SELECT market, ticker, company, entry_price, entry_fx, shares, entry_score,
               sleeve_horizon, breakeven_pct, notes, status
        FROM watchlist WHERE id = ?
        """,
        (row_id_int,),
    )
    row = cur.fetchone()
    if not row:
        return 0.0

    mkt, tkr, comp, e_px, e_fx, total_sh, e_score, slv, be_pct, old_notes, st_flag = row
    is_in = str(mkt).upper() == "IN" or str(tkr).upper().endswith(".NS")
    total_sh_f = float(total_sh or 0.0)
    ex_px = float(exit_price)
    ex_fx = 1.0 if is_in else max(1.0, float(exit_fx or 1.0))
    san_exit, ok_exit = _sanitize_trade_date(exit_date)
    today_str = san_exit if (exit_date and ok_exit) else datetime.now().strftime("%Y-%m-%d")

    qty_to_sell = total_sh_f if (sell_qty is None or float(sell_qty) <= 0) else min(total_sh_f, float(sell_qty))

    rem_after = max(0.0, total_sh_f - qty_to_sell)
    dust_tol = max(0.001, total_sh_f * 0.002)
    is_partial = rem_after > dust_tol
    if not is_partial:
        qty_to_sell = total_sh_f

    cur.execute(
        """
        SELECT id, buy_date, buy_price, buy_fx, remaining_qty
        FROM trade_lots
        WHERE watchlist_id = ? AND remaining_qty > 1e-8
        ORDER BY buy_date ASC, id ASC
        """,
        (row_id_int,),
    )
    lots = cur.fetchall()

    rem_to_allocate = qty_to_sell
    realized_inr = 0.0
    consumed_desc: list[str] = []

    if lots:
        for lot_id, b_date, b_px, b_fx, l_rem in lots:
            if rem_to_allocate <= 1e-8:
                break
            l_rem_f = float(l_rem)
            take = min(l_rem_f, rem_to_allocate)
            b_px_f = float(b_px)
            b_fx_f = 1.0 if is_in else max(1.0, float(b_fx))

            cost_inr = b_px_f * take * b_fx_f
            proc_inr = ex_px * take * ex_fx
            realized_inr += proc_inr - cost_inr
            consumed_desc.append(f"{take:g}@{b_px_f:.2f}({b_date})")

            new_lot_rem = max(0.0, round(l_rem_f - take, 6))
            cur.execute(
                "UPDATE trade_lots SET remaining_qty = ? WHERE id = ?",
                (new_lot_rem, int(lot_id)),
            )
            rem_to_allocate -= take
    else:
        e_fx_eff = 1.0 if is_in else max(1.0, float(e_fx or 1.0))
        realized_inr = (ex_px * qty_to_sell * ex_fx) - (float(e_px or 0.0) * qty_to_sell * e_fx_eff)

    realized_inr = round(realized_inr, 2)

    if not is_partial:
        cur.execute("UPDATE trade_lots SET remaining_qty = 0.0 WHERE watchlist_id = ?", (row_id_int,))
        merged_note = f"{old_notes or ''} | Closed {today_str} ({','.join(consumed_desc)}): {close_note}".strip(" |")
        cur.execute(
            """
            UPDATE watchlist
            SET status = 'CLOSED',
                shares = ?,
                exit_price = ?,
                exit_fx = ?,
                exit_date = ?,
                realized_pnl_inr = ?,
                alert_status = 'OK',
                alert_message = '',
                notes = ?
            WHERE id = ?
            """,
            (round(qty_to_sell, 6), round(ex_px, 4), round(ex_fx, 4), today_str, realized_inr, merged_note, row_id_int),
        )
    else:
        cur.execute(
            """
            SELECT buy_date, buy_price, buy_fx, remaining_qty
            FROM trade_lots
            WHERE watchlist_id = ? AND remaining_qty > 1e-8
            ORDER BY buy_date ASC, id ASC
            """,
            (row_id_int,),
        )
        rem_lots = cur.fetchall()
        rem_qty = sum(float(x[3]) for x in rem_lots)
        rem_notional = sum(float(x[1]) * float(x[3]) for x in rem_lots)
        new_avg_px = (rem_notional / rem_qty) if rem_qty > 0 else float(e_px)
        new_avg_fx = (
            1.0
            if is_in
            else (
                sum(float(x[1]) * float(x[2]) * float(x[3]) for x in rem_lots) / rem_notional
                if rem_notional > 0
                else float(e_fx or 1.0)
            )
        )
        earliest_rem_date = str(rem_lots[0][0])[:10] if rem_lots else today_str

        merged_note = f"{old_notes or ''} | Partial FIFO sell -{qty_to_sell:g} @ {ex_px:.2f} ({today_str})".strip(" |")
        cur.execute(
            """
            UPDATE watchlist
            SET entry_price = ?,
                entry_fx = ?,
                shares = ?,
                added_date = ?,
                notes = ?
            WHERE id = ?
            """,
            (round(new_avg_px, 4), round(new_avg_fx, 4), round(rem_qty, 6), earliest_rem_date, merged_note, row_id_int),
        )

        closed_note = f"FIFO partial exit ({','.join(consumed_desc)}): {close_note}".strip(" :")
        cur.execute(
            """
            INSERT INTO watchlist (
                added_date, market, ticker, company, entry_price, entry_fx, shares,
                entry_score, notes, status, sleeve_horizon, breakeven_pct,
                exit_price, exit_fx, exit_date, realized_pnl_inr, alert_status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'CLOSED', ?, ?, ?, ?, ?, ?, 'OK')
            """,
            (
                earliest_rem_date,
                mkt,
                tkr,
                comp,
                round(float(e_px), 4),
                round(1.0 if is_in else float(e_fx or 1.0), 4),
                round(qty_to_sell, 6),
                int(e_score or 0),
                closed_note,
                slv,
                float(be_pct or 0.24),
                round(ex_px, 4),
                round(ex_fx, 4),
                today_str,
                realized_inr,
            ),
        )

    conn.commit()
    return realized_inr


def snooze_watchlist_review(conn: sqlite3.Connection, row_id: int, days: int | str = 7) -> None:
    migrate_watchlist_schema(conn)
    if isinstance(days, str):
        days = 30 if days.strip().upper() == "CORE_LONG" else 7
    new_rev = (datetime.now().date() + timedelta(days=int(days))).isoformat()
    conn.execute(
        """
        UPDATE watchlist
        SET next_review_date = ?,
            alert_status = 'OK',
            alert_message = ''
        WHERE id = ?
        """,
        (new_rev, int(row_id)),
    )
    conn.commit()


def remove_from_watchlist(conn: sqlite3.Connection, row_id: int) -> None:
    migrate_watchlist_schema(conn)
    conn.execute("DELETE FROM trade_lots WHERE watchlist_id = ?", (int(row_id),))
    conn.execute("DELETE FROM watchlist WHERE id = ?", (int(row_id),))
    conn.commit()


def save_daily_scores(conn: sqlite3.Connection, rows: list[dict]) -> None:
    if not rows:
        return
    conn.executemany(
        """
        INSERT OR REPLACE INTO daily_scores (
            run_date, market, ticker, source_group, close_usd, score, tier, reasons
        ) VALUES (:run_date, :market, :ticker, :source_group, :close_usd, :score, :tier, :reasons)
        """,
        rows,
    )
    conn.commit()


def update_watchlist_check(
    conn: sqlite3.Connection,
    row_id: int,
    peak_price: float,
    alert_status: str,
    alert_message: str,
    checked_at: str | None = None,
) -> None:
    migrate_watchlist_schema(conn)
    ts = checked_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn.execute(
        """
        UPDATE watchlist
        SET peak_price = MAX(COALESCE(peak_price, 0), ?),
            alert_status = ?,
            alert_message = ?,
            last_checked = ?
        WHERE id = ?
        """,
        (round(float(peak_price), 4), str(alert_status), str(alert_message), ts, int(row_id)),
    )
    conn.commit()


def get_watchlist(conn: sqlite3.Connection) -> pd.DataFrame:
    migrate_watchlist_schema(conn)
    return pd.read_sql_query("SELECT * FROM watchlist ORDER BY added_date DESC, id DESC", conn)


def _format_mobile_html(raw_text: str) -> str:
    import html
    escaped = html.escape(raw_text)
    escaped = re.sub(r"^#{1,4}\s*(.+)$", r"\n<b>📌 \1</b>", escaped, flags=re.MULTILINE)
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escaped)
    escaped = re.sub(r"(?<!\*)\*([^*\n]+?)\*(?!\*)", r"<b>\1</b>", escaped)
    escaped = re.sub(r"`([^`\n]+?)`", r"<code>\1</code>", escaped)
    escaped = re.sub(r"^-{3,}$", "", escaped, flags=re.MULTILINE)
    return re.sub(r"\n{3,}", "\n\n", escaped).strip()


def _send_telegram_html_chunked(text: str, limit: int = 3800) -> None:
    import requests
    from paths import ENV_FILE
    from llm_router import load_project_env

    here = Path(__file__).resolve().parent
    env: dict[str, str] = {}
    for candidate in (here.parent / ".env", here / ".env", Path(ENV_FILE)):
        if candidate.exists():
            env.update(load_project_env(candidate))

    token = env.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = env.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        return

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    while text:
        if len(text) <= limit:
            chunk, text = text, ""
        else:
            split_at = text.rfind("\n", 0, limit)
            if split_at <= 0:
                split_at = limit
            chunk, text = text[:split_at], text[split_at:].lstrip()

        resp = requests.post(
            url,
            json={"chat_id": chat_id, "text": chunk, "parse_mode": "HTML", "disable_web_page_preview": True},
            timeout=15,
        )
        if not resp.ok:
            plain = re.sub(r"<[^>]+>", "", chunk)
            requests.post(url, json={"chat_id": chat_id, "text": plain}, timeout=15)
        if text:
            time.sleep(0.35)


def _send_discord_markdown_chunked(html_text: str, limit: int = 1900) -> None:
    import html
    import requests
    from paths import ENV_FILE
    from llm_router import load_project_env

    here = Path(__file__).resolve().parent
    env: dict[str, str] = {}
    for candidate in (here.parent / ".env", here / ".env", Path(ENV_FILE)):
        if candidate.exists():
            env.update(load_project_env(candidate))

    md = re.sub(r"<b>(.*?)</b>", r"**\1**", html_text, flags=re.DOTALL)
    md = re.sub(r"<i>(.*?)</i>", r"*\1*", md, flags=re.DOTALL)
    md = re.sub(r"<code>(.*?)</code>", r"`\1`", md, flags=re.DOTALL)
    md = html.unescape(re.sub(r"<[^>]+>", "", md))

    bot_token = env.get("DISCORD_BOT_TOKEN", "").strip()
    channel_id = env.get("DISCORD_CHANNEL_ID", "").strip()
    webhook_url = env.get("DISCORD_WEBHOOK_URL", "").strip()

    while md:
        if len(md) <= limit:
            chunk, md = md, ""
        else:
            split_at = md.rfind("\n", 0, limit)
            if split_at <= 0:
                split_at = limit
            chunk, md = md[:split_at], md[split_at:].lstrip()

        if bot_token and channel_id:
            requests.post(
                f"https://discord.com/api/v10/channels/{channel_id}/messages",
                headers={"Authorization": f"Bot {bot_token}", "Content-Type": "application/json"},
                json={"content": chunk},
                timeout=15,
            )
        elif webhook_url:
            requests.post(webhook_url, json={"content": chunk}, timeout=15)
        if md:
            time.sleep(0.35)


def _dispatch_html(html_text: str, targets: set[str]) -> None:
    if not targets or "telegram" in targets:
        _send_telegram_html_chunked(html_text)
    if "discord" in targets:
        _send_discord_markdown_chunked(html_text)


def _coalesce_offline_queue(rows: list[dict]) -> tuple[list[dict], int]:
    if len(rows) <= 1:
        return rows, 0

    kept: list[dict] = []
    seen_singleton_types: set[str] = set()
    seen_edit_keys: set[str] = set()
    dropped = 0

    for row in reversed(rows):
        ev_type = str(row.get("event_type") or "")
        payload = row.get("payload") or {}
        ch = str(payload.get("reply_channel") or "telegram").lower()

        if ev_type == "SCREENSHOT_BUNDLE":
            kept.append(row)
        elif ev_type in ("PORTFOLIO_QUERY", "FORCE_AUDIT", "RUN_MONITOR", "TAX_QUERY", "HISTORY_QUERY", "LIMIT_QUERY"):
            norm_type = "FORCE_AUDIT" if ev_type in ("FORCE_AUDIT", "RUN_MONITOR") else ev_type
            key = f"{norm_type}:{ch}"
            if key in seen_singleton_types:
                dropped += 1
                continue
            seen_singleton_types.add(key)
            kept.append(row)
        elif ev_type == "CHAT_COMMAND":
            act = str(payload.get("action") or "").upper()
            tkr = str(payload.get("ticker") or "").upper()
            st_filter = str(payload.get("status") or "").upper()
            if act == "EDIT_POSITION" and tkr:
                key = f"EDIT:{tkr}:{st_filter}"
                if key in seen_edit_keys:
                    dropped += 1
                    continue
                seen_edit_keys.add(key)
            kept.append(row)
        else:
            kept.append(row)

    kept.reverse()
    return kept, dropped


def format_indmoney_stop_card(
    ticker: str,
    shares: float,
    avg_price: float,
    live_price: float,
    is_in: bool,
    buffers: tuple[float, ...] = (0.05, 0.08, 0.10),
) -> str:
    unit = "₹" if is_in else "$"
    cost = avg_price * shares
    ret_pct = ((live_price - avg_price) / avg_price * 100.0) if avg_price > 0 else 0.0

    whole_qty = int(shares) if not is_in else int(round(shares))
    frac_rem = max(0.0, shares - whole_qty)
    covered_pct = (whole_qty / shares * 100.0) if shares > 0 else 0.0

    lines = [
        f"🛡️ <b>Trailing Stop Guide: {ticker.replace('.NS', '')}</b> ({ret_pct:+.2f}%)"
    ]
    if not is_in and frac_rem > 1e-6 and whole_qty >= 1:
        lines.append(
            f"• <b>INDmoney Split:</b> Set 3-Mo Stop on <code>{whole_qty}</code> whole sh "
            f"(~{covered_pct:.1f}% covered); <code>{frac_rem:.4f}</code> sh (~{unit}{frac_rem * live_price:.2f}) uncovered."
        )
    for buf in buffers:
        stop_px = live_price * (1.0 - buf)
        gross_val = stop_px * shares
        locked = gross_val - cost
        locked_pct = ((stop_px - avg_price) / avg_price * 100.0) if avg_price > 0 else 0.0
        lines.append(
            f"• <b>{int(buf * 100)}% Buffer:</b> Stop <code>{unit}{stop_px:.2f}</code> "
            f"→ locks <code>{unit}{locked:+.2f}</code> ({locked_pct:+.2f}%)"
        )
    return "\n".join(lines)


def _mobile_regime_summary(capital_inr: float, spot_fx: float, fx_markup_pct: float = 0.85) -> str:
    """Compact mobile version of app.py's cross-market ROI optimizer."""
    proxies = {
        "US Tech (QQQ)": ("QQQ", "US"),
        "US Broad (SPY)": ("SPY", "US"),
        "India (NIFTY 50)": ("^NSEI", "IN"),
        "UCITS (IWDA.L)": ("IWDA.L", "UCITS"),
        "Gold (GLD)": ("GLD", "GOLD"),
    }
    try:
        df = yf.download(
            tickers=[v[0] for v in proxies.values()],
            period="7mo",
            interval="1d",
            group_by="ticker",
            auto_adjust=True,
            threads=True,
            progress=False,
        )
    except Exception:
        return ""
    if df.empty or not isinstance(df.columns, pd.MultiIndex):
        return ""
    avail = set(df.columns.get_level_values(0))
    stats = []
    for label, (sym, sl) in proxies.items():
        if sym not in avail:
            continue
        close = df[sym]["Close"].dropna()
        if len(close) < 30:
            continue
        r1m = ((close.iloc[-1] / close.iloc[-21]) - 1.0) * 100.0 if len(close) >= 22 else 0.0
        r6m = ((close.iloc[-1] / close.iloc[max(0, len(close) - 126)]) - 1.0) * 100.0
        vol = float(close.pct_change().dropna().std() * (252 ** 0.5) * 100.0)
        stats.append((label, sl, r1m, r6m, r1m - vol * 0.10, r6m - vol * 0.25))
    if not stats:
        return ""
    best_st = max(stats, key=lambda x: x[4])
    best_lt = max(stats, key=lambda x: x[5])
    return (
        "🧭 <b>Where to Invest Right Now (Cross-Market)</b>\n"
        f"• <b>Short-Term Leader (1–6w):</b> {best_st[0]} (<code>{best_st[2]:+.1f}%</code> 1M)\n"
        f"• <b>Long-Term Leader (1–3y+):</b> {best_lt[0]} (<code>{best_lt[3]:+.1f}%</code> 6M)"
    )


def run_headless_market_scan(
    scan_mode: str = "all_global",
    capital_inr: float = 5000.0,
    engine: str = "python",
    top_n: int = 10,
    strict_liquidity: bool = True,
    fx_markup_pct: float = 0.85,
) -> str:
    """Headless mobile version of app.py's market scanner with Python Top 10 or Multi-AI Council Top 3."""
    import yaml
    from paths import CONFIG_DIR
    from universe_us import get_us_universe, get_us_name_map
    from universe_in import get_in_universe, get_in_name_map, get_in_etf_universe, get_in_etf_name_map
    from features import extract_features
    from scorer import score_stock, rank_all_stocks

    mode_labels = {
        "all_global": "Global (US + India NSE)",
        "us_all": "All US Stocks",
        "us_tech": "US Tech / Nasdaq",
        "india_nse": "India NSE",
        "all_indmoney": "Full INDmoney Catalog",
        "all_etfs": "All ETFs & Bundles",
    }
    clean_mode = scan_mode if scan_mode in mode_labels else "all_global"
    use_ai_council = str(engine).lower() in ("ai", "ai_council", "council", "multipass")
    weights_cfg = yaml.safe_load((CONFIG_DIR / "weights.yaml").read_text(encoding="utf-8"))
    conn = init_db()

    def _scan_one(sub_mode: str) -> tuple[list[dict], float, dict[str, str]]:
        is_in = sub_mode == "india_nse"
        is_etf = sub_mode == "all_etfs"
        cfg_p = CONFIG_DIR / "markets" / ("in.yaml" if is_in else "us.yaml")
        m_cfg = yaml.safe_load(cfg_p.read_text(encoding="utf-8"))
        if is_in:
            tkrs = get_in_universe(max_tickers=0)
            min_px = float(m_cfg.get("universe", {}).get("min_price_inr", 50.0))
            n_map = get_in_name_map()
        elif is_etf:
            tkrs = list(dict.fromkeys(get_us_universe(mode="all_etfs", max_tickers=0) + get_in_etf_universe(max_tickers=0)))
            min_px = 5.0 if strict_liquidity else 2.0
            n_map = {**get_us_name_map("all_etfs"), **get_in_etf_name_map()}
        else:
            tkrs = get_us_universe(mode=sub_mode, max_tickers=0)
            min_px = 2.0
            n_map = get_us_name_map(sub_mode)

        min_vol = (25_000.0 if is_etf else 100_000.0) if strict_liquidity else (2_000.0 if is_etf else 15_000.0)
        bundle = download_bulk_ohlcv(tkrs, m_cfg["benchmark"], "USDINR=X")
        feat = extract_features(bundle["history"], tkrs, m_cfg["benchmark"], min_price_usd=min_px, min_avg_vol=min_vol)

        prelim = []
        for sym, f_data in feat["stocks"].items():
            sc, _, _ = score_stock(sym, f_data, {}, weights_cfg)
            prelim.append((sc, f_data["rel_strength_pct"], sym))
        prelim.sort(reverse=True)
        pool = [sym for _, _, sym in prelim[: max(top_n + 8, 20)]]

        meta = fetch_ticker_catalysts(pool)
        top_feat = {"benchmark_chg": feat["benchmark_chg"], "stocks": {s: feat["stocks"][s] for s in pool}}
        ranked = rank_all_stocks(conn, "ETF" if is_etf else m_cfg["market"], top_feat, meta, weights_cfg, {})
        for r in ranked:
            f_i = feat["stocks"].get(r["ticker"], {})
            r["atr_14"] = f_i.get("atr_14", round(float(r["price_usd"]) * 0.025, 2))
            r["atr_pct"] = f_i.get("atr_pct", 2.5)
        return ranked, float(bundle.get("fx_rate") or 92.98), n_map

    if clean_mode == "all_global":
        us_r, fx_spot, us_names = _scan_one("us_all")
        in_r, _, in_names = _scan_one("india_nse")
        ranked_all = sorted(us_r + in_r, key=lambda x: (x["score"], x["rel_strength_pct"]), reverse=True)[:15]
        name_map = {**us_names, **in_names}
    else:
        ranked_all, fx_spot, name_map = _scan_one(clean_mode)
        ranked_all = ranked_all[:15]

    conn.close()
    if not ranked_all:
        return f"⚠️ <b>Market Scan ({mode_labels[clean_mode]}):</b> No liquid candidates matched."

    eff_fx = round(fx_spot * (1.0 + fx_markup_pct / 100.0), 2)
    eng_tag = "Multi-AI Council (Top 3 Deep Dive)" if use_ai_council else "Python Quant (Top 10)"
    lines = [
        f"📡 <b>Market Scan: {mode_labels[clean_mode]}</b>",
        f"⚙️ Engine: <b>{eng_tag}</b> • Capital: <code>₹{capital_inr:,.0f}</code> • Eff. FX: <code>₹{eff_fx:.2f}</code>\n",
    ]

    regime_block = _mobile_regime_summary(capital_inr, fx_spot, fx_markup_pct)
    if regime_block:
        lines.append(regime_block + "\n")

    if use_ai_council:
        try:
            from llm_router import OmniLLMRouter
            from consensus_engine import run_multipass_consensus

            router = OmniLLMRouter(mode="free_first")
            pmap = router.get_provider_models_map(mode="free_first")
            enabled = list(pmap.keys())
            pinned = {p: router.pick_cost_safe_default(mods) for p, mods in pmap.items()}
            cands = []
            for r in ranked_all[:12]:
                sym = str(r["ticker"]).replace(".NS", "")
                cands.append({**r, "DisplayTicker": sym, "Company": name_map.get(sym, sym)})

            mp_out = run_multipass_consensus(
                router=router,
                enabled_providers=enabled,
                pinned_models=pinned,
                candidates=cands,
                market_label=mode_labels[clean_mode],
                capital_inr=capital_inr,
                effective_fx=eff_fx,
                is_india=(clean_mode == "india_nse"),
                roi_guidance=regime_block,
            )
            if mp_out.get("ok") and mp_out.get("consensus_rows"):
                lines.append("🧠 <b>AI Council Top 3 Picks (Cross-Checked)</b>")
                for row in mp_out["consensus_rows"][:3]:
                    sym = row["ticker"]
                    comp = name_map.get(sym, sym)
                    lines.append(
                        f"<b>#{int(row['Consensus Rank'])} {comp} ({sym})</b> — "
                        f"<code>{row['Consensus Score']:.1f}</code> • <i>{row['Agreement']}</i>\n"
                        f"  ↳ <b>Why:</b> {row.get('Consensus Thesis', '')}\n"
                        f"  ⚠️ <b>Risk:</b> {row.get('Key Risk Flag', '')}"
                    )
                if mp_out.get("chair_summary"):
                    lines.append("\n" + _format_mobile_html(mp_out["chair_summary"][:900]) + "\n")
            else:
                lines.append(f"⚠️ <i>AI Council fallback ({mp_out.get('error', 'unavailable')}) — showing Python Quant Top 10:</i>\n")
        except Exception as exc:
            lines.append(f"⚠️ <i>AI Council skipped ({exc}) — showing Python Quant Top 10:</i>\n")

    show_n = 10 if not use_ai_council else 5
    lines.append(f"📊 <b>Python Quant Top {min(show_n, len(ranked_all))}</b>")
    for i, r in enumerate(ranked_all[:show_n], start=1):
        raw_t = str(r["ticker"])
        sym = raw_t.replace(".NS", "")
        comp = name_map.get(sym, sym)
        is_in = raw_t.endswith(".NS")
        px = float(r["price_usd"])
        unit = "₹" if is_in else "$"
        if is_in:
            qty = int(capital_inr // px) if px > 0 else 0
            alloc_str = f"<code>{qty}</code> sh (NSE)"
        else:
            usd_cap = capital_inr / max(1.0, eff_fx)
            qty = round(usd_cap / px, 4) if px > 0 else 0.0
            alloc_str = f"<code>{qty:.4f}</code> sh (~${usd_cap:,.2f})"
        lines.append(
            f"<b>#{i} {comp} ({sym})</b> — <code>{r['score']}/100</code> ({r['tier']})\n"
            f"  {unit}{px:.2f} • Day {r['day_chg_pct']:+.2f}% • Vol {r['rel_vol']}x • {alloc_str}"
        )
    return "\n".join(lines)


def drain_supabase_inbox(conn: sqlite3.Connection | None = None) -> list[str]:
    import requests
    from paths import ENV_FILE
    from llm_router import OmniLLMRouter, load_project_env
    from receipt_vision import infer_default_sleeve

    here = Path(__file__).resolve().parent
    env: dict[str, str] = {}
    for candidate in (here.parent / ".env", here / ".env", Path(ENV_FILE)):
        if candidate.exists():
            env.update(load_project_env(candidate))

    sb_url = env.get("SUPABASE_URL", "").strip().rstrip("/")
    if sb_url.endswith("/rest/v1"):
        sb_url = sb_url[:-8]
    sb_key = env.get("SUPABASE_SERVICE_ROLE_KEY", "").strip()
    if not sb_url or not sb_key:
        return []

    headers = {
        "apikey": sb_key,
        "Content-Type": "application/json",
    }
    if not sb_key.startswith("sb_"):
        headers["Authorization"] = f"Bearer {sb_key}"

    endpoint = f"{sb_url}/rest/v1/portfolio_inbox"

    try:
        resp = requests.get(f"{endpoint}?select=*&order=id.asc", headers=headers, timeout=15)
        if resp.status_code != 200:
            print(f"[Supabase Inbox Error {resp.status_code}]: {resp.text[:200]}", flush=True)
            return []
        raw_rows = resp.json()
    except Exception as exc:
        print(f"[Supabase Inbox Connection Error]: {exc}", flush=True)
        return []

    if not raw_rows:
        return []

    all_fetched_ids = [int(r["id"]) for r in raw_rows]
    try:
        id_list = ",".join(str(i) for i in all_fetched_ids)
        requests.delete(f"{endpoint}?id=in.({id_list})", headers=headers, timeout=15)
    except Exception as exc:
        print(f"[Supabase DELETE Error]: {exc}", flush=True)

    rows, dropped_dups = _coalesce_offline_queue(raw_rows)

    own_conn = conn is None
    if own_conn:
        conn = init_db()

    applied_logs: list[str] = []
    discord_logs: list[str] = []
    if dropped_dups > 0:
        applied_logs.append(f"🛡️ Coalesced & dropped {dropped_dups} duplicate offline query/edit request(s)")

    run_audit_targets: set[str] = set()
    portfolio_targets: set[str] = set()
    tax_targets: set[str] = set()
    history_targets: set[str] = set()
    limits_targets: set[str] = set()
    scan_requests: list[tuple[str, str, float, str]] = []

    wl_pre = get_watchlist(conn)
    syms_pre = wl_pre[wl_pre["status"].isin(["WATCHING", "INVESTED"])]["ticker"].tolist() if not wl_pre.empty else []
    _, spot_fx = fetch_usd_normalized_quotes(syms_pre)

    ticker_aliases: dict[str, str] = {
        "USPY": "ISPY.L",
        "USPY (LSE)": "ISPY.L",
        "USPY.L": "ISPY.L",
    }

    for row in rows:
        row_pk = int(row["id"])
        ev_type = str(row.get("event_type") or "")
        payload = row.get("payload") or {}
        reply_ch = str(payload.get("reply_channel") or "telegram").lower()

        def _log(msg: str, ch: str = reply_ch) -> None:
            applied_logs.append(msg)
            if ch == "discord":
                discord_logs.append(msg)

        try:
            if ev_type == "PORTFOLIO_QUERY":
                portfolio_targets.add(reply_ch)

            elif ev_type in ("RUN_MONITOR", "FORCE_AUDIT"):
                run_audit_targets.add(reply_ch)

            elif ev_type == "TAX_QUERY":
                tax_targets.add(reply_ch)

            elif ev_type == "HISTORY_QUERY":
                history_targets.add(reply_ch)

            elif ev_type == "LIMIT_QUERY":
                limits_targets.add(reply_ch)

            elif ev_type == "SCAN_MARKET":
                s_mode = str(payload.get("mode") or "all_global").strip().lower()
                s_amt = float(payload.get("amount_inr") or 5000.0)
                s_eng = str(payload.get("engine") or "python").strip().lower()
                scan_requests.append((reply_ch, s_mode, s_amt, s_eng))

            elif ev_type == "LIMIT_ADD":
                lid = add_limiter(
                    conn,
                    ticker=str(payload.get("ticker") or ""),
                    trigger_price=float(payload.get("trigger_price") or 0.0),
                    limit_price=float(payload["limit_price"]) if payload.get("limit_price") else None,
                    shares=float(payload["shares"]) if payload.get("shares") else None,
                    start_date=payload.get("start_date"),
                    end_date=payload.get("end_date"),
                    days=int(payload.get("days") or 90),
                    notes=str(payload.get("notes") or ""),
                )
                _log(f"🛡️ Logged Limiter #{lid} for <b>{str(payload.get('ticker')).upper()}</b> (trigger {payload.get('trigger_price')})")

            elif ev_type == "LIMIT_CANCEL":
                n_canc = cancel_limiter(conn, str(payload.get("target") or ""))
                _log(f"🧹 Cancelled <b>{n_canc}</b> active limiter(s) for <code>{payload.get('target')}</code>")

            elif ev_type == "WIPE_PORTFOLIO":
                cur = conn.cursor()
                cur.execute(
                    "DELETE FROM trade_lots WHERE watchlist_id IN (SELECT id FROM watchlist WHERE status IN ('WATCHING', 'INVESTED'))"
                )
                cur.execute("DELETE FROM watchlist WHERE status IN ('WATCHING', 'INVESTED')")
                conn.commit()
                _log("🧨 Wiped all open & watchlist positions cleanly — ready for fresh broker screenshots")

            elif ev_type == "SCREENSHOT_BUNDLE":
                doc_type = str(payload.get("doc_type") or "ORDER").upper()
                for it in payload.get("items") or []:
                    tkr = str(it.get("ticker") or "").strip().upper().replace(".NS", "").replace(".BO", "")
                    if not tkr:
                        continue
                    tkr = ticker_aliases.get(tkr, tkr)
                    mkt = "IN" if str(it.get("market") or "").upper() == "IN" else "US"
                    is_in = mkt == "IN"
                    db_tkr = f"{tkr}.NS" if is_in else tkr
                    comp = str(it.get("company") or tkr).strip()
                    shares = float(it.get("shares") or 0.0)
                    avg_px = float(it.get("avg_price") or 0.0)
                    if shares <= 0 or avg_px <= 0:
                        continue
                    eff_fx = 1.0 if is_in else round(spot_fx * 1.028, 2)
                    dt_str, has_explicit_dt = _sanitize_trade_date(it.get("trade_date"))
                    slv = infer_default_sleeve(tkr, comp)

                    if str(it.get("order_status") or "").upper() == "PENDING":
                        add_to_watchlist(
                            conn=conn, market=mkt, ticker=db_tkr, company=comp,
                            entry_price=avg_px, entry_fx=eff_fx, shares=shares, entry_score=50,
                            notes=f"[Cloud Inbox Pending • {dt_str}]", status="WATCHING",
                            sleeve_horizon=slv,
                            stop_price=round(avg_px * (0.85 if slv == "CORE_LONG" else 0.94), 2),
                            breakeven_pct=0.24 if is_in else 2.30, added_date=dt_str,
                        )
                        _log(f"⏳ Queued pending <b>{db_tkr}</b> ({shares:g} @ {avg_px:.2f}) to Watchlist")

                    elif str(it.get("side") or "").upper() == "SELL":
                        wl_s = get_watchlist(conn)
                        clean_sell_sym = tkr.replace(".NS", "").replace(".BO", "").upper()
                        cand = (
                            wl_s[
                                (wl_s["status"] == "INVESTED")
                                & (
                                    wl_s["ticker"]
                                    .str.replace(".NS", "", regex=False)
                                    .str.replace(".BO", "", regex=False)
                                    .str.upper()
                                    == clean_sell_sym
                                )
                            ]
                            if not wl_s.empty
                            else wl_s
                        )
                        if not cand.empty:
                            tid_s = int(cand.iloc[0]["id"])
                            pnl_s = close_watchlist_position(
                                conn, tid_s, exit_price=avg_px, exit_fx=eff_fx,
                                close_note=f"Sold via screenshot ({dt_str})",
                                sell_qty=shares,
                                exit_date=dt_str if has_explicit_dt else None,
                            )
                            unit_s = "₹" if is_in else "$"
                            _log(
                                f"🚪 Screenshot SELL <b>{clean_sell_sym}</b> ({shares:g} @ {unit_s}{avg_px:.2f} on {dt_str}) "
                                f"→ Realized P&amp;L: <b>₹{pnl_s:+,.0f}</b>"
                            )
                        else:
                            closed_cand = (
                                wl_s[
                                    (wl_s["status"] == "CLOSED")
                                    & (
                                        wl_s["ticker"]
                                        .str.replace(".NS", "", regex=False)
                                        .str.replace(".BO", "", regex=False)
                                        .str.upper()
                                        == clean_sell_sym
                                    )
                                ]
                                if not wl_s.empty
                                else wl_s
                            )
                            if not closed_cand.empty:
                                c_row = closed_cand.iloc[0]
                                cid = int(c_row["id"])
                                e_px = float(c_row["entry_price"] or 0.0)
                                e_fx = 1.0 if is_in else max(1.0, float(c_row["entry_fx"] or eff_fx))
                                new_pnl = round((avg_px * shares * eff_fx) - (e_px * shares * e_fx), 2)
                                new_exit_dt = dt_str if has_explicit_dt else str(c_row["exit_date"])[:10]
                                conn.execute(
                                    """
                                    UPDATE watchlist
                                    SET exit_price = ?, exit_fx = ?, exit_date = ?,
                                        realized_pnl_inr = ?,
                                        notes = COALESCE(notes, '') || ?
                                    WHERE id = ?
                                    """,
                                    (
                                        round(avg_px, 4),
                                        round(eff_fx, 4),
                                        new_exit_dt,
                                        new_pnl,
                                        f" | Recalibrated from sell screenshot ({new_exit_dt})",
                                        cid,
                                    ),
                                )
                                conn.commit()
                                unit_s = "₹" if is_in else "$"
                                _log(
                                    f"🔄 Recalibrated CLOSED <b>{clean_sell_sym}</b> ({shares:g} @ {unit_s}{avg_px:.2f} on {new_exit_dt}) "
                                    f"→ Realized P&amp;L: <b>₹{new_pnl:+,.0f}</b>"
                                )
                            else:
                                _log(f"⚠️ Screenshot SELL for <b>{clean_sell_sym}</b> skipped (no open or closed row found)")

                        init_limiters_table(conn)
                        stale_lims = conn.execute(
                            "SELECT id, trigger_price, end_date FROM active_limiters WHERE UPPER(REPLACE(ticker, '.NS', '')) = ? AND status = 'ACTIVE'",
                            (clean_sell_sym,),
                        ).fetchall()
                        if stale_lims:
                            end_s = stale_lims[0][2]
                            _log(f"⚠️ <b>Reminder:</b> Cancel active Stop-Limit on INDmoney for <b>{clean_sell_sym}</b> (noted until {end_s}), then send <code>/cancellimit {clean_sell_sym}</code>")

                    elif doc_type == "HOLDINGS":
                        _, msg = reconcile_position_from_snapshot(
                            conn=conn, market=mkt, ticker=db_tkr, company=comp,
                            true_shares=shares, true_avg_price=avg_px, entry_fx=eff_fx,
                            sleeve_horizon=slv, breakeven_pct=0.24 if is_in else 2.30,
                            trade_date=dt_str, has_explicit_date=has_explicit_dt,
                        )
                        _log(msg)
                    else:
                        _, msg = reconcile_order_by_date(
                            conn=conn, market=mkt, ticker=db_tkr, company=comp,
                            trade_date=dt_str, shares=shares, avg_price=avg_px, entry_fx=eff_fx,
                            sleeve_horizon=slv, breakeven_pct=0.24 if is_in else 2.30,
                            notes=f"[Cloud Inbox • {dt_str}]", has_explicit_date=has_explicit_dt,
                        )
                        _log(msg)

            elif ev_type == "CHAT_COMMAND":
                act = str(payload.get("action") or "").upper()
                sym_q = str(payload.get("ticker") or "").strip().upper().replace(".NS", "")
                sym_q = ticker_aliases.get(sym_q, sym_q)
                req_status = str(payload.get("status") or "").strip().upper()
                wl = get_watchlist(conn)
                open_wl = wl[wl["status"].isin(["WATCHING", "INVESTED"])] if not wl.empty else wl
                if not open_wl.empty and sym_q:
                    clean_tkrs = open_wl["ticker"].str.replace(".NS", "", regex=False).str.upper()
                    clean_comps = open_wl["company"].fillna("").str.upper()
                    match = open_wl[
                        (clean_tkrs == sym_q)
                        | clean_tkrs.str.startswith(f"{sym_q} ")
                        | clean_tkrs.str.startswith(f"{sym_q}(")
                        | clean_comps.str.contains(re.escape(sym_q), regex=True)
                    ]
                    if req_status in ("WATCHING", "INVESTED") and not match.empty:
                        sub = match[match["status"].str.upper() == req_status]
                        if not sub.empty:
                            match = sub
                    elif not match.empty and len(match) > 1:
                        inv_sub = match[match["status"].str.upper() == "INVESTED"]
                        if not inv_sub.empty:
                            match = inv_sub
                else:
                    match = open_wl.iloc[0:0]

                if not match.empty:
                    target = match.iloc[0]
                    tid = int(target["id"])
                    disp_sym = str(target["ticker"]).replace(".NS", "")
                    disp_st = str(target["status"])
                    if act == "UNDO_LAST_LOT":
                        _, msg = undo_last_lot(conn, tid)
                        _log(msg)
                    elif act == "DELETE_POSITION":
                        remove_from_watchlist(conn, tid)
                        _log(f"🗑️ Deleted <b>{disp_sym}</b> ({disp_st})")
                    elif act == "EDIT_POSITION":
                        is_in_t = str(target["market"]) == "IN" or str(target["ticker"]).endswith(".NS")
                        new_dt = str(target["added_date"])[:10]
                        if payload.get("buy_date"):
                            san_dt, ok_dt = _sanitize_trade_date(str(payload["buy_date"]))
                            if ok_dt:
                                new_dt = san_dt
                        edit_watchlist_position(
                            conn=conn, row_id=tid, market=str(target["market"]), ticker=str(target["ticker"]),
                            company=str(target["company"]),
                            entry_price=float(payload["avg_price"]) if payload.get("avg_price") is not None else float(target["entry_price"]),
                            entry_fx=1.0 if is_in_t else float(target["entry_fx"] or 1.0),
                            shares=float(payload["shares"]) if payload.get("shares") is not None else float(target["shares"]),
                            sleeve_horizon=payload.get("sleeve") or str(target["sleeve_horizon"]),
                            added_date=new_dt,
                            notes=str(payload.get("notes") if payload.get("notes") is not None else target["notes"]),
                        )
                        _log(f"✏️ Updated <b>{disp_sym}</b> ({disp_st}) from cloud queue")
                    elif act == "SELL_POSITION":
                        is_in_t = str(target["market"]) == "IN" or str(target["ticker"]).endswith(".NS")
                        live_px_map, fresh_fx_sell = fetch_usd_normalized_quotes([str(target["ticker"])])
                        live_px = float(live_px_map.get(str(target["ticker"]), target["entry_price"]))
                        ex_px = float(payload["exit_price"]) if payload.get("exit_price") else live_px
                        raw_sh = payload.get("shares")
                        sell_q = float(raw_sh) if (raw_sh is not None and float(raw_sh) > 0) else float(target["shares"])
                        raw_dt = payload.get("sell_date")
                        sell_dt_clean, has_dt = _sanitize_trade_date(raw_dt) if raw_dt else ("", False)
                        pnl = close_watchlist_position(
                            conn,
                            tid,
                            exit_price=ex_px,
                            exit_fx=1.0 if is_in_t else fresh_fx_sell,
                            close_note="Sold via cloud inbox (auto-recalibrated)",
                            sell_qty=sell_q,
                            exit_date=sell_dt_clean if has_dt else None,
                        )
                        unit_s = "₹" if is_in_t else "$"
                        px_src = "exact" if payload.get("exit_price") else "live quote"
                        dt_tag = f" on {sell_dt_clean}" if has_dt else ""
                        _log(
                            f"🚪 Sold <b>{disp_sym}</b> ({sell_q:g} @ {unit_s}{ex_px:.2f}, {px_src}{dt_tag}) "
                            f"→ Realized P&amp;L: <b>₹{pnl:+,.0f}</b>"
                        )
                        init_limiters_table(conn)
                        stale_lims = conn.execute(
                            "SELECT id, trigger_price, end_date FROM active_limiters WHERE UPPER(REPLACE(ticker, '.NS', '')) = ? AND status = 'ACTIVE'",
                            (disp_sym.upper(),),
                        ).fetchall()
                        if stale_lims:
                            end_s = stale_lims[0][2]
                            _log(f"⚠️ <b>Reminder:</b> Cancel active Stop-Limit on INDmoney for <b>{disp_sym}</b> (noted until {end_s}), then send <code>/cancellimit {disp_sym}</code>")

                elif sym_q:
                    _log(f"⚠️ Could not find active position matching <b>{sym_q}</b>")

        except Exception as exc:
            _log(f"⚠️ Failed inbox item #{row_pk}: {exc}")

    if discord_logs:
        _send_discord_markdown_chunked("\n".join(discord_logs))

    def _display_name(row_series) -> str:
        tkr_s = str(row_series["ticker"])
        sym_s = tkr_s.replace(".NS", "").replace(".BO", "")
        comp_s = str(row_series.get("company") or "").strip()
        if comp_s and comp_s.upper() != sym_s.upper():
            return f"{comp_s} ({sym_s})"
        return sym_s

    if portfolio_targets:
        wl_now = get_watchlist(conn)
        open_now = wl_now[wl_now["status"].isin(["WATCHING", "INVESTED"])] if not wl_now.empty else wl_now
        if open_now.empty:
            _dispatch_html("📭 No active investments or watchlist positions logged.", portfolio_targets)
        else:
            all_t = open_now["ticker"].tolist()
            fresh_px, fresh_fx = fetch_usd_normalized_quotes(all_t)
            us_cost_inr = us_curr_inr = 0.0
            in_cost_inr = in_curr_inr = 0.0
            lines = [f"📊 <b>Live Portfolio Snapshot</b> (USD/INR <code>₹{fresh_fx:.2f}</code>)\n"]
            for _, r in open_now.iterrows():
                rid = int(r["id"])
                tkr = str(r["ticker"])
                label = _display_name(r)
                is_in = str(r["market"]) == "IN" or tkr.endswith(".NS")
                unit = "₹" if is_in else "$"
                sh = float(r["shares"] or 0.0)
                epx = float(r["entry_price"] or 0.0)
                efx = 1.0 if is_in else float(r["entry_fx"] or fresh_fx)
                cpx = float(fresh_px.get(tkr, epx))
                ret = ((cpx - epx) / epx * 100.0) if epx > 0 else 0.0
                lots = get_position_lots(conn, rid) if str(r["status"]) == "INVESTED" else []
                icon = "🟢" if ret >= 0 else "🔻"
                if str(r["status"]) == "INVESTED":
                    c_inr = epx * sh * efx
                    v_inr = cpx * sh * (1.0 if is_in else fresh_fx)
                    if is_in:
                        in_cost_inr += c_inr
                        in_curr_inr += v_inr
                    else:
                        us_cost_inr += c_inr
                        us_curr_inr += v_inr
                lines.append(
                    f"{icon} <b>{label}</b> <i>({r['status']} • {r['sleeve_horizon']})</i>\n"
                    f"    <code>{sh:g}</code> @ <code>{unit}{epx:.2f}</code> → <code>{unit}{cpx:.2f}</code> (<b>{ret:+.2f}%</b>, {max(1, len(lots))} lot)"
                )
                if str(r["status"]) == "INVESTED" and ret >= 10.0:
                    lines.append(format_indmoney_stop_card(tkr, sh, epx, cpx, is_in, buffers=(0.05, 0.08)))

            tot_cost_inr = us_cost_inr + in_cost_inr
            tot_curr_inr = us_curr_inr + in_curr_inr
            net_inr = tot_curr_inr - tot_cost_inr
            net_pct = (net_inr / tot_cost_inr * 100.0) if tot_cost_inr > 0 else 0.0
            lines.append(
                f"\n🇺🇸 <b>US / Global:</b> <code>₹{us_cost_inr:,.0f}</code> → <code>₹{us_curr_inr:,.0f}</code>\n"
                f"🇮🇳 <b>India (NSE):</b> <code>₹{in_cost_inr:,.0f}</code> → <code>₹{in_curr_inr:,.0f}</code>\n"
                f"💰 <b>Combined Total:</b> <code>₹{tot_cost_inr:,.0f}</code> → <code>₹{tot_curr_inr:,.0f}</code>\n"
                f"🧾 <b>Net P&amp;L:</b> <code>₹{net_inr:+,.0f}</code> (<b>{net_pct:+.2f}%</b>)"
            )
            _dispatch_html("\n".join(lines), portfolio_targets)

    if run_audit_targets:
        try:
            from monitor_check import run_portfolio_monitor

            mon_out = run_portfolio_monitor(use_llm=True, notify=True)
            wl_now = get_watchlist(conn)
            open_now = wl_now[wl_now["status"].isin(["WATCHING", "INVESTED"])] if not wl_now.empty else wl_now

            if open_now.empty:
                _dispatch_html("📭 No active investments or watchlist positions to audit.", run_audit_targets)
            else:
                fresh_px, fresh_fx = fetch_usd_normalized_quotes(open_now["ticker"].tolist())
                holdings_lines = []
                for _, r in open_now.iterrows():
                    tkr = str(r["ticker"])
                    label = _display_name(r)
                    is_in = str(r["market"]) == "IN" or tkr.endswith(".NS")
                    unit = "₹" if is_in else "$"
                    epx = float(r["entry_price"] or 0.0)
                    cpx = float(fresh_px.get(tkr, epx))
                    ret = ((cpx - epx) / epx * 100.0) if epx > 0 else 0.0
                    holdings_lines.append(
                        f"- {label} ({r['status']}, {r['sleeve_horizon']}): {float(r['shares'] or 0):g} qty @ {unit}{epx:.2f}, "
                        f"Live {unit}{cpx:.2f} ({ret:+.2f}%), Stop {unit}{float(r.get('stop_price') or 0):.2f}, "
                        f"Added {str(r.get('added_date') or '')[:10]}"
                    )

                audit_prompt = (
                    f"You are my senior portfolio & rotation strategist (USD/INR ₹{fresh_fx:.2f}). "
                    "Review every open position below and deliver a scannable mobile report.\n"
                    "STRICT FORMATTING RULES:\n"
                    "- Always refer to stocks by their **Company Name (TICKER)** (never bare tickers alone).\n"
                    "- DO NOT use markdown tables (|---|) or ### headers.\n"
                    "- Format each position as a 2-line mobile card:\n"
                    "  **Company Name (TICKER)** (Sleeve • Return%)\n"
                    "  ↳ **Hold / Trim / Exit:** 1 crisp sentence with exact stop/level.\n"
                    "- Format Rotation Ideas as:\n"
                    "  🔄 **Sell Old Company (OLD) → Buy New Company (NEW, NSE/US):** 1 crisp sentence rationale.\n"
                    "- End with a 3-bullet **Today's Action Checklist**.\n\n"
                    "Portfolio:\n" + "\n".join(holdings_lines)
                )
                router = OmniLLMRouter(mode="free_first", max_tokens=1500)
                brief, _, _ = router._run_with_fallback(audit_prompt)
                if brief:
                    formatted_brief = _format_mobile_html(brief)
                    _dispatch_html(f"🧠 <b>Full Portfolio Audit &amp; Rotation Brief</b>\n\n{formatted_brief}", run_audit_targets)
                else:
                    _dispatch_html(
                        f"✅ <b>Engine Check Complete:</b> Audited <code>{mon_out.get('checked', 0)}</code> positions "
                        f"(<code>{len(mon_out.get('alerts', []))}</code> hard alerts), but LLM brief returned empty.",
                        run_audit_targets,
                    )
        except Exception as exc:
            _dispatch_html(f"⚠️ <b>Audit engine failed:</b> <code>{exc}</code>", run_audit_targets)

    if tax_targets:
        wl_now = get_watchlist(conn)
        today = datetime.now().date()
        fy_start = f"{today.year if today.month >= 4 else today.year - 1}-04-01"
        closed_fy = wl_now[(wl_now["status"] == "CLOSED") & (wl_now["exit_date"].astype(str) >= fy_start)] if not wl_now.empty else wl_now
        stcg_inr = ltcg_inr = 0.0
        if not closed_fy.empty:
            for _, cr in closed_fy.iterrows():
                is_in_c = str(cr["market"]) == "IN" or str(cr["ticker"]).endswith(".NS")
                pnl_c = float(cr["realized_pnl_inr"] or 0.0)
                try:
                    d_held = (datetime.fromisoformat(str(cr["exit_date"])[:10]).date() - datetime.fromisoformat(str(cr["added_date"])[:10]).date()).days
                except Exception:
                    d_held = 0
                if d_held >= (365 if is_in_c else 730):
                    ltcg_inr += pnl_c
                else:
                    stcg_inr += pnl_c
        lines_t = [
            f"🧾 <b>FY Tax Summary</b> (since <code>{fy_start}</code>)",
            f"• Realized STCG: <code>₹{stcg_inr:+,.0f}</code>",
            f"• Realized LTCG: <code>₹{ltcg_inr:+,.0f}</code>\n",
            "<b>Open Holding Windows:</b>",
        ]
        open_inv = wl_now[wl_now["status"] == "INVESTED"] if not wl_now.empty else wl_now
        if open_inv.empty:
            lines_t.append("• None")
        else:
            for _, ir in open_inv.iterrows():
                is_in_i = str(ir["market"]) == "IN" or str(ir["ticker"]).endswith(".NS")
                b_info = get_fifo_ltcg_breakdown(conn, int(ir["id"]), is_in_i, str(ir["sleeve_horizon"]))
                lines_t.append(f"• <b>{str(ir['ticker']).replace('.NS', '')}</b>: {b_info['status_text']}")
        _dispatch_html("\n".join(lines_t), tax_targets)

    if history_targets:
        wl_now = get_watchlist(conn)
        closed_df = wl_now[wl_now["status"] == "CLOSED"].head(10) if not wl_now.empty else wl_now
        if closed_df.empty:
            _dispatch_html("📜 No closed trades logged yet.", history_targets)
        else:
            h_lines = ["📜 <b>Last 10 Closed Trades</b>\n"]
            for _, cr in closed_df.iterrows():
                pnl_v = float(cr["realized_pnl_inr"] or 0.0)
                is_in_c = str(cr["market"]) == "IN" or str(cr["ticker"]).endswith(".NS")
                unit_c = "₹" if is_in_c else "$"
                icon_c = "🟢" if pnl_v >= 0 else "🔻"
                h_lines.append(
                    f"{icon_c} <b>{str(cr['ticker']).replace('.NS', '')}</b> ({str(cr['exit_date'])[:10]})\n"
                    f"    <code>{float(cr['shares'] or 0):g}</code> sh: {unit_c}{float(cr['entry_price'] or 0):.2f} → {unit_c}{float(cr['exit_price'] or 0):.2f} (<b>₹{pnl_v:+,.0f}</b>)"
                )
            _dispatch_html("\n".join(h_lines), history_targets)

    if limits_targets:
        lims = get_active_limiters(conn)
        if not lims:
            _dispatch_html("✅ No active GTC sell limiters noted.", limits_targets)
        else:
            l_lines = ["🛡️ <b>Active Sell Limiters (GTC / 3-Month)</b>\n"]
            for lm in lims:
                unit_l = "₹" if lm["market"] == "IN" else "$"
                px_txt = f"trig <code>{unit_l}{lm['trigger_price']:.2f}</code>"
                if lm["limit_price"]:
                    px_txt += f" / lim <code>{unit_l}{lm['limit_price']:.2f}</code>"
                sh_txt = f" • <code>{lm['shares']:g}</code> sh" if lm["shares"] else ""
                l_lines.append(
                    f"• <b>#{lm['id']} {lm['ticker'].replace('.NS', '')}</b>{sh_txt} — {px_txt}\n"
                    f"  Valid: <code>{lm['start_date']}</code> → <code>{lm['end_date']}</code>"
                )
            _dispatch_html("\n".join(l_lines), limits_targets)

    for req_ch, req_mode, req_amt, req_eng in scan_requests:
        try:
            _dispatch_html(
                f"⏳ <b>Running remote market scan</b> (<code>{req_mode}</code> • <code>{req_eng}</code> • <code>₹{req_amt:,.0f}</code>)...",
                {req_ch},
            )
            scan_html = run_headless_market_scan(
                scan_mode=req_mode,
                capital_inr=req_amt,
                engine=req_eng,
                top_n=10,
            )
            _dispatch_html(scan_html, {req_ch})
        except Exception as exc:
            _dispatch_html(f"⚠️ <b>Market scan failed:</b> <code>{exc}</code>", {req_ch})

    if own_conn:
        conn.close()
    return applied_logs
