import sqlite3
from datetime import date


def get_previous_score(conn: sqlite3.Connection, market: str, ticker: str, today_str: str) -> int | None:
    row = conn.execute(
        """
        SELECT score FROM daily_scores
        WHERE market = ? AND ticker = ? AND run_date < ?
        ORDER BY run_date DESC LIMIT 1
        """,
        (market, ticker, today_str),
    ).fetchone()
    return int(row[0]) if row else None


def score_stock(
    sym: str,
    f: dict,
    m: dict,
    weights_cfg: dict,
) -> tuple[int, list[str], list[str]]:
    w = weights_cfg["weights"]
    keywords = [k.lower() for k in weights_cfg.get("catalyst_keywords", [])]
    score = 0
    reasons = []

    if f["rel_vol"] >= 1.8:
        score += w["volume_spike"]
        reasons.append(f"VOL_{f['rel_vol']}x")

    dte = m.get("days_to_earnings")
    if dte is not None and -2 <= dte <= 7:
        score += w["earnings_window"]
        tag = f"EARN_IN_{dte}D" if dte >= 0 else f"POST_EARN_{abs(dte)}D"
        reasons.append(tag)

    if f["above_200dma"] and abs(f["dist_50dma_pct"]) <= 3.0:
        score += w["trend_pullback"]
        reasons.append(f"NEAR_50DMA({f['dist_50dma_pct']:+.1f}%)")

    if f["rel_strength_pct"] >= 1.5:
        score += w["relative_strength"]
        reasons.append(f"RS_BEAT({f['rel_strength_pct']:+.1f}%)")

    if 15.0 <= f["drawdown_52w_pct"] <= 30.0:
        score += w["high_discount"]
        reasons.append(f"52W_DISC(-{f['drawdown_52w_pct']:.0f}%)")

    # 5b. Fundamental Quality Sanity Check
    rev_g = m.get("rev_growth_pct")
    fwd_pe = m.get("forward_pe")
    if rev_g is not None and rev_g >= 5.0 and (fwd_pe is None or 0 < fwd_pe <= 45.0):
        score += w.get("fundamental_quality", 10)
        pe_str = f"PE:{fwd_pe}" if fwd_pe else "REV+"
        reasons.append(f"QUAL({rev_g:+.0f}%Rev,{pe_str})")

    matched_headlines = []
    for item in m.get("news", []):
        title = item["title"]
        if any(kw in title.lower() for kw in keywords):
            matched_headlines.append(title)
    if matched_headlines:
        score += w["catalyst_news"]
        reasons.append("NEWS_CATALYST")

    return score, reasons, matched_headlines


def rank_all_stocks(
    conn: sqlite3.Connection,
    market: str,
    features_data: dict,
    meta_data: dict,
    weights_cfg: dict,
    watchlist_sectors: dict[str, str],
) -> list[dict]:
    t = weights_cfg["thresholds"]
    today_str = date.today().isoformat()
    ranked = []

    for sym, f in features_data["stocks"].items():
        source_group = "WATCHLIST" if sym in watchlist_sectors else "DISCOVERY"
        sector = watchlist_sectors.get(sym, "US Tech")
        m = meta_data.get(sym, {})

        score, reasons, matched_headlines = score_stock(sym, f, m, weights_cfg)

        if score >= t["p1_min_score"]:
            tier = "P1"
        elif score >= t["p2_min_score"]:
            tier = "P2"
        else:
            tier = "P3"

        prev_score = get_previous_score(conn, market, sym, today_str)
        delta = (score - prev_score) if prev_score is not None else score
        status_flag = (
            "NEW P1 🔥"
            if (tier == "P1" and delta >= t["delta_jump_alert"])
            else ("ACTIVE" if tier == "P1" else "")
        )

        conn.execute(
            """
            INSERT OR REPLACE INTO daily_scores
            (run_date, market, ticker, source_group, close_usd, score, tier, reasons)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (today_str, market, sym, source_group, f["price_usd"], score, tier, ",".join(reasons)),
        )

        ranked.append({
            "ticker": sym,
            "source_group": source_group,
            "sector": sector,
            "tier": tier,
            "score": score,
            "delta": delta,
            "status_flag": status_flag,
            "reasons": reasons,
            "headlines": matched_headlines[:2],
            **f,
        })

    conn.commit()
    ranked.sort(key=lambda x: (x["score"], x["rel_strength_pct"]), reverse=True)
    return ranked