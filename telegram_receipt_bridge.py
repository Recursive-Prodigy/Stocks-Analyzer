import asyncio
import base64
import json
import re
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if (ROOT / "src").exists() and str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from paths import DATA_DIR
from ingest_us import (
    init_db,
    drain_supabase_inbox,
    get_watchlist,
    get_active_limiters,
    fetch_usd_normalized_quotes,
    reconcile_position_from_snapshot,
    reconcile_order_by_date,
    undo_last_lot,
    remove_from_watchlist,
    edit_watchlist_position,
    close_watchlist_position,
    run_headless_market_scan,
    _sanitize_trade_date,
    _send_discord_markdown_chunked,
)
from llm_router import load_project_env
from receipt_vision import infer_default_sleeve
from webhooks import notify_all_channels

LOG_PATH = DATA_DIR / "bridge.log"

TICKER_ALIASES = {
    "USPY": "ISPY.L",
    "USPY (LSE)": "ISPY.L",
    "USPY.L": "ISPY.L",
}


def _log(msg: str) -> None:
    line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass


def _parse_fast_discord_cmd(text: str) -> dict | None:
    clean = text.strip()
    del_m = re.match(
        r"^(?:\/?(?:del|delete|remove|drop))\s+([a-zA-Z0-9._-]+)(?:\s+(watching|pending|paper|invested|active))?$",
        clean,
        re.IGNORECASE,
    )
    if del_m:
        raw_st = (del_m.group(2) or "").lower()
        st = (
            "WATCHING"
            if raw_st in ("watching", "pending", "paper")
            else ("INVESTED" if raw_st in ("invested", "active") else None)
        )
        return {
            "action": "DELETE_POSITION",
            "ticker": del_m.group(1).upper().replace(".NS", ""),
            "status": st,
        }

    undo_m = re.match(
        r"^(?:\/?undo(?:\s+last(?:\s+lot)?)?)\s+([a-zA-Z0-9._-]+)(?:\s+(watching|pending|paper|invested|active))?$",
        clean,
        re.IGNORECASE,
    )
    if undo_m:
        raw_st = (undo_m.group(2) or "").lower()
        st = (
            "WATCHING"
            if raw_st in ("watching", "pending", "paper")
            else ("INVESTED" if raw_st in ("invested", "active") else None)
        )
        return {
            "action": "UNDO_LAST_LOT",
            "ticker": undo_m.group(1).upper().replace(".NS", ""),
            "status": st,
        }

    edit_m = re.match(r"^\/?edit\s+([a-zA-Z0-9._-]+)\s+(.+)$", clean, re.IGNORECASE)
    if edit_m and re.search(
        r"\b(?:shares|qty|price|avg|sleeve|date|buy_date)\s*=",
        edit_m.group(2),
        re.IGNORECASE,
    ):
        rest = edit_m.group(2)
        st = (
            "WATCHING"
            if re.search(r"\b(?:watching|pending|paper)\b", rest, re.I)
            else ("INVESTED" if re.search(r"\b(?:invested|active)\b", rest, re.I) else None)
        )
        sh_m = re.search(r"\b(?:shares|qty)\s*=\s*([0-9.]+)", rest, re.I)
        px_m = re.search(r"\b(?:price|avg)\s*=\s*([0-9.]+)", rest, re.I)
        slv_m = re.search(r"\bsleeve\s*=\s*(short|short_term|core|core_long)", rest, re.I)
        dt_m = re.search(r"\b(?:date|buy_date)\s*=\s*(\d{4}-\d{2}-\d{2})", rest, re.I)
        return {
            "action": "EDIT_POSITION",
            "ticker": edit_m.group(1).upper().replace(".NS", ""),
            "status": st,
            "shares": float(sh_m.group(1)) if sh_m else None,
            "avg_price": float(px_m.group(1)) if px_m else None,
            "sleeve": (
                ("CORE_LONG" if slv_m.group(1).lower().startswith("core") else "SHORT_TERM")
                if slv_m
                else None
            ),
            "buy_date": dt_m.group(1) if dt_m else None,
        }

    if re.search(r"\b(total|ago|yesterday)\b", clean, re.IGNORECASE):
        return None
    sell_m = re.match(
        r"^(?:\/?sell|i\s+sold|sold)\s+(all(?:\s+shares)?(?:\s+of)?\s+|[0-9.]+\s+(?:shares?\s+of\s+)?)?([a-zA-Z0-9._-]+)(?:\s+(?:at|@)\s*[$₹]?([0-9.]+))?$",
        clean,
        re.IGNORECASE,
    )
    if sell_m:
        qty_raw = (sell_m.group(1) or "").strip().lower()
        is_all = (not qty_raw) or qty_raw.startswith("all")
        return {
            "action": "SELL_POSITION",
            "ticker": sell_m.group(2).upper().replace(".NS", ""),
            "status": "INVESTED",
            "shares": None if is_all else float(re.match(r"([0-9.]+)", qty_raw).group(1)),
            "exit_price": float(sell_m.group(3)) if sell_m.group(3) else None,
            "sell_date": None,
        }

    return None


def _start_discord_gateway_listener() -> None:
    """Runs a local discord.py WebSocket listener in a background thread for free-text chat & image drops."""
    try:
        import discord
    except ImportError:
        _log("[Discord Listener] discord.py not installed — skipping free-text listener.")
        return

    env = load_project_env(ROOT / ".env")
    bot_token = env.get("DISCORD_BOT_TOKEN", "").strip()
    channel_id = int(env.get("DISCORD_CHANNEL_ID", "0").strip() or "0")
    allowed_uid = int(env.get("DISCORD_ALLOWED_USER_ID", "0").strip() or "0")
    gemini_key = env.get("GEMINI_API_KEY", "").strip()

    if not bot_token or not channel_id:
        _log("[Discord Listener] DISCORD_BOT_TOKEN or DISCORD_CHANNEL_ID missing — skipping.")
        return

    intents = discord.Intents.default()
    intents.message_content = True
    client = discord.Client(intents=intents)

    @client.event
    async def on_ready():
        _log(f"[Discord Listener] Online as {client.user} (watching channel {channel_id})")

    @client.event
    async def on_message(message):
        if message.author.bot or message.channel.id != channel_id:
            return
        if allowed_uid and message.author.id != allowed_uid:
            return

        text = (message.content or "").strip()
        images = [a for a in message.attachments if (a.content_type or "").startswith("image/")]

        # 1. Drag-and-drop broker screenshots directly in channel
        if images and gemini_key:
            await message.reply(f"🔍 Scanning {len(images)} screenshot(s) locally...")
            conn = init_db()
            try:
                wl_pre = get_watchlist(conn)
                syms = (
                    wl_pre[wl_pre["status"].isin(["WATCHING", "INVESTED"])]["ticker"].tolist()
                    if not wl_pre.empty
                    else []
                )
                _, spot_fx = fetch_usd_normalized_quotes(syms)
                logs = []
                prompt = (
                    'You are a financial broker screenshot parser. Return ONLY valid JSON: '
                    '{"doc_type": "ORDER"|"HOLDINGS", "items": [{"ticker": str, "company": str, '
                    '"market": "US"|"IN", "side": "BUY"|"SELL"|"HOLDING", '
                    '"order_status": "EXECUTED"|"PENDING", "shares": num, '
                    '"avg_price": num, "trade_date": "YYYY-MM-DD" or ""}]}'
                )
                for att in images:
                    img_bytes = await att.read()
                    b64 = base64.b64encode(img_bytes).decode("ascii")
                    resp = requests.post(
                        f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={gemini_key}",
                        json={
                            "contents": [
                                {
                                    "role": "user",
                                    "parts": [
                                        {
                                            "inlineData": {
                                                "mimeType": att.content_type or "image/jpeg",
                                                "data": b64,
                                            }
                                        },
                                        {"text": prompt},
                                    ],
                                }
                            ],
                            "generationConfig": {
                                "temperature": 0.1,
                                "responseMimeType": "application/json",
                            },
                        },
                        timeout=30,
                    )
                    if not resp.ok:
                        logs.append(f"⚠️ Vision API error ({resp.status_code}) on {att.filename}")
                        continue
                    raw = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
                    parsed = json.loads(
                        re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.I)
                    )
                    doc_type = str(parsed.get("doc_type") or "ORDER").upper()
                    for it in parsed.get("items") or []:
                        raw_tkr = str(it.get("ticker") or "").strip().upper().replace(".NS", "")
                        tkr = TICKER_ALIASES.get(raw_tkr, raw_tkr)
                        if not tkr:
                            continue
                        mkt = "IN" if str(it.get("market") or "").upper() == "IN" else "US"
                        is_in = mkt == "IN"
                        db_tkr = f"{tkr}.NS" if is_in else tkr
                        comp = str(it.get("company") or tkr).strip()
                        sh = float(it.get("shares") or 0.0)
                        px = float(it.get("avg_price") or 0.0)
                        if sh <= 0 or px <= 0:
                            continue
                        eff_fx = 1.0 if is_in else round(spot_fx * 1.028, 2)
                        dt_str, has_dt = _sanitize_trade_date(it.get("trade_date"))
                        slv = infer_default_sleeve(tkr, comp)

                        if str(it.get("side") or "").upper() == "SELL":
                            wl_s = get_watchlist(conn)
                            cand = (
                                wl_s[(wl_s["status"] == "INVESTED") & (wl_s["ticker"].str.upper() == db_tkr)]
                                if not wl_s.empty
                                else wl_s
                            )
                            if not cand.empty:
                                pnl_s = close_watchlist_position(
                                    conn,
                                    int(cand.iloc[0]["id"]),
                                    exit_price=px,
                                    exit_fx=eff_fx,
                                    close_note=f"Sold via Discord screenshot ({dt_str})",
                                    sell_qty=sh,
                                    exit_date=dt_str if has_dt else None,
                                )
                                logs.append(
                                    f"🚪 Screenshot SELL **{tkr}** ({sh:g} @ {px:.2f} on {dt_str}) → **₹{pnl_s:+,.0f}**"
                                )
                            else:
                                # Fallback: recalibrate a recently CLOSED row with exact broker fill values
                                closed_cand = (
                                    wl_s[(wl_s["status"] == "CLOSED") & (wl_s["ticker"].str.upper() == db_tkr)]
                                    if not wl_s.empty
                                    else wl_s
                                )
                                if not closed_cand.empty:
                                    c_row = closed_cand.iloc[0]
                                    cid = int(c_row["id"])
                                    e_px = float(c_row["entry_price"] or 0.0)
                                    e_fx = 1.0 if is_in else max(1.0, float(c_row["entry_fx"] or eff_fx))
                                    new_pnl = round((px * sh * eff_fx) - (e_px * sh * e_fx), 2)
                                    new_exit_dt = dt_str if has_dt else str(c_row["exit_date"])[:10]
                                    conn.execute(
                                        """
                                        UPDATE watchlist
                                        SET exit_price = ?, exit_fx = ?, exit_date = ?,
                                            realized_pnl_inr = ?,
                                            notes = COALESCE(notes, '') || ?
                                        WHERE id = ?
                                        """,
                                        (
                                            round(px, 4),
                                            round(eff_fx, 4),
                                            new_exit_dt,
                                            new_pnl,
                                            f" | Recalibrated from Discord sell screenshot ({new_exit_dt})",
                                            cid,
                                        ),
                                    )
                                    conn.commit()
                                    unit_s = "₹" if is_in else "$"
                                    logs.append(
                                        f"🔄 Recalibrated CLOSED **{tkr}** ({sh:g} @ {unit_s}{px:.2f} on {new_exit_dt}) → **₹{new_pnl:+,.0f}**"
                                    )
                                else:
                                    logs.append(f"⚠️ Screenshot SELL for **{tkr}** skipped (no open or closed row found)")
                            continue

                        if doc_type == "HOLDINGS":
                            _, msg = reconcile_position_from_snapshot(
                                conn,
                                mkt,
                                db_tkr,
                                comp,
                                sh,
                                px,
                                eff_fx,
                                slv,
                                0.24 if is_in else 2.30,
                                trade_date=dt_str,
                                has_explicit_date=has_dt,
                            )
                        else:
                            _, msg = reconcile_order_by_date(
                                conn,
                                mkt,
                                db_tkr,
                                comp,
                                dt_str,
                                sh,
                                px,
                                eff_fx,
                                slv,
                                0.24 if is_in else 2.30,
                                notes=f"[Discord • {dt_str}]",
                                has_explicit_date=has_dt,
                            )
                        logs.append(msg)
                if logs:
                    _send_discord_markdown_chunked("\n".join(logs))
            except Exception:
                _log(f"[Discord Listener] Image scan error:\n{traceback.format_exc()}")
                await message.reply("⚠️ Failed to scan screenshot(s). Check `bridge.log`.")
            finally:
                conn.close()
            return

        if not text or text.startswith("/"):
            return

        lower = text.lower()

        # 2. Cancel / Abort
        if re.match(r"^(cancel|stop|abort|nevermind|nvm)$", lower):
            await message.reply(
                "🛑 Plain-text commands run immediately while your PC is on. "
                "To cancel a queued cloud command, run `/cancel`."
            )
            return

        # 3. Natural-language market scan ("scan indian market", "scan us tech for 15000 ai")
        if re.search(r"\bscan\b", lower) and re.search(
            r"\b(market|indian?|nse|us|nasdaq|tech|etfs?|global|indmoney|stocks?)\b", lower
        ):
            req_mode = ""
            if re.search(r"\b(indian?|nse)\b", lower):
                req_mode = "india_nse"
            elif re.search(r"\b(tech|nasdaq)\b", lower):
                req_mode = "us_tech"
            elif re.search(r"\b(etfs?|bundles?|gold|ucits)\b", lower):
                req_mode = "all_etfs"
            elif re.search(r"\b(indmoney)\b", lower):
                req_mode = "all_indmoney"
            elif re.search(r"\b(us|usa|nyse|amex|american)\b", lower):
                req_mode = "us_all"
            elif re.search(r"\b(global|all markets?|both)\b", lower):
                req_mode = "all_global"

            amt_m = re.search(r"(?:₹|rs\.?|inr|\bfor\b|\bwith\b)\s*([0-9][0-9.,]*)", text, re.I)
            req_amt = float(amt_m.group(1).replace(",", "")) if amt_m else 0.0
            req_eng = "ai_council" if re.search(r"\b(ai|council|cross[- ]?check|multi[- ]?ai)\b", lower) else "python"

            if not req_mode:
                await message.reply(
                    "📡 **Which market mode do you want to scan?**\n"
                    "`all_global`, `us_all`, `us_tech`, `india_nse`, `all_indmoney`, or `all_etfs`\n"
                    "Example: `scan indian market for 15000` or `scan us tech for 5000 ai`"
                )
                return

            if req_amt <= 0:
                await message.reply(
                    f"📡 Got it — **`{req_mode}`** scan!\n"
                    f"How much INR do you want to size for? Reply like: `scan {req_mode} for 15000` "
                    "(add `ai` for Multi-AI Council Top 3)."
                )
                return

            eng_label = "Multi-AI Council (Top 3 + Why)" if req_eng == "ai_council" else "Python Quant (Top 10)"
            await message.reply(
                f"⏳ **Running Market Scan:** `{req_mode}` • `{eng_label}` • `₹{req_amt:,.0f}`..."
            )
            try:
                html_out = await asyncio.to_thread(
                    run_headless_market_scan,
                    scan_mode=req_mode,
                    capital_inr=req_amt,
                    engine=req_eng,
                    top_n=10,
                )

                _send_discord_markdown_chunked(html_out)
            except Exception as exc:
                await message.reply(f"⚠️ **Market scan failed:** `{exc}`")
            return

        # 4. Quick limits check
        if re.search(r"\b(limits?|limiters?|active stop)\b", lower):
            conn = init_db()
            lims = get_active_limiters(conn)
            conn.close()
            if not lims:
                await message.reply("✅ No active GTC sell limiters noted.")
                return
            lines = ["🛡️ **Active Sell Limiters (GTC / 3-Month)**\n"]
            for lm in lims:
                unit_l = "₹" if lm["market"] == "IN" else "$"
                px_txt = f"trig `{unit_l}{lm['trigger_price']:.2f}`"
                if lm["limit_price"]:
                    px_txt += f" / lim `{unit_l}{lm['limit_price']:.2f}`"
                lines.append(
                    f"• **#{lm['id']} {lm['ticker'].replace('.NS', '')}** — {px_txt}\n"
                    f"  Valid: `{lm['start_date']}` → `{lm['end_date']}`"
                )
            await message.reply("\n".join(lines))
            return

        # 5. Free-text edit / del / undo / sell commands + Gemini fallback for "total" & past dates
        conn = init_db()
        try:
            fast = _parse_fast_discord_cmd(text)
            if not fast and gemini_key:
                today_iso = datetime.now().date().isoformat()
                cmd_prompt = (
                    f"Today is {today_iso}. Classify this portfolio message into ONLY valid JSON: "
                    '{"action": "SELL_POSITION", "ticker": "SYMBOL", "shares": number|null, '
                    '"exit_price": number|null, "sell_date": "YYYY-MM-DD"|null} '
                    'or {"action": "NONE"}. For "sold X shares for Y total", divide Y/X for exit_price. '
                    'Resolve "yesterday" or "N days ago" to YYYY-MM-DD.'
                )
                g_resp = requests.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={gemini_key}",
                    json={
                        "contents": [{"role": "user", "parts": [{"text": f"{cmd_prompt}\n\nUser: {text}"}]}],
                        "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
                    },
                    timeout=15,
                )
                if g_resp.ok:
                    parsed_cmd = json.loads(
                        re.sub(
                            r"^```(?:json)?\s*|\s*```$",
                            "",
                            g_resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip(),
                            flags=re.I,
                        )
                    )
                    if str(parsed_cmd.get("action") or "").upper() == "SELL_POSITION":
                        fast = parsed_cmd

            if fast:
                sym_q = TICKER_ALIASES.get(
                    str(fast.get("ticker") or "").upper(),
                    str(fast.get("ticker") or "").upper(),
                )
                wl = get_watchlist(conn)
                open_wl = wl[wl["status"].isin(["WATCHING", "INVESTED"])] if not wl.empty else wl
                if not open_wl.empty and sym_q:
                    tkrs = open_wl["ticker"].str.replace(".NS", "", regex=False).str.upper()
                    comps = open_wl["company"].fillna("").str.upper()
                    match = open_wl[
                        (tkrs == sym_q) | comps.str.contains(re.escape(sym_q), regex=True)
                    ]
                    if fast.get("status") and not match.empty:
                        sub = match[match["status"].str.upper() == fast["status"]]
                        if not sub.empty:
                            match = sub
                    if not match.empty:
                        t = match.iloc[0]
                        tid = int(t["id"])
                        disp_sym = str(t["ticker"]).replace(".NS", "")
                        if fast["action"] == "DELETE_POSITION":
                            remove_from_watchlist(conn, tid)
                            await message.reply(f"🗑️ Deleted **{disp_sym}** ({t['status']})")
                        elif fast["action"] == "UNDO_LAST_LOT":
                            _, msg = undo_last_lot(conn, tid)
                            await message.reply(msg)
                        elif fast["action"] == "EDIT_POSITION":
                            is_in_t = str(t["market"]) == "IN" or str(t["ticker"]).endswith(".NS")
                            edit_watchlist_position(
                                conn=conn,
                                row_id=tid,
                                market=str(t["market"]),
                                ticker=str(t["ticker"]),
                                company=str(t["company"]),
                                entry_price=(
                                    fast["avg_price"]
                                    if fast["avg_price"] is not None
                                    else float(t["entry_price"])
                                ),
                                entry_fx=1.0 if is_in_t else float(t["entry_fx"] or 1.0),
                                shares=(
                                    fast["shares"]
                                    if fast["shares"] is not None
                                    else float(t["shares"])
                                ),
                                sleeve_horizon=fast["sleeve"] or str(t["sleeve_horizon"]),
                                added_date=fast["buy_date"] or str(t["added_date"])[:10],
                                notes=str(t["notes"] or ""),
                            )
                            await message.reply(f"✏️ Updated **{disp_sym}** ({t['status']})")
                        elif fast["action"] == "SELL_POSITION":
                            is_in_t = str(t["market"]) == "IN" or str(t["ticker"]).endswith(".NS")
                            live_px_map, fresh_fx = fetch_usd_normalized_quotes([str(t["ticker"])])
                            live_px = float(live_px_map.get(str(t["ticker"]), t["entry_price"]))
                            ex_px = (
                                float(fast["exit_price"])
                                if fast.get("exit_price") is not None
                                else live_px
                            )
                            raw_sh = fast.get("shares")
                            sell_q = (
                                float(raw_sh)
                                if (raw_sh is not None and float(raw_sh) > 0)
                                else float(t["shares"])
                            )
                            raw_dt = fast.get("sell_date")
                            sell_dt_clean, has_dt = _sanitize_trade_date(raw_dt) if raw_dt else ("", False)
                            pnl = close_watchlist_position(
                                conn,
                                tid,
                                exit_price=ex_px,
                                exit_fx=1.0 if is_in_t else fresh_fx,
                                close_note="Sold via Discord listener (auto-recalibrated)",
                                sell_qty=sell_q,
                                exit_date=sell_dt_clean if has_dt else None,
                            )
                            unit_s = "₹" if is_in_t else "$"
                            px_src = "exact" if fast.get("exit_price") is not None else "live quote"
                            dt_tag = f" on {sell_dt_clean}" if has_dt else ""
                            await message.reply(
                                f"🚪 Sold **{disp_sym}** (`{sell_q:g}` @ `{unit_s}{ex_px:.2f}`, {px_src}{dt_tag}) "
                                f"→ Realized P&L: **₹{pnl:+,.0f}**"
                            )
                        return
                await message.reply(f"⚠️ No active position matching `{sym_q}` found.")
        except Exception:
            _log(f"[Discord Listener] Command error:\n{traceback.format_exc()}")
        finally:
            conn.close()

    try:
        asyncio.run(client.start(bot_token))
    except Exception:
        _log(f"[Discord Listener] Crashed:\n{traceback.format_exc()}")


def run_telegram_bridge() -> None:
    _log("Ephemeral Supabase Inbox Drainer started (Store-and-Purge + Full Audit + Discord Gateway)...")
    threading.Thread(target=_start_discord_gateway_listener, daemon=True).start()
    while True:
        try:
            conn = init_db()
            logs = drain_supabase_inbox(conn)
            conn.close()
            real_syncs = [x for x in logs if not x.startswith("⚠️")]
            err_notes = [x for x in logs if x.startswith("⚠️")]
            for e in err_notes:
                _log(e)
            if real_syncs:
                summary = "\n".join(f"• {x}" for x in real_syncs)
                _log(f"Drained & wiped {len(real_syncs)} write item(s) from Supabase.")
                notify_all_channels(
                    title="🧹 Cloud Inbox Synced & Wiped",
                    body=summary,
                    is_alert=False,
                )
        except Exception:
            _log(f"Drain loop error:\n{traceback.format_exc()}")
        time.sleep(4)


if __name__ == "__main__":
    run_telegram_bridge()
