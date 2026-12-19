import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if (ROOT / "src").exists() and str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ingest_us import (
    init_db,
    get_watchlist,
    update_watchlist_check,
    fetch_usd_normalized_quotes,
)
from llm_router import OmniLLMRouter

try:
    from webhooks import notify_all_channels
except ImportError:
    def notify_all_channels(title: str, body: str, is_alert: bool = False) -> dict[str, str]:
        return {"telegram": "webhooks.py not found", "discord": "webhooks.py not found"}


def send_windows_toast(title: str, body: str) -> bool:
    """Fires a native Windows desktop notification without third-party dependencies."""
    if sys.platform != "win32":
        return False

    safe_title = title.replace('"', "'").replace("\n", " ")[:80]
    safe_body = body.replace('"', "'").replace("\n", " ")[:220]
    ps_script = f"""
    [Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] | Out-Null
    [Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType = WindowsRuntime] | Out-Null
    $xml = New-Object Windows.Data.Xml.Dom.XmlDocument
    $xml.LoadXml('<toast><visual><binding template="ToastGeneric"><text>{safe_title}</text><text>{safe_body}</text></binding></visual></toast>')
    $toast = [Windows.UI.Notifications.ToastNotification]::new($xml)
    [Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier("Stocks-Analyzer").Show($toast)
    """
    try:
        res = subprocess.run(
            ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", ps_script],
            capture_output=True,
            timeout=8,
        )
        return res.returncode == 0
    except Exception:
        return False


def install_windows_reminders() -> tuple[bool, str]:
    """Registers two lightweight daily Windows Task Scheduler checks (4:15 PM IST & 9:30 PM IST)."""
    if sys.platform != "win32":
        return False, "Windows Task Scheduler is only available on Windows."

    py_exe = Path(sys.executable)
    pythonw = py_exe.with_name("pythonw.exe")
    runner = str(pythonw if pythonw.exists() else py_exe)
    script_path = str(Path(__file__).resolve())
    cmd = f'"{runner}" "{script_path}" --notify'

    tasks = [
        ("StocksAnalyzer_Review_NSE", "16:15"),
        ("StocksAnalyzer_Review_US", "21:30"),
    ]
    logs = []
    for task_name, run_time in tasks:
        res = subprocess.run(
            ["schtasks", "/Create", "/TN", task_name, "/TR", cmd, "/SC", "DAILY", "/ST", run_time, "/F"],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            return False, (res.stderr or res.stdout or "Failed to register scheduled task").strip()
        logs.append(f"{task_name} @ {run_time}")

    return True, "Scheduled daily checks: " + ", ".join(logs)


def remove_windows_reminders() -> tuple[bool, str]:
    if sys.platform != "win32":
        return False, "Windows Task Scheduler is only available on Windows."
    for task_name in ("StocksAnalyzer_Review_NSE", "StocksAnalyzer_Review_US"):
        subprocess.run(["schtasks", "/Delete", "/TN", task_name, "/F"], capture_output=True)
    return True, "Removed scheduled reminder tasks."

def _startup_bridge_vbs() -> Path:
    return (
        Path.home()
        / "AppData"
        / "Roaming"
        / "Microsoft"
        / "Windows"
        / "Start Menu"
        / "Programs"
        / "Startup"
        / "StocksAnalyzer_Telegram_Bridge.vbs"
    )


def install_telegram_bridge_task() -> tuple[bool, str]:
    """Registers telegram_receipt_bridge.py in the user Startup folder (no admin needed) & starts it now."""
    if sys.platform != "win32":
        return False, "Windows Startup registration is only available on Windows."

    bridge_path = ROOT / "telegram_receipt_bridge.py"
    if not bridge_path.exists() and (ROOT / "src" / "telegram_receipt_bridge.py").exists():
        bridge_path = ROOT / "src" / "telegram_receipt_bridge.py"
    if not bridge_path.exists():
        return False, f"telegram_receipt_bridge.py not found in {ROOT}"

    py_exe = Path(sys.executable)
    pythonw = py_exe.with_name("pythonw.exe")
    runner = str(pythonw if pythonw.exists() else py_exe)

    # 1. Write a silent VBScript launcher to the user Startup folder (works without Admin)
    try:
        vbs_path = _startup_bridge_vbs()
        vbs_path.parent.mkdir(parents=True, exist_ok=True)
        vbs_code = (
            'Set WshShell = CreateObject("WScript.Shell")\n'
            f'WshShell.Run """{runner}"" ""{bridge_path}""", 0, False\n'
        )
        vbs_path.write_text(vbs_code, encoding="utf-8")
    except Exception as exc:
        return False, f"Failed to write Startup launcher: {exc}"

    # 2. Stop any stale instance first, then launch immediately in background
    remove_telegram_bridge_task(keep_startup=True)
    try:
        flags = getattr(subprocess, "DETACHED_PROCESS", 0x00000008) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
        subprocess.Popen([runner, str(bridge_path)], creationflags=flags, close_fds=True)
    except Exception as exc:
        return True, f"Added to Windows Startup, but immediate launch failed ({exc}) — run manually once."

    return True, "Telegram Receipt Bridge enabled at login & running silently now!"

def remove_telegram_bridge_task(keep_startup: bool = False) -> tuple[bool, str]:
    """Stops any running telegram_receipt_bridge.py process and removes its Startup launcher."""
    if sys.platform != "win32":
        return False, "Windows Startup registration is only available on Windows."

    if not keep_startup:
        try:
            _startup_bridge_vbs().unlink(missing_ok=True)
        except Exception:
            pass
        subprocess.run(
            ["schtasks", "/Delete", "/TN", "StocksAnalyzer_Telegram_Bridge", "/F"],
            capture_output=True,
        )

    ps_kill = (
        "Get-CimInstance Win32_Process | "
        "Where-Object { $_.CommandLine -like '*telegram_receipt_bridge.py*' } | "
        "ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }"
    )
    subprocess.run(["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", ps_kill], capture_output=True)
    return True, "Stopped Telegram Receipt Bridge & removed Startup launcher."

def _fetch_live_snapshots(tickers: list[str]) -> tuple[dict[str, dict], float]:
    """
    Downloads 1Y daily bars for trend SMAs and normalizes all non-.NS/.BO prices
    into USD via fetch_usd_normalized_quotes so dual-listed tickers (e.g. AYA in CAD
    or .L UCITS in GBp) never trigger false currency-mismatch alerts.
    """
    clean_tickers = list(dict.fromkeys([t.strip().upper() for t in tickers if t.strip()]))
    if not clean_tickers:
        return {}, 92.98

    norm_prices, spot_fx = fetch_usd_normalized_quotes(clean_tickers)

    df = yf.download(
        tickers=clean_tickers,
        period="1y",
        interval="1d",
        group_by="ticker",
        auto_adjust=True,
        threads=True,
        progress=False,
    )
    is_multi = (not df.empty) and isinstance(df.columns, pd.MultiIndex)
    avail = set(df.columns.get_level_values(0)) if is_multi else ({clean_tickers[0]} if not df.empty else set())

    snapshots: dict[str, dict] = {}
    for sym in clean_tickers:
        norm_px = norm_prices.get(sym)
        if sym not in avail:
            if norm_px and norm_px > 0:
                snapshots[sym] = {
                    "price": norm_px,
                    "sma50": norm_px,
                    "sma200": norm_px,
                    "above_200dma": True,
                }
            continue

        sub = (df[sym] if is_multi else df).dropna(subset=["Close"])
        if sub.empty:
            if norm_px and norm_px > 0:
                snapshots[sym] = {
                    "price": norm_px,
                    "sma50": norm_px,
                    "sma200": norm_px,
                    "above_200dma": True,
                }
            continue

        close = sub["Close"]
        raw_cur_px = float(close.iloc[-1])
        cur_px = float(norm_px) if (norm_px and norm_px > 0) else raw_cur_px
        scale = (cur_px / raw_cur_px) if raw_cur_px > 0 else 1.0

        sma50 = (float(close.tail(50).mean()) if len(close) >= 20 else raw_cur_px) * scale
        sma200 = (float(close.tail(200).mean()) if len(close) >= 120 else (sma50 / scale)) * scale

        snapshots[sym] = {
            "price": round(cur_px, 4),
            "sma50": round(sma50, 4),
            "sma200": round(sma200, 4),
            "above_200dma": cur_px >= sma200,
        }

    return snapshots, spot_fx


def run_portfolio_monitor(use_llm: bool = True, notify: bool = False) -> dict:
    """
    Evaluates all WATCHING and INVESTED rows against Short-Term vs Core lifecycle rules.
    Only calls the LLM and pushes Telegram/Discord alerts if at least one holding triggers.
    """
    conn = init_db()
    wl_df = get_watchlist(conn)
    if wl_df.empty:
        return {"checked": 0, "alerts": [], "spot_fx": 92.98, "prices": {}}

    active_df = wl_df[wl_df["status"].isin(["WATCHING", "INVESTED"])].copy()
    if active_df.empty:
        return {"checked": 0, "alerts": [], "spot_fx": 92.98, "prices": {}}

    tickers = active_df["ticker"].astype(str).tolist()
    snapshots, spot_fx = _fetch_live_snapshots(tickers)
    today_dt = datetime.now().date()
    today_str = today_dt.isoformat()

    alerts: list[dict] = []
    price_map: dict[str, float] = {}

    for _, row in active_df.iterrows():
        row_id = int(row["id"])
        sym = str(row["ticker"])
        clean_sym = sym.replace(".NS", "")
        status = str(row.get("status") or "WATCHING")
        sleeve = str(row.get("sleeve_horizon") or "SHORT_TERM")
        entry_px = float(row.get("entry_price") or 0.0)
        stop_px = float(row.get("stop_price") or 0.0)
        old_peak = float(row.get("peak_price") or entry_px)
        be_pct = float(row.get("breakeven_pct") or 0.24)
        next_rev = str(row.get("next_review_date") or "")
        target_exit = str(row.get("target_exit_date") or "")
        added_str = str(row.get("added_date") or today_str)

        snap = snapshots.get(sym)
        if not snap or entry_px <= 0:
            continue

        cur_px = snap["price"]
        price_map[sym] = cur_px
        new_peak = max(old_peak, cur_px)

        raw_ret_pct = ((cur_px - entry_px) / entry_px) * 100.0
        net_after_be = raw_ret_pct - be_pct
        trail_dd_pct = ((new_peak - cur_px) / new_peak) * 100.0 if new_peak > 0 else 0.0

        try:
            days_held = max(0, (today_dt - datetime.fromisoformat(added_str[:10]).date()).days)
        except Exception:
            days_held = 0

        alert_code = "OK"
        rule_msg = ""

        if sleeve == "SHORT_TERM":
            if stop_px > 0 and cur_px <= stop_px:
                alert_code = "STOP_BREACHED"
                rule_msg = f"1.5× ATR stop breached ({cur_px:.2f} ≤ {stop_px:.2f}, {raw_ret_pct:+.1f}%). Protect capital & rotate."
            elif net_after_be >= 8.0:
                alert_code = "TARGET_HIT"
                rule_msg = f"Swing target hit ({raw_ret_pct:+.1f}% gross / {net_after_be:+.1f}% net of fees). Lock gains or trail stop."
            elif (target_exit and today_str >= target_exit) or (days_held >= 28 and raw_ret_pct < 2.0):
                alert_code = "TIME_DECAY"
                rule_msg = f"Held {days_held}d with {raw_ret_pct:+.1f}% move (dead-money window). Reassess or swap to fresher momentum."
            elif next_rev and today_str >= next_rev:
                alert_code = "REVIEW_DUE"
                rule_msg = f"Weekly Short-Term check-in due (Day {days_held}, {raw_ret_pct:+.1f}% vs {be_pct:.2f}% breakeven)."
        else:
            if trail_dd_pct >= 18.0 and not snap["above_200dma"]:
                alert_code = "STOP_BREACHED"
                rule_msg = f"Trailing peak drawdown -{trail_dd_pct:.1f}% + below 200-DMA. Reassess Core thesis."
            elif not snap["above_200dma"] and raw_ret_pct <= -10.0:
                alert_code = "TREND_BREAK"
                rule_msg = f"Dropped below 200-DMA ({raw_ret_pct:+.1f}%). Check if fundamentals broke or hold through cycle."
            elif net_after_be >= 35.0:
                alert_code = "TARGET_HIT"
                rule_msg = f"Core compounder up {raw_ret_pct:+.1f}% ({net_after_be:+.1f}% net). Consider partial trim/rebalance."
            elif next_rev and today_str >= next_rev:
                alert_code = "REVIEW_DUE"
                rule_msg = f"Monthly Core check-in due (Day {days_held}, {raw_ret_pct:+.1f}% return)."

        update_watchlist_check(conn, row_id, new_peak, alert_code, rule_msg)

        if alert_code != "OK":
            alerts.append({
                "id": row_id,
                "ticker": sym,
                "clean_sym": clean_sym,
                "company": row.get("company", clean_sym),
                "status": status,
                "sleeve": sleeve,
                "cur_price": cur_px,
                "new_peak": new_peak,
                "raw_ret_pct": round(raw_ret_pct, 2),
                "net_after_be": round(net_after_be, 2),
                "alert_code": alert_code,
                "rule_msg": rule_msg,
            })

    if use_llm and alerts:
        try:
            router = OmniLLMRouter(mode="free_first", max_tokens=500)
            compact_alerts = [
                {
                    "ticker": a["clean_sym"],
                    "status": a["status"],
                    "sleeve": a["sleeve"],
                    "ret_pct": a["raw_ret_pct"],
                    "net_after_fees_pct": a["net_after_be"],
                    "trigger": a["alert_code"],
                    "note": a["rule_msg"],
                }
                for a in alerts[:8]
            ]
            prompt = (
                "Give a 1-sentence tactical Hold vs Rotate verdict for each triggered position below.\n"
                f"Positions: {json.dumps(compact_alerts, separators=(',', ':'))}\n"
                'Return ONLY JSON: {"verdicts": {"TICKER": "1 crisp sentence"}}'
            )
            raw_reply, _, _ = router._run_with_fallback(prompt)
            if raw_reply:
                cleaned = raw_reply.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
                verdicts = json.loads(cleaned).get("verdicts", {})
                for a in alerts:
                    ai_tip = verdicts.get(a["clean_sym"]) or verdicts.get(a["ticker"])
                    if ai_tip:
                        a["rule_msg"] = f"{a['rule_msg']} — AI: {ai_tip}"
                        update_watchlist_check(conn, a["id"], a["new_peak"], a["alert_code"], a["rule_msg"])
        except Exception:
            pass

    webhook_status = {}
    if notify and alerts:
        top_names = ", ".join(f"{a['clean_sym']} ({a['alert_code']})" for a in alerts[:3])
        send_windows_toast(
            title=f"Stocks-Analyzer: {len(alerts)} Position Alert(s)",
            body=f"Action/Review due on: {top_names}. Open app to reassess or rotate.",
        )

        alert_lines = [
            f"• **[{a['alert_code']}] {a['clean_sym']}** ({a['status']} • {a['raw_ret_pct']:+.2f}%): {a['rule_msg']}"
            for a in alerts[:10]
        ]
        webhook_status = notify_all_channels(
            title=f"🔔 Stocks-Analyzer: {len(alerts)} Portfolio Alert(s)",
            body="\n".join(alert_lines),
            is_alert=any(a["alert_code"] == "STOP_BREACHED" for a in alerts),
        )

    return {
        "checked": len(active_df),
        "alerts": alerts,
        "spot_fx": spot_fx,
        "prices": price_map,
        "webhook_status": webhook_status,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Automated Portfolio & Watchlist Progress Monitor")
    parser.add_argument("--notify", action="store_true", help="Send desktop & Telegram/Discord notifications if alerts fire")
    parser.add_argument("--no-llm", action="store_true", help="Skip LLM verdict generation")
    parser.add_argument("--install-task", action="store_true", help="Register daily Windows Task Scheduler reminders")
    parser.add_argument("--remove-task", action="store_true", help="Remove scheduled Windows reminder tasks")
    args = parser.parse_args()

    if args.install_task:
        ok, msg = install_windows_reminders()
        print(msg)
        sys.exit(0 if ok else 1)

    if args.remove_task:
        ok, msg = remove_windows_reminders()
        print(msg)
        sys.exit(0 if ok else 1)

    summary = run_portfolio_monitor(use_llm=not args.no_llm, notify=args.notify)
    print(f"Checked {summary['checked']} active positions | Alerts triggered: {len(summary['alerts'])}")
    for item in summary["alerts"]:
        print(f" - [{item['alert_code']}] {item['clean_sym']} ({item['sleeve']}): {item['rule_msg']}")
    if summary.get("webhook_status"):
        print("Webhook delivery:", summary["webhook_status"])
