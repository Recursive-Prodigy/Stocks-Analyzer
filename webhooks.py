import requests
from paths import ENV_FILE
from llm_router import load_project_env


def send_telegram_message(text: str, parse_mode: str = "Markdown") -> tuple[bool, str]:
    env = load_project_env(ENV_FILE)
    token = env.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = env.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        return False, "Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID"

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    try:
        r = requests.post(
            url,
            json={"chat_id": chat_id, "text": text[:4000], "parse_mode": parse_mode},
            timeout=15,
        )
        if r.status_code == 200:
            return True, "Telegram sent"
        # Retry without Markdown if special characters broke entity parsing
        r2 = requests.post(url, json={"chat_id": chat_id, "text": text[:4000]}, timeout=15)
        return (r2.status_code == 200), f"Telegram HTTP {r2.status_code}"
    except Exception as exc:
        return False, str(exc)


def send_discord_webhook(title: str, description: str, color: int = 0x00D4AA) -> tuple[bool, str]:
    env = load_project_env(ENV_FILE)
    webhook_url = env.get("DISCORD_WEBHOOK_URL", "").strip()
    if not webhook_url:
        return False, "Missing DISCORD_WEBHOOK_URL"

    payload = {
        "username": "Stocks-Analyzer",
        "embeds": [
            {
                "title": title[:256],
                "description": description[:4000],
                "color": color,
            }
        ],
    }
    try:
        r = requests.post(webhook_url, json=payload, timeout=15)
        return (r.status_code in (200, 204)), f"Discord HTTP {r.status_code}"
    except Exception as exc:
        return False, str(exc)


def notify_all_channels(title: str, body: str, is_alert: bool = False) -> dict[str, str]:
    """Broadcasts an alert or trade confirmation to both Telegram and Discord."""
    color = 0xEF4444 if is_alert else 0x00D4AA
    tg_ok, tg_msg = send_telegram_message(f"*{title}*\n\n{body}")
    dc_ok, dc_msg = send_discord_webhook(title, body, color=color)
    return {
        "telegram": "OK" if tg_ok else tg_msg,
        "discord": "OK" if dc_ok else dc_msg,
    }
