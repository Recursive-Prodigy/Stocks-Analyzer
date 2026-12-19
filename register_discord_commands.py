import requests
from pathlib import Path


def load_env(path: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    if not path.exists():
        return env
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        env[k.strip()] = v.strip().strip('"').strip("'")
    return env


env = load_env(Path(__file__).resolve().parent / ".env")
APP_ID = env["DISCORD_APP_ID"].strip()
BOT_TOKEN = env["DISCORD_BOT_TOKEN"].strip()

STATUS_CHOICES = [
    {"name": "INVESTED", "value": "INVESTED"},
    {"name": "WATCHING", "value": "WATCHING"},
]

SLEEVE_CHOICES = [
    {"name": "SHORT_TERM (1–6w)", "value": "SHORT_TERM"},
    {"name": "CORE_LONG (1–3y+)", "value": "CORE_LONG"},
]

COMMANDS = [
    {"name": "portfolio", "description": "View live portfolio & USD/INR snapshot"},
    {"name": "audit", "description": "Run full portfolio audit & AI rotation strategist"},
    {"name": "tax", "description": "View FY realized STCG/LTCG & open holding windows"},
    {"name": "history", "description": "View last 10 closed trades and realized P&L"},
    {"name": "wipe", "description": "Wipe all open & watchlist positions from local DB"},
    {"name": "queue", "description": "Inspect pending items in the cloud sync queue"},
    {"name": "clearqueue", "description": "Clear all pending items in the cloud sync queue"},
    {
        "name": "scan",
        "description": "Scan up to 4 INDmoney / NSE broker screenshots",
        "options": [
            {"name": "image1", "description": "Broker screenshot 1", "type": 11, "required": True},
            {"name": "image2", "description": "Broker screenshot 2", "type": 11, "required": False},
            {"name": "image3", "description": "Broker screenshot 3", "type": 11, "required": False},
            {"name": "image4", "description": "Broker screenshot 4", "type": 11, "required": False},
        ],
    },
    {
        "name": "del",
        "description": "Delete a position from active portfolio or watchlist",
        "options": [
            {"name": "ticker", "description": "Stock symbol (e.g. LLOYDSENGG, FEIM)", "type": 3, "required": True},
            {"name": "status", "description": "Target INVESTED or WATCHING", "type": 3, "required": False, "choices": STATUS_CHOICES},
        ],
    },
    {
        "name": "undo",
        "description": "Undo the last merged lot on a position",
        "options": [
            {"name": "ticker", "description": "Stock symbol (e.g. SUZLON)", "type": 3, "required": True},
            {"name": "status", "description": "Target INVESTED or WATCHING", "type": 3, "required": False, "choices": STATUS_CHOICES},
        ],
    },
    {
        "name": "edit",
        "description": "Edit shares, price, sleeve, or buy date on a position",
        "options": [
            {"name": "ticker", "description": "Stock symbol", "type": 3, "required": True},
            {"name": "status", "description": "Target INVESTED or WATCHING", "type": 3, "required": False, "choices": STATUS_CHOICES},
            {"name": "shares", "description": "Updated share quantity", "type": 10, "required": False},
            {"name": "price", "description": "Updated average entry price", "type": 10, "required": False},
            {"name": "sleeve", "description": "Holding horizon sleeve", "type": 3, "required": False, "choices": SLEEVE_CHOICES},
            {"name": "date", "description": "Buy date (YYYY-MM-DD)", "type": 3, "required": False},
        ],
    },
    {
        "name": "sell",
        "description": "Mark a position sold (FIFO exit) using live quote or exact price",
        "options": [
            {"name": "ticker", "description": "Stock symbol (e.g. FEIM, AYA)", "type": 3, "required": True},
            {"name": "shares", "description": "Shares sold (leave blank for ALL)", "type": 10, "required": False},
            {"name": "price", "description": "Exact exit price (leave blank for live quote)", "type": 10, "required": False},
            {"name": "date", "description": "Sell date (YYYY-MM-DD, blank for today)", "type": 3, "required": False},
        ],
    },
]

resp = requests.put(
    f"https://discord.com/api/v10/applications/{APP_ID}/commands",
    headers={"Authorization": f"Bot {BOT_TOKEN}", "Content-Type": "application/json"},
    json=COMMANDS,
    timeout=15,
)
print(resp.status_code, resp.json())
