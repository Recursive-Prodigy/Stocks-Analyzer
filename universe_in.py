import csv
import io
import json
import urllib.request
from datetime import datetime, timedelta

from paths import DATA_DIR

NSE_CATALOG_FILE = DATA_DIR / "nse_india_catalog.json"


def sync_nse_public_catalog(force: bool = False) -> list[str]:
    """Fetches all active NSE-listed stocks & company names from NSE India's official equity CSV."""
    if not force and NSE_CATALOG_FILE.exists():
        try:
            cached = json.loads(NSE_CATALOG_FILE.read_text(encoding="utf-8"))
            age = datetime.now() - datetime.fromisoformat(cached["updated_at"])
            if age < timedelta(days=30) and len(cached.get("tickers", [])) > 500 and cached.get("names"):
                return cached["tickers"]
        except Exception:
            pass

    names_map: dict[str, str] = {}
    try:
        req = urllib.request.Request(
            "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv",
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
                "Accept": "text/csv,*/*",
                "Referer": "https://www.nseindia.com/",
            },
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            raw_csv = resp.read().decode("utf-8", errors="ignore")

        reader = csv.DictReader(io.StringIO(raw_csv))
        for row in reader:
            sym = (row.get("SYMBOL") or "").strip().upper()
            comp_name = (row.get("NAME OF COMPANY") or "").strip()
            series = (row.get(" SERIES") or row.get("SERIES") or "").strip().upper()
            if sym and series in {"EQ", "BE", "BZ", "SM", "ST"}:
                names_map[sym] = comp_name or sym
    except Exception:
        pass

    sorted_names = dict(sorted(names_map.items()))
    combined = [f"{sym}.NS" for sym in sorted_names]

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    NSE_CATALOG_FILE.write_text(
        json.dumps(
            {
                "updated_at": datetime.now().isoformat(),
                "source": "NSE India Official EQUITY_L.csv (.NS)",
                "count": len(combined),
                "tickers": combined,
                "names": sorted_names,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return combined


def get_in_name_map() -> dict[str, str]:
    """Returns {'BALRAMCHIN': 'Balrampur Chini Mills Limited', ...} from cached NSE catalog."""
    if NSE_CATALOG_FILE.exists():
        try:
            cached = json.loads(NSE_CATALOG_FILE.read_text(encoding="utf-8"))
            if cached.get("names"):
                return cached["names"]
        except Exception:
            pass
    sync_nse_public_catalog(force=True)
    if NSE_CATALOG_FILE.exists():
        return json.loads(NSE_CATALOG_FILE.read_text(encoding="utf-8")).get("names", {})
    return {}


def get_in_universe(max_tickers: int = 0) -> list[str]:
    tickers = sync_nse_public_catalog(force=False)
    return tickers if max_tickers <= 0 else tickers[:max_tickers]