import json
import re
import urllib.request
from datetime import datetime, timedelta

from paths import DATA_DIR

NASDAQ_CATALOG_FILE = "nasdaq_all_catalog.json"
ALL_US_CATALOG_FILE = "all_us_exchanges_catalog.json"
INDMONEY_CATALOG_FILE = "indmoney_us_catalog.json"
US_ETF_CATALOG_FILE = "us_ucits_etf_catalog.json"

INDMONEY_LSE_UCITS_NAMES = {
    "VWRA.L": "Vanguard FTSE All-World UCITS ETF (USD)",
    "CSPX.L": "iShares Core S&P 500 UCITS ETF (USD)",
    "VUAA.L": "Vanguard S&P 500 UCITS ETF (USD)",
    "SPYL.L": "SPDR S&P 500 UCITS ETF (USD)",
    "EQQQ.L": "Invesco EQQQ NASDAQ-100 UCITS ETF",
    "CNDX.L": "iShares NASDAQ 100 UCITS ETF (USD)",
    "IUIT.L": "iShares S&P 500 Info Tech UCITS ETF",
    "IWDA.L": "iShares Core MSCI World UCITS ETF (USD)",
    "SWDA.L": "iShares Core MSCI World UCITS ETF",
    "SWRD.L": "SPDR MSCI World UCITS ETF (USD)",
    "EIMI.L": "iShares Core MSCI EM IMI UCITS ETF (USD)",
    "WSML.L": "iShares MSCI World Small Cap UCITS ETF",
    "AUCO.L": "L&G Gold Mining UCITS ETF",
    "IGLN.L": "iShares Physical Gold ETC (USD)",
    "SGLN.L": "iShares Physical Gold ETC",
}


def _fetch_nasdaq_trader_file(
    url: str,
    sym_idx: int,
    name_idx: int,
    test_idx: int,
    etf_idx: int | None = None,
    only_etfs: bool = False,
) -> dict[str, str]:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        lines = resp.read().decode("utf-8", errors="ignore").splitlines()

    mapping: dict[str, str] = {}
    for line in lines[1:]:
        if line.startswith("File Creation Time"):
            continue
        parts = line.split("|")
        max_needed = max([sym_idx, name_idx, test_idx] + ([etf_idx] if etf_idx is not None else []))
        if len(parts) <= max_needed:
            continue
        sym = parts[sym_idx].strip().upper().replace(".", "-")
        raw_name = parts[name_idx].strip()
        clean_name = raw_name.split(" - ")[0].strip() if " - " in raw_name else raw_name
        is_test = parts[test_idx].strip().upper() == "Y"
        is_etf = (parts[etf_idx].strip().upper() == "Y") if etf_idx is not None else False

        if only_etfs and not is_etf:
            continue
        if not is_test and re.fullmatch(r"[A-Z0-9-]{1,6}", sym):
            mapping[sym] = clean_name or sym
    return dict(sorted(mapping.items()))


def _load_or_sync(
    cache_file: str,
    source_label: str,
    fetch_fn,
    force: bool = False,
    min_expected: int = 1000,
) -> dict[str, str]:
    path = DATA_DIR / cache_file
    if not force and path.exists():
        try:
            cached = json.loads(path.read_text(encoding="utf-8"))
            age = datetime.now() - datetime.fromisoformat(cached["updated_at"])
            if age < timedelta(days=30) and len(cached.get("names", {})) >= min_expected:
                return cached["names"]
        except Exception:
            pass

    mapping = fetch_fn()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "updated_at": datetime.now().isoformat(),
                "source": source_label,
                "count": len(mapping),
                "tickers": list(mapping.keys()),
                "names": mapping,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return mapping


def sync_nasdaq_all_catalog(force: bool = False) -> list[str]:
    mapping = _load_or_sync(
        NASDAQ_CATALOG_FILE,
        "All NASDAQ Listed Securities (nasdaqlisted.txt)",
        lambda: _fetch_nasdaq_trader_file(
            "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt", sym_idx=0, name_idx=1, test_idx=3
        ),
        force=force,
    )
    return list(mapping.keys())


def sync_all_us_exchanges(force: bool = False) -> list[str]:
    def _fetch():
        nasdaq = _fetch_nasdaq_trader_file(
            "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt", sym_idx=0, name_idx=1, test_idx=3
        )
        other = _fetch_nasdaq_trader_file(
            "https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt", sym_idx=0, name_idx=1, test_idx=6
        )
        return dict(sorted({**other, **nasdaq}.items()))

    mapping = _load_or_sync(
        ALL_US_CATALOG_FILE,
        "All US Exchanges (NYSE + NASDAQ + AMEX)",
        _fetch,
        force=force,
    )
    return list(mapping.keys())


def sync_indmoney_public_catalog(force: bool = False) -> list[str]:
    def _fetch():
        nasdaq = _fetch_nasdaq_trader_file(
            "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt", sym_idx=0, name_idx=1, test_idx=3
        )
        other = _fetch_nasdaq_trader_file(
            "https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt", sym_idx=0, name_idx=1, test_idx=6
        )
        return dict(sorted({**other, **nasdaq, **INDMONEY_LSE_UCITS_NAMES}.items()))

    mapping = _load_or_sync(
        INDMONEY_CATALOG_FILE,
        "Full INDmoney Catalog (US Stocks, Global ETFs & LSE UCITS ETFs)",
        _fetch,
        force=force,
    )
    return list(mapping.keys())


def sync_us_etf_catalog(force: bool = False) -> list[str]:
    """Pulls all official US-listed ETFs (nasdaqlisted + otherlisted ETF=Y) + LSE UCITS ETFs."""
    def _fetch():
        nasdaq_etfs = _fetch_nasdaq_trader_file(
            "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt",
            sym_idx=0,
            name_idx=1,
            test_idx=3,
            etf_idx=6,
            only_etfs=True,
        )
        other_etfs = _fetch_nasdaq_trader_file(
            "https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt",
            sym_idx=0,
            name_idx=1,
            test_idx=6,
            etf_idx=4,
            only_etfs=True,
        )
        return dict(sorted({**other_etfs, **nasdaq_etfs, **INDMONEY_LSE_UCITS_NAMES}.items()))

    mapping = _load_or_sync(
        US_ETF_CATALOG_FILE,
        "All US & LSE UCITS ETFs",
        _fetch,
        force=force,
        min_expected=500,
    )
    return list(mapping.keys())


def get_us_name_map(mode: str = "us_all") -> dict[str, str]:
    if mode == "all_etfs":
        return _load_or_sync(
            US_ETF_CATALOG_FILE,
            "All US & LSE UCITS ETFs",
            lambda: {
                **_fetch_nasdaq_trader_file("https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt", 0, 1, 6, 4, True),
                **_fetch_nasdaq_trader_file("https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt", 0, 1, 3, 6, True),
                **INDMONEY_LSE_UCITS_NAMES,
            },
            min_expected=500,
        )
    if mode in ("tech_focus", "us_tech"):
        return _load_or_sync(
            NASDAQ_CATALOG_FILE,
            "All NASDAQ Listed Securities",
            lambda: _fetch_nasdaq_trader_file(
                "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt", sym_idx=0, name_idx=1, test_idx=3
            ),
        )
    if mode == "all_indmoney":
        return _load_or_sync(
            INDMONEY_CATALOG_FILE,
            "Full INDmoney Catalog",
            lambda: {
                **_fetch_nasdaq_trader_file("https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt", 0, 1, 6),
                **_fetch_nasdaq_trader_file("https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt", 0, 1, 3),
                **INDMONEY_LSE_UCITS_NAMES,
            },
        )
    return _load_or_sync(
        ALL_US_CATALOG_FILE,
        "All US Exchanges",
        lambda: {
            **_fetch_nasdaq_trader_file("https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt", 0, 1, 6),
            **_fetch_nasdaq_trader_file("https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt", 0, 1, 3),
        },
    )


def get_us_universe(mode: str = "us_all", max_tickers: int = 0) -> list[str]:
    tickers = list(get_us_name_map(mode).keys())
    return tickers if max_tickers <= 0 else tickers[:max_tickers]