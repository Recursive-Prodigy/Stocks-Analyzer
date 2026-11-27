import subprocess
import sys
from pathlib import Path
import pandas as pd
import streamlit as st
import yaml

ROOT = Path(__file__).resolve().parent
if (ROOT / "src").exists():
    sys.path.insert(0, str(ROOT / "src"))
else:
    sys.path.insert(0, str(ROOT))

from paths import CONFIG_DIR
from ingest_us import init_db, download_bulk_ohlcv, fetch_ticker_catalysts
from universe_us import (
    get_us_universe,
    get_us_name_map,
    sync_nasdaq_all_catalog,
    sync_all_us_exchanges,
    sync_indmoney_public_catalog,
)
from universe_in import get_in_universe, get_in_name_map, sync_nse_public_catalog
from features import extract_features
from scorer import score_stock, rank_all_stocks
from llm_router import OmniLLMRouter


@st.cache_resource
def get_router(mode: str = "free_first", forced_model: str | None = None) -> OmniLLMRouter:
    return OmniLLMRouter(mode=mode, forced_model=forced_model)


@st.cache_data(ttl=900, show_spinner=False)
def run_market_scan(
    scan_mode: str,
    max_size: int,
    top_n_cat: int,
    extra_tickers: tuple[str, ...] = (),
) -> dict:
    is_india = scan_mode == "india_nse"
    cfg_path = CONFIG_DIR / "markets" / ("in.yaml" if is_india else "us.yaml")
    market_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    weights_cfg = yaml.safe_load((CONFIG_DIR / "weights.yaml").read_text(encoding="utf-8"))

    if is_india:
        normalized_extras = [t if t.endswith(".NS") else f"{t}.NS" for t in extra_tickers]
        tickers = list(dict.fromkeys(get_in_universe(max_tickers=max_size) + normalized_extras))
        fx_pair = "USDINR=X"
        min_price = float(market_cfg.get("universe", {}).get("min_price_inr", 50.0))
    else:
        tickers = list(dict.fromkeys(get_us_universe(mode=scan_mode, max_tickers=max_size) + list(extra_tickers)))
        fx_pair = market_cfg.get("fx_pair", "USDINR=X")
        min_price = 2.0

    raw_catalog_count = len(tickers)

    conn = init_db()
    bundle = download_bulk_ohlcv(tickers, market_cfg["benchmark"], fx_pair)
    feat = extract_features(
        bundle["history"],
        tickers,
        market_cfg["benchmark"],
        min_price_usd=min_price,
        min_avg_vol=100_000.0,
    )

    prelim = []
    for sym, f_data in feat["stocks"].items():
        tech_score, _, _ = score_stock(sym, f_data, {}, weights_cfg)
        prelim.append((tech_score, f_data["rel_strength_pct"], sym))
    prelim.sort(reverse=True)

    top_candidates = [sym for _, _, sym in prelim[:top_n_cat]]
    check_extras = [t if t.endswith(".NS") else f"{t}.NS" for t in extra_tickers] if is_india else list(extra_tickers)
    for extra in check_extras:
        if extra in feat["stocks"] and extra not in top_candidates:
            top_candidates.append(extra)

    meta = fetch_ticker_catalysts(top_candidates)
    top_feat = {"benchmark_chg": feat["benchmark_chg"], "stocks": {s: feat["stocks"][s] for s in top_candidates}}
    ranked = rank_all_stocks(conn, market_cfg["market"], top_feat, meta, weights_cfg, {})

    return {
        "is_india": is_india,
        "ranked": ranked,
        "spot_fx": bundle["fx_rate"],
        "bench": market_cfg["benchmark"],
        "bench_chg": feat["benchmark_chg"],
        "raw_catalog_count": raw_catalog_count,
        "liquid_count": len(feat["stocks"]),
        "min_price": min_price,
    }


def allocate_us_capital(df: pd.DataFrame, total_usd: float, mode: str) -> pd.DataFrame:
    df = df.copy()
    if df.empty or total_usd <= 0:
        df["Alloc ($)"] = 0.0
        df["Est. Shares"] = 0.0
        return df

    if mode == "Single Stock (Full Pool per Pick)":
        df["Alloc ($)"] = round(total_usd, 2)
    elif mode == "Equal Split Across Selected":
        df["Alloc ($)"] = round(total_usd / len(df), 2)
    else:
        total_score = df["score"].sum()
        df["Alloc ($)"] = (total_usd * (df["score"] / total_score)).round(2) if total_score > 0 else 0.0

    brokerage = (df["Alloc ($)"] * 0.0025).clip(upper=25.0)
    net_invested = (df["Alloc ($)"] - brokerage).clip(lower=0.0)
    df["Est. Shares"] = (net_invested / df["price_usd"]).round(4)
    return df


def allocate_india_capital(df: pd.DataFrame, total_inr: float, mode: str) -> pd.DataFrame:
    df = df.copy()
    if df.empty or total_inr <= 0:
        df["Alloc (₹)"] = 0.0
        df["Est. Shares"] = 0
        return df

    if mode == "Single Stock (Full Pool per Pick)":
        df["Alloc (₹)"] = round(total_inr, 2)
    elif mode == "Equal Split Across Selected":
        df["Alloc (₹)"] = round(total_inr / len(df), 2)
    else:
        total_score = df["score"].sum()
        df["Alloc (₹)"] = (total_inr * (df["score"] / total_score)).round(2) if total_score > 0 else 0.0

    df["Est. Shares"] = (df["Alloc (₹)"] // df["price_usd"]).astype(int)
    return df


def main():
    st.set_page_config(page_title="Stocks-Analyzer — Market Triage & Position Sizer", layout="wide")

    # --- SIDEBAR CONTROLS ---
    st.sidebar.title("Stocks-Analyzer")
    st.sidebar.caption("Multi-Market Triage & Sizing Engine")

    MODE_LABELS = {
        "us_all": "All US Stocks (NYSE / NASDAQ / AMEX)",
        "us_tech": "US Tech / Nasdaq (All NASDAQ Listed)",
        "india_nse": "All Indian Market Stocks (NSE)",
        "all_indmoney": "Full INDmoney Catalog (All Available in App)",
    }

    scan_choice = st.sidebar.radio(
        "Market & Universe Mode",
        options=list(MODE_LABELS.keys()),
        format_func=lambda k: MODE_LABELS[k],
        index=1,
    )

    if st.sidebar.button("Sync Active Market Catalog"):
        with st.spinner("Refreshing symbol directory..."):
            if scan_choice == "india_nse":
                cat = sync_nse_public_catalog(force=True)
            elif scan_choice == "us_tech":
                cat = sync_nasdaq_all_catalog(force=True)
            elif scan_choice == "us_all":
                cat = sync_all_us_exchanges(force=True)
            else:
                cat = sync_indmoney_public_catalog(force=True)
        st.sidebar.success(f"Synced {len(cat)} symbols!")

    st.sidebar.divider()
    is_india_mode = scan_choice == "india_nse"

    if is_india_mode:
        st.sidebar.subheader("INR Capital Sizer (NSE)")
        invest_inr = st.sidebar.number_input(
            "Amount to Invest (₹)", min_value=500.0, max_value=10_000_000.0, value=3000.0, step=500.0
        )
        currency_mode = "INR (₹)"
        fx_markup_pct = 0.0
        custom_fx = 0.0
    else:
        st.sidebar.subheader("Capital & INDmoney FX Converter")
        currency_mode = st.sidebar.radio("Input Currency", ["INR (₹)", "USD ($)"], horizontal=True)
        if currency_mode == "INR (₹)":
            invest_inr = st.sidebar.number_input(
                "Amount to Invest (₹)", min_value=500.0, max_value=10_000_000.0, value=3000.0, step=500.0
            )
        else:
            invest_usd_raw = st.sidebar.number_input(
                "Amount to Invest ($)", min_value=5.0, max_value=100_000.0, value=35.0, step=5.0
            )

        fx_markup_pct = st.sidebar.slider(
            "Bank Forex Markup (%)",
            min_value=0.0,
            max_value=2.0,
            value=0.85,
            step=0.05,
            help="INDmoney partner banks typically apply 0.5% to 1.2% FX spread.",
        )
        custom_fx = st.sidebar.number_input(
            "Override Effective USD/INR (0 = Auto)", min_value=0.0, max_value=200.0, value=0.0, step=0.10
        )

    alloc_strategy = st.sidebar.selectbox(
        "Position Sizing Mode",
        [
            "Single Stock (Full Pool per Pick)",
            "Score-Weighted Split Across Selected",
            "Equal Split Across Selected",
        ],
    )

    st.sidebar.divider()
    st.sidebar.subheader("Omni LLM Brief Engine")
    base_router = get_router()
    llm_mode = st.sidebar.selectbox("Api Type", ["free_first", "local_only", "paid_only", "offline_only"], index=0)
    all_discovered = (
        ["auto (cascade)"]
        + base_router.catalog.get("gemini", [])
        + base_router.catalog.get("openrouter_free", [])
        + base_router.catalog.get("local_ollama", [])
        + base_router.catalog.get("openai_paid", [])
        + base_router.catalog.get("claude_paid", [])
    )
    chosen_model = st.sidebar.selectbox("Model", all_discovered, index=0)

    uploaded_file = st.sidebar.file_uploader("Optional: Upload CSV/TXT Tickers to Highlight", type=["csv", "txt"])
    highlight_tickers: set[str] = set()
    if uploaded_file is not None:
        raw_txt = uploaded_file.read().decode("utf-8", errors="ignore")
        for token in raw_txt.replace(",", " ").replace("\n", " ").split():
            clean = token.strip().upper().replace(".NS", "")
            if clean.replace("&", "").replace("-", "").isalnum() and 1 <= len(clean) <= 15:
                highlight_tickers.add(clean)

    # --- RUN PIPELINE ---
    with st.spinner(f"Scanning {MODE_LABELS[scan_choice]}..."):
        data = run_market_scan(
            scan_mode=scan_choice,
            max_size=0,
            top_n_cat=25,
            extra_tickers=tuple(sorted(highlight_tickers)),
        )

    # --- TOP METRICS BAR ---
    if is_india_mode:
        st.title("Indian Market (NSE) Triage & Position Sizer")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric(f"Benchmark ({data['bench']})", f"{data['bench_chg']:+.2f}%")
        m2.metric("Deployable Capital", f"₹{invest_inr:,.0f}", "Whole-share NSE sizing")
        m3.metric(
            "Liquid Stocks Scanned",
            f"{data['liquid_count']:,}",
            f"of {data['raw_catalog_count']:,} cataloged",
        )
        m4.metric("Top Candidates Ranked", f"{len(data['ranked'])}")
        st.caption(
            f"**Scan Funnel:** `{data['raw_catalog_count']:,}` catalog symbols → "
            f"`{data['liquid_count']:,}` passed liquidity gate (Price ≥ ₹{data['min_price']:.0f}, Avg Vol ≥ 100K) → "
            f"`{len(data['ranked'])}` top-scored candidates enriched with news/catalysts."
        )
    else:
        spot_fx = data["spot_fx"]
        effective_fx = custom_fx if custom_fx > 0 else round(spot_fx * (1 + fx_markup_pct / 100.0), 2)
        if currency_mode == "INR (₹)":
            deployable_usd = round(invest_inr / effective_fx, 2)
            display_inr = invest_inr
        else:
            deployable_usd = round(invest_usd_raw, 2)
            display_inr = round(invest_usd_raw * effective_fx, 2)

        st.title("Market Triage & INDmoney Position Sizer")
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric(f"Benchmark ({data['bench']})", f"{data['bench_chg']:+.2f}%")
        m2.metric("Spot USD/INR", f"₹{spot_fx:.2f}", f"+{fx_markup_pct:.2f}% INDmoney est. -> ₹{effective_fx:.2f}")
        m3.metric("Your Capital", f"₹{display_inr:,.0f}", f"${deployable_usd:,.2f} deployable USD")
        m4.metric(
            "Liquid Stocks Scanned",
            f"{data['liquid_count']:,}",
            f"of {data['raw_catalog_count']:,} cataloged",
        )
        m5.metric("Top Candidates Ranked", f"{len(data['ranked'])}")
        st.caption(
            f"**Scan Funnel:** `{data['raw_catalog_count']:,}` catalog symbols → "
            f"`{data['liquid_count']:,}` passed liquidity gate (Price ≥ ${data['min_price']:.2f}, Avg Vol ≥ 100K) → "
            f"`{len(data['ranked'])}` top-scored candidates enriched with news/catalysts."
        )

    # --- FILTER & TABLE ---
    ranked_df = pd.DataFrame(data["ranked"])
    if ranked_df.empty:
        st.warning("No stocks matched liquidity criteria.")
        st.stop()

    name_map = get_in_name_map() if is_india_mode else get_us_name_map(scan_choice)
    ranked_df["DisplayTicker"] = ranked_df["ticker"].str.replace(".NS", "", regex=False)
    ranked_df["Company"] = ranked_df["DisplayTicker"].map(lambda s: name_map.get(s, s))
    ranked_df["Triggers"] = ranked_df["reasons"].apply(lambda x: ", ".join(x) if x else "-")
    ranked_df["Top Headline"] = ranked_df["headlines"].apply(lambda x: x[0] if x else "Technical setup")
    if highlight_tickers:
        ranked_df["Tag"] = ranked_df["DisplayTicker"].apply(lambda t: "UPLOADED ★" if t in highlight_tickers else "")

    f1, f2, f3 = st.columns([2, 1, 1])
    search_q = f1.text_input("Filter by Ticker, Company Name, or Trigger (e.g., Rubrik, EARN, 50DMA)")
    tier_filter = f2.multiselect("Priority Tiers", ["P1", "P2", "P3"], default=["P1", "P2"])
    min_score = f3.slider("Minimum Score", 0, 100, 40)

    filtered = ranked_df[ranked_df["tier"].isin(tier_filter) & (ranked_df["score"] >= min_score)]
    if search_q.strip():
        q = search_q.strip().upper()
        filtered = filtered[
            filtered["DisplayTicker"].str.contains(q)
            | filtered["Company"].str.upper().str.contains(q)
            | filtered["Triggers"].str.upper().str.contains(q)
        ]

    if is_india_mode:
        filtered["Price (₹)"] = filtered["price_usd"].round(2)
        sized_df = allocate_india_capital(filtered, invest_inr, alloc_strategy)
        display_cols = [
            "DisplayTicker", "Company", "tier", "status_flag", "score", "delta", "day_chg_pct",
            "rel_vol", "rsi_14", "Price (₹)", "Alloc (₹)", "Est. Shares", "Triggers", "Top Headline"
        ]
        col_cfg = {
            "DisplayTicker": st.column_config.TextColumn("NSE Symbol"),
            "Company": st.column_config.TextColumn("Company Name"),
            "tier": st.column_config.TextColumn("Tier"),
            "status_flag": st.column_config.TextColumn("Status"),
            "score": st.column_config.NumberColumn("Score", format="%d"),
            "delta": st.column_config.NumberColumn("Δ", format="%+d"),
            "day_chg_pct": st.column_config.NumberColumn("Day %", format="%+.2f%%"),
            "rel_vol": st.column_config.NumberColumn("RelVol", format="%.2fx"),
            "rsi_14": st.column_config.NumberColumn("RSI", format="%.1f"),
            "Price (₹)": st.column_config.NumberColumn("Price (₹)", format="₹%,.2f"),
            "Alloc (₹)": st.column_config.NumberColumn("Suggested (₹)", format="₹%,.0f"),
            "Est. Shares": st.column_config.NumberColumn("Whole Qty", format="%d"),
        }
    else:
        filtered["Price (INR)"] = (filtered["price_usd"] * effective_fx).round(0)
        sized_df = allocate_us_capital(filtered, deployable_usd, alloc_strategy)
        display_cols = [
            "DisplayTicker", "Company", "tier", "status_flag", "score", "delta", "day_chg_pct",
            "rel_vol", "rsi_14", "price_usd", "Price (INR)", "Alloc ($)", "Est. Shares", "Triggers", "Top Headline"
        ]
        col_cfg = {
            "DisplayTicker": st.column_config.TextColumn("Ticker"),
            "Company": st.column_config.TextColumn("Company Name"),
            "tier": st.column_config.TextColumn("Tier"),
            "status_flag": st.column_config.TextColumn("Status"),
            "score": st.column_config.NumberColumn("Score", format="%d"),
            "delta": st.column_config.NumberColumn("Δ", format="%+d"),
            "day_chg_pct": st.column_config.NumberColumn("Day %", format="%+.2f%%"),
            "rel_vol": st.column_config.NumberColumn("RelVol", format="%.2fx"),
            "rsi_14": st.column_config.NumberColumn("RSI", format="%.1f"),
            "price_usd": st.column_config.NumberColumn("Price ($)", format="$%.2f"),
            "Price (INR)": st.column_config.NumberColumn("Price (₹)", format="₹%,.0f"),
            "Alloc ($)": st.column_config.NumberColumn("Suggested ($)", format="$%.2f"),
            "Est. Shares": st.column_config.NumberColumn("INDmoney Qty", format="%.4f"),
        }

    if highlight_tickers:
        display_cols.insert(2, "Tag")

    st.subheader(f"Ranked Opportunities ({len(sized_df)} matching)")
    st.dataframe(sized_df[display_cols], width="stretch", hide_index=True, column_config=col_cfg)

    # --- SIDE-BY-SIDE COMPARISON & AI BRIEF ---
    st.divider()
    st.subheader("Compare & Generate Catalyst Brief")
    default_picks = sized_df["DisplayTicker"].head(3).tolist()
    selected_tickers = st.multiselect(
        "Select up to 4 stocks to compare side-by-side:",
        ranked_df["DisplayTicker"].tolist(),
        default=default_picks,
        max_selections=4,
    )

    if selected_tickers:
        active_router = get_router(
            mode=llm_mode,
            forced_model=None if chosen_model == "auto (cascade)" else chosen_model,
        )
        sub_df = ranked_df[ranked_df["DisplayTicker"].isin(selected_tickers)].copy()
        if is_india_mode:
            sub_df["Price (₹)"] = sub_df["price_usd"].round(2)
            comp_df = allocate_india_capital(sub_df, invest_inr, alloc_strategy)
        else:
            sub_df["Price (INR)"] = (sub_df["price_usd"] * effective_fx).round(0)
            comp_df = allocate_us_capital(sub_df, deployable_usd, alloc_strategy)

        cols = st.columns(len(comp_df))
        for col, (_, row) in zip(cols, comp_df.iterrows()):
            sym_clean = row["DisplayTicker"]
            with col:
                st.markdown(f"### {sym_clean} (`{row['tier']}` • {row['score']}/100)")
                st.caption(f"**{row['Company']}**")
                if is_india_mode:
                    st.write(f"**Price:** `₹{row['Price (₹)']:,.2f}`")
                    st.write(f"**Suggested Allocation:** `₹{row['Alloc (₹)']:,.0f}` → **`{row['Est. Shares']}` shares**")
                else:
                    st.write(f"**Price:** `${row['price_usd']}` (~₹{row['Price (INR)']:,.0f})")
                    st.write(f"**Suggested Allocation:** `${row['Alloc ($)']:.2f}` → **`{row['Est. Shares']:.4f}` shares**")
                st.write(f"**Day:** `{row['day_chg_pct']:+.2f}%` | **RelVol:** `{row['rel_vol']}x` | **RSI:** `{row['rsi_14']}`")
                st.caption(f"Triggers: {row['Triggers']}")
                summary_md, engine_used = active_router.summarize_stock(row.to_dict())
                st.info(f"{summary_md}\n\n*Engine: `{engine_used}`*")
                if is_india_mode:
                    st.link_button(f"Open {sym_clean} on Screener.in", f"https://www.screener.in/company/{sym_clean}/")
                elif sym_clean.endswith(".L"):
                    ucits_slug = sym_clean[:-2].lower()
                    st.link_button(f"Open {sym_clean} on INDmoney UCITS", f"https://www.indmoney.com/ucits/{ucits_slug}")
                else:
                    st.link_button(
                        f"Open {sym_clean} on INDmoney",
                        f"https://www.indmoney.com/us-stocks/{sym_clean.lower()}-share-price",
                    )


if __name__ == "__main__":
    from streamlit.runtime.scriptrunner import get_script_run_ctx

    if get_script_run_ctx() is None:
        subprocess.run([sys.executable, "-m", "streamlit", "run", str(Path(__file__).resolve())])
        sys.exit(0)
    main()