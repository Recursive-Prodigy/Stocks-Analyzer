from datetime import datetime
import json
import webbrowser
import yaml

from paths import CONFIG_DIR, OUTPUT_DIR
from ingest_us import init_db, download_bulk_ohlcv, fetch_ticker_catalysts
from universe_us import get_us_universe, sync_indmoney_public_catalog
from features import extract_features
from scorer import score_stock, rank_all_stocks
from llm_router import OmniLLMRouter

MD_OUTPUT_PATH = OUTPUT_DIR / "priority_brief.md"
HTML_OUTPUT_PATH = OUTPUT_DIR / "triage_dashboard.html"


def indmoney_url(ticker: str) -> str:
    return f"https://www.indmoney.com/us-stocks/{ticker.lower().replace('.', '-')}-share-price"


def tradingview_url(ticker: str) -> str:
    return f"https://www.tradingview.com/chart/?symbol={ticker.upper()}"


def indmoney_link(ticker: str) -> str:
    return f"[**{ticker}**]({indmoney_url(ticker)})"


def generate_brief(
    ranked: list[dict],
    market_cfg: dict,
    fx_rate: float,
    bench_chg: float,
    router: OmniLLMRouter,
    total_scanned: int,
) -> str:
    cap_inr = market_cfg.get("test_capital_inr", 3000)
    bench = market_cfg["benchmark"]
    min_display = market_cfg.get("universe", {}).get("min_display_score", 50)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M IST")

    p1_hits = [r for r in ranked if r["tier"] == "P1"]
    p2_hits = [r for r in ranked if r["tier"] == "P2" and r["score"] >= min_display]
    hidden_count = max(0, total_scanned - len(p1_hits) - len(p2_hits))
    used_engines = set()

    lines = [
        f"# INDmoney US Market Triage Brief — {now_str}",
        f"**Benchmark ({bench}):** `{bench_chg:+.2f}%` | **USD/INR:** `₹{fx_rate:.2f}` | **Sandbox Pool:** `₹{cap_inr}` | **Scanned:** `{total_scanned}` liquid US stocks",
        "",
        f"## 🔥 P1 — High-Conviction Setups ({len(p1_hits)} stocks)",
    ]

    if not p1_hits:
        lines.append("_No US equities crossed the P1 threshold today._\n")
    else:
        lines.append("| Ticker | Flag | Score (Δ) | Day % | RelVol | Price (INR Est.) | ₹3k Qty | Triggers |")
        lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
        for r in p1_hits:
            inr_price = r["price_usd"] * fx_rate
            frac_qty = cap_inr / inr_price if inr_price > 0 else 0
            tags = ", ".join(r["reasons"]) if r["reasons"] else "-"
            lines.append(
                f"| {indmoney_link(r['ticker'])} | {r['status_flag']} | **{r['score']}** ({r['delta']:+d}) "
                f"| {r['day_chg_pct']:+.2f}% | {r['rel_vol']}x | ${r['price_usd']} (~₹{inr_price:,.0f}) "
                f"| `{frac_qty:.3f}` | `{tags}` |"
            )
        lines.append("")
        for r in p1_hits:
            summary, engine = router.summarize_stock(r)
            used_engines.add(engine)
            lines.append(f"* **{r['ticker']} Brief:**\n{summary}")
        lines.append("")

    lines.append(f"## 👀 P2 — Secondary Radar ({len(p2_hits)} stocks)")
    if not p2_hits:
        lines.append("_No secondary movers crossed display threshold today._\n")
    else:
        lines.append("| Ticker | Score (Δ) | Day % | RelVol | RSI | Price (INR Est.) | Triggers |")
        lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
        for r in p2_hits:
            inr_price = r["price_usd"] * fx_rate
            tags = ", ".join(r["reasons"]) if r["reasons"] else "-"
            lines.append(
                f"| {indmoney_link(r['ticker'])} | **{r['score']}** ({r['delta']:+d}) | {r['day_chg_pct']:+.2f}% "
                f"| {r['rel_vol']}x | {r['rsi_14']} | ${r['price_usd']} (~₹{inr_price:,.0f}) | `{tags}` |"
            )
        lines.append("")

    engine_label = ", ".join(sorted(used_engines)) if used_engines else f"mode:{router.mode} (idle)"
    lines.append(
        f"---\n_Filtered Noise: **{hidden_count}** liquid US stocks scored below threshold | Summary Engine: `{engine_label}`_"
    )
    return "\n".join(lines)


def generate_html_dashboard(
    enriched_rows: list[dict],
    market_cfg: dict,
    fx_rate: float,
    bench_chg: float,
    total_scanned: int,
    engine_label: str,
) -> str:
    cap_inr = market_cfg.get("test_capital_inr", 3000)
    bench = market_cfg["benchmark"]
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M IST")
    rows_json = json.dumps(enriched_rows)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Stocks-Analyzer — US Triage Dashboard</title>
<style>
  :root {{
    --bg: #0b0f17; --card: #121826; --card2: #182032; --border: #263147;
    --text: #e6edf7; --muted: #8b9bb4; --accent: #38bdf8;
    --green: #22c55e; --red: #ef4444; --amber: #f59e0b;
  }}
  * {{ box-sizing: border-box; font-family: 'Segoe UI', system-ui, -apple-system, sans-serif; }}
  body {{ margin: 0; background: var(--bg); color: var(--text); padding: 20px; }}
  .container {{ max-width: 1400px; margin: 0 auto; }}
  .topbar {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    background: var(--card); border: 1px solid var(--border); border-radius: 12px;
    padding: 16px 20px; margin-bottom: 16px; gap: 12px;
  }}
  .title h1 {{ margin: 0; font-size: 20px; }}
  .title span {{ color: var(--muted); font-size: 13px; }}
  .stats {{ display: flex; gap: 12px; flex-wrap: wrap; }}
  .pill {{
    background: var(--card2); border: 1px solid var(--border); border-radius: 8px;
    padding: 8px 12px; font-size: 13px;
  }}
  .pill b {{ color: var(--accent); }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 16px; align-items: center; }}
  input[type="text"] {{
    background: var(--card); border: 1px solid var(--border); color: var(--text);
    padding: 9px 14px; border-radius: 8px; width: 260px; font-size: 14px;
  }}
  .btn {{
    background: var(--card); border: 1px solid var(--border); color: var(--text);
    padding: 8px 14px; border-radius: 8px; cursor: pointer; font-size: 13px; font-weight: 600;
  }}
  .btn.active, .btn:hover {{ border-color: var(--accent); color: var(--accent); }}
  #compare-panel {{
    display: none; background: var(--card); border: 1px solid var(--accent);
    border-radius: 12px; padding: 16px; margin-bottom: 18px;
  }}
  .compare-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 12px; margin-top: 10px;
  }}
  .compare-card {{
    background: var(--card2); border: 1px solid var(--border); border-radius: 10px; padding: 14px;
  }}
  .table-wrap {{
    background: var(--card); border: 1px solid var(--border); border-radius: 12px; overflow-x: auto;
  }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13.5px; }}
  th, td {{ padding: 11px 12px; text-align: left; border-bottom: 1px solid var(--border); }}
  th {{
    background: var(--card2); color: var(--muted); font-weight: 600; cursor: pointer;
    user-select: none; white-space: nowrap;
  }}
  th:hover {{ color: var(--text); }}
  tr:hover {{ background: rgba(56, 189, 248, 0.05); }}
  .badge {{
    display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11.5px; font-weight: 700;
  }}
  .P1 {{ background: rgba(239, 68, 68, 0.18); color: #fca5a5; border: 1px solid rgba(239,68,68,0.4); }}
  .P2 {{ background: rgba(245, 158, 11, 0.18); color: #fcd34d; border: 1px solid rgba(245,158,11,0.4); }}
  .P3 {{ background: rgba(148, 163, 184, 0.15); color: #cbd5e1; }}
  .pos {{ color: var(--green); font-weight: 600; }}
  .neg {{ color: var(--red); font-weight: 600; }}
  .tag {{
    display: inline-block; background: var(--card2); border: 1px solid var(--border);
    padding: 2px 6px; border-radius: 5px; font-size: 11px; margin: 1px 2px; color: #cbd5e1;
  }}
  .links a {{
    color: var(--accent); text-decoration: none; font-weight: 600; margin-right: 8px; font-size: 12px;
  }}
  .links a:hover {{ text-decoration: underline; }}
  .brief-box {{ font-size: 12.5px; color: var(--muted); max-width: 420px; line-height: 1.45; }}
</style>
</head>
<body>
<div class="container">
  <div class="topbar">
    <div class="title">
      <h1>Stocks-Analyzer — INDmoney US Triage</h1>
      <span>Generated: {now_str} • Engine: {engine_label}</span>
    </div>
    <div class="stats">
      <div class="pill">Benchmark ({bench}): <b class="{ 'pos' if bench_chg >= 0 else 'neg' }">{bench_chg:+.2f}%</b></div>
      <div class="pill">USD/INR: <b>₹{fx_rate:.2f}</b></div>
      <div class="pill">Sandbox Pool: <b>₹{cap_inr}</b></div>
      <div class="pill">Liquid Scanned: <b>{total_scanned}</b></div>
    </div>
  </div>

  <div class="controls">
    <input type="text" id="search" placeholder="Search ticker or trigger (e.g. EARN, 50DMA)..." oninput="render()" />
    <button class="btn active" onclick="setFilter('ALL', this)">All Ranked</button>
    <button class="btn" onclick="setFilter('P1', this)">🔥 P1 Only</button>
    <button class="btn" onclick="setFilter('P2', this)">👀 P2 Radar</button>
    <button class="btn" onclick="setFilter('NEW', this)">⚡ New Movers (Δ > 0)</button>
  </div>

  <div id="compare-panel">
    <div style="display:flex; justify-content:space-between; align-items:center;">
      <strong>Side-by-Side Comparison (<span id="cmp-count">0</span>/4 selected)</strong>
      <button class="btn" onclick="clearCompare()">Clear Selection</button>
    </div>
    <div class="compare-grid" id="compare-grid"></div>
  </div>

  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>Compare</th>
          <th onclick="sortBy('ticker')">Ticker ⇅</th>
          <th onclick="sortBy('tier')">Tier ⇅</th>
          <th onclick="sortBy('score')">Score ⇅</th>
          <th onclick="sortBy('delta')">Δ ⇅</th>
          <th onclick="sortBy('day_chg_pct')">Day % ⇅</th>
          <th onclick="sortBy('rel_vol')">RelVol ⇅</th>
          <th onclick="sortBy('rsi_14')">RSI ⇅</th>
          <th onclick="sortBy('inr_price')">Price (INR) ⇅</th>
          <th onclick="sortBy('frac_qty')">₹{cap_inr} Qty ⇅</th>
          <th>Triggers</th>
          <th>Catalyst & Brief</th>
          <th>Open</th>
        </tr>
      </thead>
      <tbody id="tbody"></tbody>
    </table>
  </div>
</div>

<script>
const DATA = {rows_json};
let currentFilter = 'ALL';
let sortKey = 'score';
let sortAsc = false;
let selected = new Set();

function setFilter(f, btn) {{
  currentFilter = f;
  document.querySelectorAll('.controls .btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  render();
}}

function sortBy(key) {{
  if (sortKey === key) sortAsc = !sortAsc;
  else {{ sortKey = key; sortAsc = false; }}
  render();
}}

function toggleCompare(ticker) {{
  if (selected.has(ticker)) selected.delete(ticker);
  else if (selected.size < 4) selected.add(ticker);
  renderCompare();
  render();
}}

function clearCompare() {{
  selected.clear();
  renderCompare();
  render();
}}

function renderCompare() {{
  const panel = document.getElementById('compare-panel');
  const grid = document.getElementById('compare-grid');
  document.getElementById('cmp-count').innerText = selected.size;
  if (selected.size === 0) {{ panel.style.display = 'none'; return; }}
  panel.style.display = 'block';
  const items = DATA.filter(d => selected.has(d.ticker));
  grid.innerHTML = items.map(d => `
    <div class="compare-card">
      <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
        <strong style="font-size:16px;">${{d.ticker}}</strong>
        <span class="badge ${{d.tier}}">${{d.tier}} • ${{d.score}}/100 (${{d.delta >= 0 ? '+' : ''}}${{d.delta}})</span>
      </div>
      <div style="font-size:13px; margin-bottom:6px;">
        Price: <b>$${{d.price_usd}}</b> (~₹${{Math.round(d.inr_price).toLocaleString()}}) • Qty: <code>${{d.frac_qty.toFixed(3)}}</code><br/>
        Day: <span class="${{d.day_chg_pct >= 0 ? 'pos' : 'neg'}}">${{d.day_chg_pct >= 0 ? '+' : ''}}${{d.day_chg_pct.toFixed(2)}}%</span> •
        RelVol: <b>${{d.rel_vol}}x</b> • RSI: <b>${{d.rsi_14}}</b>
      </div>
      <div style="margin-bottom:6px;">${{(d.reasons || []).map(t => `<span class="tag">${{t}}</span>`).join('')}}</div>
      <div style="font-size:12px; color:#cbd5e1;">${{d.summary_html}}</div>
    </div>
  `).join('');
}}

function render() {{
  const q = document.getElementById('search').value.trim().toUpperCase();
  let rows = DATA.filter(d => {{
    if (currentFilter === 'P1' && d.tier !== 'P1') return false;
    if (currentFilter === 'P2' && d.tier !== 'P2') return false;
    if (currentFilter === 'NEW' && d.delta <= 0) return false;
    if (q) {{
      const hay = (d.ticker + ' ' + (d.reasons || []).join(' ') + ' ' + (d.headline || '')).toUpperCase();
      if (!hay.includes(q)) return false;
    }}
    return true;
  }});

  rows.sort((a, b) => {{
    let va = a[sortKey], vb = b[sortKey];
    if (typeof va === 'string') return sortAsc ? va.localeCompare(vb) : vb.localeCompare(va);
    return sortAsc ? va - vb : vb - va;
  }});

  document.getElementById('tbody').innerHTML = rows.map(d => `
    <tr>
      <td><input type="checkbox" ${{selected.has(d.ticker) ? 'checked' : ''}} onchange="toggleCompare('${{d.ticker}}')" /></td>
      <td><strong>${{d.ticker}}</strong><div style="font-size:11px;color:var(--muted)">${{d.status_flag}}</div></td>
      <td><span class="badge ${{d.tier}}">${{d.tier}}</span></td>
      <td><strong>${{d.score}}</strong></td>
      <td class="${{d.delta > 0 ? 'pos' : ''}}">${{d.delta >= 0 ? '+' : ''}}${{d.delta}}</td>
      <td class="${{d.day_chg_pct >= 0 ? 'pos' : 'neg'}}">${{d.day_chg_pct >= 0 ? '+' : ''}}${{d.day_chg_pct.toFixed(2)}}%</td>
      <td>${{d.rel_vol}}x</td>
      <td>${{d.rsi_14}}</td>
      <td>$${{d.price_usd}}<br/><span style="color:var(--muted);font-size:11.5px;">~₹${{Math.round(d.inr_price).toLocaleString()}}</span></td>
      <td><code>${{d.frac_qty.toFixed(3)}}</code></td>
      <td>${{(d.reasons || []).map(t => `<span class="tag">${{t}}</span>`).join('') || '-'}}</td>
      <td class="brief-box">${{d.summary_html}}</td>
      <td class="links">
        <a href="${{d.indmoney_url}}" target="_blank">INDmoney ↗</a><br/>
        <a href="${{d.tv_url}}" target="_blank">Chart ↗</a>
      </td>
    </tr>
  `).join('');
}}

render();
</script>
</body>
</html>"""


def main(
    verbose: bool = False,
    no_open: bool = False,
    tech_only: bool = False,
    sync_catalog: bool = False,
    llm_mode: str = "free_first",
    forced_model: str | None = None,
    refresh_models: bool = False,
    list_models: bool = False,
):
    router = OmniLLMRouter(mode=llm_mode, forced_model=forced_model)
    if refresh_models:
        print("[*] Refreshing live model catalog from Gemini / OpenRouter / OpenAI / Claude / Ollama...")
        router.catalog = router._load_or_refresh_catalog(force_refresh=True)

    if list_models:
        print("\n=== API KEY STATUS (Isolated .env Only) ===")
        for env_name in ("GEMINI_API_KEY", "OPENROUTER_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
            status = "ACTIVE" if router.env.get(env_name) else "NOT SET"
            print(f"- {env_name:20s}: {status}")

        print("\n=== AUTO-DISCOVERED AVAILABLE MODELS ===")
        for group, models in router.catalog.items():
            if group == "updated_at":
                print(f"Last Synced: {models}")
            else:
                print(f"- {group:16s}: {models}")
        return

    if sync_catalog:
        print("[*] Syncing full public INDmoney US equity catalog...")
        cat = sync_indmoney_public_catalog(force=True)
        print(f"Synced {len(cat)} US equity symbols from INDmoney.")

    market_cfg = yaml.safe_load((CONFIG_DIR / "markets" / "us.yaml").read_text(encoding="utf-8"))
    weights_cfg = yaml.safe_load((CONFIG_DIR / "weights.yaml").read_text(encoding="utf-8"))

    uni_cfg = market_cfg.get("universe", {})
    scan_mode = "tech_focus" if tech_only else uni_cfg.get("scan_mode", "all_indmoney")
    max_size = int(uni_cfg.get("max_universe_size", 0))
    top_n_cat = int(uni_cfg.get("top_n_catalysts", 25))

    tickers = get_us_universe(mode=scan_mode, max_tickers=max_size)
    conn = init_db()

    bundle = download_bulk_ohlcv(tickers, market_cfg["benchmark"], market_cfg["fx_pair"])

    print("[2/4] Computing technical & relative-strength features (filtering illiquid stocks)...")
    feat = extract_features(bundle["history"], tickers, market_cfg["benchmark"])
    liquid_count = len(feat["stocks"])

    # Pass 1: Technical pre-rank across all liquid INDmoney stocks
    prelim = []
    for sym, f_data in feat["stocks"].items():
        tech_score, _, _ = score_stock(sym, f_data, {}, weights_cfg)
        prelim.append((tech_score, f_data["rel_strength_pct"], sym))
    prelim.sort(reverse=True)
    top_candidates = [sym for _, _, sym in prelim[:top_n_cat]]

    # Pass 2: Deep catalyst & fundamental fetch only for top technical movers
    meta = fetch_ticker_catalysts(top_candidates)

    print("[4/4] Scoring & ranking top INDmoney candidates...")
    top_feat = {"benchmark_chg": feat["benchmark_chg"], "stocks": {s: feat["stocks"][s] for s in top_candidates}}
    ranked = rank_all_stocks(conn, market_cfg["market"], top_feat, meta, weights_cfg, {})

    brief_md = generate_brief(ranked, market_cfg, bundle["fx_rate"], feat["benchmark_chg"], router, liquid_count)
    MD_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    MD_OUTPUT_PATH.write_text(brief_md, encoding="utf-8")

    cap_inr = market_cfg.get("test_capital_inr", 3000)
    used_engines = set()
    enriched_rows = []
    for r in ranked:
        inr_price = r["price_usd"] * bundle["fx_rate"]
        frac_qty = cap_inr / inr_price if inr_price > 0 else 0.0
        if r["tier"] in ("P1", "P2"):
            summary, engine = router.summarize_stock(r)
            used_engines.add(engine)
        else:
            summary = router._offline_summary(r)
        summary_html = summary.replace("  - **", "• <b>").replace(":**", ":</b>").replace("\n", "<br/>")
        enriched_rows.append({
            **r,
            "inr_price": round(inr_price, 2),
            "frac_qty": round(frac_qty, 3),
            "headline": r["headlines"][0] if r.get("headlines") else "",
            "summary_html": summary_html,
            "indmoney_url": indmoney_url(r["ticker"]),
            "tv_url": tradingview_url(r["ticker"]),
        })

    engine_label = ", ".join(sorted(used_engines)) if used_engines else "offline (deterministic-v1)"
    html_str = generate_html_dashboard(
        enriched_rows, market_cfg, bundle["fx_rate"], feat["benchmark_chg"], liquid_count, engine_label
    )
    HTML_OUTPUT_PATH.write_text(html_str, encoding="utf-8")

    print(f"\nDone! Saved Markdown brief -> {MD_OUTPUT_PATH}")
    print(f"Done! Saved interactive dashboard -> {HTML_OUTPUT_PATH}\n")

    if not no_open:
        webbrowser.open(HTML_OUTPUT_PATH.resolve().as_uri())

    if verbose:
        print(f"=== VERBOSE SCORE BREAKDOWN (TOP {len(ranked)} OF {liquid_count} LIQUID US STOCKS) ===")
        for r in ranked:
            print(
                f"[{r['tier']}] {r['ticker']:6s} | Score: {r['score']:3d} | "
                f"Day: {r['day_chg_pct']:+6.2f}% | RelVol: {r['rel_vol']:4.2f}x | "
                f"RSI: {r['rsi_14']:4.1f} | {','.join(r['reasons']) or 'NO_TRIGGERS'}"
            )


if __name__ == "__main__":
    main()