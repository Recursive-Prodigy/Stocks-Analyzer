import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable

import yfinance as yf

from llm_router import OmniLLMRouter

PROVIDER_LABELS = {
    "gemini": "Google Gemini",
    "claude": "Anthropic Claude",
    "openai": "OpenAI GPT",
    "groq": "Groq",
    "ollama": "Local Ollama",
}

PHASE_DESCRIPTIONS = {
    "phase2_screen": "Phase 2 (Pass 1 — Top 15 / 5Y History): Fast, token-efficient screening & initial ranking of the Top 15 quant picks enriched with 5-year history.",
    "phase3_debate": "Phase 3 (Pass 2 — Top 5 / 10Y History): Deeper cross-model debate and final ranking of the Top 5 finalists enriched with 10-year history.",
    "phase3_chair": "Phase 3 (Chair Synthesis): Produces the final committee verdict, risk flags, and capital deployment summary from the Top 5 debate.",
}

_MACRO_CACHE: dict[str, tuple[float, list[str]]] = {}


def fetch_macro_pulse(is_india: bool, ttl_sec: int = 900) -> list[str]:
    """Fetches top index & bellwether headlines so models detect macro shocks or sector contagion."""
    cache_key = "IN" if is_india else "US"
    now = time.time()
    if cache_key in _MACRO_CACHE:
        ts, cached_lines = _MACRO_CACHE[cache_key]
        if (now - ts) < ttl_sec:
            return cached_lines

    proxies = ["^NSEI", "RELIANCE.NS", "TCS.NS"] if is_india else ["^GSPC", "QQQ", "NVDA"]
    headlines: list[str] = []
    seen: set[str] = set()

    for sym in proxies:
        try:
            raw_news = yf.Ticker(sym).news or []
            for item in raw_news[:2]:
                content = item.get("content") if isinstance(item.get("content"), dict) else item
                title = str(content.get("title") or item.get("title") or "").strip()[:90]
                if title and title.lower() not in seen:
                    seen.add(title.lower())
                    headlines.append(f"[{sym}] {title}")
                if len(headlines) >= 4:
                    break
        except Exception:
            continue
        if len(headlines) >= 4:
            break

    _MACRO_CACHE[cache_key] = (now, headlines)
    return headlines


def _extract_json_block(raw_text: str) -> dict[str, Any]:
    """Safely extracts the first valid JSON object from an LLM response."""
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass

    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
    return {}


def _parse_model_spec(spec: str | None) -> tuple[str | None, str | None]:
    """Parses 'provider:model' or 'model' (preserving Ollama tags like 'qwen3:8b')."""
    if not spec or spec in ("auto", "auto (cascade)"):
        return None, None
    if ":" in spec:
        prov, mod = spec.split(":", 1)
        if prov.strip().lower() in PROVIDER_LABELS:
            return prov.strip().lower(), mod.strip()
    return None, spec.strip()


def _call_phase_model(
    router: OmniLLMRouter,
    provider: str,
    model_spec: str | None,
    prompt: str,
    max_tokens: int,
) -> tuple[str | None, str, str]:
    """
    Calls a provider with a single safe fallback within that provider and guards
    against spilling an OpenAI call past daily free pools onto paid credits.
    """
    parsed_prov, parsed_mod = _parse_model_spec(model_spec)
    target_prov = parsed_prov or provider
    pinned_mod = parsed_mod

    pmap = router.get_provider_models_map(mode=router.mode)
    avail = list(pmap.get(target_prov, []))

    chain: list[str] = []
    if pinned_mod and (not avail or pinned_mod in avail):
        chain.append(pinned_mod)

    safe_fb = router.pick_cost_safe_default([m for m in avail if m not in chain])
    if safe_fb and safe_fb not in chain:
        chain.append(safe_fb)

    if not chain and avail:
        chain.append(avail[0])

    if not chain:
        return None, f"{target_prov}:none", f"No active models for {target_prov} in mode '{router.mode}'."

    orig_max = router.max_tokens
    router.max_tokens = max_tokens
    last_err = ""
    try:
        for idx, mod in enumerate(chain):
            active_mod = mod
            if target_prov == "openai" and hasattr(router, "ledger"):
                from llm_router import classify_openai_free_bucket

                bkt = classify_openai_free_bucket(active_mod)
                est_tok = (len(prompt) // 4) + max_tokens
                u_utc = router.ledger.get_openai_utc_usage()

                if bkt == "250k" and (u_utc["250k_used"] + est_tok) > 245_000:
                    mini_fb = next((m for m in ("gpt-5.4-mini", "gpt-4.1-mini") if m in avail), None)
                    if mini_fb:
                        active_mod = mini_fb
                        bkt = classify_openai_free_bucket(active_mod)

                if bkt == "2500k" and (u_utc["2500k_used"] + est_tok) > 2_480_000:
                    return (
                        None,
                        "openai:daily_free_cap",
                        "OpenAI 2.5M daily free pool nearly full — skipped to protect $10 credit.",
                    )

            try:
                text = router._call_provider(target_prov, active_mod, prompt)
                note = ""
                if pinned_mod and active_mod != pinned_mod:
                    note = f"Safe single-step fallback on {target_prov}: `{pinned_mod}` → `{active_mod}`"
                return text, f"{target_prov}:{active_mod}", note
            except Exception as exc:
                last_err = str(exc)
                if any(code in last_err for code in ("401", "402", "403")):
                    break
                if idx < len(chain) - 1:
                    time.sleep(1.2 if "429" in last_err else 0.4)
        return None, f"{target_prov}:failed", f"{target_prov} failed ({last_err[:110]})"
    finally:
        router.max_tokens = orig_max


def build_common_candidate_packet(
    candidates: list[dict[str, Any]],
    capital_inr: float,
    effective_fx: float,
    is_india: bool,
    include_10y: bool = False,
) -> list[dict[str, Any]]:
    """Normalizes Python quant output into a token-compact packet with 5Y (and optional 10Y) metrics."""
    packet = []
    for row in candidates:
        sym = str(row.get("DisplayTicker") or row.get("ticker", "")).replace(".NS", "")
        raw_hl = (row.get("headlines") or [])[:2]
        compact_hl = [str(h).strip()[:85] for h in raw_hl if str(h).strip()]
        item: dict[str, Any] = {
            "ticker": sym,
            "name": str(row.get("Company", sym))[:32],
            "q_score": int(row.get("score", 0)),
            "price": round(float(row.get("price_usd", 0.0)), 2),
            "curr": "INR" if (is_india or str(row.get("ticker", "")).endswith(".NS")) else "USD",
            "day_pct": round(float(row.get("day_chg_pct", 0.0)), 2),
            "rvol": round(float(row.get("rel_vol", 1.0)), 2),
            "rsi": round(float(row.get("rsi_14", 50.0)), 1),
            "atr_pct": round(float(row.get("atr_pct", 2.5)), 2),
            "be_pct": round(float(row.get("Breakeven %", 0.24)), 2),
            "fit": row.get("Horizon Fit") or row.get("Bundle Type") or "Balanced",
            "ret_5y": row.get("ret_5y_pct"),
            "dd_5y": row.get("dd_5y_pct"),
            "track_5y": row.get("structural_5y", "N/A"),
            "sig": str(row.get("Triggers", ""))[:90],
            "news": compact_hl,
        }
        if include_10y:
            item["ret_10y"] = row.get("ret_10y_pct")
            item["cagr_10y"] = row.get("cagr_10y_pct")
            item["dd_10y"] = row.get("dd_10y_pct")
            item["track_10y"] = row.get("structural_10y", "N/A")
        packet.append(item)
    return packet


def _run_phase2_pass1_provider(
    router: OmniLLMRouter,
    provider: str,
    model_spec: str | None,
    packet_15: list[dict[str, Any]],
    context_header: str,
) -> dict[str, Any]:
    """Phase 2 (Pass 1): Screens & ranks up to 15 stocks with 5Y history in one token-bounded call."""
    tickers_allowed = [c["ticker"] for c in packet_15]
    compact_json = json.dumps(packet_15, separators=(",", ":"))
    prompt = (
        f"{context_header}\n\n"
        f"Role: {PHASE_DESCRIPTIONS['phase2_screen']}\n"
        f"Seat: **{PROVIDER_LABELS.get(provider, provider)}**\n"
        f"Rank ALL {len(tickers_allowed)} stocks from #1 (strongest net risk-adjusted setup) to #{len(tickers_allowed)} (weakest).\n"
        f"Penalize 5Y crash/drawdown traps (`dd_5y`), SPAC NAV pins (~$10 with flat ATR), governance/SEC shocks, and excessive breakeven drag (`be_pct`).\n\n"
        f"Top 15 Candidates (with 5Y history):\n{compact_json}\n\n"
        f"Return ONLY valid JSON:\n"
        f'{{"ranked_tickers":["T1","T2"],"top_picks":[{{"ticker":"T1","conviction":86,"crowd_regime":"Validated Catalyst | Panic Overreaction | Technical Trend | Structural Risk","thesis":"1-2 crisp sentences","risk_flag":"key risk"}}],"methodology":"1 sentence"}}'
    )

    raw, model_used, fb_note = _call_phase_model(
        router=router,
        provider=provider,
        model_spec=model_spec,
        prompt=prompt,
        max_tokens=950,
    )
    if raw is None:
        return {
            "provider": provider,
            "label": PROVIDER_LABELS.get(provider, provider),
            "ok": False,
            "error": fb_note,
        }

    parsed = _extract_json_block(raw)
    valid_set = set(tickers_allowed)
    raw_ranked = parsed.get("ranked_tickers") if isinstance(parsed.get("ranked_tickers"), list) else []
    ordered = [str(t).strip().upper() for t in raw_ranked if str(t).strip().upper() in valid_set]
    for t in tickers_allowed:
        if t not in ordered:
            ordered.append(t)

    picks_map: dict[str, dict[str, Any]] = {}
    for p in (parsed.get("top_picks") or [])[:5]:
        if isinstance(p, dict):
            tk = str(p.get("ticker", "")).strip().upper()
            if tk in valid_set:
                picks_map[tk] = {**p, "ticker": tk}

    meth = str(parsed.get("methodology") or "").strip()
    if not meth and not parsed:
        meth = raw.strip()[:180]

    return {
        "provider": provider,
        "label": PROVIDER_LABELS.get(provider, provider),
        "ok": True,
        "model_used": model_used,
        "fallback_note": fb_note,
        "pass1_ranked_tickers": ordered,
        "top_picks": [picks_map[t] for t in ordered if t in picks_map][:5],
        "methodology": meth,
    }


def _run_phase3_pass2_debate_provider(
    router: OmniLLMRouter,
    provider: str,
    model_spec: str | None,
    top5_packet: list[dict[str, Any]],
    pass1_results: list[dict[str, Any]],
    context_header: str,
) -> dict[str, Any]:
    """Phase 3 (Pass 2): Cross-examines peers on the Top 5 finalists (with 10Y history) and outputs final Top 5 rank."""
    top5_tickers = [c["ticker"] for c in top5_packet]
    top5_set = set(top5_tickers)
    own_res = next((r for r in pass1_results if r["provider"] == provider), {})
    own_p1_top5 = [t for t in own_res.get("pass1_ranked_tickers", []) if t in top5_set]
    for t in top5_tickers:
        if t not in own_p1_top5:
            own_p1_top5.append(t)

    peer_views = []
    for r in pass1_results:
        if r["provider"] == provider:
            continue
        peer_top5 = [t for t in r.get("pass1_ranked_tickers", []) if t in top5_set]
        peer_views.append({
            "seat": r["label"],
            "pass1_top5": peer_top5,
            "picks": [
                p for p in r.get("top_picks", [])
                if isinstance(p, dict) and str(p.get("ticker", "")).strip().upper() in top5_set
            ][:3],
        })

    prompt = (
        f"{context_header}\n\n"
        f"Role: {PHASE_DESCRIPTIONS['phase3_debate']}\n"
        f"Seat: **{PROVIDER_LABELS.get(provider, provider)}**\n"
        f"Your Pass 1 order on these Top 5: {json.dumps(own_p1_top5)}\n"
        f"Peer Pass 1 views:\n{json.dumps(peer_views, separators=(',', ':'))}\n\n"
        f"Top 5 Finalists (enriched with 5Y & 10Y history):\n{json.dumps(top5_packet, separators=(',', ':'))}\n\n"
        f"Re-rank these exact {len(top5_tickers)} stocks from #1 to #{len(top5_tickers)} using 10Y history (`ret_10y`, `cagr_10y`, `dd_10y`), 5Y durability, catalysts, and peer critiques.\n"
        f"Return ONLY valid JSON:\n"
        f'{{"final_top5_tickers":["T1","T2"],"peer_critique":"2 crisp sentences on peer agreement/disagreement & 10Y durability","top_picks":[{{"ticker":"T1","conviction":90,"crowd_regime":"Validated Catalyst | Panic Overreaction | Technical Trend | Structural Risk","thesis":"final rationale","risk_flag":"primary risk"}}]}}'
    )

    raw, model_used, fb_note = _call_phase_model(
        router=router,
        provider=provider,
        model_spec=model_spec,
        prompt=prompt,
        max_tokens=900,
    )
    if raw is None:
        return {
            **own_res,
            "pass2_ok": False,
            "ranked_tickers": own_p1_top5,
            "peer_critique": f"Kept Pass 1 Top-5 order ({fb_note}).",
        }

    parsed = _extract_json_block(raw)
    raw_final = parsed.get("final_top5_tickers") if isinstance(parsed.get("final_top5_tickers"), list) else []
    final_ordered = [
        str(t).strip().upper() for t in raw_final if str(t).strip().upper() in top5_set
    ]
    for t in own_p1_top5:
        if t not in final_ordered:
            final_ordered.append(t)

    critique = str(parsed.get("peer_critique") or "").strip()
    if not critique and not parsed:
        critique = raw.strip()[:240]

    clean_picks: list[dict[str, Any]] = []
    for p in (parsed.get("top_picks") or [])[:5]:
        if isinstance(p, dict):
            tk = str(p.get("ticker", "")).strip().upper()
            if tk in top5_set:
                clean_picks.append({**p, "ticker": tk})

    merged_note = " | ".join([x for x in (own_res.get("fallback_note", ""), fb_note) if x])
    return {
        "provider": provider,
        "label": PROVIDER_LABELS.get(provider, provider),
        "ok": True,
        "pass2_ok": True,
        "model_used": model_used,
        "fallback_note": merged_note,
        "initial_ranked_tickers": own_p1_top5,
        "ranked_tickers": final_ordered,
        "peer_critique": critique,
        "top_picks": clean_picks or own_res.get("top_picks", [])[:5],
    }


def run_multipass_consensus(
    router: OmniLLMRouter,
    enabled_providers: list[str],
    pinned_models: dict[str, str],
    candidates: list[dict[str, Any]],
    market_label: str,
    capital_inr: float,
    effective_fx: float,
    is_india: bool,
    roi_guidance: str = "",
    phase_models: dict[str, str] | None = None,
    enrich_10y_fn: Callable[[list[str]], dict[str, dict]] | None = None,
) -> dict[str, Any]:
    """
    Executes the staged multi-phase pipeline:
    Phase 1 (Python 1Y already ranked/passed top 15)
    -> Phase 2 (AI Pass 1 on Top 15 with 5Y history)
    -> Phase 3 (Python 10Y history on Top 5 finalists + AI Pass 2 debate + final ranking & Chair summary).
    """
    phase_cfg = phase_models or {}
    packet_15 = build_common_candidate_packet(
        candidates[:15], capital_inr, effective_fx, is_india, include_10y=False
    )

    if not packet_15:
        return {"ok": False, "error": "No candidates available for multi-model evaluation."}

    macro_lines = fetch_macro_pulse(is_india=is_india)
    macro_block = (
        "\nBroader Market & Bellwether Pulse:\n" + "\n".join(f"- {line}" for line in macro_lines)
        if macro_lines
        else ""
    )
    roi_block = f"\nCross-Market ROI Optimizer Guidance:\n{roi_guidance}" if roi_guidance else ""

    context_header = (
        f"Market: {market_label} | Total Capital: ₹{capital_inr:,.0f} INR "
        f"({'NSE India' if is_india else f'Effective USD/INR ₹{effective_fx:.2f}'})"
        f"{roi_block}"
        f"{macro_block}"
    )

    # --- PHASE 2 (PASS 1): Top 15 Screen with 5Y History ---
    pass1_results: list[dict[str, Any]] = []
    pass1_errors: list[dict[str, Any]] = []
    p1_override = phase_cfg.get("phase2_screen")

    with ThreadPoolExecutor(max_workers=max(1, len(enabled_providers))) as pool:
        futures = {
            pool.submit(
                _run_phase2_pass1_provider,
                router,
                prov,
                p1_override if (p1_override and p1_override != "auto (cascade)") else pinned_models.get(prov),
                packet_15,
                context_header,
            ): prov
            for prov in enabled_providers
        }
        for fut in as_completed(futures):
            res = fut.result()
            if res.get("ok"):
                pass1_results.append(res)
            else:
                pass1_errors.append(res)

    pass1_results.sort(key=lambda r: enabled_providers.index(r["provider"]))

    if not pass1_results:
        return {
            "ok": False,
            "error": "All selected API providers failed in Phase 2 (Pass 1).",
            "errors": pass1_errors,
        }

    # Pick Top 5 stocks from Phase 2 Borda order for Phase 3 (10Y history + Pass 2 debate)
    n15 = len(packet_15)
    p1_borda: list[tuple[float, int, str]] = []
    for c in packet_15:
        sym = c["ticker"]
        avg_p1 = sum(
            (r["pass1_ranked_tickers"].index(sym) + 1) if sym in r["pass1_ranked_tickers"] else n15
            for r in pass1_results
        ) / len(pass1_results)
        p1_borda.append((avg_p1, -c["q_score"], sym))
    p1_borda.sort()
    top5_tickers = [sym for _, _, sym in p1_borda[: min(5, len(p1_borda))]]
    top5_set = set(top5_tickers)

    # --- PHASE 3 STEP A: Pull / Attach 10-Year History on Top 5 Only ---
    hist_10y_by_sym: dict[str, dict] = {}
    if enrich_10y_fn is not None:
        raw_sym_lookup = {
            str(r.get("DisplayTicker") or r.get("ticker", "")).replace(".NS", ""): str(r.get("ticker", ""))
            for r in candidates
        }
        raw_top5 = [raw_sym_lookup[s] for s in top5_tickers if raw_sym_lookup.get(s)]
        pulled = enrich_10y_fn(raw_top5)
        for raw_s, m_dict in pulled.items():
            hist_10y_by_sym[raw_s.replace(".NS", "")] = m_dict

    top5_candidates_enriched = []
    for r in candidates:
        disp = str(r.get("DisplayTicker") or r.get("ticker", "")).replace(".NS", "")
        if disp in top5_set:
            copy_r = dict(r)
            if disp in hist_10y_by_sym:
                copy_r.update(hist_10y_by_sym[disp])
            top5_candidates_enriched.append(copy_r)

    top5_packet = build_common_candidate_packet(
        top5_candidates_enriched, capital_inr, effective_fx, is_india, include_10y=True
    )

    # --- PHASE 3 STEP B: Pass 2 Cross-Examination & Final Ranking on Top 5 ---
    final_agent_results: list[dict[str, Any]] = []
    p2_override = phase_cfg.get("phase3_debate")

    if len(pass1_results) >= 2:
        time.sleep(1.0)
        with ThreadPoolExecutor(max_workers=len(pass1_results)) as pool:
            futures = {
                pool.submit(
                    _run_phase3_pass2_debate_provider,
                    router,
                    r["provider"],
                    p2_override if (p2_override and p2_override != "auto (cascade)") else pinned_models.get(r["provider"]),
                    top5_packet,
                    pass1_results,
                    context_header,
                ): r["provider"]
                for r in pass1_results
            }
            for fut in as_completed(futures):
                final_agent_results.append(fut.result())
        final_agent_results.sort(key=lambda r: enabled_providers.index(r["provider"]))
    else:
        only = pass1_results[0]
        ordered_5 = [t for t in only["pass1_ranked_tickers"] if t in top5_set]
        final_agent_results.append({
            **only,
            "pass2_ok": False,
            "initial_ranked_tickers": ordered_5,
            "ranked_tickers": ordered_5,
            "peer_critique": "Single active API seat — add another API seat in Multi-Model & Phase Settings for peer debate.",
        })

    # --- FINAL RANKING (Top 5 Finalists Ranked by Pass 2 Consensus, Followed by Remaining Top 15) ---
    n5 = max(1, len(top5_tickers))
    n_agents = len(final_agent_results)
    pkt_by_ticker = {c["ticker"]: c for c in packet_15}
    top5_pkt_map = {c["ticker"]: c for c in top5_packet}

    consensus_rows = []
    for sym in top5_tickers:
        base_info = pkt_by_ticker[sym]
        t10_info = top5_pkt_map.get(sym, {})
        ranks = []
        top3_votes = 0
        theses = []
        risks = []
        regimes = []

        for ag in final_agent_results:
            r5 = [t for t in ag.get("ranked_tickers", []) if t in top5_set]
            pos = (r5.index(sym) + 1) if sym in r5 else n5
            ranks.append(pos)
            if pos <= 3:
                top3_votes += 1

            pick_map = {
                str(p.get("ticker", "")).strip().upper(): p
                for p in ag.get("top_picks", [])
                if isinstance(p, dict)
            }
            if sym in pick_map:
                p_obj = pick_map[sym]
                if p_obj.get("crowd_regime"):
                    regimes.append(str(p_obj["crowd_regime"]))
                if p_obj.get("thesis"):
                    theses.append(f"[{ag['label']}] {p_obj['thesis']}")
                if p_obj.get("risk_flag"):
                    risks.append(f"[{ag['label']}] {p_obj['risk_flag']}")

        avg_rank = sum(ranks) / n_agents
        borda_pct = ((n5 - avg_rank) / max(1, n5 - 1)) * 100.0 if n5 > 1 else 100.0
        consensus_score = round((0.75 * borda_pct) + (0.25 * base_info["q_score"]), 1)

        if n_agents == 1:
            agreement_tag = f"1/1 ({final_agent_results[0]['label']})"
        elif top3_votes == n_agents:
            agreement_tag = f"🔥 {top3_votes}/{n_agents} Unanimous Top-3"
        elif top3_votes >= (n_agents / 2):
            agreement_tag = f"✅ {top3_votes}/{n_agents} Majority Top-3"
        elif top3_votes >= 1:
            agreement_tag = f"⚖️ {top3_votes}/{n_agents} Split Vote"
        else:
            agreement_tag = f"0/{n_agents} Top-3"

        t10_note = f" • 10Y: {t10_info.get('track_10y')}" if t10_info.get("track_10y") else ""
        consensus_rows.append({
            "Consensus Rank": 0,
            "ticker": sym,
            "Name": base_info["name"],
            "Agreement": agreement_tag,
            "Crowd Regime": regimes[0] if regimes else "Technical Trend",
            "Consensus Score": consensus_score,
            "Avg LLM Rank": round(avg_rank, 2),
            "Quant Score": base_info["q_score"],
            "Consensus Thesis": (theses[0] if theses else base_info["sig"]) + t10_note,
            "Key Risk Flag": risks[0] if risks else f"ATR {base_info['atr_pct']}% • Breakeven +{base_info['be_pct']}%",
        })

    consensus_rows.sort(key=lambda x: (-x["Consensus Score"], x["Avg LLM Rank"], -x["Quant Score"]))
    for idx, r in enumerate(consensus_rows, start=1):
        r["Consensus Rank"] = idx

    # Append ranks #6..#15 from Phase 1 quant order so the full 15-stock pool remains inspectable
    next_rk = len(consensus_rows) + 1
    for c in packet_15:
        sym = c["ticker"]
        if sym not in top5_set:
            consensus_rows.append({
                "Consensus Rank": next_rk,
                "ticker": sym,
                "Name": c["name"],
                "Agreement": "Screened (Top-15 Pool)",
                "Crowd Regime": "Screened",
                "Consensus Score": round(float(c["q_score"]) * 0.7, 1),
                "Avg LLM Rank": None,
                "Quant Score": c["q_score"],
                "Consensus Thesis": c["sig"] or f"{c['fit']} • 5Y: {c['track_5y']}",
                "Key Risk Flag": f"ATR {c['atr_pct']}% • Breakeven +{c['be_pct']}%",
            })
            next_rk += 1

    chair_spec = phase_cfg.get("phase3_chair")
    c_prov, c_mod = _parse_model_spec(chair_spec)
    chair_prov = c_prov or final_agent_results[0]["provider"]
    chair_model = f"{chair_prov}:{c_mod}" if c_mod else pinned_models.get(chair_prov)

    synth_prompt = (
        f"{context_header}\n\n"
        f"Role: {PHASE_DESCRIPTIONS['phase3_chair']}\n"
        f"Final Ranked Top 5 (with 10Y audit):\n{json.dumps(consensus_rows[:5], separators=(',', ':'))}\n\n"
        f"Top 5 Peer Critiques:\n"
        + "\n".join(f"- {a['label']} ({a['model_used']}): {a['peer_critique']}" for a in final_agent_results)
        + "\n\nWrite a crisp 4-bullet executive verdict covering:\n"
        "1. Final #1 vs #2 ranking rationale (incorporating 5Y & 10Y history).\n"
        "2. Key catalyst or macro/headline risk on the Top 5.\n"
        "3. Main disagreement or risk warning from peer debate.\n"
        "4. Practical INR capital allocation across the Top 5."
    )
    chair_summary, chair_used, _ = _call_phase_model(
        router=router,
        provider=chair_prov,
        model_spec=chair_model,
        prompt=synth_prompt,
        max_tokens=1300,
    )

    return {
        "ok": True,
        "consensus_rows": consensus_rows,
        "agent_results": final_agent_results,
        "errors": pass1_errors,
        "chair_summary": chair_summary or "",
        "chair_engine": chair_used,
        "macro_headlines": macro_lines,
        "top5_tickers": top5_tickers,
    }
