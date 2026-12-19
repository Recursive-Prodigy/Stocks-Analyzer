import base64
import json
import re
import requests

from paths import ENV_FILE
from llm_router import load_project_env

CORE_ETF_KEYWORDS = (
    "NIFTY", "SENSEX", "JUNIORBEES", "NIFTYBEES", "GOLDBEES", "SILVERBEES",
    "LIQUIDBEES", "MON100", "MAFANG", "UCITS", "IWDA", "VWRA", "CSPX", "EQQQ",
    "VOO", "SPY", "IVV", "VTI", "QQQ", "QQQM", "SGOV", "GLD", "GLDM", "IAU",
    "INDEX", "ETF", "BEES",
)

RECEIPT_SYSTEM_PROMPT = """
You are a financial broker screenshot parser for an Indian retail investor (INDmoney US/UCITS, Zerodha, Groww, NSE).
A screenshot may be EITHER:
- "ORDER": One or more Buy/Sell order cards/rows (Order Receipt or Orders History list showing Success / Executed / Pending orders).
- "HOLDINGS": A portfolio / holdings summary screen showing currently held stocks/ETFs with Total Quantity, Avg Buy Price, Invested Value, or Current Value.

Rules:
1. Return ONLY valid JSON with top-level keys:
   {"doc_type": "ORDER"|"HOLDINGS", "items": [ ... ]}
2. Each object inside "items" MUST have:
   {
     "ticker": str,          // Clean uppercase ticker without ".NS". If the screenshot only shows the company/fund name (common on Holdings screens), infer the exact NSE/US/UCITS symbol (e.g., "PNB Housing Finance"->"PNBHOUSING", "Varroc Engineering"->"VARROC", "Frequency Electronics"->"FEIM", "Aya Gold & Silver"->"AYA", "L&G Cyber Security UCITS"->"ISPY.L", "Invesco S&P MidCap 400"->"RWK").
     "company": str,         // Full company or ETF name
     "market": "US"|"IN",    // "IN" for INR / ₹ NSE/BSE assets; "US" for USD / $ US or .L UCITS assets
     "side": "BUY"|"SELL"|"HOLDING",
     "order_status": "EXECUTED"|"PENDING", // "EXECUTED" for Success/Filled/Completed; "PENDING" for Pending/Open/Queued
     "shares": float,        // For EXECUTED orders: fulfilled quantity. For PENDING orders like "Qty Filled 0/1": put target quantity (1) and set order_status="PENDING".
     "avg_price": float,     // Per-share Buy/Sell/Limit price or Holdings Avg price.
     "total_value": float,   // Total invested value or order value in native currency
     "charges": float,       // Brokerage/taxes if shown, else 0.0
     "currency": "USD"|"INR",
     "trade_date": str,      // "YYYY-MM-DD" (e.g. "07 Dec 26" -> "2026-12-07", "11 Dec 26" -> "2026-12-11"), else ""
     "notes": str
   }
3. Never confuse Current Market Value or LTP with Buy Price / Avg Price.
""".strip()


def infer_default_sleeve(ticker: str, company: str = "") -> str:
    """Automatically classifies broad index, gold, bond, and UCITS ETFs as CORE_LONG."""
    blob = f"{ticker} {company}".upper()
    if ticker.upper().endswith(".L") or any(k in blob for k in CORE_ETF_KEYWORDS):
        return "CORE_LONG"
    return "SHORT_TERM"


def _parse_json_blob(raw_text: str) -> dict:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text.strip(), flags=re.IGNORECASE)
    return json.loads(cleaned)


def parse_broker_screenshot(image_bytes: bytes, mime_type: str = "image/png") -> tuple[dict | None, str]:
    """
    Parses a broker Order Receipt, Orders History list, OR Holdings Portfolio screenshot
    using Gemini Vision (primary) or OpenAI Vision (fallback).
    Returns ({"doc_type": ..., "items": [...]}, engine_used_or_error).
    """
    env = load_project_env(ENV_FILE)
    gemini_key = env.get("GEMINI_API_KEY", "").strip()
    openai_key = env.get("OPENAI_API_KEY", "").strip()
    b64_img = base64.b64encode(image_bytes).decode("utf-8")

    # 1. Primary: Gemini Vision REST
    if gemini_key:
        for model_id in ("gemini-2.5-flash", "gemini-3-flash-preview", "gemini-2.5-flash-lite"):
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent?key={gemini_key}"
            payload = {
                "contents": [
                    {
                        "role": "user",
                        "parts": [
                            {"inlineData": {"mimeType": mime_type, "data": b64_img}},
                            {"text": RECEIPT_SYSTEM_PROMPT},
                        ],
                    }
                ],
                "generationConfig": {
                    "temperature": 0.1,
                    "responseMimeType": "application/json",
                },
            }
            try:
                resp = requests.post(url, json=payload, timeout=35)
                if resp.status_code == 200:
                    txt = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
                    parsed = _parse_json_blob(txt)
                    return _normalize_bundle(parsed), f"gemini:{model_id}"
            except Exception:
                continue

    # 2. Fallback: OpenAI Vision
    if openai_key:
        for model_id in ("gpt-4o-mini", "gpt-4o"):
            payload = {
                "model": model_id,
                "temperature": 0.1,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": RECEIPT_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Extract all order or holding rows from this screenshot."},
                            {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64_img}"}},
                        ],
                    },
                ],
            }
            try:
                resp = requests.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={"Authorization": f"Bearer {openai_key}", "Content-Type": "application/json"},
                    json=payload,
                    timeout=35,
                )
                if resp.status_code == 200:
                    txt = resp.json()["choices"][0]["message"]["content"]
                    parsed = _parse_json_blob(txt)
                    return _normalize_bundle(parsed), f"openai:{model_id}"
            except Exception:
                continue

    return None, "No working Vision API key found (add GEMINI_API_KEY or OPENAI_API_KEY in sidebar)."


def _normalize_item(raw: dict, default_side: str = "BUY") -> dict:
    mkt = str(raw.get("market", "US")).strip().upper()
    if mkt not in ("US", "IN"):
        mkt = "IN" if str(raw.get("currency", "")).upper() == "INR" else "US"

    tkr = str(raw.get("ticker", "")).strip().upper().replace(".NS", "")
    comp = str(raw.get("company") or tkr).strip()
    shares = max(0.0, float(raw.get("shares") or 0.0))
    tot_val = max(0.0, float(raw.get("total_value") or raw.get("order_value") or 0.0))
    avg_px = max(0.0, float(raw.get("avg_price") or 0.0))
    charges = max(0.0, float(raw.get("charges") or 0.0))

    if avg_px <= 0 and shares > 0 and tot_val > 0:
        avg_px = round(tot_val / shares, 4)
    elif tot_val <= 0 and shares > 0 and avg_px > 0:
        tot_val = round(avg_px * shares, 2)

    side_raw = str(raw.get("side") or default_side).strip().upper()
    if side_raw not in ("BUY", "SELL", "HOLDING"):
        side_raw = default_side

    status_raw = str(raw.get("order_status", "EXECUTED")).strip().upper()
    is_pending = status_raw in ("PENDING", "OPEN", "QUEUED", "UNFILLED")

    return {
        "ticker": tkr,
        "company": comp,
        "market": mkt,
        "side": side_raw,
        "order_status": "PENDING" if is_pending else "EXECUTED",
        "shares": round(shares, 6),
        "avg_price": round(avg_px, 4),
        "order_value": round(tot_val, 2),
        "charges": round(charges, 2),
        "currency": "INR" if mkt == "IN" else "USD",
        "trade_date": str(raw.get("trade_date") or "")[:10],
        "suggested_sleeve": infer_default_sleeve(tkr, comp),
        "notes": str(raw.get("notes") or "").strip(),
    }


def _normalize_bundle(raw: dict) -> dict:
    doc_type = str(raw.get("doc_type", "ORDER")).strip().upper()
    if doc_type not in ("ORDER", "HOLDINGS"):
        doc_type = "ORDER"

    raw_items = raw.get("items")
    if not isinstance(raw_items, list):
        raw_items = [raw]

    default_side = "HOLDING" if doc_type == "HOLDINGS" else "BUY"
    norm_items = [_normalize_item(x, default_side=default_side) for x in raw_items if x.get("ticker")]
    return {
        "doc_type": doc_type,
        "items": norm_items,
    }


def parse_order_screenshot(image_bytes: bytes, mime_type: str = "image/png") -> tuple[dict | None, str]:
    bundle, eng = parse_broker_screenshot(image_bytes, mime_type=mime_type)
    if not bundle or not bundle["items"]:
        return None, eng
    return bundle["items"][0], eng
