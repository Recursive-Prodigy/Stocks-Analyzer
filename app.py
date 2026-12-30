import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import yfinance as yf
import yaml

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if (ROOT / "src").exists() and str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from paths import CONFIG_DIR, DATA_DIR, ENV_FILE
from ingest_us import (
    init_db,
    download_bulk_ohlcv,
    fetch_usd_normalized_quotes,
    fetch_ticker_catalysts,
    add_to_watchlist,
    get_watchlist,
    promote_to_invested,
    snooze_watchlist_review,
    close_watchlist_position,
    remove_from_watchlist,
    get_fifo_ltcg_breakdown,
    get_position_lots,
    undo_last_lot,
    edit_watchlist_position,
    reconcile_position_from_snapshot,
    reconcile_order_by_date,
    drain_supabase_inbox,
)
from universe_us import (
    get_us_universe,
    get_us_name_map,
    sync_nasdaq_all_catalog,
    sync_all_us_exchanges,
    sync_indmoney_public_catalog,
    sync_us_etf_catalog,
)
from universe_in import (
    get_in_universe,
    get_in_name_map,
    get_in_etf_universe,
    get_in_etf_name_map,
    sync_nse_public_catalog,
    sync_nse_etf_catalog,
)
from features import extract_features
from scorer import score_stock, rank_all_stocks
from llm_router import OmniLLMRouter, VOICE_CACHE_PATH, load_project_env
from consensus_engine import PROVIDER_LABELS, run_multipass_consensus
from monitor_check import (
    run_portfolio_monitor,
    install_windows_reminders,
    remove_windows_reminders,
    install_telegram_bridge_task,
    remove_telegram_bridge_task,
)
from receipt_vision import parse_broker_screenshot, infer_default_sleeve
from webhooks import notify_all_channels


UI_PREFS_PATH = DATA_DIR / "ui_prefs.json"

PROVIDER_CHAIN = [
    ("1. Gemini API Key", "GEMINI_API_KEY"),
    ("2. Anthropic (Claude) Key", "ANTHROPIC_API_KEY"),
    ("3. OpenAI (GPT) Key", "OPENAI_API_KEY"),
    ("4. Groq API Key", "GROQ_API_KEY"),
    ("5. Local LLM URL (Future / Ollama)", "OLLAMA_BASE_URL"),
    ("6. Telegram Bot Token (Phone Alerts & Remote)", "TELEGRAM_BOT_TOKEN"),
    ("7. Telegram Chat ID", "TELEGRAM_CHAT_ID"),
    ("8. Discord Webhook URL", "DISCORD_WEBHOOK_URL"),
    ("9. Supabase URL (Ephemeral Offline Inbox)", "SUPABASE_URL"),
    ("10. Supabase Service Role Key", "SUPABASE_SERVICE_ROLE_KEY"),
]


def _safe_float(val, default: float = 0.0) -> float:
    if val is None or pd.isna(val):
        return default
    try:
        return float(val)
    except Exception:
        return default


def _safe_str(val, default: str = "") -> str:
    if val is None or pd.isna(val):
        return default
    s = str(val).strip()
    return s if s else default


@st.cache_data(ttl=900, show_spinner=False)
def get_quick_watchlist_quotes(tickers: tuple[str, ...]) -> tuple[dict[str, float], float]:
    """Currency-normalized quote + USD/INR fetch for the Watchlist tab when skipping full scan."""
    return fetch_usd_normalized_quotes(list(tickers))


def _ltcg_status(added_date_str: str, is_india: bool, sleeve_raw: str) -> str:
    """Computes days held and remaining days to NSE (12m / 365d) or US/UCITS (24m / 730d) LTCG window."""
    if not added_date_str:
        return "—"
    try:
        held_days = max(0, (datetime.now().date() - datetime.fromisoformat(added_date_str[:10]).date()).days)
    except Exception:
        return "—"

    target_days = 365 if is_india else 730
    label_win = "12m NSE" if is_india else "24m US/UCITS"
    rem = target_days - held_days
    if rem <= 0:
        return f"✅ LTCG Unlocked ({held_days}d)"
    if sleeve_raw == "CORE_LONG" and rem <= 45:
        return f"⏳ {rem}d to {label_win} LTCG!"
    return f"{held_days}d / {target_days}d ({rem}d left)"


def _load_ui_prefs() -> dict:
    if UI_PREFS_PATH.exists():
        try:
            return json.loads(UI_PREFS_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def _save_ui_prefs(prefs: dict) -> None:
    try:
        UI_PREFS_PATH.parent.mkdir(parents=True, exist_ok=True)
        UI_PREFS_PATH.write_text(json.dumps(prefs, indent=2), encoding="utf-8")
    except Exception:
        pass


def _save_env_keys(updates: dict[str, str]) -> None:
    """Persist updated API keys directly to ENV_FILE beside the app/exe."""
    env_path = Path(ENV_FILE)
    existing = load_project_env(env_path)

    for k, v in updates.items():
        clean_v = v.strip()
        if clean_v:
            existing[k] = clean_v
        else:
            existing.pop(k, None)

    env_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{k}={v}" for k, v in existing.items()]
    env_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _render_tts_button(text: str, key_suffix: str) -> None:
    """Zero-quota browser Web Speech TTS button to read any AI response aloud."""
    clean_speech = re.sub(r"[`*#_>\[\]()]", " ", text)
    clean_speech = re.sub(r"\s+", " ", clean_speech).strip()[:2500]
    js_payload = json.dumps(clean_speech)
    components.html(
        f"""
        <div style="display:flex;gap:8px;align-items:center;margin:0;padding:0;">
          <button onclick='
            window.speechSynthesis.cancel();
            const u = new SpeechSynthesisUtterance({js_payload});
            u.rate = 1.05;
            window.speechSynthesis.speak(u);
          ' style="background:#1f2937;color:#e5e7eb;border:1px solid #374151;border-radius:6px;padding:3px 10px;font-size:12px;cursor:pointer;">
            🔊 Read Aloud
          </button>
          <button onclick='window.speechSynthesis.cancel();'
            style="background:#1f2937;color:#9ca3af;border:1px solid #374151;border-radius:6px;padding:3px 8px;font-size:12px;cursor:pointer;">
            ⏹ Stop
          </button>
        </div>
        """,
        height=32,
    )


def _render_live_yap_widget(
    api_key: str,
    live_model: str,
    voice_name: str,
    voice_label: str,
    system_context: str,
) -> None:
    """Self-contained bidirectional WebSocket audio client for Gemini Live (BidiGenerateContent)."""
    if not api_key:
        st.warning("Add your **Gemini API Key** in **API Keys, Webhooks & Fallback Chain** in the sidebar to use Live Yap Mode.")
        return

    cfg_json = json.dumps({
        "apiKey": api_key,
        "model": f"models/{live_model}",
        "voiceName": voice_name,
        "systemInstruction": system_context,
    })

    components.html(
        f"""
        <div style="background:#0e1117;border:1px solid #262730;border-radius:12px;padding:16px;color:#fafafa;font-family:system-ui,sans-serif;">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;flex-wrap:wrap;gap:6px;">
            <div>
              <span style="font-weight:700;font-size:15px;">🎙️ Gemini Live Yap Session</span>
              <span style="margin-left:8px;font-size:12px;color:#9ca3af;">({live_model} • Voice: {voice_label})</span>
            </div>
            <div style="display:flex;gap:8px;align-items:center;">
              <span id="micMeter" style="font-size:12px;color:#9ca3af;">Mic: 0%</span>
              <span id="audioMeter" style="font-size:12px;color:#9ca3af;">Out pkts: 0</span>
              <span id="statusBadge" style="background:#1f2937;color:#9ca3af;padding:4px 10px;border-radius:999px;font-size:12px;">
                Disconnected
              </span>
            </div>
          </div>

          <div style="display:flex;gap:10px;margin-bottom:10px;flex-wrap:wrap;">
            <button id="btnStart" onclick="startLive()"
              style="background:#00d4aa;color:#052e2b;font-weight:700;border:none;border-radius:8px;padding:8px 16px;cursor:pointer;">
              ▶ Start Live Voice
            </button>
            <button id="btnStop" onclick="stopLive()" disabled
              style="background:#ef4444;color:#fff;font-weight:600;border:none;border-radius:8px;padding:8px 16px;cursor:pointer;opacity:0.5;">
              ⏹ End Session
            </button>
            <input id="liveTextIn" type="text" placeholder="Type a quick question in Live session..."
              onkeydown="if(event.key==='Enter') sendLiveText();"
              style="flex:1;min-width:180px;background:#161b22;color:#f3f4f6;border:1px solid #30363d;border-radius:8px;padding:6px 10px;font-size:13px;" />
            <button onclick="sendLiveText()"
              style="background:#2563eb;color:#fff;font-weight:600;border:none;border-radius:8px;padding:6px 12px;cursor:pointer;font-size:13px;">
              Send
            </button>
          </div>

          <div id="liveLog" style="background:#161b22;border:1px solid #30363d;border-radius:8px;padding:10px;height:190px;overflow-y:auto;font-size:13px;line-height:1.45;color:#d1d5db;">
            Click <b>Start Live Voice</b>, watch <b>Mic: %</b> move as you talk, and pause ~1s after speaking for an instant voice reply.
          </div>
        </div>

        <script>
          const CFG = {cfg_json};
          let ws = null;
          let micCtx = null;
          let playCtx = null;
          let mediaStream = null;
          let processor = null;
          let setupDone = false;
          let nextPlayTime = 0;
          let aiTranscriptBuf = "";
          let userTranscriptBuf = "";
          let audioPkts = 0;

          let wasSpeaking = false;
          let lastSpeechMs = 0;

          function logMsg(msg) {{
            const box = document.getElementById("liveLog");
            box.innerHTML += "<div style='margin-bottom:4px;'>" + msg + "</div>";
            box.scrollTop = box.scrollHeight;
          }}

          function setStatus(txt, bg, fg) {{
            const b = document.getElementById("statusBadge");
            b.textContent = txt;
            b.style.background = bg;
            b.style.color = fg;
          }}

          function downsampleTo16kPCMBase64(float32Arr, inSampleRate) {{
            const targetRate = 16000;
            const ratio = inSampleRate / targetRate;
            const outLen = Math.floor(float32Arr.length / ratio);
            const buf = new ArrayBuffer(outLen * 2);
            const view = new DataView(buf);
            for (let i = 0; i < outLen; i++) {{
              const idx = Math.min(float32Arr.length - 1, Math.floor(i * ratio));
              let s = Math.max(-1, Math.min(1, float32Arr[idx]));
              view.setInt16(i * 2, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
            }}
            let binary = "";
            const bytes = new Uint8Array(buf);
            for (let i = 0; i < bytes.byteLength; i++) binary += String.fromCharCode(bytes[i]);
            return btoa(binary);
          }}

          async function playPCM24k(base64Data) {{
            if (!playCtx) return;
            if (playCtx.state === "suspended") await playCtx.resume();
            const bin = atob(base64Data);
            const len = Math.floor(bin.length / 2);
            if (len === 0) return;

            audioPkts += 1;
            document.getElementById("audioMeter").textContent = "Out pkts: " + audioPkts;

            const floatArr = new Float32Array(len);
            for (let i = 0; i < len; i++) {{
              const lo = bin.charCodeAt(i * 2);
              const hi = bin.charCodeAt(i * 2 + 1);
              let val = (hi << 8) | lo;
              if (val >= 0x8000) val -= 0x10000;
              floatArr[i] = val / 32768.0;
            }}
            const audioBuf = playCtx.createBuffer(1, len, 24000);
            audioBuf.getChannelData(0).set(floatArr);
            const src = playCtx.createBufferSource();
            src.buffer = audioBuf;
            src.connect(playCtx.destination);
            const now = playCtx.currentTime;
            if (nextPlayTime < now) nextPlayTime = now + 0.03;
            src.start(nextPlayTime);
            nextPlayTime += audioBuf.duration;
          }}

          function sendLiveText() {{
            const inp = document.getElementById("liveTextIn");
            const txt = inp.value.trim();
            if (!txt || !ws || ws.readyState !== WebSocket.OPEN || !setupDone) return;
            inp.value = "";
            logMsg("<b>You:</b> " + txt);
            ws.send(JSON.stringify({{
              clientContent: {{
                turns: [{{ role: "user", parts: [{{ text: txt }}] }}],
                turnComplete: true
              }}
            }}));
          }}

          async function startLive() {{
            document.getElementById("btnStart").disabled = true;
            document.getElementById("btnStop").disabled = false;
            document.getElementById("btnStop").style.opacity = "1";
            setStatus("Connecting...", "#374151", "#fbbf24");
            setupDone = false;
            aiTranscriptBuf = "";
            userTranscriptBuf = "";
            audioPkts = 0;
            wasSpeaking = false;

            try {{
              const AudioCtx = window.AudioContext || window.webkitAudioContext;
              micCtx = new AudioCtx();
              playCtx = new AudioCtx({{ sampleRate: 24000 }});
              await micCtx.resume();
              await playCtx.resume();

              mediaStream = await navigator.mediaDevices.getUserMedia({{
                audio: {{
                  channelCount: 1,
                  echoCancellation: true,
                  noiseSuppression: true,
                  autoGainControl: true
                }}
              }});
              const trackLabel = mediaStream.getAudioTracks()[0]?.label || "Default Mic";

              const endpoint = `wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent?key=${{CFG.apiKey}}`;
              ws = new WebSocket(endpoint);

              ws.onopen = () => {{
                setStatus("Handshaking...", "#374151", "#fbbf24");
                ws.send(JSON.stringify({{
                  setup: {{
                    model: CFG.model,
                    generationConfig: {{
                      responseModalities: ["AUDIO"],
                      speechConfig: {{
                        voiceConfig: {{
                          prebuiltVoiceConfig: {{ voiceName: CFG.voiceName }}
                        }}
                      }}
                    }},
                    inputAudioTranscription: {{}},
                    outputAudioTranscription: {{}},
                    systemInstruction: {{ parts: [{{ text: CFG.systemInstruction }}] }}
                  }}
                }}));
              }};

              ws.onmessage = async (ev) => {{
                const raw = ev.data instanceof Blob ? await ev.data.text() : ev.data;
                const msg = JSON.parse(raw);

                if (msg.setupComplete && !setupDone) {{
                  setupDone = true;
                  setStatus("Live • Listening", "#064e3b", "#34d399");
                  logMsg(`🟢 Connected (Mic: <b>${{trackLabel}}</b> • Voice: <b>${{CFG.voiceName}}</b>). Speak now!`);

                  const source = micCtx.createMediaStreamSource(mediaStream);
                  const silentGain = micCtx.createGain();
                  silentGain.gain.value = 0;
                  processor = micCtx.createScriptProcessor(4096, 1, 1);

                  processor.onaudioprocess = (e) => {{
                    if (!ws || ws.readyState !== WebSocket.OPEN || !setupDone) return;
                    const inputData = e.inputBuffer.getChannelData(0);

                    let sumSq = 0;
                    for (let i = 0; i < inputData.length; i++) sumSq += inputData[i] * inputData[i];
                    const rms = Math.sqrt(sumSq / inputData.length);
                    const pct = Math.min(100, Math.round(rms * 400));
                    document.getElementById("micMeter").textContent = "Mic: " + pct + "%";

                    const nowMs = Date.now();
                    if (rms > 0.012) {{
                      wasSpeaking = true;
                      lastSpeechMs = nowMs;
                    }}

                    const pcmB64 = downsampleTo16kPCMBase64(inputData, micCtx.sampleRate);
                    ws.send(JSON.stringify({{
                      realtimeInput: {{
                        audio: {{
                          mimeType: "audio/pcm;rate=16000",
                          data: pcmB64
                        }}
                      }}
                    }}));

                    if (wasSpeaking && (nowMs - lastSpeechMs) > 900) {{
                      wasSpeaking = false;
                      ws.send(JSON.stringify({{
                        realtimeInput: {{ audioStreamEnd: true }}
                      }}));
                    }}
                  }};

                  source.connect(processor);
                  processor.connect(silentGain);
                  silentGain.connect(micCtx.destination);
                  return;
                }}

                if (msg?.serverContent?.interrupted) {{
                  nextPlayTime = 0;
                  aiTranscriptBuf = "";
                }}

                const inTx = msg?.serverContent?.inputTranscription?.text;
                if (inTx) {{
                  userTranscriptBuf += inTx;
                }}

                const parts = msg?.serverContent?.modelTurn?.parts || [];
                for (const p of parts) {{
                  if (p.inlineData && p.inlineData.data) {{
                    if (userTranscriptBuf.trim()) {{
                      logMsg("<b>You:</b> " + userTranscriptBuf.trim());
                      userTranscriptBuf = "";
                    }}
                    await playPCM24k(p.inlineData.data);
                  }}
                  if (p.text) {{
                    aiTranscriptBuf += p.text;
                  }}
                }}

                const outTx = msg?.serverContent?.outputTranscription?.text;
                if (outTx) {{
                  aiTranscriptBuf += outTx;
                }}

                if (msg?.serverContent?.turnComplete) {{
                  if (userTranscriptBuf.trim()) {{
                    logMsg("<b>You:</b> " + userTranscriptBuf.trim());
                    userTranscriptBuf = "";
                  }}
                  if (aiTranscriptBuf.trim()) {{
                    logMsg("<b>AI:</b> " + aiTranscriptBuf.trim());
                    aiTranscriptBuf = "";
                  }}
                }}
              }};

              ws.onerror = () => {{
                logMsg("⚠️ WebSocket connection error. Check API key or try gemini-4-live.");
              }};

              ws.onclose = (ev) => {{
                if (ev.code && ev.code !== 1000) {{
                  logMsg(`🔴 Closed (code ${{ev.code}}${{ev.reason ? ": " + ev.reason : ""}})`);
                }}
                stopLive();
              }};
            }} catch (err) {{
              logMsg("⚠️ Mic/Audio setup failed: " + err.message);
              stopLive();
            }}
          }}

          function stopLive() {{
            setupDone = false;
            if (processor) {{ processor.disconnect(); processor = null; }}
            if (mediaStream) {{ mediaStream.getTracks().forEach(t => t.stop()); mediaStream = null; }}
            if (ws) {{ try {{ ws.close(); }} catch (e) {{}} ws = null; }}
            if (micCtx) {{ try {{ micCtx.close(); }} catch (e) {{}} micCtx = null; }}
            if (playCtx) {{ try {{ playCtx.close(); }} catch (e) {{}} playCtx = null; }}
            nextPlayTime = 0;
            setStatus("Disconnected", "#1f2937", "#9ca3af");
            document.getElementById("micMeter").textContent = "Mic: 0%";
            document.getElementById("btnStart").disabled = false;
            document.getElementById("btnStop").disabled = true;
            document.getElementById("btnStop").style.opacity = "0.5";
          }}
        </script>
        """,
        height=320,
    )


@st.cache_resource
def get_router(mode: str = "free_first", forced_model: str | None = None) -> OmniLLMRouter:
    return OmniLLMRouter(mode=mode, forced_model=forced_model)


def classify_etf_bundle(ticker: str, fund_name: str) -> str:
    """Categorize an ETF into an intuitive bundle bucket from its ticker and fund name."""
    t = ticker.upper()
    n = fund_name.upper()

    lev_words = ("2X", "3X", "ULTRA", "DIREXION", "PROSHARES ULTRA", "LEVERAGED", "DAILY BULL", "DAILY BEAR", "INVERSE", "SHORT ")
    if any(w in n for w in lev_words) or t in {"TQQQ", "SQQQ", "SOXL", "SOXS", "SPXL", "SPXS", "UPRO", "QLD", "UVXY", "NUGT"}:
        return "⚠️ Leveraged / Inverse (2x/3x)"

    if t.endswith(".L") or "UCITS" in n:
        return "Global UCITS (Ireland)"

    comm_words = ("GOLD", "SILVER", "PLATINUM", "COPPER", "OIL", "COMMODITY", "BULLION", "URANIUM", "METAL", "AGRICULTURE")
    if any(w in n for w in comm_words) or t in {"GLD", "IAU", "SGOL", "SLV", "GOLDBEES.NS", "SILVERBEES.NS", "USO", "UNG"}:
        return "Gold & Commodities"

    bond_words = ("TREASURY", "BOND", "T-BILL", "LIQUID", "FLOATING RATE", "SHORT-TERM", "CORPORATE", "AGGREGATE", "YIELD", "TIPS")
    if any(w in n for w in bond_words) or t in {"SGOV", "BIL", "TLT", "IEF", "BND", "AGG", "LIQUIDBEES.NS"}:
        return "Bonds & Cash Parking"

    broad_words = ("S&P 500", "TOTAL STOCK", "NASDAQ-100", "NASDAQ 100", "RUSSELL", "MSCI WORLD", "ALL-WORLD", "NIFTY 50", "NIFTY NEXT 50", "NIFTY MIDCAP", "DOW JONES")
    if any(w in n for w in broad_words) or t in {"VOO", "SPY", "IVV", "VTI", "QQQ", "QQQM", "IWM", "NIFTYBEES.NS", "JUNIORBEES.NS", "MON100.NS"}:
        return "Broad Market Index"

    return "Sector / Thematic"


def score_etf_bundle(f_data: dict) -> int:
    """ETF-specific trend & stability score."""
    pts = 45
    if f_data.get("above_200dma"):
        pts += 18
    dist_50 = float(f_data.get("dist_50dma_pct", 0.0))
    if 0.0 <= dist_50 <= 6.0:
        pts += 15
    elif -3.0 <= dist_50 < 0.0:
        pts += 8
    elif dist_50 < -5.0:
        pts -= 10

    rs = float(f_data.get("rel_strength_pct", 0.0))
    if rs >= 0.5:
        pts += 10
    elif rs > -0.3:
        pts += 4

    rsi = float(f_data.get("rsi_14", 50.0))
    if 48 <= rsi <= 68:
        pts += 10
    elif rsi > 76:
        pts -= 8

    dd = float(f_data.get("drawdown_52w_pct", 0.0))
    if dd <= 5.0:
        pts += 8
    elif dd > 20.0:
        pts -= 8

    return max(0, min(100, pts))


def humanize_trigger_token(token: str) -> str:
    """Translate raw scorer tags into plain English without needing an LLM."""
    t = token.strip()
    if not t:
        return ""
    if t.startswith(("⚠️ 5Y ", "⚠️ 10Y ", "⚠️ SPAC ")):
        return t
    if t.startswith("⚠️ EARN IN "):
        days = t.replace("⚠️ EARN IN ", "").replace("D", "")
        return f"⚠️ Earnings in {days}d (Gap Risk)"
    if t == "NEWS_CATALYST":
        return "Fresh News Catalyst"
    if t == "ABOVE_200DMA":
        return "Above 200-Day Uptrend"

    m_vol = re.match(r"^VOL_([\d.]+)x$", t)
    if m_vol:
        return f"Volume Surge ({m_vol.group(1)}× avg)"

    m_dma = re.match(r"^NEAR_50DMA\(([-+\d.]+%)\)$", t)
    if m_dma:
        return f"Near 50-Day Avg ({m_dma.group(1)})"

    m_rs = re.match(r"^RS_BEAT\(([-+\d.]+%)\)$", t)
    if m_rs:
        return f"Beating Market ({m_rs.group(1)})"

    m_disc = re.match(r"^52W_DISC\(([-+\d.]+%)\)$", t)
    if m_disc:
        pct = m_disc.group(1).lstrip("-")
        return f"{pct} Off 52W High"

    m_qual = re.match(r"^QUAL\((.+)\)$", t)
    if m_qual:
        inner = m_qual.group(1).replace("Rev", " Rev Growth").replace("PE:", "Fwd P/E ")
        return f"Fundamentals ({inner})"

    return t.replace("_", " ").title()


def classify_horizon_fit(row: dict, is_etf: bool = False) -> tuple[str, int, int]:
    """Score Short-Term Swing (1-6 weeks) vs Long-Term Compounding (1-3+ years)."""
    if is_etf:
        b_type = row.get("Bundle Type", "")
        if "Leveraged" in b_type:
            return "Short-Term (1–6w)", 72, 20
        if "Bonds & Cash" in b_type:
            return "Safe Cash Parking", 50, 75
        above_200 = bool(row.get("above_200dma", False))
        atr_pct = float(row.get("atr_pct", 1.5))
        st_sc = 65 if float(row.get("rel_strength_pct", 0.0)) > 0 else 50
        lt_sc = 82 if (above_200 and atr_pct < 2.5) else 65
        return ("Both (Core + Swing)" if st_sc >= 65 and lt_sc >= 75 else "Long-Term (1–3y+)"), st_sc, lt_sc

    st_pts = 35
    lt_pts = 35

    rel_vol = float(row.get("rel_vol", 1.0))
    rs_pct = float(row.get("rel_strength_pct", 0.0))
    rsi = float(row.get("rsi_14", 50.0))
    dist_50 = float(row.get("dist_50dma_pct", 0.0))
    above_200 = bool(row.get("above_200dma", False))
    dd_52w = float(row.get("drawdown_52w_pct", 0.0))
    atr_pct = float(row.get("atr_pct", 2.5))
    rev_g = row.get("rev_growth_pct")
    fwd_pe = row.get("forward_pe")
    has_news = bool(row.get("headlines"))

    if rel_vol >= 1.5:
        st_pts += 20
    elif rel_vol >= 1.2:
        st_pts += 10
    if rs_pct >= 2.0:
        st_pts += 18
    elif rs_pct > 0:
        st_pts += 8
    if -3.0 <= dist_50 <= 6.0:
        st_pts += 12
    if 52 <= rsi <= 72:
        st_pts += 10
    elif rsi > 78:
        st_pts -= 12
    if has_news:
        st_pts += 8

    if above_200:
        lt_pts += 20
    if isinstance(rev_g, (int, float)):
        if rev_g >= 15.0:
            lt_pts += 20
        elif rev_g >= 5.0:
            lt_pts += 10
        elif rev_g < 0:
            lt_pts -= 10
    if isinstance(fwd_pe, (int, float)) and fwd_pe > 0:
        if fwd_pe <= 28.0:
            lt_pts += 15
        elif fwd_pe <= 45.0:
            lt_pts += 5
        else:
            lt_pts -= 8
    if atr_pct <= 3.2:
        lt_pts += 10
    elif atr_pct >= 5.5:
        lt_pts -= 10
    if 5.0 <= dd_52w <= 25.0:
        lt_pts += 8

    st_score = max(0, min(100, st_pts))
    lt_score = max(0, min(100, lt_pts))

    if st_score >= 68 and lt_score >= 68:
        verdict = "Both (Core + Swing)"
    elif st_score >= lt_score + 10 and st_score >= 60:
        verdict = "Short-Term (1–6w)"
    elif lt_score >= st_score + 10 and lt_score >= 60:
        verdict = "Long-Term (1–3y+)"
    elif max(st_score, lt_score) >= 55:
        verdict = "Balanced / Watch"
    else:
        verdict = "Speculative"

    return verdict, st_score, lt_score


@st.cache_data(ttl=1800, show_spinner=False)
def get_cross_market_regime() -> dict:
    """Fetch live 1M/6M returns & volatility across US, India NSE, Global UCITS, and Gold."""
    proxies = {
        "US Tech (QQQ)": ("QQQ", "US"),
        "US Broad (SPY)": ("SPY", "US"),
        "India (NIFTY 50)": ("^NSEI", "IN"),
        "Global UCITS (IWDA.L)": ("IWDA.L", "UCITS"),
        "Gold (GLD / GOLDBEES)": ("GLD", "GOLD"),
    }
    try:
        df = yf.download(
            tickers=[v[0] for v in proxies.values()],
            period="7mo",
            interval="1d",
            group_by="ticker",
            auto_adjust=True,
            threads=True,
            progress=False,
        )
    except Exception:
        return {}

    if df.empty or not isinstance(df.columns, pd.MultiIndex):
        return {}

    avail = set(df.columns.get_level_values(0))
    stats = []
    for label, (sym, sleeve) in proxies.items():
        if sym not in avail:
            continue
        close = df[sym]["Close"].dropna()
        if len(close) < 30:
            continue
        ret_1m = ((close.iloc[-1] / close.iloc[-21]) - 1.0) * 100.0 if len(close) >= 22 else 0.0
        idx_6m = max(0, len(close) - 126)
        ret_6m = ((close.iloc[-1] / close.iloc[idx_6m]) - 1.0) * 100.0
        ann_vol = float(close.pct_change().dropna().std() * (252 ** 0.5) * 100.0)
        sma50 = float(close.tail(50).mean())
        above_50 = float(close.iloc[-1]) > sma50

        st_rank = ret_1m + (3.0 if above_50 else -3.0) - (ann_vol * 0.10)
        lt_rank = ret_6m - (ann_vol * 0.25)

        stats.append({
            "Market / Asset": label,
            "Sleeve": sleeve,
            "1M Return": round(ret_1m, 2),
            "6M Return": round(ret_6m, 2),
            "Volatility": round(ann_vol, 1),
            "Above 50DMA": "Yes" if above_50 else "No",
            "st_rank": st_rank,
            "lt_rank": lt_rank,
        })

    if not stats:
        return {}

    best_st = max(stats, key=lambda x: x["st_rank"])
    best_lt = max(stats, key=lambda x: x["lt_rank"])
    return {"table": stats, "best_short": best_st, "best_long": best_lt}


def compute_dynamic_roi_plan(
    regime: dict,
    capital_inr: float,
    spot_fx: float,
    fx_markup_pct: float,
    brokerage_plan: str,
    ranked_df: pd.DataFrame | None = None,
) -> list[dict]:
    """
    Optimizes Rupee deployment for net ROI given capital size, market momentum,
    and INDmoney FX/brokerage drag with full company/fund names.
    """
    stats = regime.get("table", [])
    if not stats or capital_inr <= 0:
        return []

    top_us_picks: list[str] = []
    top_in_picks: list[str] = []
    top_ucits_picks: list[str] = []
    top_gold_picks: list[str] = []

    if ranked_df is not None and not ranked_df.empty:
        for _, r in ranked_df.iterrows():
            raw_t = str(r.get("ticker", ""))
            disp_t = str(r.get("DisplayTicker") or raw_t.replace(".NS", ""))
            comp = str(r.get("Company") or disp_t).strip()
            sc = int(r.get("score", 0))
            label_full = f"**{comp}** (`{disp_t}`, {sc}/100)" if comp.upper() != disp_t.upper() else f"**{disp_t}** ({sc}/100)"

            if any(k in disp_t.upper() or k in comp.upper() for k in ("GOLD", "SILVER", "BULLION", "GLD", "IAU", "SGOL")):
                if len(top_gold_picks) < 3:
                    top_gold_picks.append(label_full)
            elif raw_t.endswith(".L") or "UCITS" in comp.upper():
                if len(top_ucits_picks) < 3:
                    top_ucits_picks.append(label_full)
            elif raw_t.endswith(".NS"):
                if len(top_in_picks) < 3:
                    top_in_picks.append(label_full)
            else:
                if len(top_us_picks) < 3:
                    top_us_picks.append(label_full)

    best_by_sleeve: dict[str, dict] = {}
    for row in stats:
        sl = row["Sleeve"]
        if sl not in best_by_sleeve or (row["lt_rank"] + row["st_rank"]) > (
            best_by_sleeve[sl]["lt_rank"] + best_by_sleeve[sl]["st_rank"]
        ):
            best_by_sleeve[sl] = row

    eff_fx = spot_fx * (1.0 + fx_markup_pct / 100.0)
    usd_equiv = max(1.0, capital_inr / max(1.0, eff_fx))
    if "Plan B" in brokerage_plan:
        one_way_brok = min(10.0, max(0.60, usd_equiv * 0.0010))
    else:
        one_way_brok = min(25.0, usd_equiv * 0.0025)
    round_trip_usd_drag_pct = (((one_way_brok * 1.18) * 2.0) / usd_equiv * 100.0) + (fx_markup_pct * 2.0)

    scored_sleeves = []
    for sl, r in best_by_sleeve.items():
        raw_momentum = (0.65 * (r["6M Return"] * 1.6)) + (0.35 * (r["1M Return"] * 6.0))
        drag_pct = round_trip_usd_drag_pct if sl in ("US", "UCITS") else 0.24
        net_roi_edge = raw_momentum - (drag_pct * 1.5) - (r["Volatility"] * 0.20)
        weight_basis = max(2.0, 25.0 + net_roi_edge)
        scored_sleeves.append((sl, r, round(drag_pct, 2), round(net_roi_edge, 1), weight_basis))

    scored_sleeves.sort(key=lambda x: x[4], reverse=True)

    if capital_inr < 3000:
        active_sleeves = scored_sleeves[:2]
    elif capital_inr <= 7500:
        active_sleeves = scored_sleeves[:3]
    else:
        active_sleeves = scored_sleeves

    total_w = sum(x[4] for x in active_sleeves)
    plan_rows = []
    allocated_so_far = 0.0

    for idx, (sl, r, drag_pct, roi_edge, w_val) in enumerate(active_sleeves):
        pct = round((w_val / total_w) * 100.0, 1)
        if idx == len(active_sleeves) - 1:
            amt = max(0.0, round(capital_inr - allocated_so_far, 0))
        else:
            amt = round(capital_inr * (w_val / total_w), 0)
            allocated_so_far += amt

        if sl == "US":
            label = f"US Equities ({r['Market / Asset']})"
            picks_str = (
                ", ".join(top_us_picks)
                if top_us_picks
                else "**Invesco NASDAQ 100 ETF** (`QQQM`), **Vanguard S&P 500 ETF** (`VOO`), **NVIDIA Corp.** (`NVDA`)"
            )
            lead_pick = top_us_picks[0] if top_us_picks else "**Invesco NASDAQ 100 ETF** (`QQQM`)"
            action = (
                f"Deploy ₹{amt:,.0f} into {lead_pick} via INDmoney."
                if amt >= 2500
                else f"Park ₹{amt:,.0f} in **Nippon India ETF Liquid BeES** (`LIQUIDBEES`) until US buffer ≥ ₹2,500 (avoids FX drag), then buy {picks_str}."
            )
        elif sl == "UCITS":
            label = "Global UCITS (Ireland)"
            picks_str = (
                ", ".join(top_ucits_picks)
                if top_ucits_picks
                else "**iShares Core MSCI World UCITS** (`IWDA.L`), **Vanguard FTSE All-World UCITS** (`VWRA.L`)"
            )
            lead_pick = top_ucits_picks[0] if top_ucits_picks else "**iShares Core MSCI World UCITS** (`IWDA.L`)"
            action = (
                f"Deploy ₹{amt:,.0f} into {lead_pick} for 24m+ tax-efficient compounding."
                if amt >= 2500
                else f"Park ₹{amt:,.0f} in **Nippon India ETF Liquid BeES** (`LIQUIDBEES`) until UCITS buffer ≥ ₹2,500, then buy {picks_str}."
            )
        elif sl == "IN":
            label = "India Equities (NSE)"
            picks_str = (
                ", ".join(top_in_picks)
                if top_in_picks
                else "**Nippon India ETF Nifty 50 BeES** (`NIFTYBEES`), **Nippon India ETF Nifty Next 50** (`JUNIORBEES`)"
            )
            lead_pick = top_in_picks[0] if top_in_picks else "**Nippon India ETF Nifty 50 BeES** (`NIFTYBEES`)"
            action = f"Deploy ₹{amt:,.0f} directly on NSE into {lead_pick} (~0.24% round-trip cost)."
        else:
            label = "Gold Hedge (Bullion)"
            picks_str = (
                ", ".join(top_gold_picks)
                if top_gold_picks
                else "**Nippon India ETF Gold BeES** (`GOLDBEES`), **SPDR Gold MiniShares Trust** (`GLDM`)"
            )
            lead_pick = top_gold_picks[0] if top_gold_picks else "**Nippon India ETF Gold BeES** (`GOLDBEES`)"
            action = f"Buy {lead_pick} (low-correlation volatility hedge)."

        plan_rows.append({
            "Asset Sleeve": label,
            "Target Split": f"{pct:.1f}%",
            "Amount (₹)": f"₹{amt:,.0f}",
            "Est. Round-Trip Drag": f"{drag_pct:.2f}%",
            "Net ROI Score": f"{roi_edge:+.1f}",
            "_picks_md": picks_str,
            "_action_md": action,
        })

    return plan_rows


def _extract_sparklines(hist_df: pd.DataFrame, tickers: list[str], days: int = 90) -> dict[str, pd.DataFrame]:
    charts: dict[str, pd.DataFrame] = {}
    if hist_df.empty or not isinstance(hist_df.columns, pd.MultiIndex):
        return charts
    avail = set(hist_df.columns.get_level_values(0))
    for sym in tickers:
        if sym not in avail:
            continue
        try:
            close_s = hist_df[sym]["Close"].dropna()
            if len(close_s) < 15:
                continue
            sma50 = close_s.rolling(50, min_periods=10).mean()
            charts[sym] = pd.DataFrame({"Close": close_s, "50-DMA": sma50}).tail(days)
        except Exception:
            continue
    return charts


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_5y_structural_metrics(tickers: tuple[str, ...]) -> dict[str, dict]:
    """
    Second-pass 5-year structural audit on top candidates in ONE weekly download.
    Catches reverse-split crashes and multi-year value traps.
    """
    if not tickers:
        return {}
    try:
        df_hist = yf.download(
            tickers=list(tickers),
            period="5y",
            interval="1wk",
            group_by="ticker",
            auto_adjust=True,
            threads=True,
            progress=False,
        )
    except Exception:
        return {}

    if df_hist.empty:
        return {}

    out: dict[str, dict] = {}
    is_multi = isinstance(df_hist.columns, pd.MultiIndex)
    avail = set(df_hist.columns.get_level_values(0)) if is_multi else set(tickers)

    for sym in tickers:
        if sym not in avail:
            continue
        try:
            sub = df_hist[sym] if is_multi else df_hist
            close_5y = sub["Close"].dropna()
            high_5y = sub["High"].dropna() if "High" in sub else close_5y
            if len(close_5y) < 12:
                continue

            cur_px = float(close_5y.iloc[-1])
            start_px = float(close_5y.iloc[0])
            peak_5y = float(high_5y.max())
            years_span = max(0.25, len(close_5y) / 52.0)

            ret_5y_pct = ((cur_px / start_px) - 1.0) * 100.0 if start_px > 0 else 0.0
            cagr_5y_pct = (((cur_px / start_px) ** (1.0 / years_span)) - 1.0) * 100.0 if (start_px > 0 and cur_px > 0) else 0.0
            dd_5y_pct = ((peak_5y - cur_px) / peak_5y) * 100.0 if peak_5y > 0 else 0.0

            if dd_5y_pct >= 75.0 or ret_5y_pct <= -55.0:
                regime = f"⚠️ 5Y Crash (-{dd_5y_pct:.0f}% from 5Y high)"
                score_adj = -28
            elif dd_5y_pct >= 50.0 or ret_5y_pct < -15.0:
                regime = f"⚠️ 5Y Drawdown (-{dd_5y_pct:.0f}% from peak)"
                score_adj = -12
            elif years_span < 2.0:
                regime = f"New Listing ({years_span:.1f}y history)"
                score_adj = 0
            elif ret_5y_pct >= 60.0 and dd_5y_pct <= 25.0:
                regime = f"✅ 5Y Compounder ({ret_5y_pct:+.0f}% 5Y)"
                score_adj = 8
            else:
                regime = f"Steady 5Y ({ret_5y_pct:+.0f}% 5Y)"
                score_adj = 2

            out[sym] = {
                "ret_5y_pct": round(ret_5y_pct, 1),
                "cagr_5y_pct": round(cagr_5y_pct, 1),
                "dd_5y_pct": round(dd_5y_pct, 1),
                "years_history": round(years_span, 1),
                "structural_5y": regime,
                "score_adj_5y": score_adj,
            }
        except Exception:
            continue

    return out


@st.cache_data(ttl=3600, show_spinner=False)
def stitch_10y_from_5y(
    top5_raw_tickers: tuple[str, ...],
    recent_5y_map: dict[str, dict],
) -> dict[str, dict]:
    """
    Stitches 10Y metrics by reusing already-computed recent 5Y metrics
    and only downloading older weekly bars (5Y–10Y back) for tickers with >=4.5Y history.
    """
    syms = tuple(dict.fromkeys(top5_raw_tickers))
    if not syms:
        return {}

    need_older_fetch = [
        s for s in syms
        if float(recent_5y_map.get(s, {}).get("years_history", 0.0)) >= 4.5
    ]

    older_df = pd.DataFrame()
    if need_older_fetch:
        try:
            older_df = yf.download(
                tickers=need_older_fetch,
                period="10y",
                interval="1wk",
                group_by="ticker",
                auto_adjust=True,
                threads=True,
                progress=False,
            )
        except Exception:
            older_df = pd.DataFrame()

    five_yrs_ago = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=5 * 365)
    out: dict[str, dict] = {}
    is_multi = isinstance(older_df.columns, pd.MultiIndex) if not older_df.empty else False
    avail_older = set(older_df.columns.get_level_values(0)) if is_multi else set(need_older_fetch)

    for sym in syms:
        r5 = recent_5y_map.get(sym, {})
        cur_ret_5y = r5.get("ret_5y_pct")
        cur_dd_5y = r5.get("dd_5y_pct")

        if sym in avail_older and not older_df.empty:
            try:
                sub = older_df[sym] if is_multi else older_df
                close_s = sub["Close"].dropna()
                high_s = sub["High"].dropna() if "High" in sub else close_s
                if len(close_s) >= 20:
                    idx = close_s.index
                    idx_utc = idx.tz_localize("UTC") if getattr(idx, "tz", None) is None else idx.tz_convert("UTC")

                    prior_close = close_s[idx_utc < five_yrs_ago]
                    recent_close = close_s[idx_utc >= five_yrs_ago]

                    if not prior_close.empty and not recent_close.empty:
                        start_10y = float(prior_close.iloc[0])
                        cur_px = float(recent_close.iloc[-1])
                        peak_10y = float(high_s.max())
                        dd_10y = ((peak_10y - cur_px) / peak_10y) * 100.0 if peak_10y > 0 else 0.0
                        ret_10y = ((cur_px / start_10y) - 1.0) * 100.0 if start_10y > 0 else 0.0
                        yrs_total = max(1.0, len(close_s) / 52.0)
                        cagr_10y = (((cur_px / start_10y) ** (1.0 / yrs_total)) - 1.0) * 100.0 if start_10y > 0 else 0.0

                        prior_end_px = float(prior_close.iloc[-1])
                        prior_5y_ret = ((prior_end_px / start_10y) - 1.0) * 100.0 if start_10y > 0 else 0.0

                        if dd_10y >= 75.0:
                            tag_10y = f"⚠️ 10Y Crash (-{dd_10y:.0f}% DD)"
                        elif ret_10y >= 100.0 and dd_10y <= 35.0:
                            tag_10y = f"✅ 10Y Compounder ({ret_10y:+.0f}%, prior 5Y {prior_5y_ret:+.0f}%)"
                        else:
                            tag_10y = f"10Y {ret_10y:+.0f}% (prior 5Y {prior_5y_ret:+.0f}%, DD -{dd_10y:.0f}%)"

                        out[sym] = {
                            "ret_10y_pct": round(ret_10y, 1),
                            "cagr_10y_pct": round(cagr_10y, 1),
                            "dd_10y_pct": round(dd_10y, 1),
                            "prior_5y_ret_pct": round(prior_5y_ret, 1),
                            "recent_5y_ret_pct": cur_ret_5y,
                            "structural_10y": tag_10y,
                        }
                        continue
            except Exception:
                pass

        if cur_ret_5y is not None:
            out[sym] = {
                "ret_10y_pct": round(float(cur_ret_5y), 1),
                "cagr_10y_pct": round(float(r5.get("cagr_5y_pct") or 0.0), 1),
                "dd_10y_pct": round(float(cur_dd_5y or 0.0), 1),
                "structural_10y": f"~{r5.get('years_history', '?')}Y available ({float(cur_ret_5y):+.0f}%)",
            }

    return out


@st.cache_data(ttl=900, show_spinner=False)
def run_market_scan(
    scan_mode: str,
    max_size: int,
    top_n_cat: int,
    strict_liquidity: bool = True,
    extra_tickers: tuple[str, ...] = (),
    _live_logger=None,
) -> dict:
    audit_log: list[str] = []

    def _log(msg: str) -> None:
        audit_log.append(msg)
        if _live_logger is not None:
            try:
                _live_logger(msg)
            except Exception:
                pass

    if scan_mode == "all_global":
        us_extras = tuple(t for t in extra_tickers if not t.endswith((".NS", ".BO")))
        in_extras = tuple(t for t in extra_tickers if t.endswith(".NS"))
        per_mkt_n = max(15, (top_n_cat // 2) + 5)
        _log("🌍 Global Mode: Scanning US equities first, then India NSE...")
        us_res = run_market_scan("us_all", max_size, per_mkt_n, strict_liquidity, us_extras, _live_logger=_live_logger)
        in_res = run_market_scan("india_nse", max_size, per_mkt_n, strict_liquidity, in_extras, _live_logger=_live_logger)

        combined_ranked = list(us_res["ranked"]) + list(in_res["ranked"])
        combined_ranked.sort(key=lambda x: (x["score"], x["rel_strength_pct"]), reverse=True)
        combined_ranked = combined_ranked[:top_n_cat]
        _log(f"✅ Merged top {len(combined_ranked)} global picks ({len(us_res['ranked'])} US + {len(in_res['ranked'])} NSE).")

        return {
            "is_india": False,
            "is_etf_mode": False,
            "market_code": "GLOBAL",
            "ranked": combined_ranked,
            "spot_fx": us_res["spot_fx"],
            "bench": f"{us_res['bench']} / {in_res['bench']}",
            "bench_chg": round((us_res["bench_chg"] + in_res["bench_chg"]) / 2.0, 2),
            "raw_catalog_count": us_res["raw_catalog_count"] + in_res["raw_catalog_count"],
            "liquid_count": us_res["liquid_count"] + in_res["liquid_count"],
            "min_price": us_res["min_price"],
            "min_vol": us_res["min_vol"],
            "sparklines": {**us_res["sparklines"], **in_res["sparklines"]},
            "latest_prices": {**us_res["latest_prices"], **in_res["latest_prices"]},
            "hist_5y_map": {**us_res.get("hist_5y_map", {}), **in_res.get("hist_5y_map", {})},
            "audit_log": audit_log,
        }

    is_india = scan_mode == "india_nse"
    is_etf_mode = scan_mode == "all_etfs"
    cfg_path = CONFIG_DIR / "markets" / ("in.yaml" if is_india else "us.yaml")
    market_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    weights_cfg = yaml.safe_load((CONFIG_DIR / "weights.yaml").read_text(encoding="utf-8"))

    if is_india:
        normalized_extras = [t if t.endswith(".NS") else f"{t}.NS" for t in extra_tickers]
        tickers = list(dict.fromkeys(get_in_universe(max_tickers=max_size) + normalized_extras))
        fx_pair = "USDINR=X"
        base_min_price = float(market_cfg.get("universe", {}).get("min_price_inr", 50.0))
    elif is_etf_mode:
        us_etfs = get_us_universe(mode="all_etfs", max_tickers=max_size)
        in_etfs = get_in_etf_universe(max_tickers=0)
        tickers = list(dict.fromkeys(us_etfs + in_etfs + list(extra_tickers)))
        fx_pair = "USDINR=X"
        base_min_price = 5.0
    else:
        clean_us_extras = [t for t in extra_tickers if not t.endswith((".NS", ".BO"))]
        tickers = list(dict.fromkeys(get_us_universe(mode=scan_mode, max_tickers=max_size) + clean_us_extras))
        fx_pair = market_cfg.get("fx_pair", "USDINR=X")
        base_min_price = 2.0

    if is_etf_mode:
        min_price = base_min_price if strict_liquidity else 2.0
        min_vol = 25_000.0 if strict_liquidity else 2_000.0
    else:
        min_price = base_min_price if strict_liquidity else (base_min_price * 0.5)
        min_vol = 100_000.0 if strict_liquidity else 15_000.0

    raw_catalog_count = len(tickers)
    unit_lbl = "₹" if is_india else "$"
    _log(f"📋 Loaded **{raw_catalog_count:,}** catalog symbols for `{scan_mode}`.")

    conn = init_db()
    bundle = download_bulk_ohlcv(tickers, market_cfg["benchmark"], fx_pair, progress_cb=_log)

    _log(
        f"⚙️ Running technical & liquidity gate (Price ≥ {unit_lbl}{min_price:.2f}, "
        f"Avg Vol ≥ {int(min_vol):,}, ≥60 trading days)..."
    )
    feat = extract_features(
        bundle["history"],
        tickers,
        market_cfg["benchmark"],
        min_price_usd=min_price,
        min_avg_vol=min_vol,
    )
    liquid_cnt = len(feat["stocks"])
    nuked_liq = max(0, raw_catalog_count - liquid_cnt)
    _log(
        f"🔪 **Liquidity & History Gate:** `{liquid_cnt:,}` survived • **`{nuked_liq:,}` nuked** "
        f"(illiquid, penny/delisted, or throttled). Benchmark `{market_cfg['benchmark']}`: `{feat['benchmark_chg']:+.2f}%`."
    )

    prelim = []
    for sym, f_data in feat["stocks"].items():
        if is_etf_mode:
            t_sc = score_etf_bundle(f_data)
        else:
            t_sc, _, _ = score_stock(sym, f_data, {}, weights_cfg)
        prelim.append((t_sc, f_data["rel_strength_pct"], sym))
    prelim.sort(reverse=True)

    pool_limit = max(top_n_cat + 5, 30)
    top_candidates = [sym for _, _, sym in prelim[:pool_limit]]
    if is_etf_mode:
        for _, _, sym in prelim:
            if (sym.endswith(".NS") or sym.endswith(".L")) and sym not in top_candidates:
                top_candidates.append(sym)
                if len(top_candidates) >= pool_limit + 15:
                    break

    check_extras = [t if t.endswith(".NS") else f"{t}.NS" for t in extra_tickers] if is_india else list(extra_tickers)
    for extra in check_extras:
        if extra in feat["stocks"] and extra not in top_candidates:
            top_candidates.append(extra)

    _log(f"📐 Pre-sorted `{liquid_cnt:,}` liquid tickers → selected top **{len(top_candidates)}** for 5-Year Structural Audit & Catalyst check...")

    hist_5y_map = fetch_5y_structural_metrics(tuple(sorted(top_candidates)))
    crashes_5y = sum(1 for v in hist_5y_map.values() if int(v.get("score_adj_5y", 0)) <= -12)
    comp_5y = sum(1 for v in hist_5y_map.values() if int(v.get("score_adj_5y", 0)) >= 8)
    _log(f"🏛️ **5Y Structural Audit:** Penalized `{crashes_5y}` 5Y crash/drawdown traps • Boosted `{comp_5y}` 5Y compounders.")

    _log(f"📰 Fetching live headlines & earnings dates for top {len(top_candidates)} candidates...")
    meta = fetch_ticker_catalysts(top_candidates)
    top_feat = {"benchmark_chg": feat["benchmark_chg"], "stocks": {s: feat["stocks"][s] for s in top_candidates}}
    market_tag = "ETF" if is_etf_mode else market_cfg["market"]
    ranked = rank_all_stocks(conn, market_tag, top_feat, meta, weights_cfg, {})

    name_lookup = (
        get_in_name_map()
        if is_india
        else ({**get_us_name_map("all_etfs"), **get_in_etf_name_map()} if is_etf_mode else get_us_name_map(scan_mode))
    )

    spac_nuked = 0
    for item in ranked:
        sym = item["ticker"]
        clean_s = sym.replace(".NS", "")
        f_item = feat["stocks"].get(sym, {})
        m_item = meta.get(sym, {})
        h5 = hist_5y_map.get(sym, {})
        comp_upper = str(name_lookup.get(clean_s, name_lookup.get(sym, clean_s))).upper()

        if is_etf_mode:
            etf_sc = score_etf_bundle(f_item)
            item["score"] = etf_sc
            item["Bundle Type"] = classify_etf_bundle(sym, comp_upper)
        else:
            item["Bundle Type"] = "Stock"

        adj_5y = int(h5.get("score_adj_5y", 0))
        if not is_etf_mode and adj_5y != 0:
            item["score"] = max(0, min(100, int(item["score"]) + adj_5y))
            if adj_5y <= -12:
                item["reasons"] = [h5["structural_5y"]] + list(item.get("reasons", []))

        item["atr_14"] = f_item.get("atr_14", round(item["price_usd"] * 0.025, 2))
        item["atr_pct"] = f_item.get("atr_pct", 2.5)
        item["above_200dma"] = f_item.get("above_200dma", False)
        item["dist_50dma_pct"] = f_item.get("dist_50dma_pct", 0.0)
        item["drawdown_52w_pct"] = f_item.get("drawdown_52w_pct", 0.0)
        item["days_to_earnings"] = m_item.get("days_to_earnings")
        item["rev_growth_pct"] = m_item.get("rev_growth_pct")
        item["forward_pe"] = m_item.get("forward_pe")

        is_spac_pin = (
            not is_india
            and not is_etf_mode
            and ("ACQUISITION CORP" in comp_upper or "MERGER CORP" in comp_upper)
            and abs(float(item["price_usd"]) - 10.0) <= 0.75
            and float(item["atr_pct"]) < 0.45
        )
        if is_spac_pin:
            spac_nuked += 1
            item["score"] = max(0, int(item["score"]) - 22)
            item["reasons"] = ["⚠️ SPAC / $10 NAV-Pinned"] + list(item.get("reasons", []))

        item["tier"] = "P1" if item["score"] >= 70 else ("P2" if item["score"] >= 50 else "P3")
        item["ret_5y_pct"] = h5.get("ret_5y_pct")
        item["cagr_5y_pct"] = h5.get("cagr_5y_pct")
        item["dd_5y_pct"] = h5.get("dd_5y_pct")
        item["structural_5y"] = h5.get("structural_5y", "N/A")

        dd5_val = _safe_float(h5.get("dd_5y_pct"), 0.0)
        verdict, st_sc, lt_sc = classify_horizon_fit(item, is_etf=is_etf_mode)
        if dd5_val >= 70.0 and not is_etf_mode:
            verdict = "Speculative (5Y Crash)"
            lt_sc = min(lt_sc, 25)

        item["Horizon Fit"] = verdict
        item["ST_Score"] = st_sc
        item["LT_Score"] = lt_sc

    ranked.sort(key=lambda x: (x["score"], x["rel_strength_pct"]), reverse=True)
    ranked = ranked[:top_n_cat]

    p1_c = sum(1 for x in ranked if x["tier"] == "P1")
    p2_c = sum(1 for x in ranked if x["tier"] == "P2")
    p3_c = sum(1 for x in ranked if x["tier"] == "P3")
    _log(
        f"🏁 **Scan Complete:** Final pool = **{len(ranked)}** candidates "
        f"(**P1 (70+):** `{p1_c}` • **P2 (50–69):** `{p2_c}` • **P3 (<50):** `{p3_c}`"
        + (f" • `{spac_nuked}` SPAC NAV pins demoted" if spac_nuked else "")
        + ")."
    )

    sparklines = _extract_sparklines(bundle["history"], [r["ticker"] for r in ranked], days=90)
    latest_prices = {sym: f_data["price_usd"] for sym, f_data in feat["stocks"].items()}

    return {
        "is_india": is_india,
        "is_etf_mode": is_etf_mode,
        "market_code": market_tag,
        "ranked": ranked,
        "spot_fx": bundle["fx_rate"],
        "bench": market_cfg["benchmark"],
        "bench_chg": feat["benchmark_chg"],
        "raw_catalog_count": raw_catalog_count,
        "liquid_count": len(feat["stocks"]),
        "min_price": min_price,
        "min_vol": min_vol,
        "sparklines": sparklines,
        "latest_prices": latest_prices,
        "hist_5y_map": hist_5y_map,
        "audit_log": audit_log,
    }


def allocate_us_capital(
    df: pd.DataFrame,
    total_usd: float,
    mode: str,
    plan: str = "Plan A (0.25%, Max $25)",
    fx_markup_pct: float = 0.85,
) -> pd.DataFrame:
    df = df.copy()
    if df.empty or total_usd <= 0:
        df["Alloc ($)"] = 0.0
        df["Est. Fees ($)"] = 0.0
        df["Est. Shares"] = 0.0
        df["Breakeven %"] = 0.0
        return df

    if mode == "Single Stock (Full Pool per Pick)":
        df["Alloc ($)"] = round(total_usd, 2)
    elif mode == "Equal Split Across Selected":
        df["Alloc ($)"] = round(total_usd / len(df), 2)
    else:
        total_score = df["score"].sum()
        df["Alloc ($)"] = (total_usd * (df["score"] / total_score)).round(2) if total_score > 0 else 0.0

    if "Plan B" in plan:
        raw_brok = (df["Alloc ($)"] * 0.0010).clip(lower=0.60, upper=10.0)
    else:
        raw_brok = (df["Alloc ($)"] * 0.0025).clip(upper=25.0)

    gst_on_brok = raw_brok * 0.18
    ifsca_fee = (df["Alloc ($)"] * 0.00005).clip(lower=0.01)
    entry_fees = (raw_brok + gst_on_brok + ifsca_fee).round(2)

    df["Est. Fees ($)"] = entry_fees
    net_invested = (df["Alloc ($)"] - entry_fees).clip(lower=0.0)
    df["Est. Shares"] = (net_invested / df["price_usd"]).round(4)

    exit_fees = entry_fees + (df["Alloc ($)"] * 0.0000206).round(2)
    round_trip_fee_pct = ((entry_fees + exit_fees) / df["Alloc ($)"].replace(0, 1)) * 100.0
    df["Breakeven %"] = (round_trip_fee_pct + (fx_markup_pct * 2)).round(2)
    return df


def allocate_india_capital(df: pd.DataFrame, total_inr: float, mode: str) -> pd.DataFrame:
    df = df.copy()
    if df.empty or total_inr <= 0:
        df["Alloc (₹)"] = 0.0
        df["Est. Shares"] = 0
        df["Breakeven %"] = 0.24
        return df

    if mode == "Single Stock (Full Pool per Pick)":
        df["Alloc (₹)"] = round(total_inr, 2)
    elif mode == "Equal Split Across Selected":
        df["Alloc (₹)"] = round(total_inr / len(df), 2)
    else:
        total_score = df["score"].sum()
        df["Alloc (₹)"] = (total_inr * (df["score"] / total_score)).round(2) if total_score > 0 else 0.0

    df["Est. Shares"] = (df["Alloc (₹)"] // df["price_usd"]).astype(int)
    df["Breakeven %"] = 0.24
    return df


def main():
    st.set_page_config(page_title="Stocks-Analyzer — Market Triage & Position Sizer", layout="wide")
    prefs = _load_ui_prefs()

    # --- SIDEBAR CONTROLS ---
    st.sidebar.title("Stocks-Analyzer")
    st.sidebar.caption("Multi-Market Triage & Sizing Engine")

    MODE_LABELS = {
        "all_global": "All Markets Combined (US + India NSE)",
        "us_all": "All US Stocks (NYSE / NASDAQ / AMEX)",
        "us_tech": "US Tech / Nasdaq (All NASDAQ Listed)",
        "india_nse": "All Indian Market Stocks (NSE)",
        "all_indmoney": "Full INDmoney Catalog (All Available in App)",
        "all_etfs": "All ETFs & Bundles (US / Global UCITS / Gold / NSE)",
    }
    mode_keys = list(MODE_LABELS.keys())
    saved_mode = prefs.get("scan_choice", "all_global")
    mode_idx = mode_keys.index(saved_mode) if saved_mode in mode_keys else 0

    scan_choice = st.sidebar.radio(
        "Market & Universe Mode",
        options=mode_keys,
        format_func=lambda k: MODE_LABELS[k],
        index=mode_idx,
    )

    strict_liq = st.sidebar.toggle(
        "Strict Liquidity Gate",
        value=bool(prefs.get("strict_liq", True)),
        help="ON: Filters out low-volume tickers (100K+ for stocks, 25K+ for ETFs). OFF: Includes smaller caps/ETFs.",
    )

    sb_b1, sb_b2 = st.sidebar.columns(2)
    if sb_b1.button("Sync Catalog", width="stretch", help="Refresh ticker directory from exchange/INDmoney"):
        with st.spinner("Refreshing symbol directory..."):
            if scan_choice == "all_global":
                cat = sync_all_us_exchanges(force=True) + sync_nse_public_catalog(force=True)
            elif scan_choice == "india_nse":
                cat = sync_nse_public_catalog(force=True)
            elif scan_choice == "all_etfs":
                cat = sync_us_etf_catalog(force=True) + sync_nse_etf_catalog(force=True)
            elif scan_choice == "us_tech":
                cat = sync_nasdaq_all_catalog(force=True)
            elif scan_choice == "us_all":
                cat = sync_all_us_exchanges(force=True)
            else:
                cat = sync_indmoney_public_catalog(force=True)
        st.sidebar.success(f"Synced {len(cat)} symbols!")

    if sb_b2.button("Refresh Prices", width="stretch", help="Clear cached market OHLCV & 5Y data to fetch fresh quotes"):
        run_market_scan.clear()
        fetch_5y_structural_metrics.clear()
        stitch_10y_from_5y.clear()
        get_cross_market_regime.clear()
        get_quick_watchlist_quotes.clear()
        st.session_state.pop("last_scan_result", None)
        st.session_state.pop("last_scan_sig", None)
        st.toast("Cleared cached market prices!")
        st.rerun()

    st.sidebar.divider()
    is_india_mode = scan_choice == "india_nse"
    is_etf_mode = scan_choice == "all_etfs"

    saved_inr = float(prefs.get("invest_inr", 2000.0))
    saved_usd = float(prefs.get("invest_usd_raw", 25.0))
    saved_fx_markup = float(prefs.get("fx_markup_pct", 0.85))
    saved_custom_fx = float(prefs.get("custom_fx", 0.0))

    if is_india_mode:
        st.sidebar.subheader("INR Capital Sizer (NSE)")
        invest_inr = st.sidebar.number_input(
            "Amount to Invest (₹)", min_value=500.0, max_value=10_000_000.0, value=saved_inr, step=500.0
        )
        invest_usd_raw = saved_usd
        currency_mode = "INR (₹)"
        fx_markup_pct = saved_fx_markup
        custom_fx = saved_custom_fx
        brokerage_plan = prefs.get("brokerage_plan", "Plan A (0.25%, Max $25)")
    else:
        st.sidebar.subheader("Capital & INDmoney FX Converter")
        curr_opts = ["INR (₹)", "USD ($)"]
        saved_curr = prefs.get("currency_mode", "INR (₹)")
        currency_mode = st.sidebar.radio(
            "Input Currency",
            curr_opts,
            index=curr_opts.index(saved_curr) if saved_curr in curr_opts else 0,
            horizontal=True,
        )
        if currency_mode == "INR (₹)":
            invest_inr = st.sidebar.number_input(
                "Amount to Invest (₹)", min_value=500.0, max_value=10_000_000.0, value=saved_inr, step=500.0
            )
            invest_usd_raw = saved_usd
        else:
            invest_usd_raw = st.sidebar.number_input(
                "Amount to Invest ($)", min_value=5.0, max_value=100_000.0, value=saved_usd, step=5.0
            )
            invest_inr = saved_inr

        fx_markup_pct = st.sidebar.slider(
            "Bank Forex Markup (%)",
            min_value=0.0,
            max_value=2.0,
            value=saved_fx_markup,
            step=0.05,
            help="INDmoney partner banks typically apply 0.5% to 1.2% FX spread.",
        )
        custom_fx = st.sidebar.number_input(
            "Override Effective USD/INR (0 = Auto)",
            min_value=0.0,
            max_value=200.0,
            value=saved_custom_fx,
            step=0.10,
        )
        plan_opts = [
            "Plan A (0.25%, Max $25)",
            "Plan B (0.10%, Min $0.60, Max $10)",
        ]
        saved_plan = prefs.get("brokerage_plan", plan_opts[0])
        brokerage_plan = st.sidebar.selectbox(
            "INDmoney Brokerage Tier",
            plan_opts,
            index=plan_opts.index(saved_plan) if saved_plan in plan_opts else 0,
            help="Plan A wins below ~$240/order; Plan B wins above ~$240/order (plus 18% GST & 0.005% IFSCA fee).",
        )

    strat_opts = [
        "Single Stock (Full Pool per Pick)",
        "Score-Weighted Split Across Selected",
        "Equal Split Across Selected",
    ]
    saved_strat = prefs.get("alloc_strategy", strat_opts[0])
    alloc_strategy = st.sidebar.selectbox(
        "Position Sizing Mode",
        strat_opts,
        index=strat_opts.index(saved_strat) if saved_strat in strat_opts else 0,
    )

    st.sidebar.divider()
    st.sidebar.subheader("Omni LLM Brief Engine")
    saved_env = load_project_env(ENV_FILE)

    with st.sidebar.expander("API Keys, Webhooks & Fallback Chain", expanded=False):
        st.caption("Tier-Isolated Cascade + Telegram/Discord + Ephemeral Supabase Offline Inbox")
        key_inputs: dict[str, str] = {}
        for label, env_var in PROVIDER_CHAIN:
            is_plain = env_var in ("OLLAMA_BASE_URL", "TELEGRAM_CHAT_ID", "SUPABASE_URL")
            if env_var == "OLLAMA_BASE_URL":
                ph_txt = "http://localhost:11434/v1"
            elif env_var == "TELEGRAM_CHAT_ID":
                ph_txt = "e.g. 123456789"
            elif env_var == "DISCORD_WEBHOOK_URL":
                ph_txt = "https://discord.com/api/webhooks/..."
            elif env_var == "SUPABASE_URL":
                ph_txt = "https://xxxx.supabase.co"
            elif env_var == "SUPABASE_SERVICE_ROLE_KEY":
                ph_txt = "eyJ... (service_role secret)"
            else:
                ph_txt = "Leave blank to skip"

            key_inputs[env_var] = st.text_input(
                label,
                value=saved_env.get(env_var, ""),
                type="default" if is_plain else "password",
                placeholder=ph_txt,
                key=f"cfg_{env_var}",
            )

        if st.button("Save Keys & Refresh Models", width="stretch"):
            _save_env_keys(key_inputs)
            get_router.clear()
            refreshed = get_router()
            refreshed._load_or_refresh_catalog(force_refresh=True)
            refreshed.discover_voices(force_refresh=True)
            get_router.clear()
            st.toast("Saved keys, webhooks & Supabase settings to .env!")
            st.rerun()

    api_types = ["free_first", "all (free + paid)", "paid_only", "local_only", "offline_only"]
    saved_llm_mode = prefs.get("llm_mode", "free_first")
    llm_mode = st.sidebar.selectbox(
        "Api Type",
        api_types,
        index=api_types.index(saved_llm_mode) if saved_llm_mode in api_types else 0,
        help="free_first blocks paid-only endpoints (no HTTP 402 surprises). Switch to 'all (free + paid)' or 'paid_only' to unlock paid keys.",
    )

    base_router = get_router(mode=llm_mode)

    all_discovered = base_router.get_models_for_mode(llm_mode)
    saved_model = prefs.get("chosen_model", "auto (cascade)")
    if saved_model not in all_discovered:
        saved_model = "auto (cascade)"
    model_idx = all_discovered.index(saved_model) if saved_model in all_discovered else 0
    chosen_model = st.sidebar.selectbox(
        "Briefing & Reporting Model",
        all_discovered,
        index=model_idx,
        help="Used for single-stock comparison card briefs and AI Study Chat. Multi-Pass Council phases use the pins/settings below.",
    )

    ledger_stats = base_router.ledger.get_dashboard_stats()
    with st.sidebar.expander("Token Pools & Credit Gauge", expanded=True):
        st.caption(f"OpenAI UTC Reset: **{ledger_stats['reset_in']}**")
        st.progress(
            min(1.0, ledger_stats["oai_2500k_used"] / 2_500_000),
            text=f"OAI Mini/Nano Free: {ledger_stats['oai_2500k_used']:,} / 2.5M",
        )
        st.progress(
            min(1.0, ledger_stats["oai_250k_used"] / 250_000),
            text=f"OAI Flagship Free: {ledger_stats['oai_250k_used']:,} / 250K",
        )
        oai_bal = ledger_stats["balances"].get("openai", {})
        ant_bal = ledger_stats["balances"].get("claude", {})
        g_c1, g_c2 = st.columns(2)
        g_c1.metric("OpenAI Est.", f"${oai_bal.get('remaining_usd', 10.0):.3f}", f"-${oai_bal.get('spent_usd', 0.0):.3f}")
        g_c2.metric("Claude Est.", f"${ant_bal.get('remaining_usd', 9.86):.3f}", f"-${ant_bal.get('spent_usd', 0.0):.3f}")

    provider_models_map = base_router.get_provider_models_map(mode=llm_mode)
    saved_council_pins: dict[str, str] = dict(prefs.get("council_pinned_models", {}))

    if provider_models_map:
        with st.sidebar.expander("Multi-Pass Council: Per-API Model Pins", expanded=False):
            st.caption(f"Filtered to `{llm_mode}` tier. Each active API uses its pinned model first, with same-API fallback.")
            for prov_key, mod_list in provider_models_map.items():
                default_safe = base_router.pick_cost_safe_default(mod_list)
                cur_pin = saved_council_pins.get(prov_key, default_safe)
                if cur_pin not in mod_list:
                    cur_pin = default_safe
                picked = st.selectbox(
                    f"{PROVIDER_LABELS.get(prov_key, prov_key)} Model",
                    options=mod_list,
                    index=mod_list.index(cur_pin),
                    key=f"council_pin_{prov_key}",
                )
                saved_council_pins[prov_key] = picked

    saved_phase_models: dict[str, str] = dict(prefs.get("phase_models", {}))

    prefs["council_pinned_models"] = saved_council_pins
    prefs["phase_models"] = saved_phase_models
    prefs.update({
        "scan_choice": scan_choice,
        "strict_liq": strict_liq,
        "currency_mode": currency_mode,
        "invest_inr": invest_inr,
        "invest_usd_raw": invest_usd_raw,
        "fx_markup_pct": fx_markup_pct,
        "custom_fx": custom_fx,
        "brokerage_plan": brokerage_plan,
        "alloc_strategy": alloc_strategy,
        "llm_mode": llm_mode,
        "chosen_model": chosen_model,
    })
    _save_ui_prefs(prefs)

    uploaded_file = st.sidebar.file_uploader("Optional: Upload CSV/TXT Tickers to Highlight", type=["csv", "txt"])
    highlight_tickers: set[str] = set()
    if uploaded_file is not None:
        raw_txt = uploaded_file.read().decode("utf-8", errors="ignore")
        for token in raw_txt.replace(",", " ").replace("\n", " ").split():
            clean = token.strip().upper().replace(".NS", "")
            if clean.replace("&", "").replace("-", "").isalnum() and 1 <= len(clean) <= 15:
                highlight_tickers.add(clean)

    # --- NON-BLOCKING SCAN STATE WITH LIVE STREAMED STATUS ---
    if "scan_started" not in st.session_state:
        st.session_state["scan_started"] = False

    scan_sig = (
        scan_choice,
        strict_liq,
        tuple(sorted(highlight_tickers)),
    )
    if st.session_state["scan_started"]:
        if (
            st.session_state.get("last_scan_sig") != scan_sig
            or "last_scan_result" not in st.session_state
        ):
            with st.status(f"Scanning {MODE_LABELS[scan_choice]}...", expanded=True) as status_box:
                log_feed = st.empty()
                live_lines: list[str] = []

                def _stream_scan_line(msg: str) -> None:
                    live_lines.append(msg)
                    log_feed.markdown("\n\n".join(live_lines[-14:]))

                st.session_state["last_scan_result"] = run_market_scan(
                    scan_mode=scan_choice,
                    max_size=0,
                    top_n_cat=30 if is_etf_mode else 25,
                    strict_liquidity=strict_liq,
                    extra_tickers=tuple(sorted(highlight_tickers)),
                    _live_logger=_stream_scan_line,
                )
                st.session_state["last_scan_sig"] = scan_sig
                res_tmp = st.session_state["last_scan_result"]
                status_box.update(
                    label=f"Scan complete: {len(res_tmp['ranked'])} ranked from {res_tmp['liquid_count']:,} liquid symbols",
                    state="complete",
                    expanded=False,
                )

    data = st.session_state.get("last_scan_result")
    has_scan_data = data is not None

    # Initialize SQLite and silently drain & purge any queued events from Supabase ephemeral inbox
    conn_init = init_db()
    drained_msgs = drain_supabase_inbox(conn_init)
    real_syncs = [m for m in drained_msgs if not m.startswith("⚠️")]
    err_notes = [m for m in drained_msgs if m.startswith("⚠️")]
    if real_syncs:
        get_quick_watchlist_quotes.clear()
        st.toast(f"Synced & wiped {len(real_syncs)} item(s) from Supabase inbox!")
    for err_m in err_notes:
        st.toast(err_m)

    wl_preview_df = get_watchlist(conn_init)
    wl_tickers_tuple = tuple(sorted(set(wl_preview_df["ticker"].dropna().astype(str).tolist()))) if not wl_preview_df.empty else ()
    quick_prices, quick_fx = ({}, 92.98) if has_scan_data else get_quick_watchlist_quotes(wl_tickers_tuple)

    # --- TOP METRICS BAR ---
    if is_india_mode:
        spot_fx = data["spot_fx"] if has_scan_data else quick_fx
        effective_fx = 1.0
        display_inr = invest_inr
        deployable_usd = round(invest_inr / max(1.0, spot_fx), 2)
        st.title("Indian Market (NSE) Triage & Position Sizer")
        if has_scan_data:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric(f"Benchmark ({data['bench']})", f"{data['bench_chg']:+.2f}%")
            m2.metric("Deployable Capital", f"₹{invest_inr:,.0f}", "Whole-share NSE sizing")
            m3.metric("Liquid Stocks Scanned", f"{data['liquid_count']:,}", f"of {data['raw_catalog_count']:,} cataloged")
            m4.metric("Top Candidates Ranked", f"{len(data['ranked'])}")
            st.caption(
                f"**Scan Funnel:** `{data['raw_catalog_count']:,}` catalog symbols → "
                f"`{data['liquid_count']:,}` passed liquidity gate (Price ≥ ₹{data['min_price']:.0f}, Avg Vol ≥ {int(data['min_vol']):,}) → "
                f"`{len(data['ranked'])}` top-scored candidates (with 5Y structural audit)."
            )
            if data.get("audit_log"):
                with st.expander("📜 Scan Funnel & Nuked Stocks Audit Log", expanded=False):
                    st.markdown("\n\n".join(data["audit_log"]))
        else:
            st.caption("⚡ **Direct Portfolio Mode** — Market scan skipped on startup. Log/edit holdings immediately below or start a scan in **Market Scanner**.")
    else:
        spot_fx = data["spot_fx"] if has_scan_data else quick_fx
        effective_fx = custom_fx if custom_fx > 0 else round(spot_fx * (1 + fx_markup_pct / 100.0), 2)
        if currency_mode == "INR (₹)":
            deployable_usd = round(invest_inr / effective_fx, 2)
            display_inr = invest_inr
        else:
            deployable_usd = round(invest_usd_raw, 2)
            display_inr = round(invest_usd_raw * effective_fx, 2)

        if scan_choice == "all_global":
            page_title = "Global Multi-Market Triage (US + India NSE)"
        elif is_etf_mode:
            page_title = "ETFs & Bundles Triage (US / UCITS / Gold / NSE)"
        else:
            page_title = "Market Triage & INDmoney Position Sizer"
        st.title(page_title)
        if has_scan_data:
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric(f"Benchmark ({data['bench']})", f"{data['bench_chg']:+.2f}%")
            m2.metric("Spot USD/INR", f"₹{spot_fx:.2f}", f"+{fx_markup_pct:.2f}% INDmoney est. -> ₹{effective_fx:.2f}")
            m3.metric("Your Capital", f"₹{display_inr:,.0f}", f"${deployable_usd:,.2f} deployable USD")
            m4.metric(
                "Liquid ETFs Scanned" if is_etf_mode else "Liquid Stocks Scanned",
                f"{data['liquid_count']:,}",
                f"of {data['raw_catalog_count']:,} cataloged",
            )
            m5.metric("Top Bundles Ranked" if is_etf_mode else "Top Candidates Ranked", f"{len(data['ranked'])}")
            unit_sym = "$" if (not is_etf_mode and scan_choice != "all_global") else "$ / ₹"
            st.caption(
                f"**Scan Funnel:** `{data['raw_catalog_count']:,}` catalog symbols → "
                f"`{data['liquid_count']:,}` passed liquidity gate (Price ≥ {unit_sym}{data['min_price']:.2f}, Avg Vol ≥ {int(data['min_vol']):,}) → "
                f"`{len(data['ranked'])}` top-scored candidates (with 5Y structural audit)."
            )
            if data.get("audit_log"):
                with st.expander("📜 Scan Funnel & Nuked Stocks Audit Log", expanded=False):
                    st.markdown("\n\n".join(data["audit_log"]))
        else:
            st.caption(
                f"⚡ **Direct Portfolio Mode** (`Spot USD/INR ~₹{spot_fx:.2f}` • `Effective ₹{effective_fx:.2f}`) — "
                f"Jump straight to **My Investments & Watchlist** to log/edit holdings, or launch a scan in **Market Scanner**."
            )

    ranked_df = pd.DataFrame(data["ranked"]) if has_scan_data else pd.DataFrame()
    if has_scan_data and not ranked_df.empty:
        if is_india_mode:
            name_map = get_in_name_map()
        elif scan_choice == "all_global":
            name_map = {**get_us_name_map("us_all"), **get_in_name_map()}
        elif is_etf_mode:
            name_map = {**get_us_name_map("all_etfs"), **get_in_etf_name_map()}
        else:
            name_map = get_us_name_map(scan_choice)

        ranked_df["DisplayTicker"] = ranked_df["ticker"].str.replace(".NS", "", regex=False)
        ranked_df["Company"] = ranked_df["DisplayTicker"].map(lambda s: name_map.get(s, s))

        def _fmt_triggers(row):
            raw_items = list(row["reasons"]) if row["reasons"] else []
            dte = row.get("days_to_earnings")
            if not is_etf_mode and isinstance(dte, int) and 0 <= dte <= 5:
                raw_items.insert(0, f"⚠️ EARN IN {dte}D")
            readable = [humanize_trigger_token(x) for x in raw_items if x]
            return " • ".join(readable) if readable else ("Steady Index / Bundle Trend" if is_etf_mode else "Standard Technical Setup")

        ranked_df["RawTriggers"] = ranked_df["reasons"].apply(lambda x: ", ".join(x) if x else "")
        ranked_df["Triggers"] = ranked_df.apply(_fmt_triggers, axis=1)
        ranked_df["Top Headline"] = ranked_df["headlines"].apply(lambda x: x[0] if x else ("ETF / Index Basket" if is_etf_mode else "Technical setup"))
        if highlight_tickers:
            ranked_df["Tag"] = ranked_df["DisplayTicker"].apply(lambda t: "UPLOADED ★" if t in highlight_tickers else "")

    working_df = ranked_df.copy()
    regime = get_cross_market_regime() if has_scan_data else {}
    roi_plan = compute_dynamic_roi_plan(
        regime=regime,
        capital_inr=display_inr,
        spot_fx=spot_fx,
        fx_markup_pct=fx_markup_pct if not is_india_mode else 0.85,
        brokerage_plan=brokerage_plan if not is_india_mode else "Plan A (0.25%, Max $25)",
        ranked_df=ranked_df,
    ) if has_scan_data else []

    if has_scan_data:
        with st.expander("Where Should You Put Money Right Now? (Dynamic ROI Optimizer)", expanded=False):
            if not regime:
                st.info("Live cross-market benchmark data temporarily unavailable.")
            else:
                bs = regime["best_short"]
                bl = regime["best_long"]
                c_left, c_right = st.columns(2)
                c_left.success(
                    f"**Short-Term Leader (Assumed Horizon: `1 to 6 Weeks`)**\n\n"
                    f"Top Momentum Asset: **`{bs['Market / Asset']}`** (`{bs['1M Return']:+.2f}%` 1M • "
                    f"Above 50-DMA: `{bs['Above 50DMA']}` • Vol: `{bs['Volatility']}%`)"
                )
                c_right.info(
                    f"**Long-Term Leader (Assumed Horizon: `1 to 3+ Years`)**\n\n"
                    f"Top Trend/Risk-Adjusted Asset: **`{bl['Market / Asset']}`** (`{bl['6M Return']:+.2f}%` 6M • "
                    f"Vol: `{bl['Volatility']}%`)"
                )

                st.markdown(f"#### ROI-Optimized Split for Your `₹{display_inr:,.0f}` Capital")
                table_rows = [{k: v for k, v in r.items() if not k.startswith("_")} for r in roi_plan]
                st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)

                st.markdown("#### Named Picks & Action Plan per Sleeve")
                for r in roi_plan:
                    st.markdown(
                        f"- **{r['Asset Sleeve']} (`{r['Target Split']}` • `{r['Amount (₹)']}`):** "
                        f"Top Picks → {r['_picks_md']} — *{r['_action_md']}*"
                    )

                st.dataframe(
                    pd.DataFrame(regime["table"]).drop(columns=["Sleeve", "st_rank", "lt_rank"]),
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "1M Return": st.column_config.NumberColumn("1M Return (Short)", format="%+.2f%%"),
                        "6M Return": st.column_config.NumberColumn("6M Return (Long)", format="%+.2f%%"),
                        "Volatility": st.column_config.NumberColumn("Annual Vol", format="%.1f%%"),
                    },
                )

    tab_scanner, tab_watchlist, tab_chat, tab_settings = st.tabs([
        "Market Scanner & Comparison",
        "My Investments & Watchlist",
        "AI Analyst & Study Chat",
        "Multi-Model & Phase Settings",
    ])

    selected_tickers: list[str] = []
    mp_ready = False
    council_res = None

    with tab_scanner:
        if not has_scan_data:
            st.subheader("Configure & Launch Market Scan")
            st.caption("You can log or edit holdings in **My Investments & Watchlist** anytime, or start a live market scan below.")
            c_launch1, c_launch2 = st.columns([1.4, 1.2])
            with c_launch1:
                st.markdown("#### 1. Active Session Summary")
                cap_display_str = (
                    f"₹{display_inr:,.0f} INR"
                    if (is_india_mode or currency_mode == "INR (₹)")
                    else f"${deployable_usd:,.2f} USD (~₹{display_inr:,.0f} INR @ ₹{effective_fx:.2f}/$)"
                )
                st.info(
                    f"- **Market Universe:** `{MODE_LABELS[scan_choice]}`\n"
                    f"- **Liquidity Gate:** `{'Strict (100K+ Vol)' if strict_liq else 'Relaxed (Includes Small Caps)'}`\n"
                    f"- **Capital Pool:** `{cap_display_str}`\n"
                    f"- **Sizing Strategy:** `{alloc_strategy}`\n"
                    f"- **API Tier Filter:** `{llm_mode}`"
                )
            with c_launch2:
                st.markdown("#### 2. Choose Ranking Engine")
                launch_opts = [
                    "Python Quant Engine (Fast Math)",
                    "Multi-Pass AI Council (Cross-API Debate)",
                ]
                saved_launch_idx = int(prefs.get("last_launch_idx", 0))
                launch_engine = st.radio(
                    "How should opportunities be ranked?",
                    launch_opts,
                    index=saved_launch_idx if saved_launch_idx in (0, 1) else 0,
                    key="launch_engine_choice",
                )
                if launch_engine.startswith("Multi-Pass"):
                    active_keys_preview = [
                        f"{PROVIDER_LABELS.get(p, p)} (`{saved_council_pins.get(p, 'auto')}`)"
                        for p in provider_models_map.keys()
                    ]
                    if active_keys_preview:
                        st.caption(f"Active `{llm_mode}` Seats: {', '.join(active_keys_preview)}")
                    else:
                        st.warning("No API keys active for this tier — add keys in the sidebar first or use Python Quant.")

            if st.button("▶ Start Market Scan", type="primary", width="stretch", key="btn_start_scan_tab"):
                prefs["last_launch_idx"] = 1 if launch_engine.startswith("Multi-Pass") else 0
                _save_ui_prefs(prefs)
                st.session_state["scanner_ranking_mode"] = launch_engine
                st.session_state["auto_run_mp_once"] = launch_engine.startswith("Multi-Pass")
                st.session_state["scan_started"] = True
                st.rerun()
        elif ranked_df.empty:
            st.warning("No instruments matched liquidity criteria.")
        else:
            # --- RANKING ENGINE MODE TOGGLE (PYTHON QUANT vs MULTI-PASS AI COUNCIL) ---
            rk_c1, rk_c2 = st.columns([2.2, 2.8])
            ranking_engine_mode = rk_c1.radio(
                "Ranking & Analysis Engine",
                [
                    "Python Quant Engine (Fast Math)",
                    "Multi-Pass AI Council (Cross-API Debate)",
                ],
                horizontal=True,
                key="scanner_ranking_mode",
            )

            is_multipass_active = ranking_engine_mode.startswith("Multi-Pass")

            if is_multipass_active:
                if not provider_models_map:
                    rk_c2.warning(f"No API keys active under `{llm_mode}` tier — add keys or switch Api Type in the sidebar.")
                else:
                    avail_provs = list(provider_models_map.keys())
                    with rk_c2:
                        mp_a, mp_b, mp_c = st.columns([2.2, 1.0, 1.3])
                        active_council_provs = mp_a.multiselect(
                            "Active API Seats",
                            options=avail_provs,
                            default=avail_provs,
                            format_func=lambda p: f"{PROVIDER_LABELS.get(p, p)} ({saved_council_pins.get(p, 'auto')})",
                            key="mp_active_provs",
                        )
                        audit_pool_n = mp_b.number_input(
                            "Top N to Audit",
                            min_value=5,
                            max_value=min(15, max(5, len(ranked_df))),
                            value=min(15, len(ranked_df)),
                            step=1,
                            key="mp_pool_n",
                        )
                        mp_a.write("")
                        run_mp_now = mp_c.button(
                            "Run Multi-Pass",
                            type="primary",
                            width="stretch",
                            key="btn_run_mp_scanner",
                        )

                    mp_sig = (
                        scan_choice,
                        llm_mode,
                        round(display_inr, 0),
                        tuple(active_council_provs),
                        tuple((p, saved_council_pins.get(p, "")) for p in active_council_provs),
                        tuple(sorted(saved_phase_models.items())),
                        int(audit_pool_n),
                    )
                    auto_fire_mp = bool(st.session_state.pop("auto_run_mp_once", False))
                    if (run_mp_now or auto_fire_mp) and active_council_provs:
                        audit_df = ranked_df.head(int(audit_pool_n)).copy()
                        if is_india_mode:
                            audit_df["Price (₹)"] = audit_df["price_usd"].round(2)
                            audit_df = allocate_india_capital(audit_df, invest_inr, alloc_strategy)
                        else:
                            audit_df["Price (INR)"] = audit_df.apply(
                                lambda r: round(r["price_usd"], 2) if str(r["ticker"]).endswith(".NS") else round(r["price_usd"] * effective_fx, 0),
                                axis=1,
                            )
                            audit_df = allocate_us_capital(audit_df, deployable_usd, alloc_strategy, brokerage_plan, fx_markup_pct)

                        roi_guidance_str = "\n".join(
                            f"- {r['Asset Sleeve']}: {r['Target Split']} ({r['Amount (₹)']}) — {r['_action_md']}"
                            for r in roi_plan
                        )

                        with st.spinner(
                            f"Phase 2 (Top 15 / 5Y Screen) & Phase 3 (Top 5 / 10Y Debate) across {len(active_council_provs)} API(s)..."
                        ):
                            mp_out = run_multipass_consensus(
                                router=base_router,
                                enabled_providers=active_council_provs,
                                pinned_models=saved_council_pins,
                                candidates=audit_df.to_dict(orient="records"),
                                market_label=MODE_LABELS[scan_choice],
                                capital_inr=display_inr,
                                effective_fx=effective_fx,
                                is_india=is_india_mode,
                                roi_guidance=roi_guidance_str,
                                phase_models=saved_phase_models,
                                enrich_10y_fn=lambda top5: stitch_10y_from_5y(tuple(top5), data.get("hist_5y_map", {})),
                            )
                        st.session_state["scanner_mp_result"] = mp_out
                        st.session_state["scanner_mp_sig"] = mp_sig

                    if st.session_state.get("scanner_mp_sig") == mp_sig:
                        council_res = st.session_state.get("scanner_mp_result")
                    elif st.session_state.get("scanner_mp_result") is not None:
                        st.info("Market, phase, or API settings changed — click **Run Multi-Pass** to refresh the ranking.")

            mp_ready = bool(is_multipass_active and council_res and council_res.get("ok"))

            if is_multipass_active and council_res and not council_res.get("ok"):
                st.error(council_res.get("error", "Multi-Pass run failed."))
                for err in council_res.get("errors", []):
                    st.caption(f"• {err.get('label')}: {err.get('error')}")

            if is_multipass_active and council_res and council_res.get("ok") and council_res.get("errors"):
                for err in council_res["errors"]:
                    st.warning(f"Seat skipped — **{err.get('label')}**: {err.get('error')}")

            if mp_ready:
                c_lookup = {r["ticker"]: r for r in council_res["consensus_rows"]}
                working_df["Consensus Rank"] = working_df["DisplayTicker"].map(
                    lambda s: c_lookup[s]["Consensus Rank"] if s in c_lookup else 999
                )
                working_df["Agreement"] = working_df["DisplayTicker"].map(
                    lambda s: c_lookup[s]["Agreement"] if s in c_lookup else "Not Audited"
                )
                working_df["Crowd Regime"] = working_df["DisplayTicker"].map(
                    lambda s: c_lookup[s].get("Crowd Regime", "") if s in c_lookup else ""
                )
                working_df["Consensus Score"] = working_df["DisplayTicker"].map(
                    lambda s: c_lookup[s]["Consensus Score"] if s in c_lookup else float(working_df.loc[working_df["DisplayTicker"] == s, "score"].iloc[0])
                )
                working_df["Avg LLM Rank"] = working_df["DisplayTicker"].map(
                    lambda s: c_lookup[s]["Avg LLM Rank"] if s in c_lookup else None
                )
                working_df["Consensus Thesis"] = working_df["DisplayTicker"].map(
                    lambda s: c_lookup[s]["Consensus Thesis"] if s in c_lookup else ""
                )
                working_df["Key Risk Flag"] = working_df["DisplayTicker"].map(
                    lambda s: c_lookup[s]["Key Risk Flag"] if s in c_lookup else ""
                )
                working_df.sort_values(
                    by=["Consensus Rank", "Consensus Score", "score"],
                    ascending=[True, False, False],
                    inplace=True,
                )

                if council_res.get("chair_summary"):
                    with st.expander(
                        f"Investment Committee Verdict & Cross-API Debate Log (Chair: {council_res.get('chair_engine', '')})",
                        expanded=True,
                    ):
                        st.markdown(council_res["chair_summary"])
                        agent_cols = st.columns(len(council_res["agent_results"]))
                        for acol, ag in zip(agent_cols, council_res["agent_results"]):
                            with acol:
                                st.markdown(f"**{ag['label']}** (`{ag['model_used']}`)")
                                if ag.get("fallback_note"):
                                    st.warning(ag["fallback_note"])
                                st.caption(f"Pass 1 (Top 15): `{' > '.join(ag.get('initial_ranked_tickers', [])[:5])}`")
                                st.caption(f"Pass 2 (Top 5 / 10Y): `{' > '.join(ag.get('ranked_tickers', [])[:5])}`")
                                st.write(ag.get("peer_critique", ""))

            if is_etf_mode:
                f1, f2, f3, f4 = st.columns([2, 1.5, 1, 1])
                search_q = f1.text_input("Filter ETFs (e.g., Gold, S&P 500, UCITS, Nifty, Semiconductor)")
                all_bundles = [
                    "Broad Market Index",
                    "Gold & Commodities",
                    "Global UCITS (Ireland)",
                    "Sector / Thematic",
                    "Bonds & Cash Parking",
                    "⚠️ Leveraged / Inverse (2x/3x)",
                ]
                bundle_filter = f2.multiselect(
                    "Bundle Category",
                    all_bundles,
                    default=[b for b in all_bundles if "Leveraged" not in b],
                )
                tier_filter = f3.multiselect("Tiers", ["P1", "P2", "P3"], default=["P1", "P2", "P3"])
                min_score = f4.slider("Min Quant Score", 0, 100, 35)

                filtered = working_df[
                    working_df["Bundle Type"].isin(bundle_filter)
                    & working_df["tier"].isin(tier_filter)
                    & (working_df["score"] >= min_score)
                ]
            else:
                f1, f2, f3, f4 = st.columns([2, 1, 1, 1])
                search_q = f1.text_input("Filter by Ticker, Company, 5Y Track, or Signal (e.g., Compounder, Volume)")
                tier_filter = f2.multiselect("Priority Tiers", ["P1", "P2", "P3"], default=["P1", "P2"])
                horizon_filter = f3.multiselect(
                    "Horizon Fit",
                    [
                        "Both (Core + Swing)",
                        "Short-Term (1–6w)",
                        "Long-Term (1–3y+)",
                        "Balanced / Watch",
                        "Speculative",
                        "Speculative (5Y Crash)",
                    ],
                    default=[
                        "Both (Core + Swing)",
                        "Short-Term (1–6w)",
                        "Long-Term (1–3y+)",
                        "Balanced / Watch",
                        "Speculative",
                    ],
                )
                min_score = f4.slider("Minimum Quant Score", 0, 100, 40)

                filtered = working_df[
                    working_df["tier"].isin(tier_filter)
                    & working_df["Horizon Fit"].isin(horizon_filter)
                    & (working_df["score"] >= min_score)
                ]

            if search_q.strip():
                q = search_q.strip().upper()
                filtered = filtered[
                    filtered["DisplayTicker"].str.contains(q)
                    | filtered["Company"].str.upper().str.contains(q)
                    | filtered["Triggers"].str.upper().str.contains(q)
                    | filtered["RawTriggers"].str.upper().str.contains(q)
                    | filtered["structural_5y"].astype(str).str.upper().str.contains(q)
                    | filtered["Bundle Type"].str.upper().str.contains(q)
                ]

            if is_india_mode:
                filtered["Price (₹)"] = filtered["price_usd"].round(2)
                sized_df = allocate_india_capital(filtered, invest_inr, alloc_strategy)
                base_cols = [
                    "DisplayTicker", "Company", "Horizon Fit", "structural_5y", "tier", "score", "delta", "day_chg_pct",
                    "rel_vol", "rsi_14", "atr_pct", "Price (₹)", "Alloc (₹)", "Est. Shares", "Breakeven %",
                    "Triggers", "Top Headline"
                ]
            else:
                filtered["Price (INR)"] = filtered.apply(
                    lambda r: round(r["price_usd"], 2) if str(r["ticker"]).endswith(".NS") else round(r["price_usd"] * effective_fx, 0),
                    axis=1,
                )
                sized_df = allocate_us_capital(filtered, deployable_usd, alloc_strategy, brokerage_plan, fx_markup_pct)
                if (is_etf_mode or scan_choice == "all_global") and not sized_df.empty:
                    ns_mask = sized_df["ticker"].str.endswith(".NS")
                    sized_df.loc[ns_mask, "Est. Shares"] = (display_inr // sized_df.loc[ns_mask, "price_usd"]).astype(int)
                    sized_df.loc[ns_mask, "Est. Fees ($)"] = 0.0
                    sized_df.loc[ns_mask, "Breakeven %"] = 0.24

                lead_cat_col = "Bundle Type" if is_etf_mode else "Horizon Fit"
                base_cols = [
                    "DisplayTicker", "Company", lead_cat_col, "structural_5y", "tier", "score", "delta", "day_chg_pct",
                    "rel_vol", "rsi_14", "atr_pct", "price_usd", "Price (INR)", "Alloc ($)", "Est. Fees ($)",
                    "Est. Shares", "Breakeven %", "Triggers"
                ]

            if mp_ready:
                display_cols = (
                    ["Consensus Rank", "DisplayTicker", "Company", "Agreement", "Crowd Regime", "Consensus Score", "Avg LLM Rank"]
                    + [c for c in base_cols if c not in ("DisplayTicker", "Company")]
                )
            else:
                display_cols = base_cols

            if highlight_tickers:
                display_cols.insert(2, "Tag")

            col_cfg = {
                "Consensus Rank": st.column_config.NumberColumn("AI Rank", format="#%d"),
                "Agreement": st.column_config.TextColumn("Council Vote"),
                "Crowd Regime": st.column_config.TextColumn("Crowd Regime"),
                "Consensus Score": st.column_config.NumberColumn("Consensus", format="%.1f"),
                "Avg LLM Rank": st.column_config.NumberColumn("Avg Rank", format="%.2f"),
                "DisplayTicker": st.column_config.TextColumn("NSE Symbol" if is_india_mode else "Ticker"),
                "Company": st.column_config.TextColumn("Company Name" if is_india_mode else "Fund / Company Name"),
                "Bundle Type": st.column_config.TextColumn("Bundle Type"),
                "Horizon Fit": st.column_config.TextColumn("Horizon Fit"),
                "structural_5y": st.column_config.TextColumn("5Y Track", width="medium"),
                "tier": st.column_config.TextColumn("Tier"),
                "score": st.column_config.NumberColumn("Quant", format="%d"),
                "delta": st.column_config.NumberColumn("Δ", format="%+d"),
                "day_chg_pct": st.column_config.NumberColumn("Day %", format="%+.2f%%"),
                "rel_vol": st.column_config.NumberColumn("RelVol", format="%.2fx"),
                "rsi_14": st.column_config.NumberColumn("RSI", format="%.1f"),
                "atr_pct": st.column_config.NumberColumn("ATR %", format="%.1f%%"),
                "Price (₹)": st.column_config.NumberColumn("Price (₹)", format="₹%,.2f"),
                "Alloc (₹)": st.column_config.NumberColumn("Suggested (₹)", format="₹%,.0f"),
                "price_usd": st.column_config.NumberColumn("Quote", format="%.2f"),
                "Price (INR)": st.column_config.NumberColumn("Price (₹)", format="₹%,.0f"),
                "Alloc ($)": st.column_config.NumberColumn("Suggested ($)", format="$%.2f"),
                "Est. Fees ($)": st.column_config.NumberColumn("Entry Fee ($)", format="$%.2f"),
                "Est. Shares": st.column_config.NumberColumn("Whole Qty" if is_india_mode else "Est. Qty", format="%d" if is_india_mode else "%.4f"),
                "Breakeven %": st.column_config.NumberColumn("Breakeven", format="+%.2f%%"),
            }

            h_left, h_right = st.columns([3, 1])
            mode_tag = "Multi-Pass Consensus" if mp_ready else "Python Quant"
            h_left.subheader(f"Ranked Opportunities — {mode_tag} ({len(sized_df)} matching)")
            csv_bytes = sized_df[display_cols].to_csv(index=False).encode("utf-8")
            h_right.download_button(
                "Download Ranked CSV",
                data=csv_bytes,
                file_name=f"stocks_scan_{data['market_code'].lower()}_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                mime="text/csv",
            )

            st.dataframe(sized_df[display_cols], width="stretch", hide_index=True, column_config=col_cfg)

            # --- SIDE-BY-SIDE COMPARISON & AI BRIEF ---
            st.divider()
            st.subheader("Compare & Generate Catalyst Brief")
            default_picks = sized_df["DisplayTicker"].head(3).tolist()
            selected_tickers = st.multiselect(
                "Select up to 4 picks to compare side-by-side:",
                working_df["DisplayTicker"].tolist(),
                default=default_picks,
                max_selections=4,
            )

            if selected_tickers:
                active_router = get_router(
                    mode=llm_mode,
                    forced_model=None if chosen_model == "auto (cascade)" else chosen_model,
                )
                if "brief_cache" not in st.session_state:
                    st.session_state["brief_cache"] = {}

                sub_df = working_df[working_df["DisplayTicker"].isin(selected_tickers)].copy()
                if is_india_mode:
                    sub_df["Price (₹)"] = sub_df["price_usd"].round(2)
                    comp_df = allocate_india_capital(sub_df, invest_inr, alloc_strategy)
                else:
                    sub_df["Price (INR)"] = sub_df.apply(
                        lambda r: round(r["price_usd"], 2) if str(r["ticker"]).endswith(".NS") else round(r["price_usd"] * effective_fx, 0),
                        axis=1,
                    )
                    comp_df = allocate_us_capital(sub_df, deployable_usd, alloc_strategy, brokerage_plan, fx_markup_pct)
                    if not comp_df.empty:
                        ns_c_mask = comp_df["ticker"].str.endswith(".NS")
                        comp_df.loc[ns_c_mask, "Est. Shares"] = (display_inr // comp_df.loc[ns_c_mask, "price_usd"]).astype(int)
                        comp_df.loc[ns_c_mask, "Est. Fees ($)"] = 0.0
                        comp_df.loc[ns_c_mask, "Breakeven %"] = 0.24

                cols = st.columns(len(comp_df))
                for col, (_, row) in zip(cols, comp_df.iterrows()):
                    sym_clean = row["DisplayTicker"]
                    raw_sym = row["ticker"]
                    row_is_ns = str(raw_sym).endswith(".NS")
                    atr_val = float(row.get("atr_14", 0.0))
                    stop_price = max(0.01, round(float(row["price_usd"]) - (1.5 * atr_val), 2))
                    fx_mult = 1.0 if row_is_ns else effective_fx
                    qty_val = int(display_inr // float(row["price_usd"])) if (row_is_ns and not is_india_mode) else float(row["Est. Shares"])
                    risk_inr = round((float(row["price_usd"]) - stop_price) * qty_val * fx_mult, 0)

                    with col:
                        if mp_ready and row.get("Consensus Rank", 999) < 999:
                            st.markdown(
                                f"### #{int(row['Consensus Rank'])} {sym_clean} "
                                f"(`{row['Agreement']}` • Quant {row['score']}/100)"
                            )
                        else:
                            st.markdown(f"### {sym_clean} (`{row['tier']}` • {row['score']}/100)")

                        badge_line = f"**{row['Company']}**"
                        if is_etf_mode:
                            badge_line += f" • `{row['Bundle Type']}`"
                        badge_line += f" • **{row['Horizon Fit']}**"
                        st.caption(badge_line)

                        if row_is_ns:
                            st.write(f"**Price:** `₹{row['price_usd']:,.2f}` | **Breakeven:** `+{row['Breakeven %']:.2f}%`")
                            st.write(f"**Suggested Allocation:** `₹{display_inr:,.0f}` → **`{int(qty_val)}` whole shares**")
                            st.write(f"**1.5× ATR Stop:** `₹{stop_price:,.2f}` (**1R Risk:** `₹{risk_inr:,.0f}`)")
                        else:
                            st.write(f"**Price:** `${row['price_usd']}` (~₹{row['Price (INR)']:,.0f}) | **Breakeven:** `+{row['Breakeven %']:.2f}%`")
                            st.write(
                                f"**Suggested Allocation:** `${row['Alloc ($)']:.2f}` "
                                f"(Fee `${row['Est. Fees ($)']:.2f}`) → **`{row['Est. Shares']:.4f}` shares**"
                            )
                            st.write(f"**1.5× ATR Stop:** `${stop_price:.2f}` (**1R Risk:** `~₹{risk_inr:,.0f}`)")

                        st.write(
                            f"**Day:** `{row['day_chg_pct']:+.2f}%` | **RelVol:** `{row['rel_vol']}x` | "
                            f"**RSI:** `{row['rsi_14']}` | **ATR:** `{row['atr_pct']}%`"
                        )
                        if row.get("structural_5y") and row.get("structural_5y") != "N/A":
                            st.caption(f"**5Y Track:** {row['structural_5y']} • **Signals:** {row['Triggers']}")
                        else:
                            st.caption(f"**Signals:** {row['Triggers']}")

                        spark_df = data["sparklines"].get(raw_sym)
                        if spark_df is not None and not spark_df.empty:
                            st.line_chart(
                                spark_df,
                                y=["Close", "50-DMA"],
                                color=["#00D4AA", "#FFA500"],
                                height=150,
                            )

                        if mp_ready and row.get("Consensus Thesis"):
                            regime_line = f"**Crowd Regime:** `{row['Crowd Regime']}`\n\n" if row.get("Crowd Regime") else ""
                            st.success(
                                f"{regime_line}"
                                f"**Council Thesis:** {row['Consensus Thesis']}\n\n"
                                f"**Primary Risk:** {row.get('Key Risk Flag', '')}"
                            )
                        else:
                            brief_key = (raw_sym, int(row["score"]), llm_mode, chosen_model)
                            if brief_key not in st.session_state["brief_cache"]:
                                st.session_state["brief_cache"][brief_key] = active_router.summarize_stock(row.to_dict())
                            summary_md, engine_used = st.session_state["brief_cache"][brief_key]
                            st.info(f"{summary_md}\n\n*Engine: `{engine_used}`*")

                        lg_c1, lg_c2 = st.columns(2)
                        save_status_choice = lg_c1.selectbox(
                            "Log As",
                            ["WATCHING", "INVESTED"],
                            format_func=lambda s: "👀 Watchlist" if s == "WATCHING" else "💰 Invested",
                            key=f"wl_st_{raw_sym}",
                            label_visibility="collapsed",
                        )
                        default_slv = 1 if ("Long-Term" in str(row.get("Horizon Fit", "")) or infer_default_sleeve(raw_sym, str(row["Company"])) == "CORE_LONG") else 0
                        save_sleeve_choice = lg_c2.selectbox(
                            "Sleeve",
                            ["SHORT_TERM", "CORE_LONG"],
                            index=default_slv,
                            format_func=lambda s: "⚡ Short-Term (1–6w)" if s == "SHORT_TERM" else "🏛️ Core (1–3y+)",
                            key=f"wl_slv_{raw_sym}",
                            label_visibility="collapsed",
                        )

                        b1, b2 = st.columns(2)
                        with b1:
                            if row_is_ns:
                                st.link_button("Screener / NSE", f"https://www.screener.in/company/{sym_clean}/", width="stretch")
                            elif sym_clean.endswith(".L"):
                                ucits_slug = sym_clean[:-2].lower()
                                st.link_button("INDmoney UCITS", f"https://www.indmoney.com/ucits/{ucits_slug}", width="stretch")
                            else:
                                st.link_button(
                                    "INDmoney",
                                    f"https://www.indmoney.com/us-stocks/{sym_clean.lower()}-share-price",
                                    width="stretch",
                                )
                        with b2:
                            if st.button("Log Position", key=f"wl_{raw_sym}", width="stretch"):
                                conn = init_db()
                                note_prefix = (
                                    f"[Council #{int(row['Consensus Rank'])} • {row['Agreement']}]"
                                    if (mp_ready and row.get("Consensus Rank", 999) < 999)
                                    else f"[{row['Bundle Type'] if is_etf_mode else row['Horizon Fit']}]"
                                )
                                add_to_watchlist(
                                    conn=conn,
                                    market="IN" if row_is_ns else "US",
                                    ticker=raw_sym,
                                    company=row["Company"],
                                    entry_price=float(row["price_usd"]),
                                    entry_fx=1.0 if row_is_ns else float(effective_fx),
                                    shares=float(qty_val),
                                    entry_score=int(row["score"]),
                                    notes=f"{note_prefix} {row['Triggers']}",
                                    status=save_status_choice,
                                    sleeve_horizon=save_sleeve_choice,
                                    stop_price=float(stop_price),
                                    breakeven_pct=float(row["Breakeven %"]),
                                )
                                tag_txt = "Active Investments" if save_status_choice == "INVESTED" else "Watchlist"
                                st.toast(f"Logged {sym_clean} to {tag_txt} ({save_sleeve_choice})!")

    with tab_watchlist:
        wl_h1, wl_h2, wl_h3 = st.columns([2.4, 1.1, 1.3])
        wl_h1.subheader("Investments, Watchlist & Rotation Routine")
        if wl_h2.button("🔄 Run Check Now", type="primary", width="stretch"):
            with st.spinner("Checking live prices, stops, review dates & generating reassessment..."):
                mon_res = run_portfolio_monitor(use_llm=True, notify=False)
                st.session_state["last_monitor_run"] = mon_res
            st.toast(f"Checked {mon_res['checked']} active positions • {len(mon_res['alerts'])} alert(s).")
            st.rerun()

        with wl_h3.popover("⏰ Reminders & Webhooks", width="stretch"):
            st.caption("Scheduled market checks (**4:15 PM IST** NSE & **9:30 PM IST** US):")
            if st.button("Enable Desktop Reminders", width="stretch"):
                ok_t, msg_t = install_windows_reminders()
                (st.success if ok_t else st.error)(msg_t)
            if st.button("Disable Reminders", width="stretch"):
                ok_t, msg_t = remove_windows_reminders()
                st.info(msg_t)

            st.divider()
            st.caption("Ephemeral Supabase Inbox Drainer (`telegram_receipt_bridge.py`):")
            if st.button("📲 Enable Cloud Inbox Drainer", width="stretch"):
                ok_b, msg_b = install_telegram_bridge_task()
                (st.success if ok_b else st.error)(msg_b)
            if st.button("⏹ Stop Cloud Inbox Drainer", width="stretch"):
                ok_b, msg_b = remove_telegram_bridge_task()
                st.info(msg_b)
            if st.button("🧹 Drain Cloud Inbox Now", width="stretch"):
                d_now = drain_supabase_inbox(init_db())
                real_now = [m for m in d_now if not m.startswith("⚠️")]
                err_now = [m for m in d_now if m.startswith("⚠️")]
                if err_now:
                    st.error("\n".join(err_now))
                elif real_now:
                    get_quick_watchlist_quotes.clear()
                    st.success(f"Synced & wiped {len(real_now)} item(s)!")
                    st.rerun()
                else:
                    st.info("Cloud inbox is empty (0 rows).")

            st.divider()
            if st.button("🔔 Send Test Alert (TG + Discord)", width="stretch"):
                res_wh = notify_all_channels(
                    title="✅ Stocks-Analyzer Webhook Connected",
                    body="Telegram Edge Function, Ephemeral Supabase Inbox, and Discord mirror are active.",
                    is_alert=False,
                )
                st.caption(f"Telegram: `{res_wh.get('telegram')}` • Discord: `{res_wh.get('discord')}`")

        # --- MANUAL EXISTING-HOLDING ENTRY + AI SCREENSHOT AUDIT & SYNC ---
        with st.expander("➕ Add Existing Holding / Scan Screenshot to Verify", expanded=True):
            rc_up_col, rc_btn_col = st.columns([2.6, 1.2])
            receipt_img = rc_up_col.file_uploader(
                "📸 Scan Broker Screenshot (Order Receipt, Mixed Orders List, OR Holdings Portfolio Screen)",
                type=["png", "jpg", "jpeg", "webp"],
                key="manual_receipt_uploader",
            )
            rc_btn_col.write("")
            if receipt_img is not None and rc_btn_col.button(
                "✨ Scan & Cross-Verify",
                type="secondary",
                width="stretch",
                key="btn_parse_receipt",
            ):
                with st.spinner("Analyzing screenshot & cross-checking database..."):
                    parsed_bundle, rc_engine = parse_broker_screenshot(
                        receipt_img.getvalue(),
                        mime_type=receipt_img.type or "image/png",
                    )
                if not parsed_bundle or not parsed_bundle.get("items"):
                    st.error(rc_engine)
                else:
                    st.session_state["parsed_bundle_preview"] = (parsed_bundle, rc_engine)
                    if parsed_bundle["doc_type"] == "ORDER" and len(parsed_bundle["items"]) == 1:
                        first_it = parsed_bundle["items"][0]
                        st.session_state["manual_mkt_sel"] = first_it["market"]
                        st.session_state["manual_tkr_in"] = first_it["ticker"]
                        st.session_state["manual_comp_in"] = first_it["company"]
                        st.session_state["manual_slv_in"] = first_it["suggested_sleeve"]
                        st.session_state["manual_status_in"] = (
                            "INVESTED" if first_it["order_status"] == "EXECUTED" else "WATCHING"
                        )
                        st.session_state["manual_calc_mode"] = "Per-Share Buy Price"
                        if first_it["market"] == "IN":
                            st.session_state["manual_qty_inr"] = max(1, int(round(first_it["shares"])))
                            st.session_state["manual_px_inr"] = float(first_it["avg_price"])
                        else:
                            st.session_state["manual_qty_usd"] = float(first_it["shares"])
                            st.session_state["manual_px_usd"] = float(first_it["avg_price"])
                        if first_it["trade_date"]:
                            st.session_state["manual_dt_in"] = first_it["trade_date"]
                        st.session_state["manual_notes_in"] = (
                            f"[AI Receipt • {first_it['order_status']}] "
                            f"Val {first_it['order_value']} + Charges {first_it['charges']}"
                        )
                    st.rerun()

            if "parsed_bundle_preview" in st.session_state:
                p_bundle, p_eng = st.session_state["parsed_bundle_preview"]
                conn_chk = init_db()
                cur_wl = get_watchlist(conn_chk)
                inv_lookup = {}
                if not cur_wl.empty:
                    for _, wr in cur_wl[cur_wl["status"] == "INVESTED"].iterrows():
                        inv_lookup[str(wr["ticker"]).replace(".NS", "").upper()] = wr

                diff_rows = []
                for it in p_bundle["items"]:
                    sym_u = it["ticker"].upper()
                    db_match = inv_lookup.get(sym_u)
                    if it["order_status"] == "PENDING":
                        status_lbl = f"⏳ Pending → Watchlist ({it['trade_date'] or 'queued'})"
                        db_qty_s = f"{float(db_match['shares'] or 0.0):g}" if db_match is not None else "—"
                        db_px_s = f"{float(db_match['entry_price'] or 0.0):.4f}" if db_match is not None else "—"
                    elif db_match is None:
                        status_lbl = "🆕 New Ticker"
                        db_qty_s, db_px_s = "—", "—"
                    else:
                        db_q = float(db_match["shares"] or 0.0)
                        db_p = float(db_match["entry_price"] or 0.0)
                        db_qty_s = f"{db_q:g}"
                        db_px_s = f"{db_p:.4f}"
                        if p_bundle["doc_type"] == "HOLDINGS":
                            if abs(db_q - it["shares"]) <= 1e-4 and abs(db_p - it["avg_price"]) <= 0.01:
                                status_lbl = "✅ Exact Match"
                            else:
                                status_lbl = "⚠️ Off — Needs Sync"
                        else:
                            lots_existing = get_position_lots(conn_chk, int(db_match["id"]))
                            dt_match = next((l for l in lots_existing if l["buy_date"] == it["trade_date"]), None)
                            if dt_match:
                                if abs(dt_match["remaining_qty"] - it["shares"]) <= 1e-4 and abs(dt_match["buy_price"] - it["avg_price"]) <= 0.01:
                                    status_lbl = f"✅ Verified ({it['trade_date']})"
                                else:
                                    status_lbl = f"⚠️ Fix/Merge {it['trade_date']} Lot"
                            else:
                                status_lbl = f"➕ New Date Lot ({it['trade_date'] or 'today'})"

                    diff_rows.append({
                        "Ticker": sym_u,
                        "State": it["order_status"],
                        "Market": it["market"],
                        "Date": it["trade_date"] or "—",
                        "DB Total Qty": db_qty_s,
                        "Screenshot Qty": f"{it['shares']:g}",
                        "DB Avg Price": db_px_s,
                        "Screenshot Price": f"{it['avg_price']:.4f}",
                        "Audit Status": status_lbl,
                    })

                st.markdown(f"**📸 Screenshot Cross-Verification (`{p_bundle['doc_type']}` via `{p_eng}`):**")
                st.dataframe(pd.DataFrame(diff_rows), width="stretch", hide_index=True)

                sync_c1, sync_c2 = st.columns([2.2, 1.2])
                if p_bundle["doc_type"] == "ORDER":
                    sync_c1.caption("Executed orders verify/merge by date; Pending orders route safely to Watchlist without inflating shares.")
                else:
                    sync_c1.caption("Holdings snapshot: updates drifted total `Qty` and `Avg Price` in-place without deleting history.")

                if sync_c2.button("🔄 Apply Date-Aware Sync", type="primary", width="stretch", key="btn_sync_sc_diff"):
                    sync_logs = []
                    for it in p_bundle["items"]:
                        is_in_it = it["market"] == "IN"
                        db_tkr_it = f"{it['ticker']}.NS" if is_in_it else it["ticker"]
                        eff_fx_it = 1.0 if is_in_it else float(effective_fx)
                        be_it = 0.24 if is_in_it else round((fx_markup_pct * 2.0) + 0.60, 2)
                        dt_it = it["trade_date"] or datetime.now().strftime("%Y-%m-%d")

                        if it["order_status"] == "PENDING":
                            add_to_watchlist(
                                conn=conn_chk,
                                market=it["market"],
                                ticker=db_tkr_it,
                                company=it["company"],
                                entry_price=it["avg_price"],
                                entry_fx=eff_fx_it,
                                shares=it["shares"],
                                entry_score=50,
                                notes=f"[Pending Limit Order • {dt_it}] {it['notes']}".strip(),
                                status="WATCHING",
                                sleeve_horizon=it["suggested_sleeve"],
                                stop_price=round(it["avg_price"] * (0.85 if it["suggested_sleeve"] == "CORE_LONG" else 0.94), 2),
                                breakeven_pct=be_it,
                                added_date=dt_it,
                            )
                            sync_logs.append(f"⏳ Queued pending `{db_tkr_it}` ({it['shares']:g} qty @ {it['avg_price']:.2f}) to Watchlist")
                        elif p_bundle["doc_type"] == "HOLDINGS":
                            _, msg_s = reconcile_position_from_snapshot(
                                conn=conn_chk,
                                market=it["market"],
                                ticker=db_tkr_it,
                                company=it["company"],
                                true_shares=it["shares"],
                                true_avg_price=it["avg_price"],
                                entry_fx=eff_fx_it,
                                sleeve_horizon=it["suggested_sleeve"],
                                breakeven_pct=be_it,
                            )
                            sync_logs.append(msg_s)
                        else:
                            _, msg_s = reconcile_order_by_date(
                                conn=conn_chk,
                                market=it["market"],
                                ticker=db_tkr_it,
                                company=it["company"],
                                trade_date=dt_it,
                                shares=it["shares"],
                                avg_price=it["avg_price"],
                                entry_fx=eff_fx_it,
                                sleeve_horizon=it["suggested_sleeve"],
                                breakeven_pct=be_it,
                            )
                            sync_logs.append(msg_s)

                    st.session_state.pop("parsed_bundle_preview", None)
                    notify_all_channels(
                        title="🔄 Portfolio Cross-Verified via Screenshot",
                        body="\n".join(f"• {x}" for x in sync_logs),
                        is_alert=False,
                    )
                    st.toast("Synced holdings with screenshot!")
                    st.rerun()

            mf1, mf2, mf3, mf4 = st.columns([1.2, 1.8, 1.1, 1.0])
            m_market_in = mf3.selectbox(
                "Market",
                ["US", "IN"],
                index=1 if is_india_mode else 0,
                format_func=lambda m: "🇺🇸 US / Global UCITS ($)" if m == "US" else "🇮🇳 India NSE (₹)",
                key="manual_mkt_sel",
            )
            is_manual_in = m_market_in == "IN"


            m_ticker_in = mf1.text_input(
                "NSE Symbol" if is_manual_in else "Ticker (US / .L UCITS)",
                placeholder="e.g. NIFTYBEES" if is_manual_in else "e.g. AYA or IWDA.L",
                key="manual_tkr_in",
            )
            m_company_in = mf2.text_input(
                "Company / Fund Name (optional)",
                placeholder="Auto-fills ticker if blank",
                key="manual_comp_in",
            )
            m_status_in = mf4.selectbox(
                "Log As",
                ["INVESTED", "WATCHING"],
                format_func=lambda s: "💰 Invested" if s == "INVESTED" else "👀 Watchlist",
                key="manual_status_in",
            )

            calc_mode = st.radio(
                "Amount Entry Mode",
                ["Total Order Value (Auto-Calc Per-Share)", "Per-Share Buy Price"],
                horizontal=True,
                key="manual_calc_mode",
            )
            use_total_mode = calc_mode.startswith("Total Order")

            mf5, mf6, mf7, mf8 = st.columns([1.05, 1.0, 1.1, 1.0])
            if is_manual_in:
                m_shares_in = mf6.number_input(
                    "Whole Shares (NSE)",
                    min_value=1,
                    value=1,
                    step=1,
                    key="manual_qty_inr",
                )
                if use_total_mode:
                    m_total_in = mf5.number_input(
                        "Total Order Value (INR ₹)",
                        min_value=1.0,
                        value=2000.0,
                        step=50.0,
                        format="%.2f",
                        key="manual_tot_inr",
                    )
                    m_price_in = round(float(m_total_in) / max(1, int(m_shares_in)), 4)
                else:
                    m_price_in = mf5.number_input(
                        "Buy Price / Share (INR ₹)",
                        min_value=0.05,
                        value=500.0,
                        step=5.0,
                        format="%.2f",
                        key="manual_px_inr",
                    )
                mf7.text_input(
                    "Currency / FX",
                    value="INR (₹) • Direct (1.0)",
                    disabled=True,
                    key="manual_fx_locked_inr",
                )
                m_fx_in = 1.0
            else:
                m_shares_in = mf6.number_input(
                    "Fractional Shares",
                    min_value=0.0001,
                    value=1.6216,
                    step=0.1,
                    format="%.4f",
                    key="manual_qty_usd",
                )
                if use_total_mode:
                    m_total_in = mf5.number_input(
                        "Total Order Value (USD $)",
                        min_value=0.01,
                        value=38.09,
                        step=1.0,
                        format="%.2f",
                        key="manual_tot_usd",
                    )
                    m_price_in = round(float(m_total_in) / max(0.0001, float(m_shares_in)), 4)
                else:
                    m_price_in = mf5.number_input(
                        "Buy Price / Share (USD $)",
                        min_value=0.01,
                        value=23.49,
                        step=0.5,
                        format="%.2f",
                        key="manual_px_usd",
                    )
                safe_fx_default = (
                    float(effective_fx)
                    if float(effective_fx) >= 50.0
                    else (float(spot_fx) if float(spot_fx) >= 50.0 else 92.98)
                )
                m_fx_in = mf7.number_input(
                    "Entry USD/INR Rate",
                    min_value=50.0,
                    max_value=200.0,
                    value=safe_fx_default,
                    step=0.10,
                    format="%.2f",
                    key="manual_fx_usd",
                )


            m_sleeve_in = mf8.selectbox(
                "Sleeve",
                ["SHORT_TERM", "CORE_LONG"],
                format_func=lambda s: "⚡ Short-Term" if s == "SHORT_TERM" else "🏛️ Core Long",
                key="manual_slv_in",
            )

            mf9, mf10, mf11 = st.columns([1.1, 2.2, 1.1])
            m_date_in = mf9.text_input(
                "Purchase Date (YYYY-MM-DD)",
                value=datetime.now().strftime("%Y-%m-%d"),
                key="manual_dt_in",
            )
            m_notes_in = mf10.text_input(
                "Notes (optional)",
                placeholder="e.g. Existing INDmoney holding",
                key="manual_notes_in",
            )
            mf11.write("")
            save_manual_clicked = mf11.button(
                "Save Manual Position",
                type="primary",
                width="stretch",
                key="btn_save_manual_pos",
            )

            est_total_native = float(m_price_in) * float(m_shares_in)
            est_total_inr = est_total_native * float(m_fx_in)
            if is_manual_in:
                st.caption(
                    f"**Auto-Calc Preview:** `{int(m_shares_in)}` shares @ **`₹{float(m_price_in):,.4f}` / share** = "
                    f"**`₹{est_total_inr:,.2f}` INR** *(same ticker merges automatically into weighted avg)*"
                )
            else:
                st.caption(
                    f"**Auto-Calc Preview:** `{float(m_shares_in):.4f}` shares @ **`${float(m_price_in):,.4f}` / share** = "
                    f"**`${est_total_native:,.2f}` USD** (`~₹{est_total_inr:,.2f}` INR @ `₹{float(m_fx_in):.2f}/$`) *(same ticker merges automatically)*"
                )

            if save_manual_clicked:
                clean_raw_t = m_ticker_in.strip().upper()
                if not clean_raw_t:
                    st.error("Enter a ticker symbol first.")
                else:
                    if is_manual_in:
                        db_tkr = clean_raw_t if clean_raw_t.endswith(".NS") else f"{clean_raw_t}.NS"
                    else:
                        db_tkr = clean_raw_t[:-3] if clean_raw_t.endswith(".NS") else clean_raw_t

                    disp_comp = m_company_in.strip() or db_tkr.replace(".NS", "")
                    clean_dt = (
                        m_date_in.strip()
                        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", m_date_in.strip())
                        else datetime.now().strftime("%Y-%m-%d")
                    )
                    conn_m = init_db()
                    add_to_watchlist(
                        conn=conn_m,
                        market="IN" if is_manual_in else "US",
                        ticker=db_tkr,
                        company=disp_comp,
                        entry_price=float(m_price_in),
                        entry_fx=1.0 if is_manual_in else float(m_fx_in),
                        shares=float(m_shares_in),
                        entry_score=50,
                        notes=f"[Manual • {clean_dt}] {m_notes_in.strip()}".strip(),
                        status=m_status_in,
                        sleeve_horizon=m_sleeve_in,
                        stop_price=round(float(m_price_in) * (0.94 if m_sleeve_in == "SHORT_TERM" else 0.85), 2),
                        breakeven_pct=0.24 if is_manual_in else round((fx_markup_pct * 2.0) + 0.60, 2),
                        added_date=clean_dt,
                    )
                    st.session_state.pop("parsed_bundle_preview", None)
                    curr_sym = "₹" if is_manual_in else "$"
                    notify_all_channels(
                        title=f"📥 Position Logged: {db_tkr}",
                        body=f"• Status: `{m_status_in}` ({m_sleeve_in})\n• Lot: `{m_shares_in:g} qty @ {curr_sym}{m_price_in:.4f}`\n• Date: `{clean_dt}`",
                        is_alert=False,
                    )
                    st.toast(f"Saved {db_tkr} @ {m_price_in:.4f} ({'INR' if is_manual_in else 'USD'})!")
                    st.rerun()

        conn = init_db()
        wl_df = get_watchlist(conn)
        if wl_df.empty:
            st.info(
                "No positions logged yet. Use **Add Existing Holding / Scan Screenshot** above or click "
                "**Log Position** on any comparison card in **Market Scanner**."
            )
        else:
            mon_prices = (st.session_state.get("last_monitor_run") or {}).get("prices", {})
            scan_prices = data["latest_prices"] if has_scan_data else quick_prices
            latest_map = {**scan_prices, **mon_prices}
            spot_now = _safe_float((st.session_state.get("last_monitor_run") or {}).get("spot_fx"), spot_fx)

            enriched_rows = []
            inv_cost_inr = 0.0
            inv_curr_inr = 0.0
            realized_total_inr = 0.0

            for _, w in wl_df.iterrows():
                row_id_int = int(_safe_float(w.get("id"), 0))
                tkr = _safe_str(w.get("ticker"))
                clean_sym = tkr.replace(".NS", "")
                mkt_str = _safe_str(w.get("market"), "US")
                is_in = mkt_str == "IN" or tkr.endswith(".NS")
                st_flag = _safe_str(w.get("status"), "WATCHING")
                slv_flag = _safe_str(w.get("sleeve_horizon"), "SHORT_TERM")
                added_dt_str = _safe_str(w.get("added_date"))
                entry_px = _safe_float(w.get("entry_price"), 0.0)
                shares = _safe_float(w.get("shares"), 0.0)
                entry_fx_val = 1.0 if is_in else _safe_float(w.get("entry_fx"), effective_fx)
                cur_px = _safe_float(latest_map.get(tkr), entry_px)
                stop_px = _safe_float(w.get("stop_price"), 0.0)
                peak_px = max(_safe_float(w.get("peak_price"), entry_px), cur_px)
                be_pct = _safe_float(w.get("breakeven_pct"), 0.24)
                realized_val = _safe_float(w.get("realized_pnl_inr"), 0.0)

                cost_inr = entry_px * shares * entry_fx_val
                curr_inr = cur_px * shares * (1.0 if is_in else spot_now)
                unreal_pnl_inr = curr_inr - cost_inr
                ret_pct = ((cur_px - entry_px) / entry_px * 100.0) if entry_px > 0 else 0.0

                if st_flag == "INVESTED" and row_id_int > 0:
                    fifo_info = get_fifo_ltcg_breakdown(conn, row_id_int, is_in, slv_flag)
                    ltcg_str = fifo_info["status_text"]
                    lot_cnt = int(fifo_info.get("lot_count", 1))
                else:
                    ltcg_str = _ltcg_status(added_dt_str, is_in, slv_flag)
                    lot_cnt = 1

                if st_flag == "INVESTED":
                    inv_cost_inr += cost_inr
                    inv_curr_inr += curr_inr
                elif st_flag == "CLOSED":
                    realized_total_inr += realized_val

                enriched_rows.append({
                    "ID": row_id_int,
                    "Status": st_flag,
                    "Sleeve": "Short-Term (1–6w)" if slv_flag == "SHORT_TERM" else "Core (1–3y+)",
                    "_sleeve_raw": slv_flag,
                    "_lot_count": lot_cnt,
                    "_entry_fx_raw": entry_fx_val,
                    "_stop_raw": stop_px,
                    "Date": added_dt_str,
                    "LTCG Guard": ltcg_str,
                    "Market": mkt_str,
                    "ticker": tkr,
                    "Symbol": clean_sym,
                    "Company": _safe_str(w.get("company"), clean_sym),
                    "Entry Price": round(entry_px, 2),
                    "Live Price": round(cur_px, 2),
                    "Stop / Peak": f"{stop_px:.2f} / {peak_px:.2f}",
                    "Return %": round(ret_pct, 2),
                    "Breakeven %": round(be_pct, 2),
                    "Qty": shares,
                    "Value (₹)": round(curr_inr, 0),
                    "Net P&L (₹)": round(unreal_pnl_inr, 0),
                    "Next Review": _safe_str(w.get("next_review_date")),
                    "Max Hold": _safe_str(w.get("target_exit_date"), "Open-Ended"),
                    "Alert": _safe_str(w.get("alert_status"), "OK"),
                    "Alert Note": _safe_str(w.get("alert_message")),
                    "Realized P&L (₹)": round(realized_val, 0),
                    "Exit Date": _safe_str(w.get("exit_date")),
                    "Notes": _safe_str(w.get("notes")),
                })

            full_pf = pd.DataFrame(enriched_rows)
            unreal_total_inr = inv_curr_inr - inv_cost_inr
            unreal_total_pct = ((unreal_total_inr / inv_cost_inr) * 100.0) if inv_cost_inr > 0 else 0.0
            alert_df = full_pf[(full_pf["Status"].isin(["WATCHING", "INVESTED"])) & (full_pf["Alert"] != "OK")]

            pm1, pm2, pm3, pm4 = st.columns(4)
            pm1.metric("Active Invested Capital", f"₹{inv_cost_inr:,.0f}")
            pm2.metric("Current Portfolio Value", f"₹{inv_curr_inr:,.0f}")
            pm3.metric("Unrealized P&L", f"₹{unreal_total_inr:+,.0f}", f"{unreal_total_pct:+.2f}%")
            pm4.metric("Realized P&L / Alerts", f"₹{realized_total_inr:+,.0f}", f"{len(alert_df)} action alert(s)")

            # --- FRESH CAPITAL ADVISOR: REINVEST IN WINNER vs. BUY NEW PICK ---
            if has_scan_data and not working_df.empty:
                inv_active = full_pf[full_pf["Status"] == "INVESTED"].copy()
                live_score_map = dict(zip(working_df["DisplayTicker"], working_df["score"]))
                live_rsi_map = dict(zip(working_df["DisplayTicker"], working_df["rsi_14"]))

                topup_candidates = []
                for _, pos in inv_active.iterrows():
                    sym = pos["Symbol"]
                    cur_sc = int(live_score_map.get(sym, 0))
                    cur_rsi = float(live_rsi_map.get(sym, 50.0))
                    ret_p = float(pos["Return %"])
                    be_p = float(pos["Breakeven %"])
                    if ret_p > be_p and cur_sc >= 65 and cur_rsi < 74.0 and pos["Alert"] == "OK":
                        topup_candidates.append((cur_sc, ret_p, pos))
                topup_candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)

                active_syms_all = set(full_pf[full_pf["Status"].isin(["WATCHING", "INVESTED"])]["Symbol"].tolist())
                unowned_df = working_df[~working_df["DisplayTicker"].isin(active_syms_all)]
                best_new_row = unowned_df.iloc[0] if not unowned_df.empty else None

                with st.container(border=True):
                    st.markdown(f"### 💡 Capital Deployment Advisor (Next `₹{display_inr:,.0f}` Tranche)")
                    if topup_candidates:
                        best_sc, best_ret, best_pos = topup_candidates[0]
                        new_sc = int(best_new_row["score"]) if best_new_row is not None else 0
                        new_sym = str(best_new_row["DisplayTicker"]) if best_new_row is not None else "—"

                        if best_new_row is None or (best_sc + 12) >= new_sc:
                            t_col1, t_col2 = st.columns([2.5, 1.2])
                            is_in_t = best_pos["Market"] == "IN" or str(best_pos["ticker"]).endswith(".NS")
                            fx_t = 1.0 if is_in_t else float(effective_fx)
                            live_px_t = float(best_pos["Live Price"])
                            add_shares = (
                                int(display_inr // live_px_t)
                                if is_in_t
                                else round((display_inr / fx_t) / max(0.01, live_px_t), 4)
                            )
                            old_shares = float(best_pos["Qty"])
                            old_entry = float(best_pos["Entry Price"])
                            tot_shares = old_shares + add_shares
                            new_avg_px = (
                                ((old_entry * old_shares) + (live_px_t * add_shares)) / tot_shares
                                if tot_shares > 0
                                else live_px_t
                            )
                            raised_stop = round(max(old_entry * 0.99, live_px_t * 0.94), 2)

                            t_col1.success(
                                f"**Verdict: Reinvest / Top Up `{best_pos['Symbol']}` ({best_pos['Company']})**\n\n"
                                f"Currently `{best_ret:+.2f}%` (above `{best_pos['Breakeven %']:.2f}%` breakeven) and still ranks "
                                f"**`{best_sc}/100`** in live scan. Adding `₹{display_inr:,.0f}` (`+{add_shares}` qty) updates avg cost to "
                                f"`{new_avg_px:.2f}` and raises trailing stop to `{raised_stop:.2f}` while logging a separate FIFO lot."
                            )
                            t_col2.write("")
                            if add_shares > 0 and t_col2.button(
                                f"➕ Top Up {best_pos['Symbol']}",
                                key=f"topup_{best_pos['ID']}",
                                type="primary",
                                width="stretch",
                            ):
                                add_to_watchlist(
                                    conn=conn,
                                    market="IN" if is_in_t else "US",
                                    ticker=str(best_pos["ticker"]),
                                    company=str(best_pos["Company"]),
                                    entry_price=live_px_t,
                                    entry_fx=fx_t,
                                    shares=float(add_shares),
                                    entry_score=best_sc,
                                    notes=f"Pyramided +{add_shares} qty @ {live_px_t:.2f}",
                                    status="INVESTED",
                                    sleeve_horizon=best_pos["_sleeve_raw"],
                                    stop_price=raised_stop,
                                    breakeven_pct=float(best_pos["Breakeven %"]),
                                )
                                st.toast(f"Topped up {best_pos['Symbol']} → {tot_shares} total qty (avg {new_avg_px:.2f})!")
                                st.rerun()
                        else:
                            st.info(
                                f"**Verdict: Open New Position in `{new_sym}` (`{new_sc}/100`) while Holding `{best_pos['Symbol']}` (`{best_sc}/100`)**\n\n"
                                f"`{new_sym}` outscores your best existing holding by `+{new_sc - best_sc}` points. Keep holding `{best_pos['Symbol']}` "
                                f"and deploy your fresh `₹{display_inr:,.0f}` into `{new_sym}` from the Market Scanner."
                            )
                    elif best_new_row is not None:
                        new_sym = str(best_new_row["DisplayTicker"])
                        new_sc = int(best_new_row["score"])
                        st.info(
                            f"**Verdict: Hold Existing Positions & Deploy Fresh Capital into `{new_sym}` (`{new_sc}/100`)**\n\n"
                            f"No active holding currently meets pyramid top-up rules (`Return > Breakeven` + `Live Quant ≥ 65`). "
                            f"Let existing holdings ride their stops and deploy your next `₹{display_inr:,.0f}` into `{new_sym}`."
                        )

            # --- ACTION & REASSESSMENT QUEUE ---
            if not alert_df.empty:
                st.markdown("### 🔔 Reassessment & Rotation Queue")
                active_syms = set(full_pf[full_pf["Status"].isin(["WATCHING", "INVESTED"])]["Symbol"].tolist())

                for _, al in alert_df.iterrows():
                    with st.container(border=True):
                        a_col1, a_col2 = st.columns([2.3, 1.5])
                        is_in_al = al["Market"] == "IN" or str(al["ticker"]).endswith(".NS")
                        est_exit_drag = 0.0012 if is_in_al else (fx_markup_pct / 100.0 + 0.0025)
                        freed_inr = max(0.0, round(float(al["Value (₹)"]) * (1.0 - est_exit_drag), 0))

                        replacement_row = None
                        if not working_df.empty:
                            cand_pool = working_df[~working_df["DisplayTicker"].isin(active_syms)].copy()
                            if al["_sleeve_raw"] == "CORE_LONG":
                                core_sub = cand_pool[cand_pool["Horizon Fit"].str.contains("Long-Term|Both", na=False)]
                                if not core_sub.empty:
                                    cand_pool = core_sub
                            else:
                                st_sub = cand_pool[cand_pool["Horizon Fit"].str.contains("Short-Term|Both", na=False)]
                                if not st_sub.empty:
                                    cand_pool = st_sub
                            if not cand_pool.empty:
                                replacement_row = cand_pool.iloc[0]

                        with a_col1:
                            st.markdown(
                                f"**`[{al['Alert']}]` {al['Company']} (`{al['Symbol']}`)** • "
                                f"`{al['Status']}` • `{al['Sleeve']}` • **LTCG:** `{al['LTCG Guard']}` • "
                                f"Return: `{al['Return %']:+.2f}%` (`₹{al['Net P&L (₹)']:+,.0f}`)"
                            )
                            st.warning(al["Alert Note"])

                            if replacement_row is not None:
                                rep_sym = str(replacement_row["DisplayTicker"])
                                rep_raw = str(replacement_row["ticker"])
                                rep_comp = str(replacement_row["Company"])
                                rep_sc = int(replacement_row["score"])
                                rep_is_ns = rep_raw.endswith(".NS")

                                if not rep_is_ns and freed_inr < 2500:
                                    st.info(
                                        f"**Next Step for `~₹{freed_inr:,.0f}` Freed Proceeds:** Below the `₹2,500` US FX-efficiency threshold — "
                                        f"park in **Nippon India ETF Liquid BeES (`LIQUIDBEES.NS`)** until your US tranche reaches `₹2,500+`, "
                                        f"then deploy into **{rep_comp} (`{rep_sym}`, Score `{rep_sc}/100`)**."
                                    )
                                else:
                                    st.success(
                                        f"**Recommended Rotation (`~₹{freed_inr:,.0f}` Freed Proceeds):** "
                                        f"Swap into **{rep_comp} (`{rep_sym}`)** — Quant `{rep_sc}/100` • `{replacement_row['Horizon Fit']}` • "
                                        f"5Y Track: `{replacement_row.get('structural_5y', 'N/A')}`"
                                    )

                        with a_col2:
                            if al["Status"] == "INVESTED" and float(al["Live Price"]) > float(al["_stop_raw"]):
                                trailed_stop = round(float(al["Live Price"]) * 0.90, 2)
                                if st.button(
                                    f"📈 Trail Stop → {trailed_stop:.2f}",
                                    key=f"trl_{al['ID']}",
                                    width="stretch",
                                ):
                                    conn.execute(
                                        "UPDATE watchlist SET stop_price = ?, peak_price = MAX(peak_price, ?) WHERE id = ?",
                                        (trailed_stop, float(al["Live Price"]), int(al["ID"])),
                                    )
                                    snooze_watchlist_review(conn, al["ID"], 7 if al["_sleeve_raw"] == "SHORT_TERM" else 30)
                                    st.toast(f"Trailed stop on {al['Symbol']} to {trailed_stop:.2f} & snoozed alert!")
                                    st.rerun()

                            if st.button("✅ Keep Holding (Snooze Review)", key=f"snz_{al['ID']}", width="stretch"):
                                snooze_watchlist_review(conn, al["ID"], 7 if al["_sleeve_raw"] == "SHORT_TERM" else 30)
                                st.toast(f"Snoozed {al['Symbol']} review for next cycle.")
                                st.rerun()

                            if replacement_row is not None and al["Status"] == "INVESTED":
                                rep_sym = str(replacement_row["DisplayTicker"])
                                rep_raw = str(replacement_row["ticker"])
                                rep_is_ns = rep_raw.endswith(".NS")
                                rep_px = float(replacement_row["price_usd"])
                                rep_fx = 1.0 if rep_is_ns else float(effective_fx)
                                rep_qty = int(freed_inr // rep_px) if rep_is_ns else round((freed_inr / rep_fx) / max(0.01, rep_px), 4)
                                rep_stop = max(0.01, round(rep_px - (1.5 * float(replacement_row.get("atr_14", rep_px * 0.025))), 2))
                                rep_be = 0.24 if rep_is_ns else round((fx_markup_pct * 2.0) + 0.60, 2)

                                if st.button(f"🔁 Swap → {rep_sym}", key=f"swp_{al['ID']}", type="primary", width="stretch"):
                                    pnl_closed = close_watchlist_position(
                                        conn,
                                        al["ID"],
                                        exit_price=float(al["Live Price"]),
                                        exit_fx=1.0 if is_in_al else float(spot_now),
                                        close_note=f"Rotated into {rep_sym}",
                                    )
                                    add_to_watchlist(
                                        conn=conn,
                                        market="IN" if rep_is_ns else "US",
                                        ticker=rep_raw,
                                        company=str(replacement_row["Company"]),
                                        entry_price=rep_px,
                                        entry_fx=rep_fx,
                                        shares=float(rep_qty),
                                        entry_score=int(replacement_row["score"]),
                                        notes=f"[Rotated from {al['Symbol']}] {replacement_row.get('Triggers', '')}",
                                        status="INVESTED",
                                        sleeve_horizon=al["_sleeve_raw"],
                                        stop_price=rep_stop,
                                        breakeven_pct=rep_be,
                                    )
                                    st.toast(f"Closed {al['Symbol']} (₹{pnl_closed:+,.0f}) & opened {rep_sym}!")
                                    st.rerun()

                            if st.button("🚪 Exit & Close Position", key=f"cls_{al['ID']}", width="stretch"):
                                pnl_closed = close_watchlist_position(
                                    conn,
                                    al["ID"],
                                    exit_price=float(al["Live Price"]),
                                    exit_fx=1.0 if is_in_al else float(spot_now),
                                    close_note="Closed from reassessment queue",
                                )
                                st.toast(f"Closed {al['Symbol']} • Realized P&L: ₹{pnl_closed:+,.0f}")
                                st.rerun()

            # --- THREE LIFECYCLE TABLES ---
            inv_df = full_pf[full_pf["Status"] == "INVESTED"]
            watch_df = full_pf[full_pf["Status"] == "WATCHING"]
            closed_df = full_pf[full_pf["Status"] == "CLOSED"]

            st.markdown("#### 💰 Active Investments (Live Card View)")
            if inv_df.empty:
                st.caption("No active investments logged yet. Promote a Watchlist pick below or add one above.")
            else:
                # 2-column responsive card grid (only INVESTED positions)
                inv_records = inv_df.to_dict(orient="records")
                for i in range(0, len(inv_records), 2):
                    row_cols = st.columns(2)
                    for col, r in zip(row_cols, inv_records[i : i + 2]):
                        rid = int(r["ID"])
                        tkr_raw = str(r["ticker"])
                        sym = str(r["Symbol"])
                        comp = str(r["Company"])
                        is_in_c = r["Market"] == "IN" or tkr_raw.endswith(".NS")
                        unit = "₹" if is_in_c else "$"
                        entry_px = float(r["Entry Price"])
                        live_px = float(r["Live Price"])
                        stop_px = float(r["_stop_raw"])
                        qty = float(r["Qty"])
                        ret_pct = float(r["Return %"])
                        pnl_inr = float(r["Net P&L (₹)"])
                        val_inr = float(r["Value (₹)"])
                        alert_flag = str(r["Alert"])

                        with col:
                            with st.container(border=True):
                                hdr_l, hdr_r = st.columns([2.2, 1.0])
                                hdr_l.markdown(f"### {sym}  \n**{comp}**")
                                badge_color = "🟢" if ret_pct >= 0 else "🔻"
                                hdr_r.metric(
                                    label=f"{r['Sleeve'].split()[0]}",
                                    value=f"{unit}{live_px:,.2f}",
                                    delta=f"{ret_pct:+.2f}%",
                                )

                                # Compact X-Y mini chart: 90D price if scan has sparkline, else Entry -> Stop -> Live bar/line
                                spark = (data.get("sparklines", {}) if has_scan_data else {}).get(tkr_raw)
                                if spark is not None and not spark.empty:
                                    chart_df = spark[["Close"]].copy()
                                    chart_df["Entry"] = entry_px
                                    if stop_px > 0:
                                        chart_df["Stop"] = stop_px
                                    st.line_chart(chart_df, height=130)
                                else:
                                    xy_df = pd.DataFrame(
                                        {
                                            "Price": [stop_px if stop_px > 0 else entry_px * 0.94, entry_px, live_px],
                                        },
                                        index=["Stop", "Entry", "Live"],
                                    )
                                    st.line_chart(xy_df, height=130)

                                st.caption(
                                    f"{badge_color} **Qty:** `{qty:g}` • **Avg:** `{unit}{entry_px:,.2f}` • "
                                    f"**Val:** `₹{val_inr:,.0f}` • **P&L:** `₹{pnl_inr:+,.0f}`  \n"
                                    f"**LTCG:** `{r['LTCG Guard']}` • **Stop:** `{unit}{stop_px:,.2f}`"
                                    + (f" • ⚠️ `{alert_flag}`" if alert_flag != "OK" else "")
                                )

                                # Card-scoped actions (never mixes CLOSED or WATCHING)
                                a1, a2, a3 = st.columns(3)
                                with a1.popover("✏️ Edit", width="stretch"):
                                    new_qty = st.number_input(
                                        "Shares",
                                        min_value=0.0001,
                                        value=max(0.0001, qty),
                                        format="%.4f" if not is_in_c else "%.0f",
                                        key=f"card_qty_{rid}",
                                    )
                                    new_px = st.number_input(
                                        f"Avg Price ({unit})",
                                        min_value=0.0001,
                                        value=max(0.0001, entry_px),
                                        format="%.4f",
                                        key=f"card_px_{rid}",
                                    )
                                    new_slv = st.selectbox(
                                        "Sleeve",
                                        ["SHORT_TERM", "CORE_LONG"],
                                        index=0 if r["_sleeve_raw"] == "SHORT_TERM" else 1,
                                        key=f"card_slv_{rid}",
                                    )
                                    new_dt = st.text_input("Buy Date", value=str(r["Date"]), key=f"card_dt_{rid}")
                                    if st.button("💾 Save", key=f"card_save_{rid}", type="primary", width="stretch"):
                                        edit_watchlist_position(
                                            conn=conn,
                                            row_id=rid,
                                            market=str(r["Market"]),
                                            ticker=tkr_raw,
                                            company=comp,
                                            entry_price=float(new_px),
                                            entry_fx=1.0 if is_in_c else max(1.0, float(r["_entry_fx_raw"])),
                                            shares=float(new_qty),
                                            sleeve_horizon=new_slv,
                                            added_date=new_dt,
                                            notes=str(r["Notes"]),
                                        )
                                        st.toast(f"Updated {sym}!")
                                        st.rerun()

                                with a2.popover("🚪 Sell", width="stretch"):
                                    s_qty = st.number_input(
                                        "Sell Qty",
                                        min_value=0.0001,
                                        max_value=max(0.0001, qty),
                                        value=max(0.0001, qty),
                                        format="%.4f" if not is_in_c else "%.0f",
                                        key=f"card_sq_{rid}",
                                    )
                                    s_px = st.number_input(
                                        f"Exit Price ({unit})",
                                        min_value=0.0001,
                                        value=max(0.0001, live_px),
                                        format="%.4f",
                                        key=f"card_spx_{rid}",
                                    )
                                    s_dt = st.text_input(
                                        "Exit Date",
                                        value=datetime.now().strftime("%Y-%m-%d"),
                                        key=f"card_sdt_{rid}",
                                    )
                                    if st.button("Confirm Sale", key=f"card_sell_{rid}", type="primary", width="stretch"):
                                        pnl_c = close_watchlist_position(
                                            conn=conn,
                                            row_id=rid,
                                            exit_price=float(s_px),
                                            exit_fx=1.0 if is_in_c else float(spot_now),
                                            close_note=f"Sold via card ({s_qty:g} @ {s_px:.2f})",
                                            sell_qty=float(s_qty),
                                            exit_date=s_dt,
                                        )
                                        st.toast(f"Sold {sym} • Realized P&L: ₹{pnl_c:+,.0f}")
                                        st.rerun()

                                with a3.popover("🗑️ Delete", width="stretch"):
                                    st.warning(f"Permanently delete **{sym}** (`{qty:g}` sh)?")
                                    if st.button("Confirm Delete", key=f"card_del_{rid}", width="stretch"):
                                        remove_from_watchlist(conn, rid)
                                        st.toast(f"Deleted {sym} from Active Investments.")
                                        st.rerun()


            st.markdown("#### 👀 Paper Watchlist (Tracking Before Deployment)")
            if watch_df.empty:
                st.caption("Paper watchlist is empty.")
            else:
                w_cols = [
                    "Symbol", "Company", "Sleeve", "Market", "Entry Price", "Live Price",
                    "Return %", "Next Review", "Alert", "Notes"
                ]
                st.dataframe(watch_df[w_cols], width="stretch", hide_index=True)

                prom_map = {
                    f"#{r['ID']} {r['Symbol']} ({r['Company']} • Live {r['Live Price']})": r
                    for _, r in watch_df.iterrows()
                }
                p_c1, p_c2, p_c3, p_c4 = st.columns([2.2, 1.0, 1.0, 1.1])
                sel_prom = p_c1.selectbox("Promote Watchlist Pick to Active Investment:", list(prom_map.keys()))
                p_row = prom_map[sel_prom]
                prom_cap_inr = p_c2.number_input("Invested Amount (₹)", min_value=100.0, value=float(display_inr), step=500.0)
                prom_slv = p_c3.selectbox(
                    "Horizon Sleeve",
                    ["SHORT_TERM", "CORE_LONG"],
                    index=0 if p_row["_sleeve_raw"] == "SHORT_TERM" else 1,
                    format_func=lambda s: "Short-Term" if s == "SHORT_TERM" else "Core Long",
                )
                p_c4.write("")
                if p_c4.button("💰 Mark as Invested", width="stretch"):
                    is_in_p = p_row["Market"] == "IN" or str(p_row["ticker"]).endswith(".NS")
                    fx_p = 1.0 if is_in_p else float(effective_fx)
                    px_p = float(p_row["Live Price"])
                    qty_p = int(prom_cap_inr // px_p) if is_in_p else round((prom_cap_inr / fx_p) / max(0.01, px_p), 4)
                    promote_to_invested(
                        conn,
                        row_id=int(p_row["ID"]),
                        actual_price=px_p,
                        actual_fx=fx_p,
                        actual_shares=float(qty_p),
                        sleeve_horizon=prom_slv,
                        stop_price=round(px_p * (0.94 if prom_slv == "SHORT_TERM" else 0.85), 2),
                        breakeven_pct=float(p_row["Breakeven %"]),
                    )
                    st.toast(f"Moved {p_row['Symbol']} to Active Investments!")
                    st.rerun()

            if not closed_df.empty:
                with st.expander(f"📜 Closed & Rotated Trade History ({len(closed_df)} completed)", expanded=False):
                    c_cols = [
                        "Date", "Exit Date", "Symbol", "Company", "Sleeve", "Entry Price",
                        "Live Price", "Qty", "Realized P&L (₹)", "Notes"
                    ]
                    st.dataframe(closed_df[c_cols], width="stretch", hide_index=True)

            # --- UNDO LAST MERGED LOT / EDIT MISFILED POSITION / PARTIAL FIFO SELL ---
            open_pf = full_pf[full_pf["Status"].isin(["INVESTED", "WATCHING"])]
            if not open_pf.empty:
                with st.expander("🛠️ Undo Last Merged Entry, Edit Position, or Partial FIFO Exit", expanded=False):
                    pos_options = {
                        f"#{r['ID']} [{r['Status']}] {r['Symbol']} — {r['Qty']:g} qty @ {r['Entry Price']} ({r['_lot_count']} lot{'s' if r['_lot_count'] > 1 else ''})": r
                        for _, r in open_pf.iterrows()
                    }
                    sel_edit_label = st.selectbox(
                        "Select position to manage:",
                        list(pos_options.keys()),
                        key="edit_pos_selector",
                    )
                    edit_row = pos_options[sel_edit_label]
                    edit_id = int(edit_row["ID"])

                    lots_list = get_position_lots(conn, edit_id)
                    u_c1, u_c2 = st.columns([2.4, 1.2])
                    if len(lots_list) > 1:
                        last_l = lots_list[-1]
                        u_c1.info(
                            f"**{len(lots_list)} Merged Entries Found:** Latest entry is "
                            f"`+{last_l['remaining_qty']:g}` qty @ `{last_l['buy_price']:.2f}` (`{last_l['buy_date']}`). "
                            f"Click **Undo Last Entry** to remove just that batch and restore your prior average."
                        )
                        u_c2.write("")
                        if u_c2.button(
                            f"↩️ Undo Last Entry ({edit_row['Symbol']})",
                            key=f"btn_undo_lot_{edit_id}",
                            type="primary",
                            width="stretch",
                        ):
                            ok_u, msg_u = undo_last_lot(conn, edit_id)
                            if ok_u:
                                st.success(msg_u)
                                st.toast(msg_u)
                                st.rerun()
                            else:
                                st.warning(msg_u)
                    else:
                        u_c1.caption("Single entry position (no merged lots to undo). Edit fields below or record a partial/full exit.")

                    st.markdown("##### Edit Position Fields")
                    ed1, ed2, ed3, ed4 = st.columns([1.1, 1.8, 1.0, 1.0])
                    ed_mkt = ed3.selectbox(
                        "Market",
                        ["US", "IN"],
                        index=0 if edit_row["Market"] == "US" else 1,
                        key=f"ed_mkt_{edit_id}",
                    )
                    ed_is_in = ed_mkt == "IN"
                    ed_tkr = ed1.text_input("Ticker", value=str(edit_row["Symbol"]), key=f"ed_tkr_{edit_id}")
                    ed_comp = ed2.text_input("Company / Fund", value=str(edit_row["Company"]), key=f"ed_comp_{edit_id}")
                    ed_slv = ed4.selectbox(
                        "Sleeve",
                        ["SHORT_TERM", "CORE_LONG"],
                        index=0 if edit_row["_sleeve_raw"] == "SHORT_TERM" else 1,
                        key=f"ed_slv_{edit_id}",
                    )

                    ed5, ed6, ed7, ed8 = st.columns([1.0, 1.0, 1.0, 1.1])
                    ed_px = ed5.number_input(
                        "Avg Buy Price",
                        min_value=0.0001,
                        value=float(edit_row["Entry Price"]),
                        step=0.5,
                        format="%.4f",
                        key=f"ed_px_{edit_id}",
                    )
                    ed_qty = ed6.number_input(
                        "Total Shares",
                        min_value=0.0001,
                        value=float(edit_row["Qty"]),
                        step=0.1,
                        format="%.4f",
                        key=f"ed_qty_{edit_id}",
                    )
                    ed_fx = ed7.number_input(
                        "Entry USD/INR",
                        min_value=1.0,
                        max_value=200.0,
                        value=1.0 if ed_is_in else max(1.0, float(edit_row["_entry_fx_raw"])),
                        disabled=ed_is_in,
                        step=0.1,
                        format="%.2f",
                        key=f"ed_fx_{edit_id}",
                    )
                    ed_dt = ed8.text_input("Buy Date", value=str(edit_row["Date"]), key=f"ed_dt_{edit_id}")

                    ed_notes = st.text_input("Notes", value=str(edit_row["Notes"]), key=f"ed_notes_{edit_id}")
                    if st.button("💾 Save Position Edits", key=f"btn_save_ed_{edit_id}"):
                        edit_watchlist_position(
                            conn=conn,
                            row_id=edit_id,
                            market=ed_mkt,
                            ticker=ed_tkr,
                            company=ed_comp,
                            entry_price=float(ed_px),
                            entry_fx=1.0 if ed_is_in else float(ed_fx),
                            shares=float(ed_qty),
                            sleeve_horizon=ed_slv,
                            added_date=ed_dt,
                            notes=ed_notes,
                        )
                        st.toast(f"Updated {ed_tkr.strip().upper()}!")
                        st.rerun()

                    if edit_row["Status"] == "INVESTED":
                        st.divider()
                        st.markdown("##### ✂️ Partial or Full FIFO Exit")
                        ex1, ex2, ex3, ex4 = st.columns([1.0, 1.0, 1.0, 1.2])
                        sell_q_in = ex1.number_input(
                            "Shares to Sell (FIFO)",
                            min_value=0.0001,
                            max_value=max(0.0001, float(edit_row["Qty"])),
                            value=float(edit_row["Qty"]),
                            step=0.1 if not ed_is_in else 1.0,
                            format="%.4f" if not ed_is_in else "%.0f",
                            key=f"sell_q_{edit_id}",
                        )
                        sell_px_in = ex2.number_input(
                            "Exit Price",
                            min_value=0.0001,
                            value=float(edit_row["Live Price"]),
                            step=0.5,
                            format="%.4f",
                            key=f"sell_px_{edit_id}",
                        )
                        sell_fx_in = ex3.number_input(
                            "Exit USD/INR",
                            min_value=1.0,
                            max_value=200.0,
                            value=1.0 if ed_is_in else float(spot_now),
                            disabled=ed_is_in,
                            step=0.1,
                            format="%.2f",
                            key=f"sell_fx_{edit_id}",
                        )
                        ex4.write("")
                        if ex4.button("Record FIFO Sale", key=f"btn_fifo_sell_{edit_id}", width="stretch"):
                            realized_out = close_watchlist_position(
                                conn=conn,
                                row_id=edit_id,
                                exit_price=float(sell_px_in),
                                exit_fx=1.0 if ed_is_in else float(sell_fx_in),
                                close_note=f"Sold {sell_q_in:g} qty @ {sell_px_in:.2f}",
                                sell_qty=float(sell_q_in),
                            )
                            st.toast(f"Recorded FIFO sale on {edit_row['Symbol']} • Realized P&L: ₹{realized_out:+,.0f}")
                            st.rerun()

            del_options = {
                f"#{r['ID']} [{r['Status']}] {r['Symbol']} ({r['Market']} • Added {r['Date']})": r["ID"]
                for _, r in full_pf.iterrows()
            }
            c_del1, c_del2 = st.columns([3, 1])
            to_remove = c_del1.selectbox("Delete entry permanently:", list(del_options.keys()))
            if c_del2.button("Delete Entry"):
                remove_from_watchlist(conn, del_options[to_remove])
                st.rerun()

    with tab_chat:
        st.subheader("AI Analyst & Investing Study Assistant")
        chat_interaction_mode = st.radio(
            "Conversation Mode",
            ["Standard Text & Voice Clip (REST)", "Live Yap Mode (Real-Time Bidirectional Voice)"],
            horizontal=True,
        )

        c_top1, c_top2, c_top3 = st.columns([2.4, 1.1, 1.0])
        include_scan_ctx = c_top1.toggle(
            "Share Live Scan & Comparison Picks with AI",
            value=True,
            help="ON: Lets the model see your active capital, selected picks, ATR stops, and Council verdicts. OFF: General investing & finance study mode.",
        )
        auto_read_aloud = c_top2.toggle(
            "Auto Read Replies",
            value=False,
            disabled=not chat_interaction_mode.startswith("Standard"),
            help="Automatically speaks each new AI reply aloud in Standard Mode using your browser's local TTS engine.",
        )
        if c_top3.button("Clear Chat", width="stretch"):
            st.session_state["analyst_chat_history"] = []
            st.session_state["last_audio_digest"] = None
            st.rerun()

        sys_ctx = (
            "You are a quantitative equity and personal investing tutor helping an Indian retail investor "
            "who invests via INDmoney (US stocks, Ireland UCITS ETFs) and NSE India. "
            "Explain concepts like ATR, RSI, 1R risk, FX spread, and LTCG rules clearly using concrete rupee/dollar math."
        )
        if include_scan_ctx and not ranked_df.empty:
            focus_df = (
                working_df[working_df["DisplayTicker"].isin(selected_tickers)]
                if selected_tickers
                else working_df.head(5)
            )
            lines = [
                f"Active Scan Mode: {MODE_LABELS[scan_choice]} | Capital: ₹{display_inr:,.0f} | Effective USD/INR: ₹{effective_fx:.2f}",
                "Current Top/Compared Picks:",
            ]
            for _, r in focus_df.iterrows():
                council_tag = ""
                if mp_ready and r.get("Consensus Rank", 999) < 999:
                    council_tag = (
                        f" | AI Rank #{int(r['Consensus Rank'])} ({r['Agreement']}, {r.get('Crowd Regime', '')}) "
                        f"| Thesis: {r.get('Consensus Thesis', '')} | Risk: {r.get('Key Risk Flag', '')}"
                    )
                lines.append(
                    f"- {r['DisplayTicker']} ({r['Company']}): Quant {r['score']}/100 ({r['tier']}), "
                    f"Price {r['price_usd']}, Day {r['day_chg_pct']:+.2f}%, RelVol {r['rel_vol']}x, "
                    f"RSI {r['rsi_14']}, ATR {r['atr_pct']}%, 5Y: {r.get('structural_5y', 'N/A')}, "
                    f"Horizon: {r['Horizon Fit']}, Signals: {r['Triggers']}{council_tag}"
                )
            if mp_ready and council_res and council_res.get("chair_summary"):
                lines.append("\nLatest Investment Committee Synthesis:\n" + council_res["chair_summary"])
            sys_ctx += "\n\nLive Dashboard Snapshot:\n" + "\n".join(lines)

        if not chat_interaction_mode.startswith("Standard"):
            live_candidates = base_router.catalog.get("gemini_live") or [
                "gemini-4-live",
                "gemini-3.8-live",
                "gemini-3.1-flash-live-preview",
            ]
            saved_live_model = prefs.get("selected_live_model", live_candidates[0])
            if saved_live_model and saved_live_model not in live_candidates:
                live_candidates = [saved_live_model] + live_candidates
            live_m_idx = live_candidates.index(saved_live_model) if saved_live_model in live_candidates else 0

            voice_catalog = base_router.discover_voices(force_refresh=False)
            saved_voice = prefs.get("selected_live_voice", "")

            lv_c1, lv_c2, lv_c3 = st.columns([1.3, 1.0, 1.7])
            selected_live_model = lv_c1.selectbox(
                "Live Voice Model",
                live_candidates,
                index=live_m_idx,
            )
            voice_search = lv_c2.text_input(
                "Filter Voices",
                value="",
                placeholder="Search live voices...",
            )

            filtered_voices = voice_catalog
            if voice_search.strip():
                vq = voice_search.strip().lower()
                matches = [v for v in voice_catalog if vq in v["label"].lower() or vq in v["id"].lower()]
                if matches:
                    filtered_voices = matches

            if filtered_voices:
                voice_ids = [v["id"] for v in filtered_voices]
                voice_labels = {v["id"]: v["label"] for v in filtered_voices}
                if saved_voice and saved_voice not in voice_ids:
                    saved_obj = next((v for v in voice_catalog if v["id"] == saved_voice), None)
                    if saved_obj:
                        voice_ids = [saved_obj["id"]] + voice_ids
                        voice_labels[saved_obj["id"]] = saved_obj["label"]

                voice_idx = voice_ids.index(saved_voice) if saved_voice in voice_ids else 0
                selected_live_voice = lv_c3.selectbox(
                    f"Voice Library ({len(voice_catalog):,} live)",
                    options=voice_ids,
                    format_func=lambda vid: voice_labels.get(vid, vid),
                    index=voice_idx,
                )
                if VOICE_CACHE_PATH.exists():
                    _v_err = json.loads(VOICE_CACHE_PATH.read_text(encoding="utf-8")).get("api_error", "")
                    if _v_err:
                        st.caption(f"⚠️ `/v1beta/voices` notice: `{_v_err[:220]}`")
            else:
                selected_live_voice = lv_c3.text_input(
                    "Voice ID (Live list empty — enter voice ID)",
                    value=saved_voice or "Puck",
                )
                voice_labels = {selected_live_voice: selected_live_voice}
                if VOICE_CACHE_PATH.exists():
                    err_msg = json.loads(VOICE_CACHE_PATH.read_text(encoding="utf-8")).get("api_error", "")
                    if err_msg:
                        st.warning(f"`/v1beta/voices` error: {err_msg}")

            if (
                prefs.get("selected_live_model") != selected_live_model
                or prefs.get("selected_live_voice") != selected_live_voice
            ):
                prefs["selected_live_model"] = selected_live_model
                prefs["selected_live_voice"] = selected_live_voice
                _save_ui_prefs(prefs)

            _render_live_yap_widget(
                api_key=saved_env.get("GEMINI_API_KEY", ""),
                live_model=selected_live_model,
                voice_name=selected_live_voice,
                voice_label=voice_labels.get(selected_live_voice, selected_live_voice),
                system_context=sys_ctx,
            )
        else:
            if "analyst_chat_history" not in st.session_state:
                st.session_state["analyst_chat_history"] = []
            if "last_audio_digest" not in st.session_state:
                st.session_state["last_audio_digest"] = None

            chat_box = st.container(height=470, border=True)
            starter_prompt = None

            with chat_box:
                if not st.session_state["analyst_chat_history"]:
                    st.info(
                        "Ask a question below by **typing** or **recording your voice**, or pick a quick starter:"
                    )
                    qp1, qp2, qp3 = st.columns(3)
                    if qp1.button("Compare selected picks for ROI", width="stretch"):
                        starter_prompt = "Compare my currently selected picks on risk-adjusted ROI, entry fees, and which one fits my capital best."
                    if qp2.button("Explain ATR, 1.5x Stop & 1R Risk", width="stretch"):
                        starter_prompt = "Explain what ATR is, why a 1.5x ATR stop-loss is used, and what 1R risk means for my position size."
                    if qp3.button("US Stocks vs UCITS vs Gold", width="stretch"):
                        starter_prompt = "Explain the difference between US stocks, Ireland-domiciled UCITS ETFs, and Gold ETFs for an Indian investor."

                for idx, msg in enumerate(st.session_state["analyst_chat_history"]):
                    with st.chat_message(msg["role"]):
                        if msg.get("notice"):
                            st.warning(msg["notice"])
                        st.markdown(msg["content"])
                        if msg["role"] == "assistant":
                            if msg.get("engine"):
                                st.caption(f"Responding Model: `{msg['engine']}`")
                            _render_tts_button(msg["content"], key_suffix=f"msg_{idx}")

            in_col1, in_col2 = st.columns([3.2, 1.3])
            with in_col1:
                user_prompt = st.chat_input("Type your question about picks, ATR/RSI risk, or finance...")
            with in_col2:
                voice_clip = st.audio_input("Ask via Voice (Gemini)", label_visibility="collapsed")

            voice_bytes: bytes | None = None
            final_prompt: str | None = starter_prompt or user_prompt

            if voice_clip is not None:
                raw_audio = voice_clip.getvalue()
                audio_sig = hash(raw_audio)
                if audio_sig != st.session_state["last_audio_digest"]:
                    st.session_state["last_audio_digest"] = audio_sig
                    voice_bytes = raw_audio
                    final_prompt = "🎤 [Voice Question]"

            if final_prompt:
                st.session_state["analyst_chat_history"].append({"role": "user", "content": final_prompt})
                with chat_box:
                    with st.chat_message("user"):
                        st.markdown(final_prompt)

                    chat_router = get_router(
                        mode=llm_mode,
                        forced_model=None if chosen_model == "auto (cascade)" else chosen_model,
                    )
                    with st.chat_message("assistant"):
                        with st.spinner("Thinking..."):
                            reply_text, engine_used, fallback_notice = chat_router.chat(
                                messages=st.session_state["analyst_chat_history"],
                                system_context=sys_ctx,
                                max_reply_tokens=2048,
                                audio_bytes=voice_bytes,
                                audio_mime="audio/wav",
                            )
                        if fallback_notice:
                            st.warning(fallback_notice)
                        st.markdown(reply_text)
                        st.caption(f"Responding Model: `{engine_used}`")
                        _render_tts_button(reply_text, key_suffix="latest")

                st.session_state["analyst_chat_history"].append({
                    "role": "assistant",
                    "content": reply_text,
                    "engine": engine_used,
                    "notice": fallback_notice,
                })

                if auto_read_aloud:
                    clean_speech = re.sub(r"[`*#_>\[\]()]", " ", reply_text)
                    clean_speech = re.sub(r"\s+", " ", clean_speech).strip()[:2500]
                    components.html(
                        f"""
                        <script>
                          window.speechSynthesis.cancel();
                          const u = new SpeechSynthesisUtterance({json.dumps(clean_speech)});
                          u.rate = 1.05;
                          window.speechSynthesis.speak(u);
                        </script>
                        """,
                        height=0,
                    )

    with tab_settings:
        st.subheader("Multi-Model & Phase Configuration")
        st.caption(
            "Pipeline Funnel: **Phase 1 (Python 1Y All Stocks & Sort)** → "
            "**Phase 2 (Top 15 + 5Y History + AI Pass 1)** → "
            "**Phase 3 (Top 5 + 10Y History + AI Pass 2 Debate & Final Rank)**."
        )
        st.divider()

        st.markdown("#### Live API Token & Prepaid Credit Telemetry")
        t_stats = base_router.ledger.get_dashboard_stats()
        m_t1, m_t2, m_t3, m_t4 = st.columns(4)
        m_t1.metric(
            "OpenAI Mini/Nano Free Left",
            f"{t_stats['oai_2500k_left']:,}",
            f"{t_stats['oai_2500k_used']:,} used today (UTC)",
        )
        m_t2.metric(
            "OpenAI Flagship Free Left",
            f"{t_stats['oai_250k_left']:,}",
            f"{t_stats['oai_250k_used']:,} used today (UTC)",
        )
        m_t3.metric(
            "OpenAI Prepaid Est.",
            f"${t_stats['balances']['openai']['remaining_usd']:.2f}",
            f"Reset in {t_stats['reset_in']}",
        )
        m_t4.metric(
            "Anthropic Prepaid Est.",
            f"${t_stats['balances']['claude']['remaining_usd']:.2f}",
            f"-${t_stats['balances']['claude']['spent_usd']:.4f} logged",
        )

        with st.expander("Calibrate Prepaid Dollar Balances (Sync with Provider Billing)", expanded=False):
            b_c1, b_c2, b_c3 = st.columns([1.2, 1.2, 1.0])
            new_oai_bal = b_c1.number_input(
                "Current OpenAI Balance ($)",
                min_value=0.0,
                max_value=1000.0,
                value=float(t_stats["balances"]["openai"]["remaining_usd"]),
                step=0.10,
                format="%.2f",
            )
            new_ant_bal = b_c2.number_input(
                "Current Anthropic Balance ($)",
                min_value=0.0,
                max_value=1000.0,
                value=float(t_stats["balances"]["claude"]["remaining_usd"]),
                step=0.10,
                format="%.2f",
            )
            b_c3.write("")
            if b_c3.button("Sync Balances", width="stretch"):
                base_router.ledger.set_provider_balance("openai", new_oai_bal)
                base_router.ledger.set_provider_balance("claude", new_ant_bal)
                st.toast("Synced local credit ledger!")
                st.rerun()

        st.divider()

        phase_labels = {
            "phase2_screen": "Phase 2 (Pass 1 — Top 15 / 5Y History): Screens & ranks the Top 15 quant picks enriched with 5-year history.",
            "phase3_debate": "Phase 3 (Pass 2 — Top 5 / 10Y History): Cross-examines peers and re-ranks the Top 5 finalists enriched with 10-year history.",
            "phase3_chair": "Phase 3 (Chair Synthesis): Produces the final committee verdict, risk flags, and INR allocation summary.",
        }
        flat_model_options = ["auto (cascade)"] + [
            f"{prov}:{mod}"
            for prov, mods in provider_models_map.items()
            for mod in mods
        ]

        updated_phase_models = dict(saved_phase_models)
        for p_key, p_desc in phase_labels.items():
            cur_val = updated_phase_models.get(p_key, "auto (cascade)")
            if cur_val not in flat_model_options:
                cur_val = "auto (cascade)"
            picked_spec = st.selectbox(
                f"Model for `{p_key}`",
                options=flat_model_options,
                index=flat_model_options.index(cur_val),
                key=f"phase_sel_{p_key}",
            )
            st.caption(p_desc)
            updated_phase_models[p_key] = picked_spec
            st.markdown("")

        if updated_phase_models != saved_phase_models:
            prefs["phase_models"] = updated_phase_models
            _save_ui_prefs(prefs)
            st.toast("Saved per-phase model assignments.")


if __name__ == "__main__":
    from streamlit.runtime.scriptrunner import get_script_run_ctx

    if get_script_run_ctx() is None:
        subprocess.run([sys.executable, "-m", "streamlit", "run", str(Path(__file__).resolve())])
        sys.exit(0)
    main()