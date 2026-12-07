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
if (ROOT / "src").exists():
    sys.path.insert(0, str(ROOT / "src"))
else:
    sys.path.insert(0, str(ROOT))

from paths import CONFIG_DIR, DATA_DIR, ENV_FILE
from ingest_us import (
    init_db,
    download_bulk_ohlcv,
    fetch_ticker_catalysts,
    add_to_watchlist,
    get_watchlist,
    remove_from_watchlist,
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


UI_PREFS_PATH = DATA_DIR / "ui_prefs.json"

PROVIDER_CHAIN = [
    ("1. Gemini API Key", "GEMINI_API_KEY"),
    ("2. Anthropic (Claude) Key", "ANTHROPIC_API_KEY"),
    ("3. OpenAI (GPT) Key", "OPENAI_API_KEY"),
    ("4. Groq API Key", "GROQ_API_KEY"),
    ("5. OpenRouter API Key", "OPENROUTER_API_KEY"),
    ("6. Local LLM URL (Future / Ollama)", "OLLAMA_BASE_URL"),
]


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
        st.warning("Add your **Gemini API Key** in **API Keys & Fallback Chain** in the sidebar to use Live Yap Mode.")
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

          // Client-side VAD state to force fast turn finalization after ~900ms silence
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

                    // Compute live RMS volume meter so user sees mic pickup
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

                    // Force immediate turn finalization after 900ms pause so server doesn't hang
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
) -> list[dict]:
    """
    Dynamically optimizes Rupee deployment for maximum net ROI given exact capital size,
    live market momentum, and INDmoney FX/brokerage drag.
    """
    stats = regime.get("table", [])
    if not stats or capital_inr <= 0:
        return []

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
            action = (
                "Deploy directly into top US P1 picks / QQQM via INDmoney"
                if amt >= 2500
                else "Park in LIQUIDBEES.NS until US buffer ≥ ₹2,500 (avoids FX drag)"
            )
        elif sl == "UCITS":
            label = "Global UCITS (IWDA.L / VWRA.L)"
            action = (
                "Deploy into Ireland UCITS ETF for 24m+ tax-efficient compounding"
                if amt >= 2500
                else "Park in LIQUIDBEES.NS until UCITS buffer ≥ ₹2,500 (avoids FX drag)"
            )
        elif sl == "IN":
            label = "India Equities (NSE)"
            action = "Deploy into NIFTYBEES.NS or top NSE P1 stocks (0.24% round-trip cost)"
        else:
            label = "Gold Hedge (GOLDBEES.NS)"
            action = "Buy GOLDBEES.NS on NSE (zero FX spread, liquid bullion hedge)"

        plan_rows.append({
            "Asset Sleeve": label,
            "Target Split": f"{pct:.1f}%",
            "Amount (₹)": f"₹{amt:,.0f}",
            "Est. Round-Trip Drag": f"{drag_pct:.2f}%",
            "Net ROI Score": f"{roi_edge:+.1f}",
            "Smart Action": action,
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


@st.cache_data(ttl=900, show_spinner=False)
def run_market_scan(
    scan_mode: str,
    max_size: int,
    top_n_cat: int,
    strict_liquidity: bool = True,
    extra_tickers: tuple[str, ...] = (),
) -> dict:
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

    conn = init_db()
    bundle = download_bulk_ohlcv(tickers, market_cfg["benchmark"], fx_pair)
    feat = extract_features(
        bundle["history"],
        tickers,
        market_cfg["benchmark"],
        min_price_usd=min_price,
        min_avg_vol=min_vol,
    )

    prelim = []
    for sym, f_data in feat["stocks"].items():
        if is_etf_mode:
            t_sc = score_etf_bundle(f_data)
        else:
            t_sc, _, _ = score_stock(sym, f_data, {}, weights_cfg)
        prelim.append((t_sc, f_data["rel_strength_pct"], sym))
    prelim.sort(reverse=True)

    top_candidates = [sym for _, _, sym in prelim[:top_n_cat]]
    if is_etf_mode:
        for _, _, sym in prelim:
            if (sym.endswith(".NS") or sym.endswith(".L")) and sym not in top_candidates:
                top_candidates.append(sym)
                if len(top_candidates) >= top_n_cat + 15:
                    break

    check_extras = [t if t.endswith(".NS") else f"{t}.NS" for t in extra_tickers] if is_india else list(extra_tickers)
    for extra in check_extras:
        if extra in feat["stocks"] and extra not in top_candidates:
            top_candidates.append(extra)

    meta = fetch_ticker_catalysts(top_candidates)
    top_feat = {"benchmark_chg": feat["benchmark_chg"], "stocks": {s: feat["stocks"][s] for s in top_candidates}}
    market_tag = "ETF" if is_etf_mode else market_cfg["market"]
    ranked = rank_all_stocks(conn, market_tag, top_feat, meta, weights_cfg, {})

    etf_name_lookup = {}
    if is_etf_mode:
        etf_name_lookup = {**get_us_name_map("all_etfs"), **get_in_etf_name_map()}

    for item in ranked:
        sym = item["ticker"]
        clean_s = sym.replace(".NS", "")
        f_item = feat["stocks"].get(sym, {})
        m_item = meta.get(sym, {})

        if is_etf_mode:
            etf_sc = score_etf_bundle(f_item)
            item["score"] = etf_sc
            item["tier"] = "P1" if etf_sc >= 72 else ("P2" if etf_sc >= 55 else "P3")
            f_name = etf_name_lookup.get(clean_s, etf_name_lookup.get(sym, clean_s))
            item["Bundle Type"] = classify_etf_bundle(sym, f_name)
        else:
            item["Bundle Type"] = "Stock"

        item["atr_14"] = f_item.get("atr_14", round(item["price_usd"] * 0.025, 2))
        item["atr_pct"] = f_item.get("atr_pct", 2.5)
        item["above_200dma"] = f_item.get("above_200dma", False)
        item["dist_50dma_pct"] = f_item.get("dist_50dma_pct", 0.0)
        item["drawdown_52w_pct"] = f_item.get("drawdown_52w_pct", 0.0)
        item["days_to_earnings"] = m_item.get("days_to_earnings")
        item["rev_growth_pct"] = m_item.get("rev_growth_pct")
        item["forward_pe"] = m_item.get("forward_pe")

        verdict, st_sc, lt_sc = classify_horizon_fit(item, is_etf=is_etf_mode)
        item["Horizon Fit"] = verdict
        item["ST_Score"] = st_sc
        item["LT_Score"] = lt_sc

    if is_etf_mode:
        ranked.sort(key=lambda x: (x["score"], x["rel_strength_pct"]), reverse=True)

    sparklines = _extract_sparklines(bundle["history"], top_candidates, days=90)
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
        "us_all": "All US Stocks (NYSE / NASDAQ / AMEX)",
        "us_tech": "US Tech / Nasdaq (All NASDAQ Listed)",
        "india_nse": "All Indian Market Stocks (NSE)",
        "all_indmoney": "Full INDmoney Catalog (All Available in App)",
        "all_etfs": "All ETFs & Bundles (US / Global UCITS / Gold / NSE)",
    }
    mode_keys = list(MODE_LABELS.keys())
    saved_mode = prefs.get("scan_choice", "us_tech")
    mode_idx = mode_keys.index(saved_mode) if saved_mode in mode_keys else 1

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

    if st.sidebar.button("Sync Active Market Catalog"):
        with st.spinner("Refreshing symbol directory..."):
            if scan_choice == "india_nse":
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

    with st.sidebar.expander("API Keys & Fallback Chain", expanded=False):
        st.caption("Cascade: Same-API Models First → Gemini → Anthropic → OpenAI → Groq → OpenRouter → Local")
        key_inputs: dict[str, str] = {}
        for label, env_var in PROVIDER_CHAIN:
            is_url = env_var == "OLLAMA_BASE_URL"
            key_inputs[env_var] = st.text_input(
                label,
                value=saved_env.get(env_var, ""),
                type="default" if is_url else "password",
                placeholder="http://localhost:11434/v1" if is_url else "Leave blank to skip",
                key=f"cfg_{env_var}",
            )

        if st.button("Save Keys & Refresh Models", width="stretch"):
            _save_env_keys(key_inputs)
            get_router.clear()
            refreshed = get_router()
            refreshed._load_or_refresh_catalog(force_refresh=True)
            refreshed.discover_voices(force_refresh=True)
            get_router.clear()
            st.toast("Saved keys to .env and refreshed live models & voices!")
            st.rerun()

    base_router = get_router()
    api_types = ["free_first", "local_only", "paid_only", "offline_only"]
    saved_llm_mode = prefs.get("llm_mode", "free_first")
    llm_mode = st.sidebar.selectbox(
        "Api Type",
        api_types,
        index=api_types.index(saved_llm_mode) if saved_llm_mode in api_types else 0,
    )

    all_discovered = base_router.get_models_for_mode(llm_mode)
    saved_model = prefs.get("chosen_model", "auto (cascade)")
    if saved_model and saved_model != "auto (cascade)" and saved_model not in all_discovered:
        all_discovered = ["auto (cascade)", saved_model] + [m for m in all_discovered if m != "auto (cascade)"]
    model_idx = all_discovered.index(saved_model) if saved_model in all_discovered else 0
    chosen_model = st.sidebar.selectbox("Model", all_discovered, index=model_idx)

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

    # --- RUN PIPELINE ---
    with st.spinner(f"Scanning {MODE_LABELS[scan_choice]}..."):
        data = run_market_scan(
            scan_mode=scan_choice,
            max_size=0,
            top_n_cat=30 if is_etf_mode else 25,
            strict_liquidity=strict_liq,
            extra_tickers=tuple(sorted(highlight_tickers)),
        )

    # --- TOP METRICS BAR ---
    if is_india_mode:
        spot_fx = data["spot_fx"]
        effective_fx = 1.0
        display_inr = invest_inr
        st.title("Indian Market (NSE) Triage & Position Sizer")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric(f"Benchmark ({data['bench']})", f"{data['bench_chg']:+.2f}%")
        m2.metric("Deployable Capital", f"₹{invest_inr:,.0f}", "Whole-share NSE sizing")
        m3.metric("Liquid Stocks Scanned", f"{data['liquid_count']:,}", f"of {data['raw_catalog_count']:,} cataloged")
        m4.metric("Top Candidates Ranked", f"{len(data['ranked'])}")
        st.caption(
            f"**Scan Funnel:** `{data['raw_catalog_count']:,}` catalog symbols → "
            f"`{data['liquid_count']:,}` passed liquidity gate (Price ≥ ₹{data['min_price']:.0f}, Avg Vol ≥ {int(data['min_vol']):,}) → "
            f"`{len(data['ranked'])}` top-scored candidates."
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

        page_title = "ETFs & Bundles Triage (US / UCITS / Gold / NSE)" if is_etf_mode else "Market Triage & INDmoney Position Sizer"
        st.title(page_title)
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
        unit_sym = "$" if not is_etf_mode else "$ / ₹"
        st.caption(
            f"**Scan Funnel:** `{data['raw_catalog_count']:,}` catalog symbols → "
            f"`{data['liquid_count']:,}` passed liquidity gate (Price ≥ {unit_sym}{data['min_price']:.2f}, Avg Vol ≥ {int(data['min_vol']):,}) → "
            f"`{len(data['ranked'])}` top-scored candidates."
        )

    # --- ROI-OPTIMIZED CROSS-MARKET ALLOCATION SUGGESTER ---
    with st.expander("Where Should You Put Money Right Now? (Dynamic ROI Optimizer)", expanded=False):
        regime = get_cross_market_regime()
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

            roi_plan = compute_dynamic_roi_plan(
                regime=regime,
                capital_inr=display_inr,
                spot_fx=spot_fx,
                fx_markup_pct=fx_markup_pct if not is_india_mode else 0.85,
                brokerage_plan=brokerage_plan if not is_india_mode else "Plan A (0.25%, Max $25)",
            )
            st.markdown(f"#### ROI-Optimized Split for Your `₹{display_inr:,.0f}` Capital")
            st.dataframe(pd.DataFrame(roi_plan), width="stretch", hide_index=True)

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
            st.caption(
                "**How the ROI Optimizer Adapts:** Ranks US, India NSE, Global UCITS, and Gold by net risk-adjusted momentum **minus** "
                "your estimated round-trip FX + brokerage drag at today's capital size. Below `₹3,000`, it concentrates into the top 2 sleeves "
                "and advises batching USD slices in `LIQUIDBEES.NS` until `₹2,500+`; as your capital scales (`₹3,000–₹10,000+`), it expands into "
                "multi-sleeve allocations led by whichever market offers the strongest net ROI."
            )

    tab_scanner, tab_watchlist, tab_chat = st.tabs(
        ["Market Scanner & Comparison", "My Watchlist & Live P&L", "AI Analyst & Study Chat"]
    )

    ranked_df = pd.DataFrame(data["ranked"])
    if is_india_mode:
        name_map = get_in_name_map()
    elif is_etf_mode:
        name_map = {**get_us_name_map("all_etfs"), **get_in_etf_name_map()}
    else:
        name_map = get_us_name_map(scan_choice)

    if not ranked_df.empty:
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

    selected_tickers: list[str] = []

    with tab_scanner:
        if ranked_df.empty:
            st.warning("No instruments matched liquidity criteria.")
        else:
            with st.expander("How to Read These Metrics, Bundles & Horizon Tags (Quick Guide)", expanded=False):
                g1, g2 = st.columns(2)
                with g1:
                    st.markdown(
                        """
                        **Ranking, Bundles & Horizon Fit**
- **Score (`0–100`):** Composite trend + momentum + volume rating (**`70+` = P1**, **`50–69` = P2**, **`<50` = P3**).
- **ETF Bundles (`All ETFs` Mode):** Groups funds into **Broad Market Index**, **Gold & Commodities**, **Global UCITS (Ireland)**, **Sector / Thematic**, **Bonds & Cash Parking**, and flags **`⚠️ Leveraged (2x/3x)`**.
- **Horizon Fit:** Separates **Short-Term (`1–6w`)** momentum plays from **Long-Term (`1–3y+`)** structural compounders.
                        """
                    )
                with g2:
                    st.markdown(
                        """
                        **Momentum, Volatility & Cost Math**
- **RSI (14-Day):** Momentum gauge (`0–100`). **`50–70`** = healthy uptrend; **`> 75`** = overbought/chasing risk; **`< 35`** = oversold bounce zone.
- **ATR % & Stop (`1.5x ATR`):** Average True Range measures normal daily price swing. A `1.5× ATR` stop avoids routine noise and shows exact rupee risk (`1R`).
- **Breakeven %:** Gain needed to cover **two-way** buy + sell brokerage, GST, IFSCA/STT taxes, and bank FX spread.
                        """
                    )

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
                min_score = f4.slider("Min Score", 0, 100, 35)

                filtered = ranked_df[
                    ranked_df["Bundle Type"].isin(bundle_filter)
                    & ranked_df["tier"].isin(tier_filter)
                    & (ranked_df["score"] >= min_score)
                ]
            else:
                f1, f2, f3, f4 = st.columns([2, 1, 1, 1])
                search_q = f1.text_input("Filter by Ticker, Company, or Signal (e.g., Rubrik, Volume, Fundamentals)")
                tier_filter = f2.multiselect("Priority Tiers", ["P1", "P2", "P3"], default=["P1", "P2"])
                horizon_filter = f3.multiselect(
                    "Horizon Fit",
                    ["Both (Core + Swing)", "Short-Term (1–6w)", "Long-Term (1–3y+)", "Balanced / Watch", "Speculative"],
                    default=["Both (Core + Swing)", "Short-Term (1–6w)", "Long-Term (1–3y+)", "Balanced / Watch", "Speculative"],
                )
                min_score = f4.slider("Minimum Score", 0, 100, 40)

                filtered = ranked_df[
                    ranked_df["tier"].isin(tier_filter)
                    & ranked_df["Horizon Fit"].isin(horizon_filter)
                    & (ranked_df["score"] >= min_score)
                ]

            if search_q.strip():
                q = search_q.strip().upper()
                filtered = filtered[
                    filtered["DisplayTicker"].str.contains(q)
                    | filtered["Company"].str.upper().str.contains(q)
                    | filtered["Triggers"].str.upper().str.contains(q)
                    | filtered["RawTriggers"].str.upper().str.contains(q)
                    | filtered["Bundle Type"].str.upper().str.contains(q)
                ]

            if is_india_mode:
                filtered["Price (₹)"] = filtered["price_usd"].round(2)
                sized_df = allocate_india_capital(filtered, invest_inr, alloc_strategy)
                display_cols = [
                    "DisplayTicker", "Company", "Horizon Fit", "tier", "score", "delta", "day_chg_pct",
                    "rel_vol", "rsi_14", "atr_pct", "Price (₹)", "Alloc (₹)", "Est. Shares", "Breakeven %",
                    "Triggers", "Top Headline"
                ]
                col_cfg = {
                    "DisplayTicker": st.column_config.TextColumn("NSE Symbol"),
                    "Company": st.column_config.TextColumn("Company Name"),
                    "Horizon Fit": st.column_config.TextColumn("Horizon Fit"),
                    "tier": st.column_config.TextColumn("Tier"),
                    "score": st.column_config.NumberColumn("Score", format="%d"),
                    "delta": st.column_config.NumberColumn("Δ", format="%+d"),
                    "day_chg_pct": st.column_config.NumberColumn("Day %", format="%+.2f%%"),
                    "rel_vol": st.column_config.NumberColumn("RelVol", format="%.2fx"),
                    "rsi_14": st.column_config.NumberColumn("RSI", format="%.1f"),
                    "atr_pct": st.column_config.NumberColumn("ATR %", format="%.1f%%"),
                    "Price (₹)": st.column_config.NumberColumn("Price (₹)", format="₹%,.2f"),
                    "Alloc (₹)": st.column_config.NumberColumn("Suggested (₹)", format="₹%,.0f"),
                    "Est. Shares": st.column_config.NumberColumn("Whole Qty", format="%d"),
                    "Breakeven %": st.column_config.NumberColumn("Breakeven", format="+%.2f%%"),
                }
            else:
                filtered["Price (INR)"] = filtered.apply(
                    lambda r: round(r["price_usd"], 2) if str(r["ticker"]).endswith(".NS") else round(r["price_usd"] * effective_fx, 0),
                    axis=1,
                )
                sized_df = allocate_us_capital(filtered, deployable_usd, alloc_strategy, brokerage_plan, fx_markup_pct)
                if is_etf_mode and not sized_df.empty:
                    ns_mask = sized_df["ticker"].str.endswith(".NS")
                    sized_df.loc[ns_mask, "Est. Shares"] = (display_inr // sized_df.loc[ns_mask, "price_usd"]).astype(int)
                    sized_df.loc[ns_mask, "Est. Fees ($)"] = 0.0
                    sized_df.loc[ns_mask, "Breakeven %"] = 0.24

                lead_cat_col = "Bundle Type" if is_etf_mode else "Horizon Fit"
                display_cols = [
                    "DisplayTicker", "Company", lead_cat_col, "tier", "score", "delta", "day_chg_pct",
                    "rel_vol", "rsi_14", "atr_pct", "price_usd", "Price (INR)", "Alloc ($)", "Est. Fees ($)",
                    "Est. Shares", "Breakeven %", "Triggers"
                ]
                col_cfg = {
                    "DisplayTicker": st.column_config.TextColumn("Ticker"),
                    "Company": st.column_config.TextColumn("Fund / Company Name"),
                    "Bundle Type": st.column_config.TextColumn("Bundle Type"),
                    "Horizon Fit": st.column_config.TextColumn("Horizon Fit"),
                    "tier": st.column_config.TextColumn("Tier"),
                    "score": st.column_config.NumberColumn("Score", format="%d"),
                    "delta": st.column_config.NumberColumn("Δ", format="%+d"),
                    "day_chg_pct": st.column_config.NumberColumn("Day %", format="%+.2f%%"),
                    "rel_vol": st.column_config.NumberColumn("RelVol", format="%.2fx"),
                    "rsi_14": st.column_config.NumberColumn("RSI", format="%.1f"),
                    "atr_pct": st.column_config.NumberColumn("ATR %", format="%.1f%%"),
                    "price_usd": st.column_config.NumberColumn("Quote", format="%.2f"),
                    "Price (INR)": st.column_config.NumberColumn("Price (₹)", format="₹%,.0f"),
                    "Alloc ($)": st.column_config.NumberColumn("Suggested ($)", format="$%.2f"),
                    "Est. Fees ($)": st.column_config.NumberColumn("Entry Fee ($)", format="$%.2f"),
                    "Est. Shares": st.column_config.NumberColumn("Est. Qty", format="%.4f"),
                    "Breakeven %": st.column_config.NumberColumn("Breakeven", format="+%.2f%%"),
                }

            if highlight_tickers:
                display_cols.insert(2, "Tag")

            h_left, h_right = st.columns([3, 1])
            h_left.subheader(f"Ranked Opportunities ({len(sized_df)} matching)")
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
                    sub_df["Price (INR)"] = sub_df.apply(
                        lambda r: round(r["price_usd"], 2) if str(r["ticker"]).endswith(".NS") else round(r["price_usd"] * effective_fx, 0),
                        axis=1,
                    )
                    comp_df = allocate_us_capital(sub_df, deployable_usd, alloc_strategy, brokerage_plan, fx_markup_pct)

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
                        st.caption(f"**Signals:** {row['Triggers']}")

                        spark_df = data["sparklines"].get(raw_sym)
                        if spark_df is not None and not spark_df.empty:
                            st.line_chart(
                                spark_df,
                                y=["Close", "50-DMA"],
                                color=["#00D4AA", "#FFA500"],
                                height=150,
                            )

                        summary_md, engine_used = active_router.summarize_stock(row.to_dict())
                        st.info(f"{summary_md}\n\n*Engine: `{engine_used}`*")

                        b1, b2 = st.columns(2)
                        with b1:
                            if row_is_ns:
                                st.link_button("Screener / NSE", f"https://www.screener.in/company/{sym_clean}/")
                            elif sym_clean.endswith(".L"):
                                ucits_slug = sym_clean[:-2].lower()
                                st.link_button("INDmoney UCITS", f"https://www.indmoney.com/ucits/{ucits_slug}")
                            else:
                                st.link_button(
                                    "INDmoney",
                                    f"https://www.indmoney.com/us-stocks/{sym_clean.lower()}-share-price",
                                )
                        with b2:
                            if st.button("Save Watchlist", key=f"wl_{raw_sym}"):
                                conn = init_db()
                                add_to_watchlist(
                                    conn=conn,
                                    market="IN" if row_is_ns else data["market_code"],
                                    ticker=raw_sym,
                                    company=row["Company"],
                                    entry_price=float(row["price_usd"]),
                                    entry_fx=1.0 if row_is_ns else float(effective_fx),
                                    shares=float(qty_val),
                                    entry_score=int(row["score"]),
                                    notes=f"[{row['Bundle Type'] if is_etf_mode else row['Horizon Fit']}] {row['Triggers']}",
                                )
                                st.toast(f"Saved {sym_clean} to Watchlist!")

    with tab_watchlist:
        st.subheader("Saved Watchlist & Paper Portfolio Tracker")
        conn = init_db()
        wl_df = get_watchlist(conn)
        if wl_df.empty:
            st.info("Your watchlist is empty. Click **Save Watchlist** on any comparison card to log an entry.")
        else:
            latest_map = data["latest_prices"]
            spot_now = data["spot_fx"]

            rows_out = []
            for _, w in wl_df.iterrows():
                tkr = w["ticker"]
                is_in = w["market"] == "IN" or str(tkr).endswith(".NS")
                cur_price = latest_map.get(tkr, w["entry_price"])
                ret_pct = ((cur_price - w["entry_price"]) / w["entry_price"] * 100.0) if w["entry_price"] > 0 else 0.0
                if is_in:
                    entry_inr_val = w["entry_price"] * w["shares"]
                    cur_inr_val = cur_price * w["shares"]
                else:
                    entry_inr_val = w["entry_price"] * w["shares"] * w["entry_fx"]
                    cur_inr_val = cur_price * w["shares"] * spot_now
                pnl_inr = cur_inr_val - entry_inr_val

                rows_out.append({
                    "ID": w["id"],
                    "Date": w["added_date"],
                    "Market": w["market"],
                    "Symbol": tkr.replace(".NS", ""),
                    "Company": w["company"],
                    "Entry Score": w["entry_score"],
                    "Entry Price": round(w["entry_price"], 2),
                    "Live/Latest Price": round(cur_price, 2),
                    "Return %": round(ret_pct, 2),
                    "Qty": w["shares"],
                    "Net P&L (₹)": round(pnl_inr, 2),
                    "Setup Notes": w["notes"],
                })

            pnl_df = pd.DataFrame(rows_out)
            st.dataframe(pnl_df.drop(columns=["ID"]), width="stretch", hide_index=True)

            del_options = {f"{r['Symbol']} ({r['Market']} • Added {r['Date']})": r["ID"] for _, r in pnl_df.iterrows()}
            c_del1, c_del2 = st.columns([3, 1])
            to_remove = c_del1.selectbox("Select entry to remove:", list(del_options.keys()))
            if c_del2.button("Remove Entry"):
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
            help="ON: Lets the model see your active capital, selected picks, ATR stops, and scores. OFF: General investing & finance study mode.",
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
                ranked_df[ranked_df["DisplayTicker"].isin(selected_tickers)]
                if selected_tickers
                else ranked_df.head(5)
            )
            lines = [
                f"Active Scan Mode: {MODE_LABELS[scan_choice]} | Capital: ₹{display_inr:,.0f} | Effective USD/INR: ₹{effective_fx:.2f}",
                "Current Top/Compared Picks:",
            ]
            for _, r in focus_df.iterrows():
                lines.append(
                    f"- {r['DisplayTicker']} ({r['Company']}): Score {r['score']}/100 ({r['tier']}), "
                    f"Price {r['price_usd']}, Day {r['day_chg_pct']:+.2f}%, RelVol {r['rel_vol']}x, "
                    f"RSI {r['rsi_14']}, ATR {r['atr_pct']}%, Horizon: {r['Horizon Fit']}, Signals: {r['Triggers']}"
                )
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


if __name__ == "__main__":
    from streamlit.runtime.scriptrunner import get_script_run_ctx

    if get_script_run_ctx() is None:
        subprocess.run([sys.executable, "-m", "streamlit", "run", str(Path(__file__).resolve())])
        sys.exit(0)
    main()