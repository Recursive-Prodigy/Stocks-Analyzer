import base64
import json
import re
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

from paths import DATA_DIR, ENV_FILE


def load_project_env(env_path: Path = ENV_FILE) -> dict[str, str]:
    """Reads KEY=VALUE strictly from the project's .env file, ignoring global OS env vars."""
    env_map: dict[str, str] = {}
    path = Path(env_path)
    if not path.exists():
        return env_map
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        clean_val = val.strip().strip('"').strip("'")
        if clean_val:
            env_map[key.strip()] = clean_val
    return env_map


MODEL_CACHE_PATH = DATA_DIR / "available_models.json"
VOICE_CACHE_PATH = DATA_DIR / "available_voices.json"


class OmniLLMRouter:
    def __init__(
        self,
        mode: str = "free_first",
        forced_model: str | None = None,
        timeout_sec: int = 18,
        max_tokens: int = 180,
    ):
        self.env = load_project_env(ENV_FILE)
        self.mode = mode or self.env.get("LLM_MODE", "free_first")
        self.forced_model = forced_model
        self.timeout = timeout_sec
        self.max_tokens = max_tokens
        raw_ollama = self.env.get("OLLAMA_BASE_URL", "http://localhost:11434/v1").rstrip("/")
        self.ollama_url = raw_ollama if raw_ollama.endswith("/v1") else f"{raw_ollama}/v1"
        self.catalog = self._load_or_refresh_catalog(force_refresh=False)

    def _get_json(self, url: str, headers: dict | None = None) -> dict:
        req = urllib.request.Request(url, headers=headers or {}, method="GET")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _post_json(self, url: str, headers: dict, payload: dict) -> dict:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", **headers},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    @staticmethod
    def _version_sort_key(model_id: str) -> tuple:
        nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", model_id)]
        ver = nums[0] if nums else 0.0
        sub_ver = nums[1] if len(nums) > 1 else 0.0
        low = model_id.lower()
        tier_boost = 0
        if any(k in low for k in ("lite", "flash", "hydrogen", "sol", "sonnet", "haiku", "luna", "terra", "llama-3.3")):
            tier_boost = 1
        return (ver, sub_ver, tier_boost, model_id)

    def discover_models(self) -> dict:
        """
        Queries live APIs ONLY for providers that have an active key in .env (plus local Ollama).
        Separates REST generateContent models from bidirectional WebSocket Live models.
        """
        gemini_models = []
        gemini_live_models = []
        gemini_key = self.env.get("GEMINI_API_KEY", "")
        if gemini_key:
            try:
                page_token = ""
                while True:
                    url = f"https://generativelanguage.googleapis.com/v1beta/models?pageSize=200&key={gemini_key}"
                    if page_token:
                        url += f"&pageToken={page_token}"
                    data = self._get_json(url)
                    for m in data.get("models", []):
                        name = m.get("name", "").replace("models/", "")
                        methods = m.get("supportedGenerationMethods", [])
                        if "bidiGenerateContent" in methods:
                            gemini_live_models.append(name)
                        if (
                            "generateContent" in methods
                            and ("gemini" in name or "gemma" in name)
                            and not any(
                                x in name
                                for x in ("embedding", "vision", "image", "audio", "tts", "aqa", "robotics", "live")
                            )
                        ):
                            gemini_models.append(name)
                    page_token = data.get("nextPageToken", "")
                    if not page_token:
                        break
                gemini_models.sort(key=self._version_sort_key, reverse=True)
                gemini_live_models.sort(key=self._version_sort_key, reverse=True)
            except Exception:
                pass

        claude_models = []
        claude_key = self.env.get("ANTHROPIC_API_KEY", "")
        if claude_key:
            try:
                data = self._get_json(
                    "https://api.anthropic.com/v1/models",
                    headers={"x-api-key": claude_key, "anthropic-version": "2023-06-01"},
                )
                for m in data.get("data", []):
                    mid = m.get("id", "")
                    if mid.startswith("claude-"):
                        claude_models.append(mid)
                claude_models.sort(key=self._version_sort_key, reverse=True)
            except Exception:
                pass

        openai_models = []
        openai_key = self.env.get("OPENAI_API_KEY", "")
        if openai_key:
            try:
                data = self._get_json(
                    "https://api.openai.com/v1/models",
                    headers={"Authorization": f"Bearer {openai_key}"},
                )
                for m in data.get("data", []):
                    mid = m.get("id", "")
                    if mid.startswith(("gpt-", "o1", "o3", "o4")) and not any(
                        x in mid for x in ("image", "audio", "realtime", "transcribe", "tts", "search", "instruct")
                    ):
                        openai_models.append(mid)
                openai_models.sort(key=self._version_sort_key, reverse=True)
            except Exception:
                pass

        groq_models = []
        groq_key = self.env.get("GROQ_API_KEY", "")
        if groq_key:
            try:
                data = self._get_json(
                    "https://api.groq.com/openai/v1/models",
                    headers={"Authorization": f"Bearer {groq_key}"},
                )
                for m in data.get("data", []):
                    mid = m.get("id", "")
                    if mid and not any(x in mid.lower() for x in ("whisper", "guard", "tts")):
                        groq_models.append(mid)
                groq_models.sort(key=self._version_sort_key, reverse=True)
            except Exception:
                pass

        or_free = []
        or_paid = []
        or_key = self.env.get("OPENROUTER_API_KEY", "")
        if or_key:
            or_free.append("openrouter/free")
            try:
                data = self._get_json(
                    "https://openrouter.ai/api/v1/models",
                    headers={"Authorization": f"Bearer {or_key}"},
                )
                free_list = []
                paid_list = []
                for m in data.get("data", []):
                    mid = m.get("id", "")
                    pricing = m.get("pricing", {})
                    is_zero = str(pricing.get("prompt", "1")) == "0" and str(pricing.get("completion", "1")) == "0"
                    if is_zero or mid.endswith(":free"):
                        free_list.append((m.get("created", 0), mid))
                    else:
                        paid_list.append((m.get("created", 0), mid))
                free_list.sort(reverse=True)
                paid_list.sort(reverse=True)
                or_free.extend([mid for _, mid in free_list])
                or_paid.extend([mid for _, mid in paid_list[:25]])
            except Exception:
                pass

        local_models = []
        try:
            ollama_tags_url = self.ollama_url.replace("/v1", "/api/tags")
            data = self._get_json(ollama_tags_url)
            local_models = [m["name"] for m in data.get("models", []) if "name" in m]
        except Exception:
            pass

        active_keys = [
            k
            for k in ("GEMINI_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY")
            if self.env.get(k)
        ]
        catalog = {
            "updated_at": datetime.now().isoformat(),
            "active_keys": active_keys,
            "gemini": list(dict.fromkeys(gemini_models)),
            "gemini_live": list(dict.fromkeys(gemini_live_models)),
            "claude_paid": list(dict.fromkeys(claude_models)),
            "openai_paid": list(dict.fromkeys(openai_models)),
            "groq_free": list(dict.fromkeys(groq_models)),
            "openrouter_free": list(dict.fromkeys(or_free)),
            "openrouter_paid": list(dict.fromkeys(or_paid)),
            "local_ollama": list(dict.fromkeys(local_models)),
        }
        MODEL_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        MODEL_CACHE_PATH.write_text(json.dumps(catalog, indent=2), encoding="utf-8")
        return catalog

    def _load_or_refresh_catalog(self, force_refresh: bool = False) -> dict:
        current_keys = [
            k
            for k in ("GEMINI_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY")
            if self.env.get(k)
        ]
        if not force_refresh and MODEL_CACHE_PATH.exists():
            try:
                cached = json.loads(MODEL_CACHE_PATH.read_text(encoding="utf-8"))
                age = datetime.now() - datetime.fromisoformat(cached["updated_at"])
                if (
                    age < timedelta(hours=24)
                    and cached.get("active_keys") == current_keys
                    and "gemini_live" in cached
                ):
                    return cached
            except Exception:
                pass
        return self.discover_models()

    def discover_voices(self, force_refresh: bool = False) -> list[dict]:
        """Dynamically fetches all 2,000+ prebuilt & custom voices from GET /v1beta/voices."""
        gemini_key = self.env.get("GEMINI_API_KEY", "")
        if not force_refresh and VOICE_CACHE_PATH.exists():
            try:
                cached = json.loads(VOICE_CACHE_PATH.read_text(encoding="utf-8"))
                age = datetime.now() - datetime.fromisoformat(cached["updated_at"])
                if (
                    age < timedelta(hours=24)
                    and cached.get("key_tail") == (gemini_key[-6:] if gemini_key else "")
                    and len(cached.get("voices", [])) > 35
                ):
                    return cached["voices"]
            except Exception:
                pass

        voices: list[dict] = []
        seen_ids: set[str] = set()
        api_error = ""

        if gemini_key:
            try:
                page_token = ""
                while True:
                    # Note: 'type' is a response field only — do NOT pass ?type=prebuilt in query params
                    url = (
                        f"https://generativelanguage.googleapis.com/v1beta/voices"
                        f"?page_size=1000&key={gemini_key}"
                    )
                    if page_token:
                        url += f"&page_token={urllib.parse.quote(page_token)}"
                    data = self._get_json(url)
                    for v in data.get("voices", []):
                        raw_name = v.get("name", "").replace("voices/", "").strip()
                        if not raw_name or raw_name in seen_ids:
                            continue
                        disp = (v.get("display_name") or v.get("displayName") or raw_name).strip()
                        v_type = str(v.get("type") or "prebuilt").strip().lower()
                        context = str(v.get("context") or "").strip()
                        accent = str(v.get("accent") or "").strip()
                        gender = str(v.get("gender") or "").strip().title()
                        lang = str(v.get("language_code") or v.get("languageCode") or "").strip()

                        details = [x for x in (context, accent, gender, lang) if x]
                        if v_type in ("prompted", "replicated"):
                            details.insert(0, f"Custom ({v_type})")
                        label = f"{disp} — {' • '.join(details)}" if details else disp
                        voices.append({
                            "id": raw_name,
                            "display_name": disp,
                            "label": label,
                            "type": v_type,
                        })
                        seen_ids.add(raw_name)

                    page_token = data.get("next_page_token") or data.get("nextPageToken") or ""
                    if not page_token:
                        break
            except Exception as exc:
                if hasattr(exc, "read"):
                    try:
                        api_error = exc.read().decode("utf-8", errors="ignore")
                    except Exception:
                        api_error = str(exc)
                else:
                    api_error = str(exc)

        voices.sort(key=lambda x: (0 if x["type"] != "prebuilt" else 1, x["display_name"].lower()))

        # Safety net only if offline or key not yet saved
        if not voices:
            for vid in ("Puck", "Kore", "Charon", "Zephyr", "Fenrir", "Aoede"):
                voices.append({"id": vid, "display_name": vid, "label": f"{vid} (Fallback)", "type": "prebuilt"})

        VOICE_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        VOICE_CACHE_PATH.write_text(
            json.dumps(
                {
                    "updated_at": datetime.now().isoformat(),
                    "key_tail": gemini_key[-6:] if gemini_key else "",
                    "api_error": api_error,
                    "count": len(voices),
                    "voices": voices,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return voices

    def get_models_for_mode(self, mode: str) -> list[str]:
        """Returns all live-discovered REST models for the chosen tier and active API keys."""
        c = self.catalog
        if mode == "offline_only":
            return ["offline (deterministic-v1)"]
        if mode == "local_only":
            models = c.get("local_ollama", [])
            return ["auto (cascade)"] + models if models else ["offline (no local ollama models found)"]
        if mode == "paid_only":
            models = (
                c.get("gemini", [])
                + c.get("claude_paid", [])
                + c.get("openai_paid", [])
                + c.get("openrouter_paid", [])
            )
            return ["auto (cascade)"] + list(dict.fromkeys(models))

        models = (
            c.get("gemini", [])
            + c.get("groq_free", [])
            + c.get("openrouter_free", [])
            + c.get("local_ollama", [])
        )
        return ["auto (cascade)"] + list(dict.fromkeys(models))

    def _infer_provider(self, model_id: str) -> str:
        c = self.catalog
        if model_id in c.get("gemini", []) or model_id.startswith(("gemini-", "gemma-")):
            return "gemini"
        if model_id in c.get("claude_paid", []) or model_id.startswith("claude-"):
            return "claude"
        if model_id in c.get("openai_paid", []) or model_id.startswith(("gpt-", "o1", "o3", "o4")):
            return "openai"
        if model_id in c.get("groq_free", []):
            return "groq"
        if model_id in c.get("openrouter_free", []) or model_id in c.get("openrouter_paid", []) or "/" in model_id:
            return "openrouter"
        return "ollama"

    def build_cascade(self) -> list[dict]:
        """
        1. If a specific model is selected: try it first -> cycle ALL remaining models on that SAME API key/provider.
        2. Then cascade across remaining configured API keys in order:
           Gemini -> Anthropic -> OpenAI -> Groq -> OpenRouter -> Local Ollama -> Offline.
        """
        c = self.catalog
        gem_chain = [{"provider": "gemini", "model": m, "tier": "api"} for m in c.get("gemini", [])]
        ant_chain = [{"provider": "claude", "model": m, "tier": "api"} for m in c.get("claude_paid", [])]
        oai_chain = [{"provider": "openai", "model": m, "tier": "api"} for m in c.get("openai_paid", [])]
        grq_chain = [{"provider": "groq", "model": m, "tier": "api"} for m in c.get("groq_free", [])]
        or_free_chain = [{"provider": "openrouter", "model": m, "tier": "api"} for m in c.get("openrouter_free", [])]
        or_paid_chain = [{"provider": "openrouter", "model": m, "tier": "api"} for m in c.get("openrouter_paid", [])]
        local_chain = [{"provider": "ollama", "model": m, "tier": "local"} for m in c.get("local_ollama", [])]
        offline_chain = [{"provider": "offline", "model": "deterministic-v1", "tier": "offline"}]

        if self.mode == "offline_only":
            return offline_chain

        if self.mode == "local_only":
            provider_buckets = {"ollama": local_chain}
            bucket_order = ["ollama"]
        elif self.mode == "paid_only":
            provider_buckets = {
                "gemini": gem_chain,
                "claude": ant_chain,
                "openai": oai_chain,
                "openrouter": or_paid_chain,
            }
            bucket_order = ["gemini", "claude", "openai", "openrouter"]
        else:
            provider_buckets = {
                "gemini": gem_chain,
                "claude": ant_chain,
                "openai": oai_chain,
                "groq": grq_chain,
                "openrouter": or_free_chain + or_paid_chain,
                "ollama": local_chain,
            }
            bucket_order = ["gemini", "claude", "openai", "groq", "openrouter", "ollama"]

        ordered_steps: list[dict] = []
        seen: set[tuple[str, str]] = set()

        def _append_step(prov: str, mod: str, tier: str) -> None:
            key = (prov, mod)
            if key not in seen:
                seen.add(key)
                ordered_steps.append({"provider": prov, "model": mod, "tier": tier})

        if self.forced_model and not self.forced_model.startswith("offline"):
            fm = self.forced_model
            pinned_prov = self._infer_provider(fm)
            _append_step(pinned_prov, fm, "forced")

            same_api_models = provider_buckets.get(pinned_prov, [])
            if not same_api_models:
                fallback_map = {
                    "gemini": gem_chain,
                    "claude": ant_chain,
                    "openai": oai_chain,
                    "groq": grq_chain,
                    "openrouter": or_free_chain + or_paid_chain,
                    "ollama": local_chain,
                }
                same_api_models = fallback_map.get(pinned_prov, [])

            for item in same_api_models:
                _append_step(item["provider"], item["model"], "same_api_fallback")

        for prov in bucket_order:
            for item in provider_buckets.get(prov, []):
                _append_step(item["provider"], item["model"], item["tier"])

        return ordered_steps + offline_chain

    def _call_provider(
        self,
        provider: str,
        model: str,
        prompt: str,
        audio_bytes: bytes | None = None,
        audio_mime: str = "audio/wav",
    ) -> str:
        if provider == "gemini":
            key = self.env.get("GEMINI_API_KEY", "")
            if not key:
                raise RuntimeError("No GEMINI_API_KEY in .env")
            parts: list[dict] = [{"text": prompt}]
            if audio_bytes:
                parts.append({
                    "inline_data": {
                        "mime_type": audio_mime,
                        "data": base64.b64encode(audio_bytes).decode("ascii"),
                    }
                })
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
            res = self._post_json(
                url,
                {},
                {
                    "contents": [{"parts": parts}],
                    "generationConfig": {"maxOutputTokens": self.max_tokens, "temperature": 0.2},
                },
            )
            return res["candidates"][0]["content"]["parts"][0]["text"].strip()

        if audio_bytes:
            raise RuntimeError("Direct voice input requires a Gemini model")

        if provider == "claude":
            key = self.env.get("ANTHROPIC_API_KEY", "")
            if not key:
                raise RuntimeError("No ANTHROPIC_API_KEY in .env")
            res = self._post_json(
                "https://api.anthropic.com/v1/messages",
                {"x-api-key": key, "anthropic-version": "2023-06-01"},
                {
                    "model": model,
                    "max_tokens": self.max_tokens,
                    "messages": [{"role": "user", "content": prompt}],
                },
            )
            return res["content"][0]["text"].strip()

        if provider == "openai":
            key = self.env.get("OPENAI_API_KEY", "")
            if not key:
                raise RuntimeError("No OPENAI_API_KEY in .env")
            res = self._post_json(
                "https://api.openai.com/v1/chat/completions",
                {"Authorization": f"Bearer {key}"},
                {
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_completion_tokens": self.max_tokens,
                },
            )
            return res["choices"][0]["message"]["content"].strip()

        if provider == "groq":
            key = self.env.get("GROQ_API_KEY", "")
            if not key:
                raise RuntimeError("No GROQ_API_KEY in .env")
            res = self._post_json(
                "https://api.groq.com/openai/v1/chat/completions",
                {"Authorization": f"Bearer {key}"},
                {
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": self.max_tokens,
                    "temperature": 0.2,
                },
            )
            return res["choices"][0]["message"]["content"].strip()

        if provider == "openrouter":
            key = self.env.get("OPENROUTER_API_KEY", "")
            if not key:
                raise RuntimeError("No OPENROUTER_API_KEY in .env")
            res = self._post_json(
                "https://openrouter.ai/api/v1/chat/completions",
                {"Authorization": f"Bearer {key}"},
                {
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": self.max_tokens,
                    "temperature": 0.2,
                },
            )
            return res["choices"][0]["message"]["content"].strip()

        if provider == "ollama":
            res = self._post_json(
                f"{self.ollama_url}/chat/completions",
                {"Authorization": "Bearer ollama"},
                {
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": self.max_tokens,
                    "temperature": 0.2,
                },
            )
            return res["choices"][0]["message"]["content"].strip()

        raise RuntimeError("Unknown provider")

    def _run_with_fallback(
        self,
        prompt: str,
        audio_bytes: bytes | None = None,
        audio_mime: str = "audio/wav",
    ) -> tuple[str | None, str, str]:
        """
        Executes prompt across the ordered cascade (pinned model -> same-API models -> next API keys).
        Returns (response_text_or_None, engine_label, fallback_notice).
        """
        cascade = self.build_cascade()
        pinned_name = self.forced_model if (self.forced_model and not self.forced_model.startswith("offline")) else None

        for step in cascade:
            if step["provider"] == "offline":
                notice = ""
                if pinned_name:
                    notice = f"⚠️ `{pinned_name}` & all API fallbacks unavailable — using offline engine."
                return None, "offline (deterministic-v1)", notice

            if audio_bytes and step["provider"] != "gemini":
                continue

            attempts = 2 if step["tier"] == "forced" else 1
            for attempt in range(attempts):
                try:
                    text = self._call_provider(
                        step["provider"],
                        step["model"],
                        prompt,
                        audio_bytes=audio_bytes,
                        audio_mime=audio_mime,
                    )
                    engine_label = f"{step['provider']}:{step['model']}"
                    notice = ""
                    if pinned_name and step["model"] != pinned_name:
                        if step["tier"] == "same_api_fallback":
                            notice = (
                                f"ℹ️ `{pinned_name}` hit rate/quota limit — switched to **`{engine_label}`** (same API)."
                            )
                        else:
                            notice = (
                                f"ℹ️ `{pinned_name}` & its API models exhausted — switched to **`{engine_label}`**."
                            )
                    return text, engine_label, notice
                except Exception:
                    if attempt == 0 and attempts > 1:
                        time.sleep(0.7)
                        continue
                    break

        return None, "offline (fallback)", ""

    @staticmethod
    def _offline_summary(stock: dict) -> str:
        triggers = ", ".join(stock.get("reasons", [])) or "Technical setup"
        headline = stock["headlines"][0] if stock.get("headlines") else "No fresh headline; driven by price/volume setup."
        return (
            f"  - **Setup:** Scored **{stock['score']}/100** (`{triggers}`), `{stock['day_chg_pct']:+.2f}%` today.\n"
            f"  - **Catalyst:** {headline}"
        )

    def summarize_stock(self, stock: dict) -> tuple[str, str]:
        raw_ticker = str(stock.get("ticker", ""))
        is_india = raw_ticker.endswith(".NS")
        clean_sym = raw_ticker.replace(".NS", "")
        market_label = "Indian NSE stock" if is_india else "US/Global security"
        curr = "₹" if is_india else "$"

        headlines_str = "\n".join(f"- {h}" for h in stock.get("headlines", [])) or "- None"
        prompt = (
            f"Summarize why {market_label} {clean_sym} ({curr}{stock['price_usd']}, {stock['day_chg_pct']:+.2f}% today, "
            f"RSI {stock['rsi_14']}, triggers: {', '.join(stock['reasons'])}) is flagged.\n"
            f"Headlines:\n{headlines_str}\n\n"
            f"Output strictly 2 indented Markdown bullets ('  - **Setup:** ...' and '  - **Catalyst:** ...'), under 45 words total."
        )

        text, engine_label, notice = self._run_with_fallback(prompt)
        if text is not None:
            full_md = f"{text}\n\n{notice}".strip() if notice else text
            return full_md, engine_label
        return self._offline_summary(stock), engine_label

    def chat(
        self,
        messages: list[dict[str, str]],
        system_context: str = "",
        max_reply_tokens: int = 2048,
        audio_bytes: bytes | None = None,
        audio_mime: str = "audio/wav",
    ) -> tuple[str, str, str]:
        """
        Multi-turn conversational assistant supporting both text and direct voice audio input.
        Returns (reply_text, engine_label, fallback_notice).
        """
        history_lines = []
        for m in messages[-10:]:
            role_tag = "User" if m["role"] == "user" else "Assistant"
            history_lines.append(f"{role_tag}: {m['content']}")
        convo_block = "\n".join(history_lines)

        voice_note = (
            "\nThe user also attached a voice recording for their latest question—listen to it directly and answer."
            if audio_bytes
            else ""
        )
        full_prompt = (
            f"{system_context}\n\n"
            f"Conversation:\n{convo_block}{voice_note}\n\n"
            f"Reply clearly, concisely, and practically as an equity & quantitative investing tutor. "
            f"Always complete your final sentence and never leave a heading unfinished."
        ).strip()

        orig_max = self.max_tokens
        self.max_tokens = max_reply_tokens
        try:
            text, engine_label, notice = self._run_with_fallback(
                full_prompt,
                audio_bytes=audio_bytes,
                audio_mime=audio_mime,
            )
            if text is not None:
                return text, engine_label, notice
            return (
                "No live LLM API key is active (or all configured models hit rate limits). "
                "Add or check your keys in **API Keys & Fallback Chain** in the sidebar.",
                engine_label,
                notice,
            )
        finally:
            self.max_tokens = orig_max