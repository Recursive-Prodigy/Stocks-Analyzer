import json
import re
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


class OmniLLMRouter:
    def __init__(
        self,
        mode: str = "free_first",
        forced_model: str | None = None,
        timeout_sec: int = 12,
        max_tokens: int = 180,
    ):
        self.env = load_project_env(ENV_FILE)
        self.mode = mode or self.env.get("LLM_MODE", "free_first")
        self.forced_model = forced_model
        self.timeout = timeout_sec
        self.max_tokens = max_tokens
        self.ollama_url = self.env.get("OLLAMA_BASE_URL", "http://localhost:11434/v1").rstrip("/")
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
        """Sorts newest major/minor versions first, preferring fast workhorse tiers for triage."""
        nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", model_id)]
        ver = nums[0] if nums else 0.0
        sub_ver = nums[1] if len(nums) > 1 else 0.0
        low = model_id.lower()
        tier_boost = 0
        if any(k in low for k in ("flash", "sol", "sonnet", "haiku", "luna", "terra")):
            tier_boost = 1
        return (ver, sub_ver, tier_boost, model_id)

    def discover_models(self) -> dict:
        """Queries live APIs & Ollama to auto-populate newest free, local, and paid models."""
        # 1. Gemini (Free & Paid via isolated .env GEMINI_API_KEY)
        gemini_models = []
        gemini_key = self.env.get("GEMINI_API_KEY", "")
        if gemini_key:
            try:
                data = self._get_json(
                    f"https://generativelanguage.googleapis.com/v1beta/models?key={gemini_key}"
                )
                for m in data.get("models", []):
                    name = m.get("name", "").replace("models/", "")
                    methods = m.get("supportedGenerationMethods", [])
                    if (
                        "generateContent" in methods
                        and "gemini" in name
                        and not any(x in name for x in ("embedding", "vision", "image", "audio", "tts", "aqa"))
                    ):
                        gemini_models.append(name)
                gemini_models.sort(key=self._version_sort_key, reverse=True)
            except Exception:
                pass
        if not gemini_models:
            gemini_models = ["gemini-3.5-flash-lite", "gemini-3.8-flash"]

        # 2. OpenRouter (Free & Paid catalog)
        or_free = ["openrouter/free"]
        or_paid = ["anthropic/claude-sonnet-5-5", "openai/gpt-6.1-sol"]
        try:
            data = self._get_json("https://openrouter.ai/api/v1/models")
            free_list = []
            for m in data.get("data", []):
                mid = m.get("id", "")
                pricing = m.get("pricing", {})
                if str(pricing.get("prompt", "1")) == "0" and str(pricing.get("completion", "1")) == "0":
                    free_list.append((m.get("created", 0), mid))
            free_list.sort(reverse=True)
            or_free.extend([mid for _, mid in free_list[:8]])
        except Exception:
            pass

        # 3. OpenAI / ChatGPT API (via isolated .env OPENAI_API_KEY)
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
                    if mid.startswith("gpt-") and not any(
                        x in mid for x in ("image", "audio", "realtime", "transcribe", "tts", "search", "instruct")
                    ):
                        openai_models.append(mid)
                openai_models.sort(key=self._version_sort_key, reverse=True)
            except Exception:
                pass
        if not openai_models:
            openai_models = ["gpt-6.1-sol", "gpt-6-luna", "gpt-6.1-terra"]

        # 4. Anthropic / Claude API (via isolated .env ANTHROPIC_API_KEY)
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
        if not claude_models:
            claude_models = ["claude-sonnet-5-5", "claude-haiku-5-5", "claude-opus-5-5"]

        # 5. Local Ollama (localhost:11434)
        local_models = []
        try:
            ollama_tags_url = self.ollama_url.replace("/v1", "/api/tags")
            data = self._get_json(ollama_tags_url)
            local_models = [m["name"] for m in data.get("models", []) if "name" in m]
        except Exception:
            pass

        catalog = {
            "updated_at": datetime.now().isoformat(),
            "gemini": list(dict.fromkeys(gemini_models))[:6],
            "openrouter_free": list(dict.fromkeys(or_free))[:8],
            "openai_paid": list(dict.fromkeys(openai_models))[:6],
            "claude_paid": list(dict.fromkeys(claude_models))[:6],
            "openrouter_paid": or_paid,
            "local_ollama": local_models,
        }
        MODEL_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        MODEL_CACHE_PATH.write_text(json.dumps(catalog, indent=2), encoding="utf-8")
        return catalog

    def _load_or_refresh_catalog(self, force_refresh: bool = False) -> dict:
        if not force_refresh and MODEL_CACHE_PATH.exists():
            try:
                cached = json.loads(MODEL_CACHE_PATH.read_text(encoding="utf-8"))
                age = datetime.now() - datetime.fromisoformat(cached["updated_at"])
                if age < timedelta(hours=24):
                    return cached
            except Exception:
                pass
        return self.discover_models()

    def build_cascade(self) -> list[dict]:
        """Builds ordered (provider, model, tier) execution chain based on active mode."""
        c = self.catalog
        free_chain = (
            [{"provider": "gemini", "model": m, "tier": "free"} for m in c.get("gemini", [])[:3]]
            + [{"provider": "openrouter", "model": m, "tier": "free"} for m in c.get("openrouter_free", [])[:4]]
        )
        local_chain = [
            {"provider": "ollama", "model": m, "tier": "local"} for m in c.get("local_ollama", [])
        ]
        paid_chain = (
            [{"provider": "claude", "model": m, "tier": "paid"} for m in c.get("claude_paid", [])[:2]]
            + [{"provider": "openai", "model": m, "tier": "paid"} for m in c.get("openai_paid", [])[:2]]
            + [{"provider": "openrouter", "model": m, "tier": "paid"} for m in c.get("openrouter_paid", [])[:2]]
            + [{"provider": "gemini", "model": m, "tier": "paid"} for m in c.get("gemini", [])[:2]]
        )
        offline_chain = [{"provider": "offline", "model": "deterministic-v1", "tier": "offline"}]

        if self.forced_model:
            fm = self.forced_model
            if "/" in fm:
                prov = "openrouter"
            elif fm.startswith("claude-"):
                prov = "claude"
            elif fm.startswith(("gpt-", "o1", "o3", "o4")):
                prov = "openai"
            elif fm.startswith("gemini-"):
                prov = "gemini"
            else:
                prov = "ollama"
            return [{"provider": prov, "model": fm, "tier": "forced"}] + offline_chain

        if self.mode == "local_only":
            return local_chain + offline_chain
        if self.mode == "paid_only":
            return paid_chain + offline_chain
        if self.mode == "offline_only":
            return offline_chain
        return free_chain + local_chain + paid_chain + offline_chain

    def _call_provider(self, provider: str, model: str, prompt: str) -> str:
        if provider == "gemini":
            key = self.env.get("GEMINI_API_KEY", "")
            if not key:
                raise RuntimeError("No GEMINI_API_KEY in .env")
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
            res = self._post_json(
                url,
                {},
                {
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {"maxOutputTokens": self.max_tokens, "temperature": 0.2},
                },
            )
            return res["candidates"][0]["content"]["parts"][0]["text"].strip()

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

        for step in self.build_cascade():
            if step["provider"] == "offline":
                return self._offline_summary(stock), "offline (deterministic-v1)"
            try:
                text = self._call_provider(step["provider"], step["model"], prompt)
                return text, f"{step['provider']}:{step['model']}"
            except Exception:
                continue

        return self._offline_summary(stock), "offline (fallback)"