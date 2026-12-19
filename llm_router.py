import base64
import json
import re
import sqlite3
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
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
TOKEN_DB_PATH = DATA_DIR / "token_ledger.db"

ACTIVE_KEY_VARS = ("GEMINI_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GROQ_API_KEY")

# OpenAI complimentary daily token program buckets (resets at 00:00 UTC)
OPENAI_FREE_250K_MODELS = {
    "gpt-5.4",
    "gpt-5.2",
    "gpt-5.1",
    "gpt-5",
    "gpt-4.1",
    "gpt-4o",
    "o1",
    "o3",
}
OPENAI_FREE_2500K_MODELS = {
    "gpt-5.4-mini",
    "gpt-5.4-nano",
    "gpt-5-mini",
    "gpt-5-nano",
    "gpt-4.1-mini",
    "gpt-4.1-nano",
    "gpt-4o-mini",
    "o3-mini",
    "o4-mini",
}

# Approximate per-1M token rates (input $/1M, output $/1M) for local credit tracking
MODEL_RATES_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-5.4": (2.50, 15.00),
    "gpt-5.2": (1.75, 14.00),
    "gpt-5.1": (1.25, 10.00),
    "gpt-5": (1.25, 10.00),
    "gpt-5-mini": (0.25, 2.00),
    "gpt-5-nano": (0.05, 0.40),
    "gpt-5.4-mini": (0.75, 4.50),
    "gpt-5.4-nano": (0.20, 1.25),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "o3": (2.00, 8.00),
    "o3-mini": (1.10, 4.40),
    "o4-mini": (1.10, 4.40),
    "claude-fable-5-2": (8.00, 40.00),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-opus-4-6": (5.00, 25.00),
    "claude-sonnet-4-6": (3.00, 15.00),
    "claude-haiku-4-5": (0.50, 2.50),
}


def classify_openai_free_bucket(model_id: str) -> str | None:
    """Returns '250k', '2500k', or None if the OpenAI model is not in the daily free pools."""
    low = model_id.lower().strip()
    if low in OPENAI_FREE_2500K_MODELS:
        return "2500k"
    if low in OPENAI_FREE_250K_MODELS:
        return "250k"
    return None


def estimate_call_cost_usd(provider: str, model_id: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Estimates USD cost for a single call using closest model rate table."""
    if provider in ("gemini", "groq", "ollama", "offline"):
        return 0.0
    low = model_id.lower().strip()
    in_rate, out_rate = 0.0, 0.0
    if low in MODEL_RATES_PER_1M:
        in_rate, out_rate = MODEL_RATES_PER_1M[low]
    else:
        for k, rates in sorted(MODEL_RATES_PER_1M.items(), key=lambda x: len(x[0]), reverse=True):
            if low.startswith(k):
                in_rate, out_rate = rates
                break
        if in_rate == 0.0 and out_rate == 0.0:
            if provider == "claude":
                in_rate, out_rate = (0.10, 0.50) if "haiku" in low else ((4.00, 20.00) if "opus" in low else (2.00, 10.00))
            elif provider == "openai":
                in_rate, out_rate = (0.25, 2.00) if ("mini" in low or "nano" in low) else (2.00, 10.00)
    return round(((prompt_tokens * in_rate) + (completion_tokens * out_rate)) / 1_000_000.0, 6)


class TokenLedger:
    """SQLite telemetry store tracking UTC daily token pools and estimated paid credit burn."""

    def __init__(self, db_path: Path = TOKEN_DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS token_usage_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts_utc TEXT NOT NULL,
                    utc_date TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    free_bucket TEXT DEFAULT '',
                    prompt_tokens INTEGER DEFAULT 0,
                    completion_tokens INTEGER DEFAULT 0,
                    total_tokens INTEGER DEFAULT 0,
                    est_cost_usd REAL DEFAULT 0.0,
                    covered_by_free INTEGER DEFAULT 0
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS provider_budgets (
                    provider TEXT PRIMARY KEY,
                    initial_credit_usd REAL DEFAULT 0.0,
                    reset_ts_utc TEXT NOT NULL
                )
            """)
            now_iso = datetime.now(timezone.utc).isoformat()
            conn.execute(
                "INSERT OR IGNORE INTO provider_budgets (provider, initial_credit_usd, reset_ts_utc) VALUES ('openai', 10.00, ?)",
                (now_iso,),
            )
            conn.execute(
                "INSERT OR IGNORE INTO provider_budgets (provider, initial_credit_usd, reset_ts_utc) VALUES ('claude', 9.94, ?)",
                (now_iso,),
            )
            conn.commit()

    def get_openai_utc_usage(self, utc_date_str: str | None = None) -> dict[str, int]:
        today_utc = utc_date_str or datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute(
                "SELECT free_bucket, COALESCE(SUM(total_tokens), 0) FROM token_usage_log "
                "WHERE provider = 'openai' AND utc_date = ? GROUP BY free_bucket",
                (today_utc,),
            )
            sums = {row[0]: int(row[1]) for row in cur.fetchall()}
        return {
            "250k_used": sums.get("250k", 0),
            "2500k_used": sums.get("2500k", 0),
            "utc_date": today_utc,
        }

    def record_call(
        self,
        provider: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        openai_sharing_enabled: bool = True,
    ) -> None:
        now_utc = datetime.now(timezone.utc)
        utc_date = now_utc.strftime("%Y-%m-%d")
        total_tok = max(0, int(prompt_tokens) + int(completion_tokens))
        bucket = classify_openai_free_bucket(model) if provider == "openai" else None
        raw_cost = estimate_call_cost_usd(provider, model, int(prompt_tokens), int(completion_tokens))

        covered = 0
        billed_cost = raw_cost
        if provider == "openai" and openai_sharing_enabled and bucket in ("250k", "2500k"):
            usage_today = self.get_openai_utc_usage(utc_date)
            if bucket == "250k" and (usage_today["250k_used"] + total_tok) <= 250_000:
                covered = 1
                billed_cost = 0.0
            elif bucket == "2500k" and (usage_today["2500k_used"] + total_tok) <= 2_500_000:
                covered = 1
                billed_cost = 0.0

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO token_usage_log (
                    ts_utc, utc_date, provider, model, free_bucket,
                    prompt_tokens, completion_tokens, total_tokens, est_cost_usd, covered_by_free
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now_utc.isoformat(),
                    utc_date,
                    provider,
                    model,
                    bucket or "",
                    int(prompt_tokens),
                    int(completion_tokens),
                    total_tok,
                    round(billed_cost, 6),
                    covered,
                ),
            )
            conn.commit()

    def set_provider_balance(self, provider: str, current_balance_usd: float) -> None:
        """Calibrates remaining balance to match your live OpenAI/Anthropic billing page."""
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO provider_budgets (provider, initial_credit_usd, reset_ts_utc)
                VALUES (?, ?, ?)
                ON CONFLICT(provider) DO UPDATE SET
                    initial_credit_usd = excluded.initial_credit_usd,
                    reset_ts_utc = excluded.reset_ts_utc
                """,
                (provider, round(float(current_balance_usd), 4), now_iso),
            )
            conn.commit()

    def get_dashboard_stats(self) -> dict:
        now_utc = datetime.now(timezone.utc)
        today_utc = now_utc.strftime("%Y-%m-%d")
        next_reset_utc = (now_utc + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        mins_to_reset = max(1, int((next_reset_utc - now_utc).total_seconds() // 60))
        hrs_rem, mins_rem = divmod(mins_to_reset, 60)

        oai_today = self.get_openai_utc_usage(today_utc)
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute("SELECT provider, initial_credit_usd, reset_ts_utc FROM provider_budgets")
            budgets = {r[0]: (float(r[1]), str(r[2])) for r in cur.fetchall()}

            balances: dict[str, dict] = {}
            for prov in ("openai", "claude"):
                init_bal, reset_ts = budgets.get(prov, (10.0 if prov == "openai" else 9.94, "1970-01-01T00:00:00+00:00"))
                cur.execute(
                    "SELECT COALESCE(SUM(est_cost_usd), 0.0), COALESCE(SUM(total_tokens), 0) "
                    "FROM token_usage_log WHERE provider = ? AND ts_utc >= ?",
                    (prov, reset_ts),
                )
                spent, tot_toks = cur.fetchone()
                spent_f = float(spent or 0.0)
                balances[prov] = {
                    "starting_usd": round(init_bal, 2),
                    "spent_usd": round(spent_f, 4),
                    "remaining_usd": max(0.0, round(init_bal - spent_f, 4)),
                    "tokens_since_sync": int(tot_toks or 0),
                }

            cur.execute(
                "SELECT provider, COALESCE(SUM(total_tokens), 0), COUNT(*) "
                "FROM token_usage_log WHERE utc_date = ? GROUP BY provider",
                (today_utc,),
            )
            today_by_prov = {r[0]: {"tokens": int(r[1]), "calls": int(r[2])} for r in cur.fetchall()}

        return {
            "utc_date": today_utc,
            "reset_in": f"{hrs_rem}h {mins_rem}m (00:00 UTC)",
            "oai_250k_used": oai_today["250k_used"],
            "oai_250k_left": max(0, 250_000 - oai_today["250k_used"]),
            "oai_2500k_used": oai_today["2500k_used"],
            "oai_2500k_left": max(0, 2_500_000 - oai_today["2500k_used"]),
            "balances": balances,
            "today_by_prov": today_by_prov,
        }


class OmniLLMRouter:
    def __init__(
        self,
        mode: str = "free_first",
        forced_model: str | None = None,
        timeout_sec: int = 22,
        max_tokens: int = 180,
    ):
        self.env = load_project_env(ENV_FILE)
        self.mode = mode or self.env.get("LLM_MODE", "free_first")
        self.forced_model = forced_model
        self.timeout = timeout_sec
        self.max_tokens = max_tokens
        raw_ollama = self.env.get("OLLAMA_BASE_URL", "http://localhost:11434/v1").rstrip("/")
        self.ollama_url = raw_ollama if raw_ollama.endswith("/v1") else f"{raw_ollama}/v1"
        self.ledger = TokenLedger(TOKEN_DB_PATH)
        self.catalog = self._load_or_refresh_catalog(force_refresh=False)

    def _get_json(self, url: str, headers: dict | None = None) -> dict:
        req_headers = {"User-Agent": "Stocks-Analyzer/1.0", **(headers or {})}
        req = urllib.request.Request(url, headers=req_headers, method="GET")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _post_json(self, url: str, headers: dict, payload: dict, timeout_override: int | None = None) -> dict:
        req_headers = {
            "Content-Type": "application/json",
            "User-Agent": "Stocks-Analyzer/1.0",
            **headers,
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=req_headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_override or self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))


    @staticmethod
    def _is_rest_text_model(provider: str, mid: str) -> bool:
        """Filters out TTS (Orpheus), guard/safeguard classifiers, live audio, and legacy endpoints."""
        low = mid.lower()
        blocked_tokens = (
            "live",
            "embedding",
            "imagen",
            "veo",
            "aqa",
            "tts",
            "orpheus",
            "whisper",
            "guard",
            "safeguard",
            "moderation",
            "robotics",
            "computer-use",
            "deep-research",
            "vision",
            "audio",
            "realtime",
            "transcribe",
            "instruct",
        )
        if any(bad in low for bad in blocked_tokens):
            return False
        if provider == "gemini" and any(old in low for old in ("gemini-2.5", "gemini-2.0", "gemini-1.")):
            return False
        return True

    @staticmethod
    def _version_sort_key(model_id: str) -> tuple:
        nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", model_id)]
        ver = nums[0] if nums else 0.0
        sub_ver = nums[1] if len(nums) > 1 else 0.0
        low = model_id.lower()
        tier_boost = 0
        if any(k in low for k in ("reasoning", "allam", "lfm-3", "qwq", "-r1", "ember", "think")):
            tier_boost = -1
        elif any(k in low for k in ("lite", "flash", "sonnet", "haiku", "mini", "nano", "llama-3.3", "llama-3.1")):
            tier_boost = 1
        return (ver, sub_ver, tier_boost, model_id)

    def discover_models(self) -> dict:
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
                            and self._is_rest_text_model("gemini", name)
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
                    if mid.startswith("claude-") and self._is_rest_text_model("claude", mid):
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
                    if mid.startswith(("gpt-", "o1", "o3", "o4")) and self._is_rest_text_model("openai", mid):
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
                    if mid and self._is_rest_text_model("groq", mid):
                        groq_models.append(mid)
                groq_models.sort(key=self._version_sort_key, reverse=True)
            except Exception:
                pass

        local_models = []
        try:
            ollama_tags_url = self.ollama_url.replace("/v1", "/api/tags")
            data = self._get_json(ollama_tags_url)
            local_models = [m["name"] for m in data.get("models", []) if "name" in m]
        except Exception:
            pass

        active_keys = [k for k in ACTIVE_KEY_VARS if self.env.get(k)]
        catalog = {
            "updated_at": datetime.now().isoformat(),
            "active_keys": active_keys,
            "gemini": list(dict.fromkeys(gemini_models)),
            "gemini_live": list(dict.fromkeys(gemini_live_models)),
            "claude_paid": list(dict.fromkeys(claude_models)),
            "openai_paid": list(dict.fromkeys(openai_models)),
            "groq_free": list(dict.fromkeys(groq_models)),
            "local_ollama": list(dict.fromkeys(local_models)),
        }
        MODEL_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        MODEL_CACHE_PATH.write_text(json.dumps(catalog, indent=2), encoding="utf-8")
        return catalog

    def _load_or_refresh_catalog(self, force_refresh: bool = False) -> dict:
        current_keys = [k for k in ACTIVE_KEY_VARS if self.env.get(k)]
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
                    url = (
                        f"https://generativelanguage.googleapis.com/v1beta/voices"
                        f"?type=prebuilt&page_size=1000&key={gemini_key}"
                    )
                    if page_token:
                        url += f"&page_token={urllib.parse.quote(page_token)}"
                    data = self._get_json(url)
                    for v in data.get("voices", []):
                        raw_name = (v.get("id") or v.get("name") or "").replace("voices/", "").strip()
                        if not raw_name or raw_name in seen_ids:
                            continue
                        disp = (v.get("display_name") or v.get("displayName") or raw_name).strip()
                        v_type = str(v.get("type") or "prebuilt").strip().lower()
                        context = str(v.get("context") or "").strip()
                        accent = str(v.get("accent") or "").strip()
                        gender = str(v.get("gender") or "").strip().title()
                        lang = str(v.get("language_code") or v.get("languageCode") or "").strip()

                        details = [x for x in (context, accent, gender, lang) if x]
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

        voices.sort(key=lambda x: x["display_name"].lower())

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
        c = self.catalog
        gem_clean = [m for m in c.get("gemini", []) if self._is_rest_text_model("gemini", m)]
        groq_clean = [m for m in c.get("groq_free", []) if self._is_rest_text_model("groq", m)]

        if mode == "offline_only":
            return ["offline (deterministic-v1)"]
        if mode == "local_only":
            models = c.get("local_ollama", [])
            return ["auto (cascade)"] + models if models else ["offline (no local ollama models found)"]
        if mode == "paid_only":
            models = gem_clean + c.get("claude_paid", []) + c.get("openai_paid", [])
            return ["auto (cascade)"] + list(dict.fromkeys(models))
        if mode == "all (free + paid)":
            models = (
                gem_clean
                + groq_clean
                + c.get("claude_paid", [])
                + c.get("openai_paid", [])
                + c.get("local_ollama", [])
            )
            return ["auto (cascade)"] + list(dict.fromkeys(models))

        models = gem_clean + groq_clean + c.get("local_ollama", [])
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
        return "ollama"

    def build_cascade(self) -> list[dict]:
        c = self.catalog
        gem_chain = [{"provider": "gemini", "model": m, "tier": "api"} for m in c.get("gemini", []) if self._is_rest_text_model("gemini", m)]
        ant_chain = [{"provider": "claude", "model": m, "tier": "api"} for m in c.get("claude_paid", [])]
        oai_chain = [{"provider": "openai", "model": m, "tier": "api"} for m in c.get("openai_paid", [])]
        grq_chain = [{"provider": "groq", "model": m, "tier": "api"} for m in c.get("groq_free", []) if self._is_rest_text_model("groq", m)]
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
            }
            bucket_order = ["gemini", "claude", "openai"]
        elif self.mode == "all (free + paid)":
            provider_buckets = {
                "gemini": gem_chain,
                "groq": grq_chain,
                "claude": ant_chain,
                "openai": oai_chain,
                "ollama": local_chain,
            }
            bucket_order = ["gemini", "groq", "claude", "openai", "ollama"]
        else:
            provider_buckets = {
                "gemini": gem_chain,
                "groq": grq_chain,
                "ollama": local_chain,
            }
            bucket_order = ["gemini", "groq", "ollama"]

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
            for item in same_api_models[:2]:
                _append_step(item["provider"], item["model"], "same_api_fallback")

        for prov in bucket_order:
            for item in provider_buckets.get(prov, [])[:2]:
                _append_step(item["provider"], item["model"], item["tier"])

        return ordered_steps + offline_chain

    def get_provider_models_map(self, mode: str | None = None) -> dict[str, list[str]]:
        active_mode = mode or self.mode
        if active_mode == "offline_only":
            return {}

        c = self.catalog
        mapping: dict[str, list[str]] = {}

        if active_mode == "local_only":
            if c.get("local_ollama"):
                mapping["ollama"] = c["local_ollama"]
            return mapping

        if self.env.get("GEMINI_API_KEY") and c.get("gemini"):
            gem_rest = [m for m in c["gemini"] if self._is_rest_text_model("gemini", m)]
            if gem_rest:
                mapping["gemini"] = gem_rest

        if active_mode in ("paid_only", "all (free + paid)"):
            if self.env.get("ANTHROPIC_API_KEY") and c.get("claude_paid"):
                mapping["claude"] = c["claude_paid"]
            if self.env.get("OPENAI_API_KEY") and c.get("openai_paid"):
                mapping["openai"] = [m for m in c["openai_paid"] if self._is_rest_text_model("openai", m)]

        if active_mode in ("free_first", "all (free + paid)"):
            if self.env.get("GROQ_API_KEY") and c.get("groq_free"):
                groq_rest = [m for m in c["groq_free"] if self._is_rest_text_model("groq", m)]
                if groq_rest:
                    mapping["groq"] = groq_rest

        if active_mode in ("free_first", "all (free + paid)") and c.get("local_ollama"):
            mapping["ollama"] = c["local_ollama"]

        return mapping

    @staticmethod
    def pick_cost_safe_default(models: list[str]) -> str:
        if not models:
            return ""
        preferred_exact = (
            "gpt-5.4-mini",
            "gpt-4.1-mini",
            "gemini-3.5-flash",
            "gemini-3.5-flash-lite",
            "qwen/qwen3.8-27b",
            "llama-3.3-70b-versatile",
            "claude-haiku-5-5",
            "claude-sonnet-5-5",
            "claude-sonnet-4-6",
        )
        for pref in preferred_exact:
            if pref in models:
                return pref

        safe_keywords = ("flash", "lite", "sonnet", "haiku", "mini", "nano", "llama-3.3", "llama-3.1", "qwen3")
        for m in models:
            low = m.lower()
            if (
                any(k in low for k in safe_keywords)
                and not any(r in low for r in ("reasoning", "lfm-3", "qwq", "-r1", "ember", "think"))
                and not any(x in low for x in ("opus", "ultra", "pro", "o1", "o3"))
            ):
                return m
        return models[0]

    def call_provider_isolated(
        self,
        provider: str,
        pinned_model: str | None,
        prompt: str,
        max_tokens: int = 2048,
    ) -> tuple[str | None, str, str]:
        pmap = self.get_provider_models_map(mode=self.mode)
        avail = list(pmap.get(provider, []))
        if not avail:
            return None, f"{provider}:none", f"No active {self.mode} models for {provider}"

        def _fallback_priority(mid: str) -> tuple[int, str]:
            low = mid.lower()
            if any(k in low for k in ("gpt-5.4-mini", "gpt-4.1-mini", "gemini-3.5-flash", "qwen/qwen3", "claude-haiku")):
                return (1, mid)
            if any(k in low for k in ("reasoning", "allam", "gpt-oss", "lfm-3", "qwq", "-r1", "ember", "think")):
                return (3, mid)
            if any(k in low for k in ("opus", "ultra", "pro", "o1", "o3", "405b")):
                return (4, mid)
            return (2, mid)

        valid_pin = (
            pinned_model
            if (pinned_model and pinned_model in avail and self._is_rest_text_model(provider, pinned_model))
            else None
        )
        fallbacks = sorted([m for m in avail if m != valid_pin], key=_fallback_priority)[:2]
        chain = ([valid_pin] if valid_pin else []) + fallbacks

        orig_max = self.max_tokens
        self.max_tokens = max_tokens
        last_err = ""
        try:
            for idx, mod in enumerate(chain):
                try:
                    text = self._call_provider(provider, mod, prompt)
                    note = ""
                    if valid_pin and mod != valid_pin:
                        note = f"Fallback within {provider}: `{valid_pin}` failed → used `{mod}`"
                    return text, f"{provider}:{mod}", note
                except Exception as exc:
                    last_err = str(exc)
                    if any(code in last_err for code in ("HTTP Error 401", "HTTP Error 402", "HTTP Error 403")):
                        break
                    if idx < len(chain) - 1:
                        time.sleep(2.0 if "429" in last_err else 0.6)
                    continue
            return None, f"{provider}:failed", f"All {provider} models failed ({last_err[:120]})"
        finally:
            self.max_tokens = orig_max

    def _call_provider(
        self,
        provider: str,
        model: str,
        prompt: str,
        audio_bytes: bytes | None = None,
        audio_mime: str = "audio/wav",
    ) -> str:
        sharing_on = self.env.get("OPENAI_DATA_SHARING", "true").lower() in ("1", "true", "yes")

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

            gen_cfg: dict = {"maxOutputTokens": self.max_tokens, "temperature": 0.2}
            if model.lower().startswith(("gemini-3", "gemini-4")):
                gen_cfg["thinkingConfig"] = {"thinkingLevel": "LOW"}

            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
            res = self._post_json(
                url,
                {},
                {
                    "contents": [{"parts": parts}],
                    "generationConfig": gen_cfg,
                },
                timeout_override=45,
            )
            usage = res.get("usageMetadata") or {}
            self.ledger.record_call(
                "gemini",
                model,
                int(usage.get("promptTokenCount") or len(prompt) // 4),
                int(usage.get("candidatesTokenCount") or 0),
                openai_sharing_enabled=sharing_on,
            )
            cand = (res.get("candidates") or [{}])[0]
            resp_parts = cand.get("content", {}).get("parts", [])
            content = "".join(
                p.get("text", "") for p in resp_parts if not p.get("thought")
            ).strip()
            if not content:
                raise RuntimeError(f"Empty content from {model}")
            return content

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
                    "max_tokens": max(self.max_tokens, 2048),
                    "messages": [{"role": "user", "content": prompt}],
                },
                timeout_override=45,
            )
            usage = res.get("usage") or {}
            blocks = res.get("content") or []
            content = "".join(
                b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text"
            ).strip()
            if not content:
                content = "".join(
                    b.get("thinking", "") for b in blocks if isinstance(b, dict) and b.get("type") == "thinking"
                ).strip()

            self.ledger.record_call(
                "claude",
                model,
                int(usage.get("input_tokens") or len(prompt) // 4),
                int(usage.get("output_tokens") or len(content) // 4),
                openai_sharing_enabled=sharing_on,
            )
            if not content:
                raise RuntimeError(f"Empty text block from {model}")
            return content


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
            usage = res.get("usage") or {}
            content = res["choices"][0]["message"]["content"].strip()
            self.ledger.record_call(
                "openai",
                model,
                int(usage.get("prompt_tokens") or len(prompt) // 4),
                int(usage.get("completion_tokens") or len(content) // 4),
                openai_sharing_enabled=sharing_on,
            )
            return content

        if provider == "groq":
            key = self.env.get("GROQ_API_KEY", "")
            if not key:
                raise RuntimeError("No GROQ_API_KEY in .env")
            payload: dict = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": self.max_tokens,
                "temperature": 0.2,
            }
            low_m = model.lower()
            if "qwen3" in low_m:
                payload["reasoning_effort"] = "none"
            elif "gpt-oss" in low_m or "muse-spark" in low_m:
                payload["reasoning_effort"] = "low"
                payload["reasoning_format"] = "hidden"

            res = self._post_json(
                "https://api.groq.com/openai/v1/chat/completions",
                {"Authorization": f"Bearer {key}"},
                payload,
            )
            usage = res.get("usage") or {}
            content = (res["choices"][0]["message"].get("content") or "").strip()
            self.ledger.record_call(
                "groq",
                model,
                int(usage.get("prompt_tokens") or len(prompt) // 4),
                int(usage.get("completion_tokens") or len(content) // 4),
                openai_sharing_enabled=sharing_on,
            )
            if not content:
                raise RuntimeError(f"Empty content from {model}")
            return content

        if provider == "ollama":
            is_qwen3 = "qwen3" in model.lower()
            ollama_prompt = f"/no_think\n{prompt}" if is_qwen3 else prompt
            native_chat_url = self.ollama_url.replace("/v1", "/api/chat")
            native_payload: dict = {
                "model": model,
                "messages": [{"role": "user", "content": ollama_prompt}],
                "stream": False,
                "options": {
                    "num_predict": max(self.max_tokens, 1024),
                    "temperature": 0.2,
                },
            }
            if is_qwen3:
                native_payload["think"] = False

            try:
                res = self._post_json(native_chat_url, {}, native_payload, timeout_override=90)
                msg_obj = res.get("message") or {}
                raw_out = (msg_obj.get("content") or msg_obj.get("thinking") or "").strip()
            except Exception:
                res = self._post_json(
                    f"{self.ollama_url}/chat/completions",
                    {"Authorization": "Bearer ollama"},
                    {
                        "model": model,
                        "messages": [{"role": "user", "content": ollama_prompt}],
                        "max_tokens": max(self.max_tokens, 1024),
                        "temperature": 0.2,
                    },
                    timeout_override=90,
                )
                raw_out = (res["choices"][0]["message"].get("content") or "").strip()

            if "</think>" in raw_out:
                content = raw_out.split("</think>", 1)[1].strip()
            else:
                content = re.sub(r"<think>.*?</think>", "", raw_out, flags=re.DOTALL).strip()
            if not content:
                content = raw_out

            self.ledger.record_call("ollama", model, len(prompt) // 4, len(content) // 4, False)
            if not content:
                raise RuntimeError(f"Empty content from {model}")
            return content



        raise RuntimeError("Unknown provider")

    def _run_with_fallback(
        self,
        prompt: str,
        audio_bytes: bytes | None = None,
        audio_mime: str = "audio/wav",
    ) -> tuple[str | None, str, str]:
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
