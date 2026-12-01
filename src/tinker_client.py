"""Shared Tinker OpenAI-compatible client, exact cost tracker, and hard budget circuit breaker."""

from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

TINKER_BASE_URL = "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1"
COST_LEDGER_PATH = ROOT / "data" / "passes" / "cost_ledger.jsonl"

# Prices in USD per 1M tokens: (prefill, cached_prefill, sample, train)
MODEL_PRICING: dict[str, tuple[float, float, float, float]] = {
    "thinkingmachines/Inkling-2-Mini:peft:65536:free": (0.0, 0.0, 0.0, 0.0),
    "thinkingmachines/Inkling-2-Mini": (0.15, 0.015, 0.50, 0.75),
    "thinkingmachines/Inkling-2-Small": (0.30, 0.03, 1.00, 1.50),
    "thinkingmachines/Inkling-Small": (0.58, 0.116, 1.44, 1.73),
    "thinkingmachines/Inkling": (1.87, 0.374, 4.68, 5.61),
    "deepseek-ai/DeepSeek-V4.1-Flash:peft:262144": (0.60, 0.12, 3.60, 4.98),
    "zai-org/GLM-5.3-Flash:peft:262144": (0.84, 0.168, 2.11, 5.58),
    "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16": (0.57, 0.114, 1.44, 1.276),
    "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16": (0.184, 0.037, 0.495, 0.44),
    "Qwen/Qwen3.6-35B-A3B": (0.30, 0.06, 0.90, 0.90),
    "Qwen/Qwen3.5-397B-A17B": (0.70, 0.14, 2.10, 2.10),
    "openai/gpt-oss-120b": (0.18, 0.036, 0.45, 0.50),
    "openai/gpt-oss-20b": (0.12, 0.024, 0.30, 0.35),
}


def lookup_pricing(model: str) -> tuple[float, float, float, float]:
    if model in MODEL_PRICING:
        return MODEL_PRICING[model]
    if ":free" in model:
        return (0.0, 0.0, 0.0, 0.0)
    # Match prefix (strips :peft:... or ;tinker://...)
    base = model.split(";")[0].split(":")[0]
    for k, v in MODEL_PRICING.items():
        if k.split(":")[0].lower() == base.lower() or base.lower().endswith(k.split("/")[-1].split(":")[0].lower()):
            return v
    # Conservative fallback
    return (1.00, 0.20, 3.00, 3.00)


class BudgetExceededError(RuntimeError):
    pass


class CostTracker:
    """Thread-safe token and USD budget tracker with hard stop and JSONL ledger."""

    def __init__(self, pass_name: str, max_budget_usd: float, ledger_path: Path = COST_LEDGER_PATH) -> None:
        self.pass_name = pass_name
        self.max_budget_usd = max_budget_usd
        self.ledger_path = ledger_path
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.prompt_tokens = 0
        self.cached_tokens = 0
        self.completion_tokens = 0
        self.train_tokens = 0
        self.calls = 0
        self.total_usd = 0.0

    def record(
        self,
        model: str,
        prompt_tokens: int = 0,
        cached_tokens: int = 0,
        completion_tokens: int = 0,
        train_tokens: int = 0,
    ) -> float:
        p_rate, c_rate, s_rate, t_rate = lookup_pricing(model)
        uncached_prompt = max(0, prompt_tokens - cached_tokens)
        cost = (
            (uncached_prompt / 1_000_000.0) * p_rate
            + (cached_tokens / 1_000_000.0) * c_rate
            + (completion_tokens / 1_000_000.0) * s_rate
            + (train_tokens / 1_000_000.0) * t_rate
        )
        with self._lock:
            self.prompt_tokens += prompt_tokens
            self.cached_tokens += cached_tokens
            self.completion_tokens += completion_tokens
            self.train_tokens += train_tokens
            self.calls += 1
            self.total_usd += cost
            entry = {
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "pass": self.pass_name,
                "model": model,
                "prompt_tokens": prompt_tokens,
                "cached_tokens": cached_tokens,
                "completion_tokens": completion_tokens,
                "train_tokens": train_tokens,
                "cost_usd": round(cost, 6),
                "pass_cum_usd": round(self.total_usd, 6),
            }
            with self.ledger_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
            if self.total_usd > self.max_budget_usd:
                raise BudgetExceededError(
                    f"Pass '{self.pass_name}' exceeded budget cap: ${self.total_usd:.4f} > ${self.max_budget_usd:.2f}"
                )
        return cost

    def check_budget(self) -> None:
        with self._lock:
            if self.total_usd >= self.max_budget_usd:
                raise BudgetExceededError(
                    f"Pass '{self.pass_name}' reached budget cap: ${self.total_usd:.4f} >= ${self.max_budget_usd:.2f}"
                )

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "pass": self.pass_name,
                "calls": self.calls,
                "prompt_tokens": self.prompt_tokens,
                "cached_tokens": self.cached_tokens,
                "completion_tokens": self.completion_tokens,
                "train_tokens": self.train_tokens,
                "total_usd": round(self.total_usd, 4),
                "max_budget_usd": self.max_budget_usd,
            }


def make_openai_client(timeout: float = 180.0) -> OpenAI:
    api_key = os.environ.get("TINKER_API_KEY")
    if not api_key:
        raise RuntimeError("TINKER_API_KEY not found in environment or .env")
    return OpenAI(base_url=TINKER_BASE_URL, api_key=api_key, timeout=timeout)


def extract_json_payload(text: str) -> Any:
    """Robustly parse a JSON object or array from model output (handling markdown fences or <think> tags)."""
    # Strip <think>...</think> reasoning blocks if present
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    # Try fenced ```json block first
    m = re.search(r"```(?:json)?\s*([\[{].*?[\]}])\s*```", cleaned, flags=re.S)
    if m:
        cleaned = m.group(1).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    # Fallback: locate outermost {...} or [...]
    for open_ch, close_ch in [("{", "}"), ("[", "]")]:
        start = cleaned.find(open_ch)
        end = cleaned.rfind(close_ch)
        if start != -1 and end > start:
            try:
                return json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError(f"Could not parse JSON from output (len={len(text)}): {cleaned[:240]}")


def chat_json(
    client: OpenAI,
    tracker: CostTracker,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.4,
    max_tokens: int = 4096,
    retries: int = 4,
    reasoning_effort: str | None = "low",
    extra_body: dict[str, Any] | None = None,
) -> tuple[Any, str]:
    """Call Tinker chat completions with backoff, usage logging, and JSON extraction."""
    tracker.check_budget()
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            kwargs: dict[str, Any] = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if reasoning_effort and any(k in model.lower() for k in ["inkling-2", "inkling", "gpt-oss", "kimi"]):
                kwargs["reasoning_effort"] = reasoning_effort
            if extra_body:
                kwargs["extra_body"] = extra_body
            resp = client.chat.completions.create(**kwargs)
            usage = resp.usage
            pt = int(getattr(usage, "prompt_tokens", 0) or 0)
            ct = int(getattr(usage, "completion_tokens", 0) or 0)
            details = getattr(usage, "prompt_tokens_details", None)
            cached = int(getattr(details, "cached_tokens", 0) or 0) if details else 0
            tracker.record(model, prompt_tokens=pt, cached_tokens=cached, completion_tokens=ct)
            content = resp.choices[0].message.content or ""
            parsed = extract_json_payload(content)
            return parsed, content
        except BudgetExceededError:
            raise
        except Exception as exc:
            last_err = exc
            sleep_s = min(30.0, 2.0 * (2**attempt))
            time.sleep(sleep_s)
    raise RuntimeError(f"chat_json failed after {retries} attempts on {model}: {last_err}")
