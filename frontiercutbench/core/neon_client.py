"""High-concurrency, SHA-cached Gemini VLM judge client for FrontierCutBench."""
from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable
import requests

from frontiercutbench.core.paths import CACHE_DIR, read_json, write_json

DEFAULT_VLM_MODEL = os.environ.get("FRONTIERCUTBENCH_VLM_MODEL", "gemini-4-neon").strip()
DEFAULT_GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"


def resolve_neon_config(explicit_key: str | None = None) -> tuple[str, str]:
    """Resolve (endpoint_url, api_key) strictly from environment variables.

    Supported environment variables:
      - GEMINI_API_KEY (or FRONTIERCUTBENCH_VLM_API_KEY / NEON_API_KEY)
      - GEMINI_BASE_URL (or GOOGLE_GEMINI_BASE_URL / FRONTIERCUTBENCH_VLM_ENDPOINT)
      - FRONTIERCUTBENCH_VLM_MODEL (default: gemini-4-neon)
    """
    explicit_ep = (
        os.environ.get("FRONTIERCUTBENCH_VLM_ENDPOINT", "").strip()
        or os.environ.get("NEON_ENDPOINT", "").strip()
    )
    api_key = (
        (explicit_key or "").strip()
        or os.environ.get("FRONTIERCUTBENCH_VLM_API_KEY", "").strip()
        or os.environ.get("GEMINI_API_KEY", "").strip()
        or os.environ.get("NEON_API_KEY", "").strip()
        or os.environ.get("LLM_API_KEY", "").strip()
    )
    if not api_key:
        raise RuntimeError(
            "Missing VLM judge API key. Set GEMINI_API_KEY (or FRONTIERCUTBENCH_VLM_API_KEY) in your environment."
        )

    if explicit_ep:
        return explicit_ep, api_key

    base = (
        os.environ.get("GEMINI_BASE_URL", "").strip()
        or os.environ.get("GOOGLE_GEMINI_BASE_URL", "").strip()
        or DEFAULT_GEMINI_BASE
    ).rstrip("/")
    model = os.environ.get("FRONTIERCUTBENCH_VLM_MODEL", DEFAULT_VLM_MODEL).strip()
    if base.endswith("/v1beta") or base.endswith("/v1"):
        ep = f"{base}/models/{model}:generateContent"
    else:
        ep = f"{base}/v1beta/models/{model}:generateContent"
    return ep, api_key


NEON_ENDPOINT = os.environ.get(
    "FRONTIERCUTBENCH_VLM_ENDPOINT",
    f"{DEFAULT_GEMINI_BASE}/models/{DEFAULT_VLM_MODEL}:generateContent",
)
DEFAULT_API_KEY = os.environ.get("GEMINI_API_KEY", "")

_SESSION = requests.Session()
_ADAPTER = requests.adapters.HTTPAdapter(pool_connections=128, pool_maxsize=128)
_SESSION.mount("https://", _ADAPTER)
_SESSION.mount("http://", _ADAPTER)


def inline_part(mime_type: str, data: bytes) -> dict[str, Any]:
    return {
        "inlineData": {
            "mimeType": mime_type,
            "data": base64.b64encode(data).decode("ascii"),
        }
    }


def text_part(text: str) -> dict[str, Any]:
    return {"text": text}


def parts_fingerprint(parts: list[dict[str, Any]], tag: str = "") -> str:
    h = hashlib.sha256()
    if tag:
        h.update(tag.encode("utf-8"))
        h.update(b"\x00")
    for p in parts:
        if "text" in p:
            h.update(b"T:")
            h.update(p["text"].encode("utf-8"))
        elif "inlineData" in p:
            h.update(b"B:")
            h.update(p["inlineData"]["mimeType"].encode("utf-8"))
            h.update(b":")
            h.update(p["inlineData"]["data"].encode("ascii"))
        else:
            h.update(json.dumps(p, sort_keys=True, ensure_ascii=False).encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def extract_response_text(raw: dict[str, Any]) -> tuple[str, str]:
    cands = raw.get("candidates") or []
    if not cands:
        block = raw.get("promptFeedback", {}).get("blockReason")
        return "", str(block or "NO_CANDIDATES")
    cand = cands[0]
    reason = str(cand.get("finishReason") or "UNKNOWN")
    parts = cand.get("content", {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    return text, reason


def parse_json_text(text: str) -> Any:
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        # Try extracting outermost JSON object or array
        first_obj = s.find("{")
        first_arr = s.find("[")
        starts = [i for i in (first_obj, first_arr) if i != -1]
        if starts:
            start = min(starts)
            end_char = "}" if s[start] == "{" else "]"
            end = s.rfind(end_char)
            if end > start:
                return json.loads(s[start : end + 1])
        raise


def call_neon_json(
    parts: list[dict[str, Any]],
    *,
    cache_namespace: str,
    rule_version: str = "v1",
    thinking_level: str = "MEDIUM",
    max_output_tokens: int = 16000,
    temperature: float = 0.0,
    timeout: tuple[int, int] = (20, 480),
    max_retries: int = 8,
    api_key: str | None = None,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Call Gemini 4 Neon expecting JSON output, with SHA-keyed disk caching and retry logic.

    Returns dict:
      {
        'parsed': <parsed JSON object>,
        'finishReason': 'STOP',
        'modelVersion': ...,
        'usageMetadata': ...,
        'cache_key': ...,
        'cached': bool,
      }
    """
    endpoint, resolved_key = resolve_neon_config(api_key)
    tag = f"{rule_version}|think={thinking_level}|temp={temperature}"
    fp = parts_fingerprint(parts, tag=tag)
    cache_path = CACHE_DIR / cache_namespace / f"{fp}.json"

    if not force_refresh and cache_path.is_file():
        try:
            cached = read_json(cache_path)
            if cached.get("finishReason") == "STOP" and "parsed" in cached:
                cached["cached"] = True
                return cached
        except Exception:
            pass

    is_harbor = os.environ.get("FRONTIERCUTBENCH_HARBOR_VERIFIER") == "1"
    eff_retries = min(max_retries, 4) if is_harbor else max_retries
    eff_timeout = (min(timeout[0], 20), min(timeout[1], 240)) if is_harbor else timeout
    budgets = [max_output_tokens]
    if max_output_tokens < 24576:
        budgets.append(24576)

    last_err: Exception | None = None
    for budget in budgets:
        for attempt in range(eff_retries):
            payload: dict[str, Any] = {
                "contents": [{"role": "user", "parts": parts}],
                "generationConfig": {
                    "responseMimeType": "application/json",
                    "maxOutputTokens": budget,
                    "temperature": temperature,
                },
            }
            if thinking_level:
                payload["generationConfig"]["thinkingConfig"] = {
                    "thinkingLevel": thinking_level
                }
            t_req = time.time()
            try:
                if is_harbor:
                    print(
                        f"[neon] POST {endpoint} attempt={attempt+1}/{eff_retries} parts={len(parts)} budget={budget}",
                        file=sys.stderr,
                        flush=True,
                    )
                resp = _SESSION.post(
                    endpoint,
                    headers={
                        "Content-Type": "application/json",
                        "x-goog-api-key": resolved_key,
                    },
                    json=payload,
                    timeout=eff_timeout,
                    allow_redirects=False,
                )
                if is_harbor:
                    print(
                        f"[neon] HTTP {resp.status_code} in {time.time()-t_req:.1f}s",
                        file=sys.stderr,
                        flush=True,
                    )
                if resp.status_code in (429, 500, 502, 503, 504):
                    raise requests.HTTPError(
                        f"Transient HTTP {resp.status_code} ({time.time()-t_req:.1f}s): {resp.text[:300]}",
                        response=resp,
                    )
                if 400 <= resp.status_code < 500:
                    raise RuntimeError(
                        f"Non-retryable HTTP {resp.status_code} from {endpoint}: {resp.text[:500]}"
                    )
                resp.raise_for_status()
                raw = resp.json()
                text, reason = extract_response_text(raw)
                if reason == "MAX_TOKENS":
                    last_err = RuntimeError(f"MAX_TOKENS at budget={budget}")
                    break  # escalate budget
                if reason != "STOP":
                    raise RuntimeError(f"Neon non-STOP finishReason={reason}")
                parsed = parse_json_text(text)
                record = {
                    "cache_key": fp,
                    "rule_version": rule_version,
                    "finishReason": reason,
                    "modelVersion": raw.get("modelVersion"),
                    "usageMetadata": raw.get("usageMetadata"),
                    "parsed": parsed,
                    "cached": False,
                }
                write_json(cache_path, record)
                return record
            except RuntimeError as exc:
                if "Non-retryable HTTP" in str(exc):
                    raise
                last_err = exc
                wait = min(30.0 if is_harbor else 60.0, (2.0 ** min(attempt, 5)) + random.uniform(0.5, 3.0))
                time.sleep(wait)
            except Exception as exc:
                last_err = exc
                wait = min(30.0 if is_harbor else 60.0, (2.0 ** min(attempt, 5)) + random.uniform(0.5, 3.0))
                time.sleep(wait)

    raise RuntimeError(f"Neon call failed after retries (cache_key={fp}): {last_err}")


def run_parallel(
    items: list[Any],
    fn: Callable[[Any], Any],
    max_workers: int = 24,
) -> list[tuple[Any, Any, Exception | None]]:
    """Run fn over items in a ThreadPoolExecutor, returning (item, result, error) triples."""
    results: list[tuple[Any, Any, Exception | None]] = []
    if not items:
        return results
    with ThreadPoolExecutor(max_workers=min(max_workers, len(items))) as ex:
        fut_map = {ex.submit(fn, item): item for item in items}
        for fut in as_completed(fut_map):
            item = fut_map[fut]
            try:
                res = fut.result()
                results.append((item, res, None))
            except Exception as exc:
                results.append((item, None, exc))
    return results
