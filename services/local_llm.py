"""Async client for the local vLLM server (OpenAI-compatible).

Two entry points:

  - ``chat()``          : streamed chat completion. Yields incremental
                          content chunks plus an optional final tool
                          request. The orchestrator uses this to start text output
                          as soon as the first clause lands and to apply
                          the ``fill_slot`` tool request atomically at the
                          end.

  - ``chat_blocking()`` : non-streamed convenience wrapper used by the
                          rare repair path and unit tests.

A single ``httpx.AsyncClient`` is shared across all LLM requests for the
lifetime of the process. Opening a fresh connection per request was
adding ~80-200ms per turn against a warm local vLLM endpoint.

The streaming variant emits a tuple-shaped event stream::

    ("token", "text fragment")
    ("tool_call", {"name": "fill_slot", "arguments": {...}})
    ("done", {"latency_ms": 612})
    ("error", "human-readable message")
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any, AsyncIterator, Optional

import httpx

from config import (
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_FALLBACK_API_KEY,
    LLM_FALLBACK_BASE_URL,
    LLM_FALLBACK_MODEL,
    LLM_MODEL,
    LLM_TIMEOUT_SECONDS,
)

logger = logging.getLogger("survey")


# A single httpx.AsyncClient is reused for the whole process. httpx keeps
# the underlying connection pool warm so repeat requests reuse the same TCP/
# HTTP-2 connection to vLLM instead of paying a fresh setup cost.
_SHARED_CLIENT_LOCK = asyncio.Lock()
_SHARED_CLIENT: Optional[httpx.AsyncClient] = None


async def _get_shared_client(timeout: float) -> httpx.AsyncClient:
    global _SHARED_CLIENT
    if _SHARED_CLIENT is not None and not _SHARED_CLIENT.is_closed:
        return _SHARED_CLIENT
    async with _SHARED_CLIENT_LOCK:
        if _SHARED_CLIENT is not None and not _SHARED_CLIENT.is_closed:
            return _SHARED_CLIENT
        limits = httpx.Limits(
            max_keepalive_connections=8,
            max_connections=16,
            keepalive_expiry=300.0,
        )
        _SHARED_CLIENT = httpx.AsyncClient(timeout=timeout, limits=limits)
    return _SHARED_CLIENT


async def shutdown_shared_client() -> None:
    """Best-effort shutdown for app teardown. Safe to request multiple times."""
    global _SHARED_CLIENT
    client = _SHARED_CLIENT
    _SHARED_CLIENT = None
    if client is not None:
        try:
            await client.aclose()
        except Exception:
            pass


class LocalLLM:
    """Stateless wrapper around the local vLLM OpenAI-compat endpoint."""

    def __init__(self) -> None:
        self.base_url = (LLM_BASE_URL or "").rstrip("/")
        self.api_key = LLM_API_KEY
        self.model = LLM_MODEL
        self.fallback_base_url = (LLM_FALLBACK_BASE_URL or "").rstrip("/")
        self.fallback_api_key = LLM_FALLBACK_API_KEY
        self.fallback_model = LLM_FALLBACK_MODEL
        self.timeout = LLM_TIMEOUT_SECONDS
        self.last_latency_ms: float = 0.0

    def _endpoints(self) -> list[tuple[str, str, str]]:
        """(base_url, api_key, model) for the primary endpoint plus the
        optional fallback. The fallback is only attempted when the primary is
        unreachable before producing any output."""
        eps = [(self.base_url, self.api_key, self.model)]
        if self.fallback_base_url:
            eps.append(
                (
                    self.fallback_base_url,
                    self.fallback_api_key,
                    self.fallback_model or self.model,
                )
            )
        return eps

    # ------------------------------------------------------------------ stream
    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: Optional[list[dict[str, Any]]] = None,
        max_tokens: int = 256,
        temperature: float = 0.4,
        top_p: Optional[float] = None,
        presence_penalty: Optional[float] = None,
        frequency_penalty: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
        tool_choice: Optional[str] = None,
    ) -> AsyncIterator[tuple[str, Any]]:
        """Stream a chat completion. Yields ``(kind, payload)`` events.

        kind in {"token", "tool_call", "done", "error"}.

        ``tool_choice`` is forwarded verbatim when ``tools`` is set. Pass
        ``"required"`` to force the model to emit a tool request (used by
        the survey agent so the model cannot drop into free text and
        accidentally stream a wrong-flow next question to text output).
        """
        if not self.base_url:
            yield ("error", "LLM_BASE_URL not configured")
            return

        endpoints = self._endpoints()
        t0 = time.monotonic()
        tool_call_acc: dict[str, Any] = {}
        last_error: str = ""

        for attempt, (base_url, api_key, model) in enumerate(endpoints):
            url = base_url + "/chat/completions"
            headers = {"Content-Type": "application/json"}
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            payload: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": True,
            }
            if top_p is not None:
                payload["top_p"] = top_p
            if presence_penalty is not None:
                payload["presence_penalty"] = presence_penalty
            if frequency_penalty is not None:
                payload["frequency_penalty"] = frequency_penalty
            if repetition_penalty is not None:
                payload["repetition_penalty"] = repetition_penalty
            if tools:
                payload["tools"] = tools
                payload["tool_choice"] = tool_choice or "auto"

            t0 = time.monotonic()
            tool_call_acc = {}
            yielded_output = False
            last_error = ""
            try:
                client = await _get_shared_client(self.timeout)
                async with client.stream("POST", url, headers=headers, json=payload) as resp:
                    if resp.status_code >= 400:
                        body = await resp.aread()
                        yield ("error", f"HTTP {resp.status_code}: {body[:300].decode('utf-8', 'replace')}")
                        return
                    async for raw_line in resp.aiter_lines():
                        line = raw_line.strip()
                        if not line or not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        try:
                            evt = json.loads(data)
                        except json.JSONDecodeError:
                            continue
                        choices = evt.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta") or {}
                        content = delta.get("content")
                        if content:
                            yielded_output = True
                            yield ("token", content)
                        for tc in (delta.get("tool_calls") or []):
                            idx = tc.get("index", 0)
                            slot = tool_call_acc.setdefault(idx, {"name": "", "arguments": ""})
                            fn = tc.get("function") or {}
                            if fn.get("name"):
                                slot["name"] = fn["name"]
                            if fn.get("arguments"):
                                slot["arguments"] += fn["arguments"]
            except httpx.TimeoutException:
                self.last_latency_ms = (time.monotonic() - t0) * 1000.0
                last_error = f"timeout after {self.timeout:.1f}s"
            except httpx.ConnectError as e:
                last_error = f"connect error: {e}"
            except Exception as e:
                yield ("error", f"unexpected: {e}")
                return

            if not last_error:
                break
            # Primary unreachable/hung before producing anything: try the
            # fallback endpoint once. Never retry mid-stream (partial output
            # would be duplicated).
            if not yielded_output and attempt + 1 < len(endpoints):
                logger.warning(
                    "[llm] %s from %s - failing over to %s",
                    last_error,
                    base_url,
                    endpoints[attempt + 1][0],
                )
                continue
            yield ("error", last_error)
            return

        if last_error:
            yield ("error", last_error)
            return

        elapsed_ms = (time.monotonic() - t0) * 1000.0
        self.last_latency_ms = elapsed_ms

        for slot in tool_call_acc.values():
            name = slot.get("name") or ""
            args_raw = slot.get("arguments") or ""
            if not name:
                continue
            try:
                args = json.loads(args_raw) if args_raw else {}
            except json.JSONDecodeError as e:
                yield ("error", f"malformed tool_call args: {e}: {args_raw[:200]}")
                continue
            yield ("tool_call", {"name": name, "arguments": args})

        yield ("done", {"latency_ms": int(elapsed_ms)})

    # ------------------------------------------------------------------ blocking
    async def chat_blocking(
        self,
        messages: list[dict[str, Any]],
        tools: Optional[list[dict[str, Any]]] = None,
        max_tokens: int = 256,
        temperature: float = 0.4,
        top_p: Optional[float] = None,
        presence_penalty: Optional[float] = None,
        frequency_penalty: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
        response_format: Optional[dict[str, Any]] = None,
        disable_thinking: bool = False,
    ) -> dict[str, Any]:
        """Non-streamed chat. Returns ``{text, tool_call, latency_ms,
        error, finish_reason, raw_message, usage, response_format_used,
        http_status}``.

        If the server returns HTTP >=400 with ``response_format`` set,
        we transparently retry once without it.
        """
        empty_result: dict[str, Any] = {
            "text": "",
            "tool_call": None,
            "latency_ms": 0,
            "error": None,
            "finish_reason": None,
            "raw_message": {},
            "usage": None,
            "response_format_used": bool(response_format),
            "http_status": None,
        }
        if not self.base_url:
            empty_result["error"] = "LLM_BASE_URL not configured"
            return empty_result

        t0 = time.monotonic()
        response_format_used = bool(response_format)
        http_status: Optional[int] = None
        data: Optional[dict[str, Any]] = None
        endpoints = self._endpoints()

        for attempt, (base_url, api_key, model) in enumerate(endpoints):
            url = base_url + "/chat/completions"
            headers = {"Content-Type": "application/json"}
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            payload: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if top_p is not None:
                payload["top_p"] = top_p
            if presence_penalty is not None:
                payload["presence_penalty"] = presence_penalty
            if frequency_penalty is not None:
                payload["frequency_penalty"] = frequency_penalty
            if repetition_penalty is not None:
                payload["repetition_penalty"] = repetition_penalty
            if tools:
                payload["tools"] = tools
                payload["tool_choice"] = "auto"
            if response_format:
                payload["response_format"] = response_format
            if disable_thinking:
                # Qwen3 is a reasoning model: without this it emits a
                # <think>...</think> block that (a) burns the whole max_tokens
                # budget before any JSON/answer is produced (finish_reason=
                # 'length' -> empty result) and (b) can leak into text output. These
                # auxiliary requests (repair, inline answer) want a direct answer,
                # so turn thinking OFF at the chat-template level.
                payload["chat_template_kwargs"] = {"enable_thinking": False}

            t0 = time.monotonic()
            response_format_used = bool(response_format)
            http_status = None
            try:
                client = await _get_shared_client(self.timeout)
                resp = await client.post(url, headers=headers, json=payload)
                http_status = resp.status_code
                if resp.status_code >= 400 and response_format:
                    payload.pop("response_format", None)
                    response_format_used = False
                    resp = await client.post(url, headers=headers, json=payload)
                    http_status = resp.status_code
                if resp.status_code >= 400:
                    # Surface WHY the server rejected us. httpx's
                    # raise_for_status only carries the status line; the vLLM
                    # body explains the real cause (e.g. "maximum context
                    # length is N tokens. However, you requested M"), which is
                    # exactly what we need to diagnose mid-session 400s.
                    body_preview = ""
                    try:
                        body_preview = resp.text[:500]
                    except Exception:
                        body_preview = "<unreadable body>"
                    logger.warning(
                        "[chat_blocking] HTTP %s from %s body=%r",
                        resp.status_code,
                        url,
                        body_preview,
                    )
                resp.raise_for_status()
                data = resp.json()
                break
            except (httpx.TimeoutException, httpx.ConnectError) as e:
                if attempt + 1 < len(endpoints):
                    logger.warning(
                        "[chat_blocking] %s from %s - failing over to %s",
                        e,
                        base_url,
                        endpoints[attempt + 1][0],
                    )
                    continue
                return {
                    "text": "",
                    "tool_call": None,
                    "latency_ms": int((time.monotonic() - t0) * 1000),
                    "error": str(e),
                    "finish_reason": None,
                    "raw_message": {},
                    "usage": None,
                    "response_format_used": response_format_used,
                    "http_status": http_status,
                }
            except Exception as e:
                return {
                    "text": "",
                    "tool_call": None,
                    "latency_ms": int((time.monotonic() - t0) * 1000),
                    "error": str(e),
                    "finish_reason": None,
                    "raw_message": {},
                    "usage": None,
                    "response_format_used": response_format_used,
                    "http_status": http_status,
                }

        if data is None:
            return dict(empty_result, error="no LLM endpoint produced a response")

        elapsed_ms = (time.monotonic() - t0) * 1000.0
        self.last_latency_ms = elapsed_ms

        choices = data.get("choices") or [{}]
        choice0 = choices[0] if choices else {}
        msg = choice0.get("message") or {}
        finish_reason = choice0.get("finish_reason")
        usage = data.get("usage")
        text = msg.get("content") or ""
        tool_call: Optional[dict[str, Any]] = None
        for tc in (msg.get("tool_calls") or []):
            fn = tc.get("function") or {}
            if not fn.get("name"):
                continue
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            tool_call = {"name": fn["name"], "arguments": args}
            break

        return {
            "text": text,
            "tool_call": tool_call,
            "latency_ms": int(elapsed_ms),
            "error": None,
            "finish_reason": finish_reason,
            "raw_message": msg,
            "usage": usage,
            "response_format_used": response_format_used,
            "http_status": http_status,
        }

    async def chat_json_blocking(
        self,
        *,
        prompt: str,
        max_tokens: int = 200,
        system_prompt: Optional[str] = None,
        trace: Optional[list[dict[str, Any]]] = None,
        prefer_response_format: bool = False,
        disable_thinking: bool = True,
    ) -> str:
        """Blocking JSON helper. Single attempt - no retry loop.

        Returns the extracted JSON object string, or ``""`` if no JSON
        could be extracted. We do ONE request; if it fails, the participant
        decides recovery. The legacy 3-attempt loop was burning ~3s
        per misformatted response and was only needed by the deleted
        Stage 1 classifier.
        """
        sys_prompt = (
            system_prompt
            or "Return ONE valid JSON object only. No markdown, no prose, no code fences."
        )
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": prompt},
        ]
        kwargs: dict[str, Any] = {
            "max_tokens": max(max_tokens, 160),
            "temperature": 0.0,
            "disable_thinking": disable_thinking,
        }
        if prefer_response_format:
            kwargs["response_format"] = {"type": "json_object"}

        result = await self.chat_blocking(
            messages=messages,
            tools=None,
            **kwargs,
        )
        raw_text = (result.get("text") or "")
        stripped = raw_text.strip()
        if stripped.startswith("```"):
            stripped = stripped.strip("`")
            stripped = stripped.replace("json", "", 1).strip()
        start = stripped.find("{")
        end = stripped.rfind("}")
        extracted = stripped[start : end + 1] if start >= 0 and end > start else ""

        if trace is not None:
            trace.append(
                {
                    "attempt": "single",
                    "response_format_used": result.get("response_format_used"),
                    "http_status": result.get("http_status"),
                    "error": result.get("error"),
                    "finish_reason": result.get("finish_reason"),
                    "latency_ms": result.get("latency_ms"),
                    "raw_text_preview": raw_text[:240],
                    "extracted_preview": extracted[:240],
                }
            )

        if not extracted:
            logger.warning(
                "[chat_json_blocking] no JSON in response  "
                "finish_reason=%r http_status=%r error=%r raw_preview=%r",
                result.get("finish_reason"),
                result.get("http_status"),
                result.get("error"),
                raw_text[:240],
            )
        return extracted
