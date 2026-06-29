"""Runtime bootstrap for the local/remote vLLM chat backend."""

from __future__ import annotations

import asyncio
import logging
import os
import shlex
import shutil
import signal
import subprocess
import time
from typing import Optional
from urllib.parse import urlparse

import httpx

from config import (
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_MODEL,
    LLM_STARTUP_WAIT_SECONDS,
    VLLM_SERVE_ARGS,
)

logger = logging.getLogger("survey")

_llm_ready = False
_vllm_proc: Optional[subprocess.Popen] = None


def is_llm_ready() -> bool:
    return _llm_ready


async def initialize() -> None:
    logger.info("=" * 55)
    logger.info("  Initializing text-chat LLM service")
    logger.info("=" * 55)
    await _check_llm()
    await _warmup_llm()
    logger.info("-" * 55)
    logger.info("  LLM : %s", f"READY (vLLM / {LLM_MODEL})" if _llm_ready else "UNAVAILABLE")
    logger.info("=" * 55)


def _try_start_vllm() -> bool:
    vllm_bin = shutil.which("vllm")
    if not vllm_bin:
        logger.warning("[LLM] 'vllm' not found in PATH - cannot auto-start")
        return False
    cmd = [vllm_bin, "serve", LLM_MODEL, *shlex.split(VLLM_SERVE_ARGS or "")]
    global _vllm_proc
    vllm_env = os.environ.copy()
    vllm_env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    try:
        log_handle = open("/tmp/vllm.log", "ab", buffering=0)
        _vllm_proc = subprocess.Popen(
            cmd,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=vllm_env,
        )
        logger.info("[LLM] Started vLLM in background: %s", " ".join(cmd))
        return True
    except Exception as exc:
        logger.warning("[LLM] Failed to start vLLM: %s", exc)
        return False


async def _vllm_models_reachable(base_url: str) -> bool:
    try:
        async with httpx.AsyncClient(timeout=3) as client:
            resp = await client.get(base_url.rstrip("/") + "/models")
            if resp.status_code != 200:
                return False
            payload = resp.json()
            return bool(payload.get("data"))
    except Exception:
        return False


def _is_local_base(base: str) -> bool:
    host = (urlparse(base).hostname or "").lower()
    return host in {"localhost", "127.0.0.1", "0.0.0.0", "::1", ""}


async def _check_llm() -> None:
    global _llm_ready
    base = (LLM_BASE_URL or "").rstrip("/")
    if not base:
        raise RuntimeError("[LLM] LLM_BASE_URL is empty")

    if await _vllm_models_reachable(base):
        _llm_ready = True
        logger.info("[LLM] vLLM reachable at %s (model=%s)", base, LLM_MODEL)
        return

    if _is_local_base(base):
        logger.info("[LLM] vLLM not reachable - attempting local auto-start")
        if not _try_start_vllm():
            raise RuntimeError("[LLM] Could not launch vLLM process")
    else:
        logger.info("[LLM] remote vLLM at %s not reachable yet - waiting", base)

    wait_seconds = max(1, int(LLM_STARTUP_WAIT_SECONDS))
    poll_interval = 2
    deadline = time.monotonic() + wait_seconds
    last_log = 0.0
    while time.monotonic() < deadline:
        await asyncio.sleep(poll_interval)
        if await _vllm_models_reachable(base):
            _llm_ready = True
            logger.info("[LLM] vLLM reachable at %s (model=%s)", base, LLM_MODEL)
            return
        elapsed = wait_seconds - int(deadline - time.monotonic())
        if elapsed - last_log >= 30:
            last_log = elapsed
            logger.info("[LLM] still waiting for vLLM at %s ... %ss / %ss", base, elapsed, wait_seconds)

    target = "local" if _is_local_base(base) else f"remote ({base})"
    raise RuntimeError(f"[LLM] {target} vLLM is not reachable after {wait_seconds}s")


def _build_llm_warmup_payload() -> dict:
    from services.survey_agent import FILL_SLOT_JSON_SCHEMA, _build_system_prompt
    from services.survey_config_loader import load_survey_config

    system_prompt = _build_system_prompt(load_survey_config())
    return {
        "model": LLM_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "hello"},
        ],
        "max_tokens": 64,
        "temperature": 0.4,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "fill_slot_decision", "schema": FILL_SLOT_JSON_SCHEMA},
        },
    }


async def _warmup_llm() -> None:
    if not _llm_ready:
        return
    base = (LLM_BASE_URL or "").rstrip("/")
    headers = {"Content-Type": "application/json"}
    if LLM_API_KEY:
        headers["Authorization"] = f"Bearer {LLM_API_KEY}"

    try:
        payload = _build_llm_warmup_payload()
    except Exception:
        payload = {
            "model": LLM_MODEL,
            "messages": [{"role": "user", "content": "ping"}],
            "max_tokens": 4,
            "temperature": 0.0,
        }

    try:
        async with httpx.AsyncClient(timeout=90) as client:
            await client.post(f"{base}/chat/completions", json=payload, headers=headers)
        logger.info("[Warmup] LLM primed")
    except Exception:
        logger.warning("[Warmup] LLM warmup raised (non-fatal)")


def shutdown_vllm() -> None:
    global _vllm_proc
    proc = _vllm_proc
    if proc is None:
        return
    if proc.poll() is not None:
        _vllm_proc = None
        return
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGTERM)
        logger.info("[LLM] sent SIGTERM to vLLM process group pgid=%s", pgid)
    except Exception:
        _vllm_proc = None
        return
    for _ in range(50):
        if proc.poll() is not None:
            break
        time.sleep(0.1)
    if proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass
    _vllm_proc = None
