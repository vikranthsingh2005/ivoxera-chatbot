"""Environment configuration for the iVoxera text-chat survey app."""

from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


SURVEY_CONFIG_PATH = os.path.abspath(os.environ.get("SURVEY_CONFIG_PATH", "./survey_config.json"))
PERSONA_NAME = os.environ.get("PERSONA_NAME", "").strip()

AWS_REGION = (
    os.environ.get("AWS_REGION", "").strip()
    or os.environ.get("AWS_DEFAULT_REGION", "").strip()
)
S3_BUCKET = os.environ.get("S3_BUCKET", "").strip()
CLOUDWATCH_NAMESPACE = os.environ.get("CLOUDWATCH_NAMESPACE", "iVoxera/Survey").strip()

DASHBOARD_USER = os.environ.get("DASHBOARD_USER", "").strip()
DASHBOARD_PASSWORD = os.environ.get("DASHBOARD_PASSWORD", "").strip()
DASHBOARD_SESSION_LIMIT = _env_int("DASHBOARD_SESSION_LIMIT", 50)
# SQLite file where completed sessions (summary + full transcript) are
# persisted so they survive restarts. Empty string disables persistence.
_SESSION_DB_RAW = os.environ.get("SESSION_DB_FILE", "./data/sessions.db").strip()
SESSION_DB_FILE = os.path.abspath(_SESSION_DB_RAW) if _SESSION_DB_RAW else ""
LLM_UNHEALTHY_MS = _env_int("LLM_UNHEALTHY_MS", 5000)
SLOT_STUCK_SECONDS = _env_int("SLOT_STUCK_SECONDS", 60)

HF_TOKEN = (
    os.environ.get("HF_TOKEN")
    or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    or ""
).strip()
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN
    os.environ["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN
    os.environ.setdefault("HUGGINGFACE_HUB_TOKEN", HF_TOKEN)

LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "http://localhost:8000/v1")
LLM_API_KEY = os.environ.get("LLM_API_KEY", "")
LLM_MODEL = os.environ.get("LLM_MODEL", "Qwen/Qwen3-14B-FP8")
# Optional second OpenAI-compatible endpoint used automatically when the
# primary is unreachable (connection refused / timed out before any output).
LLM_FALLBACK_BASE_URL = os.environ.get("LLM_FALLBACK_BASE_URL", "").strip()
LLM_FALLBACK_API_KEY = os.environ.get("LLM_FALLBACK_API_KEY", "").strip()
LLM_FALLBACK_MODEL = os.environ.get("LLM_FALLBACK_MODEL", "").strip()
LLM_TIMEOUT_SECONDS = _env_float("LLM_TIMEOUT_SECONDS", 12.0)
TURN_LLM_BUDGET_SECONDS = _env_float("TURN_LLM_BUDGET_SECONDS", 16.0)
LLM_STARTUP_WAIT_SECONDS = _env_int("LLM_STARTUP_WAIT_SECONDS", 600)
VLLM_SERVE_ARGS = os.environ.get(
    "VLLM_SERVE_ARGS",
    "--host 0.0.0.0 --port 8000 "
    "--gpu-memory-utilization 0.82 "
    "--max-model-len 24576 "
    "--max-num-seqs 4 "
    "--enable-prefix-caching "
    "--enable-auto-tool-choice "
    "--tool-call-parser hermes "
    "--guided-decoding-backend xgrammar",
)

# The text-chat runtime is single-stage. These are retained only because
# SurveyAgent imports the knobs while its shared survey state machine is reused.
SINGLE_STAGE_AGENT = True
TURN_MANAGER_ENABLED = _env_bool("TURN_MANAGER_ENABLED", False)
TURN_MANAGER_LLM_CLASSIFIER = _env_bool("TURN_MANAGER_LLM_CLASSIFIER", False)
TURN_MANAGER_MIN_CONFIDENCE = _env_float("TURN_MANAGER_MIN_CONFIDENCE", 0.65)
