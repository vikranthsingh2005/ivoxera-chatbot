"""AWS observability - S3 uploads + CloudWatch metrics.

DynamoDB has been removed; live chat state is held in the in-process
session_store and surfaced by the dashboard directly. S3 receives
transcript.json and logs.txt per session. CloudWatch receives latency/event
metrics.

All public functions are safe no-ops when AWS is not configured (so
local development keeps working). All AWS requests are dispatched through
``asyncio.to_thread`` so they never block the event loop.

Enabled when AWS_REGION is set AND boto3 is importable. Individual
features can be disabled by leaving their env var empty:

    AWS_REGION                  (e.g. us-east-1)
    S3_BUCKET                   (e.g. ivoxera-survey-prod-2026)
    CLOUDWATCH_NAMESPACE        (default: iVoxera/Survey)
    WORKER_ID                   (defaults to EC2 instance id or hostname)
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import socket
from typing import Any, Optional

logger = logging.getLogger("survey.aws")

_AWS_REGION = (
    os.environ.get("AWS_REGION", "").strip()
    or os.environ.get("AWS_DEFAULT_REGION", "").strip()
)
_S3_BUCKET = os.environ.get("S3_BUCKET", "").strip()
_CW_NAMESPACE = os.environ.get("CLOUDWATCH_NAMESPACE", "iVoxera/Survey").strip()
_WORKER_ID = os.environ.get("WORKER_ID", "").strip() or socket.gethostname()

_boto3 = None
_s3 = None
_cw = None
_enabled = False


def _try_init() -> None:
    global _boto3, _s3, _cw, _enabled
    if _enabled or _boto3 is not None:
        return
    if not _AWS_REGION:
        logger.info("[AWS] AWS_REGION not set — observability disabled (local mode)")
        return
    try:
        import boto3  # type: ignore
    except Exception as e:
        logger.warning(f"[AWS] boto3 not installed ({e}); observability disabled")
        return

    _boto3 = boto3
    try:
        if _S3_BUCKET:
            _s3 = boto3.client("s3", region_name=_AWS_REGION)
        _cw = boto3.client("cloudwatch", region_name=_AWS_REGION)
        _enabled = True
        logger.info(
            f"[AWS] observability ready  "
            f"(region={_AWS_REGION}, s3={_S3_BUCKET or '-'}, "
            f"ns={_CW_NAMESPACE}, worker={_WORKER_ID})"
        )
    except Exception as e:
        logger.error(f"[AWS] failed to build boto3 clients: {e}")


def is_enabled() -> bool:
    _try_init()
    return _enabled


def worker_id() -> str:
    return _WORKER_ID


# ---------------------------------------------------------------------------
# S3 - transcripts and per-session diagnostic logs
# ---------------------------------------------------------------------------


def _safe_name(name: str) -> str:
    keep = []
    for ch in (name or "").strip():
        if ch.isalnum() or ch in ("-", "_"):
            keep.append(ch)
        elif ch.isspace():
            keep.append("_")
    result = "".join(keep) or "unknown"
    return result[:80]


def _s3_put_sync(key: str, body: bytes, content_type: str) -> None:
    if _s3 is None:
        return
    try:
        _s3.put_object(
            Bucket=_S3_BUCKET,
            Key=key,
            Body=body,
            ContentType=content_type,
        )
    except Exception as e:
        logger.warning(f"[AWS] S3 put_object failed for {key}: {e}")


def _session_prefix(participant_name: str, session_id: str) -> str:
    return _safe_name(participant_name or session_id)


async def upload_transcript(participant_name: str, session_id: str, payload: dict) -> Optional[str]:
    _try_init()
    if _s3 is None or not _S3_BUCKET:
        return None
    key = f"{_session_prefix(participant_name, session_id)}/transcript.json"
    body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    await asyncio.to_thread(_s3_put_sync, key, body, "application/json")
    return f"s3://{_S3_BUCKET}/{key}"


async def upload_logs(participant_name: str, session_id: str, text: str) -> Optional[str]:
    _try_init()
    if _s3 is None or not _S3_BUCKET:
        return None
    key = f"{_session_prefix(participant_name, session_id)}/logs.txt"
    await asyncio.to_thread(_s3_put_sync, key, text.encode("utf-8"), "text/plain; charset=utf-8")
    return f"s3://{_S3_BUCKET}/{key}"


# ---------------------------------------------------------------------------
# CloudWatch — metrics
# ---------------------------------------------------------------------------


def _cw_put_sync(metrics: list[dict]) -> None:
    if _cw is None or not metrics:
        return
    try:
        _cw.put_metric_data(Namespace=_CW_NAMESPACE, MetricData=metrics)
    except Exception as e:
        logger.warning(f"[AWS] CloudWatch put_metric_data failed: {e}")


def _metric(name: str, value: float, unit: str = "Count", dims: Optional[dict] = None) -> dict:
    dim_list = [{"Name": "WorkerId", "Value": _WORKER_ID}]
    if dims:
        dim_list.extend({"Name": k, "Value": str(v)} for k, v in dims.items())
    return {
        "MetricName": name,
        "Value": float(value),
        "Unit": unit,
        "Dimensions": dim_list,
    }


async def put_metric(name: str, value: float, unit: str = "Count", dims: Optional[dict] = None) -> None:
    _try_init()
    if _cw is None:
        return
    await asyncio.to_thread(_cw_put_sync, [_metric(name, value, unit, dims)])


async def put_metrics(batch: list[tuple[str, float, str]]) -> None:
    _try_init()
    if _cw is None:
        return
    metrics = [_metric(n, v, u) for n, v, u in batch]
    await asyncio.to_thread(_cw_put_sync, metrics)


def record_stage_latency(stage: str, ms: float) -> None:
    if ms is None or ms < 0:
        return
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            loop.create_task(put_metric(f"Latency_{stage.upper()}", ms, "Milliseconds"))
    except RuntimeError:
        pass


def record_event(name: str, value: float = 1.0) -> None:
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            loop.create_task(put_metric(name, value, "Count"))
    except RuntimeError:
        pass


# ---------------------------------------------------------------------------
