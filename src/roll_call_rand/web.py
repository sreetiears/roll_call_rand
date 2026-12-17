"""基于 Python 标准库的零依赖本地 Web 点名服务。"""

from __future__ import annotations

import ipaddress
import json
import sys
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlsplit

from roll_call_rand.engine import RollCallEngine
from roll_call_rand.exceptions import (
    InsufficientCandidatesError,
    NoEligibleCandidateError,
    RosterLoadError,
    UnknownStrategyError,
)
from roll_call_rand.models import Member, RollCallContext, RollCallResult, WeightedCandidate
from roll_call_rand.storage.base import MemberRepository
from roll_call_rand.strategies.registry import StrategyRegistry, build_default_registry

HTML_CSP = (
    "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
    "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'"
)
MAX_BODY_BYTES = 65536
ROSTER_LOAD_ERROR_MESSAGE = "名单加载失败，请检查名单文件格式与权限"
INTERNAL_DRAW_ERROR_MESSAGE = "点名计算发生内部错误，请检查策略实现"
_ROUTE_METHODS: dict[str, str] = {
    "/": "GET",
    "/index.html": "GET",
    "/api/strategies": "GET",
    "/api/roster": "GET",
    "/api/draw": "POST",
}
_DRAW_EXCEPTION_MAP: tuple[tuple[type[Exception], int, str, str | None], ...] = (
    (UnknownStrategyError, HTTPStatus.BAD_REQUEST, "unknown_strategy", None),
    (NoEligibleCandidateError, HTTPStatus.UNPROCESSABLE_ENTITY, "no_eligible_candidate", None),
    (
        InsufficientCandidatesError,
        HTTPStatus.UNPROCESSABLE_ENTITY,
        "insufficient_candidates",
        None,
    ),
    (
        RosterLoadError,
        HTTPStatus.INTERNAL_SERVER_ERROR,
        "roster_load_error",
        ROSTER_LOAD_ERROR_MESSAGE,
    ),
    (ValueError, HTTPStatus.INTERNAL_SERVER_ERROR, "internal_error", INTERNAL_DRAW_ERROR_MESSAGE),
)


class _RequestValidationError(Exception):
    """请求头或请求体校验失败时抛出的内部异常。"""

    def __init__(
        self,
        message: str,
        status: int = HTTPStatus.BAD_REQUEST,
        code: str = "invalid_request",
    ) -> None:
        super().__init__(message)
        self.status = status
        self.message = message
        self.code = code


def is_loopback_host(host: str) -> bool:
    """判断监听主机名或 IP 是否属于本机回环地址。"""
    normalized = host.strip().lower().strip("[]")
    if normalized in ("127.0.0.1", "localhost", "::1"):
        return True
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


def _parse_authority(raw_authority: str) -> tuple[str, int | None] | None:
    raw = raw_authority.strip()
    if not raw or any(ch in raw for ch in "/\\@?# \t\r\n"):
        return None
    try:
        parsed = urlsplit(f"http://{raw}")
        port = parsed.port
    except ValueError:
        return None
    if not parsed.hostname:
        return None
    return parsed.hostname.lower(), port


def _is_valid_host_headers(
    host_headers: list[str],
    bind_host: str,
    actual_port: int,
) -> bool:
    if len(host_headers) > 1:
        return False
    if not is_loopback_host(bind_host):
        return True
    if len(host_headers) != 1:
        return False
    parsed = _parse_authority(host_headers[0])
    if parsed is None:
        return False
    hostname, port = parsed
    return is_loopback_host(hostname) and (port is None or port == actual_port)


def _is_valid_origin_headers(
    origin_headers: list[str],
    host_headers: list[str],
) -> bool:
    if not origin_headers:
        return True
    if len(origin_headers) > 1 or len(host_headers) != 1:
        return False
    origin = origin_headers[0].strip()
    if not origin or origin.lower() == "null":
        return False
    try:
        parsed = urlsplit(origin)
        origin_port = parsed.port
    except ValueError:
        return False
    if (
        parsed.scheme != "http"
        or not parsed.hostname
        or parsed.path not in ("", "/")
        or parsed.query
        or parsed.fragment
        or parsed.username is not None
        or parsed.password is not None
    ):
        return False
    host_auth = _parse_authority(host_headers[0])
    if host_auth is None:
        return False
    host_name, host_port = host_auth
    default_port = 443 if parsed.scheme == "https" else 80
    effective_origin_port = default_port if origin_port is None else origin_port
    effective_host_port = default_port if host_port is None else host_port
    return (parsed.hostname.lower(), effective_origin_port) == (host_name, effective_host_port)


def _reject_json_constant(token: str) -> Any:
    raise _RequestValidationError(f"JSON 不允许非有限数值常量: {token}")


def _reject_surrogates(obj: Any) -> None:
    stack: list[Any] = [obj]
    while stack:
        cur = stack.pop()
        if isinstance(cur, str):
            try:
                cur.encode("utf-8")
            except UnicodeEncodeError as exc:
                raise _RequestValidationError("请求体包含非法的 Unicode 代理字符") from exc
        elif isinstance(cur, dict):
            stack.extend(cur.keys())
            stack.extend(cur.values())
        elif isinstance(cur, list):
            stack.extend(cur)


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _parse_draw_payload(payload: dict[str, Any]) -> tuple[list[str], RollCallContext]:
    if "strategies" not in payload or payload["strategies"] is None:
        strategy_names = ["uniform"]
    else:
        raw_strategies = payload["strategies"]
        if not isinstance(raw_strategies, list) or not raw_strategies:
            raise _RequestValidationError("strategies 必须为非空字符串数组")
        strategy_names = []
        for item in raw_strategies:
            if not isinstance(item, str) or not item.strip():
                raise _RequestValidationError("strategies 中的每一项必须为非空字符串")
            strategy_names.append(item.strip())

    if "count" not in payload:
        count = 1
    else:
        raw_count = payload["count"]
        if not _is_strict_int(raw_count) or raw_count < 1:
            raise _RequestValidationError("count 必须为大于等于 1 的整数")
        count = raw_count

    raw_seed = payload.get("seed")
    if raw_seed is None:
        seed: int | None = None
    elif _is_strict_int(raw_seed):
        seed = raw_seed
    else:
        raise _RequestValidationError("seed 必须为整数或 null")

    raw_group = payload.get("target_group")
    if raw_group is None:
        target_group: str | None = None
    elif isinstance(raw_group, str):
        cleaned_group = raw_group.strip()
        target_group = cleaned_group if cleaned_group else None
    else:
        raise _RequestValidationError("target_group 必须为字符串或 null")

    raw_at = payload.get("at")
    if raw_at is None:
        now = datetime.now()
    elif isinstance(raw_at, str) and raw_at.strip():
        try:
            now = datetime.fromisoformat(raw_at.strip())
        except ValueError as exc:
            raise _RequestValidationError("at 必须为合法的 ISO 8601 时间字符串") from exc
    else:
        raise _RequestValidationError("at 必须为合法的 ISO 8601 时间字符串或 null")

    return strategy_names, RollCallContext(
        now=now,
        count=count,
        seed=seed,
        target_group=target_group,
    )


def _serialize_member(member: Member) -> dict[str, Any]:
    # 与 storage/json_repo.py 的字段格式保持一致（不跨层引用仓库私有函数）
    return {
        "member_id": member.member_id,
        "name": member.name,
        "group": member.group,
        "activity_score": member.activity_score,
        "schedule": [
            {
                "weekday": slot.weekday,
                "start": slot.start.strftime("%H:%M"),
                "end": slot.end.strftime("%H:%M"),
            }
            for slot in member.schedule
        ],
        "past_selections": member.past_selections,
        "last_selected_at": (
            member.last_selected_at.isoformat(timespec="seconds")
            if member.last_selected_at is not None
            else None
        ),
        "tags": list(member.tags),
    }


def _serialize_candidate(
    candidate: WeightedCandidate,
    *,
    total_weight: float,
    selected: bool,
) -> dict[str, Any]:
    return {
        "member": _serialize_member(candidate.member),
        "final_weight": candidate.final_weight,
        "probability": candidate.final_weight / total_weight if total_weight > 0.0 else 0.0,
        "selected": selected,
        "breakdown": [
            {
                "strategy_name": item.strategy_name,
                "factor": item.factor,
                "reason": item.reason,
            }
            for item in candidate.breakdown
        ],
    }


def _serialize_draw_result(result: RollCallResult, strategy_names: list[str]) -> dict[str, Any]:
    total_weight = sum(c.final_weight for c in result.candidates)
    eligible_count = sum(1 for c in result.candidates if c.final_weight > 0.0)
    selected_refs = {id(c) for c in result.selected}
    serialized_by_ref = {
        id(c): _serialize_candidate(c, total_weight=total_weight, selected=id(c) in selected_refs)
        for c in result.candidates
    }
    sorted_candidates = sorted(result.candidates, key=lambda c: c.final_weight, reverse=True)
    return {
        "context": {
            "now": result.context.now.isoformat(timespec="seconds"),
            "count": result.context.count,
            "seed": result.context.seed,
            "target_group": result.context.target_group,
            "strategies": strategy_names,
        },
        "total_weight": total_weight,
        "eligible_count": eligible_count,
        "selected": [serialized_by_ref[id(c)] for c in result.selected],
        "candidates": [serialized_by_ref[id(c)] for c in sorted_candidates],
    }


_INDEX_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>社团随机点名</title>
  <style>
    :root {
      --bg-canvas: #eef2f9; --ink-primary: #191b20; --ink-secondary: #555b6e; --ink-muted: #5e6575;
      --accent-primary: #0062e6; --accent-primary-hover: #0052cc;
      --accent-warm-tint: #fff3eb; --accent-warm-ink: #b83d00; --border-control: #767e8f;
      --glass-ctrl-bg: rgba(255, 255, 255, 0.76); --glass-edge: rgba(255, 255, 255, 0.78);
      --ease-spring: cubic-bezier(0.22, 1, 0.36, 1);
      --radius-l1: 26px; --radius-l2: 18px; --radius-l3: 12px;
    }
    *, *::before, *::after { box-sizing: border-box; }
    button, input, select { font-family: inherit; font-variant-numeric: tabular-nums; }
    body {
      margin: 0; position: relative; isolation: isolate; min-block-size: 100dvh;
      background-color: var(--bg-canvas); color: var(--ink-primary);
      font-family:
        "MiSans", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei UI",
        "Segoe UI", system-ui, -apple-system, sans-serif;
      font-size: 1rem; line-height: 1.5;
    }
    body::before {
      content: ""; position: fixed; inset: 0; z-index: -1; pointer-events: none;
      background:
        radial-gradient(52% 48% at 10% 8%, rgba(0, 102, 255, 0.22), transparent 72%),
        radial-gradient(48% 46% at 90% 10%, rgba(255, 110, 32, 0.18), transparent 70%),
        radial-gradient(50% 50% at 78% 72%, rgba(108, 99, 255, 0.14), transparent 72%),
        radial-gradient(46% 44% at 18% 88%, rgba(14, 165, 233, 0.14), transparent 70%);
    }
    .visually-hidden {
      position: absolute; width: 1px; height: 1px; padding: 0; margin: -1px;
      overflow: hidden; clip-path: inset(50%); white-space: nowrap; border: 0;
    }
    .tabular { font-variant-numeric: tabular-nums; }
    .app-shell {
      width: 100%; max-width: 1240px; margin-inline: auto;
      padding: 1.5rem clamp(1rem, 2.4vw, 2rem) 2.5rem;
    }
    .top-bar {
      display: flex; flex-wrap: wrap; align-items: center;
      justify-content: space-between; gap: 1rem; margin-block-end: 1.5rem;
    }
    .brand h1 {
      margin: 0; font-size: clamp(1.5rem, 1.2rem + 1vw, 2rem);
      line-height: 1.2; letter-spacing: -0.01em;
    }
    .brand p { margin: 0.25rem 0 0; color: var(--ink-secondary); font-size: 0.9375rem; }
    .stats-pill {
      display: inline-flex; flex-wrap: wrap; align-items: center; gap: 0.625rem;
      padding: 0.5rem 1rem; border-radius: 9999px; border: 1px solid var(--glass-edge);
      background: var(--glass-ctrl-bg);
      -webkit-backdrop-filter: blur(18px) saturate(170%);
      backdrop-filter: blur(18px) saturate(170%);
      color: var(--ink-secondary); font-size: 0.875rem; font-weight: 600;
      box-shadow: 0 6px 20px -8px rgba(18, 34, 72, 0.1), inset 0 1px 0 rgba(255, 255, 255, 0.9);
    }
    .stats-dot {
      width: 0.5rem; height: 0.5rem; border-radius: 9999px; background: var(--accent-primary);
    }
    .layout-grid {
      display: grid; grid-template-columns: minmax(0, 1fr); gap: 1.5rem; align-items: start;
    }
    @media (min-width: 900px) {
      .layout-grid { grid-template-columns: minmax(320px, 380px) minmax(0, 1fr); }
    }
    .glass-l1 {
      min-inline-size: 0; padding: 1.5rem; border-radius: var(--radius-l1);
      background: linear-gradient(
        155deg, rgba(255, 255, 255, 0.72), rgba(255, 255, 255, 0.54)
      );
      -webkit-backdrop-filter: blur(22px) saturate(155%);
      backdrop-filter: blur(22px) saturate(155%);
      border: 1px solid rgba(255, 255, 255, 0.82);
      outline: 1px solid rgba(35, 55, 90, 0.055);
      box-shadow:
        0 2px 4px rgba(25, 45, 85, 0.035),
        0 18px 42px -16px rgba(25, 45, 85, 0.16),
        inset 0 1px 0 rgba(255, 255, 255, 0.95),
        inset 0 -1px 0 rgba(35, 55, 90, 0.045);
    }
    .section-title { margin: 0 0 1rem; font-size: 1.125rem; line-height: 1.25; }
    .draw-form { display: flex; flex-direction: column; gap: 20px; }
    .form-fieldset { margin: 0; padding: 0; border: 0; min-inline-size: 0; }
    .form-fieldset legend, .field-label {
      display: block; margin-block-end: 0.5rem; font-size: 0.9375rem; font-weight: 600;
    }
    .strategy-list { display: flex; flex-direction: column; gap: 0.5rem; }
    .strategy-item { min-inline-size: 0; }
    .chip, .stepper, .field-ctrl {
      background: var(--glass-ctrl-bg); border: 1px solid var(--border-control);
      box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.88);
    }
    .chip {
      display: flex; align-items: flex-start; gap: 0.625rem; width: 100%;
      min-block-size: 44px; padding: 0.625rem 0.875rem; border-radius: 16px; cursor: pointer;
    }
    .chip:hover, .field-ctrl:hover:not(:disabled) { background: rgba(255, 255, 255, 0.92); }
    .strategy-input:checked + .chip {
      background: rgba(234, 243, 255, 0.88); border-color: var(--accent-primary);
      color: var(--accent-primary-hover);
      box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.9);
    }
    .chip-check {
      flex: none; display: inline-flex; align-items: center; justify-content: center;
      width: 1.25rem; height: 1.25rem; margin-block-start: 0.1rem; border-radius: 9999px;
      border: 1.5px solid var(--border-control); font-size: 0.75rem; font-weight: 700;
      color: transparent; background: rgba(255, 255, 255, 0.8);
    }
    .strategy-input:checked + .chip .chip-check {
      background: var(--accent-primary); border-color: var(--accent-primary); color: #ffffff;
    }
    .chip-text { display: flex; flex-direction: column; gap: 0.125rem; min-inline-size: 0; }
    .chip-name { font-weight: 600; font-size: 0.9375rem; overflow-wrap: anywhere; }
    .chip-desc { font-size: 0.8125rem; color: var(--ink-muted); overflow-wrap: anywhere; }
    .stepper {
      display: grid; grid-template-columns: 44px minmax(0, 1fr) 44px;
      align-items: center; border-radius: var(--radius-l3); overflow: hidden;
    }
    .step-btn {
      min-block-size: 44px; border: 0; background: transparent; color: var(--ink-primary);
      font-size: 1.25rem; font-weight: 600; cursor: pointer;
    }
    .step-btn:hover { background: rgba(0, 98, 230, 0.08); }
    .stepper input {
      width: 100%; min-block-size: 44px; border: 0; background: transparent;
      border-inline: 1px solid rgba(118, 126, 143, 0.25); color: var(--ink-primary);
      text-align: center; font-size: 1.0625rem; font-weight: 600; line-height: 1.5;
    }
    .field-ctrl {
      width: 100%; min-block-size: 46px; padding: 0.5rem 0.75rem;
      border-radius: var(--radius-l3); color: var(--ink-primary);
      font-size: 0.9375rem; line-height: 1.5;
    }
    .field-ctrl:disabled {
      opacity: 1; color: #606778; cursor: not-allowed; background: rgba(232, 236, 244, 0.72);
    }
    .field-hint { margin: 0.375rem 0 0; font-size: 0.8125rem; color: var(--ink-muted); }
    .advanced-box {
      border: 1px solid rgba(118, 126, 143, 0.28); border-radius: 18px;
      padding: 10px 14px; background: rgba(255, 255, 255, 0.55);
    }
    .advanced-box summary {
      cursor: pointer; padding-block: 0.25rem; padding-inline: 0; font-size: 0.875rem;
      font-weight: 600; color: var(--ink-secondary); list-style-position: inside;
    }
    .advanced-inner { margin-block: 0.625rem 0.25rem; }
    .advanced-inner .field-ctrl { border-radius: 10px; }
    .error-banner {
      padding: 0.75rem 0.875rem; border-radius: var(--radius-l3);
      background: rgba(254, 242, 242, 0.92); border: 1px solid rgba(198, 40, 40, 0.28);
      color: #c62828; font-size: 0.875rem; font-weight: 600; overflow-wrap: anywhere;
    }
    .cta-btn {
      width: 100%; min-block-size: 50px; padding: 0.75rem 1.25rem; border-radius: 16px;
      background: linear-gradient(135deg, #0062e6 0%, #2457f5 100%); color: #ffffff;
      border: 1px solid rgba(255, 255, 255, 0.22);
      font-size: 1rem; font-weight: 600; line-height: 1.5; letter-spacing: 0.04em;
      cursor: pointer;
      box-shadow:
        0 6px 16px -6px rgba(0, 82, 204, 0.32),
        inset 0 1px 0 rgba(255, 255, 255, 0.3);
    }
    .cta-btn:hover:not(:disabled) {
      background: linear-gradient(135deg, #0052cc 0%, #1d49e0 100%);
      box-shadow:
        0 10px 22px -6px rgba(0, 82, 204, 0.42),
        inset 0 1px 0 rgba(255, 255, 255, 0.38);
    }
    .cta-btn:active:not(:disabled) { box-shadow: 0 4px 12px -4px rgba(0, 82, 204, 0.36); }
    .cta-btn:disabled { opacity: 0.68; cursor: wait; box-shadow: none; }
    .stage-card { display: flex; flex-direction: column; gap: 20px; }
    .stage-head {
      display: flex; flex-wrap: wrap; align-items: center;
      justify-content: space-between; gap: 0.5rem;
    }
    .stage-head .section-title { margin: 0; }
    .stage-meta {
      margin: 0; font-size: 0.875rem; line-height: 1.5; color: var(--ink-secondary);
    }
    .empty-stage {
      display: flex; flex-direction: column; align-items: center; justify-content: center;
      text-align: center; min-block-size: 210px; padding: 2rem 1.5rem;
      border-radius: var(--radius-l2); border: 1.5px dashed rgba(0, 98, 230, 0.26);
      background: rgba(255, 255, 255, 0.52); color: var(--ink-secondary);
    }
    .empty-stage strong {
      font-size: 1.125rem; color: var(--ink-primary); margin-block-end: 0.375rem;
    }
    .winners-grid {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 1rem;
    }
    .winners-grid.is-single { grid-template-columns: minmax(0, 1fr); }
    .winner-card {
      position: relative; overflow: hidden; min-inline-size: 0;
      padding: 24px; border-radius: 20px;
      background:
        radial-gradient(85% 100% at 100% 0%, rgba(255, 164, 85, 0.16), transparent 78%),
        linear-gradient(145deg, rgba(255, 255, 255, 0.94), rgba(255, 250, 246, 0.82));
      border: 1px solid rgba(255, 255, 255, 0.9);
      box-shadow:
        0 8px 24px -10px rgba(128, 73, 32, 0.16),
        inset 0 1px 0 rgba(255, 255, 255, 0.95);
    }
    .winners-grid.is-single .winner-card { text-align: center; padding: 2.25rem 1.75rem; }
    .winner-badge {
      display: inline-flex; align-items: center; padding: 0.2rem 0.65rem; border-radius: 9999px;
      background: var(--accent-warm-tint); color: var(--accent-warm-ink);
      font-size: 0.8125rem; font-weight: 700;
    }
    .winner-name {
      margin: 12px 0 10px; font-size: clamp(1.75rem, 1.1rem + 2vw, 3rem);
      line-height: 1.18; font-weight: 700; overflow-wrap: anywhere;
    }
    .winner-meta { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 16px; }
    .winners-grid.is-single .winner-meta { justify-content: center; }
    .meta-tag {
      padding: 0.2rem 0.6rem; border-radius: 9999px; background: rgba(240, 242, 247, 0.92);
      color: var(--ink-secondary); font-size: 0.8125rem; font-weight: 500;
    }
    .winner-stats { margin: 0; font-size: 0.875rem; color: var(--ink-secondary); }
    .explain-panel {
      background: rgba(255, 255, 255, 0.64); border: 1px solid rgba(255, 255, 255, 0.72);
      border-radius: var(--radius-l2); padding: 1rem 1.125rem;
      box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.8);
    }
    .explain-panel summary { cursor: pointer; font-weight: 700; font-size: 0.9375rem; }
    .explain-note { margin: 0.5rem 0 0.75rem; font-size: 0.8125rem; color: var(--ink-muted); }
    .table-wrap { overflow-x: auto; scrollbar-gutter: auto; scrollbar-width: thin; }
    .explain-table { width: 100%; border-collapse: collapse; font-size: 0.875rem; }
    .explain-table th, .explain-table td {
      padding: 0.625rem 0.5rem; text-align: left; vertical-align: middle;
      border-block-end: 1px solid rgba(25, 27, 32, 0.08);
    }
    .explain-table td {
      padding-block: 12px; border-block-end-color: rgba(25, 27, 32, 0.07);
    }
    .explain-table th {
      font-weight: 600; color: var(--ink-secondary);
      background: rgba(232, 237, 246, 0.55); white-space: nowrap;
    }
    .explain-table th:nth-child(4), .explain-table td:nth-child(4) {
      text-align: right; padding-inline-end: 16px;
    }
    .explain-table tr.is-winner td { background: rgba(255, 243, 235, 0.45); }
    .status-pill {
      display: inline-flex; padding: 0.15rem 0.55rem; border-radius: 9999px;
      font-size: 0.75rem; font-weight: 700; white-space: nowrap;
    }
    .status-pill.is-hit { background: var(--accent-warm-tint); color: var(--accent-warm-ink); }
    .status-pill.is-idle { background: rgba(240, 242, 247, 0.9); color: var(--ink-secondary); }
    .status-pill.is-excluded { background: rgba(226, 230, 239, 0.85); color: var(--ink-muted); }
    .member-cell { display: flex; flex-direction: column; gap: 0.125rem; min-inline-size: 110px; }
    .member-cell-sub { font-size: 0.75rem; color: var(--ink-muted); }
    .breakdown-list {
      display: flex; flex-wrap: wrap; gap: 0.35rem; list-style: none; margin: 0; padding: 0;
    }
    .breakdown-item {
      padding: 0; background: transparent; color: var(--ink-secondary);
      font-size: 0.8125rem; white-space: nowrap;
    }
    .prob-cell { min-inline-size: 120px; }
    .prob-track {
      height: 5px; margin-block-start: 5px; border-radius: 9999px;
      background: #dfe3ec; overflow: hidden;
    }
    .prob-fill { height: 100%; border-radius: 9999px; background: var(--accent-primary); }
    @media (pointer: coarse) {
      .chip, .step-btn, .stepper input, .field-ctrl { min-block-size: 48px; }
    }
    @media (prefers-reduced-motion: no-preference) {
      @keyframes reveal-in {
        from { opacity: 0; transform: translateY(10px) scale(0.98); }
        to { opacity: 1; transform: translateY(0) scale(1); }
      }
      .chip, .field-ctrl, .cta-btn, .winner-card {
        transition:
          transform 200ms var(--ease-spring), box-shadow 220ms var(--ease-spring),
          background-color 180ms ease, border-color 180ms ease;
      }
      .cta-btn:hover:not(:disabled) { transform: translateY(-1px); }
      .cta-btn:active:not(:disabled) { transform: translateY(0) scale(0.985); }
      .winner-card.is-revealed { animation: reveal-in 260ms var(--ease-spring) both; }
    }
    @supports not ((backdrop-filter: blur(1px)) or (-webkit-backdrop-filter: blur(1px))) {
      .glass-l1, .stats-pill, .explain-panel { background: rgba(255, 255, 255, 0.94); }
    }
    @media (prefers-reduced-transparency: reduce) {
      body::before { display: none; }
      .glass-l1 { outline: none; }
      .glass-l1, .stats-pill, .winner-card, .explain-panel, .chip, .field-ctrl, .stepper {
        -webkit-backdrop-filter: none; backdrop-filter: none;
        background: #ffffff; border-color: #cfd5e2;
      }
    }
    @media (forced-colors: active) {
      body::before { display: none; }
      .glass-l1, .stats-pill, .winner-card, .explain-panel {
        -webkit-backdrop-filter: none; backdrop-filter: none;
        background: Canvas; border: 1px solid CanvasText; outline: none; box-shadow: none;
      }
      .strategy-input:checked + .chip, .cta-btn { border: 2px solid Highlight; }
    }
    :focus-visible, .strategy-input:focus-visible + .chip, .stepper:focus-within {
      outline: 3px solid var(--accent-primary-hover); outline-offset: 2px;
    }
    .stepper input:focus-visible, .step-btn:focus-visible {
      outline: 2px solid var(--accent-primary-hover); outline-offset: -2px;
    }
    @media (max-width: 899px) { :root { --radius-l1: 20px; } }
  </style>
</head>
<body>
  <div class="app-shell">
    <header class="top-bar">
      <div class="brand">
        <h1>社团随机点名</h1>
        <p>多策略乘法加权 · 无放回抽样 · 权重透明可解释</p>
      </div>
      <div class="stats-pill tabular" id="roster-stats">
        <span class="stats-dot" aria-hidden="true"></span>
        <span id="roster-stats-text">正在加载名单…</span>
      </div>
    </header>

    <main class="layout-grid">
      <section class="glass-l1" aria-labelledby="config-heading">
        <h2 class="section-title" id="config-heading">点名配置</h2>
        <form class="draw-form" id="draw-form" novalidate>
          <fieldset class="form-fieldset">
            <legend>权重策略</legend>
            <div class="strategy-list" id="strategy-list"></div>
          </fieldset>
          <div>
            <label class="field-label" for="draw-count">抽取人数</label>
            <div class="stepper">
              <button class="step-btn" type="button" id="count-dec" aria-label="减少人数">−</button>
              <input class="tabular" id="draw-count" name="count" type="number"
                inputmode="numeric" min="1" value="1" required>
              <button class="step-btn" type="button" id="count-inc" aria-label="增加人数">+</button>
            </div>
          </div>
          <div>
            <label class="field-label" for="target-group">目标分组</label>
            <select class="field-ctrl" id="target-group" name="target_group" disabled>
              <option value="">全部分组</option>
            </select>
            <p class="field-hint" id="group-hint">当前未启用分组策略，勾选 group 策略后可选</p>
          </div>
          <details class="advanced-box">
            <summary>高级选项（随机种子）</summary>
            <div class="advanced-inner">
              <label class="field-label" for="draw-seed">随机种子（可选整数）</label>
              <input class="field-ctrl tabular" id="draw-seed" name="seed" type="text"
                inputmode="numeric" pattern="-?[0-9]*" placeholder="留空则每次随机">
            </div>
          </details>
          <div class="error-banner" id="form-error" role="alert" hidden></div>
          <button class="cta-btn" id="draw-submit" type="submit">开始点名</button>
        </form>
      </section>

      <section class="glass-l1 stage-card" aria-labelledby="stage-heading">
        <div class="stage-head">
          <h2 class="section-title" id="stage-heading">点名结果</h2>
          <p class="stage-meta tabular" id="stage-meta">尚未执行点名</p>
        </div>
        <div class="visually-hidden" id="draw-announce" aria-live="polite" aria-atomic="true"></div>
        <div id="winner-stage">
          <div class="empty-stage">
            <strong>等待开始点名</strong>
            <span>配置左侧权重策略与人数后，点击“开始点名”揭晓结果</span>
          </div>
        </div>
        <details class="explain-panel" id="explain-details" open hidden>
          <summary>权重计算解释明细（按权重降序）</summary>
          <p class="explain-note">
            注：多人抽样时，“首轮权重占比”为各成员在首轮抽样前的归一化权重占比。
          </p>
          <div class="table-wrap">
            <table class="explain-table">
              <caption class="visually-hidden">
                所有候选成员的策略因子、最终权重与首轮权重占比
              </caption>
              <thead>
                <tr>
                  <th scope="col">状态</th>
                  <th scope="col">成员</th>
                  <th scope="col">策略拆解</th>
                  <th scope="col">最终权重</th>
                  <th scope="col">首轮权重占比</th>
                </tr>
              </thead>
              <tbody id="explain-tbody"></tbody>
            </table>
          </div>
        </details>
      </section>
    </main>
  </div>

  <script>
    (() => {
      "use strict";
      const state = { rosterTotal: 0, busy: false, revealTimer: null, drawSeq: 0 };
      const $ = (id) => document.getElementById(id);
      const h = (tag, cls, text, ...children) => {
        const node = document.createElement(tag);
        if (cls) node.className = cls;
        if (text !== null && text !== undefined) node.textContent = String(text);
        if (children.length) node.append(...children);
        return node;
      };
      const showError = (msg) => {
        $("form-error").textContent = msg || "";
        $("form-error").hidden = !msg;
      };
      const clearRevealTimer = () => {
        if (state.revealTimer !== null) {
          window.clearTimeout(state.revealTimer);
          state.revealTimer = null;
        }
      };
      const selectedStrategies = () =>
        Array.from($("strategy-list").querySelectorAll("input:checked"), (b) => b.value);

      const syncGroupControl = () => {
        const hasGroup = selectedStrategies().includes("group");
        $("target-group").disabled = !hasGroup;
        if (!hasGroup) $("target-group").value = "";
        $("group-hint").textContent = hasGroup
          ? "已启用分组策略，可按所选分组筛选候选人"
          : "当前未启用分组策略，勾选 group 策略后可选";
      };

      const syncRosterMeta = (total, groups) => {
        state.rosterTotal = Number(total || 0);
        const list = Array.isArray(groups) ? groups : [];
        $("roster-stats-text").textContent =
          `共 ${state.rosterTotal} 名成员 · ${list.length} 个分组`;
        const select = $("target-group");
        const prev = select.value;
        const opts = [["", "全部分组"], ...list.map((g) => [g, g])].map(([val, label]) => {
          const opt = h("option", "", label);
          opt.value = val;
          return opt;
        });
        select.replaceChildren(...opts);
        if (list.includes(prev)) select.value = prev;
        syncGroupControl();
      };

      const renderStrategies = (items) => {
        const hasUniform = items.some((s) => s.name === "uniform");
        const nodes = items.map((item, idx) => {
          const id = `strategy-${idx}`;
          const box = Object.assign(h("input", "visually-hidden strategy-input"), {
            type: "checkbox", id, value: item.name,
            checked: hasUniform ? item.name === "uniform" : idx === 0,
          });
          box.addEventListener("change", () => { showError(""); syncGroupControl(); });
          const icon = h("span", "chip-check", "✓");
          icon.setAttribute("aria-hidden", "true");
          const text = h("span", "chip-text", null,
            h("span", "chip-name", item.name),
            h("span", "chip-desc", item.description || "无策略说明"),
          );
          const label = Object.assign(h("label", "chip", null, icon, text), { htmlFor: id });
          return h("div", "strategy-item", null, box, label);
        });
        $("strategy-list").replaceChildren(...nodes);
        syncGroupControl();
      };

      const fmtPct = (p) => (Number.isFinite(p) && p > 0 ? `${(p * 100).toFixed(2)}%` : "0.00%");
      const fmtTime = (iso) => (iso ? String(iso).replace("T", " ") : "-");

      const buildWinnerCard = (item, revealed, badgeText) => {
        const tags = [h("span", "meta-tag tabular", `ID: ${item.member.member_id}`)];
        if (item.member.group) tags.push(h("span", "meta-tag", item.member.group));
        (item.member.tags || []).forEach((t) => tags.push(h("span", "meta-tag", t)));
        const weightStr = Number(item.final_weight).toFixed(4);
        const stat = `最终权重 ${weightStr} · 首轮权重占比 ${fmtPct(item.probability)}`;
        return h("article", revealed ? "winner-card is-revealed" : "winner-card", null,
          h("span", "winner-badge", badgeText),
          h("h3", "winner-name", item.member.name),
          h("div", "winner-meta", null, ...tags),
          h("p", "winner-stats tabular", stat),
        );
      };

      const renderWinners = (selected, revealed, badgeText) => {
        const cls = selected.length === 1 ? "winners-grid is-single" : "winners-grid";
        $("winner-stage").replaceChildren(
          h("div", cls, null, ...selected.map((c) => buildWinnerCard(c, revealed, badgeText))),
        );
      };

      const renderExplainTable = (candidates) => {
        const rows = candidates.map((item) => {
          const weight = Number(item.final_weight);
          const [pillCls, pillText] = item.selected
            ? ["status-pill is-hit", "★ 中签"]
            : weight > 0
              ? ["status-pill is-idle", "未中签"]
              : ["status-pill is-excluded", "已排除"];
          const breakdown = (item.breakdown || []).length
            ? item.breakdown.map((b) => {
                const factor = Number(b.factor).toFixed(3);
                const text = `${b.strategy_name}=${factor}${b.reason ? ` (${b.reason})` : ""}`;
                return h("li", "breakdown-item tabular", text);
              })
            : [h("li", "breakdown-item", "无策略明细")];
          const pct = Math.max(0, Math.min(100, Number(item.probability || 0) * 100));
          const fill = h("div", "prob-fill");
          fill.style.width = `${pct.toFixed(2)}%`;
          const track = h("div", "prob-track", null, fill);
          track.setAttribute("aria-hidden", "true");
          const sub = item.member.group
            ? `${item.member.member_id} · ${item.member.group}`
            : item.member.member_id;
          const memberCell = h("div", "member-cell", null,
            h("strong", "", item.member.name),
            h("span", "member-cell-sub tabular", sub),
          );
          return h("tr", item.selected ? "is-winner" : "", null,
            h("td", "", null, h("span", pillCls, pillText)),
            h("td", "", null, memberCell),
            h("td", "", null, h("ul", "breakdown-list", null, ...breakdown)),
            h("td", "tabular", weight.toFixed(4)),
            h("td", "prob-cell tabular", null, h("div", "", fmtPct(item.probability)), track),
          );
        });
        $("explain-tbody").replaceChildren(...rows);
        $("explain-details").hidden = false;
      };

      const fail = (message, focusTarget) => ({ ok: false, message, focusTarget });
      const validateForm = () => {
        const strategies = selectedStrategies();
        if (!strategies.length) {
          return fail("请至少勾选一个权重策略", $("strategy-list").querySelector("input"));
        }
        const countText = $("draw-count").value.trim();
        if (!/^[1-9][0-9]*$/.test(countText)) {
          return fail("抽取人数必须为大于等于 1 的正整数", $("draw-count"));
        }
        const seedText = $("draw-seed").value.trim();
        let seed = null;
        if (seedText !== "") {
          if (!/^-?[0-9]+$/.test(seedText)) {
            return fail("随机种子必须为整数，或留空以使用系统随机", $("draw-seed"));
          }
          seed = Number(seedText);
          if (!Number.isSafeInteger(seed)) {
            return fail("随机种子超出安全整数范围", $("draw-seed"));
          }
        }
        const groupVal = $("target-group").value;
        const targetGroup = strategies.includes("group") && groupVal ? groupVal : null;
        return {
          ok: true,
          payload: { strategies, count: Number(countText), target_group: targetGroup, seed },
        };
      };

      const revealResult = (data) =>
        new Promise((resolve) => {
          clearRevealTimer();
          const selected = data.selected || [];
          const candidates = data.candidates || [];
          const reduce =
            window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
          const finalize = () => {
            state.revealTimer = null;
            renderWinners(selected, true, "★ 中签");
            renderExplainTable(candidates);
            const groups = Array.from(
              new Set(candidates.map((c) => c.member.group).filter(Boolean)),
            ).sort();
            syncRosterMeta(candidates.length, groups);
            state.drawSeq += 1;
            const timeLabel = fmtTime(data.context && data.context.now);
            const eligible = data.eligible_count || 0;
            $("stage-meta").textContent =
              `时间 ${timeLabel} · 有效候选 ${eligible} 人 · 抽中 ${selected.length} 人`;
            const names = selected.map((c) => c.member.name).join("、");
            $("draw-announce").textContent =
              `第 ${state.drawSeq} 次点名（${timeLabel}），抽中 ${selected.length} 人：${names}`;
            resolve();
          };
          if (reduce || candidates.length <= 1 || !selected.length) { finalize(); return; }
          const pool = candidates.filter((c) => c.final_weight > 0);
          const src = pool.length ? pool : candidates;
          let step = 0;
          const tick = () => {
            if (step >= 3) { finalize(); return; }
            renderWinners(
              selected.map((_, idx) => src[(step + idx) % src.length]),
              false,
              "正在揭晓…",
            );
            step += 1;
            state.revealTimer = window.setTimeout(tick, 160);
          };
          tick();
        });

      const fetchJson = async (url, options) => {
        const resp = await fetch(url, options);
        const data = await resp.json().catch(() => null);
        if (!resp.ok) {
          throw new Error(
            data && typeof data.error === "string" ? data.error : `请求失败（HTTP ${resp.status}）`,
          );
        }
        return data;
      };

      $("count-dec").addEventListener("click", () => {
        const cur = parseInt($("draw-count").value, 10) || 1;
        $("draw-count").value = String(Math.max(1, cur - 1));
        showError("");
      });
      $("count-inc").addEventListener("click", () => {
        const cur = parseInt($("draw-count").value, 10) || 0;
        const limit = state.rosterTotal > 0 ? state.rosterTotal : 999;
        $("draw-count").value = String(Math.max(1, Math.min(limit, cur + 1)));
        showError("");
      });
      [$("draw-count"), $("draw-seed")].forEach((input) => {
        input.addEventListener("input", () => showError(""));
        input.addEventListener("blur", () => {
          const check = validateForm();
          if (!check.ok && check.focusTarget === input) showError(check.message);
        });
        input.addEventListener("keydown", (ev) => {
          if (ev.isComposing && ev.key === "Enter") ev.preventDefault();
        });
      });

      $("draw-form").addEventListener("submit", async (ev) => {
        ev.preventDefault();
        if (state.busy) return;
        const check = validateForm();
        if (!check.ok) {
          showError(check.message);
          if (check.focusTarget && typeof check.focusTarget.focus === "function") {
            check.focusTarget.focus();
          }
          return;
        }
        showError("");
        state.busy = true;
        $("draw-submit").disabled = true;
        $("draw-submit").textContent = "点名中…";
        try {
          const data = await fetchJson("/api/draw", {
            method: "POST",
            headers: { "Content-Type": "application/json; charset=utf-8" },
            body: JSON.stringify(check.payload),
          });
          await revealResult(data);
        } catch (err) {
          showError(err instanceof Error ? err.message : "点名请求失败");
        } finally {
          state.busy = false;
          $("draw-submit").disabled = false;
          $("draw-submit").textContent = "开始点名";
        }
      });

      Promise.all([fetchJson("/api/strategies"), fetchJson("/api/roster")])
        .then(([stratData, rosterData]) => {
          renderStrategies(stratData.strategies || []);
          syncRosterMeta(rosterData.total, rosterData.groups);
        })
        .catch((err) => {
          $("roster-stats-text").textContent = "加载失败";
          showError(err instanceof Error ? err.message : "初始化数据加载失败");
        });
    })();
  </script>
</body>
</html>
"""


class _RollCallHTTPServer(ThreadingHTTPServer):
    """持有成员仓库与策略注册表的并发 HTTP 服务器。"""

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_class: type[BaseHTTPRequestHandler],
        *,
        repository: MemberRepository,
        registry: StrategyRegistry,
        quiet: bool = False,
    ) -> None:
        self.repository = repository
        self.registry = registry
        self.quiet = quiet
        self.bind_host = server_address[0]
        super().__init__(server_address, handler_class)


class _RollCallRequestHandler(BaseHTTPRequestHandler):
    """处理点名首页与 JSON API 请求的 HTTP 处理器。"""

    server: _RollCallHTTPServer
    timeout = 10

    def log_message(self, format: str, *args: Any) -> None:
        if not self.server.quiet:
            super().log_message(format, *args)

    def _send_bytes(
        self,
        status: int,
        body: bytes,
        *,
        content_type: str,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        if extra_headers:
            for key, value in extra_headers.items():
                self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _send_json(
        self,
        payload: dict[str, Any],
        status: int = HTTPStatus.OK,
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(
            status,
            body,
            content_type="application/json; charset=utf-8",
            extra_headers=extra_headers,
        )

    def _send_error_json(
        self,
        status: int,
        message: str,
        code: str,
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self._send_json(
            {"error": message, "code": code},
            status=status,
            extra_headers=extra_headers,
        )

    def _check_host_header(self) -> bool:
        actual_port = int(self.server.server_address[1])
        host_headers = self.headers.get_all("Host") or []
        if _is_valid_host_headers(host_headers, self.server.bind_host, actual_port):
            return True
        self.close_connection = True
        self._send_error_json(HTTPStatus.FORBIDDEN, "拒绝非法或非本机回环 Host 请求", "forbidden")
        return False

    def _load_members_safe(self) -> list[Member]:
        # shortcut: json_repo.py 不在本次改动范围内，此处兜底其处理 null 成员时抛出的 AttributeError
        try:
            return self.server.repository.load_members()
        except (RosterLoadError, AttributeError) as exc:
            raise RosterLoadError(ROSTER_LOAD_ERROR_MESSAGE) from exc

    def _read_json_object(self) -> dict[str, Any]:
        has_te = bool(self.headers.get_all("Transfer-Encoding"))
        cl_headers = self.headers.get_all("Content-Length") or []
        if has_te:
            self.close_connection = True
            if cl_headers:
                raise _RequestValidationError("不允许同时包含 Transfer-Encoding 与 Content-Length")
            raise _RequestValidationError(
                "不支持 Transfer-Encoding，请提供 Content-Length",
                HTTPStatus.LENGTH_REQUIRED,
                "length_required",
            )
        if not cl_headers:
            raise _RequestValidationError(
                "缺少 Content-Length 请求头",
                HTTPStatus.LENGTH_REQUIRED,
                "length_required",
            )
        if len(cl_headers) > 1:
            self.close_connection = True
            raise _RequestValidationError("不允许重复的 Content-Length 请求头")

        raw_length = cl_headers[0].strip()
        if not (raw_length.isascii() and raw_length.isdigit()):
            self.close_connection = True
            raise _RequestValidationError("Content-Length 请求头非法")

        content_length = int(raw_length)
        if content_length > MAX_BODY_BYTES:
            self.close_connection = True
            raise _RequestValidationError(
                f"请求体大小超过 {MAX_BODY_BYTES} 字节限制",
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                "payload_too_large",
            )

        ct_headers = self.headers.get_all("Content-Type") or []
        if (
            len(ct_headers) != 1
            or ct_headers[0].split(";", 1)[0].strip().lower() != "application/json"
        ):
            raise _RequestValidationError(
                "Content-Type 必须为唯一的 application/json",
                HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                "unsupported_media_type",
            )

        raw_body = self.rfile.read(content_length) if content_length > 0 else b""
        if len(raw_body) != content_length:
            self.close_connection = True
            raise _RequestValidationError("请求体未完整接收")

        try:
            text = raw_body.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise _RequestValidationError("请求体不是有效的 UTF-8 编码") from exc

        try:
            payload = json.loads(text, parse_constant=_reject_json_constant)
        except (json.JSONDecodeError, ValueError, RecursionError) as exc:
            raise _RequestValidationError(f"请求 JSON 格式无效: {exc}") from exc

        if not isinstance(payload, dict):
            raise _RequestValidationError("请求体必须是 JSON 对象")
        _reject_surrogates(payload)
        return payload

    def _reject_route_or_method(self, path: str) -> None:
        allowed = _ROUTE_METHODS.get(path)
        if allowed is not None:
            self._send_error_json(
                HTTPStatus.METHOD_NOT_ALLOWED,
                f"该接口不支持当前 HTTP 方法，请使用 {allowed}",
                "method_not_allowed",
                extra_headers={"Allow": allowed},
            )
            return
        self._send_error_json(HTTPStatus.NOT_FOUND, "请求的资源不存在", "not_found")

    def do_GET(self) -> None:
        if not self._check_host_header():
            return
        path = urlsplit(self.path).path
        if path in ("/", "/index.html"):
            self._send_bytes(
                HTTPStatus.OK,
                _INDEX_HTML.encode("utf-8"),
                content_type="text/html; charset=utf-8",
                extra_headers={"Content-Security-Policy": HTML_CSP},
            )
            return
        if path == "/api/strategies":
            strategies = [
                {"name": name, "description": desc}
                for name, desc in self.server.registry.list_strategies()
            ]
            self._send_json({"strategies": strategies})
            return
        if path == "/api/roster":
            try:
                members = self._load_members_safe()
            except RosterLoadError:
                self._send_error_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    ROSTER_LOAD_ERROR_MESSAGE,
                    "roster_load_error",
                )
                return
            groups = sorted({member.group for member in members if member.group})
            self._send_json(
                {
                    "total": len(members),
                    "groups": groups,
                    "members": [_serialize_member(member) for member in members],
                }
            )
            return
        self._reject_route_or_method(path)

    def do_POST(self) -> None:
        if not self._check_host_header():
            return
        path = urlsplit(self.path).path
        if path != "/api/draw":
            self._reject_route_or_method(path)
            return
        if not _is_valid_origin_headers(
            self.headers.get_all("Origin") or [],
            self.headers.get_all("Host") or [],
        ):
            self._send_error_json(HTTPStatus.FORBIDDEN, "拒绝跨源请求", "forbidden")
            return

        try:
            payload = self._read_json_object()
            strategy_names, context = _parse_draw_payload(payload)
            strategies = self.server.registry.create_many(strategy_names)
            members = self._load_members_safe()
            result = RollCallEngine(strategies=strategies).draw(members, context)
        except (TimeoutError, OSError):
            self.close_connection = True
            return
        except _RequestValidationError as exc:
            self._send_error_json(exc.status, exc.message, exc.code)
            return
        except Exception as exc:
            for exc_type, status, code, fixed_msg in _DRAW_EXCEPTION_MAP:
                if isinstance(exc, exc_type):
                    self._send_error_json(status, fixed_msg or str(exc), code)
                    return
            raise

        self._send_json(_serialize_draw_result(result, strategy_names))

    def _handle_unsupported_method(self) -> None:
        if not self._check_host_header():
            return
        self._reject_route_or_method(urlsplit(self.path).path)

    do_PUT = _handle_unsupported_method
    do_DELETE = _handle_unsupported_method
    do_PATCH = _handle_unsupported_method
    do_OPTIONS = _handle_unsupported_method
    do_HEAD = _handle_unsupported_method


def create_server(
    repository: MemberRepository,
    registry: StrategyRegistry | None = None,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    quiet: bool = False,
) -> ThreadingHTTPServer:
    """创建本地 Web 点名服务器实例（不自动进入阻塞循环）。"""
    active_registry = registry if registry is not None else build_default_registry()
    return _RollCallHTTPServer(
        (host, port),
        _RollCallRequestHandler,
        repository=repository,
        registry=active_registry,
        quiet=quiet,
    )


def serve(
    repository: MemberRepository,
    registry: StrategyRegistry | None = None,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    quiet: bool = False,
) -> None:
    """启动本地 Web 点名服务器并在退出时彻底关闭套接字。"""
    server = create_server(repository, registry, host=host, port=port, quiet=quiet)
    actual_host, actual_port = server.server_address[:2]
    if not quiet:
        if not is_loopback_host(host):
            print(
                f"警告: 当前监听非回环地址 {host}，局域网设备可直接读取成员名单与触发点名。",
                file=sys.stderr,
            )
        print(f"点名 Web 服务已启动: http://{actual_host}:{actual_port} (按 Ctrl+C 停止)")
    try:
        server.serve_forever()
    finally:
        server.server_close()
