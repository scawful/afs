"""Grounding hooks for context and orchestration operations."""

from __future__ import annotations

import json
import logging
import os
import re
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .history import log_event
from .profiles import merge_extension_hooks, resolve_active_profile
from .schema import AFSConfig

logger = logging.getLogger(__name__)

DEFAULT_HOOK_TIMEOUT_SECONDS = 30.0
MAX_HOOK_ADDITIONAL_CONTEXT_CHARS = 16_000

_PRE_HOOK_EVENTS = {
    "before_context_read",
    "before_agent_dispatch",
    "session_start",
    "user_prompt_submit",
    "turn_started",
}


@dataclass(frozen=True)
class GroundingHookResult:
    """Structured outcome returned by :func:`run_grounding_hooks`."""

    event: str
    profile: str
    commands: tuple[str, ...] = ()
    additional_context: tuple[str, ...] = ()
    outputs: tuple[dict[str, Any], ...] = ()

    @property
    def combined_additional_context(self) -> str:
        return "\n\n".join(self.additional_context)


def _resolve_hook_timeout(
    explicit: float | None,
    config: AFSConfig,
) -> float:
    if explicit is not None:
        if isinstance(explicit, bool) or explicit <= 0:
            raise ValueError("hook timeout must be a positive number of seconds")
        return float(explicit)
    raw_env = os.environ.get("AFS_HOOK_TIMEOUT_SECONDS", "").strip()
    if raw_env:
        try:
            env_timeout = float(raw_env)
        except ValueError:
            logger.warning("Ignoring invalid AFS_HOOK_TIMEOUT_SECONDS=%r", raw_env)
        else:
            if env_timeout > 0:
                return env_timeout
    configured = getattr(config.hooks, "timeout_seconds", None)
    if (
        isinstance(configured, (int, float))
        and not isinstance(configured, bool)
        and configured > 0
    ):
        return float(configured)
    return DEFAULT_HOOK_TIMEOUT_SECONDS


def _parse_hook_stdout(stdout: str | None) -> tuple[str | None, dict[str, Any] | None]:
    """Parse optional JSON object from hook stdout and extract ``additionalContext``."""
    raw = (stdout or "").strip()
    if not raw or not raw.startswith("{"):
        return None, None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return None, None
    if not isinstance(parsed, dict):
        return None, None

    candidate: Any = parsed.get("additionalContext")
    if candidate is None:
        candidate = parsed.get("additional_context")
    if candidate is None:
        nested = parsed.get("hookSpecificOutput")
        if isinstance(nested, dict):
            candidate = nested.get("additionalContext")
            if candidate is None:
                candidate = nested.get("additional_context")

    context_text: str | None = None
    if isinstance(candidate, str) and candidate.strip():
        text = candidate.strip()
        if len(text) > MAX_HOOK_ADDITIONAL_CONTEXT_CHARS:
            text = text[:MAX_HOOK_ADDITIONAL_CONTEXT_CHARS].rstrip()
        context_text = text
    return context_text, parsed


def run_grounding_hooks(
    *,
    event: str,
    payload: dict[str, Any],
    config: AFSConfig,
    profile_name: str | None = None,
    timeout: float | None = None,
) -> GroundingHookResult:
    """Run built-in and script hooks for the provided event."""
    profile = resolve_active_profile(config, profile_name=profile_name)
    commands = merge_extension_hooks(config, profile, event)
    effective_timeout = _resolve_hook_timeout(timeout, config)
    context_root = _resolve_context_path(payload)
    status = "ok"
    error_message: str | None = None
    additional_context: list[str] = []
    structured_outputs: list[dict[str, Any]] = []

    try:
        _enforce_profile_policies(event, payload, profile.policies)
        if not commands:
            return GroundingHookResult(event=event, profile=profile.name)

        for command in commands:
            try:
                result = _run_hook_command(command, event, payload, timeout=effective_timeout)
            except FileNotFoundError as exc:
                if event in _PRE_HOOK_EVENTS:
                    status = "blocked"
                    error_message = str(exc)
                    raise PermissionError(str(exc)) from exc
                logger.warning("Hook command missing for event %s: %s", event, exc)
                continue
            except subprocess.TimeoutExpired as exc:
                message = f"hook command timed out after {effective_timeout:g}s"
                if event in _PRE_HOOK_EVENTS:
                    status = "blocked"
                    error_message = message
                    raise PermissionError(message) from exc
                logger.warning("Hook command timed out for event %s: %s", event, message)
                continue

            context_text, parsed_json = _parse_hook_stdout(getattr(result, "stdout", ""))

            if result.returncode == 0:
                if parsed_json is not None:
                    structured_outputs.append(parsed_json)
                if context_text is not None:
                    additional_context.append(context_text)
                continue

            stderr = (result.stderr or "").strip()
            fallback_reason = ""
            if parsed_json is not None:
                raw_reason = parsed_json.get("reason") or parsed_json.get("message")
                if isinstance(raw_reason, str):
                    fallback_reason = raw_reason.strip()
            message = stderr or fallback_reason or f"hook command failed with exit {result.returncode}"
            if event in _PRE_HOOK_EVENTS:
                status = "blocked"
                error_message = message
                raise PermissionError(message)
            logger.warning("Hook command failed for event %s: %s", event, message)

        return GroundingHookResult(
            event=event,
            profile=profile.name,
            commands=tuple(commands),
            additional_context=tuple(additional_context),
            outputs=tuple(structured_outputs),
        )
    except PermissionError:
        status = "blocked"
        raise
    except Exception as exc:  # noqa: BLE001 - records error status in history before re-raising
        status = "error"
        error_message = str(exc)
        raise
    finally:
        if context_root is not None:
            log_event(
                "hook",
                "afs.grounding_hooks",
                op=event,
                metadata={
                    "profile": profile.name,
                    "commands": list(commands),
                    "status": status,
                    "error": error_message,
                    "additional_context_count": len(additional_context),
                },
                context_root=context_root,
            )


def _enforce_profile_policies(event: str, payload: dict[str, Any], policies: list[str]) -> None:
    policy_set = {policy.strip().lower() for policy in policies if policy and policy.strip()}
    denied_keywords = _policy_keywords(policy_set, "deny_keywords")
    denied_keywords.extend(_policy_keywords(policy_set, "deny_keyword"))
    denied_keywords.extend(_policy_keywords(policy_set, "block_keywords"))
    denied_keywords.extend(_policy_keywords(policy_set, "block_keyword"))
    denied_keywords = sorted({keyword for keyword in denied_keywords if keyword})
    if not denied_keywords:
        return

    text_parts: list[str] = []
    for value in payload.values():
        if isinstance(value, str):
            text_parts.append(value.lower())
    combined = "\n".join(text_parts)

    for keyword in denied_keywords:
        if keyword in combined:
            raise PermissionError(
                f"Profile policy violation: denied keyword matched '{keyword}'."
            )


def _policy_keywords(policy_set: set[str], name: str) -> list[str]:
    prefixes = (f"{name}:", f"{name}=")
    values: list[str] = []
    for policy in policy_set:
        for prefix in prefixes:
            if not policy.startswith(prefix):
                continue
            raw = policy[len(prefix):]
            values.extend(part.strip().lower() for part in raw.split(",") if part.strip())
    return values


class _CompletedProcess(Protocol):
    returncode: int
    stdout: str
    stderr: str


def _run_hook_command(
    command: str,
    event: str,
    payload: dict[str, Any],
    *,
    timeout: float | None = DEFAULT_HOOK_TIMEOUT_SECONDS,
) -> _CompletedProcess:
    argv = shlex.split(command)
    if not argv:
        raise FileNotFoundError("empty hook command")

    executable = argv[0]
    expanded = str(Path(executable).expanduser())
    if expanded.startswith("/") or expanded.startswith("."):
        argv[0] = expanded

    env = dict(os.environ)
    env["AFS_HOOK_EVENT"] = event

    payload_json = json.dumps(payload, ensure_ascii=True)
    return subprocess.run(
        argv,
        input=payload_json,
        text=True,
        capture_output=True,
        env=env,
        timeout=timeout,
        check=False,
    )


def _resolve_context_path(payload: dict[str, Any]) -> Path | None:
    raw = payload.get("context_path")
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        return Path(raw).expanduser().resolve()
    except (OSError, RuntimeError, ValueError):
        return None


def extract_path_tokens(text: str) -> list[str]:
    """Extract candidate file path tokens from free-form text."""
    if not text:
        return []
    candidates = re.findall(r"(?:~|\.|/)?[A-Za-z0-9_./-]+", text)
    return [token for token in candidates if "/" in token or token.startswith("~")]
