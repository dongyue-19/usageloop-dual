"""Antigravity CLI discovery, read-only quota parsing, and hidden headless trigger."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import time
from typing import Any, Callable, Mapping, Sequence

from .quota import QuotaSnapshot, QuotaWindow
from .trigger import TriggerDescription, TriggerRunResult


AGY_GROUP_NAME = "Gemini Models"
AGY_MODEL = "gemini-4-hydrogen-medium"
AGY_TRIGGER_MODEL_PREFERENCE = (
    "gemini-4-hydrogen-low",
    "gemini-4-hydrogen-medium",
    "gemini-4-helix-low",
    "gemini-4-helix-medium",
    "gemini-3.8-flash-low",
    "gemini-3.8-flash-medium",
    "gemini-3.7-flash-low",
    "gemini-3.7-flash-medium",
    "gemini-3.6-flash-low",
    "gemini-3.6-flash-medium",
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
)
AGY_SESSION_SETTINGS_OVERRIDE = '{"modelProvider":"","useG1Credits":false}'
_BYOK_ENV_KEYS = (
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "GOOGLE_GEMINI_BASE_URL",
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
)
_ADC_TRUTHY_ENV_KEYS = (
    "AGY_ADC_AUTH",
    "GOOGLE_GENAI_USE_VERTEXAI",
    "GOOGLE_GENAI_USE_ENTERPRISE",
)
AGY_PROMPT = (
    "Reply with exactly: OK. Do not use tools, read or write files, run commands, "
    "browse the web, or modify anything."
)
AGY_MIN_JSON_VERSION = (1, 5, 22)
AGY_PRINT_TIMEOUT = "120s"
AGY_COMMAND_TIMEOUT = 180.0
AGY_QUERY_TIMEOUT = 60.0
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_VERSION_RE = re.compile(r"(?<!\d)(\d+)\.(\d+)\.(\d+)(?!\d)")


class AgyError(RuntimeError):
    def __init__(self, category: str, message: str):
        super().__init__(message)
        self.category = category


class AgyNotFoundError(AgyError):
    def __init__(self):
        super().__init__("agy_not_found", "The Antigravity CLI (agy) was not found.")


class AgyVersionError(AgyError):
    def __init__(self, detail: str):
        super().__init__("agy_version_unsupported", detail)


class AgyAuthenticationError(AgyError):
    def __init__(self, detail: str = "Antigravity CLI authentication is required."):
        super().__init__("agy_authentication_required", detail)


class AgyQueryError(AgyError):
    def __init__(self, detail: str):
        super().__init__("agy_usage_unavailable", detail)


class AgyProtocolError(AgyError):
    def __init__(self, detail: str):
        super().__init__("agy_protocol_unsupported", detail)


class AgyModelUnavailableError(AgyError):
    def __init__(
        self,
        detail: str = "No supported lightweight Antigravity Gemini trigger model is available in `agy models`.",
    ):
        super().__init__("agy_model_unavailable", detail)


class AgyBillingModeError(AgyError):
    def __init__(
        self,
        detail: str = (
            "Antigravity CLI is configured for API key or cloud ADC billing (BYOK/ADC), "
            "so automatic plan window starts are paused."
        ),
    ):
        super().__init__("agy_byok_active", detail)


@dataclass(frozen=True)
class AgyRuntime:
    executable: Path
    version: str
    source: str

    @property
    def identity(self) -> str:
        try:
            stat = self.executable.stat()
            return f"agy:{self.version}:{stat.st_size}:{stat.st_mtime_ns}"
        except OSError:
            return f"agy:{self.version}:unavailable"


@dataclass(frozen=True)
class AgyModel:
    model_id: str
    display_name: str


@dataclass(frozen=True)
class AgyBucket:
    bucket_id: str | None
    name: str | None
    window: str | None
    remaining_fraction: float | None
    reset_time: str | None
    reset_at: float | None
    used_percent: int | None


@dataclass(frozen=True)
class AgyGroupState:
    name: str
    description: str | None
    five_hour: AgyBucket | None
    weekly: AgyBucket | None
    state: str
    reason: str
    observed_at: float

    @property
    def used_percent(self) -> int | None:
        return self.five_hour.used_percent if self.five_hour else None

    @property
    def weekly_used_percent(self) -> int | None:
        return self.weekly.used_percent if self.weekly else None


@dataclass(frozen=True)
class AgyUsageReport:
    observed_at: float
    runtime: AgyRuntime
    gemini: AgyGroupState
    raw: dict[str, Any]
    groups: dict[str, AgyGroupState] | None = None


@dataclass(frozen=True)
class AgyStreamResult:
    status: str | None
    response: str | None
    num_turns: int | None
    usage: dict[str, Any] | None
    init_seen: bool
    result_seen: bool
    step_seen: bool
    tools_detected: bool
    tool_names: tuple[str, ...]
    malformed_lines: int
    result_count: int
    terminal_outcome: str


@dataclass(frozen=True)
class AgyTriggerOutput(TriggerRunResult):
    stream: AgyStreamResult | None = None


def find_agy_executable(
    *,
    path_value: str | None = None,
    local_app_data: Path | None = None,
) -> Path | None:
    search_path = os.environ.get("PATH", "") if path_value is None else path_value
    names = ("agy.exe", "agy.cmd", "agy.bat") if os.name == "nt" else ("agy",)
    seen: set[Path] = set()
    for name in names:
        for directory in search_path.split(os.pathsep):
            directory = directory.strip().strip('"')
            if directory:
                candidate = Path(directory) / name
                try:
                    resolved = candidate.resolve(strict=True)
                except (OSError, RuntimeError):
                    continue
                if resolved.is_file() and resolved not in seen:
                    seen.add(resolved)
                    return resolved
    root = local_app_data or Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    for name in names:
        candidate = root / "agy" / "bin" / name
        try:
            resolved = candidate.resolve(strict=True)
        except (OSError, RuntimeError):
            continue
        if resolved.is_file():
            return resolved
    return None


def _is_truthy_env(value: str | None) -> bool:
    return isinstance(value, str) and value.strip().lower() in {"1", "true", "yes", "on"}


def _sanitized_child_env(env: Mapping[str, str] | None = None) -> dict[str, str]:
    child_env = dict(os.environ if env is None else env)
    for key in _BYOK_ENV_KEYS:
        child_env.pop(key, None)
    child_env.setdefault("AGY_CLI_DISABLE_AUTO_UPDATE", "true")
    child_env.setdefault("NO_COLOR", "1")
    return child_env


def check_plan_billing_safety(
    *,
    env: Mapping[str, str] | None = None,
    gemini_root: Path | None = None,
) -> None:
    """Fail closed when CLI settings or environment route requests to BYOK or ADC billing."""
    source_env = os.environ if env is None else env
    for key in _ADC_TRUTHY_ENV_KEYS:
        if _is_truthy_env(source_env.get(key)):
            raise AgyBillingModeError(
                f"Antigravity CLI has {key} enabled; automatic plan window starts are paused."
            )
    root = gemini_root or (Path.home() / ".gemini")
    cli_settings_path = root / "antigravity-cli" / "settings.json"
    if cli_settings_path.exists():
        try:
            cli_settings = json.loads(cli_settings_path.read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise AgyBillingModeError(
                "Antigravity CLI settings.json could not be verified safely before starting a window."
            ) from exc
        if not isinstance(cli_settings, dict):
            raise AgyBillingModeError(
                "Antigravity CLI settings.json has an unexpected format; automatic plan window starts are paused."
            )
        model_provider = cli_settings.get("modelProvider")
        if isinstance(model_provider, str) and model_provider.strip():
            raise AgyBillingModeError(
                f"Antigravity CLI modelProvider is set to '{model_provider.strip()}' (BYOK mode); "
                "automatic plan window starts are paused to avoid API charges."
            )
    app_config_path = root / "config" / "config.json"
    if app_config_path.exists():
        try:
            app_config = json.loads(app_config_path.read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            app_config = None
        if isinstance(app_config, dict):
            user_settings = app_config.get("userSettings")
            if isinstance(user_settings, dict) and user_settings.get("enableAdc") is True:
                raise AgyBillingModeError(
                    "Antigravity ADC authentication is enabled in config.json; automatic plan window starts are paused."
                )


def _bounded_run(
    arguments: list[str],
    *,
    timeout: float,
    cwd: Path,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    child_env = _sanitized_child_env(env)
    try:
        return subprocess.run(
            arguments,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            cwd=str(cwd),
            env=child_env,
            creationflags=CREATE_NO_WINDOW,
            shell=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise AgyQueryError("The Antigravity CLI query timed out.") from exc
    except OSError as exc:
        raise AgyQueryError("The Antigravity CLI process could not be started.") from exc


def read_runtime(executable: Path, *, timeout: float = 15.0, cwd: Path | None = None) -> AgyRuntime:
    cwd = cwd or Path.cwd()
    completed = _bounded_run([str(executable), "--version"], timeout=timeout, cwd=cwd)
    if completed.returncode != 0:
        detail = completed.stderr.strip() or "`agy --version` returned nonzero."
        raise AgyQueryError(detail)
    match = _VERSION_RE.search(completed.stdout)
    if match is None:
        raise AgyQueryError("The Antigravity CLI version output is not recognized.")
    version = ".".join(match.groups())
    if tuple(int(part) for part in match.groups()) < AGY_MIN_JSON_VERSION:
        raise AgyVersionError(
            f"Antigravity CLI {version} is too old; v1.5.22 or newer is required for `agy usage --json`."
        )
    return AgyRuntime(executable, version, "PATH or %LOCALAPPDATA%\\agy\\bin")


def discover_runtime(*, cwd: Path | None = None) -> AgyRuntime:
    executable = find_agy_executable()
    if executable is None:
        raise AgyNotFoundError()
    return read_runtime(executable, cwd=cwd)


def list_models(runtime: AgyRuntime, *, timeout: float = 60.0, cwd: Path | None = None) -> tuple[AgyModel, ...]:
    cwd = cwd or Path.cwd()
    completed = _bounded_run([str(runtime.executable), "models"], timeout=timeout, cwd=cwd)
    if completed.returncode != 0:
        detail = completed.stderr.strip() or "`agy models` returned nonzero."
        if "authentication" in detail.lower() or "sign in" in detail.lower():
            raise AgyAuthenticationError(detail)
        raise AgyQueryError(detail)
    models: list[AgyModel] = []
    for line in completed.stdout.splitlines():
        if "\t" not in line:
            continue
        model_id, rest = line.split("\t", 1)
        model_id = model_id.strip()
        display_name = rest.split("\t", 1)[0].strip()
        if model_id and display_name:
            models.append(AgyModel(model_id, display_name))
    if not models:
        raise AgyQueryError("`agy models` returned no selectable models.")
    return tuple(models)


def agy_model_effort(model_id: str) -> str:
    lowered = model_id.strip().lower()
    if lowered.endswith("-medium"):
        return "medium"
    if lowered.endswith("-low") or lowered.endswith("-lite"):
        return "low"
    return "low"


def select_trigger_model(models: Sequence[AgyModel]) -> AgyModel:
    """Pick the lowest-cost reviewed Gemini trigger model; never fall back to heavy models."""
    for candidate_id in AGY_TRIGGER_MODEL_PREFERENCE:
        matches = [item for item in models if item.model_id == candidate_id]
        if len(matches) > 1:
            raise AgyModelUnavailableError(f"Duplicate `{candidate_id}` entries appeared in `agy models`.")
        if len(matches) == 1:
            return matches[0]
    raise AgyModelUnavailableError()


def require_fixed_model(models: Sequence[AgyModel]) -> AgyModel:
    return select_trigger_model(models)


def _as_fraction(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not (number == number and 0.0 <= number <= 1.0):
        return None
    return number


def _bucket_fraction(bucket: dict[str, Any]) -> float | None:
    for key in ("remaining_fraction", "remainingFraction", "remaining_percent", "remainingPercent"):
        value = bucket.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            number = float(value)
            if key.lower().endswith("percent"):
                number /= 100.0
            fraction = _as_fraction(number)
            if fraction is not None:
                return fraction
    remaining = bucket.get("remaining")
    limit = bucket.get("limit")
    if (not isinstance(remaining, bool) and not isinstance(limit, bool)
            and isinstance(remaining, (int, float)) and isinstance(limit, (int, float))
            and float(limit) > 0):
        return _as_fraction(float(remaining) / float(limit))
    return None


def _epoch_from_text(value: Any) -> float | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    stamp = parsed.timestamp()
    return stamp if stamp > 0 else None


def _parse_bucket(raw: Any) -> AgyBucket | None:
    if not isinstance(raw, dict):
        return None
    fraction = _bucket_fraction(raw)
    reset_text = raw.get("reset_time") if isinstance(raw.get("reset_time"), str) else None
    reset_at = _epoch_from_text(reset_text)
    used = None if fraction is None else max(0, min(100, round((1.0 - fraction) * 100)))
    return AgyBucket(
        bucket_id=raw.get("id") if isinstance(raw.get("id"), str) else None,
        name=raw.get("name") if isinstance(raw.get("name"), str) else None,
        window=raw.get("window") if isinstance(raw.get("window"), str) else None,
        remaining_fraction=fraction,
        reset_time=reset_text,
        reset_at=reset_at,
        used_percent=used,
    )


def _parse_group_state(
    group: dict[str, Any],
    *,
    observed_at: float,
    strict: bool,
) -> AgyGroupState | None:
    group_name = group.get("name")
    if not isinstance(group_name, str) or not group_name.strip():
        return None
    raw_buckets = group.get("buckets")
    if not isinstance(raw_buckets, list):
        if strict:
            raise AgyProtocolError(f"The {group_name} group has no buckets array.")
        return None
    buckets = [bucket for raw in raw_buckets if (bucket := _parse_bucket(raw)) is not None]
    five_hour = None
    weekly = None
    for bucket in buckets:
        window = (bucket.window or "").strip().casefold()
        name = (bucket.name or "").strip().casefold()
        if window == "5h" or "five hour" in name:
            if five_hour is not None:
                if strict:
                    raise AgyProtocolError(f"The {group_name} group has multiple five-hour buckets.")
                return None
            five_hour = bucket
        elif window == "weekly" or "weekly" in name:
            if weekly is not None:
                if strict:
                    raise AgyProtocolError(f"The {group_name} group has multiple weekly buckets.")
                return None
            weekly = bucket
    if weekly is None:
        if strict:
            raise AgyProtocolError(f"The {group_name} group has no weekly bucket.")
        return None
    if weekly.remaining_fraction is None:
        if strict:
            raise AgyProtocolError(f"The {group_name} weekly bucket has no remaining fraction.")
        return None
    if weekly.used_percent is not None and weekly.used_percent >= 99:
        state = "WEEKLY_PROTECTED"
        reason = f"{group_name} weekly allowance reached the safety threshold."
    elif five_hour is None:
        state = "NOT_STARTED"
        reason = f"{group_name} has no five-hour bucket yet."
    elif five_hour.remaining_fraction is None:
        state = "UNKNOWN"
        reason = f"The {group_name} five-hour bucket has no remaining fraction."
    elif five_hour.reset_at is None:
        state = "NOT_STARTED" if five_hour.remaining_fraction >= 0.999 else "UNKNOWN"
        reason = f"{group_name} reports no active five-hour reset time."
    elif five_hour.reset_at <= observed_at:
        state = "EXPIRED"
        reason = f"The {group_name} five-hour reset time has passed."
    elif (five_hour.used_percent or 0) >= 100 or five_hour.remaining_fraction <= 0:
        state = "EXHAUSTED"
        reason = f"{group_name} reports its five-hour allowance as exhausted."
    else:
        state = "ACTIVE"
        reason = f"{group_name} has an active five-hour window."
    return AgyGroupState(
        name=group_name,
        description=group.get("description") if isinstance(group.get("description"), str) else None,
        five_hour=five_hour,
        weekly=weekly,
        state=state,
        reason=reason,
        observed_at=observed_at,
    )


def parse_usage_payload(payload: Any, *, observed_at: float, runtime: AgyRuntime) -> AgyUsageReport:
    if not isinstance(payload, dict):
        raise AgyProtocolError("The Antigravity usage response is not a JSON object.")
    status = payload.get("status")
    if isinstance(status, str) and status and status != "SUCCESS":
        raise AgyQueryError(f"`agy usage --json` returned status {status}.")
    command = payload.get("command")
    data = command.get("data") if isinstance(command, dict) else None
    groups = data.get("groups") if isinstance(data, dict) else None
    if not isinstance(groups, list):
        raise AgyProtocolError("The Antigravity usage response has no command.data.groups array.")
    candidates = [
        group for group in groups
        if isinstance(group, dict)
        and isinstance(group.get("name"), str)
        and group["name"].strip().casefold() == AGY_GROUP_NAME.casefold()
    ]
    if len(candidates) != 1:
        raise AgyProtocolError("The Antigravity usage response did not contain exactly one Gemini Models group.")
    gemini = _parse_group_state(candidates[0], observed_at=observed_at, strict=True)
    assert gemini is not None
    parsed_groups: dict[str, AgyGroupState] = {gemini.name: gemini}
    for raw_group in groups:
        if not isinstance(raw_group, dict) or raw_group is candidates[0]:
            continue
        parsed = _parse_group_state(raw_group, observed_at=observed_at, strict=False)
        if parsed is not None and parsed.name not in parsed_groups:
            parsed_groups[parsed.name] = parsed
    return AgyUsageReport(observed_at, runtime, gemini, payload, groups=parsed_groups)

def read_usage(
    runtime: AgyRuntime,
    *,
    timeout: float = AGY_QUERY_TIMEOUT,
    cwd: Path | None = None,
) -> AgyUsageReport:
    cwd = cwd or Path.cwd()
    completed = _bounded_run([str(runtime.executable), "usage", "--json"], timeout=timeout, cwd=cwd)
    if completed.returncode != 0:
        stderr = completed.stderr.strip()
        if "authentication" in stderr.lower() or "sign in" in stderr.lower():
            raise AgyAuthenticationError(stderr or "Antigravity CLI authentication is required.")
        raise AgyQueryError(stderr or "`agy usage --json` returned nonzero.")
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise AgyProtocolError("`agy usage --json` did not return valid JSON.") from exc
    return parse_usage_payload(payload, observed_at=time.time(), runtime=runtime)


def group_to_snapshot(group: AgyGroupState) -> QuotaSnapshot:
    windows: list[QuotaWindow] = []
    if group.five_hour is not None and group.five_hour.reset_at is not None:
        used = group.five_hour.used_percent
        windows.append(QuotaWindow(
            limit_id="agy-gemini",
            slot="primary",
            used_percent=0 if used is None else used,
            duration_minutes=300,
            resets_at=int(group.five_hour.reset_at),
            blocked_reason="rate_limit_reached" if group.state == "EXHAUSTED" else None,
        ))
    weekly = group.weekly
    if weekly is not None and weekly.used_percent is not None:
        windows.append(QuotaWindow(
            limit_id="agy-gemini",
            slot="secondary",
            used_percent=weekly.used_percent,
            duration_minutes=10080,
            resets_at=int(weekly.reset_at) if weekly.reset_at is not None else None,
            blocked_reason="weekly_limit_reached" if group.state == "WEEKLY_PROTECTED" else None,
        ))
    return QuotaSnapshot(
        observed_at=group.observed_at,
        windows=tuple(windows),
        valid_structure=weekly is not None and weekly.used_percent is not None,
        valid_weekly_only=group.state == "NOT_STARTED",
    )


def parse_stream_events(stdout: str, *, returncode: int | None = None) -> AgyStreamResult:
    init_seen = False
    result_seen = False
    step_seen = False
    tools_detected = False
    tool_names: list[str] = []
    malformed = 0
    result_count = 0
    status: str | None = None
    response: str | None = None
    num_turns: int | None = None
    usage: dict[str, Any] | None = None
    for physical_line in stdout.splitlines():
        line = physical_line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            malformed += 1
            continue
        if not isinstance(event, dict):
            malformed += 1
            continue
        kind = event.get("event")
        if kind == "init":
            init_seen = True
            continue
        if kind == "step_update":
            step_seen = True
            payload = event.get("step_update")
            if isinstance(payload, dict):
                step_type = payload.get("step_type")
                if step_type in {"tool", "subagent"} or isinstance(payload.get("tool_info"), dict):
                    tools_detected = True
                    name = payload.get("tool_name")
                    if isinstance(name, str) and name and name not in tool_names:
                        tool_names.append(name)
            continue
        if kind == "result":
            result_count += 1
            payload = event.get("result")
            if isinstance(payload, dict):
                result_seen = True
                status = payload.get("status") if isinstance(payload.get("status"), str) else status
                response = payload.get("response") if isinstance(payload.get("response"), str) else response
                turns = payload.get("num_turns")
                num_turns = turns if isinstance(turns, int) and not isinstance(turns, bool) else num_turns
                if isinstance(payload.get("usage"), dict):
                    usage = payload["usage"]
    if malformed:
        outcome = "headless_protocol_error"
    elif result_count != 1:
        outcome = "headless_result_missing" if result_count == 0 else "headless_result_duplicate"
    elif tools_detected:
        outcome = "headless_tool_used"
    elif status != "SUCCESS":
        outcome = "headless_status_error"
    elif not isinstance(response, str) or response.strip() != "OK":
        outcome = "headless_response_mismatch"
    elif num_turns != 1:
        outcome = "headless_turn_count_mismatch"
    elif not isinstance(usage, dict):
        outcome = "headless_usage_missing"
    elif returncode not in (None, 0):
        outcome = "headless_process_error"
    else:
        outcome = "headless_success"
    return AgyStreamResult(
        status=status,
        response=response,
        num_turns=num_turns,
        usage=usage,
        init_seen=init_seen,
        result_seen=result_seen,
        step_seen=step_seen,
        tools_detected=tools_detected,
        tool_names=tuple(tool_names),
        malformed_lines=malformed,
        result_count=result_count,
        terminal_outcome=outcome,
    )


class AgyHeadlessRunner:
    """Run one minimal, hidden Antigravity CLI turn in an isolated workspace."""

    def __init__(
        self,
        runtime: AgyRuntime,
        workspace: Path,
        *,
        model: str = AGY_MODEL,
        clock: Callable[[], float] = time.time,
        timeout: float = AGY_COMMAND_TIMEOUT,
        env: Mapping[str, str] | None = None,
        gemini_root: Path | None = None,
    ):
        self.runtime = runtime
        self.workspace = workspace
        self.model = model
        self._clock = clock
        self.timeout = timeout
        self._env = env
        self._gemini_root = gemini_root

    def describe(self) -> TriggerDescription:
        return TriggerDescription(
            mechanism="agy_headless_stream_json",
            model=self.model,
            reasoning_effort=agy_model_effort(self.model),
            prompt_characters=len(AGY_PROMPT),
        )

    def run(
        self,
        *,
        on_request_starting: Callable[[], None] | None = None,
    ) -> AgyTriggerOutput:
        from .single_instance import SingleInstanceGuard
        lease = SingleInstanceGuard(r"Local\UsageLoopDual-AgyTrigger-BFAAEF9F-23BA-4BBD-BC68-F164A03EC9DA")
        if not lease.acquire():
            return AgyTriggerOutput("adapter_busy", False)
        try:
            return self._run_process(on_request_starting=on_request_starting)
        finally:
            lease.close()

    def _run_process(
        self,
        *,
        on_request_starting: Callable[[], None] | None = None,
    ) -> AgyTriggerOutput:
        try:
            check_plan_billing_safety(env=self._env, gemini_root=self._gemini_root)
        except AgyBillingModeError:
            return AgyTriggerOutput("byok_billing_blocked", False)
        try:
            self.workspace.mkdir(parents=True, exist_ok=True)
            if self.workspace.is_symlink() or next(self.workspace.iterdir(), None) is not None:
                return AgyTriggerOutput("workspace_unavailable", False)
        except OSError:
            return AgyTriggerOutput("workspace_unavailable", False)
        if on_request_starting is not None:
            try:
                on_request_starting()
            except Exception:
                return AgyTriggerOutput("reservation_state_failed", False)
        submitted_at = self._clock()
        arguments = [
            str(self.runtime.executable),
            "-p",
            AGY_PROMPT,
            "--output-format",
            "stream-json",
            "--sandbox",
            "--model",
            self.model,
            "--settings",
            AGY_SESSION_SETTINGS_OVERRIDE,
            "--print-timeout",
            AGY_PRINT_TIMEOUT,
            "--disable-slash-commands",
        ]
        env = _sanitized_child_env(self._env)
        try:
            process = subprocess.Popen(
                arguments,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                cwd=str(self.workspace),
                env=env,
                creationflags=CREATE_NO_WINDOW,
                shell=False,
            )
        except OSError:
            return AgyTriggerOutput("headless_spawn_failed", False)
        try:
            stdout, stderr = process.communicate(timeout=self.timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            try:
                stdout, stderr = process.communicate(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                stdout, stderr = "", ""
            stream = parse_stream_events(stdout, returncode=None)
            return AgyTriggerOutput("headless_timeout", True, submitted_at, stream)
        stream = parse_stream_events(stdout, returncode=process.returncode)
        auth_failure = (
            not stream.init_seen and not stream.step_seen and not stream.result_seen
            and "authentication" in (stderr or "").lower()
        )
        possibly_sent = not auth_failure
        return AgyTriggerOutput(stream.terminal_outcome, possibly_sent, submitted_at, stream)
