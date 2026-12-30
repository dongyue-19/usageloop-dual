import json
import tempfile
import unittest
from datetime import date, datetime, timezone
from pathlib import Path
from unittest.mock import Mock, patch

from sentinel.agy import (
    AGY_MODEL,
    AGY_SESSION_SETTINGS_OVERRIDE,
    AgyBillingModeError,
    AgyBucket,
    AgyGroupState,
    AgyHeadlessRunner,
    AgyModel,
    AgyModelUnavailableError,
    AgyQueryError,
    AgyRuntime,
    AgyUsageReport,
    agy_model_effort,
    check_plan_billing_safety,
    group_to_snapshot,
    parse_stream_events,
    parse_usage_payload,
    require_fixed_model,
    select_trigger_model,
)
from sentinel.agy_runtime import AgyOperationRunner, AgyProvider, _state_from_snapshot
from sentinel.agy_activity import read_agy_activity
from sentinel.classifier import Classification
from sentinel.history import SafeHistory


def runtime() -> AgyRuntime:
    return AgyRuntime(Path("agy.exe"), "1.5.27", "test")


def usage_payload(reset_time="2030-01-01T00:00:00Z", remaining=0.01):
    return {
        "status": "SUCCESS",
        "command": {
            "data": {
                "groups": [
                    {
                        "name": "Gemini Models",
                        "description": "Models within this group: Gemini 4 Hydrogen",
                        "buckets": [
                            {
                                "id": "gemini-weekly",
                                "name": "Weekly Limit Remaining",
                                "window": "weekly",
                                "remaining_fraction": 0.65,
                                "reset_time": "2030-01-06T00:00:00Z",
                            },
                            {
                                "id": "gemini-5h",
                                "name": "Five Hour Limit Remaining",
                                "window": "5h",
                                "remaining_fraction": remaining,
                                **({"reset_time": reset_time} if reset_time else {}),
                            },
                        ],
                    },
                    {
                        "name": "Claude and GPT models",
                        "buckets": [
                            {"id": "3p-5h", "name": "Five Hour Limit Remaining", "window": "5h", "remaining_fraction": 1}
                        ],
                    },
                ]
            }
        },
    }


class AgyActivityTests(unittest.TestCase):
    def test_aggregates_recent_completed_records_without_counting_mirrors_or_cache(self):
        now = datetime(2026, 12, 10, 12, tzinfo=timezone.utc).timestamp()
        record = {
            "type": "PLANNER_RESPONSE", "status": "DONE", "step_index": 1,
            "created_at": "2026-12-10T00:30:00+08:00",
            "input_tokens": 11, "output_tokens": 4, "cache_read_tokens": 900,
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def write(surface, session, filename, *rows):
                path = root / surface / "brain" / session / ".system_generated" / "logs" / filename
                path.parent.mkdir(parents=True, exist_ok=True)
                lines = [json.dumps(row) for row in rows] + ['{"truncated":']
                path.write_text("\n".join(lines), encoding="utf-8")

            write("antigravity", "shared", "transcript.jsonl", record, record,
                  dict(record, type="CHECKPOINT", step_index=2, input_tokens=8),
                  dict(record, step_index=3, input_tokens=True),
                  dict(record, step_index=4, status="RUNNING"),
                  dict(record, step_index=5, created_at="2026-11-25T23:59:59Z"))
            write("antigravity", "shared", "transcript_full.jsonl", record)
            write("antigravity-cli", "shared", "transcript.jsonl", record)
            write("antigravity-cli", "another", "transcript_full.jsonl",
                  dict(record, created_at="2026-12-10T02:00:00Z", input_tokens=18))
            activity = read_agy_activity(now=now, gemini_root=root)

        self.assertIsNone(activity.lifetime_tokens)
        self.assertEqual(14, len(activity.days))
        self.assertEqual(((date(2026, 12, 9), 27), (date(2026, 12, 10), 22)), activity.days[-2:])
        self.assertTrue(all(amount is None for _, amount in activity.days[:-2]))

    def test_empty_local_history_does_not_report_zero_activity(self):
        with tempfile.TemporaryDirectory() as directory:
            activity = read_agy_activity(now=20_000, gemini_root=Path(directory))
        self.assertIsNone(activity.days)


class AgyUsageParsingTests(unittest.TestCase):
    def test_parses_active_gemini_window_and_ignores_other_groups(self):
        report = parse_usage_payload(usage_payload(), observed_at=1.0, runtime=runtime())
        self.assertEqual(report.gemini.state, "ACTIVE")
        self.assertEqual(report.gemini.used_percent, 99)
        self.assertEqual(report.gemini.weekly_used_percent, 35)
        self.assertIsNotNone(report.gemini.five_hour.reset_at)

    def test_unset_five_hour_reset_is_not_started(self):
        report = parse_usage_payload(usage_payload(reset_time=None, remaining=1.0), observed_at=1.0, runtime=runtime())
        self.assertEqual(report.gemini.state, "NOT_STARTED")
        self.assertIsNone(report.gemini.five_hour.reset_at)

    def test_weekly_protection_wins_over_active_five_hour(self):
        payload = usage_payload()
        payload["command"]["data"]["groups"][0]["buckets"][0]["remaining_fraction"] = 0.0
        report = parse_usage_payload(payload, observed_at=1.0, runtime=runtime())
        self.assertEqual(report.gemini.state, "WEEKLY_PROTECTED")

    def test_fixed_model_is_required(self):
        models = (AgyModel("gemini-4-hydrogen-medium", "Gemini 4 Hydrogen (Medium)"),)
        self.assertEqual(require_fixed_model(models).model_id, AGY_MODEL)
        with self.assertRaises(Exception):
            require_fixed_model((AgyModel("gemini-4-neon-medium", "Gemini 4 Neon (Medium)"),))

    def test_select_trigger_model_prefers_lightweight_order_and_rejects_heavy_models(self):
        full_catalog = (
            AgyModel("gemini-4-neon-low", "Gemini 4 Neon (Low)"),
            AgyModel("gemini-4-carbon-low", "Gemini 4 Carbon (Low)"),
            AgyModel("gemini-4-hydrogen-medium", "Gemini 4 Hydrogen (Medium)"),
            AgyModel("gemini-4-hydrogen-low", "Gemini 4 Hydrogen (Low)"),
            AgyModel("claude-sonnet-5-5-low", "Claude Sonnet 5.5 (Low)"),
        )
        chosen = select_trigger_model(full_catalog)
        self.assertEqual("gemini-4-hydrogen-low", chosen.model_id)
        self.assertEqual("low", agy_model_effort(chosen.model_id))

        enterprise_flash_only = (
            AgyModel("gemini-pro-orchestrator", "Orchestrator (Carbon)"),
            AgyModel("gemini-3.8-flash-low", "Gemini 3.8 Flash (Low)"),
            AgyModel("claude-opus-5-5-low", "Claude Opus 5.5 (Low)"),
        )
        self.assertEqual("gemini-3.8-flash-low", select_trigger_model(enterprise_flash_only).model_id)

        heavy_only = (
            AgyModel("gemini-4-neon-low", "Gemini 4 Neon (Low)"),
            AgyModel("gemini-4-carbon-low", "Gemini 4 Carbon (Low)"),
            AgyModel("gemini-4-hydrogen-high", "Gemini 4 Hydrogen (High)"),
            AgyModel("gemini-pro-orchestrator-argon", "Orchestrator (Argon)"),
            AgyModel("claude-sonnet-5-5-low", "Claude Sonnet 5.5 (Low)"),
        )
        with self.assertRaises(AgyModelUnavailableError):
            select_trigger_model(heavy_only)

    def test_parses_additional_groups_without_affecting_gemini_state(self):
        payload = usage_payload()
        payload["command"]["data"]["groups"][1]["buckets"].append(
            {"id": "3p-weekly", "name": "Weekly Limit Remaining", "window": "weekly", "remaining_fraction": 1.0}
        )
        report = parse_usage_payload(payload, observed_at=1.0, runtime=runtime())
        self.assertIn("Gemini Models", report.groups)
        self.assertIn("Claude and GPT models", report.groups)
        self.assertEqual("NOT_STARTED", report.groups["Claude and GPT models"].state)


class AgyClassificationTests(unittest.TestCase):
    def report(self, *, observed_at: float, reset_at: float, state: str = "ACTIVE") -> AgyUsageReport:
        five_hour = AgyBucket(
            "gemini-5h",
            "Five Hour Limit Remaining",
            "5h",
            1.0,
            "fixture",
            reset_at,
            0,
        )
        weekly = AgyBucket(
            "gemini-weekly",
            "Weekly Limit Remaining",
            "weekly",
            0.58,
            "fixture",
            observed_at + 7 * 24 * 60 * 60,
            42,
        )
        group = AgyGroupState(
            "Gemini Models",
            "Models share this group",
            five_hour,
            weekly,
            state,
            "fixture",
            observed_at,
        )
        return AgyUsageReport(observed_at, runtime(), group, {})

    def test_sliding_placeholder_is_persisted_as_unanchored_not_active(self):
        report = self.report(observed_at=1_000, reset_at=19_000)

        state = _state_from_snapshot(
            group_to_snapshot(report.gemini),
            installed=True,
            runtime_identity="agy:1.5.27:test",
            runtime_version="1.5.27",
            report=report,
            classification_state="UNANCHORED",
        )

        self.assertEqual("UNANCHORED", state.quota_state)
        self.assertEqual("Waiting", state.status)
        self.assertEqual(19_000, state.reset_at)
        self.assertIsNone(state.last_verified_at)

    def test_verification_rejects_a_sliding_placeholder_even_if_it_looks_active(self):
        reports = [self.report(observed_at=1_000 + index * 10, reset_at=19_000 + index * 10)
                   for index in range(4)]
        runner = object.__new__(AgyOperationRunner)

        result = runner._verify_window(
            reports,
            1_000,
            Classification("UNANCHORED", "high", "fixture", {}),
        )

        self.assertIsNone(result)

    def test_verification_accepts_a_fixed_absolute_reset(self):
        reports = [self.report(observed_at=1_000 + index * 10, reset_at=19_000)
                   for index in range(4)]
        runner = object.__new__(AgyOperationRunner)

        result = runner._verify_window(
            reports,
            1_000,
            Classification("ANCHORED", "high", "fixture", {}),
        )

        self.assertIsNotNone(result)


class AgyStreamTests(unittest.TestCase):
    def test_success_stream_is_qualified(self):
        output = "\n".join([
            json.dumps({"event": "init", "init": {"cwd": ".", "tools": []}}),
            json.dumps({"event": "step_update", "step_update": {"step_type": "agent_response", "state": "DONE", "text_delta": "OK"}}),
            json.dumps({"event": "result", "result": {"status": "SUCCESS", "response": "OK\n", "num_turns": 1, "usage": {"total_tokens": 10}}}),
        ])
        result = parse_stream_events(output, returncode=0)
        self.assertEqual(result.terminal_outcome, "headless_success")
        self.assertFalse(result.tools_detected)

    def test_tool_step_disqualifies_request(self):
        output = "\n".join([
            json.dumps({"event": "init", "init": {"cwd": ".", "tools": ["run_command"]}}),
            json.dumps({"event": "step_update", "step_update": {"step_type": "tool", "tool_name": "run_command", "tool_info": {}}}),
            json.dumps({"event": "result", "result": {"status": "SUCCESS", "response": "OK", "num_turns": 1, "usage": {"total_tokens": 10}}}),
        ])
        result = parse_stream_events(output, returncode=0)
        self.assertTrue(result.tools_detected)
        self.assertEqual(result.terminal_outcome, "headless_tool_used")

    def test_bad_response_or_missing_usage_is_not_success(self):
        output = "\n".join([
            json.dumps({"event": "init", "init": {"cwd": ".", "tools": []}}),
            json.dumps({"event": "result", "result": {"status": "SUCCESS", "response": "not OK", "num_turns": 1}}),
        ])
        result = parse_stream_events(output, returncode=0)
        self.assertNotEqual(result.terminal_outcome, "headless_success")


class FakeProcess:
    returncode = 0
    def communicate(self, timeout=None):
        return (
            "\n".join([
                json.dumps({"event": "init", "init": {"cwd": ".", "tools": []}}),
                json.dumps({"event": "result", "result": {"status": "SUCCESS", "response": "OK", "num_turns": 1, "usage": {"total_tokens": 1}}}),
            ]),
            "",
        )


class AgyHeadlessRunnerTests(unittest.TestCase):
    def test_fixed_model_hidden_flags_and_devnull(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = root / "workspace"
            gemini_root = root / ".gemini"
            calls = []
            def fake_popen(args, **kwargs):
                calls.append((args, kwargs))
                return FakeProcess()
            with patch("sentinel.agy.subprocess.Popen", side_effect=fake_popen):
                runner = AgyHeadlessRunner(
                    runtime(),
                    workspace,
                    clock=lambda: 100.0,
                    env={"PATH": "test", "GEMINI_API_KEY": "secret-byok", "GOOGLE_API_KEY": "secret-google"},
                    gemini_root=gemini_root,
                )
                result = runner.run()
        self.assertTrue(result.request_possibly_sent)
        self.assertEqual(result.terminal_outcome, "headless_success")
        self.assertEqual(result.submitted_at, 100.0)
        args, kwargs = calls[0]
        self.assertIn("--model", args)
        self.assertEqual(args[args.index("--model") + 1], AGY_MODEL)
        self.assertIn("--settings", args)
        self.assertEqual(args[args.index("--settings") + 1], AGY_SESSION_SETTINGS_OVERRIDE)
        self.assertIn("stream-json", args)
        self.assertNotIn("--dangerously-skip-permissions", args)
        self.assertNotIn("GEMINI_API_KEY", kwargs["env"])
        self.assertNotIn("GOOGLE_API_KEY", kwargs["env"])
        self.assertEqual(kwargs["stdin"], __import__("subprocess").DEVNULL)
        self.assertEqual(kwargs["shell"], False)
        self.assertEqual(kwargs["cwd"], str(workspace))

    def test_byok_or_adc_blocks_headless_runner_before_spawning(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cli_dir = root / ".gemini" / "antigravity-cli"
            cli_dir.mkdir(parents=True)
            (cli_dir / "settings.json").write_text(
                json.dumps({"modelProvider": "gemini"}), encoding="utf-8-sig"
            )
            with self.assertRaises(AgyBillingModeError):
                check_plan_billing_safety(env={}, gemini_root=root / ".gemini")

            started = False
            def mark_starting():
                nonlocal started
                started = True

            with patch("sentinel.agy.subprocess.Popen") as popen:
                runner = AgyHeadlessRunner(
                    runtime(),
                    root / "workspace",
                    env={},
                    gemini_root=root / ".gemini",
                )
                result = runner.run(on_request_starting=mark_starting)
            popen.assert_not_called()
            self.assertFalse(started)
            self.assertFalse(result.request_possibly_sent)
            self.assertEqual("byok_billing_blocked", result.terminal_outcome)

        with self.assertRaises(AgyBillingModeError):
            check_plan_billing_safety(env={"AGY_ADC_AUTH": "true"}, gemini_root=Path(directory))

    def test_unverifiable_settings_never_mark_or_launch_a_request(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runner = AgyHeadlessRunner(runtime(), root / "work", env={}, gemini_root=root)
            for relative, payload in (
                ("config/config.json", b'{"userSettings":'),
                ("config/config.json", b'\xff'),
                ("config/config.json", b'[]'),
                ("config/config.json", b'{"userSettings":null}'),
                ("config/config.json", b'{"userSettings":{"enableAdc":"true"}}'),
                ("config/config.json", b'{"userSettings":{"enableAdc":0}}'),
                ("config/config.json", b'{"userSettings":{"enableAdc":true}}'),
                ("antigravity-cli/settings.json", b'{"modelProvider":[]}'),
            ):
                with self.subTest(relative=relative, payload=payload):
                    path = root / relative
                    path.parent.mkdir(exist_ok=True)
                    path.write_bytes(payload)
                    starting = Mock()
                    with patch("sentinel.agy.subprocess.Popen", return_value=FakeProcess()) as spawn:
                        result = runner.run(on_request_starting=starting)
                    path.unlink()
                    starting.assert_not_called()
                    spawn.assert_not_called()
                    self.assertEqual("byok_billing_blocked", result.terminal_outcome)
                    self.assertFalse(result.request_possibly_sent)

    def test_missing_and_disabled_adc_are_safe_but_access_errors_block(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "config" / "config.json"
            config.parent.mkdir()
            check_plan_billing_safety(env={}, gemini_root=root)
            for payload in ("{}", '{"userSettings":{"enableAdc":false}}'):
                config.write_text(payload, encoding="utf-8-sig")
                check_plan_billing_safety(env={}, gemini_root=root)
            config.unlink()
            config.mkdir()  # Opening a directory as a file raises an OS error.
            with self.assertRaises(AgyBillingModeError):
                check_plan_billing_safety(env={}, gemini_root=root)

    def test_nonempty_workspace_sends_nothing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = root / "workspace"
            workspace.mkdir()
            path = workspace / "user-file"
            path.write_text("do not touch", encoding="utf-8")
            runner = AgyHeadlessRunner(runtime(), workspace, env={}, gemini_root=root / ".gemini")
            result = runner.run()
        self.assertFalse(result.request_possibly_sent)
        self.assertEqual(result.terminal_outcome, "workspace_unavailable")


class AgyProviderRuntimeTests(unittest.TestCase):
    def test_hot_install_and_upgrade_recover_without_recreating_provider(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            history = SafeHistory(root / "agy.jsonl")
            exe_path = root / "agy.exe"
            found: list[Path | None] = [None]
            read_calls: list[str] = []

            def finder() -> Path | None:
                return found[0]

            def reader(executable: Path, *, cwd: Path | None = None) -> AgyRuntime:
                version = executable.read_text(encoding="utf-8").strip()
                read_calls.append(version)
                if version == "timeout":
                    raise AgyQueryError("timed out")
                return AgyRuntime(executable, version, "test")

            provider = AgyProvider(
                history=history,
                executable_finder=finder,
                runtime_reader=reader,
                gemini_root=root / ".gemini",
            )
            missing = provider.detect()
            self.assertFalse(missing.installed)
            self.assertIn("not found", missing.detail)

            # Simulate transient --version timeout right after install, then recovery.
            exe_path.write_text("timeout", encoding="utf-8")
            found[0] = exe_path
            transient = provider.detect()
            self.assertFalse(transient.installed)

            exe_path.write_text("1.5.30", encoding="utf-8")
            installed = provider.detect()
            self.assertTrue(installed.installed)
            self.assertIn("1.5.30", installed.runtime_identity)
            # Second detect with unchanged file stats does not re-run `agy --version`.
            provider.detect()
            self.assertEqual(["timeout", "1.5.30"], read_calls)

            # Simulate `agy update` modifying the binary on disk.
            exe_path.write_text("1.5.31-upgraded", encoding="utf-8")
            upgraded = provider.detect()
            self.assertTrue(upgraded.installed)
            self.assertIn("1.5.31-upgraded", upgraded.runtime_identity)
            self.assertEqual(["timeout", "1.5.30", "1.5.31-upgraded"], read_calls)

    def test_upgrade_before_or_during_preflight_requires_a_new_probe(self):
        for timing in ("before", "during"):
            with self.subTest(timing=timing), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                executable = root / "agy.exe"
                executable.write_text("1.5.27")
                history = SafeHistory(root / "agy.jsonl")
                provider = AgyProvider(
                    history=history, gemini_root=root / ".gemini", sleep=lambda _: None,
                    executable_finder=lambda: executable,
                    runtime_reader=lambda path, **kw: AgyRuntime(path, path.read_text(), "test"),
                )
                scheduled = provider.detect()
                if timing == "before":
                    executable.write_text("1.6.100")

                def read_quota(rt, **kwargs):
                    if timing == "during":
                        executable.write_text("1.6.100")
                    return parse_usage_payload(
                        usage_payload(reset_time=None, remaining=1.0), observed_at=1800000000, runtime=rt
                    )

                with patch("sentinel.agy_runtime.list_models", return_value=(AgyModel(AGY_MODEL, "Test"),)) as models, \
                        patch("sentinel.agy_runtime.read_usage", side_effect=read_quota), \
                        patch("sentinel.agy.subprocess.Popen", return_value=FakeProcess()) as spawn:
                    result = provider.run_action("bootstrap", current_state=scheduled)
                self.assertEqual(0, spawn.call_count)
                if timing == "before":
                    models.assert_not_called()
                self.assertFalse(result.request_possibly_sent)
                self.assertEqual([], history.trigger_attempts())
                self.assertEqual("agy_runtime_changed", result.preflight_failure.failure_category)
                self.assertEqual(scheduled.runtime_identity, result.state.runtime_identity)
                self.assertNotEqual(scheduled.runtime_identity, provider.detect().runtime_identity)

    def test_preflight_timeout_attaches_retryable_compatibility_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            history = SafeHistory(root / "agy.jsonl")
            runner = AgyOperationRunner(
                runtime(),
                history,
                root / "workspace",
                sleep=lambda _: None,
                gemini_root=root / ".gemini",
            )
            with patch(
                "sentinel.agy_runtime.list_models",
                side_effect=AgyQueryError("The Antigravity CLI query timed out."),
            ):
                result = runner.run("rollover")
        self.assertEqual("PREFLIGHT_FAILED", result.outcome)
        self.assertFalse(result.request_possibly_sent)
        self.assertIsNotNone(result.preflight_failure)
        self.assertEqual("agy_usage_unavailable", result.preflight_failure.failure_category)
        self.assertEqual("model_catalog", result.preflight_failure.failure_stage)


if __name__ == "__main__":
    unittest.main()
