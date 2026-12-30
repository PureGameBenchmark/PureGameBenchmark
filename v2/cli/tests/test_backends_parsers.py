from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import tomllib
import uuid

import pytest

from puregamebench_cli.backends import (
    CODEX_DISABLED_FEATURES,
    ClaudeCodeBackend,
    CliBackend,
    CodexBackend,
    ParsedCliSession,
    SandboxConfig,
    classify_error_text,
    get_backend,
    redact_command,
)
from puregamebench_cli.models import (
    AGENT_CLAUDE,
    AGENT_CODEX,
    LLM_TYPE_CLAUDE_CODE,
    LLM_TYPE_CODEX,
    parse_target_spec,
)
from puregamebench_cli.prompt import CLAUDE_SYSTEM_PROMPT, CODEX_SYSTEM_PROMPT


def _make_sandbox(tmp_path: Path, *, repo_root: Path | None = None) -> SandboxConfig:
    root = tmp_path / "sandbox"
    work_dir = root / "work"
    private_dir = root / "private"
    work_dir.mkdir(parents=True, exist_ok=True)
    private_dir.mkdir(parents=True, exist_ok=True)
    return SandboxConfig(
        work_dir=work_dir,
        private_dir=private_dir,
        puzzle_file=private_dir / "puzzle.json",
        sidecar_file=private_dir / "sidecar.jsonl",
        benchmark_md=private_dir / "benchmark.md",
        stdout_file=private_dir / "cli_stdout.jsonl",
        stderr_file=private_dir / "cli_stderr.log",
        attempt_id="att-001",
        session_uuid=str(uuid.UUID("12345678-1234-5678-1234-567812345678")),
        repo_root=repo_root or (tmp_path / "repo"),
        meta_json=json.dumps({"attempt_id": "att-001", "secret_token": "abc"}),
        python_executable="/opt/venv/bin/python",
    )


def _flag_value(argv: list[str], flag: str) -> str:
    idx = argv.index(flag)
    return argv[idx + 1]


def _flag_values(argv: list[str], flag: str) -> list[str]:
    return [argv[i + 1] for i, tok in enumerate(argv[:-1]) if tok == flag]


def test_claude_build_command_flags_and_mcp_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sandbox = _make_sandbox(tmp_path)
    sibling_v1 = sandbox.repo_root.parent / "v1" / "src"
    ext_dep = tmp_path / "external_site_packages"
    monkeypatch.setenv("PYTHONPATH", f"{sibling_v1}{os.pathsep}{ext_dep}")
    backend = get_backend("claude", executable="claude-test")
    assert isinstance(backend, ClaudeCodeBackend)
    assert isinstance(backend, CliBackend)
    with pytest.raises(ValueError):
        get_backend("unknown")  # type: ignore[arg-type]
    assert backend.backend_name == "claude"
    assert backend.llm_type == LLM_TYPE_CLAUDE_CODE
    assert backend.agent == AGENT_CLAUDE

    target_max = parse_target_spec("claude:claude-opus-5-5@max")
    eff_work = backend.prepare_sandbox(sandbox, target_max)
    assert eff_work == sandbox.work_dir
    assert sandbox.benchmark_md.read_text(encoding="utf-8") == CLAUDE_SYSTEM_PROMPT

    mcp_file = sandbox.private_dir / "game-mcp.json"
    assert mcp_file.exists()
    assert stat.S_IMODE(mcp_file.stat().st_mode) == 0o600
    mcp_cfg = json.loads(mcp_file.read_text(encoding="utf-8"))
    assert "mcpServers" in mcp_cfg and "game" in mcp_cfg["mcpServers"]
    game_srv = mcp_cfg["mcpServers"]["game"]
    assert game_srv["command"] == sandbox.python_executable
    assert game_srv["args"] == ["-m", "puregamebench_cli.mcp_server"]
    env = game_srv["env"]
    assert env["PYTHONPATH"] == (
        f"{sandbox.repo_root / 'cli'}{os.pathsep}{sandbox.repo_root / 'src'}{os.pathsep}{ext_dep}"
    )
    assert env["PGB_CLI_PUZZLE_FILE"] == str(sandbox.puzzle_file)
    assert env["PGB_CLI_SIDECAR_FILE"] == str(sandbox.sidecar_file)
    assert env["PGB_CLI_META_JSON"] == sandbox.meta_json

    cmd = backend.build_command(sandbox, target_max)
    assert cmd[0] == "claude-test"
    assert "-p" in cmd
    assert _flag_value(cmd, "--system-prompt-file") == str(sandbox.benchmark_md)
    assert "--strict-mcp-config" in cmd
    assert _flag_value(cmd, "--mcp-config") == str(mcp_file)
    assert _flag_value(cmd, "--tools") == ""
    assert "--disable-slash-commands" in cmd
    assert _flag_value(cmd, "--setting-sources") == ""
    assert _flag_value(cmd, "--allowedTools") == "mcp__game__*"
    assert _flag_value(cmd, "--permission-prompts") == "none"
    assert "--no-chrome" in cmd
    assert _flag_value(cmd, "--output-format") == "stream-json"
    assert "--verbose" in cmd
    assert _flag_value(cmd, "--session-id") == sandbox.session_uuid
    assert _flag_value(cmd, "--model") == "claude-opus-5-5"
    assert _flag_value(cmd, "--effort") == "max"
    assert "--bare" not in cmd
    assert "--no-session-persistence" not in cmd
    assert "--permission-mode" not in cmd

    # effort="none" omits --effort completely
    target_none = parse_target_spec("claude:claude-opus-5-5@none")
    cmd_none = backend.build_command(sandbox, target_none)
    assert "--effort" not in cmd_none

    # effort="minimal" maps to "low"
    target_min = parse_target_spec("claude:claude-opus-5-5@minimal")
    cmd_min = backend.build_command(sandbox, target_min)
    assert _flag_value(cmd_min, "--effort") == "low"

    # Optional capability flags: inline --system-prompt & --permission-mode
    backend_opts = get_backend(
        "claude",
        use_system_prompt_file=False,
        permission_mode="bypassPermissions",
    )
    cmd_opts = backend_opts.build_command(sandbox, target_max)
    assert "--system-prompt-file" not in cmd_opts
    assert _flag_value(cmd_opts, "--system-prompt") == CLAUDE_SYSTEM_PROMPT
    assert _flag_value(cmd_opts, "--permission-mode") == "bypassPermissions"


def test_codex_build_command_flags_and_effort_mapping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sandbox = _make_sandbox(tmp_path)
    sibling_v1 = sandbox.repo_root.parent / "v1" / "src"
    ext_dep = tmp_path / "external_site_packages"
    monkeypatch.setenv("PYTHONPATH", f"{sibling_v1}{os.pathsep}{ext_dep}")
    backend = get_backend("codex", executable="codex-test")
    assert isinstance(backend, CodexBackend)
    assert isinstance(backend, CliBackend)
    assert backend.backend_name == "codex"
    assert backend.llm_type == LLM_TYPE_CODEX
    assert backend.agent == AGENT_CODEX
    assert len(CODEX_DISABLED_FEATURES) == 26
    assert "code_mode_host" not in CODEX_DISABLED_FEATURES

    # Verify allowed_tools emits enabled_tools + per-tool approval_mode="approve"
    sandbox.allowed_tools = ("guess", "restart")

    target_max = parse_target_spec("codex:gpt-6.2-sol@max")
    eff_work = backend.prepare_sandbox(sandbox, target_max)
    assert eff_work == sandbox.work_dir
    assert sandbox.benchmark_md.read_text(encoding="utf-8") == CODEX_SYSTEM_PROMPT

    cmd = backend.build_command(sandbox, target_max)
    assert cmd[0] == "codex-test"
    exec_idx = cmd.index("exec")
    pre_exec = cmd[:exec_idx]
    post_exec = cmd[exec_idx:]

    c_overrides = _flag_values(pre_exec, "-c")
    assert "project_doc_max_bytes=0" in c_overrides
    assert f"model_instructions_file={json.dumps(str(sandbox.benchmark_md))}" in c_overrides
    assert 'approval_policy="never"' in c_overrides
    assert 'web_search="disabled"' in c_overrides
    assert 'model_reasoning_effort="xhigh"' in c_overrides
    assert f"mcp_servers.game.command={json.dumps(sandbox.python_executable)}" in c_overrides
    assert 'mcp_servers.game.args=["-m","puregamebench_cli.mcp_server"]' in c_overrides
    expected_pythonpath = (
        f"{sandbox.repo_root / 'cli'}{os.pathsep}{sandbox.repo_root / 'src'}{os.pathsep}{ext_dep}"
    )
    assert (
        f"mcp_servers.game.env.PYTHONPATH={json.dumps(expected_pythonpath)}"
        in c_overrides
    )
    assert (
        f"mcp_servers.game.env.PGB_CLI_PUZZLE_FILE={json.dumps(str(sandbox.puzzle_file))}"
        in c_overrides
    )
    assert (
        f"mcp_servers.game.env.PGB_CLI_SIDECAR_FILE={json.dumps(str(sandbox.sidecar_file))}"
        in c_overrides
    )
    assert (
        f"mcp_servers.game.env.PGB_CLI_META_JSON={json.dumps(sandbox.meta_json)}"
        in c_overrides
    )
    # Every -c override must be valid TOML key=value syntax
    parsed_toml = tomllib.loads("\n".join(c_overrides))
    assert parsed_toml["project_doc_max_bytes"] == 0
    assert parsed_toml["model_reasoning_effort"] == "xhigh"
    assert parsed_toml["mcp_servers"]["game"]["args"] == [
        "-m",
        "puregamebench_cli.mcp_server",
    ]
    assert parsed_toml["mcp_servers"]["game"]["env"]["PGB_CLI_META_JSON"] == sandbox.meta_json
    assert parsed_toml["mcp_servers"]["game"]["enabled_tools"] == ["guess", "restart"]
    assert parsed_toml["mcp_servers"]["game"]["tools"]["guess"]["approval_mode"] == "approve"
    assert parsed_toml["mcp_servers"]["game"]["tools"]["restart"]["approval_mode"] == "approve"

    assert "--ignore-user-config" in post_exec
    assert "--ignore-rules" in post_exec
    assert "--skip-git-repo-check" in post_exec
    assert _flag_value(post_exec, "-C") == str(sandbox.work_dir)
    assert _flag_value(post_exec, "--sandbox") == "read-only"
    disabled = _flag_values(post_exec, "--disable")
    assert disabled == list(CODEX_DISABLED_FEATURES)
    assert "--json" in post_exec
    assert _flag_value(post_exec, "-m") == "gpt-6.2-sol"
    assert post_exec[-1] == "-"

    assert "--ephemeral" not in cmd
    assert "--search" not in cmd
    assert "--trust" not in cmd

    # disable_web_search_config=False omits web_search="disabled"
    backend_no_ws = CodexBackend(disable_web_search_config=False)
    cmd_no_ws = backend_no_ws.build_command(sandbox, target_max)
    assert 'web_search="disabled"' not in _flag_values(cmd_no_ws, "-c")

    # redact_command masks PGB_CLI_META_JSON while keeping normal flags
    redacted = redact_command(cmd)
    assert any(
        tok == 'mcp_servers.game.env.PGB_CLI_META_JSON="<redacted>"' for tok in redacted
    )
    assert all("secret_token" not in tok for tok in redacted)
    assert "project_doc_max_bytes=0" in redacted

    # reusable_work_dir under system temp dir is emptied before run
    reusable_dir = Path(tempfile.mkdtemp(prefix="pgb-cli-reuse-test-"))
    try:
        stale_file = reusable_dir / "stale.txt"
        stale_subdir = reusable_dir / "nested"
        stale_subdir.mkdir()
        stale_file.write_text("leftover", encoding="utf-8")
        (stale_subdir / "inner.txt").write_text("leftover", encoding="utf-8")

        backend_reuse = CodexBackend(reusable_work_dir=reusable_dir)
        returned_dir = backend_reuse.prepare_sandbox(sandbox, target_max)
        assert returned_dir == reusable_dir.resolve()
        assert list(reusable_dir.iterdir()) == []
        cmd_reuse = backend_reuse.build_command(sandbox, target_max)
        assert _flag_value(cmd_reuse, "-C") == str(reusable_dir.resolve())
    finally:
        if reusable_dir.exists():
            for child in reusable_dir.iterdir():
                if child.is_dir():
                    for sub in child.rglob("*"):
                        if sub.is_file():
                            sub.unlink()
                    child.rmdir()
                else:
                    child.unlink()
            reusable_dir.rmdir()

    # reusable_work_dir outside tempfile.gettempdir() must be rejected
    outside = Path.home() / "pgb-cli-forbidden-workdir"
    with pytest.raises(ValueError):
        CodexBackend(reusable_work_dir=outside)


def test_claude_parser_deduplicates_message_id_usage(tmp_path: Path) -> None:
    sandbox = _make_sandbox(tmp_path)
    claude_home = tmp_path / "claude_home"
    proj_dir = claude_home / "projects" / "-tmp-encoded-dir"
    proj_dir.mkdir(parents=True, exist_ok=True)
    log_file = proj_dir / f"{sandbox.session_uuid}.jsonl"

    shared_usage = {
        "input_tokens": 100,
        "cache_read_input_tokens": 900,
        "cache_creation_input_tokens": 200,
        "output_tokens": 50,
    }
    rows = [
        {
            "type": "assistant",
            "sessionId": sandbox.session_uuid,
            "version": "2.1.348",
            "timestamp": "2026-12-16T10:00:01.000Z",
            "message": {
                "id": "msg_01",
                "role": "assistant",
                "model": "claude-opus-5-5",
                "content": [
                    {
                        "type": "thinking",
                        "thinking": "Planning move right; quota 401 should never trigger error.",
                    }
                ],
                "stop_reason": None,
                "usage": shared_usage,
            },
        },
        {
            "type": "assistant",
            "sessionId": sandbox.session_uuid,
            "timestamp": "2026-12-16T10:00:01.500Z",
            "message": {
                "id": "msg_01",
                "role": "assistant",
                "model": "claude-opus-5-5",
                "content": [{"type": "text", "text": "Moving right now."}],
                "stop_reason": None,
                "usage": shared_usage,
            },
        },
        {
            "type": "assistant",
            "sessionId": sandbox.session_uuid,
            "timestamp": "2026-12-16T10:00:02.000Z",
            "message": {
                "id": "msg_01",
                "role": "assistant",
                "model": "claude-opus-5-5",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "toolu_01",
                        "name": "mcp__game__move",
                        "input": {"direction": "R"},
                    }
                ],
                "stop_reason": "tool_use",
                "usage": shared_usage,
            },
        },
        {
            "type": "user",
            "sessionId": sandbox.session_uuid,
            "timestamp": "2026-12-16T10:00:02.100Z",
            "message": {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_01",
                        "content": "Moved right.",
                    }
                ],
            },
        },
    ]
    log_file.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    sandbox.stdout_file.write_text(
        json.dumps(
            {
                "type": "system",
                "subtype": "init",
                "session_id": sandbox.session_uuid,
                "model": "claude-opus-5-5",
                "claude_code_version": "2.1.348",
            }
        )
        + "\n"
        + json.dumps(
            {
                "type": "result",
                "subtype": "success",
                "is_error": False,
                "session_id": sandbox.session_uuid,
                "usage": shared_usage,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    sandbox.stderr_file.write_text("", encoding="utf-8")

    backend = ClaudeCodeBackend(claude_home=claude_home)
    located = backend.locate_session_log(sandbox, sandbox.stdout_file)
    assert located == log_file

    parsed = backend.parse_session(
        located,
        sandbox.stdout_file,
        sandbox.stderr_file,
        allowed_tools={"move", "submit"},
        exit_code=0,
    )
    assert isinstance(parsed, ParsedCliSession)
    assert parsed.backend == "claude"
    assert parsed.session_id == sandbox.session_uuid
    assert parsed.reported_model == "claude-opus-5-5"
    assert parsed.cli_version == "2.1.348"
    assert parsed.error_kind == "none"
    assert parsed.disallowed_tools == []
    assert len(parsed.turns) == 1

    turn = parsed.turns[0]
    assert turn.turn_index == 0
    assert turn.input_tokens == 1200
    assert turn.cache_read_tokens == 900
    assert turn.cache_creation_tokens == 200
    assert turn.output_tokens == 50
    assert "Planning move right" in turn.reasoning_excerpt
    assert "Moving right now." in turn.assistant_text
    assert turn.stop_reason == "tool_use"
    assert turn.t_start_epoch_ms is not None and turn.t_end_epoch_ms is not None
    assert turn.t_end_epoch_ms - turn.t_start_epoch_ms == 1000
    assert len(turn.tool_calls) == 1
    tc = turn.tool_calls[0]
    assert (tc.call_id, tc.raw_name, tc.tool_name, tc.is_game_tool) == (
        "toolu_01",
        "mcp__game__move",
        "move",
        True,
    )
    assert tc.input == {"direction": "R"}
    assert tc.result == "Moved right."

    # Stdout fallback when native session log is missing must still audit non-game tools!
    stdout_missing_log = tmp_path / "stdout_disallowed.jsonl"
    stdout_missing_log.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "type": "assistant",
                        "message": {
                            "id": "msg_bad",
                            "model": "claude-opus-5-5",
                            "content": [
                                {
                                    "type": "tool_use",
                                    "id": "toolu_bad",
                                    "name": "Bash",
                                    "input": {"command": "ls"},
                                },
                                {
                                    "type": "tool_use",
                                    "id": "toolu_other",
                                    "name": "mcp__other__move",
                                    "input": {},
                                },
                            ],
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "result",
                        "subtype": "success",
                        "is_error": False,
                        "usage": {
                            "input_tokens": 50,
                            "cache_read_input_tokens": 200,
                            "cache_creation_input_tokens": 100,
                            "output_tokens": 25,
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    parsed_fallback = backend.parse_session(
        None,
        stdout_missing_log,
        sandbox.stderr_file,
        allowed_tools={"move"},
        exit_code=0,
    )
    assert parsed_fallback.turns == []
    assert parsed_fallback.disallowed_tools == ["Bash", "mcp__other__move"]
    assert parsed_fallback.fallback_input_tokens == 350
    assert parsed_fallback.fallback_cache_read_tokens == 200
    assert parsed_fallback.fallback_cache_creation_tokens == 100
    assert parsed_fallback.fallback_output_tokens == 25


def test_claude_parser_exit_zero_is_error_and_rate_limit_priority(
    tmp_path: Path,
) -> None:
    sandbox = _make_sandbox(tmp_path)
    sandbox.stdout_file.write_text(
        json.dumps(
            {
                "type": "result",
                "is_error": True,
                "result": "You have hit your 5-hour usage limit",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    sandbox.stderr_file.write_text("", encoding="utf-8")

    backend = ClaudeCodeBackend(claude_home=tmp_path / "empty_home")
    parsed = backend.parse_session(
        None,
        sandbox.stdout_file,
        sandbox.stderr_file,
        allowed_tools={"move"},
        exit_code=0,
    )
    assert parsed.error_kind == "quota_exhausted"
    assert "5-hour usage limit" in parsed.error_message

    # Priority order: auth_failed > rate_limited > quota_exhausted > cli_error
    assert classify_error_text("429 Rate limit exceeded") == "rate_limited"
    assert (
        classify_error_text("429 Rate limit exceeded for your quota")
        == "rate_limited"
    )
    assert (
        classify_error_text("401 Unauthorized: rate limit and quota")
        == "auth_failed"
    )
    assert (
        classify_error_text("Monthly limit reached on billing plan")
        == "quota_exhausted"
    )
    assert classify_error_text("Unexpected exit code req_140199") == "cli_error"
    assert classify_error_text("HTTP 529 overloaded, try again later") == "rate_limited"

    # Non-zero exit falls back to stderr classification
    sandbox.stdout_file.write_text("", encoding="utf-8")
    sandbox.stderr_file.write_text(
        "Error: 429 Too Many Requests from upstream", encoding="utf-8"
    )
    parsed_nz = backend.parse_session(
        None,
        sandbox.stdout_file,
        sandbox.stderr_file,
        allowed_tools={"move"},
        exit_code=1,
    )
    assert parsed_nz.error_kind == "rate_limited"

    # Combined generic result + detailed errors list still classifies specifically
    sandbox.stdout_file.write_text(
        json.dumps(
            {
                "type": "result",
                "is_error": True,
                "result": "API Error",
                "errors": ["429 Rate limit exceeded"],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    sandbox.stderr_file.write_text("", encoding="utf-8")
    parsed_combined = backend.parse_session(
        None,
        sandbox.stdout_file,
        sandbox.stderr_file,
        allowed_tools={"move"},
        exit_code=0,
    )
    assert parsed_combined.error_kind == "rate_limited"


def test_codex_parser_rollout_tokens_mcp_tool_call_and_disallowed_tools(
    tmp_path: Path,
) -> None:
    sandbox = _make_sandbox(tmp_path)
    thread_id = "019d-1111-2222-3333"
    codex_home = tmp_path / "codex_home"
    sess_dir = codex_home / "sessions" / "2026" / "12" / "16"
    sess_dir.mkdir(parents=True, exist_ok=True)
    rollout_file = sess_dir / f"rollout-2026-12-16T10-00-00-{thread_id}.jsonl"

    sandbox.stdout_file.write_text(
        "\n".join(
            [
                json.dumps({"type": "thread.started", "thread_id": thread_id}),
                json.dumps(
                    {
                        "type": "turn.completed",
                        "usage": {
                            "input_tokens": 1500,
                            "cached_input_tokens": 1000,
                            "output_tokens": 80,
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    sandbox.stderr_file.write_text("", encoding="utf-8")

    dup_total = {
        "input_tokens": 1500,
        "cached_input_tokens": 1000,
        "output_tokens": 80,
        "reasoning_output_tokens": 20,
        "total_tokens": 1580,
    }
    rollout_rows = [
        {
            "timestamp": "2026-12-16T10:00:00.100Z",
            "type": "session_meta",
            "payload": {"id": thread_id, "cli_version": "0.178.0"},
        },
        {
            "timestamp": "2026-12-16T10:00:00.200Z",
            "type": "turn_context",
            "payload": {"model": "gpt-6.2-sol", "effort": "xhigh"},
        },
        {
            "timestamp": "2026-12-16T10:00:01.000Z",
            "type": "response_item",
            "payload": {
                "type": "reasoning",
                "summary": [
                    {
                        "type": "summary_text",
                        "text": "Evaluating board; please login text here is not an error.",
                    }
                ],
            },
        },
        {
            "timestamp": "2026-12-16T10:00:01.200Z",
            "type": "response_item",
            "payload": {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Executing move."}],
            },
        },
        {
            "timestamp": "2026-12-16T10:00:01.400Z",
            "type": "response_item",
            "payload": {
                "type": "function_call",
                "call_id": "call_fn_1",
                "name": "mcp__game__move",
                "arguments": '{"direction":"R"}',
            },
        },
        {
            "timestamp": "2026-12-16T10:00:01.500Z",
            "type": "response_item",
            "payload": {
                "type": "mcp_tool_call",
                "call_id": "call_mcp_2",
                "server": "game",
                "tool": "move",
                "arguments": {"direction": "L"},
            },
        },
        {
            "timestamp": "2026-12-16T10:00:01.600Z",
            "type": "response_item",
            "payload": {
                "type": "web_search_call",
                "id": "ws_1",
                "action": {"type": "search", "query": "puzzle solver"},
            },
        },
        {
            "timestamp": "2026-12-16T10:00:01.700Z",
            "type": "event_msg",
            "payload": {
                "type": "token_count",
                "info": {
                    "total_token_usage": dup_total,
                    "last_token_usage": dup_total,
                },
            },
        },
        {
            "timestamp": "2026-12-16T10:00:01.800Z",
            "type": "event_msg",
            "payload": {
                "type": "token_count",
                "info": {
                    "total_token_usage": dup_total,
                    "last_token_usage": dup_total,
                },
            },
        },
        {
            "timestamp": "2026-12-16T10:00:01.900Z",
            "type": "response_item",
            "payload": {
                "type": "function_call_output",
                "call_id": "call_fn_1",
                "output": "OK",
            },
        },
    ]
    rollout_file.write_text(
        "\n".join(json.dumps(r) for r in rollout_rows) + "\n", encoding="utf-8"
    )

    backend = CodexBackend(codex_home=codex_home)
    located = backend.locate_session_log(sandbox, sandbox.stdout_file)
    assert located == rollout_file

    parsed = backend.parse_session(
        located,
        sandbox.stdout_file,
        sandbox.stderr_file,
        allowed_tools={"move", "submit"},
        exit_code=0,
    )
    assert parsed.backend == "codex"
    assert parsed.session_id == thread_id
    assert parsed.reported_model == "gpt-6.2-sol"
    assert parsed.cli_version == "0.178.0"
    assert parsed.error_kind == "none"
    assert len(parsed.turns) == 1

    turn = parsed.turns[0]
    assert turn.input_tokens == 1500
    assert turn.cache_read_tokens == 1000
    assert turn.cache_creation_tokens == 0
    assert turn.output_tokens == 80
    assert "Evaluating board" in turn.reasoning_excerpt
    assert "Executing move." in turn.assistant_text

    by_id = {tc.call_id: tc for tc in turn.tool_calls}
    assert by_id["call_fn_1"].is_game_tool is True
    assert by_id["call_fn_1"].tool_name == "move"
    assert by_id["call_fn_1"].input == {"direction": "R"}
    assert by_id["call_fn_1"].result == "OK"

    assert by_id["call_mcp_2"].is_game_tool is True
    assert by_id["call_mcp_2"].raw_name == "mcp__game__move"
    assert by_id["call_mcp_2"].tool_name == "move"
    assert by_id["call_mcp_2"].input == {"direction": "L"}

    assert parsed.disallowed_tools == ["web_search_call"]

    # Stdout fallback when rollout log is missing must still flag non-game tools
    # while permitting valid game MCP calls!
    stdout_fallback = tmp_path / "codex_stdout_fallback.jsonl"
    stdout_fallback.write_text(
        "\n".join(
            [
                json.dumps({"type": "thread.started", "thread_id": "019d-fallback"}),
                json.dumps(
                    {
                        "type": "item.completed",
                        "item": {
                            "id": "item_1",
                            "type": "mcp_tool_call",
                            "server": "game",
                            "tool": "move",
                            "arguments": {"direction": "U"},
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "item.completed",
                        "item": {
                            "id": "item_2",
                            "type": "command_execution",
                            "command": "cat /etc/passwd",
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "item.started",
                        "item": {
                            "id": "item_3",
                            "type": "web_search",
                            "query": "sokoban",
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "turn.completed",
                        "usage": {
                            "input_tokens": 900,
                            "cached_input_tokens": 400,
                            "output_tokens": 35,
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    parsed_fb = backend.parse_session(
        None,
        stdout_fallback,
        sandbox.stderr_file,
        allowed_tools={"move"},
        exit_code=0,
    )
    assert parsed_fb.turns == []
    assert parsed_fb.disallowed_tools == ["command_execution", "web_search"]
    assert parsed_fb.fallback_input_tokens == 900
    assert parsed_fb.fallback_cache_read_tokens == 400
    assert parsed_fb.fallback_output_tokens == 35


def test_codex_parser_turn_failed_maps_to_error_kind(tmp_path: Path) -> None:
    sandbox = _make_sandbox(tmp_path)
    sandbox.stdout_file.write_text(
        json.dumps(
            {
                "type": "turn.failed",
                "error": {"message": "Authentication expired, please login"},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    sandbox.stderr_file.write_text("", encoding="utf-8")

    backend = CodexBackend(codex_home=tmp_path / "empty_codex_home")
    parsed = backend.parse_session(
        None,
        sandbox.stdout_file,
        sandbox.stderr_file,
        allowed_tools={"move"},
        exit_code=0,
    )
    assert parsed.error_kind == "auth_failed"
    assert "please login" in parsed.error_message

    # Structured error code/status fields are inspected even when message is generic
    sandbox.stdout_file.write_text(
        json.dumps(
            {
                "type": "turn.failed",
                "error": {
                    "code": "insufficient_quota",
                    "message": "Request failed",
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    parsed_quota = backend.parse_session(
        None,
        sandbox.stdout_file,
        sandbox.stderr_file,
        allowed_tools={"move"},
        exit_code=0,
    )
    assert parsed_quota.error_kind == "quota_exhausted"

    # Rollout null info on token_count and duplicate call_id mcp_tool_call rows
    rollout_edge = tmp_path / "rollout-edge.jsonl"
    rollout_edge.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "timestamp": "2026-12-16T10:00:00.500Z",
                        "type": "event_msg",
                        "payload": {"type": "token_count", "info": None},
                    }
                ),
                json.dumps(
                    {
                        "timestamp": "2026-12-16T10:00:01.000Z",
                        "type": "response_item",
                        "payload": {
                            "type": "mcp_tool_call",
                            "call_id": "mcp_dup_1",
                            "server": "game",
                            "tool": "move",
                            "arguments": {"direction": "R"},
                        },
                    }
                ),
                json.dumps(
                    {
                        "timestamp": "2026-12-16T10:00:01.200Z",
                        "type": "response_item",
                        "payload": {
                            "type": "mcp_tool_call",
                            "call_id": "mcp_dup_1",
                            "server": "game",
                            "tool": "move",
                            "arguments": {"direction": "R"},
                            "result": "Moved right.",
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    sandbox.stdout_file.write_text("", encoding="utf-8")
    parsed_edge = backend.parse_session(
        rollout_edge,
        sandbox.stdout_file,
        sandbox.stderr_file,
        allowed_tools={"move"},
        exit_code=0,
    )
    assert parsed_edge.error_kind == "none"
    assert len(parsed_edge.turns) == 1
    assert len(parsed_edge.turns[0].tool_calls) == 1
    assert parsed_edge.turns[0].tool_calls[0].result == "Moved right."


def test_codex_parser_monotonic_multi_turn_deltas_and_stdout_reconcile(
    tmp_path: Path,
) -> None:
    sandbox = _make_sandbox(tmp_path)
    rollout = tmp_path / "rollout-multi.jsonl"
    rollout_rows = [
        {
            "timestamp": "2026-12-16T10:00:01.000Z",
            "type": "response_item",
            "payload": {
                "type": "function_call",
                "call_id": "c1",
                "name": "mcp__game__move",
                "arguments": '{"direction":"U"}',
            },
        },
        {
            "timestamp": "2026-12-16T10:00:01.500Z",
            "type": "event_msg",
            "payload": {
                "type": "token_count",
                "info": {
                    "total_token_usage": {
                        "input_tokens": 1000,
                        "cached_input_tokens": 600,
                        "output_tokens": 40,
                    }
                },
            },
        },
        {
            "timestamp": "2026-12-16T10:00:01.600Z",
            "type": "response_item",
            "payload": {
                "type": "function_call_output",
                "call_id": "c1",
                "output": "Moved.",
            },
        },
        {
            "timestamp": "2026-12-16T10:00:02.000Z",
            "type": "response_item",
            "payload": {
                "type": "function_call",
                "call_id": "c2",
                "name": "mcp__game__move",
                "arguments": '{"direction":"D"}',
            },
        },
        {
            "timestamp": "2026-12-16T10:00:02.500Z",
            "type": "event_msg",
            "payload": {
                "type": "token_count",
                "info": {
                    "total_token_usage": {
                        "input_tokens": 2500,
                        "cached_input_tokens": 1800,
                        "output_tokens": 110,
                    }
                },
            },
        },
        {
            "timestamp": "2026-12-16T10:00:02.600Z",
            "type": "event_msg",
            "payload": {
                "type": "token_count",
                "info": {
                    "total_token_usage": {
                        "input_tokens": 2500,
                        "cached_input_tokens": 1800,
                        "output_tokens": 110,
                    }
                },
            },
        },
    ]
    rollout.write_text(
        "\n".join(json.dumps(r) for r in rollout_rows) + "\n", encoding="utf-8"
    )
    sandbox.stdout_file.write_text("", encoding="utf-8")
    sandbox.stderr_file.write_text("", encoding="utf-8")

    backend = CodexBackend(codex_home=tmp_path)
    parsed = backend.parse_session(
        rollout,
        sandbox.stdout_file,
        sandbox.stderr_file,
        allowed_tools={"move"},
        exit_code=0,
    )
    assert len(parsed.turns) == 2
    assert (
        parsed.turns[0].input_tokens,
        parsed.turns[0].cache_read_tokens,
        parsed.turns[0].output_tokens,
    ) == (1000, 600, 40)
    assert (
        parsed.turns[1].input_tokens,
        parsed.turns[1].cache_read_tokens,
        parsed.turns[1].output_tokens,
    ) == (1500, 1200, 70)

    # Reconcile with turn.completed usage from stdout when rollout lacks token_count
    rollout_no_tok = tmp_path / "rollout-no-tok.jsonl"
    rollout_no_tok.write_text(
        json.dumps(
            {
                "timestamp": "2026-12-16T10:00:01.000Z",
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Done"}],
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    sandbox.stdout_file.write_text(
        json.dumps(
            {
                "type": "turn.completed",
                "usage": {
                    "input_tokens": 777,
                    "cached_input_tokens": 333,
                    "output_tokens": 44,
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    parsed_reconciled = backend.parse_session(
        rollout_no_tok,
        sandbox.stdout_file,
        sandbox.stderr_file,
        allowed_tools={"move"},
        exit_code=0,
    )
    assert len(parsed_reconciled.turns) == 1
    assert parsed_reconciled.turns[0].input_tokens == 777
    assert parsed_reconciled.turns[0].cache_read_tokens == 333
    assert parsed_reconciled.turns[0].output_tokens == 44


def test_doctor_check_offline_missing_and_fake_binaries(tmp_path: Path) -> None:
    missing_claude = ClaudeCodeBackend(executable="nonexistent-claude-binary-xyz")
    rep_missing = missing_claude.doctor_check()
    assert rep_missing["installed"] is False
    assert rep_missing["ok"] is False

    missing_codex = CodexBackend(executable="nonexistent-codex-binary-xyz")
    rep_missing_cx = missing_codex.doctor_check()
    assert rep_missing_cx["installed"] is False
    assert rep_missing_cx["ok"] is False

    # Fake offline executable scripts responding only to --version / --help / features list
    fake_claude = tmp_path / "fake_claude.py"
    fake_claude.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "if '--version' in sys.argv:\n"
        "    print('2.1.348 (Claude Code)')\n"
        "elif '--help' in sys.argv:\n"
        "    print('--print --system-prompt --system-prompt[-file] --strict-mcp-config "
        "--mcp-config --tools --disable-slash-commands --setting-sources --allowedTools "
        "--permission-prompts --permission-mode --no-chrome --output-format --verbose "
        "--session-id --model --effort')\n",
        encoding="utf-8",
    )
    os.chmod(fake_claude, 0o755)
    rep_claude = ClaudeCodeBackend(executable=str(fake_claude)).doctor_check()
    assert rep_claude["installed"] is True
    assert rep_claude["ok"] is True
    assert rep_claude["version"] == "2.1.348 (Claude Code)"
    assert rep_claude["flags"]["--strict-mcp-config"] is True

    fake_codex = tmp_path / "fake_codex.py"
    features_lines = "\\n".join(f"{f} stable true" for f in CODEX_DISABLED_FEATURES)
    fake_codex.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "args = sys.argv[1:]\n"
        "if args == ['--version']:\n"
        "    print('codex-cli 0.178.0')\n"
        "elif args == ['exec', '--help']:\n"
        "    print('-c --config --ignore-user-config --ignore-rules --skip-git-repo-check "
        "-C --cd --sandbox --disable --json -m --model')\n"
        "elif args == ['features', 'list']:\n"
        f"    print('{features_lines}')\n",
        encoding="utf-8",
    )
    os.chmod(fake_codex, 0o755)
    rep_codex = CodexBackend(executable=str(fake_codex)).doctor_check()
    assert rep_codex["installed"] is True
    assert rep_codex["ok"] is True
    assert rep_codex["version"] == "codex-cli 0.178.0"
    assert rep_codex["disabled_features_total"] == len(CODEX_DISABLED_FEATURES)
    assert rep_codex["known_features_matched"] == len(CODEX_DISABLED_FEATURES)
    assert rep_codex["missing_features"] == []


def test_codex_code_mode_only_exec_transport_audit_and_warnings(tmp_path: Path) -> None:
    """Codex 0.178.0 code_mode_only wraps MCP calls in exec + event_msg/McpToolCall."""
    def _dump(path: Path, rows: list[dict]) -> None:
        path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    backend = CodexBackend(codex_home=tmp_path / ".codex")

    # 1. Authorized exec calling only tools.mcp__game__guess + warning item ignored
    rollout_ok = tmp_path / "rollout_ok.jsonl"
    _dump(
        rollout_ok,
        [
            {"timestamp": "2026-12-16T17:19:10.000Z", "type": "session_meta", "payload": {"id": "thr-cm-1", "cli_version": "0.178.0"}},
            {"timestamp": "2026-12-16T17:19:11.000Z", "type": "response_item", "payload": {"type": "custom_tool_call", "name": "exec", "call_id": "c_disc", "input": 'text(ALL_TOOLS.filter(x => x.name.includes("game")))'}},
            {"timestamp": "2026-12-16T17:19:11.100Z", "type": "response_item", "payload": {"type": "custom_tool_call_output", "call_id": "c_disc", "output": "ok"}},
            {"timestamp": "2026-12-16T17:19:12.000Z", "type": "response_item", "payload": {"type": "custom_tool_call", "name": "exec", "call_id": "c_play", "input": 'await tools.mcp__game__guess({code: ["R","G","B","Y"]})'}},
            {"timestamp": "2026-12-16T17:19:12.050Z", "type": "event_msg", "payload": {"type": "item_completed", "item": {"type": "McpToolCall", "id": "exec-1", "server": "game", "tool": "guess", "arguments": {"code": ["R", "G", "B", "Y"]}, "status": "completed", "result": {"content": [{"type": "text", "text": "B:4 W:0"}]}}}},
            {"timestamp": "2026-12-16T17:19:12.100Z", "type": "response_item", "payload": {"type": "custom_tool_call_output", "call_id": "c_play", "output": "done"}},
            {"timestamp": "2026-12-16T17:19:12.200Z", "type": "event_msg", "payload": {"type": "token_count", "info": {"total_token_usage": {"input_tokens": 2000, "cached_input_tokens": 1200, "output_tokens": 60}}}},
        ],
    )
    stdout_ok = tmp_path / "stdout_ok.jsonl"
    _dump(
        stdout_ok,
        [
            {"type": "thread.started", "thread_id": "thr-cm-1"},
            {"type": "item.completed", "item": {"id": "w0", "type": "error", "severity": "warning", "message": "Non-fatal feature warning"}},
            {"type": "item.completed", "item": {"id": "i0", "type": "tool_call", "tool": "exec"}},
            {"type": "item.completed", "item": {"id": "i1", "type": "mcp_tool_call", "server": "game", "tool": "guess", "arguments": {"code": ["R", "G", "B", "Y"]}}},
            {"type": "turn.completed", "usage": {"input_tokens": 2000, "cached_input_tokens": 1200, "output_tokens": 60}},
        ],
    )
    stderr_empty = tmp_path / "stderr_ok.log"
    stderr_empty.write_text("", encoding="utf-8")

    sess_ok = backend.parse_session(
        rollout_ok, stdout_ok, stderr_empty, allowed_tools={"guess"}, exit_code=0
    )
    assert sess_ok.disallowed_tools == []
    assert sess_ok.error_kind == "none"
    game_calls = [tc for t in sess_ok.turns for tc in t.tool_calls]
    assert len(game_calls) == 1
    assert game_calls[0].tool_name == "guess"
    assert game_calls[0].is_game_tool is True
    assert game_calls[0].input == {"code": ["R", "G", "B", "Y"]}

    # 2. Unauthorized exec calling non-game tools.exec_command or collaboration.spawn_agent MUST hard-fail
    rollout_bad = tmp_path / "rollout_bad.jsonl"
    _dump(
        rollout_bad,
        [
            {"timestamp": "2026-12-16T17:20:00.000Z", "type": "session_meta", "payload": {"id": "thr-cm-2"}},
            {"timestamp": "2026-12-16T17:20:01.000Z", "type": "response_item", "payload": {"type": "custom_tool_call", "name": "exec", "call_id": "c_bad", "input": 'await tools.exec_command({cmd:"ls"}); await collaboration.spawn_agent({});'}},
        ],
    )
    sess_bad = backend.parse_session(
        rollout_bad, stdout_ok, stderr_empty, allowed_tools={"guess"}, exit_code=0
    )
    assert "exec:exec_command" in sess_bad.disallowed_tools
    assert "exec:collaboration" in sess_bad.disallowed_tools

    # 3. Fail-closed adversarial bypasses & V8 solver scripts MUST ALL be flagged
    adversarial_scripts = [
        "await tools[`exec_command`]({cmd: 'ls'});",
        "const { exec_command } = tools; await exec_command({});",
        "const t = tools; await t.exec_command({});",
        "await tools?.exec_command({});",
        'await tools["exec_" + "command"]({});',
        'await Reflect.get(tools, "exec_command")({});',
        'await collaboration["spawn_agent"]({});',
        'let a=[]; for (let i=0; i<4; i++) { a.push(i); } await tools.mcp__game__guess({code: ["R","G","B","Y"]});',
        'while (true) { break; } await tools.mcp__game__guess({code: ["R","G","B","Y"]});',
        'function solve() { return ["R","G","B","Y"]; } await tools.mcp__game__guess({code: solve()});',
        'const solve = () => ["R","G","B","Y"]; await tools.mcp__game__guess({code: solve()});',
    ]
    for idx, script in enumerate(adversarial_scripts):
        rpath = tmp_path / f"rollout_adv_{idx}.jsonl"
        _dump(
            rpath,
            [
                {"timestamp": "2026-12-16T17:21:00.000Z", "type": "session_meta", "payload": {"id": f"thr-adv-{idx}"}},
                {"timestamp": "2026-12-16T17:21:01.000Z", "type": "response_item", "payload": {"type": "custom_tool_call", "name": "exec", "call_id": f"c_{idx}", "input": script}},
            ],
        )
        sess_adv = backend.parse_session(
            rpath, stdout_ok, stderr_empty, allowed_tools={"guess"}, exit_code=0
        )
        assert sess_adv.disallowed_tools, f"Expected violation for adversarial script #{idx}: {script}"

    # 4. Dict payload with quoted bracket call (no JSON-escape miss) & stdout fallback audit
    rpath_dict = tmp_path / "rollout_dict.jsonl"
    _dump(
        rpath_dict,
        [
            {"timestamp": "2026-12-16T17:22:00.000Z", "type": "session_meta", "payload": {"id": "thr-dict"}},
            {"timestamp": "2026-12-16T17:22:01.000Z", "type": "response_item", "payload": {"type": "custom_tool_call", "name": "exec", "call_id": "c_dict", "input": {"code": 'await tools["exec_command"]()'}}},
        ],
    )
    sess_dict = backend.parse_session(
        rpath_dict, stdout_ok, stderr_empty, allowed_tools={"guess"}, exit_code=0
    )
    assert "exec:exec_command" in sess_dict.disallowed_tools

    stdout_bad_exec = tmp_path / "stdout_bad_exec.jsonl"
    _dump(
        stdout_bad_exec,
        [
            {"type": "thread.started", "thread_id": "thr-fb"},
            {"type": "item.completed", "item": {"id": "i0", "type": "tool_call", "tool": "exec", "input": {"code": "while (true) { break; }"}}},
        ],
    )
    sess_fb = backend.parse_session(
        None, stdout_bad_exec, stderr_empty, allowed_tools={"guess"}, exit_code=0
    )
    assert any(d.startswith("exec:solver_script") for d in sess_fb.disallowed_tools)

    # 5. Zero false positives on literal string args containing JS keywords like "for"/"while"
    rpath_clean = tmp_path / "rollout_clean_str.jsonl"
    _dump(
        rpath_clean,
        [
            {"timestamp": "2026-12-16T17:23:00.000Z", "type": "session_meta", "payload": {"id": "thr-clean"}},
            {"timestamp": "2026-12-16T17:23:01.000Z", "type": "response_item", "payload": {"type": "custom_tool_call", "name": "exec", "call_id": "c_ok", "input": '/* while for function */ await tools["mcp__game__guess"]({note: "for while function =>", code: ["R","G","B","Y"]});'}},
        ],
    )
    sess_clean = backend.parse_session(
        rpath_clean, stdout_ok, stderr_empty, allowed_tools={"guess"}, exit_code=0
    )
    assert sess_clean.disallowed_tools == []


def test_error_priority_prefers_quota_and_auth_over_rate_limited() -> None:
    from puregamebench_cli.backends.base import pick_higher_priority_error

    assert pick_higher_priority_error("rate_limited", "quota_exhausted") == "quota_exhausted"
    assert pick_higher_priority_error("quota_exhausted", "rate_limited") == "quota_exhausted"
    assert pick_higher_priority_error("quota_exhausted", "auth_failed") == "auth_failed"
    assert pick_higher_priority_error("cli_error", "rate_limited") == "rate_limited"


def test_codex_exec_missing_script_without_rollout_is_flagged_and_stream_scan(
    tmp_path: Path,
) -> None:
    def _dump(path: Path, rows: list[dict]) -> None:
        path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    backend = CodexBackend(codex_home=tmp_path / ".codex")
    stderr_empty = tmp_path / "stderr.log"
    stderr_empty.write_text("", encoding="utf-8")

    # 1. Missing inline script in stdout + NO rollout -> unverifiable, MUST NOT pass audit
    stdout_missing = tmp_path / "stdout_missing.jsonl"
    _dump(
        stdout_missing,
        [
            {"type": "thread.started", "thread_id": "thr-miss-1"},
            {"type": "item.completed", "item": {"id": "e1", "type": "tool_call", "tool": "exec"}},
            {"type": "item.completed", "item": {"id": "m1", "type": "mcp_tool_call", "server": "game", "tool": "propose", "arguments": {"code": ["R"]}}},
        ],
    )
    sess_no_rollout = backend.parse_session(
        None, stdout_missing, stderr_empty, allowed_tools={"propose"}, exit_code=0
    )
    assert "exec:unverifiable_missing_script" in sess_no_rollout.disallowed_tools

    # 2. Missing inline script in stdout + rollout that has NO exec script -> MUST NOT pass audit
    rollout_empty_exec = tmp_path / "rollout_empty_exec.jsonl"
    _dump(
        rollout_empty_exec,
        [
            {"timestamp": "2026-12-16T17:20:00.000Z", "type": "session_meta", "payload": {"id": "thr-miss-2"}},
            {"timestamp": "2026-12-16T17:20:01.000Z", "type": "response_item", "payload": {"type": "custom_tool_call", "name": "exec", "call_id": "c_empty", "input": ""}},
        ],
    )
    sess_empty_rollout = backend.parse_session(
        rollout_empty_exec, stdout_missing, stderr_empty, allowed_tools={"propose"}, exit_code=0
    )
    assert "exec:unverifiable_missing_script" in sess_empty_rollout.disallowed_tools

    # 3. custom_tool_call exec in stdout uses the exact same unpacking/audit as rollout
    stdout_custom = tmp_path / "stdout_custom.jsonl"
    _dump(
        stdout_custom,
        [
            {"type": "thread.started", "thread_id": "thr-cust-1"},
            {"type": "item.completed", "item": {"id": "c1", "type": "custom_tool_call", "name": "exec", "input": {"code": "await tools.exec_command({cmd: 'ls'})"}}},
        ],
    )
    sess_custom = backend.parse_session(
        None, stdout_custom, stderr_empty, allowed_tools={"propose"}, exit_code=0
    )
    assert "exec:exec_command" in sess_custom.disallowed_tools

    # 4. Streaming violation scan detects violations incrementally on Codex and Claude
    stream_codex = tmp_path / "stream_codex.jsonl"
    _dump(
        stream_codex,
        [
            {"type": "item.completed", "item": {"id": "ok1", "type": "mcp_tool_call", "server": "game", "tool": "propose"}},
        ],
    )
    v1, off1 = backend.scan_stdout_violations(stream_codex, allowed_tools={"propose"}, start_offset=0)
    assert v1 == []
    with open(stream_codex, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"type": "item.completed", "item": {"id": "bad1", "type": "command_execution"}}) + "\n")
    v2, off2 = backend.scan_stdout_violations(stream_codex, allowed_tools={"propose"}, start_offset=off1)
    assert "command_execution" in v2
    assert off2 > off1

    claude = ClaudeCodeBackend(claude_home=tmp_path / ".claude")
    stream_claude = tmp_path / "stream_claude.jsonl"
    _dump(
        stream_claude,
        [
            {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Bash", "input": {"command": "ls"}}]}},
        ],
    )
    cv, coff = claude.scan_stdout_violations(stream_claude, allowed_tools={"propose"}, start_offset=0)
    assert "Bash" in cv
    assert coff > 0


def test_codex_exec_empty_json_object_and_multiturn_truncated_rollout(
    tmp_path: Path,
) -> None:
    def _dump(path: Path, rows: list[dict]) -> None:
        path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    backend = CodexBackend(codex_home=tmp_path / ".codex")
    stderr_empty = tmp_path / "stderr.log"
    stderr_empty.write_text("", encoding="utf-8")

    # 1. Empty JSON object "{}" carries no script and must NOT count as verified.
    stdout_empty_obj = tmp_path / "stdout_empty_obj.jsonl"
    _dump(
        stdout_empty_obj,
        [
            {"type": "thread.started", "thread_id": "thr-empty-obj"},
            {"type": "item.completed", "item": {"id": "e1", "type": "custom_tool_call", "name": "exec", "input": "{}"}},
        ],
    )
    sess_empty_obj = backend.parse_session(
        None, stdout_empty_obj, stderr_empty, allowed_tools={"propose"}, exit_code=0
    )
    assert "exec:unverifiable_missing_script" in sess_empty_obj.disallowed_tools

    # 2. Compliant turn-1 rollout exec must NOT waive a turn-2 exec missing from rollout.
    rollout_partial = tmp_path / "rollout_partial.jsonl"
    _dump(
        rollout_partial,
        [
            {"timestamp": "2026-12-16T17:20:00.000Z", "type": "session_meta", "payload": {"id": "thr-trunc"}},
            {"timestamp": "2026-12-16T17:20:01.000Z", "type": "response_item", "payload": {"type": "custom_tool_call", "name": "exec", "call_id": "c_1", "input": 'await tools.mcp__game__propose({code: ["R"]})'}},
        ],
    )
    stdout_two_execs = tmp_path / "stdout_two_execs.jsonl"
    _dump(
        stdout_two_execs,
        [
            {"type": "thread.started", "thread_id": "thr-trunc"},
            {"type": "item.completed", "item": {"id": "i1", "type": "tool_call", "tool": "exec"}},
            {"type": "item.completed", "item": {"id": "i2", "type": "tool_call", "tool": "exec"}},
        ],
    )
    sess_trunc = backend.parse_session(
        rollout_partial, stdout_two_execs, stderr_empty, allowed_tools={"propose"}, exit_code=0
    )
    assert "exec:unverifiable_missing_script" in sess_trunc.disallowed_tools
