"""End-to-end TDD tests for pure v2 `pgb` CLI routing, resume, multi-seed, and export."""
from __future__ import annotations

import json
from pathlib import Path
import socket
from typing import Any

import pytest

from puregamebench import cli
from puregamebench.core.llm_client import ChatResponse
from puregamebench.core.paths import resolve_paths
from puregamebench.storage.db import BenchmarkDB
from puregamebench.suites.loader import load_suite
from puregamebench.v2.adapters import translate_witness_action


def _write_config(path: Path, model: str = "mock-v2") -> Path:
    path.write_text(
        f"""
- llm_model: {model}
  llm_base_url: https://api.example.com/v1
  llm_auth_token: sk-test
  llm_type: openai_completion
  thinking: none
  v1_only_ignored_field: keep_silent
""".strip()
        + "\n",
        encoding="utf-8",
    )
    return path


def _reply(text: str) -> ChatResponse:
    return ChatResponse(
        tool_calls=[],
        stop_reason="end_turn",
        input_tokens=10,
        output_tokens=5,
        text=text,
    )


def _make_web_dist(tmp_path: Path) -> Path:
    web_dist = tmp_path / "web_dist"
    web_dist.mkdir(exist_ok=True)
    (web_dist / "index.html").write_text("<html>v2</html>", encoding="utf-8")
    return web_dist


def test_v2_cli_rejects_removed_v1_flags_and_invalid_tier_and_seeds(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = _write_config(tmp_path / "config.yaml")
    data_dir = tmp_path / "data"

    for bad_argv in (
        ["run", "--ver", "2", "--games", "cube"],
        ["run", "--games", "cube", "--eco", "--config", str(cfg), "--data-dir", str(data_dir)],
        ["db", "import-legacy", "--dir", str(tmp_path)],
        ["generate", "--games", "cube", "--per-tier", "5"],
    ):
        with pytest.raises(SystemExit) as exc:
            cli.main(bad_argv)
        assert exc.value.code == 2

    assert (
        cli.main(
            [
                "run",
                "--games",
                "cube",
                "--tier",
                "easy",
                "--config",
                str(cfg),
                "--data-dir",
                str(data_dir),
            ]
        )
        == 2
    )
    assert "hard" in capsys.readouterr().err.lower()

    assert (
        cli.main(
            [
                "run",
                "--games",
                "cube",
                "--tier",
                "medium",
                "--config",
                str(cfg),
                "--data-dir",
                str(data_dir),
            ]
        )
        == 2
    )
    assert "hard" in capsys.readouterr().err.lower()

    assert (
        cli.main(
            [
                "run",
                "--games",
                "cube",
                "--seeds",
                "0",
                "--config",
                str(cfg),
                "--data-dir",
                str(data_dir),
            ]
        )
        == 2
    )
    assert "--seeds" in capsys.readouterr().err


def test_list_games_and_verify_suite_v2(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["list-games", "--json"]) == 0
    games_payload = json.loads(capsys.readouterr().out)
    assert len(games_payload) == 22
    cube = next(g for g in games_payload if g["id"] == "cube")
    assert cube["pool"] == "core"
    assert [lvl["level_id"] for lvl in cube["levels"]] == [
        "cube-hard-01",
        "cube-hard-04",
        "cube-hard-05",
    ]
    assert cube["budgets"] == {
        "max_steps_per_level": 300,
        "max_reflections_per_episode": 150,
        "plan_cap": 16,
    }

    assert cli.main(["list-games"]) == 0
    out_txt = capsys.readouterr().out
    assert "300" in out_txt and "150" in out_txt and "16" in out_txt

    assert cli.main(["verify-suite"]) == 0
    verify_out = capsys.readouterr().out
    assert "66" in verify_out


def test_e2e_v2_multiseed_interrupt_resume_leaderboard_and_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = _write_config(tmp_path / "config.yaml")
    data_dir = tmp_path / "data"
    web_dist = _make_web_dist(tmp_path)

    paths = resolve_paths(data_dir=data_dir)
    cube_levels = load_suite("official", paths, games=["cube"]).puzzles_by_game["cube"]
    plans_by_level: dict[str, list[dict[str, Any]]] = {}
    for puz in cube_levels:
        actions: list[dict[str, Any]] = []
        for tc in puz.witness["tool_calls"]:
            v2_name = translate_witness_action("cube", tc["name"])
            toks = tc["arguments"]["moves"].split()
            for i in range(0, len(toks), 16):
                actions.append(
                    {"action": v2_name, "args": {"moves": " ".join(toks[i : i + 16])}}
                )
        plans_by_level[puz.id] = actions

    seen_prompts: list[str] = []
    call_counter = {"seed1_l2": 0, "fail_once": True}

    class _MockLLM:
        def __init__(self, _cfg: Any) -> None:
            pass

        def chat(
            self, messages: list[dict[str, Any]], tools: Any = None, **kwargs: Any
        ) -> ChatResponse:
            assert tools is None
            user_txt = messages[1]["content"]
            seen_prompts.append(user_txt)
            if "Level 1/3" in user_txt:
                puz = cube_levels[0]
                return _reply(
                    f"<meta>solve L1</meta><add>Cube turns change visible faces</add>"
                    f"<plan>{json.dumps(plans_by_level[puz.id])}</plan>"
                )
            if "Level 2/3" in user_txt:
                call_counter["seed1_l2"] += 1
                if call_counter["seed1_l2"] == 2 and call_counter["fail_once"]:
                    call_counter["fail_once"] = False
                    raise RuntimeError("transient network drop")
                puz = cube_levels[1]
                return _reply(
                    f"<meta>solve L2</meta><keep/>"
                    f"<plan>{json.dumps(plans_by_level[puz.id])}</plan>"
                )
            puz = cube_levels[2]
            return _reply(
                f"<meta>solve L3</meta><keep/>"
                f"<plan>{json.dumps(plans_by_level[puz.id])}</plan>"
            )

    monkeypatch.setattr(cli, "LLMClient", _MockLLM)

    rc1 = cli.main(
        [
            "run",
            "--games",
            "cube",
            "--seeds",
            "2",
            "--concurrency",
            "1",
            "--display",
            "none",
            "--quiet",
            "--config",
            str(cfg),
            "--data-dir",
            str(data_dir),
        ]
    )
    err1 = capsys.readouterr().err
    assert rc1 == 1
    assert "python run.py run --resume " in err1
    batch_id = err1.split("python run.py run --resume ", 1)[1].split()[0]

    prompts_before_resume = len(seen_prompts)
    rc2 = cli.main(
        [
            "run",
            "--resume",
            batch_id,
            "--concurrency",
            "1",
            "--display",
            "none",
            "--quiet",
            "--config",
            str(cfg),
            "--data-dir",
            str(data_dir),
        ]
    )
    assert rc2 == 0
    resumed_prompts = seen_prompts[prompts_before_resume:]
    assert len(resumed_prompts) == 2
    assert "Level 2/3" in resumed_prompts[0]
    assert "[carried] Cube turns change visible faces" in resumed_prompts[0]

    assert (data_dir / "benchmark_v2.db").is_file()
    assert not (data_dir / "benchmark.db").exists()
    assert list((data_dir / "logs").glob("v2_*.jsonl"))
    assert list((data_dir / "replays").glob("v2_*.json"))

    assert (
        cli.main(["leaderboard", "show", "--json", "--data-dir", str(data_dir)]) == 0
    )
    lb_json = json.loads(capsys.readouterr().out)
    assert lb_json["benchmark_version"] == 2
    assert len(lb_json["partial_leaderboard"]) == 1
    entry = lb_json["partial_leaderboard"][0]
    assert entry["seeds_count"] == 2
    assert entry["oae_std"] == 0.0
    assert entry["games"]["cube"]["oae_score"] == 100.0

    assert cli.main(["leaderboard", "show", "--data-dir", str(data_dir)]) == 0
    lb_txt = capsys.readouterr().out
    assert "OAE" in lb_txt and "mock-v2" in lb_txt

    assert (
        cli.main(
            [
                "leaderboard",
                "build",
                "--data-dir",
                str(data_dir),
                "--web-dist",
                str(web_dist),
            ]
        )
        == 0
    )
    v2_index_path = data_dir / "site" / "data" / "index.json"
    assert v2_index_path.is_file()
    v2_index = json.loads(v2_index_path.read_text(encoding="utf-8"))
    assert v2_index["benchmark_version"] == 2
    assert "opt_in_leaderboard" in v2_index["official"]
    assert "opt_in_game_ids" in v2_index["official"]
    assert all(
        "level_index" in a and "oae_efficiency" in a and "seed" in a
        for a in v2_index["attempts_index"]
    )
    exported_replay = next((data_dir / "site" / "data" / "replays").glob("v2_*.json"))
    replay_obj = json.loads(exported_replay.read_text(encoding="utf-8"))
    assert replay_obj["reflections"][0]["call_idx"] == replay_obj["turns"][0]["turn_idx"] == 1


def test_verify_suite_subset_bridges_and_filtered_resume_preserves_batch_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["verify-suite", "--games", "bridges"]) == 0
    verify_out = capsys.readouterr().out
    assert "3 hard levels OK" in verify_out

    cfg = _write_config(tmp_path / "config.yaml")
    data_dir = tmp_path / "data"
    with BenchmarkDB(data_dir / "benchmark_v2.db") as db:
        db.upsert_batch(
            "b_multi_game",
            suite_type="official",
            suite_id="v2.0",
            games=["cube", "pegs"],
            models=[
                {
                    "model": "mock-v2",
                    "thinking": "none",
                    "llm_type": "openai_completion",
                    "llm_prov": None,
                }
            ],
            status="interrupted",
            cli_args={"seeds": 1},
        )
        db.upsert_batch(
            "b_cli_owned",
            suite_type="official",
            suite_id="v2.0",
            games=["cube"],
            models=[
                {
                    "model": "mock-v2",
                    "thinking": "none",
                    "llm_type": "codex_cli",
                    "llm_prov": None,
                }
            ],
            status="interrupted",
            cli_args={"seeds": 1},
        )

    class _FailFastLLM:
        def __init__(self, _cfg: Any) -> None:
            pass

        def chat(self, *args: Any, **kwargs: Any) -> ChatResponse:
            return _reply("no plan")

    monkeypatch.setattr(cli, "LLMClient", _FailFastLLM)
    # Cross-harness resume of CLI batch from API runner must be rejected.
    rc_cross = cli.main(
        [
            "run",
            "--resume",
            "b_cli_owned",
            "--display",
            "none",
            "--quiet",
            "--config",
            str(cfg),
            "--data-dir",
            str(data_dir),
        ]
    )
    assert rc_cross == 1
    assert "python run_cli.py run" in capsys.readouterr().err

    rc = cli.main(
        [
            "run",
            "--resume",
            "b_multi_game",
            "--games",
            "cube",
            "--display",
            "none",
            "--quiet",
            "--config",
            str(cfg),
            "--data-dir",
            str(data_dir),
        ]
    )
    assert rc == 0
    with BenchmarkDB(data_dir / "benchmark_v2.db") as db:
        batch = db.get_batch("b_multi_game")
        assert batch is not None
        assert json.loads(batch["games_json"]) == ["cube", "pegs"]
        assert batch["status"] == "interrupted"
        runs = db.query_all_runs(batch_id="b_multi_game")
        assert runs[0]["suite_version"] == "v2.0"

    dup_cfg = tmp_path / "dup.yaml"
    dup_cfg.write_text(
        "- llm_model: same-m\n  llm_prov: provA\n  llm_base_url: https://a.invalid/v1\n  llm_auth_token: k\n  llm_type: openai_completion\n  thinking: none\n"
        "- llm_model: same-m\n  llm_prov: provB\n  llm_base_url: https://b.invalid/v1\n  llm_auth_token: k\n  llm_type: openai_completion\n  thinking: none\n",
        encoding="utf-8",
    )
    assert (
        cli.main(
            [
                "run",
                "--games",
                "cube",
                "--models",
                "same-m@provA,same-m@provB",
                "--config",
                str(dup_cfg),
                "--data-dir",
                str(data_dir),
                "--display",
                "none",
            ]
        )
        == 2
    )
    assert "duplicate" in capsys.readouterr().err.lower()


def test_subset_l3_resume_as_full_allocates_fresh_run_id_without_orphan_attempts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _write_config(tmp_path / "config.yaml")
    data_dir = tmp_path / "data"
    paths = resolve_paths(data_dir=data_dir)
    cube_levels = load_suite("official", paths, games=["cube"]).puzzles_by_game["cube"]

    def _plan_for(puz: Any) -> list[dict[str, Any]]:
        actions: list[dict[str, Any]] = []
        for tc in puz.witness["tool_calls"]:
            v2_name = translate_witness_action("cube", tc["name"])
            toks = tc["arguments"]["moves"].split()
            for i in range(0, len(toks), 16):
                actions.append(
                    {"action": v2_name, "args": {"moves": " ".join(toks[i : i + 16])}}
                )
        return actions

    l1_plan = json.dumps(_plan_for(cube_levels[0]))
    l3_plan = json.dumps(_plan_for(cube_levels[2]))

    class _MockLLM:
        def __init__(self, _cfg: Any) -> None:
            pass

        def chat(
            self, messages: list[dict[str, Any]], tools: Any = None, **kwargs: Any
        ) -> ChatResponse:
            user_txt = messages[1]["content"]
            if "Level 3/1" in user_txt:
                return _reply(f"<meta>solve subset L3</meta><plan>{l3_plan}</plan>")
            if "Level 1/3" in user_txt:
                return _reply(f"<meta>solve full L1</meta><plan>{l1_plan}</plan>")
            return _reply("no plan")

    monkeypatch.setattr(cli, "LLMClient", _MockLLM)

    assert (
        cli.main(
            [
                "run",
                "--games",
                "cube",
                "--levels",
                cube_levels[2].id,
                "--display",
                "none",
                "--quiet",
                "--config",
                str(cfg),
                "--data-dir",
                str(data_dir),
            ]
        )
        == 0
    )
    with BenchmarkDB(data_dir / "benchmark_v2.db") as db:
        batch_id = str(db.query_batches()[0]["batch_id"])
        subset_runs = db.query_all_runs(batch_id=batch_id)
        assert len(subset_runs) == 1
        subset_run_id = str(subset_runs[0]["run_id"])
        assert subset_runs[0]["is_complete"] == 0
        assert subset_runs[0]["oae_score"] == 50.0

    assert (
        cli.main(
            [
                "run",
                "--resume",
                batch_id,
                "--levels",
                "all",
                "--display",
                "none",
                "--quiet",
                "--config",
                str(cfg),
                "--data-dir",
                str(data_dir),
            ]
        )
        == 0
    )
    with BenchmarkDB(data_dir / "benchmark_v2.db") as db:
        batch = db.get_batch(batch_id)
        assert batch is not None and batch["status"] == "complete"
        all_runs = db.query_all_runs(batch_id=batch_id)
        assert len(all_runs) == 2
        old_run = next(r for r in all_runs if r["run_id"] == subset_run_id)
        new_run = next(r for r in all_runs if r["run_id"] != subset_run_id)
        assert old_run["is_complete"] == 0
        assert new_run["is_complete"] == 1
        assert new_run["passed_count"] == 1
        assert new_run["oae_score"] == 16.6667
        new_atts = db.query_attempts(run_id=new_run["run_id"])
        assert sorted(a["level_index"] for a in new_atts) == [1, 2]
        assert round(sum(float(a["score"]) for a in new_atts), 4) == 16.6667


def test_v2_rejects_game_opt_and_handles_occupied_web_port(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = _write_config(tmp_path / "config.yaml")
    data_dir = tmp_path / "data"

    rc = cli.main(
        [
            "run",
            "--games",
            "sokoban",
            "--game-opt",
            "size=2",
            "--config",
            str(cfg),
            "--data-dir",
            str(data_dir),
        ]
    )
    assert rc == 2
    assert "--game-opt" in capsys.readouterr().err

    monkeypatch.setattr(cli, "ensure_websockets_available", lambda: None)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as blocker:
        blocker.bind(("127.0.0.1", 0))
        blocker.listen(1)
        busy_port = blocker.getsockname()[1]
        rc_port = cli.main(
            [
                "run",
                "--games",
                "sokoban",
                "--display",
                "web",
                "--port",
                str(busy_port),
                "--concurrency",
                "5",
                "--config",
                str(cfg),
                "--data-dir",
                str(data_dir),
            ]
        )
    err_out = capsys.readouterr().err
    assert rc_port == 1
    assert "capped at 3 slots" in err_out
    assert "Error starting web server" in err_out
    with BenchmarkDB(data_dir / "benchmark_v2.db") as db:
        assert db.query_batches() == []
