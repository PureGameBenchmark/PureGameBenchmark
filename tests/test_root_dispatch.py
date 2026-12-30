"""Behavioral tests for root dispatchers (run.py, run_cli.py) and dual-anchor paths."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import textwrap
import time

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def _make_stub_repo(tmp_path: Path, *, with_root_config: bool = False) -> Path:
    """Create a minimal dual-tree repo using the real root dispatcher scripts."""
    repo = tmp_path / "repo"
    repo.mkdir()
    for name in ("run.py", "run_cli.py", "_root_dispatch.py"):
        src = REPO_ROOT / name
        if src.is_file():
            shutil.copy2(src, repo / name)
    if with_root_config:
        (repo / "config.yaml").write_text("root: true\n", encoding="utf-8")

    stub_body = textwrap.dedent(
        """\
        import json
        import os
        from pathlib import Path
        import sys

        import puregamebench
        try:
            import puregamebench_cli
            cli_file = str(Path(puregamebench_cli.__file__).resolve())
        except Exception:
            cli_file = None

        payload = {
            "target": __TARGET__,
            "argv": sys.argv[1:],
            "cwd": os.getcwd(),
            "pythonpath": os.environ.get("PYTHONPATH", ""),
            "pgb_file": str(Path(puregamebench.__file__).resolve()),
            "cli_file": cli_file,
        }
        sys.stdout.write(json.dumps(payload) + "\\n")
        sys.stderr.write("err:" + __TARGET__ + "\\n")
        rc = int(os.environ.get("STUB_EXIT_CODE", "0"))
        raise SystemExit(rc)
        """
    )

    for ver in ("v1", "v2"):
        vroot = repo / ver
        (vroot / "src" / "puregamebench").mkdir(parents=True)
        (vroot / "src" / "puregamebench" / "__init__.py").write_text(
            f'VER = "{ver}"\n', encoding="utf-8"
        )
        (vroot / "cli" / "puregamebench_cli").mkdir(parents=True)
        (vroot / "cli" / "puregamebench_cli" / "__init__.py").write_text(
            f'VER = "{ver}"\n', encoding="utf-8"
        )
        (vroot / "run.py").write_text(
            stub_body.replace("__TARGET__", repr(f"{ver}/run.py")), encoding="utf-8"
        )
        (vroot / "cli" / "run_cli.py").write_text(
            stub_body.replace("__TARGET__", repr(f"{ver}/cli/run_cli.py")), encoding="utf-8"
        )

    return repo


def _run(
    cmd: list[str],
    *,
    cwd: Path,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
    )


def _clean_env(**extra: str) -> dict[str, str]:
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("PGB_DATA_DIR", None)
    env.update(extra)
    return env


def test_run_py_default_and_ver_routing_and_arg_order(tmp_path: Path) -> None:
    repo = _make_stub_repo(tmp_path)
    ext_cwd = tmp_path / "outside"
    ext_cwd.mkdir()

    # Default -> v2
    r_default = _run(
        [PY, str(repo / "run.py"), "run", "--games", "sokoban", "--models", "a", "b"],
        cwd=ext_cwd,
        env=_clean_env(),
    )
    assert r_default.returncode == 0, r_default.stderr
    p_default = json.loads(r_default.stdout)
    assert p_default["target"] == "v2/run.py"
    assert p_default["argv"] == ["run", "--games", "sokoban", "--models", "a", "b"]
    assert Path(p_default["cwd"]).resolve() == ext_cwd.resolve()
    assert r_default.stderr == "err:v2/run.py\n"

    # --ver 1 inside argv -> stripped, remaining order preserved
    r_v1 = _run(
        [PY, str(repo / "run.py"), "run", "--games", "cube", "--ver", "1", "--models", "m1"],
        cwd=ext_cwd,
        env=_clean_env(),
    )
    assert r_v1.returncode == 0, r_v1.stderr
    p_v1 = json.loads(r_v1.stdout)
    assert p_v1["target"] == "v1/run.py"
    assert p_v1["argv"] == ["run", "--games", "cube", "--models", "m1"]

    # --ver=2 explicit
    r_v2 = _run(
        [PY, str(repo / "run.py"), "--ver=2", "list-games"],
        cwd=ext_cwd,
        env=_clean_env(),
    )
    assert r_v2.returncode == 0, r_v2.stderr
    p_v2 = json.loads(r_v2.stdout)
    assert p_v2["target"] == "v2/run.py"
    assert p_v2["argv"] == ["list-games"]


def test_run_cli_py_default_and_ver_routing(tmp_path: Path) -> None:
    repo = _make_stub_repo(tmp_path)
    ext_cwd = tmp_path / "outside"
    ext_cwd.mkdir()

    r_default = _run(
        [PY, str(repo / "run_cli.py"), "doctor", "--json"],
        cwd=ext_cwd,
        env=_clean_env(),
    )
    assert r_default.returncode == 0, r_default.stderr
    p_default = json.loads(r_default.stdout)
    assert p_default["target"] == "v2/cli/run_cli.py"
    assert p_default["argv"] == ["doctor", "--json"]

    r_v1 = _run(
        [PY, str(repo / "run_cli.py"), "--ver=1", "run", "--games", "sokoban"],
        cwd=ext_cwd,
        env=_clean_env(),
    )
    assert r_v1.returncode == 0, r_v1.stderr
    p_v1 = json.loads(r_v1.stdout)
    assert p_v1["target"] == "v1/cli/run_cli.py"
    assert p_v1["argv"] == ["run", "--games", "sokoban"]

    # Legacy --module does NOT implicitly route run_cli.py to v1
    r_mod = _run(
        [PY, str(repo / "run_cli.py"), "--module", "sokoban"],
        cwd=ext_cwd,
        env=_clean_env(),
    )
    assert r_mod.returncode == 0, r_mod.stderr
    assert json.loads(r_mod.stdout)["target"] == "v2/cli/run_cli.py"


@pytest.mark.parametrize("script", ["run.py", "run_cli.py"])
def test_no_args_forwards_help_and_invalid_ver_exits_2(tmp_path: Path, script: str) -> None:
    repo = _make_stub_repo(tmp_path)
    expected_prefix = "v2" if script == "run.py" else "v2/cli"
    expected_v1 = "v1/run.py" if script == "run.py" else "v1/cli/run_cli.py"

    # Bare invocation -> --help
    r_bare = _run([PY, str(repo / script)], cwd=tmp_path, env=_clean_env())
    assert r_bare.returncode == 0, r_bare.stderr
    p_bare = json.loads(r_bare.stdout)
    assert p_bare["target"].startswith(expected_prefix)
    assert p_bare["argv"] == ["--help"]

    # Only --ver 1 -> --help on v1
    r_v1_bare = _run([PY, str(repo / script), "--ver", "1"], cwd=tmp_path, env=_clean_env())
    assert r_v1_bare.returncode == 0, r_v1_bare.stderr
    p_v1 = json.loads(r_v1_bare.stdout)
    assert p_v1["target"] == expected_v1
    assert p_v1["argv"] == ["--help"]

    # Invalid --ver values -> exit 2
    for bad in (["--ver", "3"], ["--ver=abc"], ["--ver"]):
        r_bad = _run([PY, str(repo / script), *bad], cwd=tmp_path, env=_clean_env())
        assert r_bad.returncode == 2, f"{script} {bad}: rc={r_bad.returncode}"
        assert r_bad.stderr.strip() != ""

    # Abbreviation disabled: --v 1 / --ve 1 must NOT be treated as --ver 1
    for abbrev in (["--v", "1"], ["--ve", "1"]):
        r_abbr = _run([PY, str(repo / script), *abbrev], cwd=tmp_path, env=_clean_env())
        assert r_abbr.returncode == 0, r_abbr.stderr
        p_abbr = json.loads(r_abbr.stdout)
        assert p_abbr["target"].startswith(expected_prefix)
        assert p_abbr["argv"] == abbrev


@pytest.mark.parametrize(
    "legacy_args",
    [
        ["--module", "sokoban"],
        ["--module=cube"],
        ["--module_mode", "level:1"],
        ["--module_mode=level:1"],
        ["--module_help"],
    ],
)
def test_run_py_legacy_module_routing(tmp_path: Path, legacy_args: list[str]) -> None:
    repo = _make_stub_repo(tmp_path)

    # Implicit v1
    r_imp = _run([PY, str(repo / "run.py"), *legacy_args], cwd=tmp_path, env=_clean_env())
    assert r_imp.returncode == 0, r_imp.stderr
    p_imp = json.loads(r_imp.stdout)
    assert p_imp["target"] == "v1/run.py"
    assert p_imp["argv"] == legacy_args

    # Explicit --ver 1
    r_v1 = _run(
        [PY, str(repo / "run.py"), "--ver", "1", *legacy_args],
        cwd=tmp_path,
        env=_clean_env(),
    )
    assert r_v1.returncode == 0, r_v1.stderr
    p_v1 = json.loads(r_v1.stdout)
    assert p_v1["target"] == "v1/run.py"
    assert p_v1["argv"] == legacy_args

    # Explicit --ver 2 -> error exit 2
    r_v2 = _run(
        [PY, str(repo / "run.py"), "--ver", "2", *legacy_args],
        cwd=tmp_path,
        env=_clean_env(),
    )
    assert r_v2.returncode == 2
    assert r_v2.stdout == ""
    assert r_v2.stderr.strip() != ""


def test_pythonpath_sibling_isolation_and_external_preservation(tmp_path: Path) -> None:
    repo = _make_stub_repo(tmp_path)
    unrelated = tmp_path / "external_lib"
    unrelated.mkdir()

    # Targeting v2 while external PYTHONPATH points to v1 + unrelated
    v1_first = os.pathsep.join(
        [str(repo / "v1" / "src"), str(unrelated), str(repo / "v1" / "cli")]
    )
    r_v2 = _run(
        [PY, str(repo / "run.py"), "--ver", "2", "list-games"],
        cwd=tmp_path,
        env=_clean_env(PYTHONPATH=v1_first),
    )
    assert r_v2.returncode == 0, r_v2.stderr
    p_v2 = json.loads(r_v2.stdout)
    v2_entries = p_v2["pythonpath"].split(os.pathsep)
    assert Path(p_v2["pgb_file"]).is_relative_to((repo / "v2" / "src").resolve())
    assert str((repo / "v2" / "src").resolve()) == v2_entries[0]
    assert str(unrelated) in v2_entries
    assert all(not Path(e).resolve().is_relative_to((repo / "v1").resolve()) for e in v2_entries if e)

    # Targeting v1 via run_cli.py while external PYTHONPATH points to v2 + unrelated
    v2_first = os.pathsep.join(
        [str(repo / "v2" / "cli"), str(repo / "v2" / "src"), str(unrelated)]
    )
    r_cli_v1 = _run(
        [PY, str(repo / "run_cli.py"), "--ver", "1", "doctor"],
        cwd=tmp_path,
        env=_clean_env(PYTHONPATH=v2_first),
    )
    assert r_cli_v1.returncode == 0, r_cli_v1.stderr
    p_cli_v1 = json.loads(r_cli_v1.stdout)
    cli_entries = p_cli_v1["pythonpath"].split(os.pathsep)
    assert Path(p_cli_v1["pgb_file"]).is_relative_to((repo / "v1" / "src").resolve())
    assert Path(p_cli_v1["cli_file"]).is_relative_to((repo / "v1" / "cli").resolve())
    assert cli_entries[:2] == [
        str((repo / "v1" / "cli").resolve()),
        str((repo / "v1" / "src").resolve()),
    ]
    assert str(unrelated) in cli_entries
    assert all(not Path(e).resolve().is_relative_to((repo / "v2").resolve()) for e in cli_entries if e)


def test_exit_code_passthrough_and_sigint_waits_for_child_cleanup(tmp_path: Path) -> None:
    repo = _make_stub_repo(tmp_path)
    r_err = _run(
        [PY, str(repo / "run.py"), "list-games"],
        cwd=tmp_path,
        env=_clean_env(STUB_EXIT_CODE="7"),
    )
    assert r_err.returncode == 7
    assert r_err.stderr == "err:v2/run.py\n"

    marker = tmp_path / "cleanup_done"
    ready = tmp_path / "child_ready"
    (repo / "v2" / "run.py").write_text(
        textwrap.dedent(
            f"""\
            from pathlib import Path
            import signal
            import sys
            import time

            def _on_sigint(signum, frame):
                time.sleep(0.25)
                Path({str(marker)!r}).write_text("cleaned", encoding="utf-8")
                sys.exit(130)

            signal.signal(signal.SIGINT, _on_sigint)
            Path({str(ready)!r}).write_text("ready", encoding="utf-8")
            time.sleep(10)
            """
        ),
        encoding="utf-8",
    )

    proc = subprocess.Popen(
        [PY, str(repo / "run.py"), "run"],
        cwd=str(tmp_path),
        env=_clean_env(),
        start_new_session=True,
    )
    deadline = time.monotonic() + 5.0
    while not ready.exists():
        assert time.monotonic() < deadline, "stub child never became ready"
        time.sleep(0.02)

    os.killpg(proc.pid, signal.SIGINT)
    rc = proc.wait(timeout=5.0)
    assert rc == 130
    assert marker.read_text(encoding="utf-8") == "cleaned"


def test_real_entrypoints_help_and_module_isolation(tmp_path: Path) -> None:
    ext_cwd = tmp_path / "ext"
    ext_cwd.mkdir()

    # Real bare invocations exit 0 with help
    for args in (
        ["run.py"],
        ["run.py", "--ver", "1"],
        ["run_cli.py"],
        ["run_cli.py", "--ver", "1"],
    ):
        res = _run([PY, str(REPO_ROOT / args[0]), *args[1:]], cwd=ext_cwd, env=_clean_env())
        assert res.returncode == 0, f"{args}: stdout={res.stdout} stderr={res.stderr}"
        assert "usage:" in res.stdout.lower()

    # Real --ver 2 --module rejected with exit code 2
    res_rej = _run(
        [PY, str(REPO_ROOT / "run.py"), "--ver", "2", "--module", "sokoban"],
        cwd=ext_cwd,
        env=_clean_env(),
    )
    assert res_rej.returncode == 2
    assert res_rej.stderr.strip() != ""

    # Real module origin check even with sibling PYTHONPATH and shared venv .pth
    probe = textwrap.dedent(
        """\
        import json
        from pathlib import Path
        import puregamebench
        import puregamebench_cli
        print(json.dumps({
            "pgb": str(Path(puregamebench.__file__).resolve()),
            "cli": str(Path(puregamebench_cli.__file__).resolve()),
        }))
        """
    )
    for ver, sibling in (("v1", "v2"), ("v2", "v1")):
        sib_pp = os.pathsep.join(
            [str(REPO_ROOT / sibling / "cli"), str(REPO_ROOT / sibling / "src")]
        )
        # Verify root dispatcher's helper computes isolated env pointing at target subtree
        res_env = _run(
            [
                PY,
                "-c",
                textwrap.dedent(
                    f"""\
                    from pathlib import Path
                    import subprocess, sys
                    sys.path.insert(0, {str(REPO_ROOT)!r})
                    from _root_dispatch import build_child_env
                    env = build_child_env(Path({str(REPO_ROOT)!r}), {ver[-1]!r}, include_cli=True)
                    raise SystemExit(subprocess.call([sys.executable, "-c", {probe!r}], env=env))
                    """
                ),
            ],
            cwd=ext_cwd,
            env=_clean_env(PYTHONPATH=sib_pp),
        )
        assert res_env.returncode == 0, res_env.stderr
        data = json.loads(res_env.stdout)
        assert Path(data["pgb"]).is_relative_to((REPO_ROOT / ver / "src").resolve())
        assert Path(data["cli"]).is_relative_to((REPO_ROOT / ver / "cli").resolve())


@pytest.mark.parametrize("ver", ["v1", "v2"])
def test_dual_anchor_resolve_paths_from_external_cwd(tmp_path: Path, ver: str) -> None:
    ext_cwd = tmp_path / "decoy_cwd"
    ext_cwd.mkdir()
    decoy_cfg = ext_cwd / "config.yaml"
    decoy_cfg.write_text("decoy: true\n", encoding="utf-8")
    explicit_cfg = tmp_path / "explicit.yaml"
    explicit_cfg.write_text("explicit: true\n", encoding="utf-8")
    explicit_data = tmp_path / "custom_data"

    # Build a synthetic dual-tree copy containing the REAL paths.py so root config.yaml
    # can be tested without touching the repo's real (gitignored) config.yaml.
    fake_repo = tmp_path / "fake_repo"
    fake_ver = fake_repo / ver
    (fake_ver / "src" / "puregamebench" / "core").mkdir(parents=True)
    (fake_ver / "src" / "puregamebench" / "__init__.py").write_text("", encoding="utf-8")
    (fake_ver / "src" / "puregamebench" / "core" / "__init__.py").write_text("", encoding="utf-8")
    shutil.copy2(
        REPO_ROOT / ver / "pyproject.toml",
        fake_ver / "pyproject.toml",
    )
    shutil.copy2(
        REPO_ROOT / ver / "src" / "puregamebench" / "core" / "paths.py",
        fake_ver / "src" / "puregamebench" / "core" / "paths.py",
    )
    (fake_repo / "config.yaml").write_text("root: true\n", encoding="utf-8")

    probe = textwrap.dedent(
        """\
        import json, os, sys
        from puregamebench.core.paths import resolve_paths
        p_def = resolve_paths()
        p_cfg = resolve_paths(config=sys.argv[1])
        p_data = resolve_paths(data_dir=sys.argv[2])
        os.environ["PGB_DATA_DIR"] = sys.argv[3]
        p_env = resolve_paths()
        print(json.dumps({
            "def": {
                "config": str(p_def.config_path),
                "data_dir": str(p_def.data_dir),
                "db_path": str(p_def.db_path),
                "site_dir": str(p_def.site_dir),
                "repo_root": str(p_def.repo_root),
            },
            "cfg": {"config": str(p_cfg.config_path)},
            "data": {
                "data_dir": str(p_data.data_dir),
                "db_path": str(p_data.db_path),
                "site_dir": str(p_data.site_dir),
            },
            "env": {
                "data_dir": str(p_env.data_dir),
                "db_path": str(p_env.db_path),
                "site_dir": str(p_env.site_dir),
            },
        }))
        """
    )
    env_data = tmp_path / "env_data"
    res = _run(
        [PY, "-c", probe, str(explicit_cfg), str(explicit_data), str(env_data)],
        cwd=ext_cwd,
        env=_clean_env(PYTHONPATH=str(fake_ver / "src")),
    )
    assert res.returncode == 0, res.stderr
    out = json.loads(res.stdout)

    expected_db = f"benchmark_{ver}.db"
    assert Path(out["def"]["config"]) == (fake_repo / "config.yaml").resolve()
    assert Path(out["def"]["config"]) != decoy_cfg.resolve()
    assert Path(out["def"]["data_dir"]) == (fake_repo / "data" / ver).resolve()
    assert Path(out["def"]["db_path"]) == (fake_repo / "data" / ver / expected_db).resolve()
    assert Path(out["def"]["site_dir"]) == (fake_repo / "data" / ver / "site").resolve()
    assert Path(out["def"]["repo_root"]) == fake_ver.resolve()

    assert Path(out["cfg"]["config"]) == explicit_cfg.resolve()

    assert Path(out["data"]["data_dir"]) == explicit_data.resolve()
    assert Path(out["data"]["db_path"]) == (explicit_data / expected_db).resolve()
    assert Path(out["data"]["site_dir"]) == (explicit_data / "site").resolve()

    assert Path(out["env"]["data_dir"]) == env_data.resolve()
    assert Path(out["env"]["db_path"]) == (env_data / expected_db).resolve()
    assert Path(out["env"]["site_dir"]) == (env_data / "site").resolve()
