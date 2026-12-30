"""Behavioral tests for scripts/build_pages.py."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.request

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "build_pages.py"


def _load_build_pages():
    spec = importlib.util.spec_from_file_location("build_pages", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _init_v1_db(data_dir: Path) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    db_path = data_dir / "benchmark_v1.db"
    env = {"PYTHONPATH": str(REPO_ROOT / "v1" / "src")}
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "from pathlib import Path; "
                "from puregamebench.storage.db import BenchmarkDB; "
                "db = BenchmarkDB(Path(sys.argv[1])); "
                "db.close()"
            ),
            str(db_path),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Failed to init v1 DB: {proc.stderr}"
    return db_path


def _make_fake_dist(dist_dir: Path, html: str = "<!doctype html><html><body>ok</body></html>") -> Path:
    dist_dir.mkdir(parents=True, exist_ok=True)
    (dist_dir / "index.html").write_text(html, encoding="utf-8")
    return dist_dir


def test_missing_v1_db_fails_with_migration_hint(tmp_path: Path) -> None:
    mod = _load_build_pages()
    v1_data = tmp_path / "data" / "v1"
    v2_data = tmp_path / "data" / "v2"
    out_dir = tmp_path / "data" / "pages"
    v1_dist = _make_fake_dist(tmp_path / "v1_dist")
    v2_dist = _make_fake_dist(tmp_path / "v2_dist")

    with pytest.raises(FileNotFoundError, match=r"prune_and_migrate_v1_data\.py --apply"):
        mod.build_and_assemble_pages(
            v1_dist=v1_dist,
            v2_dist=v2_dist,
            v1_data_dir=v1_data,
            v2_data_dir=v2_data,
            out_dir=out_dir,
        )


def test_missing_or_broken_node_modules_fails_with_install_hint(tmp_path: Path) -> None:
    mod = _load_build_pages()
    v1_data = tmp_path / "data" / "v1"
    v2_data = tmp_path / "data" / "v2"
    out_dir = tmp_path / "data" / "pages"
    _init_v1_db(v1_data)

    fake_repo = tmp_path / "repo"
    (fake_repo / "v1" / "web").mkdir(parents=True)
    (fake_repo / "v2" / "web").mkdir(parents=True)
    (fake_repo / "v1" / "web" / "node_modules").mkdir()
    # Broken symlink for v2/web/node_modules
    (fake_repo / "v2" / "web" / "node_modules").symlink_to(tmp_path / "nonexistent")

    with pytest.raises(FileNotFoundError, match=r"npm install"):
        mod.build_and_assemble_pages(
            v1_data_dir=v1_data,
            v2_data_dir=v2_data,
            out_dir=out_dir,
            repo_root=fake_repo,
        )


def test_isolated_export_ignores_pgb_data_dir_and_creates_zero_v2_db(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load_build_pages()
    v1_data = tmp_path / "data" / "v1"
    v2_data = tmp_path / "data" / "v2"  # intentionally does not exist
    decoy_dir = tmp_path / "poisoned_pgb_data_dir"
    decoy_dir.mkdir()
    out_dir = tmp_path / "data" / "pages"
    _init_v1_db(v1_data)
    v1_dist = _make_fake_dist(tmp_path / "v1_dist")
    v2_dist = _make_fake_dist(tmp_path / "v2_dist")

    monkeypatch.setenv("PGB_DATA_DIR", str(decoy_dir))

    result = mod.build_and_assemble_pages(
        v1_dist=v1_dist,
        v2_dist=v2_dist,
        v1_data_dir=v1_data,
        v2_data_dir=v2_data,
        out_dir=out_dir,
    )

    assert result == out_dir.resolve()
    assert list(decoy_dir.iterdir()) == []
    assert list(v2_data.glob("*.db*")) == []
    assert (v1_data / "site" / "data" / "index.json").is_file()
    assert (v2_data / "site" / "data" / "index.json").is_file()

    v1_index = json.loads((out_dir / "v1" / "data" / "index.json").read_text(encoding="utf-8"))
    v2_index = json.loads((out_dir / "v2" / "data" / "index.json").read_text(encoding="utf-8"))
    assert v1_index["benchmark_version"] == 1
    assert v2_index["benchmark_version"] == 2
    assert v2_index["official"]["leaderboard"] == []
    assert v2_index["runs"] == []
    assert v2_index["attempts_index"] == []
    assert len(v2_index["games"]) == 22


def test_assembles_root_landing_nojekyll_and_replaces_non_empty_out_dir(tmp_path: Path) -> None:
    mod = _load_build_pages()
    v1_data = tmp_path / "data" / "v1"
    v2_data = tmp_path / "data" / "v2"
    out_dir = tmp_path / "data" / "pages"
    _init_v1_db(v1_data)

    # Pre-populate non-empty existing pages directory with a stale file.
    (out_dir / "old_nested").mkdir(parents=True)
    (out_dir / "old_nested" / "stale.txt").write_text("stale", encoding="utf-8")

    mod.build_and_assemble_pages(
        v1_dist=REPO_ROOT / "v1" / "web" / "dist",
        v2_dist=REPO_ROOT / "v2" / "web" / "dist",
        v1_data_dir=v1_data,
        v2_data_dir=v2_data,
        out_dir=out_dir,
    )

    assert not (out_dir / "old_nested").exists()
    assert sorted(p.name for p in out_dir.parent.iterdir() if p.name.startswith(".pages.")) == []

    nojekyll = out_dir / ".nojekyll"
    assert nojekyll.is_file()
    assert nojekyll.read_bytes() == b""

    index_html = (out_dir / "index.html").read_text(encoding="utf-8")
    assert "window.location.search" in index_html
    assert "window.location.hash" in index_html
    assert "./v1/" in index_html
    assert "<noscript>" in index_html
    assert 'http-equiv="refresh"' in index_html
    assert 'content="0; url=./v1/"' in index_html
    # meta refresh must be inside <noscript> so it does not race with JS redirect
    ns_start = index_html.index("<noscript>")
    ns_end = index_html.index("</noscript>")
    assert index_html.index('http-equiv="refresh"') > ns_start
    assert index_html.index('http-equiv="refresh"') < ns_end
    assert 'href="./v1/"' in index_html
    assert 'href="./v1/#/"' in index_html
    assert 'href="./v2/#/"' in index_html

    v1_js = "".join(p.read_text(encoding="utf-8") for p in (out_dir / "v1" / "assets").glob("*.js"))
    v2_js = "".join(p.read_text(encoding="utf-8") for p in (out_dir / "v2" / "assets").glob("*.js"))
    assert "../v2/#/" in v1_js
    assert "../v1/#/" in v2_js


@pytest.mark.parametrize(
    ("rel_path", "content", "match"),
    [
        ("leak.json", '{"cli_session_id": "sess-123"}', "cli_session_id"),
        ("leak.json", '{"cli_error_message": "boom"}', "cli_error_message"),
        ("leak.json", '{"note": "see /Users/alice/private/key"}', r"/Users/alice"),
        ("leak.json", '{"note": "C:\\\\Users\\\\bob\\\\secret.txt"}', r"C:\\Users\\bob"),
        ("index.html", "<html><body>/home/alice/repo</body></html>", r"/home/alice"),
        ("logs/run.txt", "raw log", r"logs"),
        ("benchmark_v1.db", "sqlite", r"\.db"),
    ],
)
def test_sensitive_gate_rejects_leaks_and_preserves_existing_pages(
    tmp_path: Path, rel_path: str, content: str, match: str
) -> None:
    mod = _load_build_pages()
    v1_data = tmp_path / "data" / "v1"
    v2_data = tmp_path / "data" / "v2"
    out_dir = tmp_path / "data" / "pages"
    _init_v1_db(v1_data)

    # Existing valid non-empty pages directory that must remain untouched.
    (out_dir / "v1").mkdir(parents=True)
    sentinel = out_dir / "v1" / "sentinel.txt"
    sentinel.write_text("keep-me", encoding="utf-8")

    v1_dist = _make_fake_dist(tmp_path / "v1_dist")
    v2_dist = _make_fake_dist(tmp_path / "v2_dist")
    poison_target = v1_dist / rel_path
    poison_target.parent.mkdir(parents=True, exist_ok=True)
    poison_target.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match=match):
        mod.build_and_assemble_pages(
            v1_dist=v1_dist,
            v2_dist=v2_dist,
            v1_data_dir=v1_data,
            v2_data_dir=v2_data,
            out_dir=out_dir,
        )

    assert sentinel.read_text(encoding="utf-8") == "keep-me"
    assert sorted(p.name for p in out_dir.parent.iterdir() if p.name.startswith(".pages.")) == []


@pytest.mark.parametrize(
    "flag",
    [
        ["--publish-gh-pages"],
        ["--skip-build"],
        ["--v1-dist", "/tmp/fake"],
        ["--v2-dist", "/tmp/fake"],
    ],
)
def test_cli_rejects_publish_and_test_only_flags(flag: list[str]) -> None:
    proc = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), *flag],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0


def test_cli_builds_prints_worktree_guide_and_serves_routes(tmp_path: Path) -> None:
    v1_data = tmp_path / "data" / "v1"
    v2_data = tmp_path / "data" / "v2"
    out_dir = tmp_path / "data" / "pages"
    _init_v1_db(v1_data)

    # First verify default non-serve CLI exits 0 and prints manual git worktree guide.
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--v1-data-dir",
            str(v1_data),
            "--v2-data-dir",
            str(v2_data),
            "--out-dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "git worktree add --detach" in proc.stdout
    assert "switch --orphan gh-pages" in proc.stdout
    assert "git fetch origin gh-pages" in proc.stdout
    assert "git worktree remove" in proc.stdout
    assert "--force" not in proc.stdout

    # Now verify --serve --port serves all dual-version routes with HTTP 200.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    srv = subprocess.Popen(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--v1-data-dir",
            str(v1_data),
            "--v2-data-dir",
            str(v2_data),
            "--out-dir",
            str(out_dir),
            "--serve",
            "--port",
            str(port),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        base_url = f"http://127.0.0.1:{port}"
        deadline = time.monotonic() + 20.0
        ready = False
        while time.monotonic() < deadline:
            if srv.poll() is not None:
                out, err = srv.communicate(timeout=5)
                raise AssertionError(f"--serve exited early ({srv.returncode}):\n{out}\n{err}")
            try:
                with urllib.request.urlopen(f"{base_url}/", timeout=1) as resp:
                    if resp.status == 200:
                        ready = True
                        break
            except OSError:
                time.sleep(0.1)
        assert ready, "Timed out waiting for --serve HTTP server"

        for route in ("/", "/v1/", "/v2/", "/v1/data/index.json", "/v2/data/index.json"):
            with urllib.request.urlopen(f"{base_url}{route}", timeout=3) as resp:
                assert resp.status == 200, f"{route} returned {resp.status}"
                body = resp.read()
                assert len(body) > 0
                if route == "/v2/data/index.json":
                    data = json.loads(body.decode("utf-8"))
                    assert data["benchmark_version"] == 2
                    assert len(data["games"]) == 22
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=5)
        except subprocess.TimeoutExpired:
            srv.kill()
            srv.wait(timeout=5)


def test_out_dir_overlap_rejected_without_touching_data(tmp_path: Path) -> None:
    mod = _load_build_pages()
    fake_repo = tmp_path / "repo"
    data_root = fake_repo / "data"
    v1_data = data_root / "v1"
    v2_data = data_root / "v2"
    v1_db = _init_v1_db(v1_data)
    v2_data.mkdir(parents=True, exist_ok=True)
    v1_dist = _make_fake_dist(tmp_path / "dist_v1")
    v2_dist = _make_fake_dist(tmp_path / "dist_v2")
    db_bytes = v1_db.read_bytes()

    bad_cases = [
        (v1_data, v2_data, data_root),
        (v1_data, v2_data, v1_data),
        (v1_data, v2_data, v1_data / "nested"),
        (v1_data, v2_data, fake_repo),
        (v1_data, v1_data, data_root / "pages"),
    ]
    for bad_v1, bad_v2, bad_out in bad_cases:
        with pytest.raises(ValueError):
            mod.build_and_assemble_pages(
                v1_dist=v1_dist,
                v2_dist=v2_dist,
                v1_data_dir=bad_v1,
                v2_data_dir=bad_v2,
                out_dir=bad_out,
                repo_root=fake_repo,
            )

    assert v1_db.read_bytes() == db_bytes
    assert mod._HOST_PATH_RE.search("mounted at /Volumes/Data/run.json")
    assert mod._HOST_PATH_RE.search("repo at /Sites/ai-infra/PureGameBenchmark")
    instructions = mod._format_publish_instructions(data_root / "pages")
    assert (
        f"find /tmp/pgb-gh-pages -mindepth 1 -maxdepth 1 ! -name .git -exec rm -rf {{}} + && cp -a {data_root / 'pages'}/. /tmp/pgb-gh-pages/"
        in instructions
    )




