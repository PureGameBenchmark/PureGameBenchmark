"""Packaging and entry-point smoke tests for puregamebench v2."""
from __future__ import annotations

from pathlib import Path
import tomllib
import unittest


_V2_ROOT = Path(__file__).resolve().parents[2]


class TestPackaging(unittest.TestCase):
    def test_package_importable_from_v2_src_and_versioned(self) -> None:
        import puregamebench

        self.assertIsInstance(puregamebench.__version__, str)
        self.assertTrue(puregamebench.__version__)
        self.assertEqual(puregamebench.__version__, "0.1.0")
        pkg_file = Path(puregamebench.__file__).resolve()
        expected_src = (_V2_ROOT / "src").resolve()
        self.assertTrue(
            pkg_file.is_relative_to(expected_src),
            f"Expected puregamebench.__file__ ({pkg_file}) under {expected_src}",
        )

    def test_pgb_console_script_declared_in_v2_pyproject(self) -> None:
        pyproject_path = _V2_ROOT / "pyproject.toml"
        data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
        scripts = data.get("project", {}).get("scripts", {})
        self.assertEqual(scripts.get("pgb"), "puregamebench.cli:main")


def test_package_importable_and_versioned() -> None:
    TestPackaging().test_package_importable_from_v2_src_and_versioned()


if __name__ == "__main__":
    unittest.main()
