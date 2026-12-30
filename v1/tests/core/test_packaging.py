"""Packaging and entry-point smoke tests for puregamebench."""
from __future__ import annotations

from pathlib import Path
import tomllib
import unittest

_V1_ROOT = Path(__file__).resolve().parents[2]


class TestPackaging(unittest.TestCase):
    def test_package_importable_and_versioned(self) -> None:
        import puregamebench

        self.assertIsInstance(puregamebench.__version__, str)
        self.assertTrue(puregamebench.__version__)
        self.assertEqual(puregamebench.__version__, "0.1.0")
        pkg_file = Path(puregamebench.__file__).resolve()
        self.assertTrue(
            pkg_file.is_relative_to(_V1_ROOT / "src"),
            f"Expected puregamebench from {_V1_ROOT / 'src'}, got {pkg_file}",
        )

    def test_pgb_console_script_registered(self) -> None:
        data = tomllib.loads((_V1_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        scripts = data.get("project", {}).get("scripts", {})
        self.assertEqual(scripts.get("pgb"), "puregamebench.cli:main")


def test_package_importable_and_versioned() -> None:
    TestPackaging().test_package_importable_and_versioned()


if __name__ == "__main__":
    unittest.main()
