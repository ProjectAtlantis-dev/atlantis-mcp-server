import asyncio
import builtins
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PYTHON_SERVER = Path(__file__).resolve().parents[1]
if str(PYTHON_SERVER) not in sys.path:
    sys.path.insert(0, str(PYTHON_SERVER))

builtins.visible = getattr(builtins, "visible", lambda fn: fn)
builtins.index = getattr(builtins, "index", lambda fn: fn)

import dynamic_functions.Setup.main as setup_main
import dynamic_functions.Setup.Robot.Tools.install as setup_install


class SetupInstallTerrainTests(unittest.TestCase):
    def test_missing_terrain_instructs_astrid_to_call_install_terrain(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "Terrain"
            with mock.patch.object(setup_main, "TERRAIN_PATH", missing):
                steps = asyncio.run(setup_main.check_steps())
            terrain_step = next(s for s in steps if s["name"] == "install Terrain")
            self.assertFalse(terrain_step["done"])
            self.assertIn("install_terrain", terrain_step["fix"])
            self.assertNotIn("have the user run", terrain_step["fix"])

    def test_install_terrain_clones_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            origin = tmp_path / "mcp-pkg-terrain"
            origin.mkdir()
            (origin / "main.py").write_text("# terrain\n", encoding="utf-8")
            subprocess.run(["git", "init"], cwd=origin, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=origin, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=origin, check=True, capture_output=True)
            subprocess.run(["git", "add", "main.py"], cwd=origin, check=True, capture_output=True)
            subprocess.run(["git", "commit", "-m", "init"], cwd=origin, check=True, capture_output=True)

            target = tmp_path / "dynamic_functions" / "Terrain"
            with (
                mock.patch.object(setup_main, "TERRAIN_PATH", target),
                mock.patch.object(setup_main, "TERRAIN_REPO", str(origin)),
                mock.patch.object(setup_install, "TERRAIN_PATH", target),
                mock.patch.object(setup_install, "TERRAIN_REPO", str(origin)),
                mock.patch.object(setup_install.atlantis, "client_log", new=mock.AsyncMock()),
            ):
                first = asyncio.run(setup_install.install_terrain())
                self.assertIn("Installed Terrain", first)
                self.assertTrue((target / "main.py").is_file())

                second = asyncio.run(setup_install.install_terrain())
                self.assertIn("already installed", second)

    def test_install_terrain_refuses_non_git_existing_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "Terrain"
            target.mkdir()
            (target / "unrelated.txt").write_text("keep", encoding="utf-8")
            with (
                mock.patch.object(setup_main, "TERRAIN_PATH", target),
                mock.patch.object(setup_install, "TERRAIN_PATH", target),
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    asyncio.run(setup_install.install_terrain())
                self.assertIn("Not touching", str(ctx.exception))
                self.assertTrue((target / "unrelated.txt").is_file())


if __name__ == "__main__":
    unittest.main()
