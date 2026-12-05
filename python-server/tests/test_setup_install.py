import asyncio
import builtins
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PYTHON_SERVER = Path(__file__).resolve().parents[1]
if str(PYTHON_SERVER) not in sys.path:
    sys.path.insert(0, str(PYTHON_SERVER))

builtins.visible = lambda fn: fn
builtins.index = lambda fn: fn
builtins.enter = lambda fn: fn
builtins.exit = lambda fn: fn

import dynamic_functions.Setup.main as setup_main
import dynamic_functions.Setup.Robot.main as setup_robot
import dynamic_functions.Setup.Robot.Tools.install as setup_install


def _init_terrain_repo(origin: Path) -> None:
    origin.mkdir(parents=True, exist_ok=True)
    (origin / "main.py").write_text("# terrain\n", encoding="utf-8")
    subprocess.run(["git", "init"], cwd=origin, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=origin, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=origin, check=True, capture_output=True)
    subprocess.run(["git", "add", "main.py"], cwd=origin, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=origin, check=True, capture_output=True)


class SetupInstallTerrainTests(unittest.TestCase):
    def test_base_steps_do_not_include_terrain(self):
        steps = asyncio.run(setup_main.check_steps())
        names = [s["name"] for s in steps]
        self.assertEqual(names, ["connect the remote"])
        self.assertTrue(all(s["done"] for s in steps))

    def test_status_and_tools_hold_terrain_until_media_is_done(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            origin = tmp_path / "mcp-pkg-terrain"
            _init_terrain_repo(origin)
            target = tmp_path / "Terrain"
            subprocess.run(["git", "clone", str(origin), str(target)], check=True, capture_output=True)

            client_cmd = mock.AsyncMock(return_value="Media has 5 steps:\n1. [NEXT] set up image descriptions.")
            with (
                mock.patch.object(setup_main, "TERRAIN_PATH", target),
                mock.patch.object(setup_main, "TERRAIN_REPO", str(origin)),
                mock.patch.object(setup_main, "PROGRESS_PATH", tmp_path / "progress.json"),
                mock.patch.object(setup_robot, "media_done", new=mock.AsyncMock(return_value=False)),
                mock.patch.object(setup_robot.atlantis, "client_command", new=client_cmd),
                mock.patch.object(setup_robot.atlantis, "get_caller", return_value="alice"),
            ):
                status = asyncio.run(setup_robot.get_status("", "/alice/myServer/Setup"))
                folders = asyncio.run(setup_robot.tool_folders())

            self.assertIn("## Media", status)
            self.assertNotIn("## Terrain", status)
            self.assertIn("Finish the base server and Media completely", status)
            self.assertEqual(folders, ["$Media/Robot/Tools"])
            client_cmd.assert_awaited_once_with(
                "@$Media/Robot/get_status",
                {"command_prefix": "", "current_folder": "/alice/myServer/Setup"},
            )

    def test_terrain_tools_refuse_to_run_before_media_is_done(self):
        with (
            mock.patch.object(setup_install, "media_done", new=mock.AsyncMock(return_value=False)),
            mock.patch.object(setup_main.atlantis, "get_caller", return_value="alice"),
        ):
            with self.assertRaises(RuntimeError) as ctx1:
                asyncio.run(setup_install.install_terrain())
            self.assertIn("Media setup must be finished", str(ctx1.exception))

            with self.assertRaises(RuntimeError) as ctx2:
                asyncio.run(setup_install.choose_terrain(True))
            self.assertIn("Media setup must be finished", str(ctx2.exception))

    def test_after_media_done_missing_terrain_asks_user_first(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            missing = tmp_path / "Terrain"
            client_cmd = mock.AsyncMock(return_value="Media is set up.")
            with (
                mock.patch.object(setup_main, "TERRAIN_PATH", missing),
                mock.patch.object(setup_main, "PROGRESS_PATH", tmp_path / "progress.json"),
                mock.patch.object(setup_robot, "media_done", new=mock.AsyncMock(return_value=True)),
                mock.patch.object(setup_robot.atlantis, "client_command", new=client_cmd),
                mock.patch.object(setup_robot.atlantis, "get_caller", return_value="alice"),
            ):
                status = asyncio.run(setup_robot.get_status("", "/alice/myServer/Setup"))
                folders = asyncio.run(setup_robot.tool_folders())

            self.assertIn("## Terrain (optional)", status)
            self.assertIn("choose_terrain", status)
            self.assertNotIn("call install_terrain", status)
            self.assertEqual(folders, ["$Media/Robot/Tools"])

    def test_declining_terrain_completes_setup_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            missing = tmp_path / "Terrain"
            progress = tmp_path / "progress.json"
            client_cmd = mock.AsyncMock(return_value="Media is set up.")
            with (
                mock.patch.object(setup_main, "TERRAIN_PATH", missing),
                mock.patch.object(setup_main, "PROGRESS_PATH", progress),
                mock.patch.object(setup_install, "media_done", new=mock.AsyncMock(return_value=True)),
                mock.patch.object(setup_robot, "media_done", new=mock.AsyncMock(return_value=True)),
                mock.patch.object(setup_robot.atlantis, "client_command", new=client_cmd),
                mock.patch.object(setup_robot.atlantis, "get_caller", return_value="alice"),
                mock.patch.object(setup_main.atlantis, "get_caller", return_value="alice"),
            ):
                reply = asyncio.run(setup_install.choose_terrain(False))
                self.assertIn("declined", reply)
                status = asyncio.run(setup_robot.get_status("", "/alice/myServer/Setup"))
                folders = asyncio.run(setup_robot.tool_folders())

            self.assertIn("declined optional Terrain", status)
            self.assertIn("All chosen setup steps are done", status)
            self.assertNotIn("[NEXT]", status)
            self.assertEqual(folders, ["$Media/Robot/Tools"])

    def test_choosing_terrain_instructs_install_and_clones_then_activates_robot(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            origin = tmp_path / "mcp-pkg-terrain"
            _init_terrain_repo(origin)
            target = tmp_path / "dynamic_functions" / "Terrain"
            progress = tmp_path / "progress.json"

            async def fake_cmd(cmd, data=None):
                if cmd == "@$Media/Robot/get_status":
                    return "Media is set up."
                if cmd == "@$Terrain/Robot/get_status":
                    return "Terrain has 10 steps:\n1. [NEXT] configure Terrain."
                return []

            with (
                mock.patch.object(setup_main, "TERRAIN_PATH", target),
                mock.patch.object(setup_main, "TERRAIN_REPO", str(origin)),
                mock.patch.object(setup_main, "PROGRESS_PATH", progress),
                mock.patch.object(setup_install, "TERRAIN_PATH", target),
                mock.patch.object(setup_install, "TERRAIN_REPO", str(origin)),
                mock.patch.object(setup_install, "media_done", new=mock.AsyncMock(return_value=True)),
                mock.patch.object(setup_install.atlantis, "client_log", new=mock.AsyncMock()),
                mock.patch.object(setup_install.atlantis, "get_caller", return_value="alice"),
                mock.patch.object(setup_main.atlantis, "get_caller", return_value="alice"),
                mock.patch.object(setup_robot, "media_done", new=mock.AsyncMock(return_value=True)),
                mock.patch.object(setup_robot.atlantis, "client_command", new=mock.AsyncMock(side_effect=fake_cmd)),
                mock.patch.object(setup_robot.atlantis, "get_caller", return_value="alice"),
            ):
                choose_reply = asyncio.run(setup_install.choose_terrain(True))
                self.assertIn("install_terrain", choose_reply)

                pre_install_status = asyncio.run(setup_robot.get_status("", "/alice/myServer/Setup"))
                self.assertIn("call install_terrain", pre_install_status)

                first = asyncio.run(setup_install.install_terrain())
                self.assertIn("Installed Terrain", first)
                self.assertTrue((target / "main.py").is_file())

                second = asyncio.run(setup_install.install_terrain())
                self.assertIn("already installed", second)

                post_install_status = asyncio.run(setup_robot.get_status("", "/alice/myServer/Setup"))
                folders = asyncio.run(setup_robot.tool_folders())

            self.assertIn("Terrain has 10 steps", post_install_status)
            self.assertEqual(folders, ["$Media/Robot/Tools", "$Terrain/Robot/Tools"])

    def test_install_terrain_refuses_non_git_existing_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "Terrain"
            target.mkdir()
            (target / "unrelated.txt").write_text("keep", encoding="utf-8")
            with (
                mock.patch.object(setup_main, "TERRAIN_PATH", target),
                mock.patch.object(setup_install, "TERRAIN_PATH", target),
                mock.patch.object(setup_install, "media_done", new=mock.AsyncMock(return_value=True)),
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    asyncio.run(setup_install.install_terrain())
                self.assertIn("Not touching", str(ctx.exception))
                self.assertTrue((target / "unrelated.txt").is_file())


if __name__ == "__main__":
    unittest.main()
