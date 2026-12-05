"""Package installation tools for Setup's Robot (Astrid)."""

import asyncio
import logging
import shutil

import atlantis

from dynamic_functions.Media.Robot.main import is_done as media_done
from dynamic_functions.Setup.main import (
    TERRAIN_PATH,
    TERRAIN_REPO,
    _checkout_problem,
    _checkout_status,
    caller,
    set_terrain_choice,
    terrain_installed,
)

logger = logging.getLogger("dynamic_function")


@visible
async def choose_terrain(install: bool):
    """
    Record whether the user wants to install and set up the optional Terrain
    package after Media setup is complete. Call only after asking the user.
    """
    logger.info(f"Executing choose_terrain({install!r})...")

    if not await media_done():
        raise RuntimeError(
            "Media setup must be finished before offering or setting up Terrain."
        )

    username = caller()
    set_terrain_choice(username, "chosen" if install else "declined")
    if not install:
        return f"Recorded that {username} declined optional Terrain. Setup is complete."
    if await terrain_installed():
        return (
            f"Recorded that {username} wants optional Terrain; "
            f"Terrain is already installed at {TERRAIN_PATH}."
        )
    return (
        f"Recorded that {username} wants optional Terrain. "
        "Now tell the user you are installing Terrain and call install_terrain."
    )


@visible
async def install_terrain():
    """
    Install the optional Terrain package on this machine by cloning
    mcp-pkg-terrain into dynamic_functions/Terrain. Only runs after Media
    setup is complete.
    """
    logger.info("Executing install_terrain...")

    if not await media_done():
        raise RuntimeError(
            "Media setup must be finished before installing Terrain."
        )

    if TERRAIN_PATH.exists():
        status = await _checkout_status(TERRAIN_PATH, TERRAIN_REPO, "main.py")
        problem = _checkout_problem("Terrain", status)
        if problem:
            raise RuntimeError(f"{problem} Not touching {TERRAIN_PATH}.")
        username = atlantis.get_caller()
        if username:
            set_terrain_choice(username, "chosen")
        return f"Terrain ({status['revision'][:7]}) is already installed at {TERRAIN_PATH}."

    if shutil.which("git") is None:
        raise RuntimeError("Installing Terrain requires git; install git first and try again.")

    await atlantis.client_log(f"Cloning {TERRAIN_REPO} into {TERRAIN_PATH}...")
    TERRAIN_PATH.parent.mkdir(parents=True, exist_ok=True)
    proc = await asyncio.create_subprocess_exec(
        "git", "clone", TERRAIN_REPO, str(TERRAIN_PATH),
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    _, err = await proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(
            f"git clone {TERRAIN_REPO} into {TERRAIN_PATH} failed (exit {proc.returncode}): {err.decode(errors='replace').strip()}")

    status = await _checkout_status(TERRAIN_PATH, TERRAIN_REPO, "main.py")
    problem = _checkout_problem("Terrain", status)
    if problem:
        raise RuntimeError(f"Clone completed but verification failed: {problem}")

    username = atlantis.get_caller()
    if username:
        set_terrain_choice(username, "chosen")

    await _wait_for_terrain_robot()
    return f"Installed Terrain ({status['revision'][:7]}) at {TERRAIN_PATH}."


async def _wait_for_terrain_robot(timeout_seconds: float = 15.0, poll_interval: float = 0.5) -> None:
    """Wait for the file watcher to sync the newly cloned Terrain/Robot tools to the cloud."""
    if not (TERRAIN_PATH / "Robot" / "main.py").is_file():
        return
    deadline = asyncio.get_running_loop().time() + timeout_seconds
    while asyncio.get_running_loop().time() < deadline:
        try:
            rows = await atlantis.client_command("/ls", {"searchTerm": "$Terrain/Robot/*"})
            if isinstance(rows, list) and any("get_status" in str(r.get("name") or "") for r in rows):
                return
        except Exception:
            pass
        await asyncio.sleep(poll_interval)
    logger.warning("Timed out waiting for $Terrain/Robot/get_status to register after clone")
