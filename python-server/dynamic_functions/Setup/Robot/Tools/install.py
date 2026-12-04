"""Package installation tools for Setup's Robot (Astrid)."""

import asyncio
import logging
import shutil

import atlantis

from dynamic_functions.Setup.main import (
    TERRAIN_PATH,
    TERRAIN_REPO,
    _checkout_problem,
    _checkout_status,
)

logger = logging.getLogger("dynamic_function")


@visible
async def install_terrain():
    """
    Install the Terrain package on this machine by cloning mcp-pkg-terrain
    into dynamic_functions/Terrain.
    """
    logger.info("Executing install_terrain...")

    if TERRAIN_PATH.exists():
        status = await _checkout_status(TERRAIN_PATH, TERRAIN_REPO, "main.py")
        problem = _checkout_problem("Terrain", status)
        if problem:
            raise RuntimeError(f"{problem} Not touching {TERRAIN_PATH}.")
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
