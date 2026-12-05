import asyncio
import json
import logging
from pathlib import Path

import atlantis

logger = logging.getLogger("dynamic_function")


@visible
@index
async def index():
    """
    Folder for Setup
    """
    logger.info(f"Executing placeholder function: index...")

    await atlantis.client_log("index running")

    # Replace this return statement with your function's result
    return f"Placeholder function 'index' executed successfully."


# Setup drives onboarding in strict order:
#   1. Base MCP server (connect the remote)
#   2. Media (bundled with this server, via Media/Robot)
#   3. Optional Terrain (separate repo, cloned only after Media is done if the
#      user wants it, then configured by Terrain/Robot)
# A Robot cannot install itself, so cloning Terrain stays here in Setup.
TERRAIN_REPO = "https://github.com/ProjectAtlantis-dev/mcp-pkg-terrain"
TERRAIN_PATH = Path(__file__).absolute().parents[1] / "Terrain"
# Machine-level onboarding choices (e.g. whether the user wants optional Terrain),
# kept per user in Setup/Robot/progress.json (gitignored via *.json).
PROGRESS_PATH = Path(__file__).absolute().parent / "Robot" / "progress.json"


async def _check_remote() -> dict:
    return {"state": "this remote is running.", "fix": None}


SETUP_STEPS = [
    # (name, steps that must be done first, check)
    ("connect the remote", (), _check_remote),
]


async def check_steps() -> list[dict]:
    """One {name, done, state, fix, waitsOn} per base SETUP_STEPS entry, in order."""
    steps: list[dict] = []
    for name, needs, check in SETUP_STEPS:
        waits_on = next((number for number in needs if not steps[number - 1]["done"]), None)
        if waits_on is not None:
            steps.append({"name": name, "done": False, "waitsOn": waits_on, "fix": None,
                          "state": f"needs step {waits_on} ({SETUP_STEPS[waits_on - 1][0]}) first."})
            continue
        result = await check()
        steps.append({"name": name, "done": result["fix"] is None, "waitsOn": None, **result})
    return steps


async def check_terrain_step(choice: str | None) -> dict:
    """Status of the optional Terrain install step (only shown after Media is done)."""
    if choice == "declined":
        return {
            "name": "install Terrain (optional)",
            "done": True,
            "declined": True,
            "installed": False,
            "state": "the user declined optional Terrain setup.",
            "fix": None,
        }

    if not TERRAIN_PATH.exists():
        if choice == "chosen":
            return {
                "name": "install Terrain (optional)",
                "done": False,
                "declined": False,
                "installed": False,
                "state": f"the user wants Terrain; {TERRAIN_PATH} does not exist yet.",
                "fix": "tell the user you are installing Terrain, then call install_terrain.",
            }
        return {
            "name": "install Terrain (optional)",
            "done": False,
            "declined": False,
            "installed": False,
            "state": f"Terrain is optional and not installed ({TERRAIN_PATH} does not exist); the user has not been asked yet.",
            "fix": (
                "the base server and Media are all set up. Ask the user if they would also like "
                "to install and set up the optional Terrain package (Greenland 3D terrain server "
                "and viewer), or skip it and finish setup. End your turn and wait for their answer, "
                "then call choose_terrain with their choice."
            ),
        }

    status = await _checkout_status(TERRAIN_PATH, TERRAIN_REPO, "main.py")
    problem = _checkout_problem("Terrain", status)
    if problem:
        return {
            "name": "install Terrain (optional)",
            "done": False,
            "declined": False,
            "installed": False,
            "state": problem,
            "fix": "do not change that folder; tell the user what you found and escalate.",
        }
    return {
        "name": "install Terrain (optional)",
        "done": True,
        "declined": False,
        "installed": True,
        "state": f"Terrain ({status['revision'][:7]}) is installed at {TERRAIN_PATH}.",
        "fix": None,
    }


async def terrain_installed() -> bool:
    """Whether Terrain is validly cloned here, so its Robot can set it up."""
    if not TERRAIN_PATH.exists():
        return False
    status = await _checkout_status(TERRAIN_PATH, TERRAIN_REPO, "main.py")
    return _checkout_problem("Terrain", status) is None


def caller() -> str:
    username = atlantis.get_caller()
    if not username:
        raise RuntimeError("Setup has no caller identity")
    return username


def read_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must hold a JSON object")
    return data


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def get_terrain_choice(username: str | None) -> str | None:
    """Return 'chosen', 'declined', or None for this user."""
    if not username:
        return None
    entry = read_json(PROGRESS_PATH).get(username)
    if not isinstance(entry, dict):
        return None
    choice = entry.get("terrain")
    if choice in ("chosen", "declined"):
        return choice
    return None


def set_terrain_choice(username: str, choice: str) -> None:
    if choice not in ("chosen", "declined"):
        raise ValueError(f"terrain choice must be 'chosen' or 'declined', got {choice!r}")
    progress = read_json(PROGRESS_PATH)
    entry = progress.setdefault(username, {})
    entry["terrain"] = choice
    write_json(PROGRESS_PATH, progress)


def _checkout_problem(name: str, status: dict) -> str | None:
    path = status["path"]
    if not Path(path).exists():
        return f"{name} is not installed; {path} does not exist."
    if not status["gitCheckout"]:
        return f"{path} exists but is not a git checkout."
    if not status["fromRepository"]:
        return f"{path} is a git checkout of {', '.join(status['remotes']) or 'no remote'}, not {status['repository']}."
    if not status["installed"]:
        return f"{path} is a checkout of {status['repository']} but is incomplete."
    return None


async def _checkout_status(path: Path, repo: str, marker: str) -> dict:
    status = {"path": str(path), "repository": repo,
              "installed": (path / marker).is_file()}
    # .git is a directory in a normal clone and a file in a worktree or submodule
    status["gitCheckout"] = (path / ".git").exists()
    if not status["gitCheckout"]:
        return status
    remotes = await _git(path, "remote", "-v")
    urls = sorted({line.split()[1] for line in remotes.splitlines() if len(line.split()) > 1})
    status["remotes"] = urls
    status["fromRepository"] = any(_repo_slug(url) == _repo_slug(repo) for url in urls)
    status["revision"] = await _git(path, "rev-parse", "HEAD")
    return status


def _repo_slug(url: str) -> str:
    # https://github.com/Owner/repo(.git) and git@github.com:Owner/repo(.git) -> owner/repo
    slug = url.strip().removesuffix("/").removesuffix(".git")
    slug = slug.split("github.com", 1)[-1].lstrip(":/")
    return slug.lower()


async def _git(path: Path, *args: str) -> str:
    proc = await asyncio.create_subprocess_exec(
        "git", "-C", str(path), *args,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    out, err = await proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(
            f"git {' '.join(args)} failed in {path} (exit {proc.returncode}): {err.decode().strip()}")
    return out.decode().strip()
