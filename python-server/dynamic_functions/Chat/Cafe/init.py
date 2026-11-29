"""Cafe's setup flow: one scene, one owner, no camera — nothing to ask."""

import atlantis

from ..roster import bind_caller_to_slot
from ..runner import roster_exists, start_owned_stopped_game

SCENE = "cafe"
OWNER_SLOT = "Owner"
# This game is a zone: Chat drives the Robot folder (see turn._game_robot)
ROBOT = "$Atlantis/Cafe/Robot"
# Cafe is an in-world RP zone: Audrey does not know a guest's Atlantis handle
# until they introduce themselves and she calls remember_visitor(name).
KNOWS_CALLER_NAME = False


async def game_init(game_name: str, game_key: str) -> None:
    if not roster_exists(game_name, game_key):
        await atlantis.client_command(f"@roster_create {SCENE}")

    # The owner plays themselves, not a character: bind them under their
    # Atlantis username instead of asking for a name.
    caller = atlantis.get_caller()
    if not caller:
        raise RuntimeError("No caller identity in this call context")
    await bind_caller_to_slot(game_name, game_key, OWNER_SLOT, display_name=caller)

    # Home holds the basics (readme, term_glass…); let this chat's search
    # reach it as well as the Cafe folder (including Cafe/Procedures SOPs)
    await atlantis.client_command("/path push $Home")
    await start_owned_stopped_game(game_name, game_key)
