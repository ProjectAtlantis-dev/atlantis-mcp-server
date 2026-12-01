"""Cafe's setup flow: confirm visitor name via Home modal, bind single human slot, start."""

import atlantis

from dynamic_functions.Home.modal import modal_string
from ..roster import bind_caller_to_slot
from ..runner import roster_exists, start_owned_stopped_game

SCENE = "cafe"
OWNER_SLOT = "Owner"
# This game is a zone: Chat drives the Robot folder (see turn._game_robot)
ROBOT = "$Atlantis/Cafe/Robot"
# Cafe is an in-world RP zone: Audrey does not know a guest's name
# until they introduce themselves or pay by card and she calls remember_visitor(name).
KNOWS_CALLER_NAME = False
# Barista role: Audrey cannot see terminal commands or command errors typed by the user.
SEES_TERMINAL_COMMANDS = False


async def game_init(game_name: str, game_key: str) -> None:
    caller = atlantis.get_caller()
    if not caller:
        raise RuntimeError("No caller identity in this call context")

    # Home holds the basics (readme, term_glass, modals…); push it onto this
    # chat shell's path up front so Home tools resolve before any modal opens.
    await atlantis.client_command("/path push $Home")

    if not roster_exists(game_name, game_key):
        # Confirm the visitor's character name up front using Home's string modal
        # (before creating roster.json so dismissing the modal leaves no partial state).
        display_name = await modal_string(
            "Confirm your name for the Atlantis Cafe",
            title="Atlantis Cafe",
            heading="Your Name",
            submit_label="Join",
            initial_value="Chad",
        )
        await atlantis.client_command(f"@roster_create {SCENE}")
        await bind_caller_to_slot(game_name, game_key, OWNER_SLOT, display_name=display_name)

    await start_owned_stopped_game(game_name, game_key)
