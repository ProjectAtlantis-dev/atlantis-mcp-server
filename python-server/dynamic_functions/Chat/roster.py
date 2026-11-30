"""Per-game roster tools."""

import atlantis
import os
from datetime import datetime
from typing import Any, Dict, List, Optional, Set, Tuple

from .bot import BotConfigT, avatar_thumbnail_data, bot_avatar_data, bot_image_file, cache_bot, load_bot, require_persona_prompt, validate_bot_config
from .bot_tool import _initialize_bot_tool_files
from .common import _read_json, _write_json, silent_command, silently
from .game import (
    _current_game_key, _game_has_roster, _game_read, _game_roster_scene, game_dir, require_membership,
)
from .location import _connects_to, _leaf_location_keys, _require_leaf, load_location
from dynamic_functions.Home.modal import modal_string
from .scene import _load_scene, _scene_name, _scene_names, scene_bot_role, scene_slot_default_location


# A slot nobody has taken is a role that is open, not a thing that is broken:
# "available" throughout, key and label alike. The key is not persisted — a
# row's state is derived from `ai` (None/True/False) — so it only ever travels
# between the browser, roster_set_slot, and these helpers.
KEY_AVAILABLE = "available"
KEY_AI = "ai"
KEY_HUMAN = "human"
STATE_KEYS = (KEY_AVAILABLE, KEY_AI, KEY_HUMAN)

STATE_AVAILABLE = "Available"
STATE_AI = "AI"
STATE_HUMAN = "Human"
STATE_LABELS = {KEY_AVAILABLE: STATE_AVAILABLE, KEY_AI: STATE_AI, KEY_HUMAN: STATE_HUMAN}
# Callers that hold a label and need the key must look it up here rather than
# lower-casing: that only works while every label is its key capitalized.
STATE_KEY_BY_LABEL = {label: key for key, label in STATE_LABELS.items()}
# A row's state is stored as `ai`: None = nobody, True = bot, False = person.
AI_BY_STATE_KEY = {KEY_AVAILABLE: None, KEY_AI: True, KEY_HUMAN: False}

SIGHTINGS_FILENAME = "sightings.json"


def _number_duplicate_display_names(rows: List[Dict[str, Any]]) -> None:
    used: set[str] = set()
    for row in rows:
        raw_display_name = row.get("displayName")
        if raw_display_name is None:
            continue
        display_name = str(raw_display_name).strip()
        if not display_name:
            continue

        if display_name not in used:
            used.add(display_name)
            continue

        count = 2
        numbered_name = f"{display_name} {count}"
        while numbered_name in used:
            count += 1
            numbered_name = f"{display_name} {count}"
        row["displayName"] = numbered_name
        used.add(numbered_name)


def _scene_slot_state_key(scene: str, index: int, slot: Dict[str, Any]) -> str:
    """The state a scene declares for one slot, defaulting to available.

    A scene describes the shape of a game — who is meant to be a bot and which
    role is meant for a person. Unknown values are rejected rather than ignored,
    so a typo in a scene file surfaces instead of silently producing a roster of
    empty slots.
    """
    raw = str(slot.get("state") or KEY_AVAILABLE).strip().lower()
    if raw not in STATE_KEYS:
        raise ValueError(
            f"Scene {scene!r} row {index} has unknown state {raw!r}; "
            f"expected one of: {', '.join(STATE_KEYS)}"
        )
    return raw


def _scene_roster_rows(game_name: str, scene: str) -> List[Dict[str, Any]]:
    """Convert a static scene into initial per-game roster rows."""
    rows: List[Dict[str, Any]] = []
    for index, slot in enumerate(_load_scene(game_name, scene)):
        if not isinstance(slot, dict):
            raise ValueError(f"Scene {scene!r} row {index} must be an object")

        key = str(slot.get("key", "")).strip()
        bot_sid = str(slot.get("bot_sid", "")).strip()
        if not key:
            raise ValueError(f"Scene {scene!r} row {index} is missing key")
        if not bot_sid:
            raise ValueError(f"Scene {scene!r} row {index} is missing bot_sid")

        scene_slot_default_location(game_name, scene, key)
        rows.append({
            "key": key,
            "bot_sid": bot_sid,
            "ai": AI_BY_STATE_KEY[_scene_slot_state_key(scene, index, slot)],
            "displayName": None,
            "location": None,
            "spawned_at": None,
            "session_key": None,
            "sid": None,
            "user_game_id": None,
            "bound_at": None,
        })
    return rows


def _apply_scene_human_defaults(rows: List[Dict[str, Any]]) -> None:
    """Name the scene's human slots after their slot, and hand over the first.

    The player is stepping into a character, so the slot keeps that character's
    name — a human playing the `Chad` slot is "Chad", not the caller's sid. Only
    the creator is here when the roster is built, so they take the first such
    slot outright; any further human slots stay unclaimed under the same
    role-derived name until someone binds and renames them.
    """
    claimed = False
    for row in rows:
        if row.get("ai") is not False:
            continue
        name = str(row["key"])
        if claimed:
            row["displayName"] = name
            continue
        _set_roster_slot_human(row, name)
        claimed = True


def _load_game_roster(game_name: str, game_key: str) -> List[Dict[str, Any]]:
    """Load a game's finalized roster.json, requiring it to already exist."""
    data_dir = require_membership(game_name, game_key)
    roster_path = os.path.join(data_dir, "roster.json")
    if not os.path.isfile(roster_path):
        raise RuntimeError("must create scene roster for this game first")

    rows = _read_json(roster_path)
    if not isinstance(rows, list):
        raise ValueError(f"Game {game_key!r} roster.json must be a JSON array")
    return rows


def _find_roster_row(rows: List[Dict[str, Any]], sid_or_key: str) -> Dict[str, Any]:
    """Find one roster row by slot key, human sid, or AI bot sid."""
    needle = str(sid_or_key or "").strip()
    if not needle:
        raise ValueError("sid required")

    matches: List[Dict[str, Any]] = []
    for row in rows:
        candidates = [row.get("key")]
        if row.get("ai") is False:
            candidates.append(row.get("sid"))
        elif row.get("ai") is True:
            candidates.append(row.get("bot_sid"))
        if needle in candidates:
            matches.append(row)

    if not matches:
        raise ValueError(f"Unknown roster sid or slot: {needle!r}")
    if len(matches) > 1:
        keys = ", ".join(row["key"] for row in matches)
        raise ValueError(f"Roster id {needle!r} is ambiguous; use one of these slot keys: {keys}")
    return matches[0]


def _write_game_roster(game_name: str, game_key: str, rows: List[Dict[str, Any]]) -> None:
    data_dir = require_membership(game_name, game_key)
    _write_json(os.path.join(data_dir, "roster.json"), rows)


def _sightings_path(game_name: str, game_key: str) -> str:
    return os.path.join(require_membership(game_name, game_key), SIGHTINGS_FILENAME)


def _load_sightings(game_name: str, game_key: str) -> Dict[str, List[str]]:
    path = _sightings_path(game_name, game_key)
    raw = _read_json(path, {}) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Game {game_key!r} {SIGHTINGS_FILENAME} must be a JSON object")

    sightings: Dict[str, List[str]] = {}
    for bot_sid, human_sids in raw.items():
        if not isinstance(human_sids, list) or not all(isinstance(sid, str) for sid in human_sids):
            raise ValueError(
                f"Game {game_key!r} sighting record for {bot_sid!r} must be a list of human sids"
            )
        sightings[str(bot_sid)] = human_sids
    return sightings


async def _show_first_sightings(
    game_name: str,
    game_key: str,
    rows: Optional[List[Dict[str, Any]]] = None,
) -> bool:
    """Show each bot's portrait once when the calling human first shares its location.

    Bots that joined without a portrait have nothing to show and are skipped.
    """
    human_sid = str(atlantis.get_caller() or "").strip()
    if not human_sid:
        return False

    roster = rows if rows is not None else _load_game_roster(game_name, game_key)
    human_locations = {
        str(row.get("location") or "").strip()
        for row in roster
        if row.get("ai") is False and row.get("sid") == human_sid and row.get("location")
    }
    if not human_locations:
        return False

    sightings = _load_sightings(game_name, game_key)
    shown = False
    for bot_row in roster:
        if bot_row.get("ai") is not True or bot_row.get("location") not in human_locations:
            continue
        bot_sid = str(bot_row["bot_sid"])
        seen_by = sightings.setdefault(bot_sid, [])
        bot_image = load_bot(game_name, game_key, bot_sid)["image"]
        if human_sid in seen_by or not bot_image:
            continue

        # Tie the portrait to the bot's sid first so its chat bubbles show it as an avatar
        # Written sid-scoped, so it reaches all the user's terminals from this tool's own shell
        await atlantis.client_command(f"/avatar set {bot_sid}", data={"image": bot_avatar_data(game_name, game_key, bot_sid)})
        await atlantis.client_image(
            bot_image_file(game_name, game_key, bot_sid),
            sid=bot_sid,
            location=str(bot_row["location"]),
            shell="chat",
        )
        seen_by.append(human_sid)
        shown = True

    if shown:
        _write_json(_sightings_path(game_name, game_key), sightings)
    return shown


def _roster_row_state(row: Dict[str, Any]) -> str:
    state = str(row.get("state") or "").strip().lower()
    if state in STATE_LABELS:
        return STATE_LABELS[state]
    if row.get("ai") is True:
        return STATE_AI
    if row.get("ai") is False or row.get("session_key") or row.get("sid"):
        return STATE_HUMAN
    return STATE_AVAILABLE


def _roster_row_name(row: Dict[str, Any], state: str) -> str:
    if state == STATE_AVAILABLE:
        return ""
    if state == STATE_AI:
        return str(row.get("displayName") or row.get("bot_sid") or "")
    return str(row.get("displayName") or row.get("sid") or row.get("bot_sid") or "")


def _roster_row_label(row: Dict[str, Any], available_label: str = "-") -> str:
    state = _roster_row_state(row)
    return _roster_row_name(row, state) or available_label


def _caller_roster_row(
    roster: List[Dict[str, Any]],
    session_key: str,
    caller_sid: Optional[str],
) -> Optional[Dict[str, Any]]:
    row = next((row for row in roster if row.get("session_key") == session_key), None)
    if row is not None:
        return row
    if caller_sid:
        return next(
            (
                row for row in roster
                if _roster_row_state(row) == STATE_HUMAN and row.get("sid") == caller_sid
            ),
            None,
        )
    return None


def _display_roster_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Project live roster rows into the table order shown to users."""
    columns = [
        "key",
        "bot_sid",
        "state",
        "displayName",
        "sid",
        "location",
        "session_key",
        "bound_at",
        "spawned_at",
    ]
    out = []
    for row in rows:
        state = _roster_row_state(row)
        display_row = dict(row)
        display_row["state"] = state
        display_row["displayName"] = _roster_row_name(row, state)
        out.append({column: display_row.get(column, "") for column in columns})
    return out


@public
async def roster_list(game_name: str, game_key: str) -> List[Dict[str, Any]]:
    """Show this game's live roster.json, including any roster_bind changes."""
    rows = _load_game_roster(game_name, game_key)
    display_rows = _display_roster_rows(rows)
    await atlantis.client_data(f"{game_key} roster", display_rows)
    return display_rows


def _reset_roster_slot(target: Dict[str, Any]) -> None:
    target["displayName"] = None
    target["location"] = None
    target.pop("last_location", None)
    target["spawned_at"] = None
    target["session_key"] = None
    target["sid"] = None
    target["user_game_id"] = None
    target["bound_at"] = None


def _set_roster_slot_available(target: Dict[str, Any]) -> None:
    _reset_roster_slot(target)
    target["ai"] = None


def _set_roster_slot_ai(target: Dict[str, Any], bot_sid: Optional[str] = None) -> None:
    bot_sid = str(bot_sid or "").strip()
    _reset_roster_slot(target)
    target["ai"] = True
    if bot_sid:
        target["bot_sid"] = bot_sid


def _set_roster_slot_human(target: Dict[str, Any], display_name: str) -> None:
    session_key = atlantis.get_session_key()
    if not session_key:
        raise RuntimeError("No session key in this call context")
    display_name = str(display_name or "").strip()
    if not display_name:
        raise ValueError("display_name required")
    # Rebinding an existing human changes identity, not their world position.
    position = {key: target.get(key) for key in ("location", "spawned_at")} if target.get("ai") is False else {}
    _reset_roster_slot(target)
    target.update(position)
    target["session_key"] = session_key
    target["sid"] = atlantis.get_caller() or None
    target["user_game_id"] = atlantis.get_user_game_id()
    target["ai"] = False
    target["displayName"] = display_name
    target["bound_at"] = datetime.now().isoformat(timespec="seconds")


@public
async def roster_set_slot(
    game_name: str,
    game_key: str,
    slot_key: str,
    state: str,
    display_name: Optional[str] = None,
    bot_sid: Optional[str] = None,
) -> Dict[str, Any]:
    """Set an available roster slot to AI or Human."""
    slot_key = str(slot_key or "").strip()
    if not slot_key:
        raise ValueError("slot_key required")

    state_key = str(state or "").strip().lower()
    if state_key not in STATE_KEYS:
        raise ValueError("state must be one of: available, ai, human")

    rows = _load_game_roster(game_name, game_key)
    target = next((row for row in rows if row.get("key") == slot_key), None)
    if target is None:
        raise ValueError(f"Unknown roster slot: {slot_key!r}")

    moved_slots: List[tuple[Dict[str, Any], Optional[str]]] = [(target, target.get("location") or None)]
    if state_key == KEY_AVAILABLE:
        _set_roster_slot_available(target)
    elif state_key == KEY_AI:
        _set_roster_slot_ai(target, bot_sid)
    else:
        _set_roster_slot_human(target, str(display_name or ""))

    _write_game_roster(game_name, game_key, rows)
    _initialize_bot_tool_files(game_name, game_key, rows)
    await silently(
        atlantis.client_log(f"roster_set_slot game_key: {game_key!r} slot_key: {slot_key!r} state: {state_key!r}"),
        atlantis.client_data(f"{game_key} roster slot", _display_roster_rows([target])[0]),
        atlantis.client_data(f"{game_key} roster", _display_roster_rows(rows)),
    )
    for moved_slot, previous_location in moved_slots:
        if previous_location:
            await _notify_roster_slot_moved(game_name, game_key, moved_slot, moved_slot.get("location") or None)
    return target


@public
async def roster_create(game_name: str, game_key: str, scene: str) -> List[Dict[str, Any]]:
    """Create <game_name>/Data/games/<game_key>/roster.json from a static scene file."""
    await silently(atlantis.client_log(f"roster_create game_key: {game_key!r} scene: {scene!r}"))
    data_dir = require_membership(game_name, game_key)
    scene_name = _scene_name(scene)
    rows = _scene_roster_rows(game_name, scene)
    _apply_scene_human_defaults(rows)
    _number_duplicate_display_names(rows)
    _write_json(os.path.join(data_dir, "roster.json"), rows)
    _initialize_bot_tool_files(game_name, game_key, rows)
    meta = _read_json(os.path.join(data_dir, "game.json")) or {}
    meta["roster_scene"] = scene_name
    meta["roster_created_at"] = datetime.now().isoformat(timespec="seconds")
    meta.pop("roster", None)
    _write_json(os.path.join(data_dir, "game.json"), meta)
    display_rows = _display_roster_rows(rows)
    await silently(atlantis.client_data(f"{game_key} roster", display_rows))
    return display_rows


@public
async def roster_join_bot(game_name: str, game_key: str, slot_key: str, bot: BotConfigT) -> Dict[str, Any]:
    """Add a bot to an AI slot and spawn it at the slot's defaultLocation.

    Chat knows nothing about a bot until this call, so the caller supplies the
    whole BotConfigT; the game caches it and reads only that from here on. The
    cached prompt is the bot's persona followed by this game's role for it.
    """
    bot = validate_bot_config(bot)
    require_persona_prompt(bot)
    slot_key = str(slot_key or "").strip()
    if not slot_key:
        raise ValueError("slot_key required")

    rows = _load_game_roster(game_name, game_key)
    target = next((row for row in rows if row.get("key") == slot_key), None)
    if target is None:
        raise ValueError(f"Unknown roster slot: {slot_key!r}")
    if target.get("ai") is not True:
        raise ValueError(f"Roster slot {slot_key!r} is not an AI slot")
    if target.get("location"):
        raise RuntimeError(f"Roster slot {slot_key!r} is already in the world")

    scene = _game_roster_scene(_game_read(game_name, game_key))
    if not scene:
        raise RuntimeError(f"Game {game_key!r} has no roster scene")
    location = scene_slot_default_location(game_name, scene, slot_key)
    bot["prompt"] = f"{bot['prompt']}\n\n{scene_bot_role(game_name, scene, bot['sid'])}"

    cache_bot(game_name, game_key, bot)
    target["bot_sid"] = bot["sid"]
    target["displayName"] = bot["displayName"]
    _number_duplicate_display_names(rows)
    _write_game_roster(game_name, game_key, rows)
    _initialize_bot_tool_files(game_name, game_key, rows)
    await silently(atlantis.client_log(
        f"roster_join_bot game_key: {game_key!r} slot_key: {slot_key!r} bot_sid: {bot['sid']!r}"
    ))
    return await _roster_move(game_name, game_key, slot_key, location, reason="spawn")


@public
async def roster_bind(game_name: str, game_key: str, slot_key: str) -> Dict[str, Any]:
    """Bind the caller's Atlantis session to a slot, asking for their character's name."""
    return await bind_caller_to_slot(game_name, game_key, slot_key, display_name=None)


async def bind_caller_to_slot(
    game_name: str,
    game_key: str,
    slot_key: str,
    display_name: Optional[str],
) -> Dict[str, Any]:
    """Bind the caller's Atlantis session to a roster slot.

    `display_name=None` asks the caller for a character name; a game that
    already knows what to call them passes it and nothing is asked.
    """
    session_key = atlantis.get_session_key()
    if not session_key:
        raise RuntimeError("No session key in this call context")
    await silently(atlantis.client_log(
        f"roster_bind game_key: {game_key!r} slot_key: {slot_key!r} session_key: {session_key!r}"
    ))

    slot_key = str(slot_key or "").strip()
    if not slot_key:
        raise ValueError("slot_key required")

    rows = _load_game_roster(game_name, game_key)
    target = None
    for row in rows:
        if row.get("key") == slot_key:
            target = row

    if target is None:
        raise ValueError(f"Unknown roster slot: {slot_key!r}")

    existing_session = target.get("session_key")
    if existing_session and existing_session != session_key:
        raise RuntimeError(f"Slot {slot_key!r} is already bound")

    if display_name is None:
        display_name = await modal_string(
            "Enter name for your character",
            title="Roster - Human",
            submit_label="Join",
            initial_value=target.get("displayName") or slot_key,
        )
        if display_name is None:
            return {"cancelled": True, "key": slot_key}
    display_name = str(display_name).strip()
    if not display_name:
        raise ValueError("display_name required")

    _set_roster_slot_human(target, display_name)
    _write_game_roster(game_name, game_key, rows)
    # Set the human player's chat-bubble avatar (from the slot's character portrait)
    # and display name so their bubbles show their character instead of raw sid.
    caller_sid = str(atlantis.get_caller() or "").strip()
    slot_bot_sid = str(target.get("bot_sid") or "").strip()
    if caller_sid and slot_bot_sid:
        bot = await silent_command("$Bot/bot_get", {"bot_sid": slot_bot_sid})
        bot_image = bot.get("image") if isinstance(bot, dict) else None
        if bot_image:
            await silent_command(
                f"/avatar set {caller_sid}",
                {"image": avatar_thumbnail_data(bot_image), "who": display_name},
            )
    await silently(
        atlantis.client_log(f"Saved roster binding for {game_key!r} slot {slot_key!r}"),
        atlantis.client_data(f"{game_key} roster slot", _display_roster_rows([target])[0]),
        atlantis.client_data(f"{game_key} roster", _display_roster_rows(rows)),
    )
    return target


def _movement_log_label(reason: str) -> str:
    reason = str(reason or "move").strip() or "move"
    labels = {
        "spawn": "spawn",
        "teleport": "teleport",
        "move": "move",
    }
    return labels.get(reason, reason or "move")


async def _notify_roster_slot_moved(game_name: str, game_key: str, target: Dict[str, Any], location: Optional[str]) -> None:
    from .camera import camera_slot_moved

    await camera_slot_moved(game_name, game_key, target["key"], location)


# Movement lines are the transcript's only record of who was where: Node keeps
# neither sid nor location on description events. They are written here in one
# fixed form and read back by roster_visible_event_ids, which matches them
# exactly against the lines this module could have written.
_MOVE_ENTERED = "entered"
_MOVE_LEFT = "left"


def _location_label(game_name: str, location: str) -> str:
    return load_location(game_name, location).get("displayName") or location


def _movement_text(name: str, verb: str, place: str) -> str:
    return f"{name} {verb} {place}."


def roster_alone_text(game_name: str, row: Dict[str, Any], location: str) -> str:
    return f"{_roster_row_label(row)} is alone in {_location_label(game_name, location)}."


async def _describe_roster_slot_moved(game_name: str, target: Dict[str, Any], verb: str, location: str) -> None:
    await atlantis.client_description(
        _movement_text(_roster_row_label(target), verb, _location_label(game_name, location)),
        location=location,
        shell="chat",
    )


def _presence_lines(game_name: str, roster: List[Dict[str, Any]]) -> Dict[str, Tuple[str, str, str]]:
    """Every movement/alone line this game could have written -> (slot key, kind, location)."""
    lines: Dict[str, Tuple[str, str, str]] = {}
    for row in roster:
        name = _roster_row_name(row, _roster_row_state(row))
        if not name:
            continue
        for location in _leaf_location_keys(game_name):
            place = _location_label(game_name, location)
            for kind, text in (
                (_MOVE_ENTERED, _movement_text(name, _MOVE_ENTERED, place)),
                (_MOVE_LEFT, _movement_text(name, _MOVE_LEFT, place)),
                ("alone", roster_alone_text(game_name, row, location)),
            ):
                if text in lines and lines[text] != (row["key"], kind, location):
                    raise ValueError(f"Presence line {text!r} is ambiguous in game {game_name!r}; roster names or location labels collide")
                lines[text] = (row["key"], kind, location)
    return lines


def _speaker_slot_keys(roster: List[Dict[str, Any]]) -> Dict[str, str]:
    keys: Dict[str, str] = {}
    for row in roster:
        sid = row.get("bot_sid") if row.get("ai") is True else row.get("sid") if row.get("ai") is False else None
        if sid:
            keys[str(sid)] = row["key"]
    return keys


def roster_visible_event_ids(
    game_name: str,
    roster: List[Dict[str, Any]],
    raw_transcript: List[Dict[str, Any]],
    slot_key: str,
) -> Set[str]:
    """Ids of the chat/description/command/error events the slot witnessed.

    Replays the transcript in order, tracking every slot's location from its
    movement lines; an event is witnessed when it happened in the room the
    slot was standing in at that moment. A leaver still sees their own exit,
    an arriver their own entrance. A typed command or its error happened in
    its user's terminal, so it is witnessed where that user stands, like
    their chat.
    """
    lines = _presence_lines(game_name, roster)
    speakers = _speaker_slot_keys(roster)
    where: Dict[str, Optional[str]] = {}
    visible: Set[str] = set()
    for msg in raw_transcript:
        msg_type = msg.get("type")
        if msg_type == "description":
            content = str(msg.get("content") or "")
            if content in lines:
                mover, kind, location = lines[content]
                if kind == _MOVE_ENTERED:
                    where[mover] = location
                if where.get(slot_key) == location:
                    visible.add(str(msg["id"]))
                if kind == _MOVE_LEFT:
                    where[mover] = None
            elif "zone_describe" in str(msg.get("who") or ""):
                # Scene/location note emitted by Chat.zone.zone_describe (e.g. on @enter)
                visible.add(str(msg["id"]))
            else:
                raise ValueError(f"Unrecognized description in transcript (event {msg.get('id')}): {content!r}")
        elif msg_type in ("chat", "command", "error"):
            sid = str(msg.get("sid") or "")
            if sid not in speakers:
                # Not a roster member, so not standing anywhere: nobody witnessed it
                continue
            location = where.get(speakers[sid])
            if location and where.get(slot_key) == location:
                visible.add(str(msg["id"]))
    return visible


def _require_adjacent_move(game_name: str, previous: str, location: str) -> None:
    if not previous:
        raise RuntimeError("Roster slot has no current location; use roster_spawn or roster_teleport first")
    if previous == location:
        return

    from_previous = {str(name or "").strip() for name in _connects_to(game_name, previous)}
    from_location = {str(name or "").strip() for name in _connects_to(game_name, location)}
    if location in from_previous or previous in from_location:
        return

    allowed = sorted(name for name in (from_previous | from_location) if name)
    suffix = f" Adjacent locations: {', '.join(allowed)}." if allowed else ""
    raise ValueError(f"Cannot move from {previous!r} to non-adjacent location {location!r}.{suffix}")


async def _roster_move(game_name: str, game_key: str, sid_or_slot: str, location: str, reason: str = "move") -> Dict[str, Any]:
    """Move a roster slot to a Location.

    `sid_or_slot` may be a roster slot key, a bound human sid, or an AI bot sid.
    If a bot sid appears more than once in the roster, use the slot key.
    """
    load_location(game_name, location)
    _require_leaf(game_name, location)

    rows = _load_game_roster(game_name, game_key)
    target = _find_roster_row(rows, sid_or_slot)
    previous = target.get("location") or ""
    movement_reason = str(reason or "move").strip() or "move"
    if movement_reason == "move":
        _require_adjacent_move(game_name, previous, location)
    target["location"] = location
    target.pop("last_location", None)
    if not target.get("spawned_at") or movement_reason == "spawn":
        target["spawned_at"] = datetime.now().isoformat(timespec="seconds")

    _write_game_roster(game_name, game_key, rows)
    log_label = _movement_log_label(movement_reason)
    await silently(
        atlantis.client_log(
            f"{log_label}: {target.get('displayName', sid_or_slot)} -> {location}"
            + (f" from {previous}" if previous and previous != location else "")
        ),
        atlantis.client_data(f"{game_key} roster slot", _display_roster_rows([target])[0]),
        atlantis.client_data(f"{game_key} roster", _display_roster_rows(rows)),
    )
    if previous and previous != location:
        await _describe_roster_slot_moved(game_name, target, _MOVE_LEFT, previous)
    if previous != location:
        await _describe_roster_slot_moved(game_name, target, _MOVE_ENTERED, location)
    await _show_first_sightings(game_name, game_key, rows)
    await _notify_roster_slot_moved(game_name, game_key, target, location)
    return target


@public
async def roster_move(game_name: str, game_key: str, sid_or_slot: str, location: str) -> Dict[str, Any]:
    """Move a roster slot to an adjacent Location."""
    return await _roster_move(game_name, game_key, sid_or_slot, location, reason="move")


@public
async def roster_spawn(game_name: str, game_key: str, sid_or_slot: str, location: str) -> Dict[str, Any]:
    """Spawn a roster slot by moving it to a Location."""
    return await _roster_move(game_name, game_key, sid_or_slot, location, reason="spawn")


@public
async def roster_teleport(game_name: str, game_key: str, sid_or_slot: str, location: str) -> Dict[str, Any]:
    """Teleport a roster slot to a Location."""
    return await _roster_move(game_name, game_key, sid_or_slot, location, reason="teleport")


@public
async def roster_despawn(game_name: str, game_key: str, sid: str) -> Dict[str, Any]:
    """Remove a roster entry from its current Location."""
    rows = _load_game_roster(game_name, game_key)
    target = _find_roster_row(rows, sid)
    previous = target.get("location") or ""
    target["location"] = None
    target["spawned_at"] = None
    if previous:
        target["last_location"] = previous

    _write_game_roster(game_name, game_key, rows)
    await silently(
        atlantis.client_log(
            f"despawn: {target.get('displayName', sid)}"
            + (f" from {previous}" if previous else "")
        ),
        atlantis.client_data(f"{game_key} roster slot", _display_roster_rows([target])[0]),
        atlantis.client_data(f"{game_key} roster", _display_roster_rows(rows)),
    )
    if previous:
        await _describe_roster_slot_moved(game_name, target, _MOVE_LEFT, previous)
    await _notify_roster_slot_moved(game_name, game_key, target, None)
    return target


def _caller_slot(rows: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    session_key = atlantis.get_session_key()
    if not session_key:
        raise RuntimeError("No session key in this call context")
    return _caller_roster_row(rows, session_key, atlantis.get_caller())


async def roster_leave(game_name: str) -> None:
    """Walk the calling player out of this chat's world when their terminal leaves it.

    Runs from an app's @exit while the chat is still bound, so the exit lands in
    the transcript. Entering a chat doesn't set its game up, so a visit that never
    sent a message has no game or roster to leave.
    """
    game_key = _current_game_key()
    if not os.path.isdir(game_dir(game_name, game_key)):
        return
    if not _game_has_roster(game_name, game_key, _game_read(game_name, game_key)):
        return
    slot = _caller_slot(_load_game_roster(game_name, game_key))
    if slot is not None and slot.get("location"):
        await roster_despawn(game_name, game_key, slot["key"])


async def roster_return(game_name: str, game_key: str) -> None:
    """Put the calling player back where they left, if they walked out of this chat."""
    slot = _caller_slot(_load_game_roster(game_name, game_key))
    if slot is None or slot.get("location") or not slot.get("last_location"):
        return
    await _roster_move(game_name, game_key, slot["key"], slot["last_location"], reason="spawn")
