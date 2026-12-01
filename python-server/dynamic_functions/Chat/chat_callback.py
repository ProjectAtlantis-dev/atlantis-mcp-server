"""Game chat callback — main game tick. Fired on every transcript change."""

import atlantis
import copy
import logging
import os
import re
from typing import Any, Dict, List, Optional, Set


from .chat import (
    analyze_participants, fetch_transcript,
)
from .bot_tool import get_bot_tool_argument_overrides, get_bot_tools
from .common import _read_json, _write_json, silently
from .location import load_location
from .game import (
    GAME_STATE_RUNNING, _game_is_running, _game_read, _game_roster_scene,
    _game_set_state, game_find_current, game_require_current, require_membership,
)
from .roster import _load_game_roster, roster_alone_text, roster_join_bot, roster_return, roster_visible_event_ids
from .scene import scene_slot_default_location
from .turn import _game_knows_caller_name, _game_robot, _game_sees_terminal_commands, bot_turn

logger = logging.getLogger("dynamic_function")

_BUSY_KEY = "chat_busy"
_LAST_CHAT_KEY_PREFIX = "chat_last_seen:"
_CHAT_LOOP_COUNT_PREFIX = "chat_loop_count:"
_IDENTITY_KNOWLEDGE_FILENAME = "identity_knowledge.json"
_UNKNOWN_VISITOR_NAME = "a visitor"
_MAX_BOT_CHAIN = 4


@public
@preflight
async def preflight_callback(game_name: str):
    """Create the game, or finish a setup that stopped partway; chat never does."""
    game_key = await game_find_current(game_name)
    # Before the message lands, so a returning player is back in the room to say it
    await roster_return(game_name, game_key)





@public
@chat
async def chat_callback(game_name: str):
    """Game tick: attach this chat session to a game, then respond to transcript changes."""
    if not atlantis.get_session_key():
        raise RuntimeError("chat_callback requires caller_sid and game_uuid")

    request_id = atlantis.get_request_id() or "unknown"
    logger.info(
        "chat_callback start: request_id=%s session=%s caller=%s game_uuid=%s user_game_id=%s",
        request_id,
        atlantis.get_session_key(),
        atlantis.get_caller(),
        atlantis.get_game_uuid(),
        atlantis.get_user_game_id(),
    )
    if atlantis.session_shared.get(_BUSY_KEY):
        logger.info("chat_callback busy, skipping request_id=%s", request_id)
        return

    atlantis.session_shared.set(_BUSY_KEY, request_id)
    try:
        game_key = game_require_current(game_name)
        logger.info("chat_callback game resolved: %s/%s", game_name, game_key)
        sees_commands = _game_sees_terminal_commands(game_name)
        raw_transcript, transcript = await fetch_transcript(
            game_name, game_key, sees_terminal_commands=sees_commands
        )
        running = _game_is_running(game_name, game_key)
        if not running:
            speaker = analyze_participants(
                raw_transcript, sees_terminal_commands=sees_commands
            ).get("last_speaker")
            owner = _game_read(game_name, game_key).get("owner")
            if not owner or speaker != owner:
                raise PermissionError(
                    f"Game {game_key!r} is stopped; only its owner may restart it by chatting"
                )
        require_membership(game_name, game_key)
        if not running:
            # Resume without game_start's /clear, preserving the owner's message.
            await _game_set_state(game_name, game_key, GAME_STATE_RUNNING)
        await _handle_chat(
            game_name, game_key, raw_transcript, transcript,
            sees_terminal_commands=sees_commands,
        )
    finally:
        atlantis.session_shared.remove(_BUSY_KEY)


async def _handle_chat(
    game_name: str,
    game_key: str,
    raw_transcript: list,
    transcript: list,
    *,
    sees_terminal_commands: bool = True,
):
    logger.info("chat_callback handle_chat: game=%s", game_key)
    participants = analyze_participants(
        raw_transcript, sees_terminal_commands=sees_terminal_commands
    )
    speaker_sid = participants.get("last_speaker")
    logger.info(
        "chat_callback transcript: game=%s/%s raw=%s filtered=%s last_speaker=%r participants=%s",
        game_name,
        game_key,
        len(raw_transcript),
        len(transcript),
        speaker_sid,
        sorted((participants.get("participants") or {}).keys()),
    )
    if not speaker_sid:
        if not sees_terminal_commands:
            logger.info("chat_callback: no spoken chat speaker yet (ignoring non-chat terminal events)")
            return
        raise RuntimeError("No chat speaker found in transcript")

    signature = _last_chat_signature(
        raw_transcript, sees_terminal_commands=sees_terminal_commands
    )
    if signature:
        last_key = f"{_LAST_CHAT_KEY_PREFIX}{game_key}"
        if atlantis.session_shared.get(last_key) == signature:
            logger.info("chat_callback duplicate transcript trigger, skipping")
            return
        atlantis.session_shared.set(last_key, signature)

    roster = _load_game_roster(game_name, game_key)
    speaker = _find_roster_speaker(roster, speaker_sid)
    if not speaker:
        raise RuntimeError(
            f"Chat speaker {speaker_sid!r} is not in game {game_name}/{game_key} roster"
        )

    location = speaker.get("location")
    if not location:
        raise RuntimeError(f"Chat speaker {speaker_sid!r} has no current location yet")

    all_listeners = _all_listeners(roster, location)
    bot_listeners = _bot_listeners(roster, speaker)
    logger.info(
        "chat_callback listeners: game=%s/%s speaker=%s location=%s all_listeners=%s bot_listeners=%s",
        game_name,
        game_key,
        _display_name(speaker),
        location,
        [_display_name(row) for row in all_listeners],
        [_display_name(row) for row in bot_listeners],
    )
    if not all_listeners:
        await silently(atlantis.client_log(f"Room [{location}] is empty"))
        return
    await silently(atlantis.client_log(
        f"Room [{location}]: {', '.join(_display_name(row) for row in all_listeners)}"
    ))
    if len(all_listeners) == 1:
        if _is_ai(speaker) or not await _spawn_companion(game_name, game_key, location, roster):
            await atlantis.client_description(roster_alone_text(game_name, speaker, location), location=location, shell="chat")
            return
        roster = _load_game_roster(game_name, game_key)
        bot_listeners = _bot_listeners(roster, speaker)

    loop_count = _next_loop_count(game_key, speaker)
    if loop_count > _MAX_BOT_CHAIN:
        logger.debug("chat_callback bot chain limit reached, skipping")
        return

    if not bot_listeners:
        await silently(atlantis.client_log(f"No AI roster member in {location} available to respond"))
        return

    bot_record = _next_round_robin_bot(raw_transcript, location, roster, speaker)
    await silently(atlantis.client_log(
        f"Next roster speaker: {bot_record.get('displayName', bot_record.get('bot_sid', 'bot'))}"
    ))
    await _respond_as_bot(
        game_name=game_name, game_key=game_key,
        bot_record=bot_record,
        raw_transcript=raw_transcript,
        transcript=transcript,
        roster=roster,
    )


async def _spawn_companion(game_name: str, game_key: str, location: str, roster: List[Dict[str, Any]]) -> bool:
    """Join the first AI slot not yet in the world whose defaultLocation is `location`. False if none."""
    scene = _game_roster_scene(_game_read(game_name, game_key))
    if not scene:
        raise RuntimeError(f"Game {game_key!r} has no roster scene")
    slot = next(
        (
            row for row in roster
            if _is_ai(row) and row.get("bot_sid") and not row.get("location")
            and scene_slot_default_location(game_name, scene, row["key"]) == location
        ),
        None,
    )
    if not slot:
        return False
    bot = await atlantis.client_command("$Bot/bot_get", {"bot_sid": slot["bot_sid"]})
    await roster_join_bot(game_name, game_key, slot["key"], bot)
    return True


def _next_loop_count(game_key: str, speaker: Optional[Dict[str, Any]]) -> int:
    key = f"{_CHAT_LOOP_COUNT_PREFIX}{game_key}"
    if not speaker or not _is_ai(speaker):
        atlantis.session_shared.set(key, 0)
        return 0
    count = int(atlantis.session_shared.get(key) or 0) + 1
    atlantis.session_shared.set(key, count)
    return count


def _next_round_robin_bot(
    raw_transcript: List[Dict[str, Any]],
    location: str,
    roster: List[Dict[str, Any]],
    speaker: Dict[str, Any],
) -> Dict[str, Any]:
    """Pick the bot after the room's most recent bot speaker, in roster order, skipping the speaker."""
    room_bots = [
        row for row in _all_listeners(roster, location)
        if _is_ai(row) and row.get("bot_sid")
    ]
    room_sids = [row["bot_sid"] for row in room_bots]
    last_sid = _last_bot_speaker(raw_transcript, room_sids)
    start = room_sids.index(last_sid) + 1 if last_sid else 0
    for offset in range(len(room_bots)):
        candidate = room_bots[(start + offset) % len(room_bots)]
        if candidate.get("key") != speaker.get("key"):
            return candidate
    raise RuntimeError(f"No bot in {location!r} other than the speaker to respond")


def _last_bot_speaker(raw_transcript: List[Dict[str, Any]], bot_sids: List[str]) -> Optional[str]:
    for msg in reversed(raw_transcript):
        if msg.get("type") != "chat":
            continue
        if "thinking" in str(msg.get("who") or "").lower():
            continue
        sid = str(msg.get("sid") or "")
        if sid in bot_sids:
            return sid
    return None


def _last_chat_signature(
    raw_transcript: List[Dict[str, Any]],
    *,
    sees_terminal_commands: bool = True,
) -> str:
    """The latest input that calls this callback: a chat line, or (when the
    game sees terminal commands) an error the user raised by typing a command."""
    for msg in reversed(raw_transcript):
        if sees_terminal_commands and msg.get("type") == "error" and "typedCommandId" in msg:
            timestamp = str(msg.get("created_at") or msg.get("created_at_str") or "")
            return "|".join(["error", str(msg["id"]), timestamp])
        if msg.get("type") != "chat":
            continue
        sid = str(msg.get("sid") or "")
        if not sid or sid == "system":
            continue
        if "thinking" in str(msg.get("who") or "").lower():
            continue
        content = str(msg.get("content") or "")
        if not content.strip():
            continue
        timestamp = str(msg.get("created_at") or msg.get("created_at_str") or "")
        return "|".join([sid, timestamp, content[:200]])
    return ""


def _is_ai(row: Dict[str, Any]) -> bool:
    return row.get("ai") is True


def _display_name(row: Dict[str, Any]) -> str:
    return row.get("displayName") or row.get("bot_sid") or row.get("sid") or row.get("key") or "unknown"


def _all_listeners(roster: List[Dict[str, Any]], location: str) -> List[Dict[str, Any]]:
    return [
        row for row in roster
        if row.get("location") == location
    ]


def _bot_listeners(roster: List[Dict[str, Any]], speaker: Dict[str, Any]) -> List[Dict[str, Any]]:
    """AI roster members in the same current location as the speaker."""
    location = speaker.get("location")
    if not location:
        return []
    return [
        row for row in _all_listeners(roster, location)
        if _is_ai(row) and row.get("bot_sid") and row.get("key") != speaker.get("key")
    ]


def _find_roster_speaker(roster: List[Dict[str, Any]], speaker_sid: str) -> Optional[Dict[str, Any]]:
    for row in roster:
        if not _is_ai(row) and row.get("sid") == speaker_sid:
            return row
    for row in roster:
        if _is_ai(row) and row.get("bot_sid") == speaker_sid:
            return row
    return None


def _identity_knowledge_path(game_name: str, game_key: str) -> str:
    return os.path.join(require_membership(game_name, game_key), _IDENTITY_KNOWLEDGE_FILENAME)


def _load_identity_knowledge(game_name: str, game_key: str) -> Dict[str, Dict[str, str]]:
    raw = _read_json(_identity_knowledge_path(game_name, game_key), {}) or {}
    if not isinstance(raw, dict):
        raise ValueError(
            f"Game {game_key!r} {_IDENTITY_KNOWLEDGE_FILENAME} must be a JSON object"
        )

    knowledge: Dict[str, Dict[str, str]] = {}
    for raw_bot_sid, raw_names in raw.items():
        if not isinstance(raw_names, dict):
            raise ValueError(
                f"Identity knowledge for bot {raw_bot_sid!r} must be an object"
            )
        names: Dict[str, str] = {}
        for raw_human_sid, raw_name in raw_names.items():
            human_sid = str(raw_human_sid or "").strip()
            name = str(raw_name or "").strip()
            if human_sid and name:
                names[human_sid] = name
        knowledge[str(raw_bot_sid)] = names
    return knowledge


def _known_human_names(game_name: str, game_key: str, bot_sid: str) -> Dict[str, str]:
    known = dict(_load_identity_knowledge(game_name, game_key).get(bot_sid, {}))
    # In admin/onboarding zones (Demo, Setup) people play themselves under their
    # own username; in-world RP zones (KNOWS_CALLER_NAME = False, e.g. Cafe)
    # require bots to learn visitor names via remember_visitor.
    if _game_robot(game_name) is not None and _game_knows_caller_name(game_name):
        for row in _load_game_roster(game_name, game_key):
            if not _is_ai(row) and row.get("sid") and row.get("displayName"):
                known[str(row["sid"])] = str(row["displayName"])
    return known


def _mark_identity_known(
    game_name: str,
    game_key: str,
    *,
    bot_sid: str,
    human_sid: str,
    display_name: str,
) -> bool:
    bot_sid = str(bot_sid or "").strip()
    human_sid = str(human_sid or "").strip()
    display_name = str(display_name or "").strip()
    if not bot_sid or not human_sid or not display_name:
        return False

    knowledge = _load_identity_knowledge(game_name, game_key)
    known_by_bot = knowledge.setdefault(bot_sid, {})
    if known_by_bot.get(human_sid) == display_name:
        return False
    known_by_bot[human_sid] = display_name
    _write_json(_identity_knowledge_path(game_name, game_key), knowledge)
    logger.info(
        "Identity learned: game=%s/%s bot=%s human=%s name=%r",
        game_name,
        game_key,
        bot_sid,
        human_sid,
        display_name,
    )
    return True


def _replace_name(value: str, display_name: str) -> str:
    return re.sub(
        rf"(?<!\w){re.escape(display_name)}(?!\w)",
        _UNKNOWN_VISITOR_NAME,
        value,
        flags=re.IGNORECASE,
    )


def _scrub_value(value: Any, unknown_names: List[str]) -> Any:
    if isinstance(value, str):
        scrubbed = value
        for display_name in sorted(unknown_names, key=len, reverse=True):
            scrubbed = _replace_name(scrubbed, display_name)
        return scrubbed
    if isinstance(value, list):
        return [_scrub_value(item, unknown_names) for item in value]
    if isinstance(value, dict):
        return {
            key: _scrub_value(item, unknown_names)
            for key, item in value.items()
        }
    return value


def _transcript_for_bot(
    *,
    game_name: str,
    game_key: str,
    bot_sid: str,
    transcript: List[Dict[str, Any]],
    roster: List[Dict[str, Any]],
    visible_event_ids: Set[str],
) -> List[Dict[str, Any]]:
    """The transcript as this bot experienced it: only what happened in its
    room while it was there, with human names it hasn't learned scrubbed."""
    known_names = _known_human_names(game_name, game_key, bot_sid)
    prepared = [
        copy.deepcopy(message) for message in transcript
        if message["_event_id"] in visible_event_ids
    ]
    unknown_names_set: Set[str] = set()
    for row in roster:
        if _is_ai(row) or not row.get("sid"):
            continue
        sid_val = str(row.get("sid") or "").strip()
        disp_val = str(row.get("displayName") or "").strip()
        learned = known_names.get(sid_val)
        if disp_val and learned != disp_val:
            unknown_names_set.add(disp_val)
        # Never leak internal account handle in system/terminal lines unless the guest
        # actually introduced themselves by that handle.
        if sid_val and learned != sid_val:
            unknown_names_set.add(sid_val)
    unknown_names = sorted(unknown_names_set)
    human_sids = {
        str(row.get("sid") or "").strip()
        for row in roster
        if not _is_ai(row) and row.get("sid")
    }
    bot_names = {
        str(row.get("bot_sid") or "").strip(): _display_name(row)
        for row in roster
        if _is_ai(row) and row.get("bot_sid")
    }
    for message in prepared:
        del message["_event_id"]
        speaker_sid = str(message.pop("_speaker_sid", "") or "").strip()
        if speaker_sid in human_sids:
            known_name = known_names.get(speaker_sid)
            if known_name:
                message["name"] = known_name
            # Spoken chat stays verbatim so a human can introduce themselves
            # before remember_visitor runs, but terminal command/error system
            # wrappers must still have internal account handles scrubbed.
            content = message.get("content")
            first_text = (
                content[0].get("text", "")
                if isinstance(content, list) and content and isinstance(content[0], dict)
                else (content if isinstance(content, str) else "")
            )
            if first_text.startswith(("[the user typed in their terminal:", "[error in the user's terminal")):
                scrubbed = _scrub_value(message, unknown_names)
                message.clear()
                message.update(scrubbed)
            continue
        if speaker_sid in bot_names:
            message["name"] = bot_names[speaker_sid]
            message["role"] = "assistant" if speaker_sid == bot_sid else "user"
        scrubbed = _scrub_value(message, unknown_names)
        message.clear()
        message.update(scrubbed)
    return prepared


def _roster_names_for_bot(
    *,
    game_name: str,
    game_key: str,
    bot_sid: str,
    roster: List[Dict[str, Any]],
) -> Dict[str, str]:
    known_names = _known_human_names(game_name, game_key, bot_sid)
    names: Dict[str, str] = {}
    for row in roster:
        roster_bot_sid = str(row.get("bot_sid") or "").strip()
        if not roster_bot_sid:
            continue

        display_name = str(row.get("displayName") or "").strip()
        if _is_ai(row):
            # A bot that has not joined (off shift) is still named by its slot key.
            names[roster_bot_sid] = display_name or str(row["key"])
            continue

        human_sid = str(row.get("sid") or "").strip()
        known_name = known_names.get(human_sid) if human_sid else None
        names[roster_bot_sid] = known_name or _UNKNOWN_VISITOR_NAME
    return names


def has_unknown_visitor(game_name: str, game_key: str, bot_sid: str) -> bool:
    """Whether at least one human in the bot's current room is still unknown to it."""
    roster = _load_game_roster(game_name, game_key)
    bot_record = next(
        (row for row in roster if _is_ai(row) and str(row.get("bot_sid") or "") == bot_sid),
        None,
    )
    if not bot_record or not bot_record.get("location"):
        return False
    known_names = _known_human_names(game_name, game_key, bot_sid)
    return any(
        not _is_ai(row)
        and row.get("sid")
        and row.get("location") == bot_record.get("location")
        and str(row.get("sid")) not in known_names
        for row in roster
    )


@public
async def remember_visitor(name: str, game_name: str, game_key: str, bot_sid: str) -> Dict[str, str]:
    """Remember the name a visitor directly told the listening bot.

    `game_name`, `game_key` and `bot_sid` are trusted turn context bound by
    the bot turn; search discovery strips them from the schema the model sees.
    """
    name = str(name or "").strip()
    bot_sid = str(bot_sid or "").strip()
    if not name:
        raise ValueError("Visitor name is required")
    if not bot_sid:
        raise RuntimeError("No listening bot was supplied by the bot turn")

    roster = _load_game_roster(game_name, game_key)
    bot_record = next(
        (
            row for row in roster
            if _is_ai(row) and str(row.get("bot_sid") or "") == bot_sid
        ),
        None,
    )
    if not bot_record:
        raise ValueError(f"Bot {bot_sid!r} is not in game {game_key!r}")

    known_names = _known_human_names(game_name, game_key, bot_sid)
    visitors = [
        row for row in roster
        if not _is_ai(row)
        and row.get("sid")
        and row.get("location") == bot_record.get("location")
        and str(row.get("sid")) not in known_names
    ]
    if len(visitors) != 1:
        raise RuntimeError(
            f"Expected exactly one unknown visitor with {bot_sid!r}, found {len(visitors)}"
        )

    human_sid = str(visitors[0].get("sid") or "").strip()
    _mark_identity_known(
        game_name,
        game_key,
        bot_sid=bot_sid,
        human_sid=human_sid,
        display_name=name,
    )
    return {"visitor": name, "status": "remembered"}


@public
async def bot_locate(name: str, game_name: str, game_key: str, bot_sid: str) -> Dict[str, str]:
    """Find where someone you know by name is right now: here with you, elsewhere, or off shift."""
    # game_name, game_key and bot_sid are trusted turn context bound by the bot turn; search
    # discovery strips them from the schema the model sees.
    name = str(name or "").strip()
    bot_sid = str(bot_sid or "").strip()
    if not name:
        raise ValueError("Name is required")
    if not bot_sid:
        raise RuntimeError("No asking bot was supplied by the bot turn")

    roster = _load_game_roster(game_name, game_key)
    asker = next(
        (row for row in roster if _is_ai(row) and str(row.get("bot_sid") or "") == bot_sid),
        None,
    )
    if not asker:
        raise ValueError(f"Bot {bot_sid!r} is not in game {game_key!r}")

    names = _roster_names_for_bot(game_name=game_name, game_key=game_key, bot_sid=bot_sid, roster=roster)
    matches = [
        row for row in roster
        if row is not asker
        and names.get(str(row.get("bot_sid") or "")) != _UNKNOWN_VISITOR_NAME
        and names.get(str(row.get("bot_sid") or ""), "").lower() == name.lower()
    ]
    if not matches:
        return {"name": name, "status": "unknown", "detail": f"Nobody you know as {name} works or stays here"}
    if len(matches) > 1:
        raise RuntimeError(f"Name {name!r} matches {len(matches)} roster slots in game {game_key!r}")

    target = matches[0]
    location = target.get("location")
    if not location:
        return {"name": name, "status": "off shift"}
    if location == asker.get("location"):
        return {"name": name, "status": "here"}
    place = load_location(game_name, location).get("displayName") or location
    return {"name": name, "status": "elsewhere", "location": place}


async def greet_entrant(game_key: str, entrant_sid: str, location: str):
    """Fire an in-character greeting from a bot already at `location` toward a newcomer."""
    raise NotImplementedError("greet_entrant: slot system removed — needs reimplementation")


async def _respond_as_bot(
    *,
    game_name: str,
    game_key: str,
    bot_record: dict,
    raw_transcript: list,
    transcript: list,
    roster: list,
):
    bot_sid = bot_record.get("bot_sid")
    if not bot_sid:
        raise ValueError(f"Roster row {bot_record.get('key')!r} has no bot_sid")

    bot_transcript = _transcript_for_bot(
        game_name=game_name, game_key=game_key,
        bot_sid=bot_sid,
        transcript=transcript,
        roster=roster,
        visible_event_ids=roster_visible_event_ids(game_name, roster, raw_transcript, bot_record["key"]),
    )
    roster_names = _roster_names_for_bot(
        game_name=game_name, game_key=game_key,
        bot_sid=bot_sid,
        roster=roster,
    )
    await silently(atlantis.client_log(
        "respond_as_bot start: "
        f"game={game_key!r} slot={bot_record.get('key')!r} "
        f"bot_sid={bot_sid!r} display={bot_record.get('displayName')!r} "
        f"transcript={len(bot_transcript)}"
    ))
    logger.info(
        "Dispatching bot turn: game=%s/%s slot=%s bot_sid=%s display=%s transcript=%s roster_names=%s",
        game_name,
        game_key,
        bot_record.get("key"),
        bot_sid,
        bot_record.get("displayName"),
        len(bot_transcript),
        roster_names,
    )
    try:
        result = await bot_turn(
            bot_sid=bot_sid,
            game_name=game_name, game_key=game_key,
            transcript=bot_transcript,
            roster_names=roster_names,
            tools=get_bot_tools(game_name, game_key, bot_sid),
            tool_argument_overrides=get_bot_tool_argument_overrides(game_name, game_key, bot_sid),
        )
    except Exception as e:
        logger.exception("respond_as_bot failed")
        await atlantis.client_log(f"respond_as_bot failed: {type(e).__name__}: {e}")
        raise

    await silently(atlantis.client_log(
        f"respond_as_bot done: bot_sid={bot_sid!r} chars={len(result or '')}"
    ))
    return result
