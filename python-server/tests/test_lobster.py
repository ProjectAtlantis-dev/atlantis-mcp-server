"""Unit tests for Lobster MCP local tool dispatch (including new_game)."""

import unittest
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock

import lobster

if TYPE_CHECKING:
    from server import DynamicAdditionServer


def _fake_server(**attrs: Any) -> "DynamicAdditionServer":
    """Duck-typed stand-in exposing only what the lobster handlers touch."""
    return cast("DynamicAdditionServer", SimpleNamespace(**attrs))


class LobsterNewGameTests(unittest.IsolatedAsyncioTestCase):
    def test_default_lobster_tools_include_new_game(self):
        tools = {t.name: t for t in lobster.get_default_lobster_tools()}
        self.assertTrue({"readme", "command", "chat", "new_game"}.issubset(tools.keys()))
        new_game_tool = tools["new_game"]
        self.assertEqual(new_game_tool.inputSchema["type"], "object")
        self.assertIn("sid", new_game_tool.inputSchema["properties"])
        self.assertNotIn("required", new_game_tool.inputSchema)

    async def test_new_game_updates_cloud_state_and_fetches_new_shell_transcript(self):
        cloud_client = SimpleNamespace(
            lobster_shell_path=None,
            lobster_routing_key=None,
            lobster_game_uuid=None,
        )
        calls = []

        async def fake_send(**kwargs):
            calls.append(kwargs)
            if kwargs.get("message_type") == "new_game":
                return {
                    "gameId": 42,
                    "game_uuid": "uuid-42",
                    "sid": "brickhouse",
                    "shellPath": "1",
                    "priorGameId": 6,
                }
            if kwargs.get("command", "").startswith("/transcript delta "):
                return [{"type": "text", "content": "startup complete"}]
            return {"ok": True}

        server = _fake_server(
            cloud_client=cloud_client,
            send_awaitable_client_command=AsyncMock(side_effect=fake_send),
        )

        resp = await lobster.handle_local_lobster_tool_call(
            server,
            tool_name="new_game",
            params={"arguments": {"sid": "  brickhouse  "}},
            request_id=7,
            cloud_client_id="cloud_1",
            lobster_request_id="lob-req-1",
            caller_sid="brickhouse",
            terminal_shell_path=None,
        )

        self.assertEqual(calls[0]["message_type"], "new_game")
        self.assertEqual(calls[0]["command"], "new_game")
        self.assertEqual(calls[0]["command_data"], {"sid": "brickhouse"})
        self.assertTrue(calls[0]["local_lobster_call"])

        self.assertEqual(cloud_client.lobster_shell_path, "1")
        self.assertEqual(cloud_client.lobster_routing_key, 42)
        self.assertEqual(cloud_client.lobster_game_uuid, "uuid-42")

        transcript_commands = [c["command"] for c in calls[1:]]
        self.assertEqual(transcript_commands, ["/silent on", '/transcript delta "1"', "/silent off"])

        sc = resp["result"]["structuredContent"]
        self.assertEqual(sc["returnValue"]["gameId"], 42)
        self.assertEqual(sc["returnValue"]["game_uuid"], "uuid-42")
        self.assertEqual(sc["returnValue"]["shellPath"], "1")
        self.assertEqual(sc["transcript"], [{"type": "text", "content": "startup complete"}])

    async def test_new_game_rejects_blank_sid(self):
        send = AsyncMock()
        server = _fake_server(
            cloud_client=None,
            send_awaitable_client_command=send,
        )
        with self.assertRaisesRegex(ValueError, "sid"):
            await lobster.handle_local_lobster_tool_call(
                server,
                tool_name="new_game",
                params={"arguments": {"sid": "   "}},
                request_id=8,
                cloud_client_id="cloud_1",
                lobster_request_id="lob-req-1",
                caller_sid="brickhouse",
                terminal_shell_path="1",
            )
        send.assert_not_called()

    async def test_new_game_raises_on_malformed_cloud_response(self):
        server = _fake_server(
            cloud_client=SimpleNamespace(
                lobster_shell_path="9",
                lobster_routing_key=6,
                lobster_game_uuid="old-uuid",
            ),
            send_awaitable_client_command=AsyncMock(return_value={"gameId": 42}),
        )
        with self.assertRaisesRegex(ValueError, "Unexpected new_game response"):
            await lobster.handle_local_lobster_tool_call(
                server,
                tool_name="new_game",
                params={"arguments": {}},
                request_id=9,
                cloud_client_id="cloud_1",
                lobster_request_id="lob-req-1",
                caller_sid="brickhouse",
                terminal_shell_path="9",
            )
