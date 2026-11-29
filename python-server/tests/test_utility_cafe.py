"""Tests for the generic Utility AI engine (Chat/utility.py) and Audrey's Cafe workflow."""

import builtins
import importlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Dynamic function modules expect these decorators in builtins.
with patch.object(builtins, "public", lambda f: f, create=True), \
     patch.object(builtins, "visible", lambda f: f, create=True), \
     patch.object(builtins, "index", lambda f: f, create=True), \
     patch.object(builtins, "enter", lambda f: f, create=True), \
     patch.object(builtins, "exit", lambda f: f, create=True), \
     patch.object(builtins, "text", lambda _fmt: (lambda f: f), create=True):
    utility = importlib.import_module("dynamic_functions.Chat.utility")
    roster_mod = importlib.import_module("dynamic_functions.Chat.roster")
    cafe_state = importlib.import_module("dynamic_functions.Atlantis.Cafe.cafe_state")
    cafe_robot = importlib.import_module("dynamic_functions.Atlantis.Cafe.Robot.main")


class UtilityEngineTests(unittest.IsolatedAsyncioTestCase):
    async def test_inertia_prevents_borderline_flip(self):
        tree = utility.UtilitySelector(
            name="root",
            title="Root",
            description="Test selector",
            inertia=0.15,
            children=(
                utility.Behavior(
                    name="alpha",
                    title="Alpha",
                    description="First",
                    considerations=(utility.Score("s", "score", lambda ctx: ctx["alpha"]),),
                    status=lambda _ctx: ["alpha"],
                ),
                utility.Behavior(
                    name="beta",
                    title="Beta",
                    description="Second",
                    considerations=(utility.Score("s", "score", lambda ctx: ctx["beta"]),),
                    status=lambda _ctx: ["beta"],
                ),
            ),
        )
        # Beta is slightly higher (0.60 vs 0.50), but alpha has +0.15 inertia -> 0.65 > 0.60
        decision = await utility.evaluate_tree(
            tree,
            {"alpha": 0.50, "beta": 0.60},
            active_path=("alpha",),
        )
        self.assertEqual(decision.leaf_name, "alpha")
        self.assertEqual(decision.evaluations["alpha"].inertia_bonus, 0.15)
        self.assertEqual(decision.evaluations["alpha"].final_score, 0.65)

        # Beta pulls clearly ahead (0.70 > 0.65) -> flips cleanly
        decision2 = await utility.evaluate_tree(
            tree,
            {"alpha": 0.50, "beta": 0.70},
            active_path=("alpha",),
        )
        self.assertEqual(decision2.leaf_name, "beta")

    async def test_jev_batched_and_skipped_for_gated_children(self):
        calls = []

        async def fake_jev(state, questions):
            calls.append((state, sorted(questions)))
            return {qid: {"noul": 0.8 if qid.startswith("b") else 0.2} for qid in questions}

        tree = utility.UtilitySelector(
            name="root",
            title="Root",
            description="Jev batching test",
            inertia=0.0,
            children=(
                utility.Behavior(
                    name="gated_out",
                    title="Gated",
                    description="Should not call Jev",
                    gates=(utility.Gate("enabled", "must be enabled", lambda ctx: False),),
                    considerations=(utility.Jev("q", "inst", "t", "f"),),
                    status=lambda _ctx: [],
                ),
                utility.Behavior(
                    name="a",
                    title="A",
                    description="Option A",
                    considerations=(utility.Jev("q", "inst a", "t", "f"),),
                    status=lambda _ctx: ["A"],
                ),
                utility.Behavior(
                    name="b",
                    title="B",
                    description="Option B",
                    considerations=(utility.Jev("q", "inst b", "t", "f"),),
                    status=lambda _ctx: ["B"],
                ),
            ),
        )
        decision = await utility.evaluate_tree(
            tree,
            {},
            jev_state={"user_message": "hi"},
            jev_runner=fake_jev,
        )
        self.assertEqual(decision.leaf_name, "b")
        # Single batched call, excluding gated_out
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1], ["a.q", "b.q"])

    def test_validation_rejects_duplicate_names_and_empty_behaviors(self):
        with self.assertRaises(ValueError):
            utility.Behavior(name="bad", title="Bad", description="", status=lambda _: [])
        b1 = utility.Behavior(
            name="dup",
            title="Dup1",
            description="",
            considerations=(utility.Score("s", "s", lambda _: 0.5),),
            status=lambda _: [],
        )
        b2 = utility.Behavior(
            name="dup",
            title="Dup2",
            description="",
            considerations=(utility.Score("s", "s", lambda _: 0.5),),
            status=lambda _: [],
        )
        with self.assertRaises(ValueError):
            utility.UtilitySelector(name="root", title="Root", description="", children=(b1, b2))


class AudreyCafeWorkflowTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.state_path = Path(self.tmp.name) / "cafe_state.json"
        self.store_path = Path(self.tmp.name) / "behavior_state.json"
        cafe_state.reset_state(path=self.state_path)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    async def test_non_customer_mode_paints_unless_chores_exist(self):
        # Empty + clean -> paint in the back
        decision, ctx, _ = await cafe_robot.evaluate_cafe(
            state_path=self.state_path,
            store_path=self.store_path,
            run_jev=False,
        )
        self.assertEqual(decision.path, ("non_customer_mode", "paint"))
        self.assertIn("painting", "\n".join(decision.status(ctx)).lower())

        # Add a cleaning chore -> flips to chores (0.80 > 0.50 + 0.10 inertia)
        cafe_state.add_chore("wipe counters", path=self.state_path)
        decision, ctx, _ = await cafe_robot.evaluate_cafe(
            state_path=self.state_path,
            store_path=self.store_path,
            run_jev=False,
        )
        self.assertEqual(decision.path, ("non_customer_mode", "chores"))
        self.assertIn("wipe counters", "\n".join(decision.status(ctx)))

        # Finish chore -> flips right back to paint
        cafe_state.finish_chore(path=self.state_path)
        decision, _, _ = await cafe_robot.evaluate_cafe(
            state_path=self.state_path,
            store_path=self.store_path,
            run_jev=False,
        )
        self.assertEqual(decision.path, ("non_customer_mode", "paint"))

    async def test_full_customer_coffee_register_to_chores_to_paint_cycle(self):
        # 1. Start empty -> painting in the back
        d0, _, _ = await cafe_robot.evaluate_cafe(
            state_path=self.state_path,
            store_path=self.store_path,
            run_jev=False,
        )
        self.assertEqual(d0.leaf_name, "paint")

        # 2. Customer walks in and orders a flat white -> Jev picks take_order
        cafe_state.set_customer_present(True, "rein", path=self.state_path)
        transcript = [{"id": 10, "type": "chat", "sid": "rein", "content": "Flat white please"}]

        async def jev_order(_state, questions):
            scores = {
                "take_order.wants_to_order": {"noul": 0.94},
                "chat.general_chat": {"noul": 0.12},
                "register.wants_to_pay": {"noul": 0.08},
            }
            return {qid: scores[qid] for qid in questions}

        d1, ctx1, _ = await cafe_robot.evaluate_cafe(
            state_path=self.state_path,
            store_path=self.store_path,
            transcript=transcript,
            username="rein",
            jev_runner=jev_order,
        )
        self.assertEqual(d1.path, ("customer_mode", "take_order"))
        # Audrey knows she was just painting in the back!
        self.assertIn("painting in the back", "\n".join(d1.status(ctx1)).lower())

        # 3. Audrey calls take_order -> next round of SAME message flips to make_coffee!
        cafe_state.add_to_order("latte", path=self.state_path)
        d2, ctx2, _ = await cafe_robot.evaluate_cafe(
            state_path=self.state_path,
            store_path=self.store_path,
            transcript=transcript,
            username="rein",
            jev_runner=jev_order,
        )
        self.assertEqual(d2.path, ("customer_mode", "make_coffee"))
        self.assertIn("make_coffee", "\n".join(d2.status(ctx2)))

        # 4. Audrey calls make_coffee -> order ready & unpaid -> flips to register (Force 0.95)
        brew = cafe_state.brew_active_order(path=self.state_path)
        self.assertFalse(brew["completed"])
        d3, ctx3, _ = await cafe_robot.evaluate_cafe(
            state_path=self.state_path,
            store_path=self.store_path,
            transcript=transcript,
            username="rein",
            jev_runner=jev_order,
        )
        self.assertEqual(d3.path, ("customer_mode", "register"))
        self.assertIn("ask card or cash", "\n".join(d3.status(ctx3)))

        # 5. Customer pays at register -> order completes, till updated, chore left behind
        sale = cafe_state.ring_up_active_order("card", path=self.state_path)
        self.assertTrue(sale["completed"])
        self.assertEqual(sale["till"], 42.0)

        # 6. Customer leaves -> flips to non_customer_mode -> chores (espresso counter!)
        cafe_state.set_customer_present(False, path=self.state_path)
        d4, _, _ = await cafe_robot.evaluate_cafe(
            state_path=self.state_path,
            store_path=self.store_path,
            run_jev=False,
        )
        self.assertEqual(d4.path, ("non_customer_mode", "chores"))

        # 7. Audrey cleans up -> back to painting in the back!
        cafe_state.finish_chore(path=self.state_path)
        d5, _, _ = await cafe_robot.evaluate_cafe(
            state_path=self.state_path,
            store_path=self.store_path,
            run_jev=False,
        )
        self.assertEqual(d5.path, ("non_customer_mode", "paint"))

    async def test_pay_first_then_brew_also_works(self):
        cafe_state.set_customer_present(True, "rein", path=self.state_path)
        cafe_state.add_to_order("espresso", customer="rein", path=self.state_path)
        transcript = [{"id": 20, "type": "chat", "sid": "rein", "content": "Here is my card, ring me up first"}]

        async def jev_pay(_state, questions):
            scores = {
                "register.wants_to_pay": {"noul": 0.96},
                "chat.general_chat": {"noul": 0.10},
            }
            return {qid: scores[qid] for qid in questions}

        d1, _, _ = await cafe_robot.evaluate_cafe(
            state_path=self.state_path,
            store_path=self.store_path,
            transcript=transcript,
            username="rein",
            jev_runner=jev_pay,
        )
        self.assertEqual(d1.path, ("customer_mode", "register"))

        # Paid before brewed -> order stays open, paid=True -> make_coffee forces 1.0!
        sale = cafe_state.ring_up_active_order("card", path=self.state_path)
        self.assertFalse(sale["completed"])
        d2, _, _ = await cafe_robot.evaluate_cafe(
            state_path=self.state_path,
            store_path=self.store_path,
            transcript=transcript,
            username="rein",
            jev_runner=jev_pay,
        )
        self.assertEqual(d2.path, ("customer_mode", "make_coffee"))
        self.assertEqual(d2.evaluations["make_coffee"].forced_by, "paid_order_waiting")

        # Now brew -> completes order
        brew = cafe_state.brew_active_order(path=self.state_path)
        self.assertTrue(brew["completed"])

    async def test_render_markdown_includes_tree_and_live_scores(self):
        cafe_state.add_chore("mop floor", path=self.state_path)
        decision, ctx, saved = await cafe_robot.evaluate_cafe(
            state_path=self.state_path,
            store_path=self.store_path,
            run_jev=False,
        )
        md = utility.render_markdown(
            cafe_robot.AUDREY_TREE,
            decision=decision,
            state_summary=cafe_robot._state_summary(ctx.state),
            previous_leaf=saved.get("previous_leaf"),
        )
        self.assertIn("```text", md)
        self.assertIn("├── chores", md)
        self.assertIn("0.80 ACTIVE", md)
        self.assertIn("**ACTIVE**", md)
        self.assertIn("mop floor", md)

        md_mermaid = utility.render_markdown(
            cafe_robot.AUDREY_TREE,
            decision=decision,
            diagram="mermaid",
        )
        self.assertIn("```mermaid", md_mermaid)
        self.assertIn("non_customer_mode --> chores", md_mermaid)

    def test_arrival_description_and_zone_describe_visibility(self):
        state = cafe_state.load_state(self.state_path)
        # Before meeting, visitor sees "The barista", never "Audrey"
        unmet = cafe_robot._arrival_description(state, "paint", knows_barista_name=False)
        self.assertIn("The barista is in the back room painting", unmet)
        self.assertNotIn("Audrey", unmet)

        met = cafe_robot._arrival_description(state, "paint", knows_barista_name=True)
        self.assertIn("Audrey is in the back room painting", met)

        cafe_state.add_chore("wipe counter", path=self.state_path)
        state = cafe_state.load_state(self.state_path)
        self.assertIn("wipe counter", cafe_robot._arrival_description(state, "chores"))

        roster = [
            {"key": "Owner", "ai": False, "sid": "brickhouse", "displayName": "brickhouse", "location": "Cafe"},
            {"key": "Audrey", "ai": True, "bot_sid": "audrey", "displayName": "Audrey", "location": "Cafe"},
        ]
        raw = [
            {"id": 1, "type": "description", "who": "<span>zone_describe</span>", "content": "The barista is in the back room painting 'winter fjord at dusk'."},
            {"id": 2, "type": "description", "who": "<span>_describe_roster_slot_moved</span>", "content": "brickhouse entered Cafe."},
            {"id": 3, "type": "description", "who": "<span>_describe_roster_slot_moved</span>", "content": "Audrey entered Cafe."},
        ]
        vis = roster_mod.roster_visible_event_ids("Cafe", roster, raw, "Audrey")
        self.assertEqual(vis, {"1", "3"})

        bad = [{"id": 9, "type": "description", "who": "<span>_describe_roster_slot_moved</span>", "content": "bogus movement line."}]
        with self.assertRaisesRegex(ValueError, "Unrecognized description"):
            roster_mod.roster_visible_event_ids("Cafe", roster, bad, "Audrey")

    def test_wednesday_special_and_greenland_menu(self):
        cafe_state.set_customer_present(True, path=self.state_path)
        cafe_state.set_day_override("Tuesday", path=self.state_path)
        state = cafe_state.load_state(self.state_path)
        self.assertNotIn("onsdagssnegl", cafe_state.available_menu(state))
        self.assertNotIn("flat_white", cafe_state.available_menu(state))
        self.assertIn("snegl", cafe_state.available_menu(state))
        self.assertIn("spandauer", cafe_state.available_menu(state))
        with self.assertRaisesRegex(ValueError, "only available on Wednesdays"):
            cafe_state.add_to_order("onsdagssnegl", path=self.state_path)

        cafe_state.set_day_override("Wednesday", path=self.state_path)
        state = cafe_state.load_state(self.state_path)
        self.assertIn("onsdagssnegl", cafe_state.available_menu(state))
        updated = cafe_state.add_to_order("onsdagssnegl", path=self.state_path)
        self.assertEqual(updated["order"]["total"], 45.0)
        self.assertEqual(cafe_state.format_dkk(updated["order"]["total"]), "45 DKK")

    async def test_hard_validations_and_behavior_scoped_tools(self):
        # Cannot order with no customer present
        with self.assertRaisesRegex(ValueError, "no customer is present"):
            cafe_state.add_to_order("espresso", path=self.state_path)

        # Cannot paint while chores exist
        cafe_state.add_chore("wipe counter", path=self.state_path)
        with self.assertRaisesRegex(ValueError, "Finish pending chores"):
            cafe_state.record_painting(path=self.state_path)

        # Cannot do chores or paint while customer is present
        cafe_state.set_customer_present(True, path=self.state_path)
        with self.assertRaisesRegex(ValueError, "customer is waiting"):
            cafe_state.finish_chore(path=self.state_path)
        with self.assertRaisesRegex(ValueError, "customer is in the Cafe"):
            cafe_state.record_painting(path=self.state_path)

        # Cannot add milk to a pastry
        with self.assertRaisesRegex(ValueError, "does not take milk"):
            cafe_state.add_to_order("spandauer", milk="oat", path=self.state_path)

        # Chat behavior gets ZERO Cafe action tools (cannot phantom-order on "Tak!")
        async def jev_chat(_state, questions):
            return {qid: {"noul": 0.95 if "chat" in qid else 0.05} for qid in questions}

        d_chat, _, saved_chat = await cafe_robot.evaluate_cafe(
            state_path=self.state_path,
            store_path=self.store_path,
            transcript=[{"id": 50, "type": "chat", "sid": "rein", "content": "Tak!"}],
            username="rein",
            jev_runner=jev_chat,
        )
        self.assertEqual(d_chat.leaf_name, "chat")
        self.assertEqual(saved_chat["allowed_tools"], [])

        # Ready unpaid order WITHOUT payment confirmation -> register active, ring_register LOCKED
        async def jev_order_not_chat(_state, questions):
            return {qid: {"noul": 0.05 if "chat" in qid else 0.90} for qid in questions}

        cafe_state.add_to_order("espresso", path=self.state_path)
        cafe_state.brew_active_order(path=self.state_path)
        d_reg_wait, ctx_wait, saved_wait = await cafe_robot.evaluate_cafe(
            state_path=self.state_path,
            store_path=self.store_path,
            transcript=[{"id": 51, "type": "chat", "sid": "rein", "content": "An espresso please"}],
            username="rein",
            jev_runner=jev_order_not_chat,
        )
        self.assertEqual(d_reg_wait.leaf_name, "register")
        self.assertFalse(ctx_wait.payment_confirmed)
        self.assertEqual(saved_wait["allowed_tools"], [])

        # Customer says "Card please" -> ring_register UNLOCKED
        d_reg_pay, ctx_pay, saved_pay = await cafe_robot.evaluate_cafe(
            state_path=self.state_path,
            store_path=self.store_path,
            transcript=[{"id": 52, "type": "chat", "sid": "rein", "content": "Card please"}],
            username="rein",
            jev_runner=jev_order_not_chat,
        )
        self.assertEqual(d_reg_pay.leaf_name, "register")
        self.assertTrue(ctx_pay.payment_confirmed)
        self.assertEqual(saved_pay["allowed_tools"], ["ring_register"])

    def test_cafe_scrubs_internal_handle_until_remember_visitor(self):
        with patch.object(builtins, "public", lambda f: f, create=True), \
             patch.object(builtins, "visible", lambda f: f, create=True), \
             patch.object(builtins, "preflight", lambda f: f, create=True), \
             patch.object(builtins, "chat", lambda f: f, create=True):
            cb = importlib.import_module("dynamic_functions.Chat.chat_callback")
            turn_mod = importlib.import_module("dynamic_functions.Chat.turn")

        self.assertFalse(turn_mod._game_knows_caller_name("Cafe"))
        self.assertTrue(turn_mod._game_knows_caller_name("Demo"))

        roster = [
            {"key": "Owner", "ai": False, "sid": "brickhouse", "displayName": "brickhouse", "location": "Cafe"},
            {"key": "Audrey", "ai": True, "bot_sid": "audrey", "displayName": "Audrey", "location": "Cafe"},
        ]
        transcript = [
            {"role": "user", "content": [{"type": "text", "text": "[the user typed in their terminal: /cd /brickhouse/terrain/Atlantis/Cafe]"}], "_speaker_sid": "brickhouse", "_event_id": "1"},
            {"role": "user", "content": [{"type": "text", "text": "[scene: brickhouse entered Cafe.]"}], "_event_id": "2"},
            {"role": "user", "content": [{"type": "text", "text": "Hi, I'm Rein. Got any snegl?"}], "_speaker_sid": "brickhouse", "_event_id": "3"},
        ]
        with patch.object(cb, "_load_identity_knowledge", return_value={}):
            for_bot = cb._transcript_for_bot(
                game_name="Cafe",
                game_key="test-key",
                bot_sid="audrey",
                transcript=transcript,
                roster=roster,
                visible_event_ids={"1", "2", "3"},
            )
        serialized = str(for_bot)
        self.assertNotIn("brickhouse", serialized)
        self.assertIn("Hi, I'm Rein", serialized)

        # has_unknown_visitor gates remember_visitor out once the visitor is learned
        with patch.object(cb, "_load_game_roster", return_value=roster), \
             patch.object(cb, "_load_identity_knowledge", return_value={}):
            self.assertTrue(cb.has_unknown_visitor("Cafe", "test-key", "audrey"))
        with patch.object(cb, "_load_game_roster", return_value=roster), \
             patch.object(cb, "_load_identity_knowledge", return_value={"audrey": {"brickhouse": "Rein"}}):
            self.assertFalse(cb.has_unknown_visitor("Cafe", "test-key", "audrey"))


if __name__ == "__main__":
    unittest.main()
