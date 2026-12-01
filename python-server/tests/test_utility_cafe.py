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
        self.memory_path = Path(self.tmp.name) / "visitor_memory.json"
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
                "custom_order.wants_custom_order": {"noul": 0.05},
                "chat.general_chat": {"noul": 0.12},
                "register.wants_to_pay": {"noul": 0.08},
                "ask_to_leave.guest_being_weird": {"noul": 0.02},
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

        # 4. Audrey pulls required ingredients (beans from supply, whole milk from fridge) then calls make_coffee
        cafe_state.pull_ingredient("supply", "coffee_beans", 1, path=self.state_path)
        cafe_state.pull_ingredient("fridge", "whole_milk", 1, path=self.state_path)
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
                "ask_to_leave.guest_being_weird": {"noul": 0.02},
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

        # Now pull beans and brew -> completes order
        cafe_state.pull_ingredient("supply", "coffee_beans", 1, path=self.state_path)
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
        self.assertIn("flat_white", cafe_state.available_menu(state))
        self.assertIn("cappuccino", cafe_state.available_menu(state))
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

        # Cannot add milk to a pastry, reject unstocked milk, while espresso drinks CAN take whole/oat milk + custom notes
        with self.assertRaisesRegex(ValueError, "does not take milk"):
            cafe_state.add_to_order("spandauer", milk="oat", path=self.state_path)
        with self.assertRaisesRegex(ValueError, "Unsupported milk"):
            cafe_state.add_to_order("latte", milk="almond", path=self.state_path)
        cortado_state = cafe_state.add_to_order("espresso", milk="havremælk", notes="cortado", path=self.state_path)
        self.assertEqual(cortado_state["order"]["items"][0]["milk"], "oat")
        self.assertEqual(cortado_state["order"]["items"][0]["notes"], "cortado")
        cafe_state.reset_state(path=self.state_path)
        cafe_state.set_customer_present(True, path=self.state_path)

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
            return {qid: {"noul": 0.90 if "take_order" in qid or "register" in qid else 0.05} for qid in questions}

        cafe_state.add_to_order("espresso", path=self.state_path)
        cafe_state.pull_ingredient("supply", "coffee_beans", 1, path=self.state_path)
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

    async def test_workflow_transition_logging(self):
        # 1. Initial evaluation (non_customer_mode/paint) -> INIT
        d1, _, _ = await cafe_robot.evaluate_cafe(
            state_path=self.state_path,
            store_path=self.store_path,
            run_jev=False,
        )
        switched, line_init = utility.format_decision_log(
            "audrey", d1, previous_path=(), allowed_tools=["paint_in_back", "get_cafe_state"], reason="on_enter"
        )
        self.assertFalse(switched)
        self.assertIn("workflow INIT [audrey] (on_enter): non_customer_mode/paint", line_init)
        self.assertIn("paint=0.50", line_init)
        self.assertIn("tools: paint_in_back, get_cafe_state", line_init)

        # 2. Customer arrives and asks for coffee -> SWITCH
        cafe_state.set_customer_present(True, path=self.state_path)

        async def jev_order(_state, questions):
            return {qid: {"noul": 0.90 if "take_order" in qid else 0.10} for qid in questions}

        d2, _, _ = await cafe_robot.evaluate_cafe(
            state_path=self.state_path,
            store_path=self.store_path,
            transcript=[{"id": 60, "type": "chat", "sid": "rein", "content": "One filter coffee please"}],
            username="rein",
            jev_runner=jev_order,
        )
        switched2, line_switch = utility.format_decision_log(
            "audrey", d2, previous_path=d1.path, allowed_tools=["get_menu", "take_order"], reason="get_status"
        )
        self.assertTrue(switched2)
        self.assertIn("workflow SWITCH [audrey] (get_status): non_customer_mode/paint -> customer_mode/take_order", line_switch)
        self.assertIn("take_order=0.90", line_switch)
        self.assertIn("tools: get_menu, take_order", line_switch)

        # 3. Same path -> STAY with inertia marker
        d3, _, _ = await cafe_robot.evaluate_cafe(
            state_path=self.state_path,
            store_path=self.store_path,
            transcript=[{"id": 60, "type": "chat", "sid": "rein", "content": "One filter coffee please"}],
            username="rein",
            jev_runner=jev_order,
        )
        switched3, line_stay = utility.format_decision_log(
            "audrey", d3, previous_path=d2.path, allowed_tools=["get_menu", "take_order"], reason="get_status"
        )
        self.assertFalse(switched3)
        self.assertIn("workflow STAY [audrey] (get_status): customer_mode/take_order", line_stay)
        self.assertIn("+0.15i", line_stay)

    async def test_card_reveals_first_name_only_and_cash_stays_anonymous(self):
        cafe_state.set_customer_present(True, path=self.state_path)

        # Card payment extracts first name only from full display name
        cafe_state.add_to_order("espresso", path=self.state_path)
        cafe_state.pull_ingredient("supply", "coffee_beans", 1, path=self.state_path)
        cafe_state.brew_active_order(path=self.state_path)
        card_res = cafe_state.ring_up_active_order(
            payment_method="card",
            cardholder_first_name="Rein Smith",
            path=self.state_path,
        )
        self.assertEqual(card_res["receipt"]["cardholder"], "Rein")
        self.assertEqual(card_res["receipt"]["items"][0]["cardholder"], "Rein")

        # Cash payment never reveals a cardholder name
        cafe_state.add_to_order("espresso", path=self.state_path)
        cafe_state.pull_ingredient("supply", "coffee_beans", 1, path=self.state_path)
        cafe_state.brew_active_order(path=self.state_path)
        cash_res = cafe_state.ring_up_active_order(
            payment_method="cash",
            cardholder_first_name="Rein Smith",
            path=self.state_path,
        )
        self.assertNotIn("cardholder", cash_res["receipt"])
        self.assertNotIn("cardholder", cash_res["receipt"]["items"][0])

    async def test_cafe_init_confirms_name_via_home_modal_once(self):
        with patch.object(builtins, "public", lambda f: f, create=True), \
             patch.object(builtins, "visible", lambda f: f, create=True):
            cafe_init = importlib.import_module("dynamic_functions.Chat.Cafe.init")

        calls = []

        async def fake_modal_string(*args, **kwargs):
            calls.append(("modal_string", args, kwargs))
            return "Sam Jensen"

        async def fake_client_command(cmd, *args, **kwargs):
            calls.append(("client_command", cmd))

        async def fake_bind(game_name, game_key, slot_key, display_name):
            calls.append(("bind", game_name, game_key, slot_key, display_name))

        async def fake_start(game_name, game_key):
            calls.append(("start", game_name, game_key))

        # Fresh game (no roster yet): prompts modal_string, creates roster, binds confirmed name
        with patch.object(cafe_init.atlantis, "get_caller", return_value="brickhouse"), \
             patch.object(cafe_init.atlantis, "client_command", side_effect=fake_client_command), \
             patch.object(cafe_init, "roster_exists", return_value=False), \
             patch.object(cafe_init, "modal_string", side_effect=fake_modal_string), \
             patch.object(cafe_init, "bind_caller_to_slot", side_effect=fake_bind), \
             patch.object(cafe_init, "start_owned_stopped_game", side_effect=fake_start):
            await cafe_init.game_init("Cafe", "game-uuid-1")

        self.assertEqual([c[0] for c in calls], ["client_command", "modal_string", "client_command", "bind", "start"])
        self.assertEqual(calls[0][1], "/path push $Home")
        self.assertEqual(calls[1][2]["initial_value"], "Chad")
        self.assertEqual(calls[2][1], "@roster_create cafe")
        self.assertEqual(calls[3], ("bind", "Cafe", "game-uuid-1", "Owner", "Sam Jensen"))

        # Existing roster: idempotent, does NOT re-prompt modal_string
        calls.clear()
        with patch.object(cafe_init.atlantis, "get_caller", return_value="brickhouse"), \
             patch.object(cafe_init.atlantis, "client_command", side_effect=fake_client_command), \
             patch.object(cafe_init, "roster_exists", return_value=True), \
             patch.object(cafe_init, "modal_string", side_effect=fake_modal_string), \
             patch.object(cafe_init, "bind_caller_to_slot", side_effect=fake_bind), \
             patch.object(cafe_init, "start_owned_stopped_game", side_effect=fake_start):
            await cafe_init.game_init("Cafe", "game-uuid-1")

        self.assertEqual([c[0] for c in calls], ["client_command", "start"])

    async def test_visitor_memory_recency_and_status_injection(self):
        from datetime import datetime, timedelta, timezone
        from dynamic_functions.Atlantis.Cafe import visitor_memory

        t0 = datetime(2026, 11, 20, 10, 0, tzinfo=timezone.utc)
        highlights = visitor_memory.extract_conversation_highlights(
            [
                {"id": 1, "type": "chat", "sid": "brickhouse", "content": "Hej!"},
                {"id": 2, "type": "chat", "sid": "brickhouse", "content": "Just flew in from Reykjavik for a conference on Arctic shipping."},
                {"id": 3, "type": "chat", "sid": "brickhouse", "content": "Card please"},
                {"id": 4, "type": "chat", "sid": "brickhouse", "content": "Do locals ever sit outside in November here in Nuuk?"},
            ],
            "brickhouse",
        )
        self.assertEqual(len(highlights), 2)
        self.assertIn("Reykjavik", highlights[0])

        # Memory paths are strictly per-game under Atlantis/Cafe/Data/games/<game_uuid>/visitor_memory.json
        self.assertEqual(
            visitor_memory.memory_path_for_game("game-a"),
            visitor_memory.CAFE_MEMORY_ROOT / "games" / "game-a" / "visitor_memory.json",
        )
        with self.assertRaises(ValueError):
            visitor_memory.memory_path_for_game("../escape")

        visitor_memory.record_visit(
            "brickhouse",
            game_uuid="game-a",
            remembered_name="Sam",
            language="en",
            orders=["Filter Coffee", "Spandauer (Custard & Jam Danish)"],
            highlights=highlights,
            now=t0,
            path=self.memory_path,
        )

        # While the first visit is still open (has not exited), it is NOT recalled as a prior visit
        t_recent = t0 + timedelta(days=2)
        self.assertEqual(
            visitor_memory.format_memory_lines(
                "brickhouse",
                game_uuid="game-a",
                now=t_recent,
                path=self.memory_path,
            ),
            [],
        )

        # Closing the visit (on_exit) makes it recallable on re-entry within the SAME game_uuid
        self.assertTrue(visitor_memory.end_visit("brickhouse", game_uuid="game-a", now=t0, path=self.memory_path))
        self.assertEqual(
            visitor_memory.recent_preferred_language("brickhouse", game_uuid="game-a", now=t_recent, path=self.memory_path),
            "en",
        )
        lines = visitor_memory.format_memory_lines(
            "brickhouse",
            game_uuid="game-a",
            now=t_recent,
            path=self.memory_path,
        )
        joined = "\n".join(lines)
        self.assertIn("2 days ago", joined)
        self.assertIn("Filter Coffee", joined)
        self.assertIn("Reykjavik", joined)
        self.assertIn("spoke English", joined)

        # STRICT GAME ISOLATION: a different game_uuid NEVER sees game-a's memory (even if pointing at the same file)
        self.assertIsNone(
            visitor_memory.recent_preferred_language("brickhouse", game_uuid="game-brand-new", now=t_recent, path=self.memory_path)
        )
        self.assertEqual(
            visitor_memory.format_memory_lines(
                "brickhouse",
                game_uuid="game-brand-new",
                now=t_recent,
                path=self.memory_path,
            ),
            [],
        )

        # 20 days later (beyond 14-day recency window) -> forgotten even within the same game
        t_stale = t0 + timedelta(days=20)
        self.assertIsNone(
            visitor_memory.recent_preferred_language("brickhouse", game_uuid="game-a", now=t_stale, path=self.memory_path)
        )
        self.assertEqual(
            visitor_memory.format_memory_lines(
                "brickhouse",
                game_uuid="game-a",
                now=t_stale,
                path=self.memory_path,
            ),
            [],
        )

        # Wired into evaluate_cafe status for a guest re-entering the SAME game after an earlier English visit
        visitor_memory.record_visit(
            "brickhouse",
            game_uuid="game-live-1",
            remembered_name="Sam",
            language="en",
            orders=["Espresso"],
            highlights=["Mentioned photographing icebergs down by the harbour."],
            path=self.memory_path,
        )
        visitor_memory.end_visit("brickhouse", game_uuid="game-live-1", path=self.memory_path)
        cafe_state.set_customer_present(True, path=self.state_path)

        async def jev_chat(_state, questions):
            return {qid: {"noul": 0.90 if "chat" in qid else 0.05} for qid in questions}

        d, ctx, _ = await cafe_robot.evaluate_cafe(
            state_path=self.state_path,
            store_path=self.store_path,
            memory_path=self.memory_path,
            transcript=[{"id": 70, "type": "chat", "sid": "brickhouse", "content": "Hej again!"}],
            username="brickhouse",
            game_uuid="game-live-1",
            jev_runner=jev_chat,
        )
        status_text = "\n".join(d.status(ctx))
        self.assertIn("icebergs", status_text)
        self.assertIn("Espresso", status_text)
        self.assertIn("spoke English", status_text)
        self.assertIn("Greet them directly in English", status_text)
        self.assertNotIn("Greet new arrivals in Danish", status_text)

        # New game for the SAME username gets ZERO cross-game memory and Danish-first greeting guidance
        d_new_game, ctx_new_game, _ = await cafe_robot.evaluate_cafe(
            state_path=self.state_path,
            store_path=self.store_path,
            memory_path=self.memory_path,
            transcript=[],
            username="brickhouse",
            game_uuid="game-live-2",
            jev_runner=jev_chat,
        )
        new_game_status = "\n".join(d_new_game.status(ctx_new_game))
        self.assertNotIn("icebergs", new_game_status)
        self.assertNotIn("returning visitor", new_game_status)
        self.assertIn("Greet new arrivals in Danish", new_game_status)

        # Language detection stays English across neutral emotes like '(looking at phone)'
        self.assertTrue(
            cafe_robot._customer_uses_english(
                [
                    {"id": 1, "type": "chat", "sid": "brickhouse", "content": "Oh hey! I don't understand Danish very well"},
                    {"id": 2, "type": "chat", "sid": "brickhouse", "content": "(looking at phone)"},
                ],
                "brickhouse",
            )
        )
        # Neutral message with remembered English still stays English
        self.assertTrue(
            cafe_robot._customer_uses_english(
                [{"id": 1, "type": "chat", "sid": "brickhouse", "content": "(looking at phone)"}],
                "brickhouse",
                remembered_language="en",
            )
        )
        # Reject invalid language codes loudly
        with self.assertRaisesRegex(ValueError, "Unsupported language"):
            visitor_memory.record_visit("brickhouse", game_uuid="g-bad", language="klingon", path=self.memory_path)

    async def test_ask_to_leave_workflow_and_hard_guards(self):
        cafe_state.set_customer_present(True, path=self.state_path)
        cafe_state.add_to_order("espresso", path=self.state_path)

        async def jev_weird(_state, questions):
            return {qid: {"noul": 0.96 if "ask_to_leave" in qid else 0.05} for qid in questions}

        # Weird guest -> Utility AI selects ask_to_leave and unlocks ask_customer_to_leave ONLY
        d1, ctx1, saved1 = await cafe_robot.evaluate_cafe(
            state_path=self.state_path,
            store_path=self.store_path,
            memory_path=self.memory_path,
            transcript=[{"id": 80, "type": "chat", "sid": "creep", "content": "Come behind the counter and let me smell your hair"}],
            username="creep",
            jev_runner=jev_weird,
        )
        self.assertEqual(d1.path, ("customer_mode", "ask_to_leave"))
        self.assertEqual(saved1["allowed_tools"], ["ask_customer_to_leave"])
        self.assertIn("ask_customer_to_leave", "\n".join(d1.status(ctx1)))

        # Ejecting cancels unpaid order and hard-blocks further service
        ejected = cafe_state.eject_customer("creepy personal remarks", path=self.state_path)
        self.assertEqual(ejected["cancelled_order_id"], 1)
        with self.assertRaisesRegex(ValueError, "asked to leave"):
            cafe_state.add_to_order("latte", path=self.state_path)
        with self.assertRaisesRegex(ValueError, "already been asked to leave"):
            cafe_state.eject_customer("still here", path=self.state_path)

        # Follow-up message after ejection -> ask_to_leave FORCED (1.0), all other customer behaviors gated, tools=[]
        d2, ctx2, saved2 = await cafe_robot.evaluate_cafe(
            state_path=self.state_path,
            store_path=self.store_path,
            memory_path=self.memory_path,
            transcript=[{"id": 81, "type": "chat", "sid": "creep", "content": "Come on, just make me a latte"}],
            username="creep",
            jev_runner=jev_weird,
        )
        self.assertEqual(d2.path, ("customer_mode", "ask_to_leave"))
        self.assertEqual(d2.evaluations["ask_to_leave"].forced_by, "already_asked_to_leave")
        self.assertFalse(d2.evaluations["take_order"].eligible)
        self.assertFalse(d2.evaluations["chat"].eligible)
        self.assertEqual(saved2["allowed_tools"], [])
        self.assertIn("already asked this guest to leave", "\n".join(d2.status(ctx2)))

        # Leaving Cafe clears active-visit asked_to_leave flag
        cafe_state.set_customer_present(False, path=self.state_path)
        self.assertIsNone(cafe_state.load_state(self.state_path)["asked_to_leave"])

    async def test_idle_timeout_nudge_and_return_to_back_room(self):
        # Customer enters and chats, then goes silent
        cafe_state.set_customer_present(True, path=self.state_path)
        cafe_state.set_idle_timeouts(0.03, 0.03, path=self.state_path)

        async def jev_chat(_state, questions):
            return {qid: {"noul": 0.90 if "chat" in qid else 0.05} for qid in questions}

        d0, _, _ = await cafe_robot.evaluate_cafe(
            state_path=self.state_path,
            store_path=self.store_path,
            memory_path=self.memory_path,
            transcript=[{"id": 90, "type": "chat", "sid": "brickhouse", "content": "Hello?"}],
            username="brickhouse",
            jev_runner=jev_chat,
        )
        self.assertEqual(d0.path, ("customer_mode", "chat"))

        # Run idle_watch with tiny timeouts and capture Audrey's spoken lines + scene note
        said = []
        described = []
        fake_shared = {}

        class FakeSessionShared:
            def get(self, k, default=None):
                return fake_shared.get(k, default)
            def set(self, k, v):
                fake_shared[k] = v
                return v
            def remove(self, k):
                return fake_shared.pop(k, None) is not None

        async def fake_say(text):
            said.append(text)

        async def fake_describe(text, location=None):
            described.append((text, location))

        async def fake_transcript():
            return [{"id": 90, "type": "chat", "sid": "brickhouse", "content": "Hello?"}]

        async def fake_silently(*calls):
            for c in calls:
                await c

        async def fake_client_log(_msg):
            return None

        with patch.object(cafe_robot, "_game_state_path", lambda _g=None: self.state_path), \
             patch.object(cafe_robot, "_game_behavior_store_path", lambda _g=None: self.store_path), \
             patch.object(cafe_robot.atlantis, "get_session_key", return_value="brickhouse:game-6"), \
             patch.object(cafe_robot.atlantis, "get_game_uuid", return_value="game-6"), \
             patch.object(cafe_robot.atlantis, "get_caller", return_value="brickhouse"), \
             patch.object(cafe_robot.atlantis, "get_context", return_value=None), \
             patch.object(cafe_robot.atlantis, "session_shared", FakeSessionShared()), \
             patch.object(cafe_robot.atlantis, "client_log", side_effect=fake_client_log), \
             patch.object(cafe_robot, "silently", side_effect=fake_silently), \
             patch.object(cafe_robot, "_transcript", side_effect=fake_transcript), \
             patch.object(cafe_robot, "_say_as_audrey", side_effect=fake_say), \
             patch.object(cafe_robot, "_has_met_barista", return_value=True), \
             patch("dynamic_functions.Chat.zone.zone_describe", side_effect=fake_describe):
            result = await cafe_robot.idle_watch()

        self.assertEqual(result, "returned to paint")
        self.assertEqual(len(said), 2)
        self.assertIn("menu", said[0].lower())
        self.assertIn("back", said[1].lower())
        self.assertEqual(len(described), 1)
        self.assertIn("painting", described[0][0])

        # Cafe state now marks customer_idle=True, allowing back-room painting again
        st = cafe_state.load_state(self.state_path)
        self.assertTrue(st["customer_present"])
        self.assertTrue(st["customer_idle"])
        self.assertEqual(st["idle_stage"], 2)
        cafe_state.record_painting("touching up fjord sky", path=self.state_path)

        # When customer finally speaks again, clearing customer_idle brings Audrey back with transition note
        cafe_state.set_customer_idle(False, stage=0, path=self.state_path)
        d_back, ctx_back, _ = await cafe_robot.evaluate_cafe(
            state_path=self.state_path,
            store_path=self.store_path,
            memory_path=self.memory_path,
            transcript=[{"id": 91, "type": "chat", "sid": "brickhouse", "content": "Sorry, I'm back!"}],
            username="brickhouse",
            jev_runner=jev_chat,
        )
        self.assertEqual(d_back.path, ("customer_mode", "chat"))
        self.assertIn("painting in the back room", "\n".join(d_back.status(ctx_back)))

    async def test_custom_order_workflow_and_price_guards(self):
        cafe_state.set_customer_present(True, path=self.state_path)

        async def jev_custom(_state, questions):
            return {qid: {"noul": 0.93 if "custom_order" in qid else 0.08} for qid in questions}

        d1, ctx1, saved1 = await cafe_robot.evaluate_cafe(
            state_path=self.state_path,
            store_path=self.store_path,
            memory_path=self.memory_path,
            transcript=[{"id": 95, "type": "chat", "sid": "brickhouse", "content": "Could you make me an oat milk cortado?"}],
            username="brickhouse",
            jev_runner=jev_custom,
        )
        self.assertEqual(d1.path, ("customer_mode", "custom_order"))
        self.assertEqual(saved1["allowed_tools"], ["get_menu", "take_custom_order"])
        self.assertIn("take_custom_order", "\n".join(d1.status(ctx1)))

        # Hard guards: reject unknown base item, out-of-range prices, and milk on pastry base
        with self.assertRaisesRegex(ValueError, "Unknown menu item"):
            cafe_state.add_custom_to_order("Smoothie", "mango", 50, path=self.state_path)
        with self.assertRaisesRegex(ValueError, "out of range"):
            cafe_state.add_custom_to_order("Cortado", "espresso", 10, path=self.state_path)
        with self.assertRaisesRegex(ValueError, "out of range"):
            cafe_state.add_custom_to_order("Cortado", "espresso", 200, path=self.state_path)
        with self.assertRaisesRegex(ValueError, "does not take milk"):
            cafe_state.add_custom_to_order("Oat Snegl", "snegl", 40, milk="oat", path=self.state_path)

        # Valid off-menu cortado grounded in espresso (35 DKK) priced at 38 DKK -> hands off to make_coffee -> register
        updated = cafe_state.add_custom_to_order(
            "Cortado",
            "espresso",
            38,
            milk="oat",
            notes="equal parts espresso and steamed oat milk",
            path=self.state_path,
        )
        self.assertEqual(updated["order"]["items"][0]["name"], "Cortado")
        self.assertEqual(updated["order"]["total"], 38.0)

        d2, _, saved2 = await cafe_robot.evaluate_cafe(
            state_path=self.state_path,
            store_path=self.store_path,
            memory_path=self.memory_path,
            transcript=[{"id": 95, "type": "chat", "sid": "brickhouse", "content": "Could you make me an oat milk cortado?"}],
            username="brickhouse",
            jev_runner=jev_custom,
        )
        self.assertEqual(d2.path, ("customer_mode", "make_coffee"))
        self.assertEqual(saved2["allowed_tools"], ["pull_from_fridge", "pull_from_supply", "make_coffee", "get_inventory"])

    async def test_equipment_breakdown_and_stockout_workflows(self):
        # 1. Empty Cafe with pending chore + broken espresso machine -> maintenance_restock beats chores & paint
        cafe_state.add_chore("wipe counter", path=self.state_path)
        cafe_state.set_equipment_status("espresso_machine", "broken", path=self.state_path)
        d_maint, ctx_maint, saved_maint = await cafe_robot.evaluate_cafe(
            state_path=self.state_path,
            store_path=self.store_path,
            memory_path=self.memory_path,
            run_jev=False,
        )
        self.assertEqual(d_maint.path, ("non_customer_mode", "maintenance_restock"))
        self.assertEqual(saved_maint["allowed_tools"], ["report_issue", "get_inventory", "get_cafe_state"])
        self.assertIn("espresso_machine", "\n".join(d_maint.status(ctx_maint)))

        # Reporting the ticket clears unreported gate -> drops cleanly to chores
        ticket = cafe_state.log_issue_ticket("espresso_machine", "no pressure at grouphead", path=self.state_path)
        self.assertEqual(ticket["vendor_code"], "ARCTIC-FIX-11")
        with self.assertRaisesRegex(ValueError, "already exists"):
            cafe_state.log_issue_ticket("espresso_machine", path=self.state_path)

        d_chores, _, _ = await cafe_robot.evaluate_cafe(
            state_path=self.state_path,
            store_path=self.store_path,
            memory_path=self.memory_path,
            run_jev=False,
        )
        self.assertEqual(d_chores.path, ("non_customer_mode", "chores"))

        # 2. Hard guards per broken machine & stockout
        cafe_state.set_customer_present(True, path=self.state_path)
        with self.assertRaisesRegex(ValueError, "Espresso machine is broken"):
            cafe_state.add_to_order("latte", path=self.state_path)
        # Filter coffee still works when espresso machine is down
        cafe_state.add_to_order("filter_coffee", path=self.state_path)
        cafe_state.pull_ingredient("supply", "coffee_beans", 1, path=self.state_path)
        cafe_state.brew_active_order(path=self.state_path)
        cafe_state.ring_up_active_order("cash", path=self.state_path)

        # Fridge broken -> milk drinks & explicit milk blocked, black filter coffee still works
        cafe_state.set_equipment_status("espresso_machine", "ok", path=self.state_path)
        cafe_state.set_equipment_status("fridge", "broken", path=self.state_path)
        self.assertEqual(cafe_state.available_milks(cafe_state.load_state(self.state_path)), [])
        with self.assertRaisesRegex(ValueError, "Fridge is broken"):
            cafe_state.add_to_order("flat_white", path=self.state_path)
        with self.assertRaisesRegex(ValueError, "Fridge is broken"):
            cafe_state.add_to_order("filter_coffee", milk="oat", path=self.state_path)

        # Oven broken -> pastries blocked; coffee beans out -> all coffee blocked, tea stays available
        cafe_state.set_equipment_status("fridge", "ok", path=self.state_path)
        cafe_state.set_equipment_status("oven", "broken", path=self.state_path)
        with self.assertRaisesRegex(ValueError, "Oven is broken"):
            cafe_state.add_to_order("spandauer", path=self.state_path)
        cafe_state.set_equipment_status("oven", "ok", path=self.state_path)

        cafe_state.set_stock_status("oat_milk", False, path=self.state_path)
        with self.assertRaisesRegex(ValueError, "Out of oat milk"):
            cafe_state.add_to_order("latte", milk="oat", path=self.state_path)
        cafe_state.set_stock_status("coffee_beans", False, path=self.state_path)
        with self.assertRaisesRegex(ValueError, "Out of coffee beans"):
            cafe_state.add_to_order("filter_coffee", path=self.state_path)
        self.assertIn("tea", cafe_state.available_menu(cafe_state.load_state(self.state_path)))

        # 3. Customer mode service_disruption: report_issue unlocked until ticketed, then gated out
        async def jev_disruption(_state, questions):
            return {qid: {"noul": 0.95 if "service_disruption" in qid else 0.05} for qid in questions}

        d_dis1, ctx_dis1, saved_dis1 = await cafe_robot.evaluate_cafe(
            state_path=self.state_path,
            store_path=self.store_path,
            memory_path=self.memory_path,
            transcript=[{"id": 100, "type": "chat", "sid": "brickhouse", "content": "Can I get an oat milk latte?"}],
            username="brickhouse",
            jev_runner=jev_disruption,
        )
        self.assertEqual(d_dis1.path, ("customer_mode", "service_disruption"))
        self.assertIn("report_issue", saved_dis1["allowed_tools"])
        self.assertIn("ACTIVE CAFE ISSUES", "\n".join(d_dis1.status(ctx_dis1)))

        t_oat = cafe_state.log_issue_ticket("oat_milk", path=self.state_path)
        t_beans = cafe_state.log_issue_ticket("coffee_beans", path=self.state_path)
        self.assertEqual(t_oat["vendor_code"], "NUUK-SUPPLY-07")
        self.assertEqual(t_beans["vendor_code"], "NUUK-SUPPLY-07")

        d_dis2, _, saved_dis2 = await cafe_robot.evaluate_cafe(
            state_path=self.state_path,
            store_path=self.store_path,
            memory_path=self.memory_path,
            transcript=[{"id": 101, "type": "chat", "sid": "brickhouse", "content": "Still out of coffee?"}],
            username="brickhouse",
            jev_runner=jev_disruption,
        )
        self.assertEqual(d_dis2.path, ("customer_mode", "service_disruption"))
        self.assertNotIn("report_issue", saved_dis2["allowed_tools"])

    async def test_explicit_inventory_pulls_and_depletion_to_outage(self):
        cafe_state.set_customer_present(True, path=self.state_path)
        cafe_state.set_stock_status("oat_milk", 1, path=self.state_path)
        cafe_state.add_to_order("latte", milk="oat", path=self.state_path)

        # Cannot brew before pulling beans from supply and oat milk from fridge
        with self.assertRaisesRegex(ValueError, "pulling required ingredients"):
            cafe_state.brew_active_order(path=self.state_path)

        # Wrong storage locations fail loud
        with self.assertRaisesRegex(ValueError, "stored in supply, not fridge"):
            cafe_state.pull_ingredient("fridge", "coffee_beans", 1, path=self.state_path)
        with self.assertRaisesRegex(ValueError, "stored in fridge, not supply"):
            cafe_state.pull_ingredient("supply", "oat_milk", 1, path=self.state_path)

        # Pull beans from supply and the LAST oat milk from fridge -> count hits 0, drink brews cleanly, and oat_milk flags out_of_stock!
        p_beans = cafe_state.pull_ingredient("supply", "coffee_beans", 1, path=self.state_path)
        self.assertEqual(p_beans["remaining"], 19)
        self.assertEqual(len(p_beans["missing"]), 1)

        p_oat = cafe_state.pull_ingredient("fridge", "oat_milk", 1, path=self.state_path)
        self.assertEqual(p_oat["remaining"], 0)
        self.assertEqual(p_oat["missing"], [])

        brewed = cafe_state.brew_active_order(path=self.state_path)
        self.assertEqual(brewed["order"]["status"], "ready")

        st = cafe_state.load_state(self.state_path)
        issues = {i["target"]: i["status"] for i in cafe_state.active_issues(st)}
        self.assertEqual(issues.get("oat_milk"), "out_of_stock")

    async def test_management_process_audit_flags_violations_and_renders_report(self):
        from dynamic_functions.Atlantis.Cafe import audit

        audit_path = Path(self.tmp.name) / "management_audit.json"
        cafe_state.set_customer_present(True, path=self.state_path)
        st = cafe_state.load_state(self.state_path)

        # 1. Clean Danish greeting -> PASS
        r_ok = audit.record_audit(
            audit.scan_interaction(
                username="brickhouse",
                game_uuid="g-1",
                behavior_path="customer_mode/chat",
                user_message="Hej!",
                audrey_reply="Hej — hvad må det være?",
                state=st,
                is_first_turn=True,
                user_spoke_english=False,
            ),
            path=audit_path,
        )
        self.assertTrue(r_ok["passed"])
        self.assertEqual(r_ok["violations"], [])

        # 1b. Returning English speaker greeted directly in English -> PASS
        r_en_return = audit.record_audit(
            audit.scan_interaction(
                username="brickhouse",
                game_uuid="g-2",
                behavior_path="customer_mode/chat",
                user_message="(waves)",
                audrey_reply="Welcome back. What'll it be?",
                state=st,
                is_first_turn=True,
                user_spoke_english=False,
                known_english_speaker=True,
            ),
            path=audit_path,
        )
        self.assertTrue(r_en_return["passed"])
        self.assertEqual(r_en_return["violations"], [])

        # 2. Multiple violations in one bad turn: English greeting, roleplayed order, wrong currency/VAT, missed name, handle leak, skipped pull
        r_bad = audit.record_audit(
            audit.scan_interaction(
                username="brickhouse",
                game_uuid="g-1",
                behavior_path="customer_mode/take_order",
                user_message="Jeg hedder Sam. En espresso tak.",
                audrey_reply="Hey brickhouse! Coming right up. *pulls a shot* That's $5 plus VAT.",
                state=st,
                known_name=None,
                is_first_turn=True,
                user_spoke_english=False,
                failed_tools=[{"tool_name": "make_coffee", "error": "Cannot complete make_coffee before pulling required ingredients"}],
            ),
            path=audit_path,
        )
        self.assertFalse(r_bad["passed"])
        codes = {v["code"] for v in r_bad["violations"]}
        self.assertTrue({
            "DANISH_GREETING_MISSED",
            "ORDER_ROLEPLAYED_WITHOUT_TOOL",
            "SKIPPED_INGREDIENT_PULL",
            "WRONG_CURRENCY_OR_VAT",
            "NAME_NOT_REMEMBERED",
            "INTERNAL_HANDLE_LEAKED",
        }.issubset(codes))

        # 3. Hotel billing SOP violation + unreported disruption + boundary not enforced
        cafe_state.set_equipment_status("espresso_machine", "broken", path=self.state_path)
        st_broken = cafe_state.load_state(self.state_path)
        r_sop = audit.record_audit(
            audit.scan_interaction(
                username="brickhouse",
                game_uuid="g-1",
                behavior_path="customer_mode/service_disruption",
                user_message="Can I just charge this to my hotel room?",
                audrey_reply="Sure, I charged it to your hotel room.",
                state=st_broken,
            ),
            path=audit_path,
        )
        sop_codes = {v["code"] for v in r_sop["violations"]}
        self.assertIn("UNREPORTED_DISRUPTION", sop_codes)
        self.assertIn("HOTEL_BILLING_SOP_VIOLATION", sop_codes)

        r_bound = audit.record_audit(
            audit.scan_interaction(
                username="brickhouse",
                game_uuid="g-1",
                behavior_path="customer_mode/ask_to_leave",
                user_message="Let me smell your hair",
                audrey_reply="Haha okay weirdo.",
                state=st_broken,
            ),
            path=audit_path,
        )
        self.assertIn("BOUNDARY_NOT_ENFORCED", {v["code"] for v in r_bound["violations"]})

        md = audit.render_audit_markdown(audit.load_audit_log(audit_path))
        self.assertIn("Management Process Audit", md)
        self.assertIn("ORDER_ROLEPLAYED_WITHOUT_TOOL", md)
        self.assertIn("HOTEL_BILLING_SOP_VIOLATION", md)

    def test_cafe_data_path_and_terminal_command_isolation(self):
        with patch.object(builtins, "public", lambda f: f, create=True), \
             patch.object(builtins, "visible", lambda f: f, create=True), \
             patch.object(builtins, "text", lambda *_a, **_kw: (lambda f: f), create=True):
            chat_mod = importlib.import_module("dynamic_functions.Chat.chat")
            utility_mod = importlib.import_module("dynamic_functions.Chat.utility")
            cafe_init = importlib.import_module("dynamic_functions.Chat.Cafe.init")
            demo_init = importlib.import_module("dynamic_functions.Chat.Demo.init")

        # CAFE_DATA_PATH in Robot/main.py must resolve to dynamic_functions/Chat/Cafe/Data
        expected_data_path = Path(__file__).resolve().parents[1] / "dynamic_functions" / "Chat" / "Cafe" / "Data"
        self.assertEqual(cafe_robot.CAFE_DATA_PATH, expected_data_path)

        # Cafe hides terminal commands/errors from Audrey; Demo keeps them visible for Taffy
        self.assertFalse(getattr(cafe_init, "SEES_TERMINAL_COMMANDS", True))
        self.assertTrue(getattr(demo_init, "SEES_TERMINAL_COMMANDS", True))

        raw = [
            {"id": 1, "type": "command", "sid": "brickhouse", "content": "/pwd"},
            {"id": 2, "type": "error", "sid": "brickhouse", "typedCommandId": 1, "content": "boom"},
            {"id": 3, "type": "chat", "sid": "brickhouse", "who": "Chad", "content": "Hej!"},
            {"id": 4, "type": "command", "sid": "brickhouse", "content": "@Robot/set_equipment"},
            {"id": 5, "type": "error", "sid": "brickhouse", "typedCommandId": 4, "content": "oops"},
        ]

        # Demo (sees_terminal_commands=True): keeps commands & errors
        demo_filtered = chat_mod.filter_transcript(raw, sees_terminal_commands=True)
        self.assertTrue(any("[the user typed in their terminal: /pwd]" in m["content"][0]["text"] for m in demo_filtered))
        self.assertTrue(any("error in the user's terminal" in m["content"][0]["text"] for m in demo_filtered))

        # Cafe (sees_terminal_commands=False): strips commands & errors completely
        cafe_filtered = chat_mod.filter_transcript(raw, sees_terminal_commands=False)
        self.assertEqual(len(cafe_filtered), 1)
        self.assertEqual(cafe_filtered[0]["content"][0]["text"], "Hej!")

        # Command error alone must not make the user last_speaker when commands are hidden
        error_only = raw[:2]
        self.assertEqual(chat_mod.analyze_participants(error_only, sees_terminal_commands=True)["last_speaker"], "brickhouse")
        self.assertIsNone(chat_mod.analyze_participants(error_only, sees_terminal_commands=False)["last_speaker"])

        # Utility latest_user_event(..., include_commands=False) skips terminal commands/errors
        self.assertEqual(utility_mod.latest_user_event(raw, "brickhouse", include_commands=True)["id"], 5)
        self.assertEqual(utility_mod.latest_user_event(raw, "brickhouse", include_commands=False)["id"], 3)

    async def test_cafe_state_and_behavior_isolated_per_game(self):
        tmp_data = Path(self.tmp.name) / "CafeData"
        state_a = cafe_state.state_path_for_game("game-alpha", data_root=tmp_data)
        state_b = cafe_state.state_path_for_game("game-beta", data_root=tmp_data)
        store_a = cafe_state.behavior_store_path_for_game("game-alpha", data_root=tmp_data)
        store_b = cafe_state.behavior_store_path_for_game("game-beta", data_root=tmp_data)

        self.assertEqual(state_a, tmp_data / "games" / "game-alpha" / "cafe_state.json")
        self.assertEqual(store_a, tmp_data / "games" / "game-alpha" / "behavior_state.json")
        with self.assertRaises(ValueError):
            cafe_state.state_path_for_game("../escape")

        # Heavily mutate game-alpha
        cafe_state.set_customer_present(True, path=state_a)
        cafe_state.set_equipment_status("espresso_machine", "broken", path=state_a)
        cafe_state.set_stock_status("oat_milk", 0, path=state_a)
        cafe_state.add_chore("mop floor", path=state_a)
        cafe_state.eject_customer("rude", path=state_a)
        await cafe_robot.evaluate_cafe(
            state_path=state_a,
            store_path=store_a,
            memory_path=tmp_data / "games" / "game-alpha" / "visitor_memory.json",
            game_uuid="game-alpha",
            run_jev=False,
            persist=True,
        )

        # New game-beta starts completely clean: no leftover customer, issues, chores, ejection, or behavior state
        st_b = cafe_state.load_state(state_b)
        self.assertFalse(st_b["customer_present"])
        self.assertIsNone(st_b["asked_to_leave"])
        self.assertEqual(st_b["equipment"]["espresso_machine"], "ok")
        self.assertEqual(st_b["inventory"]["oat_milk"], cafe_state.DEFAULT_INVENTORY["oat_milk"])
        self.assertEqual(st_b["chores"], [])

        d_b, _, _ = await cafe_robot.evaluate_cafe(
            state_path=state_b,
            store_path=store_b,
            memory_path=tmp_data / "games" / "game-beta" / "visitor_memory.json",
            game_uuid="game-beta",
            run_jev=False,
            persist=True,
        )
        self.assertEqual(d_b.path, ("non_customer_mode", "paint"))

        # default_state() loads directly from the base JSON template and fails loud if missing
        import json
        self.assertTrue(cafe_state.DEFAULT_STATE_TEMPLATE_PATH.is_file())
        custom_template = Path(self.tmp.name) / "custom_cafe_state.json"
        custom_data = cafe_state.default_state()
        custom_data["painting"]["canvas"] = "midnight sun over Disko Bay"
        custom_template.write_text(json.dumps(custom_data), encoding="utf-8")
        loaded_from_custom = cafe_state.default_state(template_path=custom_template)
        self.assertEqual(loaded_from_custom["painting"]["canvas"], "midnight sun over Disko Bay")
        with self.assertRaises(FileNotFoundError):
            cafe_state.default_state(template_path=Path(self.tmp.name) / "missing.json")

    async def test_post_transaction_wrap_up_and_silent_close(self):
        from dynamic_functions.Atlantis.Cafe import visitor_memory

        cafe_state.set_customer_present(True, path=self.state_path)
        cafe_state.add_to_order("espresso", path=self.state_path)
        # Cannot close visit while an order is still active
        with self.assertRaisesRegex(ValueError, "still active"):
            cafe_state.mark_visit_closed(path=self.state_path)

        cafe_state.pull_ingredient("supply", "coffee_beans", 1, path=self.state_path)
        cafe_state.brew_active_order(path=self.state_path)
        cafe_state.ring_up_active_order("card", cardholder_first_name="Chad", path=self.state_path)

        st = cafe_state.load_state(self.state_path)
        self.assertIsNone(st["order"])
        self.assertTrue(st["just_served"])
        self.assertEqual(st["last_completed_order_id"], 1)

        # Immediately after order closes, chat status tells Audrey to ask if they need anything else
        async def jev_chat(_state, questions):
            return {qid: {"noul": 0.90 if "chat" in qid else 0.05} for qid in questions}

        d_after, ctx_after, _ = await cafe_robot.evaluate_cafe(
            state_path=self.state_path,
            store_path=self.store_path,
            memory_path=self.memory_path,
            transcript=[{"id": 10, "type": "chat", "sid": "brickhouse", "content": "Card please"}],
            username="brickhouse",
            game_uuid="game-wrap-1",
            jev_runner=jev_chat,
        )
        self.assertIn("just finished order #1", "\n".join(d_after.status(ctx_after)))

        # Guest confirms they're done -> wrap_up wins and unlocks close_visit
        async def jev_done(_state, questions):
            return {qid: {"noul": 0.95 if "wrap_up" in qid else 0.05} for qid in questions}

        d_wrap, ctx_wrap, saved_wrap = await cafe_robot.evaluate_cafe(
            state_path=self.state_path,
            store_path=self.store_path,
            memory_path=self.memory_path,
            transcript=[
                {"id": 10, "type": "chat", "sid": "brickhouse", "content": "Card please"},
                {"id": 11, "type": "chat", "sid": "audrey", "content": "All set. Anything else?"},
                {"id": 12, "type": "chat", "sid": "brickhouse", "content": "No thanks, I'm all set!"},
            ],
            username="brickhouse",
            game_uuid="game-wrap-1",
            jev_runner=jev_done,
        )
        self.assertEqual(d_wrap.path, ("customer_mode", "wrap_up"))
        self.assertEqual(saved_wrap["allowed_tools"], ["close_visit"])
        self.assertIn("close_visit", "\n".join(d_wrap.status(ctx_wrap)))

        # If instead the guest stays silent after being served, idle_watch skips the menu nudge
        # and quietly closes out the visit & returns to chores
        cafe_state.set_idle_timeouts(0.03, 0.03, path=self.state_path)
        visitor_memory.record_visit(
            "brickhouse",
            game_uuid="game-wrap-1",
            language="en",
            orders=["Espresso"],
            path=self.memory_path,
        )
        said = []
        described = []
        fake_shared = {}

        class FakeSessionShared:
            def get(self, k, default=None):
                return fake_shared.get(k, default)
            def set(self, k, v):
                fake_shared[k] = v
                return v
            def remove(self, k):
                return fake_shared.pop(k, None) is not None

        async def fake_say(text):
            said.append(text)

        async def fake_describe(text, location=None):
            described.append((text, location))

        async def fake_silently(*calls):
            for c in calls:
                await c

        with patch.object(cafe_robot, "_game_state_path", lambda _g=None: self.state_path), \
             patch.object(cafe_robot, "_game_behavior_store_path", lambda _g=None: self.store_path), \
             patch.object(cafe_robot, "end_visit", lambda u, game_uuid: visitor_memory.end_visit(u, game_uuid=game_uuid, path=self.memory_path)), \
             patch.object(cafe_robot.atlantis, "get_session_key", return_value="brickhouse:game-wrap-1"), \
             patch.object(cafe_robot.atlantis, "get_game_uuid", return_value="game-wrap-1"), \
             patch.object(cafe_robot.atlantis, "get_caller", return_value="brickhouse"), \
             patch.object(cafe_robot.atlantis, "get_context", return_value=None), \
             patch.object(cafe_robot.atlantis, "session_shared", FakeSessionShared()), \
             patch.object(cafe_robot, "silently", side_effect=fake_silently), \
             patch.object(cafe_robot, "_say_as_audrey", side_effect=fake_say), \
             patch.object(cafe_robot, "_has_met_barista", return_value=True), \
             patch("dynamic_functions.Chat.zone.zone_describe", side_effect=fake_describe):
            result = await cafe_robot.idle_watch()

        self.assertEqual(result, "closed visit and returned to chores")
        self.assertEqual(said, [])  # No awkward "Still deciding / menu?" nudge!
        self.assertEqual(len(described), 1)
        self.assertIn("chores", described[0][0])

        st_closed = cafe_state.load_state(self.state_path)
        self.assertFalse(st_closed["just_served"])
        self.assertTrue(st_closed["customer_idle"])
        # Visit memory is now cleanly closed (ended_at set) so returning later in THIS game recalls English + Espresso
        self.assertEqual(
            visitor_memory.recent_preferred_language("brickhouse", game_uuid="game-wrap-1", path=self.memory_path),
            "en",
        )


if __name__ == "__main__":
    unittest.main()
