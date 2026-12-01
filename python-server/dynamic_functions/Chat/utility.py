"""Generic hierarchical Utility AI engine with Jev (System One) integration
and live Markdown/Mermaid visualization.

A Robot declares its behavior tree once using `UtilitySelector`, `Behavior`,
`Gate`, `Force`, `Score`, and `Jev`. The same tree drives both runtime
selection (`evaluate_tree`) and on-the-fly inspection (`render_markdown`), so
visualizations never drift from live logic.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, Literal, Optional, Sequence, Tuple, Union

import aiohttp

from .jev import system_one

logger = logging.getLogger("dynamic_function")

CombineMode = Literal["mean", "product", "min", "max"]
_COMBINE_MODES = ("mean", "product", "min", "max")

JevRunner = Callable[[Dict[str, Any], Dict[str, Dict[str, Any]]], Awaitable[Dict[str, Any]]]


def _validate_unit(value: float, label: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or math.isnan(value):
        raise TypeError(f"{label} must be a finite number in [0.0, 1.0], got {value!r}")
    score = float(value)
    if not (0.0 <= score <= 1.0):
        raise ValueError(f"{label} must be in [0.0, 1.0], got {score!r}")
    return score


def _validate_name(name: str, kind: str) -> None:
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{kind} name must be a non-empty string")
    if any(ch.isspace() or ch in ("/", ".") for ch in name):
        raise ValueError(f"{kind} name must not contain spaces, '/' or '.', got {name!r}")


@dataclass(frozen=True)
class Gate:
    """Boolean precondition. If `check(ctx)` is False, the node is ineligible."""
    name: str
    description: str
    check: Callable[[Any], bool]

    def __post_init__(self) -> None:
        _validate_name(self.name, "Gate")


@dataclass(frozen=True)
class Force:
    """Short-circuit score when `check(ctx)` is True (skips considerations/Jev)."""
    name: str
    description: str
    check: Callable[[Any], bool]
    score: float = 1.0

    def __post_init__(self) -> None:
        _validate_name(self.name, "Force")
        _validate_unit(self.score, f"Force {self.name!r} score")


@dataclass(frozen=True)
class Score:
    """Deterministic consideration returning a utility in [0.0, 1.0]."""
    name: str
    description: str
    evaluate: Callable[[Any], float]
    weight: float = 1.0

    def __post_init__(self) -> None:
        _validate_name(self.name, "Score")
        if self.weight <= 0:
            raise ValueError(f"Score {self.name!r} weight must be positive, got {self.weight!r}")


@dataclass(frozen=True)
class Jev:
    """Semantic `noul` consideration evaluated via Chat.jev.system_one."""
    name: str
    instructions: str
    true: str
    false: str
    weight: float = 1.0

    def __post_init__(self) -> None:
        _validate_name(self.name, "Jev")
        if self.weight <= 0:
            raise ValueError(f"Jev {self.name!r} weight must be positive, got {self.weight!r}")

    def to_question(self) -> Dict[str, Any]:
        return {
            "type": "noul",
            "instructions": self.instructions,
            "criteria": {
                "true": self.true,
                "false": self.false,
            },
        }


Consideration = Union[Score, Jev]


@dataclass(frozen=True)
class Behavior:
    """Leaf behavior producing status lines when selected."""
    name: str
    title: str
    description: str
    status: Callable[[Any], list[str]]
    gates: Tuple[Gate, ...] = ()
    forces: Tuple[Force, ...] = ()
    considerations: Tuple[Consideration, ...] = ()
    steps: Tuple[str, ...] = ()
    # Zone tool names allowed when this behavior is active. None = unconstrained;
    # () = no zone tools allowed (prevents hallucinated actions during chat, etc.).
    tools: Optional[Tuple[str, ...]] = None
    combine: CombineMode = "mean"

    def __post_init__(self) -> None:
        _validate_name(self.name, "Behavior")
        if self.combine not in _COMBINE_MODES:
            raise ValueError(f"Behavior {self.name!r} combine must be one of {_COMBINE_MODES}, got {self.combine!r}")
        if not self.forces and not self.considerations:
            raise ValueError(f"Behavior {self.name!r} must declare at least one Force or Consideration")


@dataclass(frozen=True)
class UtilitySelector:
    """Composite utility node selecting the highest-scoring eligible child."""
    name: str
    title: str
    description: str
    children: Tuple[Node, ...]
    gates: Tuple[Gate, ...] = ()
    forces: Tuple[Force, ...] = ()
    considerations: Tuple[Consideration, ...] = ()
    inertia: float = 0.15
    combine: CombineMode = "mean"

    def __post_init__(self) -> None:
        _validate_name(self.name, "UtilitySelector")
        if not self.children:
            raise ValueError(f"UtilitySelector {self.name!r} must have at least one child")
        if self.inertia < 0:
            raise ValueError(f"UtilitySelector {self.name!r} inertia must be >= 0, got {self.inertia!r}")
        if self.combine not in _COMBINE_MODES:
            raise ValueError(
                f"UtilitySelector {self.name!r} combine must be one of {_COMBINE_MODES}, got {self.combine!r}"
            )
        seen: set[str] = set()
        _collect_unique_names(self, seen)
        for child in self.children:
            if not child.forces and not child.considerations:
                raise ValueError(
                    f"Child {child.name!r} of UtilitySelector {self.name!r} must declare "
                    f"at least one Force or Consideration"
                )


Node = Union[Behavior, UtilitySelector]


def _collect_unique_names(node: Node, seen: set[str]) -> None:
    if node.name in seen:
        raise ValueError(f"Duplicate node name in behavior tree: {node.name!r}")
    seen.add(node.name)
    if isinstance(node, UtilitySelector):
        for child in node.children:
            _collect_unique_names(child, seen)


def find_node(root: Node, name: str) -> Optional[Node]:
    """Locate a node by name anywhere in the tree."""
    if root.name == name:
        return root
    if isinstance(root, UtilitySelector):
        for child in root.children:
            found = find_node(child, name)
            if found is not None:
                return found
    return None


@dataclass(frozen=True)
class ConsiderationResult:
    name: str
    kind: Literal["score", "jev"]
    weight: float
    value: Optional[float]
    skipped: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "name": self.name,
            "kind": self.kind,
            "weight": self.weight,
            "value": self.value,
        }
        if self.skipped is not None:
            out["skipped"] = self.skipped
        return out


@dataclass(frozen=True)
class NodeEvaluation:
    name: str
    eligible: bool
    gate_results: Dict[str, bool] = field(default_factory=dict)
    failed_gate: Optional[str] = None
    forced_by: Optional[str] = None
    considerations: Tuple[ConsiderationResult, ...] = ()
    base_score: Optional[float] = None
    inertia_bonus: float = 0.0
    final_score: Optional[float] = None
    pending_jev: bool = False

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "name": self.name,
            "eligible": self.eligible,
            "gate_results": dict(self.gate_results),
            "base_score": self.base_score,
            "inertia_bonus": self.inertia_bonus,
            "final_score": self.final_score,
        }
        if self.failed_gate is not None:
            out["failed_gate"] = self.failed_gate
        if self.forced_by is not None:
            out["forced_by"] = self.forced_by
        if self.considerations:
            out["considerations"] = [c.to_dict() for c in self.considerations]
        if self.pending_jev:
            out["pending_jev"] = True
        return out

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "NodeEvaluation":
        cons = tuple(
            ConsiderationResult(
                name=c["name"],
                kind=c["kind"],
                weight=float(c["weight"]),
                value=c.get("value"),
                skipped=c.get("skipped"),
            )
            for c in data.get("considerations", [])
        )
        return cls(
            name=data["name"],
            eligible=bool(data["eligible"]),
            gate_results=dict(data.get("gate_results", {})),
            failed_gate=data.get("failed_gate"),
            forced_by=data.get("forced_by"),
            considerations=cons,
            base_score=data.get("base_score"),
            inertia_bonus=float(data.get("inertia_bonus", 0.0)),
            final_score=data.get("final_score"),
            pending_jev=bool(data.get("pending_jev", False)),
        )


@dataclass(frozen=True)
class Decision:
    """Result of evaluating a behavior tree against a context."""
    path: Tuple[str, ...]
    leaf_name: Optional[str]
    leaf: Optional[Behavior]
    evaluations: Dict[str, NodeEvaluation]
    pending_jev_selector: Optional[str] = None

    def status(self, ctx: Any) -> list[str]:
        if self.leaf is None:
            raise RuntimeError(
                f"Decision stopped at selector {self.pending_jev_selector!r} (Jev skipped); no leaf selected"
            )
        return self.leaf.status(ctx)

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "path": list(self.path),
            "leaf": self.leaf_name,
            "evaluations": {name: ev.to_dict() for name, ev in self.evaluations.items()},
        }
        if self.pending_jev_selector is not None:
            out["pending_jev_selector"] = self.pending_jev_selector
        return out

    @classmethod
    def from_dict(cls, root: Node, data: Dict[str, Any]) -> "Decision":
        leaf_name = data.get("leaf")
        leaf_node = find_node(root, leaf_name) if leaf_name else None
        leaf = leaf_node if isinstance(leaf_node, Behavior) else None
        evaluations = {
            name: NodeEvaluation.from_dict(ev)
            for name, ev in data.get("evaluations", {}).items()
        }
        return cls(
            path=tuple(data.get("path", ())),
            leaf_name=leaf_name,
            leaf=leaf,
            evaluations=evaluations,
            pending_jev_selector=data.get("pending_jev_selector"),
        )


def _combine_scores(items: Sequence[ConsiderationResult], mode: CombineMode) -> float:
    scored = [item for item in items if item.value is not None]
    if not scored:
        raise RuntimeError("Cannot combine empty consideration scores")
    if mode == "mean":
        total_weight = sum(item.weight for item in scored)
        return round(sum(item.value * item.weight for item in scored) / total_weight, 3)  # type: ignore[operator]
    if mode == "product":
        acc = 1.0
        for item in scored:
            acc *= item.value  # type: ignore[operator]
        return round(acc, 3)
    if mode == "min":
        return round(min(item.value for item in scored), 3)  # type: ignore[type-var]
    if mode == "max":
        return round(max(item.value for item in scored), 3)  # type: ignore[type-var]
    raise ValueError(f"Unsupported combine mode: {mode!r}")


async def _default_jev_runner(state: Dict[str, Any], questions: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    async with aiohttp.ClientSession() as session:
        return await system_one(session, state, questions)


async def evaluate_tree(
    root: UtilitySelector,
    ctx: Any,
    *,
    active_path: Sequence[str] = (),
    jev_state: Optional[Dict[str, Any]] = None,
    jev_cache: Optional[Dict[str, Any]] = None,
    jev_runner: Optional[JevRunner] = None,
    run_jev: bool = True,
) -> Decision:
    """Evaluate a hierarchical UtilitySelector tree against `ctx`.

    Deterministic gates and forces always run first. Jev `system_one` questions
    are batched once per selector level and only for eligible, non-forced
    children. When `run_jev=False` (dry-run inspection), deterministic levels
    still resolve normally while any selector with Jev-dependent siblings stops
    cleanly with `pending_jev_selector` set instead of fabricating scores.
    """
    runner = jev_runner or _default_jev_runner
    cache = jev_cache if jev_cache is not None else {}
    evaluations: Dict[str, NodeEvaluation] = {}
    path: list[str] = []

    current: Node = root
    depth = 0

    while isinstance(current, UtilitySelector):
        active_child = active_path[depth] if depth < len(active_path) else None

        # 1. Evaluate gates and forces for all children
        eligible_children: list[Node] = []
        gate_maps: Dict[str, Dict[str, bool]] = {}
        forced_map: Dict[str, Force] = {}

        for child in current.children:
            gate_results: Dict[str, bool] = {}
            failed: Optional[str] = None
            for gate in child.gates:
                passed = bool(gate.check(ctx))
                gate_results[gate.name] = passed
                if not passed and failed is None:
                    failed = gate.name
            gate_maps[child.name] = gate_results

            if failed is not None:
                evaluations[child.name] = NodeEvaluation(
                    name=child.name,
                    eligible=False,
                    gate_results=gate_results,
                    failed_gate=failed,
                )
                continue

            eligible_children.append(child)
            for force in child.forces:
                if force.check(ctx):
                    forced_map[child.name] = force
                    break

        if not eligible_children:
            raise RuntimeError(f"UtilitySelector {current.name!r} has no eligible children")

        # 2. Collect Jev questions needed for eligible, non-forced children
        needed_jev: Dict[str, Dict[str, Any]] = {}
        for child in eligible_children:
            if child.name in forced_map:
                continue
            for cons in child.considerations:
                if isinstance(cons, Jev):
                    qid = f"{child.name}.{cons.name}"
                    if qid not in cache:
                        needed_jev[qid] = cons.to_question()

        if needed_jev and run_jev:
            if jev_state is None:
                raise ValueError(
                    f"UtilitySelector {current.name!r} requires Jev evaluation for "
                    f"{sorted(needed_jev)} but jev_state is None"
                )
            answers = await runner(jev_state, needed_jev)
            for qid in needed_jev:
                if qid not in answers or "noul" not in answers[qid]:
                    raise ValueError(f"Jev response missing noul score for {qid!r}: {answers!r}")
                cache[qid] = answers[qid]

        # 3. Score every eligible child
        scored_children: list[Tuple[Node, float]] = []
        any_pending_jev = False

        for child in eligible_children:
            gate_results = gate_maps[child.name]
            inertia_bonus = current.inertia if (active_child is not None and child.name == active_child) else 0.0

            if child.name in forced_map:
                force = forced_map[child.name]
                base_score = round(force.score, 3)
                final_score = round(base_score + inertia_bonus, 3)
                evaluations[child.name] = NodeEvaluation(
                    name=child.name,
                    eligible=True,
                    gate_results=gate_results,
                    forced_by=force.name,
                    base_score=base_score,
                    inertia_bonus=inertia_bonus,
                    final_score=final_score,
                )
                scored_children.append((child, final_score))
                continue

            cons_results: list[ConsiderationResult] = []
            child_pending_jev = False

            for cons in child.considerations:
                if isinstance(cons, Score):
                    val = _validate_unit(cons.evaluate(ctx), f"{child.name}.{cons.name}")
                    cons_results.append(ConsiderationResult(cons.name, "score", cons.weight, round(val, 3)))
                else:
                    qid = f"{child.name}.{cons.name}"
                    if qid in cache:
                        val = _validate_unit(cache[qid]["noul"], f"Jev {qid!r}")
                        cons_results.append(ConsiderationResult(cons.name, "jev", cons.weight, round(val, 3)))
                    else:
                        child_pending_jev = True
                        any_pending_jev = True
                        cons_results.append(
                            ConsiderationResult(cons.name, "jev", cons.weight, None, skipped="requires live message")
                        )

            if child_pending_jev:
                evaluations[child.name] = NodeEvaluation(
                    name=child.name,
                    eligible=True,
                    gate_results=gate_results,
                    considerations=tuple(cons_results),
                    inertia_bonus=inertia_bonus,
                    pending_jev=True,
                )
            else:
                base_score = _combine_scores(cons_results, child.combine)
                final_score = round(base_score + inertia_bonus, 3)
                evaluations[child.name] = NodeEvaluation(
                    name=child.name,
                    eligible=True,
                    gate_results=gate_results,
                    considerations=tuple(cons_results),
                    base_score=base_score,
                    inertia_bonus=inertia_bonus,
                    final_score=final_score,
                )
                scored_children.append((child, final_score))

        if any_pending_jev:
            return Decision(
                path=tuple(path),
                leaf_name=None,
                leaf=None,
                evaluations=evaluations,
                pending_jev_selector=current.name,
            )

        winner, _best = max(scored_children, key=lambda pair: pair[1])
        path.append(winner.name)
        current = winner
        depth += 1

    assert isinstance(current, Behavior)
    return Decision(
        path=tuple(path),
        leaf_name=current.name,
        leaf=current,
        evaluations=evaluations,
    )


# ---------------------------------------------------------------------------
# Visualization — live Markdown + Mermaid straight from the tree
# ---------------------------------------------------------------------------

def format_decision_log(
    actor: str,
    decision: Decision,
    *,
    previous_path: Sequence[str] = (),
    allowed_tools: Optional[Sequence[str]] = None,
    reason: Optional[str] = None,
) -> Tuple[bool, str]:
    """Format a compact, scannable single-line workflow log entry.

    Returns `(switched, line)` where `switched` is True when `previous_path`
    was non-empty and differs from `decision.path`.
    """
    prev_tuple = tuple(previous_path)
    curr_tuple = tuple(decision.path)
    prev_str = "/".join(prev_tuple)
    curr_str = "/".join(curr_tuple) if curr_tuple else "(none)"
    if decision.pending_jev_selector is not None:
        curr_str = f"{curr_str}/pending({decision.pending_jev_selector})" if curr_tuple else f"pending({decision.pending_jev_selector})"

    if not prev_tuple:
        kind = "INIT"
        switched = False
        transition = curr_str
    elif prev_tuple != curr_tuple:
        kind = "SWITCH"
        switched = True
        transition = f"{prev_str} -> {curr_str}"
    else:
        kind = "STAY"
        switched = False
        transition = curr_str

    score_parts: list[str] = []
    for name, ev in decision.evaluations.items():
        if not ev.eligible:
            continue
        if ev.pending_jev:
            score_parts.append(f"{name}=pending")
        elif ev.final_score is not None:
            tags: list[str] = []
            if ev.forced_by:
                tags.append(f"forced:{ev.forced_by}")
            if ev.inertia_bonus > 0:
                tags.append(f"+{ev.inertia_bonus:.2f}i")
            suffix = f"[{' '.join(tags)}]" if tags else ""
            score_parts.append(f"{name}={ev.final_score:.2f}{suffix}")

    details: list[str] = []
    if score_parts:
        details.append("scores: " + ", ".join(score_parts))
    if allowed_tools is not None:
        tools_str = ", ".join(allowed_tools) if allowed_tools else "none"
        details.append(f"tools: {tools_str}")

    tag = f" ({reason})" if reason else ""
    detail_str = f" ({' | '.join(details)})" if details else ""
    return switched, f"workflow {kind} [{actor}]{tag}: {transition}{detail_str}"


def _mermaid_label(text: str) -> str:
    """Keep Mermaid node labels safe across strict/older Mermaid parsers and HTML-escaped markdown."""
    cleaned = (
        text.replace('"', "'")
        .replace("\n", " ")
        .replace("&", "and")
        .replace("[", "")
        .replace("]", "")
        .replace("(", "")
        .replace(")", "")
        .replace("<", "")
        .replace(">", "")
    )
    return " ".join(cleaned.split())


def _render_ascii_tree(
    root: UtilitySelector,
    decision: Optional[Decision],
    active_set: set[str],
) -> list[str]:
    lines: list[str] = ["```text"]

    def format_node(node: Node) -> str:
        ev = decision.evaluations.get(node.name) if decision else None
        parts: list[str] = [node.title]
        if isinstance(node, UtilitySelector) and node.inertia:
            parts.append(f"inertia +{node.inertia:.2f}")
        if ev is not None:
            if not ev.eligible:
                parts.append(f"GATED: {ev.failed_gate}")
            elif ev.pending_jev:
                parts.append("PENDING JEV")
            elif ev.final_score is not None:
                marker = " ACTIVE" if node.name in active_set else ""
                parts.append(f"{ev.final_score:.2f}{marker}")
        return f"{node.name} ({' | '.join(parts)})"

    def walk(node: Node, prefix: str, is_last: bool, is_root: bool) -> None:
        branch = "" if is_root else ("└── " if is_last else "├── ")
        lines.append(f"{prefix}{branch}{format_node(node)}")
        if isinstance(node, UtilitySelector):
            child_prefix = "" if is_root else (prefix + ("    " if is_last else "│   "))
            for idx, child in enumerate(node.children):
                walk(child, child_prefix, idx == len(node.children) - 1, False)

    walk(root, "", True, True)
    lines.append("```")
    return lines


def render_markdown(
    root: UtilitySelector,
    decision: Optional[Decision] = None,
    *,
    title: Optional[str] = None,
    state_summary: Optional[Dict[str, Any]] = None,
    previous_leaf: Optional[str] = None,
    diagram: Literal["ascii", "mermaid"] = "ascii",
) -> str:
    """Render a behavior tree (and optional live Decision) as Markdown."""
    if diagram not in ("ascii", "mermaid"):
        raise ValueError(f"diagram must be 'ascii' or 'mermaid', got {diagram!r}")

    lines: list[str] = [f"# {title or root.title}"]
    if root.description:
        lines += ["", root.description]

    if state_summary:
        lines += ["", "## Current State"]
        for key, value in state_summary.items():
            lines.append(f"- **{key}:** `{value}`")

    if decision is not None:
        lines += ["", "## Current Selection"]
        if decision.path:
            chain = " -> ".join(f"`{name}`" for name in decision.path)
            leaf_ev = decision.evaluations.get(decision.path[-1])
            score_str = f" (utility `{leaf_ev.final_score:.3f}`)" if leaf_ev and leaf_ev.final_score is not None else ""
            lines.append(f"- **Active path:** {chain}{score_str}")
        if decision.pending_jev_selector is not None:
            lines.append(
                f"- **Pending Jev:** selector `{decision.pending_jev_selector}` awaits a customer message to score Jev considerations."
            )
        if previous_leaf:
            lines.append(f"- **Previous behavior:** `{previous_leaf}`")

    active_set = set(decision.path) if decision else set()
    active_set.add(root.name)

    lines += ["", "## Tree", ""]
    if diagram == "ascii":
        lines += _render_ascii_tree(root, decision, active_set)
    else:
        lines += ["```mermaid", "flowchart TD"]
        gated_ids: list[str] = []
        active_ids: list[str] = [root.name]

        def emit_mermaid(node: Node) -> None:
            ev = decision.evaluations.get(node.name) if decision else None
            if isinstance(node, UtilitySelector):
                tag = f" - inertia +{node.inertia:.2f}" if node.inertia else ""
                label = f"{node.title}{tag}"
            else:
                label = node.title

            if ev is not None:
                if not ev.eligible:
                    label += f" - gated: {ev.failed_gate}"
                    gated_ids.append(node.name)
                elif ev.pending_jev:
                    label += " - jev"
                elif ev.final_score is not None:
                    star = " ACTIVE" if node.name in active_set else ""
                    label += f" - {ev.final_score:.2f}{star}"
                if node.name in active_set and ev.eligible:
                    active_ids.append(node.name)

            lines.append(f'    {node.name}["{_mermaid_label(label)}"]')
            if isinstance(node, UtilitySelector):
                for child in node.children:
                    emit_mermaid(child)
                    lines.append(f"    {node.name} --> {child.name}")

        emit_mermaid(root)
        if decision is not None:
            lines.append("    classDef active fill:#1e4d3a,stroke:#4ade80,stroke-width:2px,color:#fff")
            lines.append("    classDef gated fill:#2a2a2a,stroke:#666,stroke-width:1px,color:#999")
            if active_ids:
                lines.append(f"    class {','.join(active_ids)} active")
            if gated_ids:
                lines.append(f"    class {','.join(gated_ids)} gated")
        lines.append("```")

    # Detailed breakdown
    lines += ["", "## Behaviors"]

    def emit_details(node: Node, heading_level: int) -> None:
        ev = decision.evaluations.get(node.name) if decision else None
        hashes = "#" * min(heading_level, 6)
        kind = "Selector" if isinstance(node, UtilitySelector) else "Behavior"
        badge = ""
        if ev is not None:
            if not ev.eligible:
                badge = f" — `GATED ({ev.failed_gate})`"
            elif node.name in active_set:
                score_part = f" `{ev.final_score:.3f}`" if ev.final_score is not None else ""
                badge = f" — **ACTIVE**{score_part}"
            elif ev.pending_jev:
                badge = " — `PENDING JEV`"
            elif ev.final_score is not None:
                badge = f" — `{ev.final_score:.3f}`"

        lines.append("")
        lines.append(f"{hashes} `{node.name}` ({kind}: {node.title}){badge}")
        if node.description:
            lines.append(node.description)

        if isinstance(node, UtilitySelector):
            lines.append(f"- **Inertia:** `+{node.inertia:.2f}`")
            lines.append(f"- **Children:** {', '.join(f'`{c.name}`' for c in node.children)}")

        if node.gates:
            lines.append("- **Gates:**")
            for gate in node.gates:
                status = ""
                if ev is not None and gate.name in ev.gate_results:
                    status = " `[PASS]`" if ev.gate_results[gate.name] else " `[FAIL]`"
                lines.append(f"  - `{gate.name}`{status}: {gate.description}")

        if node.forces:
            lines.append("- **Forces:**")
            for force in node.forces:
                triggered = " `[TRIGGERED]`" if (ev is not None and ev.forced_by == force.name) else ""
                lines.append(f"  - `{force.name}` -> `{force.score:.2f}`{triggered}: {force.description}")

        if node.considerations:
            ev_cons = {c.name: c for c in ev.considerations} if ev is not None else {}
            lines.append(f"- **Considerations** (combine: `{node.combine}`):")
            for cons in node.considerations:
                cr = ev_cons.get(cons.name)
                score_note = ""
                if cr is not None:
                    if cr.value is not None:
                        score_note = f" -> `{cr.value:.3f}`"
                    elif cr.skipped:
                        score_note = f" -> `({cr.skipped})`"
                if isinstance(cons, Score):
                    lines.append(f"  - `Score:{cons.name}` (w={cons.weight:g}){score_note}: {cons.description}")
                else:
                    lines.append(f"  - `Jev:{cons.name}` (w={cons.weight:g}){score_note}: {cons.instructions}")
                    lines.append(f"    - `true`: {cons.true}")
                    lines.append(f"    - `false`: {cons.false}")

        if ev is not None and ev.inertia_bonus > 0:
            lines.append(f"- **Inertia applied:** `+{ev.inertia_bonus:.2f}` (base `{ev.base_score}` -> final `{ev.final_score}`)")

        if isinstance(node, Behavior) and node.tools is not None:
            tool_list = ", ".join(f"`{t}`" for t in node.tools) if node.tools else "`none`"
            lines.append(f"- **Allowed tools:** {tool_list}")

        if isinstance(node, Behavior) and node.steps:
            lines.append("- **Workflow steps:**")
            for idx, step in enumerate(node.steps, 1):
                lines.append(f"  {idx}. {step}")

        if isinstance(node, UtilitySelector):
            for child in node.children:
                emit_details(child, heading_level + 1)

    emit_details(root, 3)
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Shared persistence & transcript helpers for Robots
# ---------------------------------------------------------------------------

class BehaviorStore:
    """Atomic JSON store for per-key active path, previous leaf, Jev cache, and last decision."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def _read_all(self) -> Dict[str, Any]:
        if not self.path.is_file():
            return {}
        data = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"{self.path} must hold a JSON object")
        return data

    def _write_all(self, data: Dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        tmp.replace(self.path)

    def load(self, key: str) -> Dict[str, Any]:
        entry = self._read_all().get(key)
        return entry if isinstance(entry, dict) else {}

    def save_decision(
        self,
        key: str,
        decision: Decision,
        *,
        event_id: Optional[int] = None,
        jev_cache: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        all_data = self._read_all()
        raw_prev = all_data.get(key)
        prev: Dict[str, Any] = raw_prev if isinstance(raw_prev, dict) else {}
        prev_leaf = prev.get("active_leaf")
        previous_leaf = prev.get("previous_leaf")
        if decision.leaf_name is not None and prev_leaf and prev_leaf != decision.leaf_name:
            previous_leaf = prev_leaf

        entry: Dict[str, Any] = {
            "active_path": list(decision.path),
            "active_leaf": decision.leaf_name or prev_leaf,
            "previous_leaf": previous_leaf,
            "decision": decision.to_dict(),
        }
        if event_id is not None:
            entry["jev_event"] = event_id
            entry["jev_cache"] = dict(jev_cache or {})
        elif "jev_event" in prev:
            entry["jev_event"] = prev["jev_event"]
            entry["jev_cache"] = prev.get("jev_cache", {})

        all_data[key] = entry
        self._write_all(all_data)
        return entry


def latest_user_event(
    transcript: Sequence[Dict[str, Any]],
    username: str,
    *,
    include_commands: bool = True,
) -> Optional[Dict[str, Any]]:
    """Latest chat line (and optionally typed command / command error) from `username`."""
    for event in reversed(transcript):
        if event.get("sid") != username:
            continue
        kind = event.get("type")
        if include_commands and (kind == "command" or (kind == "error" and "typedCommandId" in event)):
            return event
        if kind == "chat" and str(event.get("content") or "").strip():
            return event
    return None


def event_text(event: Dict[str, Any]) -> str:
    kind = event["type"]
    if kind == "command":
        return f"[typed in their terminal: {event['content']}]"
    if kind == "error":
        return f"[error in their terminal: {event['content']}]"
    return str(event["content"])


def latest_bot_line(transcript: Sequence[Dict[str, Any]], before: Dict[str, Any]) -> Optional[str]:
    """Latest non-thinking bot chat line before `before`."""
    for event in reversed(transcript):
        if event["id"] >= before["id"] or event.get("type") != "chat":
            continue
        sid = event.get("sid")
        if not sid or sid in ("system", before["sid"]):
            continue
        if "thinking" in str(event.get("who") or "").lower():
            continue
        content = str(event.get("content") or "").strip()
        if content:
            return content
    return None
