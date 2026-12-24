"""Non-executable capability visibility, derived from registered tool metadata."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json

from .planner import PlannerError
from .registry import ToolRegistry


def _tool_fingerprint(tool):
    # Hash registered declarations once. Rendering a detailed catalog (including
    # native defaults and per-function contracts) belongs to an actual lookup.
    import inspect
    from agent.schemas.orchestration import _serialize
    def arguments(specs):
        result = {}
        for name, spec in specs.items():
            facts = asdict(spec.planning) if spec.planning else {}
            if facts.get('default_when_omitted') is inspect.Parameter.empty:
                del facts['default_when_omitted']
            result[name] = (facts, spec.choices, [t.__name__ for t in spec.accepted_types])
        return result
    return fingerprint(_serialize((asdict(tool.planning), asdict(tool.semantic_planning),
                        arguments(tool.required_arguments), arguments(tool.optional_arguments),
                        tool.products, tool.source_input_types, tool.source_encodings,
                        dict(tool.native_functions.functions) if tool.native_functions else
                        tool.selected_scientific_contract({}).projection())))


def fingerprint(value: object) -> str:
    encoded = json.dumps(
        value, sort_keys=True, ensure_ascii=False,
        allow_nan=False, separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, init=False)
class PlanningScope:
    """Record the registry offered to a provider without grouping or ranking tools."""

    visible_tool_names: tuple[str, ...]
    scope_fingerprint: str

    def __init__(self, registry: ToolRegistry) -> None:
        from .semantic_wire_v4 import _planner_visible_tool_names
        object.__setattr__(self, "visible_tool_names", _planner_visible_tool_names(registry))
        object.__setattr__(self, "scope_fingerprint", registry.catalog_digest)

    def validate(self, registry: ToolRegistry) -> None:
        if self.scope_fingerprint != registry.catalog_digest or self.visible_tool_names != registry.planning_names:
            raise PlannerError("INVALID_PLANNING_SCOPE", "Scope does not match registered metadata.")
