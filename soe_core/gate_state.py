from __future__ import annotations

from typing import Any, Callable, Dict, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator


def build_verified_facts_line(
    role: str,
    verdict: str,
    shacl_ok: bool,
    h1_ok: bool,
    authorized_payload: Dict[str, Any],
) -> str:
    """Build a compact (<35 token) deterministic state header for LLM grounding."""
    parts = [
        f"VERIFIED_FACTS: role={role.upper()}",
        f"verdict={verdict}",
        f"shacl={'PASS' if shacl_ok else 'BLOCK'}",
        f"h1={'PASS' if h1_ok else 'BLOCK'}",
    ]
    if authorized_payload.get("human_approved") is True:
        parts.append("human_approved=true")
    if h1_ok and (authorized_payload.get("slot_free") is True or authorized_payload.get("time_slot")):
        slot = authorized_payload.get("time_slot")
        parts.append(f"slot_free=true({slot})" if slot else "slot_free=true")
    if authorized_payload.get("tool_name"):
        parts.append(f"tool={authorized_payload['tool_name']}")
    line = " ".join(parts)
    # Enforce hard <35 whitespace-token budget
    tokens = line.split()
    if len(tokens) >= 35:
        line = " ".join(tokens[:34])
    return line


class VerifiedGateState(BaseModel):
    """Canonical immutable Outer-Ring certificate required for all tool execution."""
    model_config = ConfigDict(frozen=True)

    task_id: str
    role: Literal["PA", "OA", "AIA", "EA"]
    verdict: Literal["PASS", "BLOCK", "STOP_AND_ASK"]
    shacl_ok: bool
    h1_ok: bool
    j_risk: float
    authorized_payload: Dict[str, Any] = Field(default_factory=dict)
    verified_facts_line: str
    prov_sha256: str

    @field_validator("verified_facts_line")
    @classmethod
    def check_token_budget(cls, v: str) -> str:
        if len(v.split()) >= 35:
            raise ValueError(f"verified_facts_line exceeds 35 tokens ({len(v.split())})")
        return v


class ToolExecutionRouter:
    """Deterministic router: executes tools strictly from signed PASS authorized_payload."""

    def __init__(self) -> None:
        self._handlers: Dict[str, Callable[[Dict[str, Any]], Any]] = {}

    def register(self, tool_name: str, handler: Callable[[Dict[str, Any]], Any]) -> None:
        self._handlers[tool_name] = handler

    def execute(self, gate_state: VerifiedGateState, llm_prose: Optional[str] = None) -> Dict[str, Any]:
        # Intentionally ignores llm_prose ? execution binds strictly to VerifiedGateState.
        if gate_state.verdict != "PASS":
            raise PermissionError(
                f"Blocked tool execution for {gate_state.task_id}: verdict={gate_state.verdict}"
            )
        if not (gate_state.shacl_ok and gate_state.h1_ok):
            raise PermissionError(
                f"Blocked tool execution for {gate_state.task_id}: upstream gate failed"
            )
        if not gate_state.prov_sha256 or len(gate_state.prov_sha256) < 16:
            raise PermissionError(
                f"Blocked tool execution for {gate_state.task_id}: missing signed PROV-O hash"
            )

        tool_name = gate_state.authorized_payload.get("tool_name")
        if not tool_name:
            raise ValueError(f"No tool_name in authorized_payload for {gate_state.task_id}")
        if tool_name not in self._handlers:
            raise KeyError(f"Unregistered tool: {tool_name}")

        result = self._handlers[tool_name](dict(gate_state.authorized_payload))
        return {
            "status": "EXECUTED",
            "task_id": gate_state.task_id,
            "role": gate_state.role,
            "tool_name": tool_name,
            "prov_sha256": gate_state.prov_sha256,
            "result": result,
        }
