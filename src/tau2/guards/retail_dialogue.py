"""Bind retail consent to one exact, user-visible write proposal."""

import json
import re

from tau2.data_model.message import AssistantMessage, Message, ToolCall, UserMessage
from tau2.guards.retail_evidence import WRITE_TOOLS

PROPOSAL_HEADER = "Please confirm this retail action:"
CONFIRMATION_INSTRUCTION = (
    "\n\n## Retail write confirmation format\n"
    "Gather the policy evidence first. Ask for confirmation in a separate message "
    "before issuing each write. Use exactly two lines. On line one write "
    f"'{PROPOSAL_HEADER}'. On line two put one JSON object with keys "
    '"name" (the tool name) and "arguments" (the exact arguments for the proposed '
    "tool call). Do not use a code fence or additional prose in that message. "
    "Wait for the customer to explicitly confirm. If they revise any detail, "
    "show a new proposal and wait for a new confirmation."
)
_CONFIRMATION = re.compile(
    r"(?:yes|confirmed|i confirm|sure|absolutely|go ahead|please proceed)"
    r"(?:(?:[\s,.!]+)(?:please|go ahead|proceed|i confirm|i agree|"
    r"that's correct|that is correct|do it|sounds good|thank you|thanks))*[\s.!]*",
    re.IGNORECASE,
)


def _unique_fields(pairs: list[tuple[str, object]]) -> dict:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate field in proposed action")
    return fields


def _parse_proposal(content: str) -> dict | None:
    lines = content.strip().splitlines()
    if len(lines) != 2 or lines[0].strip().casefold() != PROPOSAL_HEADER.casefold():
        return None
    try:
        value = json.loads(lines[1], object_pairs_hook=_unique_fields)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def confirmed_action(transcript: list[Message], call: ToolCall) -> bool:
    """Require approval of the latest exact proposal and consume it on a write."""
    previous = None
    approved = False
    for message in transcript:
        if isinstance(message, UserMessage):
            reply = (message.content or "").strip().replace("’", "'")
            approved = bool(
                _CONFIRMATION.fullmatch(reply)
                and previous == {"name": call.name, "arguments": call.arguments}
            )
            previous = None
        elif isinstance(message, AssistantMessage):
            if message.content and message.content.strip():
                previous = (
                    _parse_proposal(message.content) if not message.tool_calls else None
                )
                approved = False
            if any(c.name in WRITE_TOOLS for c in message.tool_calls or []):
                previous = None
                approved = False
    return approved
