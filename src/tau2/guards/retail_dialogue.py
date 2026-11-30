"""Bind retail consent to one exact, user-visible write proposal."""

import json

from tau2.data_model.message import AssistantMessage, Message, ToolCall, UserMessage
from tau2.guards.consent import confirms_write, read_proposal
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


def confirmed_action(transcript: list[Message], call: ToolCall) -> bool:
    """Require approval of the latest exact proposal and consume it on a write."""
    previous = None
    approved = False
    for message in transcript:
        if isinstance(message, UserMessage):
            reply = (message.content or "").strip().replace("’", "'")
            approved = bool(
                not message.tool_calls
                and confirms_write(reply, call.name, call.arguments)
                and previous is not None
                and json.dumps(previous, sort_keys=True)
                == json.dumps(
                    {"name": call.name, "arguments": call.arguments}, sort_keys=True
                )
            )
            previous = None
        elif isinstance(message, AssistantMessage):
            if message.content and message.content.strip():
                previous = (
                    read_proposal(message.content, PROPOSAL_HEADER, "name")
                    if not message.tool_calls
                    else None
                )
                if previous and previous["name"].startswith("functions."):
                    previous["name"] = previous["name"].removeprefix("functions.")
                approved = False
            if any(c.name in WRITE_TOOLS for c in message.tool_calls or []):
                previous = None
                approved = False
    return approved
