"""Reconstruct the retail facts available before one guard check."""

import json
import re
from dataclasses import dataclass, field

from pydantic import ValidationError

from tau2.data_model.message import (
    AssistantMessage,
    Message,
    MultiToolMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from tau2.domains.retail.data_model import Order, Product, User

EMAIL_LOOKUP = "find_user_id_by_email"
NAME_LOOKUP = "find_user_id_by_name_zip"
LOOKUPS = {EMAIL_LOOKUP, NAME_LOOKUP}
ORDER_WRITES = frozenset(
    {
        "cancel_pending_order",
        "modify_pending_order_address",
        "modify_pending_order_payment",
        "modify_pending_order_items",
        "return_delivered_order_items",
        "exchange_delivered_order_items",
    }
)
ACCOUNT_WRITE = "modify_user_address"
WRITE_TOOLS = ORDER_WRITES | {ACCOUNT_WRITE}


@dataclass
class RetailEvidence:
    """Facts reconstructed from matched tool results in the current conversation."""

    customer: str | None = None
    identity_conflict: bool = False
    users: dict[str, User] = field(default_factory=dict)
    orders: dict[str, Order] = field(default_factory=dict)
    products: dict[str, Product] = field(default_factory=dict)
    pending: bool = False


def _supplied(value: object, user_text: str) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    value = " ".join(value.casefold().split())
    return bool(
        re.search(rf"(?<![\w.@+\-]){re.escape(value)}(?![\w@+\-]|\.[\w])", user_text)
    )


def _lookup_supplied(call: ToolCall, user_text: str) -> bool:
    args = call.arguments
    if call.name == EMAIL_LOOKUP:
        return _supplied(args.get("email"), user_text)
    first, last = args.get("first_name"), args.get("last_name")
    return (
        isinstance(first, str)
        and isinstance(last, str)
        and _supplied(f"{first} {last}", user_text)
        and _supplied(args.get("zip"), user_text)
    )


def _store(records, model, key: str, target: object, value: object) -> None:
    if not isinstance(target, str):
        return
    records.pop(target, None)
    try:
        record = model.model_validate(value)
    except ValidationError:
        return
    if getattr(record, key) == target:
        records[target] = record


def collect_evidence(transcript: list[Message]) -> RetailEvidence:
    """Accept simulator results only when their call and record identities match."""
    evidence = RetailEvidence()
    pending: dict[str, tuple[ToolCall, bool]] = {}
    seen: set[str] = set()
    customer_messages = []
    for message in transcript:
        if isinstance(message, UserMessage) and message.content:
            customer_messages.append(" ".join(message.content.casefold().split()))
        if isinstance(message, AssistantMessage):
            for call in message.tool_calls or []:
                if call.requestor == "assistant" and call.id and call.id not in seen:
                    eligible_lookup = call.name in LOOKUPS and _lookup_supplied(
                        call, " ".join(customer_messages)
                    )
                    pending[call.id] = call, eligible_lookup
                    seen.add(call.id)
        if isinstance(message, MultiToolMessage):
            results = message.tool_messages
        elif isinstance(message, ToolMessage):
            results = [message]
        else:
            continue
        for result in results:
            if result.requestor != "assistant":
                continue
            entry = pending.pop(result.id, None)
            if entry is None:
                continue
            call, eligible_lookup = entry
            args = call.arguments
            value = None
            if not result.error:
                try:
                    value = json.loads(result.content or "null")
                except ValueError:
                    value = result.content
            if call.name in WRITE_TOOLS:
                # Payment and address writes can invalidate subsequent inputs.
                evidence.users.clear()
                if result.error:
                    evidence.orders.clear()
            if call.name in ORDER_WRITES or call.name == "get_order_details":
                _store(evidence.orders, Order, "order_id", args.get("order_id"), value)
            elif call.name in {ACCOUNT_WRITE, "get_user_details"}:
                _store(evidence.users, User, "user_id", args.get("user_id"), value)
            elif call.name == "get_product_details":
                _store(
                    evidence.products,
                    Product,
                    "product_id",
                    args.get("product_id"),
                    value,
                )
            elif eligible_lookup and isinstance(value, str) and value.strip():
                if evidence.customer is None:
                    evidence.customer = value
                elif evidence.customer != value:
                    evidence.identity_conflict = True
    evidence.pending = bool(pending)
    return evidence
