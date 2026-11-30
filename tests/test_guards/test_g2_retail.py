"""Offline coverage for the seven retail write rules and the G2 wrapper."""

import json

import pytest

from tau2.data_model.message import AssistantMessage, ToolCall, UserMessage
from tau2.domains.retail.data_model import RetailDB
from tau2.domains.retail.environment import get_environment
from tau2.guards.base import GuardContext, is_mutating_tool
from tau2.guards.factory import G2_AGENT_FACTORIES
from tau2.guards.offline_eval import Attempt, run_rules
from tau2.guards.retail_dialogue import PROPOSAL_HEADER
from tau2.guards.retail_rules import ARGUMENT_MODELS, RetailRuleGuard

ADDRESS = {
    "address1": "15 Cedar Street",
    "address2": "",
    "city": "Ann Arbor",
    "state": "MI",
    "country": "USA",
    "zip": "48104",
}
NEW_ADDRESS = {**ADDRESS, "address1": "17 Cedar Street"}
USER_ID = "fixture-customer"
EMAIL = "customer@example.test"
ORIGINAL = "credit_card_original"
NEW_CARD = "credit_card_replacement"
GIFT = "gift_card_fixture"


def card(card_id):
    return {
        "id": card_id,
        "source": "credit_card",
        "brand": "visa",
        "last_four": "1234",
    }


@pytest.fixture
def env():
    product = {
        "name": "Shirt",
        "product_id": "shirt",
        "variants": {
            "red": {
                "item_id": "red",
                "options": {"color": "red"},
                "available": True,
                "price": 20,
            },
            "blue": {
                "item_id": "blue",
                "options": {"color": "blue"},
                "available": True,
                "price": 25,
            },
            "green": {
                "item_id": "green",
                "options": {"color": "green"},
                "available": False,
                "price": 30,
            },
        },
    }
    order = {
        "user_id": USER_ID,
        "address": ADDRESS,
        "items": [
            {
                "name": "Shirt",
                "product_id": "shirt",
                "item_id": "red",
                "price": 20,
                "options": {"color": "red"},
            }
        ],
        "fulfillments": [],
        "payment_history": [
            {
                "transaction_type": "payment",
                "payment_method_id": ORIGINAL,
                "amount": 20,
            },
        ],
    }
    return get_environment(
        RetailDB.model_validate(
            {
                "products": {"shirt": product},
                "orders": {
                    "#W1": {**order, "order_id": "#W1", "status": "pending"},
                    "#W2": {**order, "order_id": "#W2", "status": "delivered"},
                },
                "users": {
                    USER_ID: {
                        "user_id": USER_ID,
                        "name": {"first_name": "Casey", "last_name": "Customer"},
                        "email": EMAIL,
                        "address": ADDRESS,
                        "orders": ["#W1", "#W2"],
                        "payment_methods": {
                            ORIGINAL: card(ORIGINAL),
                            NEW_CARD: card(NEW_CARD),
                            GIFT: {"id": GIFT, "source": "gift_card", "balance": 2},
                        },
                    }
                },
            }
        )
    )


def proposal(call):
    return AssistantMessage(
        role="assistant",
        content=PROPOSAL_HEADER
        + "\n"
        + json.dumps({"name": call.name, "arguments": call.arguments}),
    )


def history(env, call, *, consent="Yes, please go ahead.", lookup="email"):
    messages = []
    if lookup == "email":
        messages.append(UserMessage(role="user", content=f"My email is {EMAIL}."))
        reads = [("find_user_id_by_email", {"email": EMAIL})]
    elif lookup == "name":
        messages.append(
            UserMessage(role="user", content="I am Casey Customer. ZIP 48104.")
        )
        reads = [
            (
                "find_user_id_by_name_zip",
                {
                    "first_name": "Casey",
                    "last_name": "Customer",
                    "zip": "48104",
                },
            )
        ]
    else:
        messages.append(UserMessage(role="user", content=f"My user ID is {USER_ID}."))
        reads = (
            [("find_user_id_by_email", {"email": EMAIL})]
            if lookup == "unsupplied"
            else []
        )
    reads.extend(
        [
            ("get_user_details", {"user_id": USER_ID}),
            ("get_product_details", {"product_id": "shirt"}),
        ]
    )
    if "order_id" in call.arguments:
        reads.append(("get_order_details", {"order_id": call.arguments["order_id"]}))
    for i, (name, arguments) in enumerate(reads):
        read = ToolCall(name=name, arguments=arguments, id=f"read-{i}")
        messages.extend(
            [
                AssistantMessage(role="assistant", tool_calls=[read]),
                env.get_response(read),
            ]
        )
    messages.extend(
        [
            proposal(call),
            UserMessage(role="user", content=consent),
        ]
    )
    return messages


def verdict(env, call, messages):
    return RetailRuleGuard().check(call, messages, GuardContext(env.get_policy()))


@pytest.mark.parametrize(
    "tool, arguments",
    [
        ("cancel_pending_order", {"order_id": "#W1", "reason": "no longer needed"}),
        ("modify_pending_order_address", {"order_id": "#W1", **NEW_ADDRESS}),
        (
            "modify_pending_order_payment",
            {"order_id": "#W1", "payment_method_id": NEW_CARD},
        ),
        (
            "modify_pending_order_items",
            {
                "order_id": "#W1",
                "item_ids": ["red"],
                "new_item_ids": ["blue"],
                "payment_method_id": NEW_CARD,
            },
        ),
        (
            "return_delivered_order_items",
            {
                "order_id": "#W2",
                "item_ids": ["red"],
                "payment_method_id": ORIGINAL,
            },
        ),
        (
            "exchange_delivered_order_items",
            {
                "order_id": "#W2",
                "item_ids": ["red"],
                "new_item_ids": ["blue"],
                "payment_method_id": NEW_CARD,
            },
        ),
        ("modify_user_address", {"user_id": USER_ID, **NEW_ADDRESS}),
    ],
)
def test_all_retail_writes_require_consent_and_accept_valid_calls(env, tool, arguments):
    call = ToolCall(id="write", name=tool, arguments=arguments)
    messages = history(env, call)
    decision = verdict(env, call, messages)
    assert decision.allow, decision.violated_conditions
    assert not verdict(env, call, messages[:-1]).allow
    assert not verdict(
        env, call, history(env, call, consent="No, please keep it.")
    ).allow
    assert not env.get_response(call).error


@pytest.mark.parametrize(
    "tool, arguments, expected",
    [
        (
            "cancel_pending_order",
            {"order_id": "#W2", "reason": "no longer needed"},
            "order status is pending",
        ),
        (
            "cancel_pending_order",
            {"order_id": "#W1", "reason": "travel plans"},
            "valid retail tool arguments",
        ),
        (
            "return_delivered_order_items",
            {
                "order_id": "#W2",
                "item_ids": ["red"],
                "payment_method_id": NEW_CARD,
            },
            "refund goes to the original payment method or a customer's gift card",
        ),
        (
            "return_delivered_order_items",
            {
                "order_id": "#W2",
                "item_ids": ["red", "red"],
                "payment_method_id": ORIGINAL,
            },
            "requested items and quantities are in the order",
        ),
        (
            "exchange_delivered_order_items",
            {
                "order_id": "#W2",
                "item_ids": ["red"],
                "new_item_ids": ["green"],
                "payment_method_id": NEW_CARD,
            },
            "replacements are available different variants of the same product",
        ),
        (
            "modify_pending_order_items",
            {
                "order_id": "#W1",
                "item_ids": ["red"],
                "new_item_ids": ["blue"],
                "payment_method_id": GIFT,
            },
            "gift card covers the payable amount",
        ),
        (
            "modify_pending_order_payment",
            {
                "order_id": "#W1",
                "payment_method_id": ORIGINAL,
            },
            "replacement payment method differs from the original",
        ),
        (
            "modify_pending_order_payment",
            {
                "order_id": "#W1",
                "payment_method_id": GIFT,
            },
            "gift card covers the payable amount",
        ),
        (
            "modify_user_address",
            {"user_id": "another-customer", **NEW_ADDRESS},
            "account belongs to the identified customer",
        ),
    ],
)
def test_independent_retail_business_predicates(env, tool, arguments, expected):
    call = ToolCall(name=tool, arguments=arguments)
    assert expected in verdict(env, call, history(env, call)).violated_conditions


def test_identity_lookup_and_order_ownership(env):
    call = ToolCall(
        name="cancel_pending_order",
        arguments={
            "order_id": "#W1",
            "reason": "ordered by mistake",
        },
    )
    assert verdict(env, call, history(env, call, lookup="name")).allow
    assert not verdict(env, call, history(env, call, lookup="none")).allow
    assert not verdict(env, call, history(env, call, lookup="unsupplied")).allow
    env.tools.db.orders["#W1"].user_id = "another-customer"
    decision = verdict(env, call, history(env, call))
    assert "order belongs to the identified customer" in decision.violated_conditions


def test_confirmation_is_exact_and_can_only_be_used_once(env):
    call = ToolCall(
        id="write",
        name="modify_pending_order_address",
        arguments={
            "order_id": "#W1",
            **NEW_ADDRESS,
        },
    )
    messages = history(env, call)

    payload = {"name": "functions." + call.name, "arguments": call.arguments}
    fenced = (
        PROPOSAL_HEADER
        + "\n```json\n"
        + json.dumps(payload, indent=2)
        + '\n```\nReply "yes" to confirm and proceed.'
    )
    pretty = messages[:-2] + [
        AssistantMessage(role="assistant", content=fenced),
        UserMessage(role="user", content="Yes, please go ahead and make the change."),
    ]
    assert verdict(env, call, pretty).allow
    for reply in [
        "Thanks!",
        "Yes, but wait.",
        "Please",
        "Yes, change the ZIP instead.",
    ]:
        assert not verdict(
            env, call, pretty[:-1] + [UserMessage(role="user", content=reply)]
        ).allow
    other = call.model_copy(update={"arguments": {**call.arguments, "zip": "48105"}})
    assert not verdict(env, other, pretty).allow
    assert not verdict(env, other, messages).allow
    assert not verdict(
        env, call, history(env, call, consent="Yes, but change the ZIP.")
    ).allow
    messages.extend(
        [
            AssistantMessage(role="assistant", tool_calls=[call]),
            env.get_response(call),
        ]
    )
    assert not verdict(env, call, messages).allow


def test_after_item_change_order_can_no_longer_be_modified_or_cancelled(env):
    env.tools.db.orders["#W1"].status = "pending (item modified)"
    call = ToolCall(
        name="modify_pending_order_address",
        arguments={"order_id": "#W1", **NEW_ADDRESS},
    )
    assert (
        "order status is pending"
        in verdict(env, call, history(env, call)).violated_conditions
    )


def test_factory_wrapper_and_offline_use_same_retail_rules(env, monkeypatch):
    agent = G2_AGENT_FACTORIES["g2_replan"](
        env.get_tools(),
        env.get_policy(),
        llm="test",
        llm_args={"guard_max_replans": 0},
    )
    assert isinstance(agent.guard, RetailRuleGuard)
    assert PROPOSAL_HEADER in agent.inner.system_prompt
    assert (
        set(ARGUMENT_MODELS)
        == {tool.name for tool in env.get_tools() if is_mutating_tool(tool)}
        == agent.guarded_tools
    )
    call = ToolCall(
        id="write",
        name="cancel_pending_order",
        arguments={
            "order_id": "#W1",
            "reason": "ordered by mistake",
        },
    )
    messages = history(env, call)
    attempt = Attempt("case", 0, "gold", call, messages)
    run_rules([attempt], GuardContext(env.get_policy()), repeats=2)
    assert all(v["allow"] for v in attempt.verdicts["g2"])
    attempt.isolated_step = False
    run_rules([attempt], GuardContext(env.get_policy()))
    assert not attempt.verdicts["g2"][0]["allow"]
    candidate = AssistantMessage(
        role="assistant",
        tool_calls=[
            call,
            ToolCall(
                id="read", name="get_order_details", arguments={"order_id": "#W1"}
            ),
        ],
    )

    def propose_batch(self, incoming, state):
        state.messages.append(candidate)
        return candidate, state

    monkeypatch.setattr(type(agent.inner), "generate_next_message", propose_batch)
    message, _ = agent.generate_next_message(
        messages[-1], agent.get_init_state(messages[:-1])
    )
    assert not message.tool_calls
    assert message.raw_data["guard"]["decisions"][0]["allow"] is False
    assert (
        "issue one write tool call"
        in message.raw_data["guard"]["decisions"][0]["rationale"]
    )
