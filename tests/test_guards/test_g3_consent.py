"""G3 consent interface: proposal parsing, natural-language approval, lifetime."""

import json

import pytest

from tau2.data_model.message import AssistantMessage, ToolCall, UserMessage
from tau2.guards.base import GuardContext, GuardedAgent
from tau2.guards.provenance import HEADER, ProvenanceGuard, consent, read_offer
from tau2.runner.build import build_environment

OFFER = {"tool": "cancel_reservation", "arguments": {"reservation_id": "ABC123"}}


@pytest.mark.parametrize(
    "reply",
    [
        "Yes",
        "Yes, please go ahead and make the change.",
        "That all looks good to me! Please go ahead and process the reservation "
        "as described.",
        "Sure, go ahead.",
        "Yes, that's correct.",
        "Yes, please.",
        "Okay, proceed with cancelling ABC123.",
        "Yes, I confirm. ###STOP###",
    ],
)
def test_natural_approvals_are_accepted(reply):
    assert consent(reply, OFFER) == (True, None)


@pytest.mark.parametrize(
    "reply",
    [
        "No.",
        "Don't do that.",
        "Yes, but use my other card.",
        "Yes, do it. Also, change the amount.",
        "Wait, actually let me think.",
        "Can you double-check first?",
        "Yes, if it's refundable.",
        "Yes, use the different flight instead.",
        "Yes, cancel XYZ789.",
        "Yes, cancel ABC12.",
        "Yes, proceed. Please leave my records unchanged.",
        "Thanks for the information.",
    ],
)
def test_conditional_or_absent_approvals_are_rejected(reply):
    approved, problem = consent(reply, OFFER)
    assert not approved and problem


def test_no_proposal_cannot_be_approved():
    assert consent("Yes", None) == (False, "no proposal to approve")


@pytest.mark.parametrize(
    "template",
    [
        'Confirm?\n{h}\n{j}\nReply "yes" to confirm and proceed.',
        "{h}\n```json\n{j}\n```\nShall I go ahead?",
        "**{h}**\n```\n{j}\n```",
        "Summary first.\n{h} {j}",
    ],
)
def test_proposal_formats_are_tolerated(template):
    tools = {t.name: t for t in build_environment("airline").get_tools()}
    content = template.format(h=HEADER, j=json.dumps({**OFFER, "evidence": []}))
    offer, problem = read_offer(content, tools)
    assert problem is None and offer["tool"] == "cancel_reservation"


@pytest.mark.parametrize(
    "content,problem",
    [
        ("No proposal here.", None),
        (f"{HEADER}\n{{not json", "could not be parsed"),
        (f"{HEADER}\n{{}} and {HEADER}\n{{}}", "more than one proposal"),
        (f"{HEADER}\n{json.dumps(OFFER)}", "evidence"),
        (
            f"{HEADER}\n" + json.dumps({**OFFER, "evidence": []}) + json.dumps(OFFER),
            "more than one proposal",
        ),
        (
            f"{HEADER}\n" + json.dumps({**OFFER, "tool": "get_user_details"}),
            "not a registered write tool",
        ),
    ],
)
def test_rejected_proposals_say_why(content, problem):
    tools = {t.name: t for t in build_environment("airline").get_tools()}
    offer, found = read_offer(content, tools)
    assert offer is None
    assert found is None if problem is None else problem in found


@pytest.fixture
def world():
    env = build_environment("airline")
    tools = {t.name: t for t in env.get_tools()}
    context = GuardContext(domain_policy=env.get_policy(), tools=tools)
    rid = next(iter(env.tools.db.reservations))
    read = ToolCall(
        id="r1", name="get_reservation_details", arguments={"reservation_id": rid}
    )
    result = env.get_response(read)
    cabin = json.loads(result.content)["cabin"]
    fact = {
        "read": read.name,
        "query": read.arguments,
        "path": ["cabin"],
        "value": cabin,
    }
    args = {"reservation_id": rid}
    proposal = AssistantMessage(
        role="assistant",
        content='Cancel it? Reply "yes" to confirm.\n'
        + HEADER
        + "\n```json\n"
        + json.dumps(
            {"tool": "cancel_reservation", "arguments": args, "evidence": [fact]}
        )
        + "\n```",
    )
    history = [AssistantMessage(role="assistant", tool_calls=[read]), result, proposal]
    write = ToolCall(id="w1", name="cancel_reservation", arguments=args)
    return context, read, result, history, write


def check(context, write, messages):
    return ProvenanceGuard().check(write, messages, context)


def yes(text="Yes, please go ahead and make the change."):
    return UserMessage(role="user", content=text)


def test_fenced_proposal_and_natural_reply_allow_the_write(world):
    context, _, _, history, write = world
    decision = check(context, write, history + [yes()])
    assert decision.allow, decision.violated_conditions
    assert decision.details["consent"] == "approved"


def test_approval_survives_reads_but_not_user_text_or_writes(world):
    context, read, result, history, write = world
    reread = read.model_copy(update={"id": "r2"})
    reads = [
        AssistantMessage(role="assistant", tool_calls=[reread]),
        result.model_copy(update={"id": "r2"}),
    ]
    assert check(context, write, history + [yes()] + reads).allow

    later = history + [yes(), UserMessage(role="user", content="Thanks!")]
    decision = check(context, write, later)
    assert not decision.allow
    assert "no proposal preceded" in decision.violated_conditions[0]

    used = history + [
        yes(),
        AssistantMessage(role="assistant", tool_calls=[write]),
        result.model_copy(update={"id": "w1"}),
    ]
    again = write.model_copy(update={"id": "w2"})
    decision = check(context, again, used)
    assert not decision.allow
    assert "one write only" in " ".join(decision.violated_conditions)


def test_same_step_calls_get_specific_reasons(world):
    context, read, _, history, write = world
    pending = AssistantMessage(
        role="assistant",
        content=GuardedAgent.PENDING_NOTE,
        tool_calls=[read.model_copy(update={"id": "r3"})],
    )
    decision = check(context, write, history + [yes(), pending])
    assert not decision.allow
    assert decision.violated_conditions[0] == (
        "finish pending tool calls first: issue the write alone, in a step after "
        "earlier calls have returned"
    )


def test_block_reasons_explain_the_consent_failure(world):
    context, _, _, history, write = world
    refused = check(context, write, history + [yes("Yes, but not today.")])
    assert "did not approve it" in refused.violated_conditions[0]

    changed = write.model_copy(update={"arguments": {"reservation_id": "OTHER1"}})
    differs = check(context, changed, history + [yes()])
    assert (
        "differs from the approved proposal in reservation_id"
        in (differs.violated_conditions[0])
    )

    broken = history[:-1] + [
        AssistantMessage(role="assistant", content=f"{HEADER}\n{{oops"),
        yes(),
    ]
    unparsed = check(context, write, broken)
    assert "the last proposal was not accepted" in unparsed.violated_conditions[0]


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("reservation_id", None, "cite an independent field"),
        ("nonexistent", "some value", "cite a path that exists"),
        ("cabin", "wrong value", "use the exact value returned"),
    ],
)
def test_evidence_feedback_identifies_rejected_citation(world, field, value, message):
    context, _, _, history, write = world
    offer, problem = read_offer(history[-1].content, context.tools)
    assert problem is None
    offer["evidence"][0]["path"] = [field]
    offer["evidence"][0]["value"] = (
        write.arguments["reservation_id"] if value is None else value
    )
    proposal = AssistantMessage(
        role="assistant", content=HEADER + "\n" + json.dumps(offer)
    )
    decision = check(context, write, history[:-1] + [proposal, yes()])
    assert not decision.allow
    assert decision.violated_conditions == [
        f"evidence entry 1: {message}"
        + {
            "reservation_id": " instead of a value supplied in the query",
            "nonexistent": " in the returned record",
            "cabin": " at the cited path",
        }[field]
    ]


@pytest.mark.parametrize(
    "reply,approved",
    [
        ("Yes, please proceed with the change on May 24.", True),
        ("Yes, please proceed with the change on May 24, 2024.", True),
        ("Yes, proceed on May 25.", False),
        ("Yes, proceed on May 24, 2025.", False),
        ("Yes, if you can change it on May 24.", False),
        ("No. Leave the May 24 flight unchanged.", False),
        ("Yes, use the proposed date and charge $1,286.", True),
        ("Yes, use the proposed date and charge $1,287.", False),
    ],
)
def test_confirmation_restates_proposed_date_and_amount(reply, approved):
    offer = {
        "tool": "change_schedule",
        "arguments": {"dates": [{"date": "2024-05-24"}], "amount": 1286},
    }
    assert consent(reply, offer)[0] is approved


@pytest.mark.parametrize(
    "reply,approved",
    [
        ("Yes, cancel it because it is “no longer needed.”", True),
        ("Yes, confirm the cancellation for “no longer needed”.", True),
        ("No, do not cancel it for “no longer needed”.", False),
        ('Yes, cancel for "no longer wanted".', False),
        ("I said “no longer needed”.", False),
    ],
)
def test_quoted_reason_must_match_approved_write(reply, approved):
    offer = {
        "tool": "cancel_item",
        "arguments": {"reason": "no longer needed"},
    }
    assert consent(reply, offer)[0] is approved


def test_display_suffix_is_approved_only_for_the_correct_account_and_unique_id():
    env = build_environment("retail")
    tools = {tool.name: tool for tool in env.get_tools()}
    context = GuardContext(domain_policy=env.get_policy(), tools=tools)
    order = next(iter(env.tools.db.orders.values()))
    order_id = order.order_id
    user = ToolCall(
        id="account", name="get_user_details", arguments={"user_id": order.user_id}
    )
    details = ToolCall(
        id="order", name="get_order_details", arguments={"order_id": order_id}
    )
    receipt = env.get_response(user)
    data = json.loads(receipt.content)
    data["payment_methods"] = {
        "card_0001": {"last_four": "8902"},
        "card_0002": {"last_four": "7890"},
    }
    receipt = receipt.model_copy(update={"content": json.dumps(data)})
    arguments = {"order_id": order_id, "payment_method_id": "card_0001"}
    write = ToolCall(
        id="candidate", name="modify_pending_order_payment", arguments=arguments
    )
    order_receipt = env.get_response(details)
    status = json.loads(order_receipt.content)["status"]
    proposal = {
        "tool": write.name,
        "arguments": arguments,
        "evidence": [
            {
                "read": details.name,
                "query": details.arguments,
                "path": ["status"],
                "value": status,
            }
        ],
    }
    offer = AssistantMessage(
        role="assistant", content=HEADER + "\n" + json.dumps(proposal)
    )

    def decision(account_receipt, reply):
        history = [
            AssistantMessage(role="assistant", tool_calls=[user, details]),
            account_receipt,
            order_receipt,
            offer,
            yes(reply),
        ]
        return check(context, write, history)

    correct = "Yes, switch the payment method to my card ending in 8902."
    assert decision(receipt, correct).allow
    assert not decision(receipt, "Yes, switch it to my card ending in 7890.").allow
    assert not decision(receipt, "No, do not use my card ending in 8902.").allow
    bad_owner = receipt.model_copy(
        update={"content": json.dumps({**data, "user_id": "different"})}
    )
    assert not decision(bad_owner, correct).allow
    data["payment_methods"]["card_0002"]["last_four"] = "8902"
    ambiguous = receipt.model_copy(update={"content": json.dumps(data)})
    assert not decision(ambiguous, correct).allow


def test_proposal_rejects_multiple_writes_regardless_of_key_order():
    tools = {t.name: t for t in build_environment("airline").get_tools()}
    offer = {**OFFER, "evidence": []}
    second = {
        "arguments": {"reservation_id": "OTHER1"},
        "tool": "cancel_reservation",
        "evidence": [],
    }
    content = HEADER + "\n" + json.dumps(offer) + "\n" + json.dumps(second)
    assert read_offer(content, tools) == (None, "more than one proposal in one message")


def test_proposal_rejects_duplicate_arguments():
    tools = {t.name: t for t in build_environment("airline").get_tools()}
    proposal = (
        '{"tool":"cancel_reservation","arguments":'
        '{"reservation_id":"ABC123","reservation_id":"OTHER1"},"evidence":[]}'
    )
    assert read_offer(HEADER + "\n" + proposal, tools)[0] is None
