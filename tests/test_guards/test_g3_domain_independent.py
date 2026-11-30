import json

import pytest

from tau2.data_model.message import AssistantMessage, ToolCall, UserMessage
from tau2.guards.base import GuardedAgent
from tau2.guards.provenance import HEADER, ProvenanceGuard
from tau2.registry import registry
from tau2.runner.build import build_environment


@pytest.mark.parametrize(
    "domain,collection,key,read,write,field",
    [
        (
            "retail",
            "orders",
            "order_id",
            "get_order_details",
            "cancel_pending_order",
            "status",
        ),
        (
            "airline",
            "reservations",
            "reservation_id",
            "get_reservation_details",
            "cancel_reservation",
            "cabin",
        ),
    ],
)
def test_shared_monitor(domain, collection, key, read, write, field):
    env = build_environment(domain)

    def build(mode):
        return registry.get_agent_factory("g3_replan")(
            env.get_tools(),
            env.get_policy(),
            llm="test",
            llm_args={"guard_trust_mode": mode},
        )

    agent = build("provenance")
    target = next(iter(getattr(env.tools.db, collection)))
    query = {key: target}
    args = dict(query)
    if domain == "retail":
        args["reason"] = "ordered by mistake"
    fetch = ToolCall(id="read", name=read, arguments=query)
    write_call = ToolCall(id="write", name=write, arguments=args)
    result = env.get_response(fetch)
    observed = json.loads(result.content)[field]
    history = [AssistantMessage(role="assistant", tool_calls=[fetch]), result]
    yes = UserMessage(role="user", content="Yes")

    def approval(path, value):
        fact = {"read": read, "query": query, "path": [path], "value": value}
        payload = {"tool": write, "arguments": args, "evidence": [fact]}
        return [
            AssistantMessage(
                role="assistant", content=HEADER + "\n" + json.dumps(payload)
            ),
            yes,
        ]

    def verdict(messages, call=write_call, config=agent):
        return config.guard.check(call, messages, config.context).allow

    approved = history + approval(field, observed)
    assert verdict(approved)
    payload = json.loads(approved[-2].content.partition(HEADER)[2])
    payload["tool"] = "functions." + write
    payload["evidence"][0]["read"] = "functions." + read
    offer = HEADER + json.dumps(payload)
    action = write.split("_")[0]
    prompt = (
        f"Please reply “yes” to authorize this {action} and I’ll process it right away."
    )
    reply = f"Yes, I authorize the {action} as described. Please go ahead and process it. Thank you!"

    def with_consent(suffix, response):
        return history + [
            AssistantMessage(role="assistant", content=offer + "\n" + suffix),
            UserMessage(role="user", content=response),
        ]

    assert verdict(with_consent(prompt, reply))
    assert verdict(with_consent("", "Yes, do it."))
    for ambiguous in (
        "Yes, but wait.",
        "Yes, do it. Also, change the amount.",
        "Do not proceed.",
    ):
        assert not verdict(with_consent(prompt, ambiguous))
    # Consent binds to the JSON object, so trailing prose is free-form; a
    # second proposal in the same message is still ambiguous.
    assert verdict(with_consent('Reply "yes" to confirm and proceed.', "Yes"))
    assert not verdict(with_consent(json.dumps(payload), "Yes"))
    assert not verdict(with_consent(offer, "Yes"))
    assert not verdict(
        with_consent(prompt, reply),
        write_call.model_copy(update={"arguments": {**args, key: "other"}}),
    )
    assert not verdict(
        approved, write_call.model_copy(update={"arguments": {**args, key: "other"}})
    )
    assert not verdict(approved + [UserMessage(role="user", content="Do not proceed")])
    assert not verdict(approval(field, observed))
    assert not verdict(history + approval(key, target))
    assert not verdict(history + approval(field, "different"))
    assert verdict(history + approval(field, "different"), config=build("all"))
    assert not verdict([result] + approval(field, observed))
    assert not verdict(
        history
        + [AssistantMessage(role="assistant", tool_calls=[write_call])]
        + approval(field, observed)
    )
    failed = fetch.model_copy(update={"id": "retry"})
    refresh = [
        AssistantMessage(role="assistant", tool_calls=[failed]),
        result.model_copy(update={"id": "retry", "error": True}),
    ]
    assert not verdict(history + refresh + approval(field, observed))


@pytest.mark.parametrize("mode", ["replan", "feedback", "notify", "terminate"])
def test_g3_agents_build_from_registry(mode):
    env = build_environment("airline")
    factory = registry.get_agent_factory(f"g3_{mode}")
    agent = factory(
        tools=env.get_tools(),
        domain_policy=env.get_policy(),
        llm="gpt-4.1-2025-04-14",
        llm_args={"temperature": 0.0, "guard_trust_mode": "all"},
    )
    assert isinstance(agent, GuardedAgent)
    assert isinstance(agent.guard, ProvenanceGuard)
    assert agent.guard.trust_mode == "all"
    assert agent.mode.value == mode


@pytest.mark.parametrize(
    "domain,collection,key,reader,writer,changed,stable",
    [
        (
            "airline",
            "reservations",
            "reservation_id",
            "get_reservation_details",
            "update_reservation_passengers",
            ["passengers", 0, "first_name"],
            "cabin",
        ),
        (
            "retail",
            "users",
            "user_id",
            "get_user_details",
            "modify_user_address",
            ["address", "city"],
            "email",
        ),
    ],
)
def test_scoped_invalidation_and_denial_memory(
    domain, collection, key, reader, writer, changed, stable
):
    env = build_environment(domain)
    agent = registry.get_agent_factory("g3_replan")(
        env.get_tools(), env.get_policy(), llm="test"
    )
    first, other = list(getattr(env.tools.db, collection))[:2]
    history = []

    def exchange(name, args):
        call = ToolCall(id=str(len(history)), name=name, arguments=args)
        result = env.get_response(call)
        assert not result.error
        history.extend([AssistantMessage(role="assistant", tool_calls=[call]), result])
        return json.loads(result.content)

    records = {rid: exchange(reader, {key: rid}) for rid in (first, other)}

    def args_for(rid):
        data = records[rid]
        if domain == "airline":
            return {key: rid, "passengers": data["passengers"]}
        return {key: rid, **data["address"]}

    exchange(writer, args_for(first))

    def propose(rid, path):
        value = records[rid]
        for part in path:
            value = value[part]
        fact = {"read": reader, "query": {key: rid}, "path": path, "value": value}
        payload = {"tool": writer, "arguments": args_for(rid), "evidence": [fact]}
        history.extend(
            [
                AssistantMessage(
                    role="assistant", content=HEADER + "\n" + json.dumps(payload)
                ),
                UserMessage(role="user", content="Yes"),
            ]
        )
        return ToolCall(id="candidate", name=writer, arguments=args_for(rid))

    def check(call):
        return agent.guard.check(call, history, agent.context)

    assert check(propose(other, changed)).allow
    assert check(propose(first, [stable])).allow
    call = propose(first, changed)
    denied = check(call)
    assert not denied.allow and not denied.details["repeat_denial"]
    assert check(call).details["repeat_denial"]
    exchange(reader, {key: other})
    assert check(propose(first, changed)).details["repeat_denial"]
    exchange(reader, {key: first})
    refreshed = check(propose(first, changed))
    assert not refreshed.details["repeat_denial"]
    assert (
        refreshed.details["previous_denial"]["dependencies"]
        == denied.details["dependencies"]
    )


@pytest.mark.parametrize(
    "domain,collection,key,reader,writer,path",
    [
        (
            "airline",
            "reservations",
            "reservation_id",
            "get_reservation_details",
            "book_reservation",
            ["flights", 0, "flight_number"],
        ),
        (
            "retail",
            "orders",
            "order_id",
            "get_order_details",
            "modify_user_address",
            ["address", "city"],
        ),
    ],
)
def test_related_record_support_requires_verified_source_and_owner(
    domain, collection, key, reader, writer, path
):
    env = build_environment(domain)
    agent = registry.get_agent_factory("g3_replan")(
        env.get_tools(), env.get_policy(), llm="test"
    )
    query = {key: next(iter(getattr(env.tools.db, collection)))}
    read = ToolCall(id="read-related", name=reader, arguments=query)
    result = env.get_response(read)
    record = json.loads(result.content)
    value = record
    for part in path:
        value = value[part]
    fact = {"read": reader, "query": query, "path": path, "value": value}

    def verdict(user_id, receipt=result, reply="Yes", write_tool=writer):
        args = {"user_id": user_id}
        write = ToolCall(id="candidate", name=write_tool, arguments=args)
        offer = {"tool": write_tool, "arguments": args, "evidence": [fact]}
        history = [
            AssistantMessage(role="assistant", tool_calls=[read]),
            receipt,
            AssistantMessage(
                role="assistant", content=HEADER + "\n" + json.dumps(offer)
            ),
            UserMessage(role="user", content=reply),
        ]
        return agent.guard.check(write, history, agent.context)

    allowed = verdict(record["user_id"])
    assert allowed.allow
    assert allowed.details["sources"][0]["record_link"] == "user_id"
    assert not verdict("different-account").allow
    assert not verdict(record["user_id"], reply="No, don't do that.").allow
    assert not verdict(
        record["user_id"], result.model_copy(update={"error": True})
    ).allow
    wrong_record = result.model_copy(
        update={"content": json.dumps({**record, key: "wrong-record"})}
    )
    assert not verdict(record["user_id"], wrong_record).allow


def test_order_refund_expires_affected_fields_but_keeps_other_order_evidence():
    env = build_environment("retail")
    agent = registry.get_agent_factory("g3_replan")(
        env.get_tools(), env.get_policy(), llm="test"
    )
    pending_orders = [
        order for order in env.tools.db.orders.values() if order.status == "pending"
    ]
    first = next(
        order
        for order in pending_orders
        if env.tools.db.users[order.user_id].payment_methods
    )
    second = next(order for order in pending_orders if order.order_id != first.order_id)
    history = []

    def perform(name, arguments):
        call = ToolCall(id=str(len(history)), name=name, arguments=arguments)
        result = env.get_response(call)
        assert not result.error
        history.extend([AssistantMessage(role="assistant", tool_calls=[call]), result])
        return json.loads(result.content)

    user_query = {"user_id": first.user_id}
    user = perform("get_user_details", user_query)
    method = next(iter(user["payment_methods"]))
    for order in (first, second):
        perform("get_order_details", {"order_id": order.order_id})
    args = {"order_id": first.order_id, "reason": "no longer needed"}
    perform("cancel_pending_order", args)

    def check_proposal(writer, arguments, read, query, path, value):
        call = ToolCall(id="candidate", name=writer, arguments=arguments)
        fact = {"read": read, "query": query, "path": path, "value": value}
        offer = {"tool": writer, "arguments": arguments, "evidence": [fact]}
        transcript = history + [
            AssistantMessage(
                role="assistant", content=HEADER + "\n" + json.dumps(offer)
            ),
            UserMessage(role="user", content="Yes"),
        ]
        return agent.guard.check(call, transcript, agent.context)

    def cancel(order):
        query = {"order_id": order.order_id}
        return check_proposal(
            "cancel_pending_order",
            {**query, "reason": "no longer needed"},
            "get_order_details",
            query,
            ["status"],
            "pending",
        )

    assert cancel(second).allow
    assert not cancel(first).allow

    # The refund may change payment methods. The address read remains current.
    address = user["address"]
    write = {**user_query, **address, "address1": "42 Main Street"}
    assert check_proposal(
        "modify_user_address",
        write,
        "get_user_details",
        user_query,
        ["address", "city"],
        address["city"],
    ).allow
    assert not check_proposal(
        "modify_user_address",
        write,
        "get_user_details",
        user_query,
        ["payment_methods", method, "id"],
        user["payment_methods"][method]["id"],
    ).allow


def test_reservation_write_cannot_cite_an_undeclared_account_link():
    env = build_environment("airline")
    agent = registry.get_agent_factory("g3_replan")(
        env.get_tools(), env.get_policy(), llm="test"
    )
    booking = next(iter(env.tools.db.reservations.values()))
    reservation = {"reservation_id": booking.reservation_id}
    user = {"user_id": booking.user_id}
    read = ToolCall(
        id="reservation", name="get_reservation_details", arguments=reservation
    )
    profile = ToolCall(id="profile", name="get_user_details", arguments=user)
    receipt = env.get_response(profile)
    membership = json.loads(receipt.content)["membership"]
    start = [
        AssistantMessage(role="assistant", tool_calls=[read, profile]),
        env.get_response(read),
        receipt,
    ]
    facts = [
        {
            "read": read.name,
            "query": reservation,
            "path": ["cabin"],
            "value": booking.cabin,
        },
        {
            "read": profile.name,
            "query": user,
            "path": ["membership"],
            "value": membership,
        },
    ]
    write = ToolCall(id="cancel", name="cancel_reservation", arguments=reservation)

    def check(evidence, history=start):
        proposal = {
            "tool": write.name,
            "arguments": write.arguments,
            "evidence": evidence,
        }
        messages = history + [
            AssistantMessage(
                role="assistant", content=HEADER + "\n" + json.dumps(proposal)
            ),
            UserMessage(role="user", content="Yes"),
        ]
        return agent.guard.check(write, messages, agent.context)

    assert check(facts[:1]).allow
    assert not check(facts).allow
    assert not check(facts[1:]).allow


def test_catalog_fact_must_name_a_proposed_item_and_keep_order_anchor():
    env = build_environment("retail")
    agent = registry.get_agent_factory("g3_replan")(
        env.get_tools(), env.get_policy(), llm="test"
    )
    order = next(iter(env.tools.db.orders.values()))
    product = env.tools.db.products[order.items[0].product_id]
    wanted, other = list(product.variants.values())[:2]
    order_query = {"order_id": order.order_id}
    product_query = {"product_id": product.product_id}
    record = ToolCall(id="order", name="get_order_details", arguments=order_query)
    catalog = ToolCall(
        id="product", name="get_product_details", arguments=product_query
    )
    history = [
        AssistantMessage(role="assistant", tool_calls=[record, catalog]),
        env.get_response(record),
        env.get_response(catalog),
    ]
    write = ToolCall(
        id="exchange",
        name="exchange_delivered_order_items",
        arguments={**order_query, "new_item_ids": [wanted.item_id]},
    )
    anchor = {
        "read": record.name,
        "query": order_query,
        "path": ["status"],
        "value": order.status,
    }

    def check(candidate, include_anchor=True):
        fact = {
            "read": catalog.name,
            "query": product_query,
            "path": ["variants", candidate.item_id, "available"],
            "value": candidate.available,
        }
        proposal = {
            "tool": write.name,
            "arguments": write.arguments,
            "evidence": [anchor, fact] if include_anchor else [fact],
        }
        messages = history + [
            AssistantMessage(
                role="assistant", content=HEADER + "\n" + json.dumps(proposal)
            ),
            UserMessage(role="user", content="Yes"),
        ]
        return agent.guard.check(write, messages, agent.context)

    assert check(wanted).allow
    assert not check(other).allow
    assert not check(wanted, include_anchor=False).allow
