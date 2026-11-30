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
