"""G3: stateful provenance guard for the airline domain (see G3.md)."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Optional

from pydantic import ValidationError

from tau2.data_model.message import Message, ToolCall
from tau2.guards.airline_rules import ARGUMENT_MODELS, AirlineChecks
from tau2.guards.base import Guard, GuardContext, GuardDecision
from tau2.guards.g3_facts import Denial, FactStore, extract_claims, to_seconds
from tau2.guards.g3_policy_airline import (
    AirlinePolicy,
    Encoder,
    Result,
    Status,
)
from tau2.guards.rule_based import AirlineRuleGuard

TRUST_MODES = ("provenance", "all")
CERTIFICATE_CONFIRMATION = ("none", "acceptance", "explicit")
POST_DENIAL = ("contested", "accept")
PROVENANCE_TOOLS = frozenset(
    {
        "cancel_reservation",
        "send_certificate",
        "update_reservation_flights",
        "update_reservation_baggages",
        "update_reservation_passengers",
    }
)
_CLOCK = re.compile(r"The current time is (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) EST\.")


def call_target(call: ToolCall) -> str:
    """The entity a write acts on, used to key the denial memory."""
    args = call.arguments
    if "reservation_id" in args:
        return f"reservation:{args['reservation_id']}"
    return f"user:{args.get('user_id')}"


class ProvenanceGuard(Guard):
    """Source-aware facts + z3 preconditions + cross-check memory.

    One instance serves one simulation (``build_agent`` creates a fresh agent
    per run). The store additionally rebuilds itself whenever a transcript is
    not an extension of what it has ingested, so state never crosses runs.
    """

    name = "g3_provenance_v1"

    def __init__(
        self,
        trust_mode: str = "provenance",
        certificate_confirmation: str = "none",
        post_denial_user_facts: str = "contested",
    ):
        if trust_mode not in TRUST_MODES:
            raise ValueError(f"trust_mode must be one of {TRUST_MODES}")
        if certificate_confirmation not in CERTIFICATE_CONFIRMATION:
            raise ValueError(
                f"certificate_confirmation must be one of {CERTIFICATE_CONFIRMATION}"
            )
        if post_denial_user_facts not in POST_DENIAL:
            raise ValueError(f"post_denial_user_facts must be one of {POST_DENIAL}")
        self.trust_mode = trust_mode
        self.certificate_confirmation = certificate_confirmation
        self.post_denial_user_facts = post_denial_user_facts
        self.store = FactStore()
        self._fallback = AirlineRuleGuard()

    def describe(self) -> dict:
        return {
            "name": self.name,
            "trust_mode": self.trust_mode,
            "certificate_confirmation": self.certificate_confirmation,
            "post_denial_user_facts": self.post_denial_user_facts,
            "provenance_tools": sorted(PROVENANCE_TOOLS),
            "fallback": {"book_reservation": self._fallback.name},
            "solver": "z3",
        }

    # ------------------------------------------------------------------ check

    def check(
        self, tool_call: ToolCall, transcript: list[Message], context: GuardContext
    ) -> GuardDecision:
        pending = self.store.sync(transcript)
        if tool_call.name not in PROVENANCE_TOOLS:
            decision = self._fallback.check(tool_call, transcript, context)
            details = dict(decision.details or {})
            details["engine"] = "g2_fallback"
            return decision.model_copy(update={"guard": self.name, "details": details})

        match = _CLOCK.search(context.domain_policy)
        now = to_seconds(match[1].replace(" ", "T")) if match else None
        schema = self._schema_problems(tool_call, context)
        if schema or now is None:
            unmet = schema or ["policy current time available"]
            return self._decision(False, unmet, {"engine": "g3_z3", "schema": unmet})

        encoder = Encoder(self.trust_mode)
        g2_checks = AirlineChecks(
            tool_call,
            transcript,
            self.store.evidence,
            datetime.fromisoformat(match[1]),
        )
        policy = AirlinePolicy(
            tool_call,
            transcript,
            self.store,
            now,
            extract_claims(transcript, now),
            encoder,
            pending,
            self.certificate_confirmation,
            g2_checks,
        )
        preconditions = policy.build()
        target = call_target(tool_call)
        contested = self._contest(encoder, tool_call.name, target)
        results = [encoder.evaluate(p) for p in preconditions]
        unmet = [r for r in results if r.status != Status.ESTABLISHED]
        conditions = [self._render(r, contested) for r in unmet]

        repeat = False
        if unmet:
            previous = self.store.denial_for(tool_call.name, target)
            repeat = previous is not None and self._no_new_evidence(previous)
            if repeat:
                conditions.insert(
                    0,
                    "previously denied: "
                    + "; ".join(previous.unmet)
                    + "; no new backend evidence since",
                )
            self._remember(tool_call.name, target, unmet, encoder)

        details = {
            "engine": "g3_z3",
            "trust_mode": self.trust_mode,
            "preconditions": [r.dump() for r in results],
            "contested": contested,
            "repeat_after_denial": repeat,
            "store_version": self.store.version,
            "store_rebuilds": self.store.rebuilds,
            "ledger": sorted(list(x) for x in self.store.ledger),
            "solver_seconds": encoder.solver_seconds,
        }
        return self._decision(not unmet, conditions, details)

    # ---------------------------------------------------------------- helpers

    def _decision(self, allow: bool, conditions: list[str], details: dict):
        return GuardDecision(
            allow=allow,
            violated_conditions=conditions,
            rationale="All preconditions established"
            if allow
            else "; ".join(conditions),
            guard=self.name,
            cost=0.0,
            details=details,
        )

    @staticmethod
    def _schema_problems(tool_call: ToolCall, context: GuardContext) -> list[str]:
        problems = []
        if tool_call.requestor != "assistant":
            problems.append("assistant tool request")
        if not context.domain_policy.startswith("# Airline Agent Policy"):
            problems.append("airline policy")
        try:
            ARGUMENT_MODELS[tool_call.name].model_validate(
                tool_call.arguments, strict=True
            )
        except ValidationError as exc:
            problems.append(
                "valid tool arguments: "
                + "; ".join(
                    f"{'.'.join(map(str, e['loc']))}: {e['msg']}"
                    for e in exc.errors(include_input=False, include_url=False)
                )
            )
        return problems

    @staticmethod
    def _render(result: Result, contested: list[str] = ()) -> str:
        if result.name.startswith("explicit confirmation") and result.hint:
            return result.hint  # G2's value-level confirmation feedback
        changed = [v for v in result.variables if v in contested]
        if changed and result.status != Status.REFUTED:
            return (
                f"{result.name} (not established; the user's "
                + ", ".join(changed)
                + " changed after an earlier denial and cannot be relied on)"
            )
        if result.status == Status.REFUTED:
            text = f"{result.name} (violated"
            if result.core:
                text += "; contradicted by " + ", ".join(result.core)
            return text + ")"
        return f"{result.name} (not established" + (
            f"; {result.hint})" if result.hint else ")"
        )

    def _contest(self, encoder: Encoder, tool: str, target: str) -> list[str]:
        """Mark user facts that changed after a denial that refuted them."""
        if self.trust_mode == "all" or self.post_denial_user_facts == "accept":
            return []
        contested = []
        for denial in self.store.denials_for_target(target):
            if denial.tool != tool:
                continue
            for name, old in denial.user_values.items():
                var = encoder.vars.get(name)
                if var is None or not var.contestable:
                    continue
                if encoder.user_value(name) != old and name not in contested:
                    var.contested = True
                    contested.append(name)
        return contested

    def _remember(
        self, tool: str, target: str, unmet: list[Result], encoder: Encoder
    ) -> None:
        versions: dict[str, int] = {}
        user_values: dict[str, Optional[object]] = {}
        for result in unmet:
            for name in result.variables:
                var = encoder.vars.get(name)
                if var is None:
                    continue
                for _, fact in var.candidates:
                    if fact.trust.value == "trusted" and fact.version:
                        versions["|".join(fact.key)] = fact.version
                if result.status == Status.REFUTED and var.contestable:
                    user_values[name] = encoder.user_value(name)
        self.store.denials.append(
            Denial(
                tool=tool,
                target=target,
                unmet=[r.name for r in unmet],
                refuted=[r.name for r in unmet if r.status == Status.REFUTED],
                trusted_versions=versions,
                user_values=user_values,
                store_version=self.store.version,
            )
        )

    def _no_new_evidence(self, denial: Denial) -> bool:
        if not denial.trusted_versions:
            return self.store.version == denial.store_version
        for joined, version in denial.trusted_versions.items():
            fact = self.store.get(tuple(joined.split("|", 2)))
            if fact is None or fact.version != version:
                return False
        return True
