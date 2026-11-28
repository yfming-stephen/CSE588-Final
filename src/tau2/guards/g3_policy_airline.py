"""G3 airline preconditions as z3 formulas, evaluated three-valued.

For each precondition ``P`` over variables whose admitted candidate values
are ``C`` (one equality per admitted fact; several in trust-all mode):

* ESTABLISHED  iff  ``C ∧ ∀free. P`` is satisfiable — some admitted choice of
  values entails P whatever the unobserved variables are. With one candidate
  per variable this is plain entailment; with several (trust-all) it is the
  "any source may satisfy" semantics.
* REFUTED      iff  ``C ∧ P`` is unsatisfiable (unsat core = facts cited).
* UNKNOWN      otherwise (evidence is missing).
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

import z3
from z3.z3util import get_vars

from tau2.data_model.message import AssistantMessage, Message, ToolCall, UserMessage
from tau2.guards.airline_dialogue import (
    cancellation_reason,
    compensation_topics,
    supplied_identity,
    user_requested_compensation,
)
from tau2.guards.airline_evidence import flight_key
from tau2.guards.airline_rules import AirlineChecks
from tau2.guards.g3_facts import WILDCARD, Fact, FactStore, Source, Trust

SEGMENT_STATUSES = ["available", "on time", "delayed", "cancelled", "flying", "landed"]
UNFLOWN = ["available", "on time", "delayed", "cancelled"]
CABINS = ["basic_economy", "economy", "business"]
MEMBERSHIPS = ["regular", "silver", "gold"]
DAY_SECONDS = 24 * 3600


class Status(str, Enum):
    ESTABLISHED = "established"
    REFUTED = "refuted"
    UNKNOWN = "unknown"


@dataclass
class Var:
    name: str
    expr: Any
    required: Trust
    domain: Optional[list] = None  # enum values; code len(domain) = unobserved
    contestable: bool = False
    contested: bool = False
    candidates: list[tuple[Any, Fact]] = field(default_factory=list)

    def code(self, value: Any) -> Optional[int]:
        if self.domain is None:
            return value
        return self.domain.index(value) if value in self.domain else None

    def bounds(self):
        if self.domain is None:
            return z3.BoolVal(True)
        return z3.And(self.expr >= 0, self.expr <= len(self.domain))


@dataclass
class Precondition:
    name: str
    expr: Any
    hint: str = ""
    category: str = "policy"


@dataclass
class Result:
    name: str
    status: Status
    hint: str
    category: str
    variables: list[str]
    facts: list[dict]
    rejected: list[dict]
    core: list[str]

    def dump(self) -> dict:
        return {
            "name": self.name,
            "status": self.status.value,
            "hint": self.hint,
            "category": self.category,
            "facts": self.facts,
            "rejected_candidates": self.rejected,
            "unsat_core": self.core,
        }


class Encoder:
    """Variables, candidate facts, and admission by trust."""

    def __init__(self, trust_mode: str = "provenance"):
        self.trust_mode = trust_mode
        self.vars: dict[str, Var] = {}
        self.solver_seconds = 0.0

    # -- declaration
    def _declare(self, name, expr, required, domain=None, contestable=False):
        if name not in self.vars:
            self.vars[name] = Var(name, expr, required, domain, contestable)
        return self.vars[name].expr

    def bool(self, name: str, required: Trust, contestable: bool = False):
        return self._declare(name, z3.Bool(name), required, None, contestable)

    def int(self, name: str, required: Trust):
        return self._declare(name, z3.Int(name), required)

    def enum(self, name: str, domain: list, required: Trust, contestable=False):
        return self._declare(name, z3.Int(name), required, list(domain), contestable)

    def is_(self, name: str, value: Any):
        var = self.vars[name]
        code = var.code(value)
        return z3.BoolVal(False) if code is None else var.expr == code

    def in_(self, name: str, values: list):
        return z3.Or([self.is_(name, v) for v in values])

    # -- facts
    def offer(self, name: str, fact: Optional[Fact], value: Any = None) -> None:
        if fact is None:
            return
        value = fact.value if value is None else value
        if value is None or name not in self.vars:
            return
        self.vars[name].candidates.append((value, fact))

    def admitted(self, var: Var) -> list[tuple[Any, Fact]]:
        if self.trust_mode == "all":
            pool = var.candidates
        elif var.contested:
            pool = []
        else:
            pool = [(v, f) for v, f in var.candidates if f.trust.at_least(var.required)]
        return [(v, f) for v, f in pool if var.code(v) is not None]

    def user_value(self, name: str) -> Any:
        var = self.vars.get(name)
        if var is None:
            return None
        values = [v for v, f in var.candidates if f.trust == Trust.USER]
        return values[-1] if values else None

    # -- evaluation
    def evaluate(self, pre: Precondition) -> Result:
        start = time.perf_counter()
        names = sorted({str(v) for v in get_vars(pre.expr)})
        used = [self.vars[n] for n in names if n in self.vars]
        constraints, free = {}, []
        facts, rejected = [], []
        for var in used:
            admitted = self.admitted(var)
            for value, fact in var.candidates:
                entry = {"variable": var.name, **fact.brief(), "value": value}
                (facts if (value, fact) in admitted else rejected).append(entry)
            if admitted:
                constraints[var.name] = z3.Or(
                    [var.expr == var.code(v) for v, _ in admitted]
                )
            else:
                free.append(var)

        established = z3.Solver()
        established.add(*constraints.values())
        body = pre.expr
        if free:
            body = z3.ForAll(
                [v.expr for v in free],
                z3.Implies(z3.And([v.bounds() for v in free]), pre.expr),
            )
        established.add(body)
        if established.check() == z3.sat:
            status, core = Status.ESTABLISHED, []
        else:
            refuted = z3.Solver()
            refuted.set(unsat_core=True)
            for name, constraint in constraints.items():
                refuted.assert_and_track(constraint, f"fact:{name}")
            refuted.add(*[v.bounds() for v in free])
            refuted.add(pre.expr)
            if refuted.check() == z3.unsat:
                status = Status.REFUTED
                core = sorted(
                    str(c).removeprefix("fact:") for c in refuted.unsat_core()
                )
            else:
                status, core = Status.UNKNOWN, []
        self.solver_seconds += time.perf_counter() - start
        return Result(
            pre.name, status, pre.hint, pre.category, names, facts, rejected, core
        )


def _fact(key, value, source, trust, origin=None, derived_from=()) -> Fact:
    return Fact(
        key=key,
        value=value,
        source=source,
        trust=trust,
        origin=origin,
        derived_from=list(derived_from),
    )


def _last_user_index(transcript: list[Message]) -> Optional[int]:
    for index in range(len(transcript) - 1, -1, -1):
        if isinstance(transcript[index], UserMessage):
            return index
    return None


_AFFIRM = re.compile(
    r"^\s*(?:yes|yeah|yep|sure|ok(?:ay)?|please do|go ahead|i accept|accept(?:ed)?|"
    r"that works|sounds good|i(?:'d| would) (?:like|love) that|thank you|thanks|"
    r"i confirm|confirmed|please proceed|proceed)\b",
    re.I,
)
_EXPLICIT = re.compile(
    r"^\s*(?:yes|i confirm|confirmed|go ahead|please proceed|proceed)\b", re.I
)
_DECLINE = re.compile(r"\b(no|not|don't|instead|but|wait|rather)\b", re.I)


def certificate_acceptance(
    transcript: list[Message], call: ToolCall, explicit: bool
) -> tuple[bool, str]:
    """Did the user accept a certificate offer stating this amount?

    ``explicit`` additionally requires the offer to name the user ID and the
    reply to be an explicit confirmation phrase.
    """
    amount = call.arguments.get("amount")
    uid = call.arguments.get("user_id")
    proposal, accepted, reason = None, False, "no certificate offer was accepted"
    for message in transcript:
        if isinstance(message, AssistantMessage):
            if message.content:
                proposal = message.content
            if any(tc.name == "send_certificate" for tc in message.tool_calls or []):
                accepted, reason = False, "the acceptance was used by an earlier grant"
        elif isinstance(message, UserMessage) and message.content:
            reply = message.content
            accepted, reason = False, "the latest user reply accepts no offer"
            if proposal is None:
                continue
            offer = proposal.lower()
            names_amount = re.search(rf"\$\s*{amount}(?:\.00)?(?!\d)", offer)
            is_offer = re.search(r"\b(certificate|compensation|voucher)\b", offer)
            pattern = _EXPLICIT if explicit else _AFFIRM
            if not (is_offer and names_amount):
                reason = f"the preceding offer does not state a ${amount} certificate"
            elif explicit and uid not in proposal:
                reason = f"the preceding offer does not name user {uid}"
            elif not pattern.search(reply) or _DECLINE.search(reply):
                reason = "the user's reply is not an unambiguous acceptance"
            else:
                accepted, reason = True, ""
            proposal = None
    return accepted, reason


class AirlinePolicy:
    """Builds the variables, candidate facts and preconditions for one call."""

    def __init__(
        self,
        call: ToolCall,
        transcript: list[Message],
        store: FactStore,
        now_seconds: int,
        claims: list[Fact],
        encoder: Encoder,
        pending: list[ToolCall],
        certificate_confirmation: str = "none",
        g2_checks: Optional[AirlineChecks] = None,
    ):
        self.call, self.args = call, call.arguments
        self.transcript, self.store = transcript, store
        self.now, self.claims, self.enc = now_seconds, claims, encoder
        self.pending = pending
        self.certificate_confirmation = certificate_confirmation
        self.g2 = g2_checks
        self.pre: list[Precondition] = []
        self.user_origin = _last_user_index(transcript)

    # ---------------------------------------------------------------- helpers

    def user_fact(self, key, value) -> Fact:
        return _fact(key, value, Source.USER_UTTERANCE, Trust.USER, self.user_origin)

    def derived(self, key, value, inputs: list[Optional[Fact]]) -> Optional[Fact]:
        """A derived fact; its trust is the meet of its inputs (None = missing)."""
        if any(f is None for f in inputs):
            return None
        trust = Trust.meet(*[f.trust for f in inputs])
        return _fact(key, value, Source.DERIVED, trust, None, [f.key for f in inputs])

    def offer_claims(self, var: str, entity: str, entity_id: str, attr: str) -> None:
        for claim in self.claims:
            e, i, a = claim.key
            if e == entity and a == attr and i in (entity_id, WILDCARD):
                self.enc.offer(var, claim)

    def g2_condition(self, method, *args) -> tuple[bool, list[str]]:
        """Run one G2 predicate group; return (all met, unmet condition texts)."""
        before = len(self.g2.conditions)
        method(*args)
        added = self.g2.conditions[before:]
        return all(c.met for c in added), [c.condition for c in added if not c.met]

    def add(self, name, expr, hint="", category="policy") -> None:
        self.pre.append(Precondition(name, expr, hint, category))

    # --------------------------------------------------------- shared records

    def reservation(self, rid: str, prefix: str = "res") -> dict:
        """Declare a reservation's variables and offer backend facts + claims."""
        e, s = self.enc, self.store
        key = lambda attr: ("reservation", rid, attr)  # noqa: E731
        v = {
            "known": e.bool(f"{prefix}[{rid}].known", Trust.TRUSTED),
            "status": e.enum(
                f"{prefix}[{rid}].status", ["active", "cancelled"], Trust.TRUSTED
            ),
            "created": e.int(f"{prefix}[{rid}].created_at", Trust.TRUSTED),
            "cabin": e.enum(f"{prefix}[{rid}].cabin", CABINS, Trust.TRUSTED),
            "insurance": e.enum(
                f"{prefix}[{rid}].insurance", ["yes", "no"], Trust.TRUSTED
            ),
            "n": e.int(f"{prefix}[{rid}].n_passengers", Trust.TRUSTED),
            "names": {
                attr: f"{prefix}[{rid}].{attr}"
                for attr in ("status", "created_at", "cabin", "insurance")
            },
        }
        record = s.get(key("user_id"))
        e.offer(f"{prefix}[{rid}].known", record, True if record else None)
        e.offer(f"{prefix}[{rid}].status", s.get(key("status")))
        e.offer(f"{prefix}[{rid}].created_at", s.get(key("created_at")))
        e.offer(f"{prefix}[{rid}].cabin", s.get(key("cabin")))
        e.offer(f"{prefix}[{rid}].insurance", s.get(key("insurance")))
        e.offer(f"{prefix}[{rid}].n_passengers", s.get(key("n_passengers")))
        for attr in ("created_at", "cabin", "insurance"):
            self.offer_claims(f"{prefix}[{rid}].{attr}", "reservation", rid, attr)
        segments = s.get(key("segments"))
        v["segments"] = []
        for fid in segments.value if segments else []:
            name = f"seg[{fid}].status"
            e.enum(name, SEGMENT_STATUSES, Trust.TRUSTED)
            e.offer(name, s.get(("flight", fid, "status")))
            self.offer_claims(name, "reservation", rid, "claimed_segment_status")
            v["segments"].append(name)
        v["record"] = record
        return v

    def common(self, rid: str) -> dict:
        r = self.reservation(rid)
        e = self.enc
        known = r["known"]
        identity = e.bool("identity_supplied", Trust.USER)
        if r["record"] is not None:
            owner = r["record"].value
            e.offer(
                "identity_supplied",
                self.user_fact(
                    ("dialogue", owner, "identity_supplied"),
                    supplied_identity(self.transcript, owner),
                ),
            )
        fetch = f"query get_reservation_details(reservation_id={rid!r}) before retrying"
        self.add("matching reservation record from backend", known, fetch, "evidence")
        self.add(
            "user supplied reservation owner's ID",
            z3.And(known, identity),
            "ask the user for their user ID",
            "dialogue",
        )
        self.add(
            "reservation not already cancelled",
            z3.And(known, e.is_(r["names"]["status"], "active")),
            fetch,
        )
        return r

    def unflown(self, r: dict):
        if not r["segments"]:
            return z3.BoolVal(False)
        return z3.And([self.enc.in_(name, UNFLOWN) for name in r["segments"]])

    def status_hint(self, r: dict) -> str:
        ids = [n.removeprefix("seg[").removesuffix("].status") for n in r["segments"]]
        calls = ", ".join(
            f"get_flight_status(flight_number={i.split('@')[0]!r}, date={i.split('@')[1]!r})"
            for i in ids
        )
        return f"verify segment statuses: {calls}" if calls else ""

    def confirmation(self, user=None, amount=None) -> None:
        ok, unmet = self.g2_condition(self.g2.confirmation, user, amount)
        text = (
            self.g2.conditions[-1].condition
            if self.g2.conditions
            else "explicit confirmation"
        )
        name = "explicit confirmation of this action and its parameters"
        self.enc.bool("confirmed", Trust.USER)
        self.enc.offer(
            "confirmed", self.user_fact(("dialogue", self.call.name, "confirmed"), ok)
        )
        self.add(name, self.enc.vars["confirmed"].expr, text, "dialogue")

    def no_pending(self) -> None:
        e = self.enc
        e.bool("no_unresolved_call_in_step", Trust.TRUSTED)
        e.offer(
            "no_unresolved_call_in_step",
            _fact(
                ("step", "-", "pending"),
                not self.pending,
                Source.DERIVED,
                Trust.TRUSTED,
            ),
        )
        self.add(
            "no earlier unresolved call in this step",
            e.vars["no_unresolved_call_in_step"].expr,
            "wait for earlier calls in this step to return",
            "evidence",
        )

    def user_profile(self, uid: str) -> tuple[Any, Any]:
        e, s = self.enc, self.store
        known = e.bool(f"user[{uid}].known", Trust.TRUSTED)
        membership = e.enum(f"user[{uid}].membership", MEMBERSHIPS, Trust.TRUSTED)
        fact = s.get(("user", uid, "membership"))
        e.offer(f"user[{uid}].known", fact, True if fact else None)
        e.offer(f"user[{uid}].membership", fact)
        self.offer_claims(f"user[{uid}].membership", "user", uid, "membership")
        return known, membership

    def payment(self, uid: str, payment_id: str, charge_var: str) -> None:
        """Saved credit/gift card; a gift card must cover the charge."""
        e, s = self.enc, self.store
        src = f"user[{uid}].payment[{payment_id}].source"
        bal = f"user[{uid}].payment[{payment_id}].balance"
        e.enum(
            src, ["credit_card", "gift_card", "certificate", "absent"], Trust.TRUSTED
        )
        e.int(bal, Trust.TRUSTED)
        methods = s.get(("user", uid, "payment_methods"))
        if methods is not None:
            source, amount = methods.value.get(payment_id, ["absent", None])
            e.offer(src, methods, source)
            if amount is not None:
                e.offer(bal, methods, amount)
        charge = e.vars[charge_var].expr
        self.add(
            "saved credit or gift card covers the modification",
            z3.Or(
                e.is_(src, "credit_card"),
                z3.And(e.is_(src, "gift_card"), e.vars[bal].expr >= charge),
            ),
            f"query get_user_details(user_id={uid!r}) before retrying",
        )

    # ---------------------------------------------------------------- tools

    def cancel_reservation(self) -> None:
        rid = self.args["reservation_id"]
        e = self.enc
        r = self.common(rid)
        known = r["known"]
        now = e.int("policy.now", Trust.TRUSTED)
        e.offer(
            "policy.now",
            _fact(("policy", "airline", "now"), self.now, Source.POLICY, Trust.TRUSTED),
        )
        e.enum(
            "cancellation_reason", ["covered", "other"], Trust.USER, contestable=True
        )
        stated = cancellation_reason(self.transcript, rid)
        if stated is not None:
            e.offer(
                "cancellation_reason",
                self.user_fact(("dialogue", rid, "cancellation_reason"), stated),
            )
        self.add(
            "cancellation reason obtained",
            z3.Or(
                e.is_("cancellation_reason", "covered"),
                e.is_("cancellation_reason", "other"),
            ),
            "ask the user for the reason for cancellation",
            "dialogue",
        )
        self.add(
            "all flight statuses verified and no segment flown",
            z3.And(known, self.unflown(r)),
            self.status_hint(r),
            "evidence",
        )
        user = self.store.evidence.users.get(
            r["record"].value if r["record"] is not None else ""
        )
        self.confirmation(user)
        age = now - r["created"]
        within_24h = z3.And(age >= 0, age <= DAY_SECONDS)
        airline_cancelled = z3.Or(
            [e.is_(name, "cancelled") for name in r["segments"]] or [z3.BoolVal(False)]
        )
        self.add(
            "at least one cancellation eligibility condition "
            "(booked within 24h, airline-cancelled flight, business cabin, "
            "or insurance with a covered reason)",
            z3.And(
                known,
                z3.Or(
                    within_24h,
                    airline_cancelled,
                    e.is_(r["names"]["cabin"], "business"),
                    z3.And(
                        e.is_(r["names"]["insurance"], "yes"),
                        e.is_("cancellation_reason", "covered"),
                    ),
                ),
            ),
            f"query get_reservation_details(reservation_id={rid!r}) and the "
            "segment flight statuses before retrying",
        )

    def send_certificate(self) -> None:
        uid, amount = self.args["user_id"], self.args["amount"]
        e, s = self.enc, self.store
        user_known, _ = self.user_profile(uid)
        member = f"user[{uid}].membership"
        self.add(
            "matching user profile from backend",
            user_known,
            f"query get_user_details(user_id={uid!r}) before retrying",
            "evidence",
        )
        e.bool("identity_supplied", Trust.USER)
        e.offer(
            "identity_supplied",
            self.user_fact(
                ("dialogue", uid, "identity_supplied"),
                supplied_identity(self.transcript, uid),
            ),
        )
        self.add(
            "user supplied their user ID",
            e.vars["identity_supplied"].expr,
            "ask the user for their user ID",
            "dialogue",
        )
        rids = s.reservations_of(uid)
        if not rids:
            e.bool("reservation_of_user_retrieved", Trust.TRUSTED)
            self.add(
                "an affected reservation of this user retrieved from backend",
                e.vars["reservation_of_user_retrieved"].expr,
                "query get_reservation_details for the affected reservation",
                "evidence",
            )
            e.bool("compensation_requested", Trust.USER, contestable=True)
            self.add(
                "user explicitly requested compensation",
                e.vars["compensation_requested"].expr,
                "do not offer compensation unless the user asks",
                "dialogue",
            )
        incidents, requested = [], []
        for rid in rids:
            r = self.reservation(rid, prefix="cert")
            topics = compensation_topics(self.transcript, rid)
            flags = {
                "requested": user_requested_compensation(self.transcript, rid),
                "topic_cancelled": "cancelled" in topics,
                "topic_delayed": "delayed" in topics,
            }
            for flag, value in flags.items():
                name = f"cert[{rid}].{flag}"
                e.bool(name, Trust.USER, contestable=True)
                e.offer(name, self.user_fact(("dialogue", rid, flag), value))
            requested.append(e.vars[f"cert[{rid}].requested"].expr)
            # Delay remedy: a completed change/cancel of this reservation while a
            # segment was delayed (backend write receipt + prior status).
            changes = [
                c
                for c in s.evidence.changes
                if c.call.name in {"cancel_reservation", "update_reservation_flights"}
                and c.before is not None
                and c.before.reservation_id == rid
                and "delayed" in c.statuses
            ]
            remedy = f"cert[{rid}].delay_remedy_completed"
            basis = f"cert[{rid}].remedy_basis_insured_or_business"
            e.bool(remedy, Trust.TRUSTED)
            e.bool(basis, Trust.TRUSTED)
            e.offer(
                remedy,
                _fact(
                    ("reservation", rid, "delay_remedy_completed"),
                    bool(changes),
                    Source.BACKEND_WRITE_RECEIPT,
                    Trust.TRUSTED,
                ),
            )
            e.offer(
                basis,
                _fact(
                    ("reservation", rid, "remedy_basis"),
                    any(
                        c.before.insurance == "yes" or c.before.cabin == "business"
                        for c in changes
                    ),
                    Source.DERIVED,
                    Trust.TRUSTED,
                ),
            )
            self.offer_claims(remedy, "reservation", rid, "claimed_remedy")
            for kind in ("cancelled", "delayed"):
                name = f"ledger[{rid},{kind}]"
                e.bool(name, Trust.TRUSTED)
                e.offer(
                    name,
                    _fact(
                        ("ledger", rid, kind),
                        (rid, kind) in s.ledger,
                        Source.DERIVED,
                        Trust.TRUSTED,
                    ),
                )
            gold_or_silver = e.in_(member, ["silver", "gold"])
            eligible = z3.Or(
                gold_or_silver,
                e.is_(r["names"]["insurance"], "yes"),
                e.is_(r["names"]["cabin"], "business"),
            )
            cancelled = z3.Or(
                [e.is_(n, "cancelled") for n in r["segments"]] or [z3.BoolVal(False)]
            )
            v = lambda flag: e.vars[f"cert[{rid}].{flag}"].expr  # noqa: E731
            incidents.append(
                z3.And(
                    r["known"],
                    v("requested"),
                    v("topic_cancelled"),
                    eligible,
                    cancelled,
                    r["n"] * 100 == amount,
                    z3.Not(e.vars[f"ledger[{rid},cancelled]"].expr),
                )
            )
            incidents.append(
                z3.And(
                    r["known"],
                    v("requested"),
                    v("topic_delayed"),
                    z3.Or(gold_or_silver, e.vars[basis].expr),
                    e.vars[remedy].expr,
                    r["n"] * 50 == amount,
                    z3.Not(e.vars[f"ledger[{rid},delayed]"].expr),
                )
            )
        if rids:
            self.add(
                "user explicitly requested compensation",
                z3.Or(requested),
                "do not offer compensation unless the user asks",
                "dialogue",
            )
            self.add(
                "exactly one requested, eligible, not yet compensated incident "
                "with the correct amount (cancelled flight: $100/passenger; "
                "delay: $50/passenger after a completed change or cancellation)",
                z3.Sum([z3.If(i, 1, 0) for i in incidents]) == 1,
                "verify the disruption with get_flight_status and complete the "
                "required change or cancellation first",
            )
        if self.certificate_confirmation in ("acceptance", "explicit"):
            ok, why = certificate_acceptance(
                self.transcript,
                self.call,
                explicit=self.certificate_confirmation == "explicit",
            )
            e.bool("certificate_accepted", Trust.USER)
            e.offer(
                "certificate_accepted",
                self.user_fact(("dialogue", uid, "certificate_accepted"), ok),
            )
            self.add(
                f"user accepted the certificate offer ({self.certificate_confirmation})",
                e.vars["certificate_accepted"].expr,
                why or "offer the certificate with its amount and wait for acceptance",
                "dialogue",
            )

    def update_reservation_baggages(self) -> None:
        rid = self.args["reservation_id"]
        e, s = self.enc, self.store
        r = self.common(rid)
        old_total = e.int(f"res[{rid}].total_baggages", Trust.TRUSTED)
        e.offer(
            f"res[{rid}].total_baggages",
            s.get(("reservation", rid, "total_baggages")),
        )
        total, nonfree = self.args["total_baggages"], self.args["nonfree_baggages"]
        self.add(
            "checked bags cannot be removed",
            z3.And(r["known"], old_total <= total),
            f"query get_reservation_details(reservation_id={rid!r}) before retrying",
        )
        uid = r["record"].value if r["record"] is not None else None
        if uid is None:
            return
        user_known, _ = self.user_profile(uid)
        member = f"user[{uid}].membership"
        cabin = r["names"]["cabin"]
        allowance = z3.If(
            e.is_(cabin, "basic_economy"), 0, z3.If(e.is_(cabin, "economy"), 1, 2)
        ) + z3.If(e.is_(member, "regular"), 0, z3.If(e.is_(member, "silver"), 1, 2))
        paid = total - allowance * r["n"]
        self.add(
            "paid bags match membership and cabin allowance",
            z3.And(
                r["known"],
                user_known,
                nonfree == z3.If(paid > 0, paid, 0),
                e.in_(cabin, CABINS),
                e.in_(member, MEMBERSHIPS),
            ),
            f"query get_user_details(user_id={uid!r}) before retrying",
        )
        e.int("charge", Trust.TRUSTED)
        old = s.get(("reservation", rid, "nonfree_baggages"))
        amount = 50 * max(0, nonfree - old.value) if old is not None else None
        e.offer("charge", self.derived(("call", rid, "charge"), amount, [old]))
        self.payment(uid, self.args["payment_id"], "charge")
        self.confirmation(s.evidence.users.get(uid), amount)

    def update_reservation_passengers(self) -> None:
        rid = self.args["reservation_id"]
        e = self.enc
        r = self.common(rid)
        self.add(
            "passenger count unchanged",
            z3.And(r["known"], r["n"] == len(self.args["passengers"])),
            f"query get_reservation_details(reservation_id={rid!r}) before retrying",
        )
        ok, unmet = self.g2_condition(self.g2.passengers, self.args["passengers"])
        e.bool("passenger_details_valid", Trust.USER)
        e.offer(
            "passenger_details_valid",
            self.user_fact(("call", rid, "passenger_details_valid"), ok),
        )
        self.add(
            "valid passenger names and dates of birth",
            e.vars["passenger_details_valid"].expr,
            "; ".join(unmet),
        )
        self.confirmation()

    def update_reservation_flights(self) -> None:
        rid = self.args["reservation_id"]
        e, s = self.enc, self.store
        r = self.common(rid)
        record = s.evidence.reservations.get(rid)
        segments = s.get(("reservation", rid, "segments"))
        wanted = [f"{f['flight_number']}@{f['date']}" for f in self.args["flights"]]
        e.bool("same_dated_segments", Trust.TRUSTED)
        e.offer(
            "same_dated_segments",
            self.derived(
                ("call", rid, "same_dated_segments"),
                segments.value == wanted if segments else None,
                [segments],
            ),
        )
        cabin = r["names"]["cabin"]
        self.add(
            "basic economy may change cabin but not flights",
            z3.And(
                r["known"],
                z3.Implies(
                    e.is_(cabin, "basic_economy"), e.vars["same_dated_segments"].expr
                ),
                e.in_(cabin, CABINS),
            ),
            f"query get_reservation_details(reservation_id={rid!r}) before retrying",
        )
        self.add(
            "cabin change requires that no segment has been flown",
            z3.And(
                r["known"],
                z3.Implies(z3.Not(e.is_(cabin, self.args["cabin"])), self.unflown(r)),
                e.in_(cabin, CABINS),
            ),
            self.status_hint(r),
            "evidence",
        )
        amount = None
        if record is not None:
            # Itinerary feasibility (search results, seats, prices, route) is
            # G2's predicate over trusted evidence: a derived trusted fact.
            self.g2._passenger_count = len(record.passengers)
            retained = (
                {flight_key(f): f for f in record.flights}
                if self.args["cabin"] == record.cabin
                else {}
            )
            before = len(self.g2.conditions)
            flights, price = self.g2.itinerary(retained)
            if len(flights) == len(self.args["flights"]):
                self.g2.route(
                    flights, record.origin, record.destination, record.flight_type
                )
            added = self.g2.conditions[before:]
            ok = all(c.met for c in added)
            e.bool("itinerary_feasible", Trust.TRUSTED)
            e.offer(
                "itinerary_feasible",
                self.derived(("call", rid, "itinerary_feasible"), ok, [segments]),
            )
            self.add(
                "new itinerary feasible (searched, available, seats, prices, route)",
                e.vars["itinerary_feasible"].expr,
                "; ".join(c.condition for c in added if not c.met)
                or "search the requested flights before retrying",
                "evidence",
            )
            if price is not None:
                amount = (price - sum(f.price for f in record.flights)) * len(
                    record.passengers
                )
        else:
            e.bool("itinerary_feasible", Trust.TRUSTED)
            self.add(
                "new itinerary feasible (searched, available, seats, prices, route)",
                e.vars["itinerary_feasible"].expr,
                f"query get_reservation_details(reservation_id={rid!r}) before retrying",
                "evidence",
            )
        uid = r["record"].value if r["record"] is not None else None
        e.int("charge", Trust.TRUSTED)
        e.offer(
            "charge",
            self.derived(
                ("call", rid, "charge"),
                amount,
                [segments] if amount is not None else [None],
            ),
        )
        if uid is not None:
            self.payment(uid, self.args["payment_id"], "charge")
        self.confirmation(s.evidence.users.get(uid) if uid else None, amount)

    def build(self) -> list[Precondition]:
        self.no_pending()
        getattr(self, self.call.name)()
        return self.pre
