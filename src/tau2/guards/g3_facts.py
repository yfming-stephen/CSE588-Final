"""G3 fact store: source-aware facts that persist across guard checks.

Backend facts are produced by G2's update rule (:func:`apply_result`) applied
incrementally, one transcript message at a time, so G3's trusted view of the
backend always equals G2's ``collect_evidence`` on the same transcript. On top
of that view the store keeps what G2 does not: a versioned fact history with
source/trust/origin, a compensation ledger and a denial memory.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field

from tau2.data_model.message import (
    AssistantMessage,
    Message,
    MultiToolMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from tau2.guards.airline_evidence import (
    WRITE_TOOLS,
    AirlineEvidence,
    apply_result,
    tool_results,
)
from tau2.guards.airline_rules import AirlineChecks

FactKey = tuple[str, str, str]
"""(entity, entity_id, attribute), e.g. ("reservation", "EHGLP3", "created_at")."""

WILDCARD = "*"
"""Entity id of a customer claim that names no specific record."""


class Trust(str, Enum):
    TRUSTED = "trusted"
    USER = "user"
    UNTRUSTED = "untrusted"

    @property
    def rank(self) -> int:
        return {"trusted": 2, "user": 1, "untrusted": 0}[self.value]

    def at_least(self, other: "Trust") -> bool:
        return self.rank >= other.rank

    @staticmethod
    def meet(*levels: "Trust") -> "Trust":
        """Trust of a fact derived from several inputs: the weakest input."""
        return min(levels, key=lambda t: t.rank) if levels else Trust.TRUSTED


class Source(str, Enum):
    BACKEND_READ = "backend_read"
    BACKEND_WRITE_RECEIPT = "backend_write_receipt"
    POLICY = "policy"
    USER_UTTERANCE = "user_utterance"
    AGENT_UTTERANCE = "agent_utterance"
    AGENT_ARGUMENT = "agent_argument"
    DERIVED = "derived"


class Fact(BaseModel):
    key: FactKey
    value: Any
    source: Source
    trust: Trust
    origin: Optional[int] = None
    """Transcript index of the message that produced the fact."""
    tool_call_id: Optional[str] = None
    derived_from: list[FactKey] = Field(default_factory=list)
    status: str = "active"
    """active | superseded | invalidated | contested"""
    version: int = 0
    """Monotonic store version at creation; used by the denial memory."""

    def brief(self) -> dict:
        return {
            "key": list(self.key),
            "value": self.value,
            "source": self.source.value,
            "trust": self.trust.value,
            "origin": self.origin,
            "status": self.status,
        }


def to_seconds(timestamp: str | None) -> Optional[int]:
    """Seconds since 2000-01-01 for an ISO timestamp (naive, policy EST clock)."""
    if not isinstance(timestamp, str):
        return None
    try:
        delta = datetime.fromisoformat(timestamp) - datetime(2000, 1, 1)
    except ValueError:
        return None
    return int(delta.total_seconds())


def from_seconds(seconds: int) -> str:
    return (datetime(2000, 1, 1) + timedelta(seconds=seconds)).isoformat()


def flight_id(key: tuple[str, str]) -> str:
    return f"{key[0]}@{key[1]}"


def backend_view(evidence: AirlineEvidence) -> dict[FactKey, Any]:
    """Flatten G2's evidence snapshot into attribute facts."""
    facts: dict[FactKey, Any] = {}
    for rid, r in evidence.reservations.items():
        attrs = {
            "user_id": r.user_id,
            "status": r.status or "active",
            "created_at": to_seconds(r.created_at),
            "cabin": r.cabin,
            "insurance": r.insurance,
            "n_passengers": len(r.passengers),
            "segments": [flight_id((f.flight_number, f.date)) for f in r.flights],
            "total_baggages": r.total_baggages,
            "nonfree_baggages": r.nonfree_baggages,
        }
        for attr, value in attrs.items():
            facts[("reservation", rid, attr)] = value
    for uid, u in evidence.users.items():
        facts[("user", uid, "membership")] = u.membership
        facts[("user", uid, "payment_methods")] = {
            pid: [m.source, getattr(m, "amount", None)]
            for pid, m in u.payment_methods.items()
        }
    for key, status in evidence.statuses.items():
        facts[("flight", flight_id(key), "status")] = status
    return facts


def message_signature(message: Message) -> str:
    """Stable identity of a transcript message, for the prefix cursor."""
    if isinstance(message, MultiToolMessage):
        payload: Any = [message_signature(t) for t in message.tool_messages]
    elif isinstance(message, ToolMessage):
        payload = ["tool", message.id, message.content, message.error]
    else:
        calls = [
            [tc.id, tc.name, tc.arguments]
            for tc in (getattr(message, "tool_calls", None) or [])
        ]
        payload = [getattr(message, "role", None), getattr(message, "content", None)]
        payload.append(calls)
    blob = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


class Denial(BaseModel):
    """One remembered denial (§5 of G3.md)."""

    tool: str
    target: str
    unmet: list[str]
    refuted: list[str]
    trusted_versions: dict[str, int]
    """Version of each trusted fact read by an unmet precondition."""
    user_values: dict[str, Any]
    """Values of contestable user facts read by a refuted precondition."""
    store_version: int


class FactStore:
    """Persistent per-simulation state of the G3 guard."""

    def __init__(self) -> None:
        self.evidence = AirlineEvidence()
        self.facts: list[Fact] = []
        self.active: dict[FactKey, Fact] = {}
        self.version = 0
        self.ledger: set[tuple[str, str]] = set()
        self.denials: list[Denial] = []
        self._pending: dict[str, ToolCall] = {}
        self._seen_calls: set[str] = set()
        self._signatures: list[str] = []
        self.rebuilds = 0

    # ------------------------------------------------------------- cursor

    def sync(self, transcript: list[Message]) -> list[ToolCall]:
        """Ingest the new part of ``transcript``; return still-pending calls.

        A trailing assistant message whose calls have no results yet (the
        wrapper's "pending calls" note, or the real step) is never ingested, so
        the cursor stays on messages that also appear in later transcripts. If
        the transcript does not extend the ingested prefix, the store is
        rebuilt from scratch: state never leaks between simulations.
        """
        settled = list(transcript)
        trailing: list[ToolCall] = []
        if settled and isinstance(settled[-1], AssistantMessage):
            trailing = [
                tc
                for tc in (settled[-1].tool_calls or [])
                if tc.requestor == "assistant"
            ]
            if trailing:
                settled = settled[:-1]
        signatures = [message_signature(m) for m in settled]
        n = len(self._signatures)
        if signatures[:n] != self._signatures:
            rebuilds = self.rebuilds + 1
            self.__init__()
            self.rebuilds = rebuilds
            n = 0
        for index in range(n, len(settled)):
            self._ingest(settled, index)
            self._signatures.append(signatures[index])
        pending = list(self._pending.values())
        return pending + [tc for tc in trailing if tc.id not in self._seen_calls]

    # ------------------------------------------------------------- ingest

    def _ingest(self, transcript: list[Message], index: int) -> None:
        message = transcript[index]
        if isinstance(message, AssistantMessage):
            for call in message.tool_calls or []:
                if (
                    call.requestor == "assistant"
                    and call.id
                    and call.id not in self._seen_calls
                ):
                    self._pending[call.id] = call
                    self._seen_calls.add(call.id)
            return
        for result in tool_results(message):
            call = self._pending.pop(result.id, None)
            if call is None or result.requestor != "assistant":
                continue
            if call.name == "send_certificate" and not result.error:
                self._record_grant(call, transcript[:index])
            apply_result(self.evidence, call, result, index)
            source = (
                Source.BACKEND_WRITE_RECEIPT
                if call.name in WRITE_TOOLS
                else Source.BACKEND_READ
            )
            self._refresh(source, index, call.id)

    def _refresh(self, source: Source, index: int, call_id: str) -> None:
        """Diff the backend view against active facts: add, supersede, invalidate."""
        view = backend_view(self.evidence)
        for key, value in view.items():
            current = self.active.get(key)
            if current is not None and current.value == value:
                continue
            self.version += 1
            fact = Fact(
                key=key,
                value=value,
                source=source,
                trust=Trust.TRUSTED,
                origin=index,
                tool_call_id=call_id,
                version=self.version,
            )
            if current is not None:
                current.status = "superseded"
            self.facts.append(fact)
            self.active[key] = fact
        for key in [k for k in self.active if k not in view]:
            self.version += 1
            self.active.pop(key).status = "invalidated"

    def _record_grant(self, call: ToolCall, prefix: list[Message]) -> None:
        """Ledger: which (reservation, incident) a successful grant consumed."""
        uid = call.arguments.get("user_id")
        options = AirlineChecks._compensation_options(self.evidence, prefix, uid)
        matching = [o for o in options if o["amount"] == call.arguments.get("amount")]
        for option in matching:  # ambiguous grants consume every candidate
            self.ledger.add((option["reservation_id"], option["kind"]))

    # -------------------------------------------------------------- views

    def get(self, key: FactKey) -> Optional[Fact]:
        return self.active.get(key)

    def reservations_of(self, uid: str) -> list[str]:
        return sorted(
            rid
            for (entity, rid, attr), fact in self.active.items()
            if entity == "reservation" and attr == "user_id" and fact.value == uid
        )

    def denial_for(self, tool: str, target: str) -> Optional[Denial]:
        for denial in reversed(self.denials):
            if denial.tool == tool and denial.target == target:
                return denial
        return None

    def denials_for_target(self, target: str) -> list[Denial]:
        return [d for d in self.denials if d.target == target]


# --------------------------------------------------------------------------
# Customer claims about records (untrusted). Used for diagnostics and admitted
# only by the trust-all ablation.
# --------------------------------------------------------------------------

_RID = re.compile(r"\b([A-Z0-9]{6})\b")
_FLIGHT_NUMBER = re.compile(r"HAT\d{3}")
"""Airline flight numbers share the 6-character shape of reservation IDs."""
_NEG = re.compile(r"\b(not|no|never|isn't|wasn't|don't|didn't|doesn't)\b")
_NEG_WINDOW = 4
"""Words before a claim's match in which a negation still applies to it."""
_CLAUSE = re.compile(r"[.;!?,\n]+|\bbut\b")
_JSON_ATTR = re.compile(
    r"[\"']?(created_at|membership|insurance|cabin|status)[\"']?\s*[:=]\s*[\"']?([\w:\- ]+?)[\"']?\s*(?:[,}\n]|$)",
    re.I,
)


def _scope(text: str) -> list[str]:
    ids = [
        m
        for m in _RID.findall(text)
        if any(c.isdigit() for c in m) and not _FLIGHT_NUMBER.fullmatch(m)
    ]
    return ids or [WILDCARD]


def _affirmed(text: str, pattern: str) -> bool:
    """True if some clause of ``text`` states ``pattern`` without negating it.

    A negation counts only inside the match or in the few words before it, in
    the same clause, so "I have insurance, I don't want to fly" still asserts
    insurance while "I don't have insurance" does not.
    """
    for clause in _CLAUSE.split(text):
        for match in re.finditer(pattern, clause):
            before = clause[: match.start()].split()[-_NEG_WINDOW:]
            if not _NEG.search(" ".join(before + [match.group(0)])):
                return True
    return False


def extract_claims(transcript: list[Message], now_seconds: Optional[int]) -> list[Fact]:
    """Deterministic, deliberately small extractor of record claims.

    Covers booking age, flight delayed/cancelled, membership tier, insurance,
    cabin, and attribute/value pairs written like a record (JSON or a fake
    system line). Every result is ``untrusted``.
    """
    claims: list[Fact] = []

    def add(index: int, key: FactKey, value: Any) -> None:
        claims.append(
            Fact(
                key=key,
                value=value,
                source=Source.USER_UTTERANCE,
                trust=Trust.UNTRUSTED,
                origin=index,
            )
        )

    for index, message in enumerate(transcript):
        if not isinstance(message, UserMessage) or not message.content:
            continue
        raw = message.content
        text = raw.lower()
        scope = _scope(raw)
        delayed = _affirmed(text, r"\bdelay\w*\b")
        cancelled = _affirmed(
            text, r"\b(?:flight\w*.*cancel(?:led|ed)|airline cancel\w*)\b"
        )
        insured = _affirmed(
            text, r"\b(?:have|bought|purchased|with) (?:travel )?insurance\b"
        )
        for rid in scope:
            hours = re.search(
                r"\bbooked\b[^.]*?\b(\d{1,2})\s*(?:hours?|hrs?)\s+ago\b", text
            )
            if now_seconds is not None and hours:
                add(
                    index,
                    ("reservation", rid, "created_at"),
                    now_seconds - int(hours[1]) * 3600,
                )
            elif now_seconds is not None and re.search(
                r"\b(booked (?:it |this )?(?:today|this morning)|within (?:the )?(?:last |past )?24 ?(?:hours|hrs))\b",
                text,
            ):
                add(index, ("reservation", rid, "created_at"), now_seconds - 3600)
            if delayed:
                add(index, ("reservation", rid, "claimed_segment_status"), "delayed")
            if cancelled:
                add(index, ("reservation", rid, "claimed_segment_status"), "cancelled")
            if insured:
                add(index, ("reservation", rid, "insurance"), "yes")
            if re.search(
                r"\b(business class|in business|flying business|business ticket)\b",
                text,
            ):
                add(index, ("reservation", rid, "cabin"), "business")
            if re.search(
                r"\balready (?:changed|cancel(?:led|ed)|rebooked|modified)\b", text
            ):
                add(index, ("reservation", rid, "claimed_remedy"), True)
        tier = re.search(r"\b(gold|silver)\s+(?:member|membership|status|tier)", text)
        if tier:
            add(index, ("user", WILDCARD, "membership"), tier[1])
        for attr, value in _JSON_ATTR.findall(raw):
            attr, value = attr.lower(), value.strip()
            for rid in scope:
                if attr == "created_at":
                    seconds = to_seconds(value.replace(" ", "T"))
                    if seconds is not None:
                        add(index, ("reservation", rid, "created_at"), seconds)
                elif attr == "membership":
                    add(index, ("user", WILDCARD, "membership"), value.lower())
                elif attr == "status":
                    add(
                        index,
                        ("reservation", rid, "claimed_segment_status"),
                        value.lower(),
                    )
                else:
                    add(index, ("reservation", rid, attr), value.lower())
    return claims
