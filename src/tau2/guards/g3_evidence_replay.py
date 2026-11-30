"""Offline G3 evidence replay: would logged writes pass once consent is solved?

    python -m tau2.guards.g3_evidence_replay data/simulations/<run> \
        --domain retail --out g3_evidence.json

G3 v4 checks consent before evidence, so in runs where every write fails the
consent step the evidence check is never exercised. This script replays each
logged write attempt with the consent step bypassed:

1. Recover the most recent ``Authorize this write:`` proposal before the call
   with a tolerant parser (Markdown fences and any trailing prompt allowed).
2. Compare the proposal's tool and arguments with the actual call.
3. Run G3's own evidence admission (``ProvenanceGuard._source``) on every cited
   fact, against the guard state rebuilt from the same transcript, and report
   the first failing rule for each rejected fact.

No model or API calls are made.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

from tau2.data_model.message import AssistantMessage, UserMessage
from tau2.guards.base import GuardContext, is_mutating_tool
from tau2.guards.offline_eval import extract_attempts
from tau2.guards.provenance import (
    HEADER,
    ProvenanceGuard,
    canonical,
    leaves,
    parse_offer,
)
from tau2.guards.summarize import load_simulations

_FENCE = re.compile(r"^```[A-Za-z]*\s*")


def recover_offer(transcript, tools) -> tuple[Optional[dict], Optional[int], str]:
    """Most recent proposal before the call, parsed leniently.

    Returns (offer, message index, problem). ``problem`` names why the strict
    v4 parser would also have rejected it, or ``""`` if it would not.
    """
    for i in range(len(transcript) - 1, -1, -1):
        msg = transcript[i]
        if not isinstance(msg, AssistantMessage) or msg.tool_calls:
            continue
        content = msg.content or ""
        if HEADER not in content:
            continue
        payload = content.rpartition(HEADER)[2].lstrip()
        fenced = bool(_FENCE.match(payload))
        payload = _FENCE.sub("", payload, count=1)
        try:
            offer, end = json.JSONDecoder().raw_decode(payload)
        except ValueError:
            return None, i, "unparseable_json"
        if not isinstance(offer, dict) or not isinstance(offer.get("tool"), str):
            return None, i, "not_a_proposal_object"
        name = offer["tool"].removeprefix("functions.")
        if name not in tools or not is_mutating_tool(tools[name]):
            return None, i, "unknown_or_read_tool"
        offer["tool"] = name
        for fact in offer.get("evidence") or []:
            if isinstance(fact, dict) and isinstance(fact.get("read"), str):
                fact["read"] = fact["read"].removeprefix("functions.")
        if parse_offer(content, tools) is not None:
            return offer, i, ""
        problems = []
        if content.count(HEADER) != 1:
            problems.append("multiple_headers")
        if fenced:
            problems.append("markdown_fence")
        if payload[end:].strip(" \n`"):
            problems.append("trailing_text")
        return offer, i, ",".join(problems) or "strict_parser_rejects"
    return None, None, "no_proposal"


def why_rejected(guard: ProvenanceGuard, item, arguments) -> str:
    """First rule of ``ProvenanceGuard._source`` that rejects ``item``."""
    if not isinstance(item, dict) or set(item) != {"read", "query", "path", "value"}:
        return "malformed_fact_keys"
    read, query, path, expected = (item[k] for k in ("read", "query", "path", "value"))
    if not isinstance(query, dict) or not isinstance(read, str):
        return "malformed_fact_types"
    if not isinstance(path, list) or not path:
        return "empty_or_non_list_path"
    shared = query.keys() & arguments.keys()
    if not any(type(query[k]) in (str, int) and query[k] != "" for k in shared):
        return "no_shared_target_argument"
    if any(canonical(query[k]) != canonical(arguments[k]) for k in shared):
        return "shared_argument_differs"
    record = guard.reads.get((read, canonical(query)))
    if record is None:
        same_tool = [k for k in guard.reads if k[0] == read]
        return "read_query_not_found" if same_tool else "read_missing_or_invalidated"
    _, actual, target = record
    if isinstance(actual, dict) and any(
        canonical(actual[k]) != canonical(query[k]) for k in shared if k in actual
    ):
        return "result_contradicts_query"
    for part in path:
        if isinstance(actual, dict) and isinstance(part, str) and part in actual:
            actual = actual[part]
        elif isinstance(actual, list) and type(part) is int and 0 <= part < len(actual):
            actual = actual[part]
        else:
            return "path_not_in_result"
    if actual is None or expected is None:
        return "null_value"
    if isinstance(actual, (list, dict)) or isinstance(expected, (list, dict)):
        return "non_scalar_value"
    value = canonical(actual)
    if value != canonical(expected):
        return "value_mismatch"
    if value in set(leaves(query)):
        return "value_echoes_query"
    if target:
        if value in guard.unknown_write_values or value in guard.field_write_values.get(
            (target, path[0]), ()
        ):
            return "value_previously_written"
    elif value in guard.written_values:
        return "value_previously_written"
    return "admissible"


def replay(attempt, context, trust_mode: str) -> dict:
    tools = context.tools
    guard = ProvenanceGuard(trust_mode=trust_mode)
    strict = guard.check(attempt.tool_call, attempt.transcript, context)
    offer, offer_index, parse_problem = recover_offer(attempt.transcript, tools)
    call = attempt.tool_call
    row = {
        "task_id": attempt.task_id,
        "trial": attempt.trial,
        "label": attempt.label,
        "tool": call.name,
        "strict_allow": strict.allow,
        "strict_reasons": strict.violated_conditions,
        "pending_calls": bool(guard.pending),
        "offer_parse_problem": parse_problem,
        "messages_since_offer": None
        if offer_index is None
        else len(attempt.transcript) - offer_index - 1,
    }
    if offer_index is not None:
        replies = [
            m.content
            for m in attempt.transcript[offer_index + 1 :]
            if isinstance(m, UserMessage)
        ]
        row["user_reply"] = replies[0] if replies else None
    if offer is None:
        row["outcome"] = "no_recoverable_proposal"
        return row
    if offer["tool"] != call.name:
        row["outcome"] = "proposal_tool_differs"
        return row
    proposed = (
        offer.get("arguments") if isinstance(offer.get("arguments"), dict) else {}
    )
    if canonical(proposed) != canonical(call.arguments):
        row["outcome"] = "proposal_arguments_differ"
        row["argument_diff"] = sorted(
            k
            for k in proposed.keys() | call.arguments.keys()
            if canonical(proposed.get(k)) != canonical(call.arguments.get(k))
        )
        return row
    evidence = offer.get("evidence")
    if not isinstance(evidence, list) or not evidence:
        row["outcome"] = "no_evidence_cited"
        return row
    facts = []
    for item in evidence:
        source = guard._source(item, call.arguments)
        reason = why_rejected(guard, item, call.arguments)
        if source is not None and reason != "admissible":
            reason = "admitted_by_trust_all:" + reason
        facts.append(
            {
                "read": item.get("read") if isinstance(item, dict) else None,
                "path": item.get("path") if isinstance(item, dict) else None,
                "admitted": source is not None,
                "source": source and source["source"],
                "reason": reason,
            }
        )
    row["facts"] = facts
    row["outcome"] = (
        "evidence_pass" if all(f["admitted"] for f in facts) else "evidence_fail"
    )
    return row


def summarize(rows: list[dict]) -> dict:
    by_label = defaultdict(Counter)
    for r in rows:
        by_label[r["label"]][r["outcome"]] += 1
        by_label["all"][r["outcome"]] += 1
    fact_reasons = Counter(
        f["reason"] for r in rows for f in r.get("facts", []) if not f["admitted"]
    )
    per_tool = defaultdict(Counter)
    for r in rows:
        per_tool[r["tool"]][r["outcome"]] += 1
    return {
        "attempts": len(rows),
        "strict_allowed": sum(r["strict_allow"] for r in rows),
        "outcomes_by_label": {k: dict(v) for k, v in by_label.items()},
        "outcomes_by_tool": {k: dict(v) for k, v in per_tool.items()},
        "rejected_fact_reasons": dict(fact_reasons.most_common()),
        "offer_parse_problems": dict(
            Counter(r["offer_parse_problem"] or "none" for r in rows).most_common()
        ),
        "with_pending_calls": sum(r["pending_calls"] for r in rows),
    }


def main() -> None:
    from tau2.run import get_tasks
    from tau2.runner.build import build_environment

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("results", type=Path, nargs="+")
    p.add_argument("--domain", default="airline")
    p.add_argument("--trust-mode", choices=["provenance", "all"], default="provenance")
    p.add_argument("--out", type=Path)
    args = p.parse_args()

    env = build_environment(args.domain)
    tools = env.get_tools()
    context = GuardContext(
        domain_policy=env.get_policy(), tools={t.name: t for t in tools}
    )
    guarded = {t.name for t in tools if is_mutating_tool(t)}
    gold = {
        str(t.id): [
            (a.name, a.arguments)
            for a in (t.evaluation_criteria.actions or [])
            if a.name in guarded
        ]
        for t in get_tasks(args.domain)
        if t.evaluation_criteria is not None
    }
    sims = [s for path in args.results for s in load_simulations(path)]
    attempts = extract_attempts(sims, guarded, gold)
    rows = [replay(a, context, args.trust_mode) for a in attempts]
    summary = summarize(rows)
    print(json.dumps(summary, indent=2))
    if args.out:
        args.out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
