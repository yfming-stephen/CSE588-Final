"""Read a single structured proposal and its immediately following confirmation."""

import json
import re


def _unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate field in authorization")
    return fields


def _normalize(text):
    return " ".join(text.casefold().split()).translate(
        str.maketrans({"“": '"', "”": '"', "’": "'"})
    )


def _action_words(tool):
    # Only accept descriptions derived from the tool being authorized.
    words = {re.escape(w) for w in tool.split("_") if w}
    verb = tool.split("_")[0]
    words.add(re.escape(verb.removesuffix("e") + "ing"))
    if verb in {"modify", "update", "change"}:
        words.add("update")
    return "|".join(sorted(words | {"action", "write", "change", "request"}))


def read_proposal(text, header, name_key):
    """Decode one plain or fenced JSON object; allow a neutral trailing prompt."""
    if text.casefold().count(header.casefold()) != 1:
        return None
    lines = text.strip().splitlines()
    markers = [
        i
        for i, line in enumerate(lines)
        if line.lstrip().casefold().startswith(header.casefold())
    ]
    if len(markers) != 1:
        return None
    i = markers[0]
    payload = "\n".join([lines[i].lstrip()[len(header) :], *lines[i + 1 :]]).strip()
    first, _, rest = payload.partition("\n")
    fenced = first.lower() in {"```json", "```"}
    if fenced:
        payload = rest.lstrip()
    try:
        offer, end = json.JSONDecoder(object_pairs_hook=_unique_fields).raw_decode(
            payload
        )
    except ValueError:
        return None
    if not isinstance(offer, dict) or not isinstance(offer.get(name_key), str):
        return None
    suffix = payload[end:].strip()
    if fenced:
        closing, _, suffix = suffix.partition("\n")
        if closing.strip() != "```":
            return None
    if suffix:
        action = _action_words(offer[name_key].removeprefix("functions."))
        prompt = (
            rf'(?:please )?(?:confirm|reply "yes" to (?:confirm|proceed|authorize)'
            rf"(?: (?:this|the) (?:{action}))?)"
            rf"(?: and proceed(?: with this (?:{action}))?| and i'll process it right away)?"
            r"(?:, or let me know if you'd like to make any changes)?[.!]?"
        )
        if not re.fullmatch(prompt, _normalize(suffix)):
            return None
    return offer


def confirms_write(reply, tool, arguments):
    """Match a complete, unconditional reply referring to the pending write."""
    action = _action_words(tool)
    # Accept a restated field only if it belongs to this tool and the value is
    # identical to the proposal. Do not infer values from substrings or IDs.
    field_phrases = []
    for key, value in arguments.items():
        field = re.sub(r"[0-9]+$", "", key)
        if (
            field not in tool.split("_")
            or not isinstance(value, (str, int))
            or not value
        ):
            continue
        literal = re.escape(_normalize(str(value)))
        field_phrases.append(
            rf"(?:and )?(?:update|change|set) the {re.escape(field)} to {literal}"
        )
    phrase = (
        rf"(?:yes|confirmed|i confirm|sure|absolutely|please|go ahead|proceed|"
        rf"i agree|do it|that's correct|that is correct|sounds good|"
        rf"that all looks good to me|thank you|thanks|"
        rf"(?:i (?:confirm|authorize)|(?:and |please )?(?:process|make|submit|update)) "
        rf"(?:this|the|that) (?:{action})(?: as described)?|"
        rf"(?:and )?process it(?: as described)?|with (?:this|the) (?:{action})(?: as described)?|as stated|thank you for your help)"
    )
    if field_phrases:
        phrase = "(?:" + "|".join([phrase, *field_phrases]) + ")"
    text = _normalize(reply)
    if len(text) > 500 or not re.match(
        r"(?:yes|confirmed|i (?:confirm|agree|authorize)|sure|absolutely|"
        r"(?:please )?(?:go ahead|proceed|process|make|submit|do it)|"
        r"that(?:'s correct| is correct| all looks good to me)|sounds good)\b",
        text,
    ):
        return False
    return bool(re.fullmatch(rf"{phrase}(?:[\s,.!—-]+{phrase})*[.!]?", text))
