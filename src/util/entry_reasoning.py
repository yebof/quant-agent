"""Storage format of a BUY's reasoning text (trades.reasoning).

The entry's own exit condition (thesis_invalid_if) goes FIRST, so the length
cap can only cut the thesis:

    Invalid if: <condition> | <thesis> (catalyst: <catalyst>)

Rows written before 2026-12-22 carry it as a suffix, "<thesis> (invalid if:
<condition>) (catalyst: ...)", clipped at 500 characters — often inside the
condition. `split_entry_reasoning` reads both.
"""

ENTRY_REASONING_MAX_CHARS = 1200

_PREFIX = "Invalid if: "
_SEP = " | "
_OLD_MARKER = "(invalid if: "
_CATALYST_MARKER = " (catalyst: "


def build_entry_reasoning(thesis: str, invalid_if: str = "",
                          catalyst: str | None = None) -> str:
    text = thesis
    if catalyst:
        text += f"{_CATALYST_MARKER}{catalyst})"
    condition = " ".join((invalid_if or "").split()).replace("|", "/")
    if condition:
        text = f"{_PREFIX}{condition}{_SEP}{text}"
    return text[:ENTRY_REASONING_MAX_CHARS]


def split_entry_reasoning(text: str | None) -> tuple[str | None, str]:
    """(exit condition or None, thesis) from a stored BUY reasoning."""
    text = (text if isinstance(text, str) else "").strip()
    if text.startswith(_PREFIX):
        condition, _, thesis = text[len(_PREFIX):].partition(_SEP)
        return condition.strip() or None, thesis.strip()
    thesis, marker, rest = text.rpartition(_OLD_MARKER)
    if not marker:
        return None, text
    condition, cat_marker, catalyst = rest.rpartition(_CATALYST_MARKER)
    if cat_marker:
        thesis = f"{thesis.strip()}{cat_marker}{catalyst}"
    else:
        condition = rest
    condition = condition.strip()
    if condition.endswith(")") and condition.count(")") > condition.count("("):
        condition = condition[:-1]
    else:
        condition += " [cut off when stored]"
    return " ".join(condition.split()), thesis.strip()


def exit_condition_line(condition: str | None, entry_date: str | None = None) -> str:
    """The prompt line PM, evening and the reviewer all show, never clipped."""
    if not condition:
        return ("Exit condition (thesis_invalid_if): not recorded for this entry "
                "— do not invent one")
    when = f", set {entry_date}" if entry_date else ""
    return f"Exit condition (thesis_invalid_if{when}): {condition}"
