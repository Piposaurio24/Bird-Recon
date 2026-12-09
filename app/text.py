"""Text helpers for the app (no model imports, so they can be tested quickly)."""

from __future__ import annotations

import re

# A full stop followed by a space ends a sentence, unless it closes a one-letter abbreviation:
# initials ("Stephen C. Lougheed"), abbreviated genus or species ("L. d. dominicanus", "T. f."),
# or "e.g." / "i.e.".
SENTENCE_END = re.compile(r"(?<![ .(][A-Za-z])\.(?= )")


def whole_sentences(text: str, limit: int) -> str:
    """Up to `limit` characters, ending at a full stop. iNaturalist's Wikipedia summaries
    are themselves cut off mid-sentence ("..."), so never show the tail as it comes."""
    text = text.removesuffix("...").strip()
    if len(text) <= limit and text.endswith("."):
        return text
    ends = [m.end() for m in SENTENCE_END.finditer(text[: limit + 1])]
    return text[: ends[-1]] if ends else text[:limit].rsplit(" ", 1)[0] + "…"
