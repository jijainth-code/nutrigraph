"""Citation marker parser for suggestion-agent output.

The agent's LLM wraps every specific day/meal reference in inline markers
like `[[day:2026-04-17]]` or `[[meal:grilled chicken salad]]`. This module
validates those markers against the same inputs that went into the prompt,
canonicalizes matched refs to the catalog's spelling, and downgrades any
hallucinated markers to plain text so the UI never renders a broken pill.

Public surface:
- `Citation` — one parsed marker (type, canonical ref, valid flag)
- `resolve_citations(texts, *, valid_dates, cluster_meals, raw_meals)`
  -> `(cleaned_texts, citations_per_text)`
"""

from __future__ import annotations

import re

from pydantic import BaseModel


# `[[type:ref]]` — non-greedy capture of the ref so we don't accidentally
# swallow a later `]]` elsewhere in the text. `type` is restricted to the
# two kinds we support so we never misinterpret brackets from the LLM.
_MARKER_RE = re.compile(r"\[\[(day|meal):(.+?)\]\]")

# Strict ISO-date guard used after extraction. Keeps malformed day refs
# from passing through even if they happened to be in the LLM's output
# with the right shape of brackets.
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class Citation(BaseModel):
    """One inline citation the LLM placed in a suggestion.

    The frontend uses this list only as a metadata lookup (what was cited,
    was it validated). The actual rendering is driven by parsing the
    markers back out of the `suggestions` text — that way the text can be
    stored verbatim in insights.csv and re-resolved later.
    """

    type: str    # "day" | "meal"
    ref: str     # ISO date for days, canonical raw_input string for meals
    valid: bool  # False = marker was stripped (ref didn't match a catalog)


def _normalize_meal(s: str) -> str:
    """Match a cited meal string against the catalog with forgiving rules.

    The LLM usually copies meal strings verbatim but occasionally inflects
    them (trailing period, capitalized first letter, stray whitespace). We
    lowercase + collapse whitespace before comparison so those minor
    drifts don't strip the citation. This is ONLY the comparison key — we
    still render the canonical catalog spelling in the UI.
    """
    return " ".join(s.strip().lower().split())


def resolve_citations(
    texts: list[str],
    *,
    valid_dates: list[str],
    cluster_meals: list[str],
    raw_meals: list[str],
) -> tuple[list[str], list[list[Citation]]]:
    """Validate inline markers in each suggestion, return (clean_texts, citations).

    For every `[[day:...]]` marker:
      - If the ref exactly matches an ISO date in `valid_dates`, keep the
        marker as-is and record a valid Citation.
      - Otherwise, strip the wrapper and leave the ref as plain text so
        the reader still sees what the LLM meant, and record an
        invalid Citation (surfaced to the API response for debugging).

    For every `[[meal:...]]` marker:
      - Normalize the ref and look it up in the union of cluster meals
        and 7-day raw meals. On hit we REWRITE the marker to the
        canonical catalog spelling so the UI's pill label is consistent
        across runs.
      - On miss, strip the wrapper (same fallback as days).

    Deduplication: each unique (type, canonical-ref) pair appears once in
    the per-suggestion citations list. The SAME marker may still appear
    multiple times in the text; the UI just renders them all identically.
    """
    date_set = set(valid_dates)

    # Build a lookup from normalized meal key -> canonical spelling. The
    # cluster is the primary source (habit vocabulary); raw_meals backs
    # it up for edge cases where the 7-day window contains a meal the
    # cluster filter happened to miss.
    meal_lookup: dict[str, str] = {}
    for m in list(cluster_meals) + list(raw_meals):
        if not m:
            continue
        key = _normalize_meal(m)
        # First-seen wins so cluster spellings take priority over raw
        # spellings when they only differ in whitespace/case.
        meal_lookup.setdefault(key, m)

    out_texts: list[str] = []
    out_citations: list[list[Citation]] = []

    for text in texts:
        seen: set[tuple[str, str]] = set()
        per: list[Citation] = []

        def _replace(m: re.Match) -> str:
            kind = m.group(1)
            ref_raw = m.group(2).strip()

            if kind == "day":
                ok = bool(_ISO_DATE_RE.match(ref_raw)) and ref_raw in date_set
                canonical = ref_raw
            else:  # meal
                canonical_hit = meal_lookup.get(_normalize_meal(ref_raw))
                ok = canonical_hit is not None
                canonical = canonical_hit or ref_raw

            key = (kind, canonical)
            if key not in seen:
                seen.add(key)
                per.append(Citation(type=kind, ref=canonical, valid=ok))

            if ok:
                # Re-emit the marker with the canonical ref. For days the
                # ref is unchanged; for meals this normalizes casing /
                # whitespace to what's actually in the catalog.
                return f"[[{kind}:{canonical}]]"
            # Invalid -> downgrade to plain text so the reader still sees
            # what the LLM meant without broken bracket syntax.
            return canonical

        cleaned = _MARKER_RE.sub(_replace, text)
        out_texts.append(cleaned)
        out_citations.append(per)

    return out_texts, out_citations


__all__ = ["Citation", "resolve_citations"]
