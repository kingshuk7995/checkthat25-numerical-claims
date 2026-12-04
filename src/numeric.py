"""Structured quantity, interval, temporal, and change-cue extraction for numerical claims."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

_UNIT_SCALE: dict[str, float] = {
    "": 1.0,
    "thousand": 1e3,
    "lakh": 1e5,
    "lakhs": 1e5,
    "million": 1e6,
    "m": 1e6,
    "mn": 1e6,
    "crore": 1e7,
    "crores": 1e7,
    "billion": 1e9,
    "b": 1e9,
    "bn": 1e9,
    "trillion": 1e12,
    "t": 1e12,
}

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "in",
        "on",
        "at",
        "of",
        "to",
        "for",
        "by",
        "and",
        "or",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "has",
        "have",
        "had",
        "that",
        "this",
        "with",
        "from",
        "as",
        "it",
        "its",
        "than",
        "between",
    }
)

_CURRENCY_SYMS = ("$", "£", "€", "₹")
_CURRENCY_WORDS = r"(?:dollars?|usd|rupees?|inr|pounds?|gbp|euros?|eur)"
_SCALE_WORDS = r"(?:thousand|lakhs?|million|crores?|billion|trillion|mn|bn)"
_NUM_PAT = r"\d[\d,]*(?:\.\d+)?"

_YEAR_RANGE_RE = re.compile(
    r"\b(?:between|from)?\s*(1[89]\d{2}|20[0-3]\d)\s*(?:-|–|—|to|and)\s*(1[89]\d{2}|20[0-3]\d)\b",
    re.IGNORECASE,
)
_BETWEEN_INTERVAL_RE = re.compile(
    rf"\bbetween\s+([$£€₹]?\s*{_NUM_PAT}\s*(?:%|percent|{_SCALE_WORDS})?)\s+and\s+([$£€₹]?\s*{_NUM_PAT}\s*(?:%|percent|{_SCALE_WORDS})?)\b",
    re.IGNORECASE,
)
_HYPHEN_INTERVAL_RE = re.compile(
    rf"(?<!\w)({_NUM_PAT})\s*(?:-|–|to)\s*({_NUM_PAT})\s*(%|percent|{_SCALE_WORDS})?\b",
    re.IGNORECASE,
)
_WORD_FRACTION_RE = re.compile(
    r"\b(?:(half|quarter|one-half|one-quarter)\s+(?:(?:of\s+)?(?:a|an)\s+)?|(a|an)\s+)(thousand|lakh|lakhs|million|crore|crores|billion|trillion)\b",
    re.IGNORECASE,
)
_SINGLE_QTY_RE = re.compile(
    rf"(?P<curr_pre>[$£€₹])?\s*(?P<num>{_NUM_PAT})\s*(?P<pct>%|percent|percentage)?\s*(?P<scale>{_SCALE_WORDS})?\s*(?P<curr_post>{_CURRENCY_WORDS})?\s*(?P<rate>per\s+capita|per\s+100,?000|per\s+1,?000|per\s+year|per\s+day|/year|/day)?",
    re.IGNORECASE,
)
_YEAR_RE = re.compile(r"\b(1[89]\d{2}|20[0-3]\d)\b")
_TOKEN_RE = re.compile(r"[a-z0-9%$£€₹]+")

# Change & comparator cues: (pattern, direction, kind, default_ratio)
_CHANGE_CUES: list[tuple[re.Pattern[str], int, str, float | None]] = [
    (re.compile(r"\b(doubled|twofold|2x)\b", re.I), 1, "multiplier", 2.0),
    (re.compile(r"\b(tripled|threefold|3x)\b", re.I), 1, "multiplier", 3.0),
    (re.compile(r"\b(halved|cut in half)\b", re.I), -1, "multiplier", 0.5),
    (
        re.compile(
            rf"\b(?:increased|rose|grew|jumped|up)\s+(?:by\s+)?({_NUM_PAT})\s*(%|percent)?", re.I
        ),
        1,
        "delta",
        None,
    ),
    (
        re.compile(rf"\b(?:increase|rise|growth|jump)\s+of\s+({_NUM_PAT})\s*(%|percent)?", re.I),
        1,
        "delta",
        None,
    ),
    (
        re.compile(
            rf"\b(?:decreased|fell|dropped|declined|down)\s+(?:by\s+)?({_NUM_PAT})\s*(%|percent)?",
            re.I,
        ),
        -1,
        "delta",
        None,
    ),
    (
        re.compile(rf"\b(?:decrease|drop|decline|fall)\s+of\s+({_NUM_PAT})\s*(%|percent)?", re.I),
        -1,
        "delta",
        None,
    ),
    (
        re.compile(r"\b(more than|at least|greater than|above|over|exceeds?)\b", re.I),
        1,
        "bound",
        None,
    ),
    (re.compile(r"\b(less than|at most|fewer than|below|under)\b", re.I), -1, "bound", None),
]


@dataclass(frozen=True)
class Quantity:
    """Structured quantity or interval extracted from text."""

    value: float
    value_high: float | None
    unit_class: str  # "plain" | "percent" | "currency" | "per_capita" | "year"
    scale: float
    kind: (
        str  # "plain" | "percent" | "currency" | "per_capita" | "year" | "year_range" | "interval"
    )
    raw: str
    context_tokens: frozenset[str]


@dataclass(frozen=True)
class ChangeCue:
    """Comparator or directional change cue."""

    direction: int  # +1 (increase/upper) or -1 (decrease/lower)
    kind: str  # "multiplier" | "delta" | "bound"
    magnitude: float | None
    is_percent: bool


def _context_window(text: str, char_start: int, char_end: int, window: int = 8) -> frozenset[str]:
    left_toks = _TOKEN_RE.findall(text[:char_start].lower())[-window:]
    right_toks = _TOKEN_RE.findall(text[char_end:].lower())[:window]
    return frozenset(t for t in left_toks + right_toks if t not in _STOPWORDS and not t.isdigit())


def _parse_single_fragment(frag: str) -> tuple[float, str, float] | None:
    m = _SINGLE_QTY_RE.search(frag)
    if not m:
        return None
    try:
        val = float(m.group("num").replace(",", ""))
    except ValueError:
        return None
    scale_word = (m.group("scale") or "").lower()
    scale = _UNIT_SCALE.get(scale_word, 1.0)
    if m.group("pct"):
        unit_class = "percent"
    elif m.group("rate"):
        unit_class = "per_capita"
    elif m.group("curr_pre") or m.group("curr_post"):
        unit_class = "currency"
    else:
        unit_class = "plain"
    return val * scale, unit_class, scale


def extract_quantities(text: str) -> list[Quantity]:
    """Extract structured quantities, intervals, and years from text."""
    if not text:
        return []
    quantities: list[Quantity] = []
    used_spans: list[tuple[int, int]] = []

    def _overlaps(s: int, e: int) -> bool:
        return any(not (e <= us or s >= ue) for us, ue in used_spans)

    # 1. Year ranges (e.g., "2015-2020", "between 2015 and 2020")
    for m in _YEAR_RANGE_RE.finditer(text):
        y1, y2 = int(m.group(1)), int(m.group(2))
        lo, hi = min(y1, y2), max(y1, y2)
        s, e = m.span()
        used_spans.append((s, e))
        quantities.append(
            Quantity(
                value=float(lo),
                value_high=float(hi),
                unit_class="year",
                scale=1.0,
                kind="year_range",
                raw=m.group(0),
                context_tokens=_context_window(text, s, e),
            )
        )

    # 2. "between X and Y" intervals
    for m in _BETWEEN_INTERVAL_RE.finditer(text):
        s, e = m.span()
        if _overlaps(s, e):
            continue
        p1 = _parse_single_fragment(m.group(1))
        p2 = _parse_single_fragment(m.group(2))
        if p1 and p2:
            v1, u1, sc1 = p1
            v2, u2, sc2 = p2
            # Propagate trailing scale/unit if omitted on first bound (e.g. "between 10 and 15%")
            if u1 == "plain" and u2 != "plain":
                u1 = u2
            if sc1 == 1.0 and sc2 > 1.0:
                v1 *= sc2
                sc1 = sc2
            used_spans.append((s, e))
            quantities.append(
                Quantity(
                    value=min(v1, v2),
                    value_high=max(v1, v2),
                    unit_class=u1,
                    scale=max(sc1, sc2),
                    kind="interval",
                    raw=m.group(0),
                    context_tokens=_context_window(text, s, e),
                )
            )

    # 3. Hyphen/to intervals (e.g. "10-15%", "10 to 15 million")
    for m in _HYPHEN_INTERVAL_RE.finditer(text):
        s, e = m.span()
        if _overlaps(s, e):
            continue
        try:
            v1 = float(m.group(1).replace(",", ""))
            v2 = float(m.group(2).replace(",", ""))
        except ValueError:
            continue
        tail = (m.group(3) or "").lower()
        if tail in ("%", "percent"):
            u_cls, scale = "percent", 1.0
        else:
            scale = _UNIT_SCALE.get(tail, 1.0)
            u_cls = "plain"
        used_spans.append((s, e))
        quantities.append(
            Quantity(
                value=min(v1, v2) * scale,
                value_high=max(v1, v2) * scale,
                unit_class=u_cls,
                scale=scale,
                kind="interval",
                raw=m.group(0),
                context_tokens=_context_window(text, s, e),
            )
        )

    # 4. Word fractions ("half a million", "quarter billion", "a million")
    for m in _WORD_FRACTION_RE.finditer(text):
        s, e = m.span()
        if _overlaps(s, e):
            continue
        frac_word = (m.group(1) or "").lower()
        mult = 0.5 if "half" in frac_word else (0.25 if "quarter" in frac_word else 1.0)
        scale = _UNIT_SCALE.get(m.group(3).lower(), 1.0)
        used_spans.append((s, e))
        quantities.append(
            Quantity(
                value=mult * scale,
                value_high=None,
                unit_class="plain",
                scale=scale,
                kind="plain",
                raw=m.group(0),
                context_tokens=_context_window(text, s, e),
            )
        )

    # 5. Standalone numbers & years
    for m in _SINGLE_QTY_RE.finditer(text):
        s, e = m.span()
        if _overlaps(s, e):
            continue
        raw_num = m.group("num")
        try:
            val = float(raw_num.replace(",", ""))
        except ValueError:
            continue

        scale_word = (m.group("scale") or "").lower()
        scale = _UNIT_SCALE.get(scale_word, 1.0)
        has_pct = bool(m.group("pct"))
        has_curr = bool(m.group("curr_pre") or m.group("curr_post"))
        has_rate = bool(m.group("rate"))

        # Check if standalone 4-digit year without currency/percent/scale
        if (
            not has_pct
            and not has_curr
            and not has_rate
            and scale == 1.0
            and _YEAR_RE.fullmatch(raw_num.strip())
        ):
            quantities.append(
                Quantity(
                    value=val,
                    value_high=None,
                    unit_class="year",
                    scale=1.0,
                    kind="year",
                    raw=m.group(0).strip(),
                    context_tokens=_context_window(text, s, e),
                )
            )
            continue

        if has_pct:
            u_cls, kind = "percent", "percent"
        elif has_rate:
            u_cls, kind = "per_capita", "per_capita"
        elif has_curr:
            u_cls, kind = "currency", "currency"
        else:
            u_cls, kind = "plain", "plain"

        quantities.append(
            Quantity(
                value=val * scale,
                value_high=None,
                unit_class=u_cls,
                scale=scale,
                kind=kind,
                raw=m.group(0).strip(),
                context_tokens=_context_window(text, s, e),
            )
        )

    return quantities


def extract_change_cues(text: str) -> list[ChangeCue]:
    """Detect comparator and directional change cues in text."""
    cues: list[ChangeCue] = []
    for pat, direction, kind, default_ratio in _CHANGE_CUES:
        for m in pat.finditer(text):
            mag = default_ratio
            is_pct = False
            if kind == "delta" and m.lastindex and m.lastindex >= 1:
                try:
                    mag = float(m.group(1).replace(",", ""))
                except (ValueError, TypeError):
                    mag = None
                if m.lastindex >= 2 and m.group(2):
                    is_pct = True
            cues.append(ChangeCue(direction=direction, kind=kind, magnitude=mag, is_percent=is_pct))
    return cues


def match_quantities(
    claim_qtys: list[Quantity],
    ev_qtys: list[Quantity],
) -> tuple[list[tuple[Quantity, Quantity]], int]:
    """Match each claim quantity to best snippet quantity with same unit_class + context overlap.

    Returns:
        (matched_pairs, unit_mismatch_count)
    """
    matched: list[tuple[Quantity, Quantity]] = []
    unit_mismatches = 0
    for cq in claim_qtys:
        same_unit = [eq for eq in ev_qtys if eq.unit_class == cq.unit_class]
        if not same_unit:
            if ev_qtys:
                unit_mismatches += 1
            continue

        def _score(eq: Quantity, cq: Quantity = cq) -> tuple[int, float]:
            overlap = len(cq.context_tokens & eq.context_tokens)
            # Tie-break by closeness in value, never match on value alone first
            rel = abs(cq.value - eq.value) / max(abs(cq.value), 1.0)
            return (overlap, -rel)

        best_eq = max(same_unit, key=_score)
        matched.append((cq, best_eq))
    return matched, unit_mismatches


def _rel_diff(c_val: float, e_val: float) -> float:
    return abs(c_val - e_val) / max(abs(c_val), 1.0)


def _interval_overlap_ratio(c: Quantity, e: Quantity) -> float:
    c_hi = c.value_high if c.value_high is not None else c.value
    e_hi = e.value_high if e.value_high is not None else e.value
    inter = max(0.0, min(c_hi, e_hi) - max(c.value, e.value))
    union = max(c_hi, e_hi) - min(c.value, e.value)
    if union <= 0.0:
        return 1.0 if abs(c.value - e.value) <= 1e-6 else 0.0
    return inter / union


NUMERIC_FEATURE_NAMES: list[str] = [
    "num_best_rel_diff",
    "num_min_rel_diff",
    "num_mean_rel_diff",
    "num_ev_in_claim_interval_frac",
    "num_claim_in_ev_interval_frac",
    "num_interval_overlap_ratio",
    "num_date_range_containment",
    "num_min_year_distance",
    "num_mean_year_distance",
    "num_ratio_check_error",
    "num_has_ratio_cue",
    "num_direction_agreement",
    "num_unmatched_claim_qty_frac",
    "num_unit_mismatch_frac",
    "num_n_claim_intervals",
    "num_n_ev_intervals",
]


def extract_numeric_features(
    claim: str,
    evidences: list[dict[str, Any]],
    top_k: int = 5,
) -> list[float]:
    """Extract 16 structured numeric, interval, temporal, and change-cue features."""
    claim_qtys = extract_quantities(claim)
    ev_text = " ".join(e.get("text", "") for e in evidences[:top_k])
    ev_qtys = extract_quantities(ev_text)

    non_year_c = [q for q in claim_qtys if q.unit_class != "year"]
    non_year_e = [q for q in ev_qtys if q.unit_class != "year"]
    matched, unit_mismatches = match_quantities(non_year_c, non_year_e)

    if matched:
        rels = [_rel_diff(cq.value, eq.value) for cq, eq in matched]
        best_rel = float(rels[0])
        min_rel = float(min(rels))
        mean_rel = float(sum(rels) / len(rels))
    else:
        best_rel = 1.0
        min_rel = 1.0
        mean_rel = 1.0

    # Interval containment & overlap
    c_intervals = [q for q in claim_qtys if q.kind in ("interval", "year_range")]
    e_intervals = [q for q in ev_qtys if q.kind in ("interval", "year_range")]

    ev_in_c = 0
    for ci in c_intervals:
        c_hi = ci.value_high if ci.value_high is not None else ci.value
        if any(eq.unit_class == ci.unit_class and ci.value <= eq.value <= c_hi for eq in ev_qtys):
            ev_in_c += 1
    ev_in_claim_frac = ev_in_c / max(len(c_intervals), 1)

    c_in_ev = 0
    for cq in claim_qtys:
        if any(
            ei.unit_class == cq.unit_class
            and ei.value <= cq.value <= (ei.value_high if ei.value_high is not None else ei.value)
            for ei in e_intervals
        ):
            c_in_ev += 1
    claim_in_ev_frac = c_in_ev / max(len(claim_qtys), 1)

    overlaps = [
        _interval_overlap_ratio(ci, ei)
        for ci in c_intervals
        for ei in e_intervals
        if ci.unit_class == ei.unit_class
    ]
    interval_overlap = float(sum(overlaps) / len(overlaps)) if overlaps else 0.0

    # Date-range containment & year distances
    c_years = [q for q in claim_qtys if q.kind == "year"]
    e_years = [q for q in ev_qtys if q.kind == "year"]
    c_yranges = [q for q in claim_qtys if q.kind == "year_range"]
    e_yranges = [q for q in ev_qtys if q.kind == "year_range"]

    date_contained = float(
        any(
            ei.value <= cy.value <= (ei.value_high or ei.value)
            for cy in c_years
            for ei in e_yranges
        )
        or any(
            ci.value <= ey.value <= (ci.value_high or ci.value)
            for ey in e_years
            for ci in c_yranges
        )
    )

    year_dists = [abs(cy.value - ey.value) for cy in c_years for ey in e_years]
    min_year_dist = float(min(year_dists)) if year_dists else 100.0
    mean_year_dist = float(sum(year_dists) / len(year_dists)) if year_dists else 100.0

    # Ratio & direction agreement
    c_cues = extract_change_cues(claim)
    e_cues = extract_change_cues(ev_text)

    ratio_err = 0.0
    has_ratio_cue = 0.0
    for cc in c_cues:
        if cc.kind in ("multiplier", "delta") and cc.magnitude is not None:
            has_ratio_cue = 1.0
            # Compare against ratio of two largest non-year evidence quantities if available
            vals = sorted({abs(eq.value) for eq in non_year_e if eq.value > 0})
            if len(vals) >= 2:
                if cc.kind == "multiplier":
                    computed = vals[-1] / vals[0]
                    ratio_err = min(abs(computed - cc.magnitude) / max(cc.magnitude, 1.0), 5.0)
                elif cc.is_percent:
                    computed_pct = ((vals[-1] - vals[0]) / vals[0]) * 100.0
                    ratio_err = min(abs(computed_pct - cc.magnitude) / max(cc.magnitude, 1.0), 5.0)
            break

    if c_cues and e_cues:
        c_dir = sum(c.direction for c in c_cues)
        e_dir = sum(e.direction for e in e_cues)
        if c_dir != 0 and e_dir != 0:
            dir_agree = 1.0 if (c_dir > 0) == (e_dir > 0) else -1.0
        else:
            dir_agree = 0.0
    else:
        dir_agree = 0.0

    n_c = len(non_year_c)
    unmatched_frac = (n_c - len(matched)) / max(n_c, 1) if n_c > 0 else 0.0
    unit_mismatch_frac = unit_mismatches / max(n_c, 1) if n_c > 0 else 0.0

    return [
        best_rel,
        min_rel,
        mean_rel,
        float(ev_in_claim_frac),
        float(claim_in_ev_frac),
        interval_overlap,
        date_contained,
        min_year_dist,
        mean_year_dist,
        float(ratio_err),
        has_ratio_cue,
        dir_agree,
        float(unmatched_frac),
        float(unit_mismatch_frac),
        float(len(c_intervals)),
        float(len(e_intervals)),
    ]


def format_computed_facts(
    claim: str,
    evidences: list[dict[str, Any]],
    top_k: int = 5,
    max_chars: int = 160,
) -> str:
    """Build a compact (~30 token) computed-facts prefix for encoders and LLMs."""
    claim_qtys = extract_quantities(claim)
    if not claim_qtys:
        return ""

    ev_text = " ".join(e.get("text", "") for e in evidences[:top_k])
    ev_qtys = extract_quantities(ev_text)

    non_year_c = [q for q in claim_qtys if q.unit_class != "year"]
    non_year_e = [q for q in ev_qtys if q.unit_class != "year"]
    matched, _ = match_quantities(non_year_c, non_year_e)

    parts: list[str] = []
    if matched:
        cq, eq = matched[0]
        rel = _rel_diff(cq.value, eq.value)
        parts.append(f"claim {cq.raw}")
        parts.append(f"best ev {eq.raw}")
        parts.append(f"rel diff {rel:.2f}")
    elif non_year_c:
        parts.append(f"claim {non_year_c[0].raw}")
        parts.append("no unit match")

    c_intervals = [q for q in claim_qtys if q.kind in ("interval", "year_range")]
    if c_intervals:
        ci = c_intervals[0]
        c_hi = ci.value_high if ci.value_high is not None else ci.value
        inside = any(
            eq.unit_class == ci.unit_class and ci.value <= eq.value <= c_hi for eq in ev_qtys
        )
        parts.append(f"range {'inside' if inside else 'outside'}")

    c_years = [q for q in claim_qtys if q.kind == "year"]
    e_years = [q for q in ev_qtys if q.kind == "year"]
    if c_years and e_years:
        min_d = min(abs(cy.value - ey.value) for cy in c_years for ey in e_years)
        parts.append(f"year gap {int(min_d)}")

    if not parts:
        return ""
    line = "Facts: " + "; ".join(parts)
    if len(line) > max_chars:
        line = line[: max_chars - 3].rstrip() + "..."
    return line
