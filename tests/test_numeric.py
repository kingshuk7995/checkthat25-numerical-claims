"""Unit tests for src/numeric.py on 30 hand-written claim and snippet pairs."""

from __future__ import annotations

from src.numeric import (
    NUMERIC_FEATURE_NAMES,
    extract_change_cues,
    extract_numeric_features,
    extract_quantities,
    format_computed_facts,
    match_quantities,
)

# 30 hand-written (claim, snippet, expected_min_claim_qtys, expected_kind)
TEST_CASES: list[tuple[str, str, int, str]] = [
    (
        "Half a million jobs were created in 2020.",
        "Only 500,000 jobs were added in 2020.",
        2,
        "plain",
    ),
    ("40,000 children disappear each year.", "Police logged 40000 missing reports.", 1, "plain"),
    ("Inflation rose between 10% and 15% in 2022.", "Inflation was 12% in 2022.", 2, "interval"),
    (
        "From 2015 to 2020, GDP grew steadily.",
        "Between 2015 and 2020 GDP increased.",
        1,
        "year_range",
    ),
    ("Unemployment fell by 5% in 2021.", "Joblessness dropped by 5% in 2021.", 2, "percent"),
    ("The bill costs $2.5 billion.", "The CBO estimated $2.5 billion cost.", 1, "currency"),
    (
        "Crime rate is 12 per 100,000 residents.",
        "The rate stood at 15 per 100,000.",
        1,
        "per_capita",
    ),
    (
        "Exports doubled between 2018 and 2021.",
        "Exports rose from 100 million to 200 million.",
        1,
        "year_range",
    ),
    (
        "Temperatures rose 10-15% above normal.",
        "Temperatures were 12% above normal.",
        1,
        "interval",
    ),
    (
        "More than 35,000 crore bulbs were sold.",
        "About 35 crore bulbs were distributed.",
        1,
        "plain",
    ),
    ("A quarter million people attended.", "Roughly 250,000 people attended.", 1, "plain"),
    ("Tax revenue increased by 18% in 2019.", "Tax receipts fell by 4% in 2019.", 2, "percent"),
    ("The project cost ₹500 crore.", "Official budget was ₹500 crore.", 1, "currency"),
    ("Population reached 1.4 billion in 2023.", "Census showed 1.4 billion in 2023.", 2, "plain"),
    ("Wages grew 3.5% per year.", "Wages grew 3.5% annually.", 1, "percent"),
    ("At least 1000 schools opened in 2018.", "Only 600 schools opened in 2018.", 2, "plain"),
    (
        "Debt tripled from 2010 to 2020.",
        "Debt went from $10 billion to $30 billion.",
        1,
        "year_range",
    ),
    ("Poverty halved in the 2015-2020 period.", "Poverty fell from 20% to 10%.", 1, "year_range"),
    ("Carbon emissions dropped by 12%.", "Emissions declined by 12%.", 1, "percent"),
    ("Per capita income is $4,000.", "Per capita income reached $4000.", 1, "currency"),
    ("Over 2.5 lakh farmers protested.", "Around 250,000 farmers joined.", 1, "plain"),
    ("Literacy rate is between 70% and 75%.", "Literacy rate was 74%.", 1, "interval"),
    ("Oil prices rose above $100 per barrel.", "Crude hit $105 a barrel.", 1, "currency"),
    ("Fewer than 500 cases were reported.", "Health ministry reported 420 cases.", 1, "plain"),
    ("Growth was 6.8% in 2017.", "Growth was 6.8% in 2018.", 2, "percent"),
    ("A million doses were shipped.", "Exactly 1,000,000 doses arrived.", 1, "plain"),
    ("Spending fell from 2019 to 2021.", "Spending increased in 2020.", 1, "year_range"),
    ("The grant was £15 million.", "The grant totaled £15 million.", 1, "currency"),
    ("Mortality is 25 per 1,000 births.", "Mortality was 20 per 1,000 births.", 1, "per_capita"),
    ("Half a billion users signed up.", "Platform reached 500 million users.", 1, "plain"),
]


def test_thirty_claim_snippet_pairs() -> None:
    assert len(TEST_CASES) == 30
    for claim, snippet, min_qtys, expected_kind in TEST_CASES:
        qtys = extract_quantities(claim)
        assert len(qtys) >= min_qtys, f"Failed qty count for: {claim}"
        assert any(q.kind == expected_kind for q in qtys), (
            f"Missing {expected_kind} in {claim}: {qtys}"
        )
        feats = extract_numeric_features(claim, [{"text": snippet}], top_k=5)
        assert len(feats) == len(NUMERIC_FEATURE_NAMES) == 16
        assert all(isinstance(x, float) for x in feats)


def test_half_million_and_comma_normalization() -> None:
    q1 = extract_quantities("Half a million workers")
    assert any(abs(q.value - 500_000.0) < 1e-3 for q in q1)
    q2 = extract_quantities("40,000 people")
    assert any(abs(q.value - 40_000.0) < 1e-3 for q in q2)


def test_context_overlap_matching_avoids_value_only() -> None:
    c_qtys = extract_quantities("GDP grew 5% in the fourth quarter.")
    e_qtys = extract_quantities(
        "Consumer price inflation reached 5% last month across major cities, "
        "whereas national GDP grew 9% in the fourth quarter."
    )
    matched, _ = match_quantities(c_qtys, e_qtys)
    assert len(matched) == 1
    # Context overlap ("gdp", "grew", "fourth", "quarter") must beat value-only match (5% == 5%)
    assert abs(matched[0][1].value - 9.0) < 1e-6


def test_change_cues_and_facts_prefix() -> None:
    cues = extract_change_cues("Exports doubled and unemployment fell by 5%.")
    assert any(c.kind == "multiplier" and c.magnitude == 2.0 for c in cues)
    assert any(c.kind == "delta" and c.direction == -1 and c.magnitude == 5.0 for c in cues)

    prefix = format_computed_facts(
        "Inflation was 12% in 2018.",
        [{"text": "Report says inflation was 15% in 2018."}],
    )
    assert prefix.startswith("Facts:")
    assert len(prefix) <= 160


if __name__ == "__main__":
    test_thirty_claim_snippet_pairs()
    test_half_million_and_comma_normalization()
    test_context_overlap_matching_avoids_value_only()
    test_change_cues_and_facts_prefix()
    print("All numeric tests passed!")
