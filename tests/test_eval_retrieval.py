"""Tests for the offline retrieval proxy metrics (src/eval_retrieval.py)."""

from __future__ import annotations

import pytest

from src.eval_retrieval import _tokens, evaluate_ranking, is_relevant

ARTICLE = (
    "The ministry report shows that 36 crore LED bulbs were distributed under the "
    "Ujala scheme by March 2020, far below the claimed figure."
)
CLAIM = "The government distributed 35,000 crore LED bulbs."


def _toks() -> tuple[set[str], set[str], set[str]]:
    doc, claim = _tokens(ARTICLE), _tokens(CLAIM)
    return doc, claim, doc - claim


def test_is_relevant_requires_novel_article_content() -> None:
    doc, claim, novel = _toks()
    # Overlaps the article with information beyond the claim -> relevant.
    assert is_relevant(
        "Ministry report: 36 crore LED bulbs distributed by March 2020.", doc, claim, novel
    )
    # Only repeats the claim -> not relevant, even though it overlaps the article.
    assert not is_relevant(CLAIM, doc, claim, novel)
    # Unrelated passage -> not relevant.
    assert not is_relevant("Football club signs a new striker for the season.", doc, claim, novel)


def test_evaluate_ranking_mrr_and_hits() -> None:
    rel = {"text": "Ministry report: 36 crore LED bulbs distributed under Ujala by March 2020."}
    irr = {"text": "Football club signs a new striker for the season."}
    rows = [{"claim": CLAIM, "doc": ARTICLE}] * 2
    # Claim 1: relevant passage at rank 2; claim 2: no relevant passage in the top 5,
    # one at rank 6 (counts for Hit@10 only).
    evidences = [[irr, rel, irr], [irr, irr, irr, irr, irr, rel]]
    m = evaluate_ranking(rows, evidences, order_fn=lambda cs: cs)
    assert m["mrr@1"] == pytest.approx(0.0)
    assert m["mrr@5"] == pytest.approx(0.25)  # (1/2 + 0) / 2
    assert m["hit@5"] == pytest.approx(0.5)
    assert m["hit@10"] == pytest.approx(1.0)
