"""Offline tool-quality and optional local-model evaluations."""

from __future__ import annotations

import argparse
import json
import re

from doc_qa.agent import DocumentQAAgent
from doc_qa.document import Page, PdfDocument


EVAL_PAGES = [
    Page(
        1,
        "Northstar plans to reduce office energy use by 30 percent by 2030. "
        "The company will install efficient lighting and improve building insulation. "
        "Quarterly energy reports will track progress toward the target.",
    ),
    Page(
        2,
        "Northstar will fund the program with a 2 million dollar facilities budget. "
        "The finance team will review spending every quarter. "
        "The program does not include employee travel emissions.",
    ),
    Page(
        3,
        "The customer support team will answer product questions within two business days. "
        "Managers will review response times each month.",
    ),
]

CASES = [
    {
        "question": "What is the energy reduction target and deadline?",
        "expected_page": 1,
        "expected_terms": ["30 percent", "2030"],
    },
    {
        "question": "How will the program be funded?",
        "expected_page": 2,
        "expected_terms": ["2 million", "facilities budget"],
    },
    {
        "question": "What is the customer support response time?",
        "expected_page": 3,
        "expected_terms": ["two business days"],
    },
]


def run_evaluation() -> dict[str, object]:
    document = PdfDocument(EVAL_PAGES, name="evaluation fixture")
    retrieval_hits = 0
    expected_fact_hits = 0
    summary = document.summarize(sentence_limit=8)
    summary_text = " ".join(str(item["text"]).lower() for item in summary)
    for case in CASES:
        results = document.search(str(case["question"]), limit=3)
        if any(result["page"] == case["expected_page"] for result in results):
            retrieval_hits += 1
        if all(term.lower() in summary_text for term in case["expected_terms"]):
            expected_fact_hits += 1

    count = len(CASES)
    return {
        "search_recall_at_3": round(retrieval_hits / count, 3),
        "summary_expected_fact_coverage": round(expected_fact_hits / count, 3),
        "cases": count,
        "summary_sentences": len(summary),
    }


def run_live_evaluation() -> dict[str, object]:
    document = PdfDocument(EVAL_PAGES, name="evaluation fixture")
    live_cases = [
        {
            "question": "Summarize this document.",
            "expected_tool": "summarize_pdf",
            "expected_terms": ["30 percent", "2 million"],
        },
        {
            "question": "What is the energy reduction target and deadline?",
            "expected_tool": "search_pdf",
            "expected_terms": ["30 percent", "2030"],
        },
        {
            "question": "How will the program be funded?",
            "expected_tool": "search_pdf",
            "expected_terms": ["2 million", "budget"],
        },
    ]
    correct_tools = 0
    grounded_answers = 0
    for case in live_cases:
        agent = DocumentQAAgent(document)
        answer = agent.answer(str(case["question"]))
        if case["expected_tool"] in agent.tool_calls:
            correct_tools += 1
        answer_lower = answer.lower()
        has_expected_facts = all(
            term.lower() in answer_lower for term in case["expected_terms"]
        )
        has_page_citation = re.search(r"\[p\.\s*\d+\]", answer_lower) is not None
        if has_expected_facts and has_page_citation:
            grounded_answers += 1

    count = len(live_cases)
    return {
        "tool_selection_accuracy": round(correct_tools / count, 3),
        "grounded_answer_rate": round(grounded_answers / count, 3),
        "cases": count,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PDF tool quality.")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Also evaluate the configured model's tool selection and answer grounding",
    )
    args = parser.parse_args()
    scores = run_evaluation()
    if args.live:
        scores["live_model"] = run_live_evaluation()
    print(json.dumps(scores, indent=2))
    if scores["search_recall_at_3"] < 1 or scores["summary_expected_fact_coverage"] < 1:
        raise SystemExit(1)
    if args.live and (
        scores["live_model"]["tool_selection_accuracy"] < 1
        or scores["live_model"]["grounded_answer_rate"] < 1
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
