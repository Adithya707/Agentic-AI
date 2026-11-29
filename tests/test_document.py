import unittest
from types import SimpleNamespace

from doc_qa.agent import DocumentQAAgent
from doc_qa.document import Page, PdfDocument
from doc_qa.evaluate import run_evaluation


class PdfDocumentTests(unittest.TestCase):
    def setUp(self):
        self.document = PdfDocument(
            [
                Page(1, "The annual plan sets a 30 percent energy reduction target by 2030."),
                Page(2, "A two million dollar facilities budget funds the program."),
            ]
        )

    def test_search_ranks_matching_page(self):
        results = self.document.search("energy reduction target")
        self.assertEqual(results[0]["page"], 1)

    def test_summary_preserves_page_citations(self):
        summary = self.document.summarize()
        self.assertTrue(summary)
        self.assertTrue(all("page" in item and "text" in item for item in summary))

    def test_empty_document_fails_explicitly(self):
        with self.assertRaisesRegex(ValueError, "no extractable text"):
            PdfDocument([Page(1, " \n ")])

    def test_eval_benchmark_meets_quality_thresholds(self):
        scores = run_evaluation()
        self.assertEqual(scores["search_recall_at_3"], 1)
        self.assertEqual(scores["summary_expected_fact_coverage"], 1)

    def test_agent_executes_selected_search_tool(self):
        tool_call = SimpleNamespace(
            id="call-1",
            function=SimpleNamespace(
                name="search_pdf",
                arguments='{"query":"energy reduction target"}',
            ),
        )
        tool_message = SimpleNamespace(
            tool_calls=[tool_call],
            content=None,
        )
        final_message = SimpleNamespace(
            tool_calls=None,
            content="The target is 30 percent [p. 1].",
        )

        class FakeCompletions:
            def __init__(self):
                self.responses = [tool_message, final_message]

            def create(self, **_kwargs):
                return SimpleNamespace(choices=[SimpleNamespace(message=self.responses.pop(0))])

        fake_client = SimpleNamespace(
            chat=SimpleNamespace(completions=FakeCompletions())
        )
        agent = DocumentQAAgent(self.document, client=fake_client)

        self.assertIn("30 percent", agent.answer("What is the energy target?"))
        self.assertEqual(agent.tool_calls, ["search_pdf"])


if __name__ == "__main__":
    unittest.main()
