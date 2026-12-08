import unittest
from unittest.mock import patch

from src.generator import LocalAnswerGenerator
from src.rag_workflow import build_rag_workflow


class FakeAnswerGenerator:
    def __init__(self):
        self.answered_with = None

    def check_relevance(self, question, retrieved_chunks):
        return any(item["relevant"] for item in retrieved_chunks)

    def rewrite_query(self, question, previous_query, retrieved_chunks):
        return f"{previous_query} refined"

    def answer(self, question, retrieved_chunks):
        self.answered_with = retrieved_chunks
        if not retrieved_chunks:
            return "No relevant evidence."
        return "Grounded answer."


class TestRAGWorkflow(unittest.TestCase):
    def test_rewrites_query_until_relevant_then_generates(self):
        generator = FakeAnswerGenerator()
        retrieved = [
            [{"text": "off topic", "relevant": False}],
            [{"text": "evidence", "relevant": True}],
        ]
        with patch("src.rag_workflow.retrieve", side_effect=retrieved) as search:
            result = build_rag_workflow(
                None,
                [],
                None,
                generator,
                max_rewrites=2,
            ).invoke(
                {
                    "question": "original question",
                    "search_query": "original question",
                    "rewrite_count": 0,
                }
            )

        self.assertEqual(search.call_args_list[0].args[0], "original question")
        self.assertEqual(search.call_args_list[1].args[0], "original question refined")
        self.assertEqual(result["rewrite_count"], 1)
        self.assertTrue(result["is_relevant"])
        self.assertEqual(result["answer"], "Grounded answer.")
        self.assertEqual(generator.answered_with[0]["text"], "evidence")

    def test_returns_no_evidence_after_rewrite_limit(self):
        generator = FakeAnswerGenerator()
        with patch(
            "src.rag_workflow.retrieve",
            return_value=[{"text": "off topic", "relevant": False}],
        ) as search:
            result = build_rag_workflow(
                None,
                [],
                None,
                generator,
                max_rewrites=2,
            ).invoke(
                {
                    "question": "original question",
                    "search_query": "original question",
                    "rewrite_count": 0,
                }
            )

        self.assertEqual(search.call_count, 3)
        self.assertEqual(result["rewrite_count"], 2)
        self.assertFalse(result["is_relevant"])
        self.assertEqual(result["answer"], "No relevant evidence.")
        self.assertEqual(generator.answered_with, [])


class TestGeneratorWorkflowPrompts(unittest.TestCase):
    def test_relevance_response_is_validated(self):
        generator = LocalAnswerGenerator("unused")
        passage = [{"text": "supporting passage"}]

        with patch.object(generator, "_generate", return_value="NO."):
            self.assertFalse(generator.check_relevance("question", passage))
        with patch.object(generator, "_generate", return_value="unclear"):
            with self.assertRaises(ValueError):
                generator.check_relevance("question", passage)

    def test_query_rewrite_is_trimmed_and_must_not_be_empty(self):
        generator = LocalAnswerGenerator("unused")
        with patch.object(generator, "_generate", return_value='"better query"'):
            self.assertEqual(
                generator.rewrite_query("question", "old query", []),
                "better query",
            )
        with patch.object(generator, "_generate", return_value="  "):
            with self.assertRaises(ValueError):
                generator.rewrite_query("question", "old query", [])


if __name__ == "__main__":
    unittest.main()
