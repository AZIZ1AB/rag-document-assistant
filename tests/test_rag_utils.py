import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

import pymupdf
from langchain_core.embeddings import Embeddings
from langchain_core.documents import Document

from src.pdf_processing import load_pdf_documents, split_into_chunks, create_chunks
from src.vector_store import (
    build_vector_store,
    load_vector_store,
    retrieve,
)
from src.evaluation import precision_at_k, recall_at_k, reciprocal_rank


class FakeEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [
            [0.5, 0.0] if text == "lower match" else [1.0, 0.0]
            for text in texts
        ]

    def embed_query(self, text):
        return [1.0, 0.0]


class TestChunking(unittest.TestCase):
    def test_pdf_loader_preserves_filename_and_one_based_page(self):
        with tempfile.TemporaryDirectory() as directory:
            pdf_path = Path(directory) / "notes.pdf"
            with pymupdf.open() as pdf:
                page = pdf.new_page()
                page.insert_text((72, 72), "A document page.")
                pdf.save(pdf_path)

            documents = load_pdf_documents(pdf_path)

        self.assertEqual(len(documents), 1)
        self.assertEqual(documents[0].page_content.strip(), "A document page.")
        self.assertEqual(documents[0].metadata["source"], "notes.pdf")
        self.assertEqual(documents[0].metadata["page"], 1)

    def test_empty_text(self):
        self.assertEqual(split_into_chunks(""), [])

    def test_chunks_overlap(self):
        text = "abcdefghijklmnopqrstuvwxyz"
        chunks = split_into_chunks(text, chunk_size=10, overlap=2)
        self.assertEqual(chunks[0], "abcdefghij")
        self.assertEqual(chunks[1], "ijklmnopqr")
        self.assertEqual("".join([chunks[0], chunks[1]]).count("i"), 2)

    def test_invalid_overlap(self):
        with self.assertRaises(ValueError):
            split_into_chunks("hello", chunk_size=10, overlap=10)

    def test_metadata_is_preserved(self):
        pages = [{"text": "A" * 25, "source": "notes.pdf", "page": 3}]
        chunks = create_chunks(pages, chunk_size=10, overlap=2)
        self.assertTrue(all(item["source"] == "notes.pdf" for item in chunks))
        self.assertTrue(all(item["page"] == 3 for item in chunks))
        self.assertEqual([item["id"] for item in chunks], list(range(len(chunks))))

    def test_langchain_documents_are_split_with_metadata(self):
        pages = [
            Document(
                page_content="A" * 25,
                metadata={"source": "notes.pdf", "page": 3},
            )
        ]
        chunks = create_chunks(pages, chunk_size=10, overlap=2)
        self.assertTrue(all(item["source"] == "notes.pdf" for item in chunks))
        self.assertTrue(all(item["page"] == 3 for item in chunks))


class TestLangChainRetriever(unittest.TestCase):
    def test_persisted_vector_store_retrieves_scored_documents(self):
        chunks = [
            {"id": 0, "text": "lower match", "source": "a.pdf", "page": 1, "chunk_id": 0},
            {"id": 1, "text": "best match", "source": "b.pdf", "page": 2, "chunk_id": 0},
        ]

        with tempfile.TemporaryDirectory() as directory:
            index_path = Path(directory) / "rag_index.faiss"
            chunks_path = Path(directory) / "chunks.json"
            with patch("src.vector_store.load_embedding_model", return_value=FakeEmbeddings()):
                build_vector_store(chunks, index_path, chunks_path)

            index, loaded_chunks = load_vector_store(index_path, chunks_path)
            results = retrieve(
                "question",
                index,
                loaded_chunks,
                FakeEmbeddings(),
                top_k=1,
            )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["text"], "best match")
        self.assertEqual(results[0]["source"], "b.pdf")
        self.assertEqual(results[0]["score"], 1.0)


class TestRetrievalMetrics(unittest.TestCase):
    def test_precision(self):
        self.assertAlmostEqual(precision_at_k([1, 2, 3, 4], {2, 4}, 4), 0.5)

    def test_recall(self):
        self.assertAlmostEqual(recall_at_k([1, 2, 3], {2, 4}, 3), 0.5)

    def test_reciprocal_rank(self):
        self.assertAlmostEqual(reciprocal_rank([7, 8, 9], {8}), 0.5)
        self.assertEqual(reciprocal_rank([1, 2], {4}), 0.0)


if __name__ == "__main__":
    unittest.main()
