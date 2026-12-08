import json
from pathlib import Path

import faiss
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_huggingface import HuggingFaceEmbeddings
from pydantic import ConfigDict

from src.config import EMBEDDING_MODEL


def load_embedding_model(model_name=EMBEDDING_MODEL):
    return HuggingFaceEmbeddings(
        model_name=model_name,
        encode_kwargs={"normalize_embeddings": True},
    )


def build_vector_store(chunks, index_path, chunks_path, model_name=EMBEDDING_MODEL):
    """Embed chunks and persist a FAISS index plus aligned metadata."""
    if not chunks:
        raise ValueError("No text chunks were found. Check your PDF files.")

    documents = [
        Document(
            page_content=item["text"],
            metadata={
                key: value
                for key, value in item.items()
                if key != "text"
            },
        )
        for item in chunks
    ]
    vector_store = FAISS.from_documents(
        documents,
        load_embedding_model(model_name),
        distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,
    )

    index_path = Path(index_path)
    chunks_path = Path(chunks_path)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    chunks_path.parent.mkdir(parents=True, exist_ok=True)

    faiss.write_index(vector_store.index, str(index_path))
    with chunks_path.open("w", encoding="utf-8") as file:
        json.dump(chunks, file, ensure_ascii=False, indent=2)

    return len(chunks)


def load_vector_store(index_path, chunks_path):
    index_path = Path(index_path)
    chunks_path = Path(chunks_path)

    if not index_path.exists() or not chunks_path.exists():
        raise FileNotFoundError("Index not found. Build the document index first.")

    index = faiss.read_index(str(index_path))
    with chunks_path.open("r", encoding="utf-8") as file:
        chunks = json.load(file)

    if index.ntotal != len(chunks):
        raise ValueError(
            "FAISS index and chunks metadata do not match. Rebuild the index."
        )

    return index, chunks


class _ScoredRetriever(BaseRetriever):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    vector_store: FAISS
    k: int

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        documents_and_scores = self.vector_store.similarity_search_with_score(
            query,
            k=self.k,
        )
        results = []
        for document, score in documents_and_scores:
            document.metadata["score"] = float(score)
            results.append(document)
        return results


def retrieve(question, index, chunks, embedding_model, top_k=4):
    """Return the top-k passages with similarity scores and metadata."""
    if not question.strip():
        return []
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    if index.ntotal == 0:
        return []

    documents = {
        str(position): Document(
            page_content=item["text"],
            metadata={
                key: value
                for key, value in item.items()
                if key != "text"
            },
        )
        for position, item in enumerate(chunks)
    }
    vector_store = FAISS(
        embedding_function=embedding_model,
        index=index,
        docstore=InMemoryDocstore(documents),
        index_to_docstore_id={
            position: str(position)
            for position in range(len(chunks))
        },
        distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,
    )
    retriever = _ScoredRetriever(
        vector_store=vector_store,
        k=min(top_k, index.ntotal),
    )

    return [
        {
            **document.metadata,
            "text": document.page_content,
        }
        for document in retriever.invoke(question)
    ]
