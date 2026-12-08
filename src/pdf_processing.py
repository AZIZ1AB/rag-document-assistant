from pathlib import Path

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_pdf_documents(pdf_path):
    """Load non-empty PDF pages as LangChain documents with source metadata."""
    pdf_path = Path(pdf_path)
    documents = PyMuPDFLoader(str(pdf_path)).load()

    for document in documents:
        document.metadata["source"] = pdf_path.name
        document.metadata["page"] = int(document.metadata.get("page", 0)) + 1

    return [document for document in documents if document.page_content.strip()]


def extract_pdf_pages(pdf_path):
    """Extract PDF pages as dictionaries for callers using the legacy format."""
    return [
        {
            "text": document.page_content,
            "source": document.metadata["source"],
            "page": document.metadata["page"],
        }
        for document in load_pdf_documents(pdf_path)
    ]


def _create_splitter(chunk_size, overlap):
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be between zero and chunk_size - 1")

    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        length_function=len,
    )


def split_into_chunks(text, chunk_size=900, overlap=150):
    """Split text with LangChain's recursive character text splitter."""
    splitter = _create_splitter(chunk_size, overlap)
    return splitter.split_text(text)


def create_chunks(pages, chunk_size=900, overlap=150):
    """Create chunk records with stable IDs and source metadata."""
    splitter = _create_splitter(chunk_size, overlap)
    all_chunks = []

    for page in pages:
        if isinstance(page, Document):
            document = page
        else:
            document = Document(
                page_content=page["text"],
                metadata={
                    "source": page["source"],
                    "page": page["page"],
                },
            )

        page_chunks = splitter.split_documents([document])
        for chunk_id, chunk_document in enumerate(page_chunks):
            all_chunks.append({
                "id": len(all_chunks),
                "text": chunk_document.page_content,
                "source": chunk_document.metadata["source"],
                "page": chunk_document.metadata["page"],
                "chunk_id": chunk_id,
            })

    return all_chunks
