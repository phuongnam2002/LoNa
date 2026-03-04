import tiktoken
from typing import List, Dict, Any, Optional
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from config.settings import get_settings


class MarkdownTextSplitter:
    def __init__(
            self,
            chunk_size: Optional[int] = None,
            chunk_overlap: Optional[int] = None,
            encoding_name: Optional[str] = None
    ):
        settings = get_settings()
        chunk_sizes = settings.chunk_sizes
        self.chunk_size = chunk_size if chunk_size is not None else chunk_sizes[1]
        self.chunk_overlap = chunk_overlap if chunk_overlap is not None else settings.chunk_overlap
        self.encoding_name = encoding_name if encoding_name is not None else "o200k_base"

        try:
            self.encoding = tiktoken.get_encoding(encoding_name)
        except Exception:
            self.encoding = tiktoken.get_encoding("o200k_base")

        separators = [
            "\n\n## ",
            "\n\n### ",
            "\n\n#### ",
            "\n\n",
            "\n",
            ". ",
            " ",
            "",
        ]

        self.text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            encoding_name=encoding_name,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=separators,
            keep_separator=True,
        )

    def split_text(self, text: str, metadata: Dict[str, Any] = None) -> List[Document]:
        if metadata is None:
            metadata = {}

        chunks = self.text_splitter.create_documents(
            texts=[text],
            metadatas=[metadata]
        )

        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = i
            chunk.metadata["chunk_type"] = "leaf"
            chunk.metadata["total_chunks"] = len(chunks)

        return chunks

    def split_document(
            self,
            file_path: str,
            source_document: str = None
    ) -> List[Document]:
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()

        if source_document is None:
            import os
            source_document = os.path.basename(file_path)

        metadata = {
            "source_document": source_document,
            "file_path": file_path,
        }

        chunks = self.split_text(text, metadata)

        return chunks

    def count_tokens(self, text: str) -> int:
        return len(self.encoding.encode(text))


def split_markdown_file(
        file_path: str,
        chunk_size: int = 768,
        chunk_overlap: int = 64
) -> List[Dict[str, Any]]:
    splitter = MarkdownTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    chunks = splitter.split_document(file_path)

    result = []
    for chunk in chunks:
        result.append({
            "text": chunk.page_content,
            "metadata": chunk.metadata
        })

    return result


def split_markdown_text(
        text: str,
        source_document: str,
        chunk_size: int = 768,
        chunk_overlap: int = 64
) -> List[Dict[str, Any]]:
    splitter = MarkdownTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    metadata = {"source_document": source_document}
    chunks = splitter.split_text(text, metadata)

    # Convert to dicts
    result = []
    for chunk in chunks:
        result.append({
            "text": chunk.page_content,
            "metadata": chunk.metadata
        })

    return result
