import chromadb
from tqdm import tqdm
from typing import Any

from src.models import DenseModel
from src.utils.text_processing import text_processing


class VectorDB:
    def __init__(
            self,
            collection_name: str,
            documents: list[dict[str, Any]],
            dense_model: DenseModel
    ) -> None:
        self.collection = chromadb.Client().get_or_create_collection(
            name=collection_name,
            embedding_function=dense_model,
            metadata={"hnsw:space": "cosine"}
        )

        self.add(documents)

    def add(self, documents: list[dict[str, Any]]) -> None:
        print(f"__________Loading All Documents Into ChromaDB__________")

        contents, metadatas, ids = [], [], []

        for doc in tqdm(documents):
            id = doc["id"]
            content = text_processing(doc["content"])
            metadata = {k: doc[k] for k in doc.keys() if k not in ["content", "id"]}
            metadata['origin_document'] = doc["content"]

            ids.append(id)
            contents.append(content)
            metadatas.append(metadata)

        self.collection.add(
            ids=ids,
            documents=contents,
            metadatas=metadatas,
        )

    def search(self, query: str, top_k: int = 5) -> list[tuple[float, str]]:
        results = self.collection.query(
            query_texts=[text_processing(query)],
            n_results=top_k,
        )

        scores = results["distances"][0]
        scores = [1 - score for score in scores]

        documents = [x["origin_document"] for x in results["metadatas"][0]]

        results = list(zip(scores, documents))

        return results
