import chromadb
from tqdm import tqdm
from typing import Any

from src.models import DenseModel
from src.utils.text_processing import text_processing


class VectorDB:
    def __init__(
            self,
            collection_name: str,
            dense_model: DenseModel
    ) -> None:
        self.collection = chromadb.Client().get_or_create_collection(
            name=collection_name,
            embedding_function=dense_model,
            metadata={"hnsw:space": "cosine"}
        )

    def add(self, documents: list[dict[str, Any]]) -> None:
        print(f"__________Loading All Documents Into ChromaDB__________")

        contents, metadatas, ids = [], [], []

        for doc in tqdm(documents):
            id = doc["id"]
            content = text_processing(doc["content"])

            ids.append(id)
            contents.append(content)
            metadatas.append(doc)

        for i in range(0, len(contents), 5000):
            start_id = i
            end_id = min(i + 5000, len(contents))

            batch_ids = ids[start_id:end_id]
            batch_contents = contents[start_id:end_id]
            batch_metadatas = metadatas[start_id:end_id]

            self.collection.add(
                ids=batch_ids,
                documents=batch_contents,
                metadatas=batch_metadatas,
            )

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        results = self.collection.query(
            query_texts=[text_processing(query)],
            n_results=top_k,
        )

        scores = results["distances"][0]
        scores = [1 - score for score in scores]

        documents = results["metadatas"][0]

        for score, document in zip(scores, documents):
            document['dense_score'] = score

        return documents
