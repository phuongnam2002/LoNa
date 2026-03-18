from chromadb.api.types import EmbeddingFunction
from FlagEmbedding import FlagAutoModel
from rank_bm25 import BM25Okapi

from src.utils.text_processing import text_processing


class BM25Model:
    def __init__(self, corpus: list[dict[str, str]]) -> None:
        self.corpus = corpus
        self.tokenized_corpus = [text_processing(doc['content']).split(" ") for doc in corpus]
        self.model = BM25Okapi(self.tokenized_corpus)

    def search(
            self,
            query: str,
            top_k: int = 5,
    ) -> list[dict]:
        tokenized_query = text_processing(query).split(" ")

        scores = self.model.get_scores(tokenized_query)

        results = (list(zip(scores, self.corpus)))
        results.sort(key=lambda x: x[0], reverse=True)

        for score, metadata in results:
            metadata['bm25_score'] = score

        results = [x[1] for x in results][:top_k]

        return results


class DenseModel(EmbeddingFunction):
    def __init__(self, device: str = 'cpu', model_name_or_path: str = "BAAI/bge-m3") -> None:
        self.model = FlagAutoModel.from_finetuned(
            model_name_or_path,
            devices=device,
            pooling_method='mean',
        )

    def __call__(self, texts: list[str]) -> list[list[float]]:
        embeddings = self.model.encode(texts, return_dense=True)['dense_vecs']

        return embeddings.tolist()
