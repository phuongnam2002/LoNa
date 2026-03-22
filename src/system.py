import math
import os
import torch
from dotenv import load_dotenv
from tqdm import tqdm

from src.chunker import Chunker
from src.extractors import DocxExtractor, PDFExtractor, PPTXExtractor
from src.models import BM25Model, DenseModel, EntropyModel
from src.utils.io import load_jsonl
from src.vectordb import VectorDB

load_dotenv()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def shannon_entropy(results: list[dict]) -> list[dict]:
    def min_max_scale(scores: list[float]) -> list[float]:
        min_val, max_val = min(scores), max(scores)

        if min_val == max_val:
            return [0.5] * len(scores)

        return [(x - min_val) / (max_val - min_val) for x in scores]

    def calculate_entropy(scores: list[float], epsilon: float = 1e-9) -> float:
        total = sum(scores)

        if total <= epsilon:
            return 1.0

        probs = [x / total for x in scores]

        entropy = 0.0
        for prob in probs:
            if prob > epsilon:
                entropy -= prob * math.log(prob)

        if len(scores) <= 1:
            return 0.0

        return entropy / math.log(len(scores))

    bm25_scores = [x['bm25_score'] for x in results]
    dense_scores = [x['dense_score'] for x in results]

    bm25_scores = min_max_scale(bm25_scores)
    dense_scores = min_max_scale(dense_scores)

    w_dense, w_sparse = 0.5, 0.5
    for step in tqdm(range(len(results))):
        h_sparse = calculate_entropy(bm25_scores)
        h_dense = calculate_entropy(dense_scores)

        coefficient_sparse = 1.0 - h_sparse
        coefficient_dense = 1.0 - h_dense
        total_coefficient = coefficient_sparse + coefficient_dense

        if total_coefficient <= 1e-9:
            w_sparse, w_dense = 0.5, 0.5
        else:
            w_sparse = coefficient_sparse / total_coefficient
            w_dense = coefficient_dense / total_coefficient

    for i, metadata in enumerate(results):
        metadata['w_sparse'] = w_sparse
        metadata['w_dense'] = w_dense
        metadata['similarity_score'] = w_sparse * bm25_scores[i] + w_dense * dense_scores[i]

    return results


class RAGSystem:
    def __init__(self) -> None:
        self.data = None

        if os.path.exists('data/database/data.jsonl'):
            self.data = load_jsonl('data/database/data.jsonl')

        self.chunker = Chunker(
            device=DEVICE,
            text_model_name_or_path=os.getenv("TEXT_MODEL_NAME_OR_PATH"),
            image_model_name_or_path=os.getenv("IMAGE_MODEL_NAME_OR_PATH"),
            table_model_name_or_path=os.getenv("TABLE_MODEL_NAME_OR_PATH"),
        )
        self.docx_extractor = DocxExtractor()
        self.pdf_extractor = PDFExtractor()
        self.pptx_extractor = PPTXExtractor()

        self.bm25 = None
        self.vectordb = None
        self.dense = DenseModel(
            device=DEVICE,
            model_name_or_path=os.getenv("TEXT_MODEL_NAME_OR_PATH"),
        )
        self.entropy = EntropyModel(
            device=DEVICE,
            model_name_or_path=os.getenv("ENTROPY_MODEL_NAME_OR_PATH"),
        )

        if self.data is not None:
            self.bm25 = self.bm25 = BM25Model(corpus=self.data)
            self.vectordb = VectorDB(
                collection_name='rag',
                dense_model=self.dense,
            )

    def extract_and_chunk(self, file_path: str) -> None:
        file_name = file_path.split('/')[-1].split('.')[0]
        if file_path.endswith('.docx'):
            image_dir, table_dir, text_path = self.docx_extractor.extract(file_path)
        elif file_path.endswith('.pdf'):
            image_dir, table_dir, text_path = self.pdf_extractor.extract(file_path)
        else:
            image_dir, table_dir, text_path = self.pptx_extractor.extract(file_path)

        self.data = self.chunker.load(image_dir, table_dir, text_path)
        self.bm25 = BM25Model(corpus=self.data)
        self.vectordb = VectorDB(
            collection_name='rag',
            dense_model=self.dense,
        )

    def retrieval(self, query: str) -> list[dict]:
        # Sparse Retrieval
        print("__________Retrieval By Sparse Vector__________")
        bm25_results = self.bm25.search(query, len(self.data))

        # Dense Retrieval
        print("__________Retrieval By Dense Vector__________")
        self.vectordb.add(bm25_results)
        dense_results = self.vectordb.search(query, len(self.data))

        # Shannon Entropy
        print("__________Shannon Entropy__________")
        shannon_results = shannon_entropy(dense_results)

        # Query Entropy
        print("__________Query Entropy__________")
        entropy_score = 0.0
        for metadata in self.data:
            score = self.entropy.calculate_entropy(query, metadata['content'])
            entropy_score += score

        entropy_score /= len(self.data)
        top_x_value = math.floor(entropy_score * len(shannon_results))

        # Entropy Aware Unified Ranking
        print("__________Entropy Aware Unified Ranking__________")
        ranking_results = self.entropy(
            query=query,
            documents=shannon_results,
            alpha=float(os.getenv("ALPHA")),
            threshold=float(os.getenv("THRESHOLD")),
        )[:top_x_value]

        print(f"__________Retrieval {len(ranking_results)} documents related to the question__________")

        return ranking_results
