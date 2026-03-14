import google.generativeai as genai
import math as mt
import numpy as np
import os
import torch
from dotenv import load_dotenv

from src.chunker import Chunker
from src.extractors import DocxExtractor, PDFExtractor, PPTXExtractor
from src.models import BM25Model, DenseModel, EntropyModel
from src.vectordb import VectorDB

load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def calculate_mean_standard(scores: list[float]) -> list[float]:
    if not scores:
        return []

    mean = np.mean(scores)
    standard_deviation = np.std(scores)

    if standard_deviation == 0:
        return [0.5] * len(scores)

    min_limit = mean - 3 * standard_deviation
    max_limit = mean + 3 * standard_deviation

    normalized_scores = []
    for score in scores:
        norm_score = (score - min_limit) / (max_limit - min_limit)
        norm_score = max(0.0, min(1.0, norm_score))
        normalized_scores.append(norm_score)

    return normalized_scores


def distribution_based_score_fusion(
        bm25_results: tuple[float, dict],
        dense_results: tuple[float, dict],
        weight_dense: float,
        weight_bm25: float,
) -> tuple[float, dict]:
    dense_ids = []
    dense_scores = []
    id2dict = {}

    for score, metadata in dense_results:
        id = metadata['id']
        id2dict[id] = metadata
        dense_ids.append(id)
        dense_scores.append(score)

    bm25_ids = []
    bm25_scores = []

    for score, metadata in bm25_results:
        id = metadata['id']
        id2dict[id] = metadata
        bm25_ids.append(id)
        bm25_scores.append(score)

    norm_bm25_scores = calculate_mean_standard(bm25_scores)
    norm_dense_scores = calculate_mean_standard(dense_scores)

    norm_dense_dict = dict(zip(dense_ids, norm_dense_scores))
    norm_bm25_dict = dict(zip(bm25_ids, norm_bm25_scores))

    fusion_results = []
    all_docs = list(set(dense_ids).union(set(bm25_ids)))

    for id in all_docs:
        bm25_score = norm_bm25_dict.get(id, 0.0)
        dense_score = norm_dense_dict.get(id, 0.0)

        final_score = weight_dense * dense_score + weight_bm25 * bm25_score

        fusion_results.append((final_score, id2dict[id]))

    fusion_results.sort(key=lambda x: x[0], reverse=True)

    return fusion_results


class RAGSystem:
    def __init__(self) -> None:
        self.data = None
        self.chunker = Chunker(
            device=DEVICE,
            text_model_name_or_path=os.getenv("TEXT_MODEL_NAME_OR_PATH"),
            image_model_name_or_path=os.getenv("IMAGE_MODEL_NAME_OR_PATH"),
            table_model_name_or_path=os.getenv("TABLE_MODEL_NAME_OR_PATH"),
        )
        self.docx_extractor = DocxExtractor()
        self.pdf_extractor = PDFExtractor()
        self.pptx_extractor = PPTXExtractor()

        self.vectordb = None
        self.bm25 = None
        self.dense = DenseModel(
            device=DEVICE,
            model_name_or_path=os.getenv("TEXT_MODEL_NAME_OR_PATH"),
        )
        self.entropy = EntropyModel(
            device=DEVICE,
            model_name_or_path=os.getenv("ENTROPY_MODEL_NAME_OR_PATH"),
        )
        self.llm = genai.GenerativeModel(
            model_name=os.getenv("GENERATIVE_MODEL_NAME_OR_PATH"),
            generation_config=genai.types.GenerationConfig(
                temperature=0.5,
                max_output_tokens=None,
            )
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
            collection_name=file_name,
            documents=self.data,
            dense_model=self.dense,
        )

    def retrieval(self, query: str, top_k: int = 5) -> None | list[str]:
        # Dense Retrieval
        print("__________Retrieval By Dense Vector__________")
        dense_results = self.vectordb.search(query, top_k)

        # Sparse Retrieval
        print("__________Retrieval By Sparse Vector__________")
        bm25_results = self.bm25.search(query, top_k)

        # Distribution-Based Score Fusion
        print("__________Fusion Query By Distribution-Based Score Fusion__________")
        fusion_results = distribution_based_score_fusion(
            dense_results=dense_results,
            bm25_results=bm25_results,
            weight_dense=float(os.getenv("WEIGHT_DENSE")),
            weight_bm25=float(os.getenv("WEIGHT_BM25")),
        )

        # Query Entropy
        print("__________Retrieval By Query Entropy__________")
        entropy_score = 0.0
        for metadata in self.data:
            score = self.entropy.calculate_entropy(query, metadata['content'])
            entropy_score += score

        entropy_score /= len(self.data)
        top_x_value = mt.floor(entropy_score * len(fusion_results))

        if top_x_value == 0:
            print(f"__________This query doesn't require retrieval__________")

            return None

        best_documents = [x[1] for x in fusion_results if x[0] >= float(os.getenv("THRESHOLD"))][:top_x_value]

        print(f"__________Retrieval {best_documents} documents related to the question__________")

        return best_documents

    def generate(self, query: str) -> str:
        try:
            pass
        except Exception as e:
            print(f'Lỗi ở Query: {query}, {e}')

            return "Server đang gặp lỗi, vui lòng thử lại sau!"


if __name__ == '__main__':
    system = RAGSystem()
    system.extract_and_chunk('dummy.pdf')

    system.retrieval('Lịch sử của ChatGPT')
