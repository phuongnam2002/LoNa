import torch
from collections import defaultdict
from tqdm import tqdm

from src.benchmarks.metrics import recall
from src.models import DenseModel, BM25Model, EntropyModel
from src.system import shannon_entropy
from src.utils.io import load_jsonl
from src.vectordb import VectorDB

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def evaluate(model_name_or_path: str, top_k=None):
    if top_k is None:
        top_k = [1, 5, 10]

    bm25 = BM25Model(corpus)

    vectordb = VectorDB(
        collection_name='hybrid_search',
        dense_model=DenseModel(
            device=DEVICE,
            model_name_or_path=model_name_or_path,
        ),
    )

    scores = defaultdict(float)
    for query in tqdm(benchmark):
        question = query['question']
        corpus_ids = query['corpus_id']

        bm25_results = bm25.search(question, top_k=1000)

        vectordb.add(bm25_results)

        dense_results = vectordb.search(question)

        shannon_results = shannon_entropy(dense_results)

        predict_ids = [x['id'] for x in shannon_results]

        for k in top_k:
            top_k_predict = predict_ids[:k]
            scores[f'top_{k}'] += recall(predicts=top_k_predict, targets=corpus_ids)

    for k, v in scores.items():
        print(f'{k}: {v / len(benchmark):.4f}')


if __name__ == '__main__':
    corpus = load_jsonl('data/benchmark/corpus.jsonl')
    benchmark = load_jsonl('data/benchmark/benchmark.jsonl')

    entropy_model = EntropyModel()

    # BGE-M3clear
    evaluate('BAAI/bge-m3')

    # Qwen/Qwen3-Embedding-0.6B
    # evaluate('Qwen/Qwen3-Embedding-0.6B')
    #
    # jinaai/jina-embeddings-v5-text-small
    # evaluate('jinaai/jina-embeddings-v5-text-small')
