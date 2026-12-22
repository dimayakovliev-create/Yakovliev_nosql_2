# scripts/06_hybrid_search.py
import os
import re
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

load_dotenv()

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
TOP_K = 10  

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(INDEX_NAME)
model = SentenceTransformer(MODEL_NAME)
df = pd.read_parquet("data/arxiv_subset.parquet").reset_index(drop=True)


# ==============================================================================
# 1. Побудова локального BM25-індексу за заголовками і анотаціями
# ==============================================================================
def tokenize(text: str) -> list[str]:
    """Токенізація тексту: нижній регістр + виділення слів і чисел."""
    return re.findall(r"\w+", str(text).lower())


doc_ids = []
doc_metadata = {}
tokenized_corpus = []

for idx, row in df.iterrows():
    # Формат id відповідає скрипту завантаження 03_load_to_pinecone.py ("paper_<номер>")
    doc_id = f"paper_{idx}"
    title = str(row.get("title", "No title"))
    abstract = str(row.get("abstract", ""))
    year = row.get("year", "N/A")
    category = row.get("category", row.get("categories", "N/A"))

    doc_ids.append(doc_id)
    doc_metadata[doc_id] = {
        "arxiv_id": str(row.get("arxiv_id", "")),
        "title": title,
        "year": year,
        "category": category,
    }
    tokenized_corpus.append(tokenize(f"{title} {abstract}"))

print(f"Побудова індексу BM25 для {len(tokenized_corpus)} документів...")
bm25 = BM25Okapi(tokenized_corpus)


# ==============================================================================
# 2. Функція пошуку: BM25
# ==============================================================================
def search_bm25(query: str, top_k: int = TOP_K) -> list[dict]:
    """Лексичний пошук за алгоритмом BM25."""
    tokenized_query = tokenize(query)
    scores = bm25.get_scores(tokenized_query)
    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []
    for idx in top_indices:
        if scores[idx] <= 0:
            continue
        doc_id = doc_ids[idx]
        results.append({
            "id": doc_id,
            "score": float(scores[idx]),
            "metadata": doc_metadata[doc_id]
        })
    return results

# ==============================================================================
# 3. Функція пошуку: Векторний (Pinecone)
# ==============================================================================

def search_vector(query: str, top_k: int = TOP_K) -> list[dict]:
    """Векторний семантичний пошук у Pinecone."""
    query_embedding = model.encode([query], normalize_embeddings=True)[0].tolist()
    response = index.query(
        vector=query_embedding,
        top_k=top_k,
        include_metadata=True
    )

    results = []
    for match in response["matches"]:
        doc_id = match["id"]
        # Беремо метадані з локального словника або з відповіді Pinecone
        meta = doc_metadata.get(doc_id, match.get("metadata", {}))
        results.append({
            "id": doc_id,
            "score": float(match["score"]),
            "metadata": meta
        })
    return results

# ==============================================================================
# 4. Функція пошуку: Гібридний (RRF)
# ==============================================================================

def reciprocal_rank_fusion(
    bm25_results: list[dict],
    vector_results: list[dict],
    k: int = 60,
    top_n: int = 5
) -> list[dict]:
    """Об'єднує списки BM25 і векторного пошуку за формулою RRF: 1 / (k + rank)."""
    rrf_scores = {}
    meta_map = {}

    for rank, item in enumerate(bm25_results, start=1):
        doc_id = item["id"]
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (k + rank)
        meta_map[doc_id] = item["metadata"]

    for rank, item in enumerate(vector_results, start=1):
        doc_id = item["id"]
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (k + rank)
        if doc_id not in meta_map:
            meta_map[doc_id] = item["metadata"]

    sorted_ids = sorted(rrf_scores.keys(), key=lambda d: rrf_scores[d], reverse=True)[:top_n]
    return [
        {
            "id": doc_id,
            "rrf_score": rrf_scores[doc_id],
            "metadata": meta_map[doc_id]
        }
        for doc_id in sorted_ids
    ]

# ==============================================================================
# 5. Функції пошуку: BM25, Векторний (Pinecone) та Гібридний (RRF)
# ==============================================================================

def search_hybrid(query: str, top_k: int = TOP_K, top_n: int = 5, rrf_k: int = 60) -> dict:
    """Виконує всі три види пошуку та повертає результати для порівняння."""
    bm25_res = search_bm25(query, top_k=top_k)
    vec_res = search_vector(query, top_k=top_k)
    hybrid_res = reciprocal_rank_fusion(bm25_res, vec_res, k=rrf_k, top_n=top_n)
    return {
        "bm25": bm25_res[:top_n],
        "vector": vec_res[:top_n],
        "hybrid": hybrid_res
    }


# ==============================================================================
# 6. Демонстрація на 3 тестових запитах та вивід результатів
# ==============================================================================
def display_method_results(method_name: str, items: list[dict], score_key: str = "score"):
    print(f"\n--- {method_name} ---")
    if not items:
        print("   Збігів не знайдено.")
        return

    for rank, item in enumerate(items, start=1):
        meta = item["metadata"]
        title = str(meta.get("title", "No title")).replace("\n", " ")
        year = meta.get("year", "N/A")
        category = meta.get("category", "N/A")
        score = item[score_key]
        print(f"   {rank}. [{score_key.upper()}: {score:.4f}] ({item['id']}) {title} [{year}, {category}]")


if __name__ == "__main__":
    demo_queries = [
        ("Точний термін", "BERT fine-tuning"),
        ("Ім'я автора", "Yann LeCun convolutional networks"),
        ("Перефразування без явних термінів", "making computers understand human emotions from text"),
    ]

    for label, query in demo_queries:
        print("\n" + "=" * 85)
        print(f"{label.upper()} | Запит: '{query}'")
        print("=" * 85)

        results = search_hybrid(query, top_k=TOP_K, top_n=5, rrf_k=60)

        display_method_results("Топ-5 BM25 (Лексичний пошук)", results["bm25"], score_key="score")
        display_method_results("Топ-5 Векторний пошук (Pinecone)", results["vector"], score_key="score")
        display_method_results("Топ-5 Гібридний пошук (RRF)", results["hybrid"], score_key="rrf_score")
