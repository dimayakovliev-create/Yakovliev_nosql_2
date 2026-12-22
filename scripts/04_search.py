# scripts/04_search.py
import os
import torch
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from transformers import AutoTokenizer, AutoModel

load_dotenv()

INPUT_PARQUET = "data/arxiv_subset.parquet"
INPUT_EMBEDDINGS = "embeddings/embeddings.npy"
INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"

# 1. Підключення до Pinecone та завантаження моделі
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(INDEX_NAME)

print(f"Завантаження моделі {MODEL_NAME} на CPU...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME).to("cpu")
model.eval()


# 2. Функція кодування запиту в ембеддинг
def encode_query(text: str, normalize: bool = True) -> np.ndarray:
    inputs = tokenizer(
        text,
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt"
    ).to("cpu")

    with torch.no_grad():
        outputs = model(**inputs)
        # SPECTER2 використовує ембеддинг [CLS]-токена (перший токен)
        embedding = outputs.last_hidden_state[:, 0, :].cpu().numpy()[0]

    if normalize:
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm

    return embedding


def print_pinecone_results(title_header: str, results: dict) -> None:
    print(f"\n{'=' * 70}\n{title_header}\n{'=' * 70}")
    matches = results.get("matches", [])
    if not matches:
        print("Збігів не знайдено.")
        return

    for rank, match in enumerate(matches, start=1):
        meta = match.get("metadata", {})
        score = match.get("score", 0.0)
        abstract_preview = meta.get("abstract", "")[:200].replace("\n", " ")
        print(
            f"{rank}. [Score: {score:.4f}] {meta.get('title', 'Без назви')}\n"
            f"   Категорія: {meta.get('category')} | Рік: {meta.get('year')} | ID: {meta.get('arxiv_id')}\n"
            f"   Абстракт: {abstract_preview}..."
        )


# 3. Чистий семантичний пошук
query_cv = "the physical interpretation of the spectral line polarization"
query_cv_vec = encode_query(query_cv).tolist()

res_semantic = index.query(
    vector=query_cv_vec,
    top_k=5,
    include_metadata=True
)
print_pinecone_results(
    f"1. ЧИСТИЙ СЕМАНТИЧНИЙ ПОШУК\nЗапит: '{query_cv}'",
    res_semantic
)


# 4. Пошук з фільтрацією
query_rl = "reinforcement learning agents and policy optimization"
query_rl_vec = encode_query(query_rl).tolist()

# Приклад A: за останні 5 років (2021–2026) і категорія cs.LG
res_filter_a = index.query(
    vector=query_rl_vec,
    top_k=5,
    filter={
        "$and": [
            {"year": {"$gte": 2021}},
            {"category": {"$eq": "cs.LG"}}
        ]
    },
    include_metadata=True
)
print_pinecone_results(
    "2. ПОШУК З ФІЛЬТРАЦІЄЮ: RL за останні 5 років (>= 2021) + категорія cs.LG",
    res_filter_a
)

# Приклад B: старі статті (до 2015 року), будь-яка категорія
res_filter_b = index.query(
    vector=query_rl_vec,
    top_k=5,
    filter={"year": {"$lt": 2015}},
    include_metadata=True
)
print_pinecone_results(
    "3. ПОШУК З ФІЛЬТРАЦІЄЮ: RL до 2015 року (< 2015), будь-яка категорія",
    res_filter_b
)


# 5. Локальне порівняння метрик схожості (Cosine, Dot Product, L2)
print(f"\n{'=' * 70}\n 4. ЛОКАЛЬНЕ ПОРІВНЯННЯ МЕТРИК СХОЖОСТІ\n{'=' * 70}")
df = pd.read_parquet(INPUT_PARQUET)
embeddings = np.load(INPUT_EMBEDDINGS)  # очікується форма (N, 768)

# Беремо ненормалізований вектор запиту, щоб побачити різницю між cosine та dot product
# (якщо embeddings у файлі теж ненормалізовані)
q_vec = encode_query(query_cv, normalize=False)

# Обчислення трьох метрик
# 1) Cosine Similarity: (A · B) / (||A|| * ||B||)
emb_norms = np.linalg.norm(embeddings, axis=1)
q_norm = np.linalg.norm(q_vec)
cosine_scores = (embeddings @ q_vec) / (emb_norms * q_norm + 1e-12)

# 2) Dot Product: A · B
dot_scores = embeddings @ q_vec

# 3) L2-distance (евклідова відстань): ||A - B||_2 (чим менше, тим ближче)
l2_distances = np.linalg.norm(embeddings - q_vec, axis=1)

top_k = 5
top_cosine_idx = np.argsort(cosine_scores)[::-1][:top_k]
top_dot_idx = np.argsort(dot_scores)[::-1][:top_k]
top_l2_idx = np.argsort(l2_distances)[:top_k]  # сортування за зростанням


def print_local_top(metric_name: str, indices: np.ndarray, values: np.ndarray) -> None:
    print(f"\n--- Топ-{top_k} за метрикою: {metric_name} ---")
    for rank, idx in enumerate(indices, start=1):
        row = df.iloc[idx]
        print(
            f"{rank}. [Значення: {values[idx]:.4f}] (index={idx}) "
            f"{row['title']} ({row['year']}, {row['category']})"
        )


print_local_top("Cosine Similarity (більше = краще)", top_cosine_idx, cosine_scores)
print_local_top("Dot Product (більше = краще)", top_dot_idx, dot_scores)
print_local_top("L2 Distance (менше = краще)", top_l2_idx, l2_distances)

# Перевірка збігу множин топ-5 результатів
set_cos = set(top_cosine_idx)
set_dot = set(top_dot_idx)
set_l2 = set(top_l2_idx)

print("\n--- Аналіз збігів топ-5 ---")
print(f"Збіг Cosine та Dot Product: {len(set_cos & set_dot)} з {top_k}")
print(f"Збіг Cosine та L2 Distance: {len(set_cos & set_l2)} з {top_k}")
