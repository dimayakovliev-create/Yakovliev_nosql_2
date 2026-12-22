# scripts/05_chunking.py
import os
import re
import time
import numpy as np
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer

load_dotenv()

MODEL_NAME = "allenai/specter2_base"
VECTOR_DIM = 768
BATCH_SIZE = 100

INDEX_FIXED = "arxiv-chunks-fixed"
INDEX_SEMANTIC = "arxiv-chunks-semantic"

# Ініціалізація клієнта, моделі та завантаження даних
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
print(f"Завантаження моделі {MODEL_NAME}...")
model = SentenceTransformer(MODEL_NAME)
df = pd.read_parquet("data/arxiv_subset.parquet")


# ==============================================================================
# 1. Вибір 30 статей із найдовшими анотаціями
# ==============================================================================
df = df.dropna(subset=["abstract"]).copy()
df["abstract_len"] = df["abstract"].astype(str).str.len()
top_30_df = df.sort_values(by="abstract_len", ascending=False).head(30).reset_index(drop=True)
print(f"Відібрано {len(top_30_df)} статей із найдовшими анотаціями (макс. довжина: {top_30_df['abstract_len'].max()} символів).")


# ==============================================================================
# 2. Стратегії чанкінгу
# ==============================================================================
def fixed_size_chunking(text: str, chunk_size: int = 80, overlap: int = 20) -> list[str]:
    """Розбиває текст на чанки фіксованої кількості слів із перекриттям."""
    words = text.split()
    if len(words) <= chunk_size:
        return [text.strip()]

    chunks = []
    step = max(1, chunk_size - overlap)
    for i in range(0, len(words), step):
        chunk_words = words[i : i + chunk_size]
        chunks.append(" ".join(chunk_words))
        if i + chunk_size >= len(words):
            break
    return chunks


def semantic_chunking(text: str, max_words: int = 80) -> list[str]:
    """Об'єднує речення до досягнення максимальної кількості слів."""
    # Розбиття на речення за крапкою, знаком питання або оклику перед пробілом
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    chunks = []
    current_chunk = []
    current_word_count = 0

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        words_in_sentence = len(sentence.split())

        if current_word_count + words_in_sentence > max_words and current_chunk:
            chunks.append(" ".join(current_chunk))
            current_chunk = [sentence]
            current_word_count = words_in_sentence
        else:
            current_chunk.append(sentence)
            current_word_count += words_in_sentence

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks


# ==============================================================================
# 3. Створення індексів у Pinecone
# ==============================================================================
def get_or_create_index(index_name: str):
    existing_indexes = [idx.name for idx in pc.list_indexes()]
    if index_name not in existing_indexes:
        print(f"Створення індексу '{index_name}'...")
        pc.create_index(
            name=index_name,
            dimension=VECTOR_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        # Очікування готовності індексу
        while not pc.describe_index(index_name).status["ready"]:
            time.sleep(1)
    else:
        print(f"Індекс '{index_name}' вже існує. Підключення...")
    return pc.Index(index_name)


index_fixed = get_or_create_index(INDEX_FIXED)
index_semantic = get_or_create_index(INDEX_SEMANTIC)


# ==============================================================================
# 4 та 5. Генерація ембедингів та завантаження чанків батчами
# ==============================================================================
def prepare_and_upload_chunks(dataframe: pd.DataFrame, strategy: str, target_index):
    records = []
    all_texts = []

    for row_idx, row in dataframe.iterrows():
        abstract = str(row["abstract"])
        arxiv_id = str(row.get("arxiv_id", row.get("id", f"doc_{row_idx}")))
        title = str(row.get("title", "No title"))
        year = int(row["year"]) if pd.notna(row.get("year")) else 0
        category = str(row.get("category", row.get("categories", "unknown")))

        if strategy == "fixed":
            chunks = fixed_size_chunking(abstract, chunk_size=80, overlap=15)
        else:
            chunks = semantic_chunking(abstract, max_words=80)

        for chunk_idx, chunk_text in enumerate(chunks):
            chunk_id = f"{arxiv_id}_{strategy}_chunk_{chunk_idx}"
            all_texts.append(chunk_text)
            records.append({
                "id": chunk_id,
                "metadata": {
                    "arxiv_id": arxiv_id,
                    "title": title[:250],
                    "chunk_text": chunk_text[:1000],
                    "chunk_index": chunk_idx,
                    "year": year,
                    "category": category,
                }
            })

    print(f"\n[{strategy.upper()}] Згенеровано {len(records)} чанків. Обчислення ембедингів...")
    embeddings = model.encode(
        all_texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True
    )

    vectors_to_upsert = []
    for rec, emb in zip(records, embeddings):
        vectors_to_upsert.append({
            "id": rec["id"],
            "values": emb.tolist(),
            "metadata": rec["metadata"]
        })

    print(f"[{strategy.upper()}] Завантаження векторів у Pinecone...")
    for i in tqdm(range(0, len(vectors_to_upsert), BATCH_SIZE), desc=f"Upsert {strategy}"):
        batch = vectors_to_upsert[i : i + BATCH_SIZE]
        target_index.upsert(vectors=batch)

    time.sleep(2)  # Коротка пауза для оновлення статистики індексу
    stats = target_index.describe_index_stats()
    print(f"[{strategy.upper()}] Завантаження завершено. Векторів в індексі: {stats['total_vector_count']}")


prepare_and_upload_chunks(top_30_df, "fixed", index_fixed)
prepare_and_upload_chunks(top_30_df, "semantic", index_semantic)


# ==============================================================================
# 6. Функція пошуку по чанках та тестування
# ==============================================================================
def search_chunks(query: str, index, strategy_name: str, top_k: int = 5):
    query_embedding = model.encode([query], normalize_embeddings=True)[0].tolist()
    results = index.query(
        vector=query_embedding,
        top_k=top_k,
        include_metadata=True
    )

    print(f"\n--- Топ-{top_k} результатів ({strategy_name}) ---")
    for rank, match in enumerate(results["matches"], start=1):
        meta = match["metadata"]
        score = match["score"]
        title = meta.get("title", "Без назви")
        chunk_idx = meta.get("chunk_index", -1)
        snippet = meta.get("chunk_text", "")[:180].replace("\n", " ")
        print(f"{rank}. [Score: {score:.4f}] {title} (Чанк #{chunk_idx})")
        print(f"   Текст: {snippet}...")


if __name__ == "__main__":
    test_queries = [
        "quantum field theory and gauge symmetry",
        "numerical simulations of astrophysical plasma",
        "statistical mechanics and phase transitions",
        "teaching machines to recognize objects in pictures",
        "how neural networks learn representations"
    ]

    for q in test_queries:
        print("\n" + "=" * 75)
        print(f"ТЕСТОВИЙ ЗАПИТ: '{q}'")
        print("=" * 75)
        search_chunks(q, index_fixed, "FIXED-SIZE CHUNKING", top_k=5)
        search_chunks(q, index_semantic, "SEMANTIC CHUNKING", top_k=5)
