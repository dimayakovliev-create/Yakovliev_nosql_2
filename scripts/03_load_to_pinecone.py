# scripts/03_load_to_pinecone.py
import os
import time
import numpy as np
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

INPUT_PARQUET = "data/arxiv_subset.parquet"
INPUT_EMBEDDINGS = "embeddings/embeddings.npy"
INDEX_NAME = "arxiv-papers"
VECTOR_DIM = 768
BATCH_SIZE = 200   # Pinecone рекомендує батчі до 200 векторів

# Ініціалізація клієнта
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

# 1. Створюємо індекс (якщо не існує) та підключаємося до нього
existing_indexes = [idx.name for idx in pc.list_indexes()]

if INDEX_NAME not in existing_indexes:
    print(f"Створення індексу '{INDEX_NAME}'...")
    pc.create_index(
        name=INDEX_NAME,
        dimension=VECTOR_DIM,
        metric="cosine",
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1"
        )
    )
    # Чекаємо, поки індекс стане готовим до роботи
    while not pc.describe_index(INDEX_NAME).status["ready"]:
        time.sleep(1)

index = pc.Index(INDEX_NAME)

# 2. Завантажуємо дані
print("Завантаження датасету та ембеддингів...")
df = pd.read_parquet(INPUT_PARQUET)
embeddings = np.load(INPUT_EMBEDDINGS)

assert len(df) == len(embeddings), (
    f"Кількість записів ({len(df)}) не збігається з кількістю ембеддингів ({len(embeddings)})"
)

# 3 та 4. Підготовка даних та завантаження в Pinecone батчами з прогрес-баром
print(f"Завантаження {len(df)} векторів у Pinecone батчами по {BATCH_SIZE}...")

for start_idx in tqdm(range(0, len(df), BATCH_SIZE), desc="Upsert батчів"):
    end_idx = min(start_idx + BATCH_SIZE, len(df))
    batch_df = df.iloc[start_idx:end_idx]
    batch_emb = embeddings[start_idx:end_idx]

    vectors_to_upsert = []
    for offset, (_, row) in enumerate(batch_df.iterrows()):
        record_num = start_idx + offset

        # Безпечне перетворення полів та обрізання рядків до лімітів
        arxiv_id = str(row["arxiv_id"]) if pd.notna(row.get("arxiv_id")) else ""
        title = str(row["title"]) if pd.notna(row.get("title")) else ""
        abstract = str(row["abstract"])[:500] if pd.notna(row.get("abstract")) else ""
        authors = str(row["authors"])[:200] if pd.notna(row.get("authors")) else ""
        year = int(row["year"]) if pd.notna(row.get("year")) else 0
        category = str(row["category"]) if pd.notna(row.get("category")) else ""

        vectors_to_upsert.append({
            "id": f"paper_{record_num}",
            "values": batch_emb[offset].tolist(),
            "metadata": {
                "arxiv_id": arxiv_id,
                "title": title,
                "abstract": abstract,
                "authors": authors,
                "year": year,
                "category": category,
            }
        })

    index.upsert(vectors=vectors_to_upsert)

# 5. Виводимо загальну кількість векторів в індексі
time.sleep(2)
stats = index.describe_index_stats()
print(f"\n Завантаження завершено! Загальна кількість векторів в індексі '{INDEX_NAME}': {stats.total_vector_count}")
