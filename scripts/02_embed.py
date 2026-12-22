from pathlib import Path
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

# 1. Завантаження датасету
input_path = Path("data/arxiv_subset.parquet")
df = pd.read_parquet(input_path)

# 2. Підготовка текстів у форматі: title + " [SEP] " + abstract
titles = df["title"].fillna("").astype(str)
abstracts = df["abstract"].fillna("").astype(str)
texts = (titles + " [SEP] " + abstracts).tolist()

# 3. Завантаження моделі allenai/specter2_base через sentence-transformers
model = SentenceTransformer("allenai/specter2_base")

# 4. Генерація ембеддингів (батчами, з прогрес-баром та L2-нормалізацією)
embeddings = model.encode(
    texts,
    batch_size=64,
    show_progress_bar=True,
    normalize_embeddings=True,
    convert_to_numpy=True,
)

# 5. Виведення контрольних метрик у консоль
num_texts = len(texts)
embedding_dim = embeddings.shape[1]
first_norm = float(np.linalg.norm(embeddings[0]))

print(f"Оброблено текстів: {num_texts}")
print(f"Розмірність ембеддингів: {embedding_dim}")
print(f"L2-норма першого ембеддингу: {first_norm:.6f}")

# 6–7. Створення директорії та збереження результату у форматі NumPy
output_dir = Path("embeddings")
output_dir.mkdir(parents=True, exist_ok=True)
output_path = output_dir / "embeddings.npy"

np.save(output_path, embeddings)
print(f"Ембеддинги успішно збережено у: {output_path}")