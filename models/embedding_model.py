
from pathlib import Path

import numpy as np
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer


ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"

DATA_FILE = PROCESSED_DIR / "restaurants_clean.csv"
INDEX_FILE = PROCESSED_DIR / "restaurants.faiss"
ID_FILE = PROCESSED_DIR / "restaurant_ids.npy"

MODEL_NAME = "BAAI/bge-small-zh-v1.5"


class FoodEmbedding:
    def __init__(self, model_name=MODEL_NAME):
        print(f"正在加载模型：{model_name}")
        self.model = SentenceTransformer(model_name)
        print("BGE 模型加载成功。")

    @staticmethod
    def restaurant_to_text(row):
        fields = [
            f"餐馆名称：{row.get('name', '')}",
            f"菜品：{row.get('food_name', '')}",
            f"口味：{row.get('taste', '')}",
            f"辣度：{row.get('spicy_level', '')}",
            f"类别：{row.get('food_type', '')}",
            f"饮食文化：{row.get('culture', '')}",
            f"介绍：{row.get('notes', '')}",
        ]

        return "。".join(
            str(x).strip()
            for x in fields
            if str(x).strip()
        )

    def encode(self, texts, batch_size=32):
        if isinstance(texts, str):
            texts = [texts]

        vectors = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        return np.asarray(vectors, dtype="float32")

    def build_index(self):
        if not DATA_FILE.exists():
            raise FileNotFoundError(
                "请先运行 scripts/clean_data.py"
            )

        df = pd.read_csv(DATA_FILE, encoding="utf-8-sig")

        # 只为正式推荐资格的餐馆建立索引
        eligible = df[
            df["recommendation_eligible"].astype(str).str.lower().isin(
                ["true", "1"]
            )
        ].copy()

        if eligible.empty:
            print("当前没有通过地址和价格核验的餐馆。")
            print("暂不创建正式推荐索引。")
            return False

        texts = [
            self.restaurant_to_text(row)
            for row in eligible.to_dict("records")
        ]

        vectors = self.encode(texts)

        dimension = vectors.shape[1]

        index = faiss.IndexFlatIP(dimension)
        index.add(vectors)

        faiss.write_index(index, str(INDEX_FILE))

        ids = np.asarray(
            eligible["id"].astype(str).tolist(),
            dtype=np.str_
        )
        np.save(ID_FILE, ids, allow_pickle=False)

        print("\n========== FAISS 索引创建成功 ==========")
        print(f"向量数量：{index.ntotal}")
        print(f"向量维度：{dimension}")
        print(f"索引位置：{INDEX_FILE}")

        return True

    def search(self, query, top_k=5):
        if not INDEX_FILE.exists() or not ID_FILE.exists():
            raise FileNotFoundError(
                "FAISS 索引不存在，请先构建索引。"
            )

        index = faiss.read_index(str(INDEX_FILE))
        ids = np.load(ID_FILE, allow_pickle=False)

        query_vector = self.encode([query])

        scores, positions = index.search(
            query_vector,
            min(top_k, index.ntotal)
        )

        results = []

        for score, position in zip(scores[0], positions[0]):
            if position < 0:
                continue

            results.append({
                "id": str(ids[position]),
                "similarity": float(score)
            })

        return results


if __name__ == "__main__":
    embedding = FoodEmbedding()

    print("\n测试文本向量化：")
    vector = embedding.encode(
        ["想吃保定传统小吃，喜欢咸香，不太能吃辣。"]
    )

    print("向量形状：", vector.shape)
    print("向量范数：", np.linalg.norm(vector[0]))

    embedding.build_index()
