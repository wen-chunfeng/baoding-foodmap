
from pathlib import Path

import pandas as pd

from models.embedding_model import FoodEmbedding


ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "processed" / "restaurants_clean.csv"


class FoodRecommendation:
    def __init__(self):
        if not DATA_FILE.exists():
            raise FileNotFoundError(
                "请先执行 python scripts/clean_data.py"
            )

        self.df = pd.read_csv(
            DATA_FILE,
            encoding="utf-8-sig"
        )

        self.embedding = None

    def load_embedding(self):
        if self.embedding is None:
            self.embedding = FoodEmbedding()

    @staticmethod
    def is_verified(row):
        return (
            str(row.get("address_verified", "")).lower() == "true"
            and str(row.get("price_verified", "")).lower() == "true"
            and pd.notna(row.get("avg_price"))
            and str(row.get("name", "")).strip() != ""
            and str(row.get("address", "")).strip() != ""
        )

    def hard_filter(
        self,
        budget=None,
        taste=None,
        spicy_preference="不限",
        food_type=None
    ):
        df = self.df.copy()

        # 只允许地址、价格均核验的餐馆进入正式推荐
        df = df[df.apply(self.is_verified, axis=1)]

        if budget is not None:
            df = df[df["avg_price"] <= float(budget)]

        if taste and taste != "不限":
            df = df[
                df["taste"].astype(str).str.contains(
                    taste,
                    case=False,
                    na=False
                )
            ]

        if spicy_preference == "不吃辣":
            df = df[
                pd.to_numeric(
                    df["spicy_level"],
                    errors="coerce"
                ).fillna(99) == 0
            ]

        elif spicy_preference == "微辣":
            df = df[
                pd.to_numeric(
                    df["spicy_level"],
                    errors="coerce"
                ).fillna(99) <= 1
            ]

        elif spicy_preference == "中辣":
            df = df[
                pd.to_numeric(
                    df["spicy_level"],
                    errors="coerce"
                ).fillna(99) <= 3
            ]

        if food_type and food_type != "不限":
            df = df[
                df["food_type"].astype(str).str.contains(
                    food_type,
                    na=False
                )
            ]

        return df.copy()

    @staticmethod
    def budget_score(price, budget):
        if budget is None or budget <= 0:
            return 1.0

        if pd.isna(price):
            return 0.0

        if price > budget:
            return 0.0

        return max(0.0, 1 - float(price) / (budget * 1.5))

    @staticmethod
    def taste_score(row, taste):
        if not taste or taste == "不限":
            return 1.0

        actual = str(row.get("taste", ""))

        return 1.0 if taste in actual else 0.0

    @staticmethod
    def culture_score(row, query):
        text = " ".join([
            str(row.get("food_name", "")),
            str(row.get("culture", "")),
            str(row.get("food_type", ""))
        ])

        keywords = ["保定", "传统", "地方", "特色", "小吃"]

        if any(word in query for word in keywords):
            return 1.0 if any(word in text for word in keywords) else 0.0

        return 0.5

    def recommend(
        self,
        query,
        budget=None,
        taste="不限",
        spicy_preference="不限",
        food_type="不限",
        top_k=5
    ):
        candidates = self.hard_filter(
            budget=budget,
            taste=taste,
            spicy_preference=spicy_preference,
            food_type=food_type
        )

        if candidates.empty:
            return []

        self.load_embedding()

        search_results = self.embedding.search(
            query,
            top_k=max(top_k * 3, 10)
        )

        similarity_map = {
            item["id"]: item["similarity"]
            for item in search_results
        }

        results = []

        for row in candidates.to_dict("records"):
            semantic = similarity_map.get(str(row["id"]), 0.0)

            # BGE 余弦相似度经过归一化后可能处于负数至1之间
            semantic_score = max(0.0, min(1.0, semantic))

            price_score = self.budget_score(
                row.get("avg_price"),
                budget
            )

            preference_score = self.taste_score(
                row,
                taste
            )

            culture = self.culture_score(row, query)

            total = (
                0.40 * semantic_score
                + 0.25 * price_score
                + 0.20 * preference_score
                + 0.15 * culture
            )

            reasons = [
                f"语义匹配得分：{semantic_score:.2f}",
                f"预算匹配得分：{price_score:.2f}",
                f"口味匹配得分：{preference_score:.2f}",
                f"文化相关得分：{culture:.2f}",
            ]

            results.append({
                **row,
                "semantic_score": semantic_score,
                "budget_score": price_score,
                "taste_score": preference_score,
                "culture_score": culture,
                "total_score": total,
                "recommendation_reason": "；".join(reasons)
            })

        results.sort(
            key=lambda x: x["total_score"],
            reverse=True
        )

        return results[:top_k]


if __name__ == "__main__":
    recommender = FoodRecommendation()

    output = recommender.recommend(
        query="想吃保定传统小吃，喜欢咸香，不吃辣，预算30元。",
        budget=30,
        taste="咸香",
        spicy_preference="不吃辣",
        food_type="传统小吃"
    )

    print("推荐结果：")
    for item in output:
        print(
            item["name"],
            item["total_score"],
            item["recommendation_reason"]
        )
