
# -*- coding: utf-8 -*-

import sys
import random
import time
from pathlib import Path

# ============================================================
# 1. 项目路径配置
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ============================================================
# 2. 第三方库
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# 3. 项目模块
# ============================================================

from models.recommendation import FoodRecommendation
from models.embedding_model import FoodEmbedding

# ============================================================
# 4. 文件路径
# ============================================================

DATA_FILE = ROOT / "data" / "processed" / "restaurants_clean.csv"
QUERY_FILE = ROOT / "data" / "test_queries.csv"

RESULT_DIR = ROOT / "results"
FIGURE_DIR = RESULT_DIR / "figures"

RESULT_FILE = RESULT_DIR / "evaluation_results.csv"
SUMMARY_FILE = RESULT_DIR / "evaluation_summary.csv"

RANDOM_SEED = 42
TOP_K = 5


# ============================================================
# 5. 评价指标
# ============================================================

def precision_at_k(recommended, relevant, k):

    if k <= 0:
        return 0.0

    top = recommended[:k]

    if not top:
        return 0.0

    hits = sum(1 for x in top if x in relevant)

    return hits / k


def recall_at_k(recommended, relevant, k):

    if not relevant:
        return 0.0

    hits = sum(
        1 for x in recommended[:k]
        if x in relevant
    )

    return hits / len(relevant)


def dcg_at_k(recommended, relevance, k):

    score = 0.0

    for index, item in enumerate(recommended[:k]):

        rel = relevance.get(item, 0)

        score += (
            (2 ** rel - 1) /
            np.log2(index + 2)
        )

    return score


def ndcg_at_k(recommended, relevance, k):

    actual = dcg_at_k(
        recommended,
        relevance,
        k
    )

    ideal_items = sorted(
        relevance.keys(),
        key=lambda x: relevance[x],
        reverse=True
    )

    ideal = dcg_at_k(
        ideal_items,
        relevance,
        k
    )

    if ideal == 0:
        return 0.0

    return actual / ideal


# ============================================================
# 6. 关键词推荐基线 G1
# ============================================================

def keyword_rank(query, df):

    query_words = [
        word for word in [
            "驴肉",
            "火烧",
            "牛肉",
            "包子",
            "罩饼",
            "咸香",
            "清淡",
            "传统",
            "小吃",
            "面食"
        ]
        if word in query
    ]

    scored = []

    for _, row in df.iterrows():

        text = " ".join([
            str(row.get("name", "")),
            str(row.get("food_name", "")),
            str(row.get("taste", "")),
            str(row.get("food_type", "")),
            str(row.get("culture", ""))
        ])

        score = sum(
            1 for word in query_words
            if word in text
        )

        scored.append((
            str(row["id"]),
            score
        ))

    scored.sort(
        key=lambda x: x[1],
        reverse=True
    )

    return [
        item[0]
        for item in scored
    ]


# ============================================================
# 7. 统一推荐结果格式
# ============================================================

def normalize_results(results, eligible_ids, top_k):

    normalized = []

    eligible_set = set(eligible_ids)

    for item in results:

        if isinstance(item, dict):
            restaurant_id = str(item.get("id", ""))
        else:
            restaurant_id = str(item)

        if restaurant_id not in eligible_set:
            continue

        if restaurant_id in normalized:
            continue

        normalized.append(restaurant_id)

        if len(normalized) >= top_k:
            break

    return normalized


# ============================================================
# 8. 主实验程序
# ============================================================

def main():

    print("=" * 60)
    print("保定美食地图：推荐算法对比实验")
    print("=" * 60)

    print("\n项目根目录：", ROOT)

    # --------------------------------------------------------
    # 8.1 检查文件
    # --------------------------------------------------------

    if not DATA_FILE.exists():

        raise FileNotFoundError(
            "找不到清洗后的餐馆数据，请先执行：\n"
            "python scripts/clean_data.py"
        )

    if not QUERY_FILE.exists():

        raise FileNotFoundError(
            "找不到测试查询数据：\n"
            "data/test_queries.csv"
        )

    # --------------------------------------------------------
    # 8.2 读取数据
    # --------------------------------------------------------

    df = pd.read_csv(
        DATA_FILE,
        encoding="utf-8-sig"
    )

    queries = pd.read_csv(
        QUERY_FILE,
        encoding="utf-8-sig"
    )

    print("\n餐馆总数：", len(df))
    print("测试记录数：", len(queries))

    # --------------------------------------------------------
    # 8.3 检查字段
    # --------------------------------------------------------

    required_restaurant_columns = {
        "id",
        "recommendation_eligible"
    }

    required_query_columns = {
        "query_id",
        "query",
        "restaurant_id",
        "relevance_label"
    }

    missing_restaurant = (
        required_restaurant_columns -
        set(df.columns)
    )

    missing_query = (
        required_query_columns -
        set(queries.columns)
    )

    if missing_restaurant:

        raise ValueError(
            f"餐馆数据缺少字段：{missing_restaurant}"
        )

    if missing_query:

        raise ValueError(
            f"测试数据缺少字段：{missing_query}"
        )

    # --------------------------------------------------------
    # 8.4 处理标签
    # --------------------------------------------------------

    queries["relevance_label"] = pd.to_numeric(
        queries["relevance_label"],
        errors="coerce"
    )

    if queries["relevance_label"].isna().any():

        raise ValueError(
            "relevance_label 存在空值或非数字数据。"
        )

    if not queries["relevance_label"].isin([0, 1, 2]).all():

        raise ValueError(
            "相关性标签只能为 0、1、2。"
        )

    queries["restaurant_id"] = (
        queries["restaurant_id"].astype(str)
    )

    df["id"] = df["id"].astype(str)

    # --------------------------------------------------------
    # 8.5 筛选正式推荐餐馆
    # --------------------------------------------------------

    eligible = df[
        df["recommendation_eligible"]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "yes"])
    ].copy()

    if eligible.empty:

        print("\n当前没有通过正式推荐核验的餐馆。")

        print(
            "请先完成餐馆核验，再运行本脚本。"
        )

        return

    eligible_ids = eligible["id"].tolist()

    eligible_set = set(eligible_ids)

    print(
        "\n通过正式推荐核验的餐馆数量：",
        len(eligible)
    )

    # --------------------------------------------------------
    # 8.6 检查有效标签
    # --------------------------------------------------------

    queries = queries[
        queries["restaurant_id"].isin(eligible_set)
    ].copy()

    if queries.empty:

        print(
            "\n测试数据中没有对应正式推荐餐馆的标注记录。"
        )

        return

    if not (queries["relevance_label"] > 0).any():

        print(
            "\n测试数据中没有有效相关性标签。"
        )

        return

    # --------------------------------------------------------
    # 8.7 初始化实验目录
    # --------------------------------------------------------

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # 8.8 初始化推荐模型
    # --------------------------------------------------------

    print("\n正在初始化推荐模型...")

    recommender = FoodRecommendation()

    embedding = FoodEmbedding()

    print("正在构建语义检索索引...")

    embedding.build_index()

    print("推荐模型初始化完成。")

    # --------------------------------------------------------
    # 8.9 设置随机种子
    # --------------------------------------------------------

    random.seed(RANDOM_SEED)

    np.random.seed(RANDOM_SEED)

    records = []

    grouped = queries.groupby("query_id")

    total_queries = len(grouped)

    print(
        f"\n开始执行实验，共 {total_queries} 个查询。"
    )

    # ========================================================
    # 9. 逐条执行实验
    # ========================================================

    for query_number, (query_id, group) in enumerate(
        grouped,
        start=1
    ):

        print(
            f"\n[{query_number}/{total_queries}] "
            f"Query ID: {query_id}"
        )

        query_text = str(
            group.iloc[0]["query"]
        )

        print("查询内容：", query_text)

        # ----------------------------------------------------
        # 9.1 构建相关性字典
        # ----------------------------------------------------

        relevance = dict(
            zip(
                group["restaurant_id"].astype(str),
                group["relevance_label"].astype(int)
            )
        )

        relevant = {
            item
            for item, label in relevance.items()
            if label > 0
        }

        if not relevant:

            print("没有有效相关餐馆，跳过。")

            continue

        methods = {}

        times = {}

        # ----------------------------------------------------
        # G0：随机推荐
        # ----------------------------------------------------

        start = time.perf_counter()

        random_results = eligible_ids.copy()

        random.shuffle(random_results)

        methods["G0"] = random_results[:TOP_K]

        times["G0"] = (
            time.perf_counter() - start
        )

        # ----------------------------------------------------
        # G1：关键词匹配
        # ----------------------------------------------------

        start = time.perf_counter()

        keyword_results = keyword_rank(
            query_text,
            eligible
        )

        methods["G1"] = keyword_results[:TOP_K]

        times["G1"] = (
            time.perf_counter() - start
        )

        # ----------------------------------------------------
        # G2：BGE + FAISS 语义检索
        # ----------------------------------------------------

        start = time.perf_counter()

        semantic_results = embedding.search(
            query_text,
            TOP_K
        )

        methods["G2"] = normalize_results(
            semantic_results,
            eligible_ids,
            TOP_K
        )

        times["G2"] = (
            time.perf_counter() - start
        )

        # ----------------------------------------------------
        # G3：规则筛选 + 语义 + 个性化排序
        # ----------------------------------------------------

        start = time.perf_counter()

        budget = group.iloc[0].get(
            "budget",
            None
        )

        taste = group.iloc[0].get(
            "taste_preference",
            "不限"
        )

        spicy = group.iloc[0].get(
            "spicy_preference",
            "不限"
        )

        food_type = group.iloc[0].get(
            "food_type",
            "不限"
        )

        if pd.isna(budget):
            budget = None

        results = recommender.recommend(
            query=query_text,
            budget=budget,
            taste=taste,
            spicy_preference=spicy,
            food_type=food_type,
            top_k=TOP_K
        )

        methods["G3"] = normalize_results(
            results,
            eligible_ids,
            TOP_K
        )

        times["G3"] = (
            time.perf_counter() - start
        )

        # ----------------------------------------------------
        # 9.10 计算评价指标
        # ----------------------------------------------------

        for method, recommended in methods.items():

            p = precision_at_k(
                recommended,
                relevant,
                TOP_K
            )

            r = recall_at_k(
                recommended,
                relevant,
                TOP_K
            )

            n = ndcg_at_k(
                recommended,
                relevance,
                TOP_K
            )

            records.append({

                "query_id": query_id,

                "method": method,

                "precision_at_k": p,

                "recall_at_k": r,

                "ndcg_at_k": n,

                "response_time_seconds": times[method]

            })

            print(
                f"{method}: "
                f"P@{TOP_K}={p:.4f}, "
                f"R@{TOP_K}={r:.4f}, "
                f"NDCG@{TOP_K}={n:.4f}, "
                f"Time={times[method]:.6f}s"
            )

    # ========================================================
    # 10. 保存实验结果
    # ========================================================

    if not records:

        print(
            "\n没有生成有效实验记录。"
        )

        return

    result_df = pd.DataFrame(records)

    result_df.to_csv(
        RESULT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # 10.1 计算平均指标
    # --------------------------------------------------------

    summary = result_df.groupby("method")[
        [
            "precision_at_k",
            "recall_at_k",
            "ndcg_at_k",
            "response_time_seconds"
        ]
    ].mean()

    summary.to_csv(
        SUMMARY_FILE,
        encoding="utf-8-sig"
    )

    # ========================================================
    # 11. 输出实验结果
    # ========================================================

    print("\n" + "=" * 60)

    print("实验结果汇总")

    print("=" * 60)

    print(
        summary.to_string()
    )

    # ========================================================
    # 12. 绘制评价指标对比图
    # ========================================================

    metrics = [

        (
            "precision_at_k",
            "Precision@K",
            "precision_comparison.png"
        ),

        (
            "recall_at_k",
            "Recall@K",
            "recall_comparison.png"
        ),

        (
            "ndcg_at_k",
            "NDCG@K",
            "ndcg_comparison.png"
        ),

        (
            "response_time_seconds",
            "Response Time (seconds)",
            "response_time_comparison.png"
        )

    ]

    for column, title, filename in metrics:

        plt.figure(
            figsize=(8, 5)
        )

        summary[column].plot(
            kind="bar"
        )

        plt.title(title)

        plt.xlabel("Method")

        plt.ylabel(title)

        plt.xticks(
            rotation=0
        )

        plt.tight_layout()

        plt.savefig(
            FIGURE_DIR / filename,
            dpi=200
        )

        plt.close()

    # ========================================================
    # 13. 实验完成
    # ========================================================

    print("\n" + "=" * 60)

    print("实验执行完成！")

    print("=" * 60)

    print("\n实验明细：")
    print(RESULT_FILE)

    print("\n实验汇总：")
    print(SUMMARY_FILE)

    print("\n图表目录：")
    print(FIGURE_DIR)

    print("\n生成图表：")

    for _, _, filename in metrics:

        print(
            " -",
            FIGURE_DIR / filename
        )


# ============================================================
# 14. 程序入口
# ============================================================

if __name__ == "__main__":

    main()
