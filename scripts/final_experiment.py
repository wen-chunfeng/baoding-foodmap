from pathlib import Path
from datetime import datetime
from collections import Counter
import csv
import math
import re
import shutil
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PROCESSED = DATA / "processed"
RESULTS = ROOT / "results"

SOURCE = DATA / "restaurants.csv"
CANDIDATES = DATA / "restaurants_amap_candidates_10.csv"
CLEAN = PROCESSED / "restaurants_experiment_clean.csv"
QUALITY = PROCESSED / "experiment_data_quality.csv"
ANNOTATION = DATA / "experiment_relevance_labels.csv"

BASE_COLUMNS = [
    "id", "name", "food_name", "address", "avg_price",
    "taste", "spicy_level", "food_type", "culture",
    "latitude", "longitude", "address_verified",
    "price_verified", "coordinate_verified", "source", "notes"
]

QUERIES = [
    ("Q001", "想吃保定传统小吃"),
    ("Q002", "想吃牛肉罩饼"),
    ("Q003", "想吃驴肉火烧"),
    ("Q004", "想吃家常菜"),
    ("Q005", "想吃火锅或米线")
]


def read_csv(path):
    """
    ?? UTF-8?UTF-8 BOM?GB18030/GBK?
    ???????????? UTF-8 BOM ???
    """
    path = Path(path)
    last_error = None

    for encoding in ("utf-8-sig", "gb18030", "gbk"):
        try:
            return pd.read_csv(
                path,
                encoding=encoding,
                dtype=str,
                keep_default_na=False
            )
        except UnicodeDecodeError as exc:
            last_error = exc

    raise UnicodeError(
        f"?????????{path}??????{last_error}"
    )


def write_csv(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def truth(value):
    return str(value).strip().lower() in ("true", "1", "yes")


def backup_source():
    if not SOURCE.exists():
        raise FileNotFoundError(f"找不到原始数据：{SOURCE}")

    if not CANDIDATES.exists():
        raise FileNotFoundError(
            f"找不到候选文件：{CANDIDATES}\n"
            "请先将下载的 restaurants_amap_candidates_10.csv "
            "放进 data 文件夹。"
        )

    backup = DATA / (
        "restaurants_before_experiment_"
        + datetime.now().strftime("%Y%m%d_%H%M%S")
        + ".csv"
    )

    shutil.copy2(SOURCE, backup)
    print("原始数据备份：", backup)


def import_candidates():
    original = read_csv(SOURCE)
    candidates = read_csv(CANDIDATES)

    missing = [c for c in BASE_COLUMNS if c not in candidates.columns]
    if missing:
        raise ValueError(f"候选CSV缺少字段：{missing}")

    missing = [c for c in BASE_COLUMNS if c not in original.columns]
    if missing:
        raise ValueError(f"原始CSV缺少字段：{missing}")

    candidates = candidates[BASE_COLUMNS].copy()
    original = original[BASE_COLUMNS].copy()

    if len(candidates) != 10:
        raise ValueError(f"候选记录应为10条，实际为{len(candidates)}")

    if candidates["id"].duplicated().any():
        raise ValueError("候选文件存在重复ID")

    existing_ids = set(original["id"].astype(str))
    new_rows = candidates[
        ~candidates["id"].astype(str).isin(existing_ids)
    ].copy()

    # 候选资料尚未完成价格、门店状态等独立核验。
    # 不允许把候选资料直接升级为正式核验通过。
    for col in ["address_verified", "price_verified",
                "coordinate_verified"]:
        new_rows[col] = "false"

    new_rows["notes"] = new_rows["notes"].astype(str) + (
        "；实验候选记录：地址、坐标、价格和营业状态"
        "仍需独立复核，暂不具备正式推荐资格"
    )

    combined = pd.concat(
        [original, new_rows],
        ignore_index=True
    )

    combined = combined.drop_duplicates(
        subset=["id"],
        keep="first"
    )

    write_csv(combined, SOURCE)

    print("原始记录数：", len(original))
    print("本次新增记录数：", len(new_rows))
    print("合并后记录数：", len(combined))

    return combined


def clean_data(df):
    df = df[BASE_COLUMNS].copy()

    for col in df.columns:
        df[col] = df[col].astype(str).str.strip()

    df = df[df["id"] != ""].copy()
    df = df.drop_duplicates(subset=["id"], keep="first")
    df = df[df["name"] != ""].copy()

    df["avg_price"] = pd.to_numeric(
        df["avg_price"], errors="coerce"
    )

    df["latitude"] = pd.to_numeric(
        df["latitude"], errors="coerce"
    )

    df["longitude"] = pd.to_numeric(
        df["longitude"], errors="coerce"
    )

    df["spicy_level"] = pd.to_numeric(
        df["spicy_level"], errors="coerce"
    )

    for col in [
        "address_verified",
        "price_verified",
        "coordinate_verified"
    ]:
        df[col] = df[col].map(
            lambda x: "true" if truth(x) else "false"
        )

    df.loc[
        df["avg_price"].isna(), "price_verified"
    ] = "false"

    df.loc[
        df["address"].eq(""), "address_verified"
    ] = "false"

    invalid_coords = (
        ~df["latitude"].between(-90, 90)
        | ~df["longitude"].between(-180, 180)
    )

    df.loc[
        invalid_coords, ["latitude", "longitude"]
    ] = float("nan")

    df.loc[
        df["latitude"].isna() | df["longitude"].isna(),
        "coordinate_verified"
    ] = "false"

    df["recommendation_eligible"] = (
        df["name"].ne("")
        & df["address"].ne("")
        & df["avg_price"].notna()
        & df["address_verified"].eq("true")
        & df["price_verified"].eq("true")
    )

    df["map_eligible"] = (
        df["recommendation_eligible"]
        & df["latitude"].notna()
        & df["longitude"].notna()
        & df["coordinate_verified"].eq("true")
    )

    write_csv(df, CLEAN)

    quality = pd.DataFrame([
        ["清洗后记录总数", len(df)],
        ["重复ID数量", int(df["id"].duplicated().sum())],
        ["名称缺失数量", int(df["name"].eq("").sum())],
        ["地址缺失数量", int(df["address"].eq("").sum())],
        ["价格缺失数量", int(df["avg_price"].isna().sum())],
        ["坐标缺失数量", int(
            (df["latitude"].isna() | df["longitude"].isna()).sum()
        )],
        ["正式推荐资格数量", int(df["recommendation_eligible"].sum())],
        ["地图展示资格数量", int(df["map_eligible"].sum())],
    ], columns=["检查项目", "结果"])

    write_csv(quality, QUALITY)

    print("\n数据质量报告：")
    print(quality.to_string(index=False))

    return df


def text_of(row):
    fields = [
        row.get("name", ""),
        row.get("food_name", ""),
        row.get("food_type", ""),
        row.get("culture", ""),
        row.get("taste", "")
    ]
    return " ".join(str(x) for x in fields if str(x).strip())


def char_ngrams(text, n=2):
    text = re.sub(r"\s+", "", str(text).lower())
    if not text:
        return Counter()
    if len(text) < n:
        return Counter([text])
    return Counter(text[i:i+n] for i in range(len(text)-n+1))


def cosine(a, b):
    if not a or not b:
        return 0.0
    dot = sum(a[k] * b.get(k, 0) for k in a)
    na = math.sqrt(sum(v*v for v in a.values()))
    nb = math.sqrt(sum(v*v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


def keyword_score(query, row):
    q = str(query).lower()
    fields = [
        str(row.get("name", "")).lower(),
        str(row.get("food_name", "")).lower(),
        str(row.get("food_type", "")).lower(),
        str(row.get("culture", "")).lower()
    ]

    score = 0.0
    for field in fields:
        if field and field in q:
            score += 2.0
        if q and q in field:
            score += 2.0

    # 关键词命中只用于排序，不表示真实相关性标签。
    for word in ["传统小吃", "保定", "牛肉罩饼",
                 "驴肉火烧", "家常菜", "火锅", "米线"]:
        if word in q and any(word in f for f in fields):
            score += 1.0

    return score


def rank_all(df, query):
    records = df.to_dict("records")
    query_vec = char_ngrams(query)

    output = []

    for row in records:
        text = text_of(row)
        doc_vec = char_ngrams(text)

        output.append({
            "restaurant_id": row["id"],
            "restaurant_name": row["name"],
            "keyword_score": keyword_score(query, row),
            "tfidf_proxy_score": cosine(query_vec, doc_vec)
        })

    result = pd.DataFrame(output)

    result["keyword_rank"] = (
        result["keyword_score"]
        .rank(method="first", ascending=False)
        .astype(int)
    )

    result["tfidf_proxy_rank"] = (
        result["tfidf_proxy_score"]
        .rank(method="first", ascending=False)
        .astype(int)
    )

    return result


def create_annotation_template(df):
    if ANNOTATION.exists():
        old = read_csv(ANNOTATION)
        required = {
            "query_id", "query_text", "restaurant_id",
            "restaurant_name", "relevance_label"
        }

        if required.issubset(old.columns):
            print("已有人工标注文件，保留，不覆盖：", ANNOTATION)
            return old

    rows = []

    for qid, query in QUERIES:
        for _, restaurant in df.iterrows():
            rows.append({
                "query_id": qid,
                "query_text": query,
                "restaurant_id": restaurant["id"],
                "restaurant_name": restaurant["name"],
                "relevance_label": ""
            })

    labels = pd.DataFrame(rows)
    write_csv(labels, ANNOTATION)

    print("\n已生成相关性标注模板：", ANNOTATION)
    print("标注规则：")
    print("0 = 不相关")
    print("1 = 部分相关")
    print("2 = 高度相关")
    print("请依据查询意图和餐馆实际菜品人工填写。")

    return labels


def dcg(relevances, k):
    values = relevances[:k]
    return sum(
        (2 ** rel - 1) / math.log2(i + 2)
        for i, rel in enumerate(values)
    )


def evaluate_one(ranked, labels, rank_col, k=5):
    all_metrics = []

    merged = ranked.merge(
        labels,
        on=["query_id", "restaurant_id"],
        how="inner"
    )

    for query_id, group in merged.groupby("query_id"):
        group = group.sort_values(rank_col)

        rel = group["relevance_label"].astype(int).tolist()
        top = rel[:k]

        relevant_total = sum(x > 0 for x in rel)
        relevant_top = sum(x > 0 for x in top)

        precision = relevant_top / k
        recall = (
            relevant_top / relevant_total
            if relevant_total else 0.0
        )

        ideal = sorted(rel, reverse=True)
        ideal_dcg = dcg(ideal, k)
        ndcg = dcg(rel, k) / ideal_dcg if ideal_dcg else 0.0

        hits = 0
        ap_sum = 0.0
        for i, value in enumerate(top, start=1):
            if value > 0:
                hits += 1
                ap_sum += hits / i

        ap = ap_sum / min(relevant_total, k) if relevant_total else 0.0

        all_metrics.append({
            "query_id": query_id,
            "precision_at_5": precision,
            "recall_at_5": recall,
            "ndcg_at_5": ndcg,
            "map_at_5": ap
        })

    per_query = pd.DataFrame(all_metrics)

    if per_query.empty:
        raise ValueError("没有可计算的查询标签。")

    summary = {
        "method": rank_col,
        "query_count": len(per_query),
        "precision_at_5": per_query["precision_at_5"].mean(),
        "recall_at_5": per_query["recall_at_5"].mean(),
        "ndcg_at_5": per_query["ndcg_at_5"].mean(),
        "map_at_5": per_query["map_at_5"].mean()
    }

    return summary, per_query


def run_evaluation(df, labels):
    if "relevance_label" not in labels.columns:
        print("标注表缺少 relevance_label，暂不评估。")
        return

    labels["relevance_label"] = labels["relevance_label"].astype(str).str.strip()

    if labels["relevance_label"].eq("").any():
        print("\n人工标注尚未完成。")
        print("尚未填写的标签数量：",
              int(labels["relevance_label"].eq("").sum()))
        print("请打开 data/experiment_relevance_labels.csv，")
        print("将每条记录填写为0、1或2，然后重新运行本脚本。")
        return

    if not labels["relevance_label"].isin(["0", "1", "2"]).all():
        raise ValueError("相关性标签只能填写0、1、2。")

    labels["relevance_label"] = labels["relevance_label"].astype(int)

    if not labels.groupby("query_id")["relevance_label"].apply(
        lambda x: (x > 0).any()
    ).all():
        raise ValueError("每个查询至少应有一条相关性大于0的标注。")

    ranking_frames = []

    for qid, query in QUERIES:
        result = rank_all(df, query)
        result["query_id"] = qid
        result["query_text"] = query
        ranking_frames.append(result)

    ranking = pd.concat(ranking_frames, ignore_index=True)

    write_csv(ranking, RESULTS / "ranking_results.csv")

    summary_rows = []
    detail_rows = []

    for method in ["keyword_rank", "tfidf_proxy_rank"]:
        summary, detail = evaluate_one(
            ranking,
            labels,
            method,
            k=5
        )
        summary_rows.append(summary)

        detail["method"] = method
        detail_rows.append(detail)

    summary_df = pd.DataFrame(summary_rows)
    detail_df = pd.concat(detail_rows, ignore_index=True)

    write_csv(summary_df, RESULTS / "metrics_comparison.csv")
    write_csv(detail_df, RESULTS / "metrics_by_query.csv")

    report = [
        "# 保定美食地图推荐算法实验报告",
        "",
        "## 实验说明",
        "",
        "- 实验对象：保定餐馆候选数据。",
        "- 对照方法：关键词匹配、字符二元组余弦相似度。",
        "- 评价标签：人工相关性标注，0/1/2。",
        "- 评价指标：Precision@5、Recall@5、NDCG@5、MAP@5。",
        "- 价格缺失的餐馆不具备正式价格推荐资格。",
        "- 本实验的排序结果属于探索性检索，不代表价格核验通过。",
        "",
        "## 指标对比",
        "",
        summary_df.to_markdown(index=False),
        "",
        "## 数据限制",
        "",
        "候选数据中的门店地址、坐标、价格及营业状态仍需独立复核。",
        "本实验不将未核实的价格或人工标签自动补齐。",
        "",
        "## 结果文件",
        "",
        "- ranking_results.csv",
        "- metrics_comparison.csv",
        "- metrics_by_query.csv",
        "- experiment_data_quality.csv",
    ]

    report_path = RESULTS / "experiment_report.md"
    report_path.write_text("\n".join(report), encoding="utf-8")

    print("\n========== 实验评价完成 ==========")
    print(summary_df.to_string(index=False))
    print("\n报告：", report_path)


def main():
    PROCESSED.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

    print("========== 保定美食地图实验 ==========")

    backup_source()
    combined = import_candidates()
    cleaned = clean_data(combined)

    labels = create_annotation_template(cleaned)
    run_evaluation(cleaned, labels)

    print("\n========== 执行结束 ==========")
    print("清洗数据：", CLEAN)
    print("质量报告：", QUALITY)
    print("人工标注：", ANNOTATION)
    print("实验结果目录：", RESULTS)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("\n实验执行失败：", repr(exc))
        raise
