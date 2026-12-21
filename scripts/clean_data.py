
import re
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"

SOURCE_FILE = DATA_DIR / "restaurants.csv"
CULTURE_FILE = DATA_DIR / "food_culture.csv"

OUTPUT_FILE = PROCESSED_DIR / "restaurants_clean.csv"
CULTURE_OUTPUT = PROCESSED_DIR / "food_culture_clean.csv"
QUALITY_FILE = PROCESSED_DIR / "data_quality_report.csv"


REQUIRED_COLUMNS = [
    "id", "name", "food_name", "address", "avg_price",
    "taste", "spicy_level", "food_type", "culture",
    "latitude", "longitude", "address_verified",
    "price_verified", "coordinate_verified", "source", "notes"
]


NULL_VALUES = ["", " ", "NULL", "null", "None", "none", "NaN", "nan"]

TASTE_MAPPING = {
    "咸": "咸香",
    "咸口": "咸香",
    "咸香": "咸香",
    "甜": "甜",
    "甜口": "甜",
    "酸": "酸",
    "酸口": "酸",
    "辣": "香辣",
    "辣味": "香辣",
    "香辣": "香辣",
    "麻辣": "麻辣",
    "清淡": "清淡",
    "鲜": "鲜香",
    "鲜香": "鲜香",
    "清香": "清香",
}


def normalize_text(value):
    if pd.isna(value):
        return ""

    value = str(value).strip()

    if value in NULL_VALUES:
        return ""

    return re.sub(r"\s+", " ", value)


def normalize_taste(value):
    value = normalize_text(value)

    if not value:
        return "未知"

    tags = re.split(r"[,，、;；/|]+", value)
    normalized = []

    for tag in tags:
        tag = tag.strip()
        if not tag:
            continue

        normalized.append(TASTE_MAPPING.get(tag, tag))

    return ";".join(dict.fromkeys(normalized)) if normalized else "未知"


def parse_number(value):
    if pd.isna(value):
        return None

    value = str(value).strip()

    if value in NULL_VALUES:
        return None

    value = value.replace("元", "").replace("￥", "").replace("¥", "")
    value = value.replace(",", "")

    try:
        number = float(value)
        if number < 0:
            return None
        return number
    except ValueError:
        return None


def parse_bool(value):
    value = normalize_text(value).lower()

    return value in {
        "true", "1", "yes", "y", "是", "已核验", "verified"
    }


def clean_restaurants():
    if not SOURCE_FILE.exists():
        raise FileNotFoundError(f"找不到原始文件：{SOURCE_FILE}")

    df = pd.read_csv(
        SOURCE_FILE,
        encoding="utf-8-sig",
        dtype=str,
        keep_default_na=False
    )

    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(f"餐馆数据缺少字段：{missing_columns}")

    df = df[REQUIRED_COLUMNS].copy()

    # 所有文本字段统一空值
    for col in df.columns:
        df[col] = df[col].map(normalize_text)

    original_count = len(df)

    # 删除没有唯一编号的记录
    df = df[df["id"].str.strip() != ""].copy()

    # ID 去重，保留第一条
    df = df.drop_duplicates(subset=["id"], keep="first")

    # 名称规范化后检查重复
    df["_normalized_name"] = (
        df["name"].str.lower().str.replace(r"\s+", "", regex=True)
    )

    df = df[
        df["_normalized_name"] != ""
    ].drop_duplicates(
        subset=["_normalized_name"],
        keep="first"
    )

    df = df.drop(columns=["_normalized_name"])

    # 价格数值化
    df["avg_price"] = df["avg_price"].map(parse_number)

    # 辣度统一为数值
    df["spicy_level"] = pd.to_numeric(
        df["spicy_level"],
        errors="coerce"
    )

    df.loc[
        ~df["spicy_level"].between(0, 5),
        "spicy_level"
    ] = pd.NA

    # 坐标数值化
    df["latitude"] = pd.to_numeric(
        df["latitude"],
        errors="coerce"
    )

    df["longitude"] = pd.to_numeric(
        df["longitude"],
        errors="coerce"
    )

    # 中国地理坐标合法范围检查
    valid_latitude = df["latitude"].between(-90, 90)
    valid_longitude = df["longitude"].between(-180, 180)

    invalid_coordinates = ~(
        valid_latitude & valid_longitude
    )

    df.loc[
        invalid_coordinates,
        ["latitude", "longitude"]
    ] = pd.NA

    # 统一口味标签
    df["taste"] = df["taste"].map(normalize_taste)

    # 统一核验状态
    verification_columns = [
        "address_verified",
        "price_verified",
        "coordinate_verified"
    ]

    for col in verification_columns:
        df[col] = df[col].map(
            lambda x: "true" if parse_bool(x) else "false"
        )

    # 名称和地址缺失检查
    df["name_missing"] = df["name"].eq("")
    df["address_missing"] = df["address"].eq("")

    # 只有明确核验的字段才能保留为 true
    df.loc[
        df["address_missing"],
        "address_verified"
    ] = "false"

    df.loc[
        df["avg_price"].isna(),
        "price_verified"
    ] = "false"

    df.loc[
        df["latitude"].isna() | df["longitude"].isna(),
        "coordinate_verified"
    ] = "false"

    # 生成推荐资格
    df["recommendation_eligible"] = (
        (df["name"] != "")
        & (df["address"] != "")
        & df["avg_price"].notna()
        & (df["address_verified"].eq("true"))
        & (df["price_verified"].eq("true"))
    )

    # 地图展示资格独立于正式推荐资格
    df["map_eligible"] = (
        df["latitude"].notna()
        & df["longitude"].notna()
        & df["latitude"].between(-90, 90)
        & df["longitude"].between(-180, 180)
        & df["coordinate_verified"].eq("true")
    )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    # 同时清洗文化数据，但不改变其原始字段结构
    if CULTURE_FILE.exists():
        culture = pd.read_csv(
            CULTURE_FILE,
            encoding="utf-8-sig",
            dtype=str,
            keep_default_na=False
        )

        for col in culture.columns:
            culture[col] = culture[col].map(normalize_text)

        if "id" in culture.columns:
            culture = culture.drop_duplicates(
                subset=["id"],
                keep="first"
            )

        culture.to_csv(
            CULTURE_OUTPUT,
            index=False,
            encoding="utf-8-sig"
        )

        print(f"文化数据清洗完成：{len(culture)} 条")

    quality_rows = [
        {
            "检查项目": "原始记录数",
            "结果": original_count
        },
        {
            "检查项目": "清洗后记录数",
            "结果": len(df)
        },
        {
            "检查项目": "重复或无编号记录清理数",
            "结果": original_count - len(df)
        },
        {
            "检查项目": "名称为空记录数",
            "结果": int(df["name_missing"].sum())
        },
        {
            "检查项目": "地址为空记录数",
            "结果": int(df["address_missing"].sum())
        },
        {
            "检查项目": "价格为空记录数",
            "结果": int(df["avg_price"].isna().sum())
        },
        {
            "检查项目": "坐标不完整记录数",
            "结果": int(
                (df["latitude"].isna() | df["longitude"].isna()).sum()
            )
        },
        {
            "检查项目": "符合正式推荐条件记录数",
            "结果": int(df["recommendation_eligible"].sum())
        },
        {
            "检查项目": "符合地图展示条件记录数",
            "结果": int(df["map_eligible"].sum())
        }
    ]

    pd.DataFrame(quality_rows).to_csv(
        QUALITY_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n========== 清洗完成 ==========")
    print(f"原始记录数：{original_count}")
    print(f"清洗后记录数：{len(df)}")
    print(f"正式推荐资格：{int(df['recommendation_eligible'].sum())}")
    print(f"地图展示资格：{int(df['map_eligible'].sum())}")
    print(f"清洗结果：{OUTPUT_FILE}")
    print(f"质量报告：{QUALITY_FILE}")


if __name__ == "__main__":
    clean_restaurants()
