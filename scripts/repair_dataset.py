
import csv
import shutil
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

RESTAURANTS_FILE = DATA_DIR / "restaurants.csv"
FEEDBACK_FILE = DATA_DIR / "user_feedback.csv"

# 餐馆数据目前实际使用的16列结构
RESTAURANT_COLUMNS = [
    "id",
    "name",
    "food_name",
    "address",
    "avg_price",
    "taste",
    "spicy_level",
    "food_type",
    "culture",
    "latitude",
    "longitude",
    "address_verified",
    "price_verified",
    "coordinate_verified",
    "source",
    "notes",
]

# 用户反馈表结构
FEEDBACK_COLUMNS = [
    "id",
    "restaurant_id",
    "restaurant_name",
    "rating",
    "taste_match",
    "price_match",
    "comment",
    "created_at",
]


def make_backup(file_path):
    """修复前备份原文件。"""
    if not file_path.exists():
        return

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = file_path.with_name(
        f"{file_path.stem}_{timestamp}.bak{file_path.suffix}"
    )

    shutil.copy2(file_path, backup_path)
    print(f"[备份] {backup_path.name}")


def repair_restaurants():
    print("\n========== 修复 restaurants.csv ==========")

    if not RESTAURANTS_FILE.exists():
        raise FileNotFoundError(RESTAURANTS_FILE)

    # 读取原始 CSV，跳过空行
    with open(
        RESTAURANTS_FILE,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        rows = [
            row
            for row in csv.reader(file)
            if row and any(str(value).strip() for value in row)
        ]

    if not rows:
        raise ValueError("restaurants.csv 没有有效内容，停止修复。")

    original_header = [value.strip() for value in rows[0]]

    if original_header != RESTAURANT_COLUMNS:
        raise ValueError(
            "餐馆 CSV 表头与预期结构不一致。\n"
            f"实际表头：{original_header}\n"
            f"预期表头：{RESTAURANT_COLUMNS}\n"
            "为避免误改数据，已停止修复。"
        )

    repaired_rows = []
    padded_count = 0
    merged_count = 0

    for line_number, row in enumerate(rows[1:], start=2):
        if len(row) < len(RESTAURANT_COLUMNS):
            missing = len(RESTAURANT_COLUMNS) - len(row)
            row.extend([""] * missing)
            padded_count += 1

        elif len(row) > len(RESTAURANT_COLUMNS):
            # 多出的字段合并进最后的 notes 字段，避免丢失内容
            extra = row[len(RESTAURANT_COLUMNS) - 1:]
            row = row[:len(RESTAURANT_COLUMNS) - 1] + [
                ",".join(extra)
            ]
            merged_count += 1

        repaired_rows.append(row)

    make_backup(RESTAURANTS_FILE)

    with open(
        RESTAURANTS_FILE,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        writer = csv.writer(file)
        writer.writerow(RESTAURANT_COLUMNS)
        writer.writerows(repaired_rows)

    print(f"保留记录数：{len(repaired_rows)}")
    print(f"补齐字段的记录数：{padded_count}")
    print(f"合并多余字段的记录数：{merged_count}")
    print("[成功] restaurants.csv 格式修复完成")


def repair_feedback():
    print("\n========== 初始化 user_feedback.csv ==========")

    if not FEEDBACK_FILE.exists():
        FEEDBACK_FILE.parent.mkdir(parents=True, exist_ok=True)

    if FEEDBACK_FILE.stat().st_size == 0:
        make_backup(FEEDBACK_FILE)

        with open(
            FEEDBACK_FILE,
            "w",
            encoding="utf-8-sig",
            newline=""
        ) as file:
            writer = csv.writer(file)
            writer.writerow(FEEDBACK_COLUMNS)

        print("[成功] 空文件已初始化，写入反馈表头。")
        return

    # 非空文件不直接覆盖，先检查结构
    with open(
        FEEDBACK_FILE,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        rows = list(csv.reader(file))

    if not rows:
        raise ValueError("反馈文件无法读取，停止修改。")

    if rows[0] != FEEDBACK_COLUMNS:
        print("[警告] 反馈文件已有内容，但表头与当前预期不一致。")
        print("实际表头：", rows[0])
        print("没有修改该文件，请先检查。")
        return

    print(f"[保留] 已有反馈记录数：{len(rows) - 1}")


def main():
    print("保定美食地图：CSV 格式修复程序")
    print("本程序不会重新生成或删除已有餐馆、文化数据。")

    repair_restaurants()
    repair_feedback()

    print("\n========== 修复结束 ==========")


if __name__ == "__main__":
    main()
