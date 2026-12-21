
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

FILES = {
    "restaurants": DATA_DIR / "restaurants.csv",
    "food_culture": DATA_DIR / "food_culture.csv",
    "user_feedback": DATA_DIR / "user_feedback.csv",
}


def check_file(name, path):
    print("\n" + "=" * 55)
    print(f"检查文件：{name}")
    print("=" * 55)

    if not path.exists():
        print(f"[错误] 文件不存在：{path}")
        return

    try:
        df = pd.read_csv(path, encoding="utf-8-sig")
    except Exception as e:
        print(f"[错误] 文件读取失败：{e}")
        return

    print("记录数量：", len(df))
    print("字段：", list(df.columns))

    if "id" in df.columns:
        print("重复 ID 数量：", df["id"].duplicated().sum())

    print("\n空值统计：")
    print(df.isna().sum().to_string())

    if name == "restaurants":
        required = [
            "id",
            "name",
            "food_name",
            "address",
            "avg_price",
            "latitude",
            "longitude",
            "address_verified",
            "price_verified",
            "coordinate_verified",
        ]

        missing = [
            field for field in required
            if field not in df.columns
        ]

        if missing:
            print("[错误] 缺少字段：", missing)
        else:
            print("\n地址核验数量：",
                  (df["address_verified"].astype(str).str.lower() == "true").sum())

            print("价格核验数量：",
                  (df["price_verified"].astype(str).str.lower() == "true").sum())

            print("坐标核验数量：",
                  (df["coordinate_verified"].astype(str).str.lower() == "true").sum())

            print("完整核验数量：",
                  (
                      (df["address_verified"].astype(str).str.lower() == "true")
                      & (df["price_verified"].astype(str).str.lower() == "true")
                      & (df["coordinate_verified"].astype(str).str.lower() == "true")
                  ).sum())

    if name == "food_culture":
        if "verified" in df.columns:
            count = (
                df["verified"].astype(str).str.lower() == "true"
            ).sum()

            print("已核验文化记录：", count)

    print("\n前五条记录：")
    print(df.head().to_string(index=False))


def main():
    print("保定美食数据集检查程序")

    for name, path in FILES.items():
        check_file(name, path)

    print("\n========== 检查结束 ==========")


if __name__ == "__main__":
    main()
