
from pathlib import Path
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"

INPUT_FILE = PROCESSED_DIR / "restaurants_clean.csv"
OUTPUT_FILE = PROCESSED_DIR / "verification_queue.csv"

EXTRA_COLUMNS = [
    "verified_by",
    "verified_at",
    "verification_evidence",
    "verification_status"
]


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            "请先运行：python scripts/clean_data.py"
        )

    df = pd.read_csv(
        INPUT_FILE,
        encoding="utf-8-sig",
        dtype=str,
        keep_default_na=False
    )

    # 如果已有核验清单，保留用户此前填写的核验信息
    if OUTPUT_FILE.exists():
        old = pd.read_csv(
            OUTPUT_FILE,
            encoding="utf-8-sig",
            dtype=str,
            keep_default_na=False
        )

        preserved = [
            "id",
            "verified_by",
            "verified_at",
            "verification_evidence",
            "verification_status"
        ]

        if all(col in old.columns for col in preserved):
            old_info = old[preserved].drop_duplicates(
                subset=["id"],
                keep="last"
            )

            df = df.merge(
                old_info,
                on="id",
                how="left",
                suffixes=("", "_old")
            )

            for col in EXTRA_COLUMNS:
                old_col = f"{col}_old"

                if old_col in df.columns:
                    df[col] = df[old_col].where(
                        df[old_col].astype(str).str.strip() != "",
                        df[col] if col in df.columns else ""
                    )
                    df.drop(columns=[old_col], inplace=True)

    for col in EXTRA_COLUMNS:
        if col not in df.columns:
            df[col] = ""

    df["verification_status"] = (
        df["verification_status"].replace("", "待核验")
    )

    # 生成需要核验的内容
    def missing_items(row):
        missing = []

        if row.get("name", "").strip() == "":
            missing.append("餐馆名称")

        if row.get("address_verified", "").lower() != "true":
            missing.append("地址")

        if row.get("price_verified", "").lower() != "true":
            missing.append("人均价格")

        if row.get("coordinate_verified", "").lower() != "true":
            missing.append("经纬度")

        if not row.get("source", "").strip():
            missing.append("数据来源")

        return "、".join(missing) if missing else "无"

    df["items_to_verify"] = df.apply(
        missing_items,
        axis=1
    )

    # 核验状态不能仅由填写了核验人员决定
    # 三项状态均为 true，且有人员、日期和证据才允许标记完成
    def determine_status(row):
        fields_ok = all(
            str(row.get(col, "")).lower() == "true"
            for col in [
                "address_verified",
                "price_verified",
                "coordinate_verified"
            ]
        )

        evidence_ok = all(
            str(row.get(col, "")).strip() != ""
            for col in [
                "verified_by",
                "verified_at",
                "verification_evidence"
            ]
        )

        if fields_ok and evidence_ok:
            return "已完成核验"

        return "待核验"

    df["verification_status"] = df.apply(
        determine_status,
        axis=1
    )

    df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print("========== 人工核验清单生成完成 ==========")
    print(f"记录数：{len(df)}")
    print(f"待核验：{(df['verification_status'] == '待核验').sum()}")
    print(f"已完成：{(df['verification_status'] == '已完成核验').sum()}")
    print(f"文件位置：{OUTPUT_FILE}")

    print("\n需要核验的记录：")
    print(
        df[
            ["id", "name", "items_to_verify", "verification_status"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
