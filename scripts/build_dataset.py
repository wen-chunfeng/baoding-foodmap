
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

DATA_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# 1. 餐馆数据集
# 注意：以下均为候选记录，未核验信息保持为空
# =====================================================

RESTAURANTS = [
    {
        "id": "BD001",
        "name": "闫家驴肉老店（华电一校店）",
        "food_name": "驴肉火烧",
        "address": "",
        "avg_price": "",
        "taste": "咸香,鲜香",
        "spicy_level": "待核验",
        "food_type": "地方小吃",
        "culture": "保定驴肉火烧",
        "latitude": "",
        "longitude": "",
        "address_verified": "false",
        "price_verified": "false",
        "coordinate_verified": "false",
        "source": "待核验",
        "notes": "候选门店，需核实经营状态、地址和价格",
    },
    {
        "id": "BD002",
        "name": "白运章包子铺",
        "food_name": "保定包子",
        "address": "",
        "avg_price": "",
        "taste": "鲜香",
        "spicy_level": "待核验",
        "food_type": "传统面点",
        "culture": "白运章包子",
        "latitude": "",
        "longitude": "",
        "address_verified": "false",
        "price_verified": "false",
        "coordinate_verified": "false",
        "source": "待核验",
        "notes": "候选门店，需核实具体分店和经营状态",
    },
    {
        "id": "BD003",
        "name": "白家罩饼（复兴路店）",
        "food_name": "牛肉罩饼",
        "address": "",
        "avg_price": "",
        "taste": "咸香",
        "spicy_level": "待核验",
        "food_type": "地方小吃",
        "culture": "保定牛肉罩饼",
        "latitude": "",
        "longitude": "",
        "address_verified": "false",
        "price_verified": "false",
        "coordinate_verified": "false",
        "source": "待核验",
        "notes": "候选门店，需核实具体地址和价格",
    },
    {
        "id": "BD004",
        "name": "直隶安家罩饼",
        "food_name": "牛肉罩饼",
        "address": "",
        "avg_price": "",
        "taste": "咸香",
        "spicy_level": "待核验",
        "food_type": "地方小吃",
        "culture": "保定牛肉罩饼",
        "latitude": "",
        "longitude": "",
        "address_verified": "false",
        "price_verified": "false",
        "coordinate_verified": "false",
        "source": "待核验",
        "notes": "候选门店，需核实具体地址和价格",
    },
    {
        "id": "BD005",
        "name": "义春楼饭庄",
        "food_name": "传统保定菜",
        "address": "",
        "avg_price": "",
        "taste": "待核验",
        "spicy_level": "待核验",
        "food_type": "传统菜系",
        "culture": "保定传统饮食",
        "latitude": "",
        "longitude": "",
        "address_verified": "false",
        "price_verified": "false",
        "coordinate_verified": "false",
        "source": "待核验",
        "notes": "候选门店，需核实经营状态及具体菜品",
    },
    {
        "id": "BD006",
        "name": "保定驴肉火烧候选门店06",
        "food_name": "驴肉火烧",
        "address": "",
        "avg_price": "",
        "taste": "咸香",
        "spicy_level": "待核验",
        "food_type": "地方小吃",
        "culture": "保定驴肉火烧",
        "latitude": "",
        "longitude": "",
        "address_verified": "false",
        "price_verified": "false",
        "coordinate_verified": "false",
        "source": "待补充",
        "notes": "数据模板记录，必须替换为真实门店",
    },
    {
        "id": "BD007",
        "name": "保定罩饼候选门店07",
        "food_name": "牛肉罩饼",
        "address": "",
        "avg_price": "",
        "taste": "咸香",
        "spicy_level": "待核验",
        "food_type": "地方小吃",
        "culture": "保定牛肉罩饼",
        "latitude": "",
        "longitude": "",
        "address_verified": "false",
        "price_verified": "false",
        "coordinate_verified": "false",
        "source": "待补充",
        "notes": "数据模板记录，必须替换为真实门店",
    },
    {
        "id": "BD008",
        "name": "保定包子候选门店08",
        "food_name": "传统包子",
        "address": "",
        "avg_price": "",
        "taste": "鲜香",
        "spicy_level": "待核验",
        "food_type": "传统面点",
        "culture": "保定传统面点",
        "latitude": "",
        "longitude": "",
        "address_verified": "false",
        "price_verified": "false",
        "coordinate_verified": "false",
        "source": "待补充",
        "notes": "数据模板记录，必须替换为真实门店",
    },
    {
        "id": "BD009",
        "name": "保定酱菜候选门店09",
        "food_name": "槐茂酱菜",
        "address": "",
        "avg_price": "",
        "taste": "咸鲜",
        "spicy_level": "待核验",
        "food_type": "地方特色食品",
        "culture": "槐茂酱菜",
        "latitude": "",
        "longitude": "",
        "address_verified": "false",
        "price_verified": "false",
        "coordinate_verified": "false",
        "source": "待补充",
        "notes": "数据模板记录，必须替换为真实门店",
    },
    {
        "id": "BD010",
        "name": "保定豆腐丝候选门店10",
        "food_name": "高碑店豆腐丝",
        "address": "",
        "avg_price": "",
        "taste": "咸鲜",
        "spicy_level": "待核验",
        "food_type": "地方特色食品",
        "culture": "高碑店豆腐丝",
        "latitude": "",
        "longitude": "",
        "address_verified": "false",
        "price_verified": "false",
        "coordinate_verified": "false",
        "source": "待补充",
        "notes": "数据模板记录，必须替换为真实门店",
    },
]


# =====================================================
# 2. 保定饮食文化数据集
# 初始记录属于待核验资料，不代表已经完成史料核实
# =====================================================

FOOD_CULTURE = [
    {
        "id": "FC001",
        "food_name": "保定驴肉火烧",
        "description": "以火烧夹入驴肉为主要形式的地方特色小吃。",
        "origin": "具体历史沿革待查证",
        "feature": "火烧与驴肉搭配",
        "source": "",
        "verified": "false",
        "notes": "需补充可靠地方文化资料",
    },
    {
        "id": "FC002",
        "food_name": "牛肉罩饼",
        "description": "以饼类主食搭配牛肉和汤汁的地方特色食品。",
        "origin": "具体历史沿革待查证",
        "feature": "牛肉与饼类搭配",
        "source": "",
        "verified": "false",
        "notes": "需核验菜品介绍及地方特色",
    },
    {
        "id": "FC003",
        "food_name": "白运章包子",
        "description": "与保定传统包子饮食文化相关的特色食品。",
        "origin": "具体历史沿革待查证",
        "feature": "传统包子制作",
        "source": "",
        "verified": "false",
        "notes": "需补充品牌和历史资料",
    },
    {
        "id": "FC004",
        "food_name": "槐茂酱菜",
        "description": "保定具有代表性的传统酱菜相关食品。",
        "origin": "具体历史沿革待查证",
        "feature": "酱制蔬菜",
        "source": "",
        "verified": "false",
        "notes": "需补充品牌官方资料",
    },
    {
        "id": "FC005",
        "food_name": "白肉罩火烧",
        "description": "与保定地方饮食相关的传统食品名称。",
        "origin": "具体历史沿革待查证",
        "feature": "待进一步核验",
        "source": "",
        "verified": "false",
        "notes": "需核实具体制作方式和地域归属",
    },
    {
        "id": "FC006",
        "food_name": "高碑店豆腐丝",
        "description": "河北高碑店具有地域特色的豆制品。",
        "origin": "具体历史沿革待查证",
        "feature": "豆制品加工",
        "source": "",
        "verified": "false",
        "notes": "需补充地方特色及可靠出处",
    },
    {
        "id": "FC007",
        "food_name": "高阳田家烧鸡",
        "description": "与高阳地方饮食相关的烧鸡食品名称。",
        "origin": "具体历史沿革待查证",
        "feature": "烧鸡制作",
        "source": "",
        "verified": "false",
        "notes": "需核验品牌、制作工艺和来源",
    },
    {
        "id": "FC008",
        "food_name": "保定传统面食",
        "description": "保定及周边地区的面食饮食文化。",
        "origin": "待补充",
        "feature": "面食制作与地方饮食习惯",
        "source": "",
        "verified": "false",
        "notes": "需使用地方志等资料补充",
    },
    {
        "id": "FC009",
        "food_name": "保定传统菜",
        "description": "保定地方传统菜肴及相关饮食文化。",
        "origin": "待补充",
        "feature": "传统菜肴制作",
        "source": "",
        "verified": "false",
        "notes": "需补充可靠资料",
    },
    {
        "id": "FC010",
        "food_name": "保定地方饮食文化",
        "description": "保定地区传统食品、地方风味和饮食习俗的综合记录。",
        "origin": "待补充",
        "feature": "地方饮食文化",
        "source": "",
        "verified": "false",
        "notes": "需补充正式文献或政府资料",
    },
]


# =====================================================
# 3. 用户反馈数据集
# =====================================================

FEEDBACK_FIELDS = [
    "id",
    "user_id",
    "restaurant_id",
    "rating",
    "taste_preference",
    "price_satisfaction",
    "comment",
    "created_at",
]


# =====================================================
# 4. CSV 写入函数
# 不覆盖已有文件，防止误删用户数据
# =====================================================

def write_csv(path, rows, fieldnames):
    if path.exists():
        print(f"[跳过] 文件已经存在：{path}")
        print("       为保护已有数据，不执行覆盖。")
        return

    with path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"[成功] 创建文件：{path}")


def main():
    restaurant_fields = list(RESTAURANTS[0].keys())
    culture_fields = list(FOOD_CULTURE[0].keys())

    write_csv(
        DATA_DIR / "restaurants.csv",
        RESTAURANTS,
        restaurant_fields
    )

    write_csv(
        DATA_DIR / "food_culture.csv",
        FOOD_CULTURE,
        culture_fields
    )

    write_csv(
        DATA_DIR / "user_feedback.csv",
        [],
        FEEDBACK_FIELDS
    )

    print("\n========== 数据集创建完成 ==========")
    print(f"数据目录：{DATA_DIR}")
    print(f"餐馆候选记录：{len(RESTAURANTS)}")
    print(f"饮食文化记录：{len(FOOD_CULTURE)}")
    print("用户反馈：空表，等待真实用户填写")
    print("注意：候选记录不能直接作为已核验推荐数据。")


if __name__ == "__main__":
    main()
