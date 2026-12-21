from pathlib import Path
from datetime import datetime
import shutil
import pandas as pd

root = Path(".")
csv_path = root / "data/restaurants.csv"
clean_path = root / "scripts/clean_data.py"

if not csv_path.exists() or not clean_path.exists():
    raise SystemExit("[停止] 找不到 restaurants.csv 或 clean_data.py")

df = pd.read_csv(csv_path, encoding="utf-8-sig", dtype=str).fillna("")

required = [
    "id", "name", "address", "avg_price",
    "latitude", "longitude", "address_verified",
    "price_verified", "coordinate_verified", "source", "notes"
]
missing = [c for c in required if c not in df.columns]
if missing:
    raise SystemExit(f"[停止] CSV 缺少字段：{missing}")

if len(df) != 15 or df["id"].nunique() != 15:
    raise SystemExit("[停止] 餐馆数量或ID不符合预期，未修改文件。")

expected_ids = {
    "BD001", "BD002", "BD003", "BD004", "BD005",
    "BD101", "BD102", "BD103", "BD104", "BD105",
    "BD106", "BD107", "BD108", "BD109", "BD110"
}
if set(df["id"]) != expected_ids:
    raise SystemExit("[停止] 当前ID集合与预期不一致，未修改文件。")

stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
csv_backup = csv_path.with_name(f"restaurants_before_release_{stamp}.csv")
code_backup = clean_path.with_name(f"clean_data_before_release_{stamp}.py")
shutil.copy2(csv_path, csv_backup)
shutil.copy2(clean_path, code_backup)

def append_note(rid, message):
    mask = df["id"] == rid
    old = df.loc[mask, "notes"].iloc[0]
    if message not in old:
        df.loc[mask, "notes"] = (old + "；" + message).strip("；")

def append_source(rid, message):
    mask = df["id"] == rid
    old = df.loc[mask, "source"].iloc[0]
    if message not in old:
        df.loc[mask, "source"] = (old + "；" + message).strip("；")

# 采用公开资料中的门店地址。
# BD001：携程及地方餐饮资料采用654号。
df.loc[df["id"] == "BD001", "address"] = "河北省保定市莲池区永华北大街654号"

# BD104：采用高德POI的1211号；其他平台出现1227号，保留冲突说明。
df.loc[df["id"] == "BD104", "address"] = "河北省保定市竞秀区乐凯北大街1211号"
append_note(
    "BD104",
    "地址冲突：高德POI为1211号，城市吧为1227号；本项目采用高德1211号。人均价格来源页面使用1227号，价格作为同名门店参考值。"
)

# 有具体门店公开人均消费来源的记录。
# BD104的价格来源存在门牌差异，已在notes中披露。
prices = {
    "BD001": ("41", "携程：闫家驴肉老店（华电一校店）"),
    "BD002": ("36", "携程：白运章（市场街店）"),
    "BD003": ("62", "携程：白府牛罩（复兴路总店）"),
    "BD004": ("63", "携程：直隶安家罩饼（总店）"),
    "BD104": ("68", "城市吧：美食乡（保府市集店），门牌存在来源差异"),
    "BD105": ("69", "携程：慧泽园·家宴楼·烤鸭店"),
    "BD106": ("40", "携程：大柳树保定菜·鱼头泡饼（二道桥店）"),
    "BD108": ("101", "携程：海底捞火锅（万博广场店）"),
    "BD110": ("28", "携程：闫家驴肉火烧（五四店）"),
}

for rid, (price, source) in prices.items():
    df.loc[df["id"] == rid, "avg_price"] = price
    df.loc[df["id"] == rid, "price_verified"] = "true"
    append_source(rid, source)
    append_note(
        rid,
        "人均价格来自公开平台展示，属于参考人均消费；非现场核价，价格可能随时间变化。"
    )

# 其余6家没有找到足够可靠的具体门店价格，不填造数据。
missing_price_ids = {"BD005", "BD101", "BD102", "BD103", "BD107", "BD109"}
for rid in missing_price_ids:
    df.loc[df["id"] == rid, "avg_price"] = ""
    df.loc[df["id"] == rid, "price_verified"] = "false"
    append_note(rid, "截至本次整理，未找到足够可靠的具体门店人均价格，保留待补。")

# 15家地址均有公开资料依据。
# 其中BD001、BD104已按上方规则处理地址冲突。
df["address_verified"] = "true"

# 以下13家有具体POI/坐标来源。
# BD004、BD005目前没有可靠的精确门店坐标，继续保留空值。
coordinate_ids = {
    "BD001", "BD002", "BD003",
    "BD101", "BD102", "BD103", "BD104", "BD105",
    "BD106", "BD107", "BD108", "BD109", "BD110"
}
for rid in coordinate_ids:
    df.loc[df["id"] == rid, "coordinate_verified"] = "true"
    append_note(
        rid,
        "坐标依据为对应高德POI记录；坐标按高德GCJ-02来源保存。"
    )

for rid in {"BD004", "BD005"}:
    df.loc[df["id"] == rid, "latitude"] = ""
    df.loc[df["id"] == rid, "longitude"] = ""
    df.loc[df["id"] == rid, "coordinate_verified"] = "false"
    append_note(rid, "尚未取得可确认具体门店位置的精确POI坐标，暂不提供地图定位。")

# 价格来源网址记录
urls = {
    "BD001": "https://gs.ctrip.com/html5/you/foods/fooddetail/459/16950.html",
    "BD002": "https://gs.ctrip.com/html5/you/foods/fooddetail/459/17239.html",
    "BD003": "https://gs.ctrip.com/html5/you/foods/fooddetail/2582/6948920.html",
    "BD004": "https://gs.ctrip.com/html5/you/foods/fooddetail/1446055/13787864.html",
    "BD104": "https://m.city8.com/baoding/cater/879s8580j9ceb0f576",
    "BD105": "https://gs.ctrip.com/html5/you/foods/459/list-c4898.html",
    "BD106": "https://gs.ctrip.com/html5/you/foods/poiAround/459/78344133-78344133-food.html",
    "BD108": "https://gs.ctrip.com/html5/you/foods/baoding459/17056725.html",
    "BD110": "https://you.ctrip.com/food/459/7642304.html",
}
for rid, url in urls.items():
    append_note(rid, "价格参考来源：" + url)

# 写入CSV
df.to_csv(csv_path, index=False, encoding="utf-8-sig")

# 修复clean_data.py的布尔值判断
content = clean_path.read_text(encoding="utf-8-sig")

for old, new in [
    ('df["address_verified"] == "true"', 'df["address_verified"].eq(True)'),
    ('df["price_verified"] == "true"', 'df["price_verified"].eq(True)'),
    ('df["coordinate_verified"] == "true"', 'df["coordinate_verified"].eq(True)'),
]:
    count = content.count(old)
    if count != 1:
        raise SystemExit(
            f"[停止] clean_data.py中预期找到一次 {old}，实际{count}次。"
            "CSV已备份并更新；清洗代码未写入，请检查源码。"
        )
    content = content.replace(old, new, 1)

lines = content.splitlines(keepends=True)
start = next(
    (i for i, line in enumerate(lines)
     if line.strip() == "# 生成地图展示资格"),
    None
)
if start is None:
    raise SystemExit("[停止] 找不到地图资格代码块。CSV已更新，清洗代码未写入。")

end = next(
    (i for i in range(start + 1, len(lines))
     if lines[i].strip() == "PROCESSED_DIR.mkdir(parents=True, exist_ok=True)"),
    None
)
if end is None:
    raise SystemExit("[停止] 找不到地图资格代码块结束位置。CSV已更新，清洗代码未写入。")

replacement = [
    "    # 地图展示资格独立于正式推荐资格\n",
    "    df[\"map_eligible\"] = (\n",
    "        df[\"latitude\"].notna()\n",
    "        & df[\"longitude\"].notna()\n",
    "        & df[\"latitude\"].between(-90, 90)\n",
    "        & df[\"longitude\"].between(-180, 180)\n",
    "        & df[\"coordinate_verified\"].eq(True)\n",
    "    )\n",
    "\n",
]
content = "".join(lines[:start] + replacement + lines[end:])
clean_path.write_text(content, encoding="utf-8")

print("更新完成。")
print("CSV备份：", csv_backup)
print("清洗代码备份：", code_backup)
print("餐馆总数：", len(df))
print("已补充人均价格：", len(prices))
print("仍缺人均价格：", len(missing_price_ids))
print("坐标核验通过：", len(coordinate_ids))
print("缺少精确坐标：2（BD004、BD005）")
