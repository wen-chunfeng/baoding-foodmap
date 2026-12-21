
import html
import uuid
from datetime import datetime
from pathlib import Path

import folium
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from config import (
    APP_NAME,
    APP_SUBTITLE,
    RESTAURANTS_FILE,
    CULTURE_FILE,
    FEEDBACK_FILE,
)

from models.recommendation import FoodRecommendation
from models.llm_service import FoodLLM
from models.map_service import MapService


# ============================================================
# 1. 页面基础配置
# ============================================================

st.set_page_config(
    page_title=APP_NAME,
    page_icon="🍜",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parent
PROCESSED_DIR = ROOT / "data" / "processed"

INDEX_FILE = PROCESSED_DIR / "restaurants.faiss"
ID_FILE = PROCESSED_DIR / "restaurant_ids.npy"

MAP_CENTER = [38.8739, 115.4648]


# ============================================================
# 2. 数据读取与核验工具
# ============================================================

def make_unique_columns(df):
    """
    处理 DataFrame 重复列名。

    只修改内存中的 DataFrame 列名，不修改原始 CSV。
    如果出现重复列名，则自动追加 _1、_2 等后缀。
    """

    df = df.copy()

    new_columns = []
    used = set()

    for index, column in enumerate(df.columns):
        name = str(column).strip()

        if not name:
            name = f"未命名字段_{index + 1}"

        original = name
        counter = 1

        while name in used:
            name = f"{original}_{counter}"
            counter += 1

        used.add(name)
        new_columns.append(name)

    df.columns = new_columns

    return df


def read_csv_safely(path):
    """安全读取 CSV，不修改原始文件。"""

    path = Path(path)

    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()

    try:
        df = pd.read_csv(
            path,
            encoding="utf-8-sig",
            dtype=str,
            keep_default_na=False,
        )

        df = make_unique_columns(df)

        return df

    except pd.errors.EmptyDataError:
        return pd.DataFrame()

    except Exception as exc:
        st.error(
            f"读取文件失败：{path.name}，原因：{exc}"
        )
        return pd.DataFrame()


def to_bool(value):
    """统一判断 CSV 中的布尔值。"""

    return str(value).strip().lower() in {
        "true",
        "1",
        "yes",
        "y",
        "verified",
    }


def numeric_value(value):
    """安全转换数字。"""

    try:
        result = float(value)

        if pd.isna(result):
            return None

        return result

    except (TypeError, ValueError):
        return None


@st.cache_data(show_spinner=False)
def load_restaurants(file_path, modified_time):
    return read_csv_safely(file_path)


@st.cache_data(show_spinner=False)
def load_culture(file_path, modified_time):
    return read_csv_safely(file_path)


def get_restaurants():
    if not RESTAURANTS_FILE.exists():
        return pd.DataFrame()

    return load_restaurants(
        str(RESTAURANTS_FILE),
        RESTAURANTS_FILE.stat().st_mtime,
    ).copy()


def get_culture():
    if not CULTURE_FILE.exists():
        return pd.DataFrame()

    return load_culture(
        str(CULTURE_FILE),
        CULTURE_FILE.stat().st_mtime,
    ).copy()


def get_recommendation_eligible(df):
    """
    正式推荐准入条件：

    1. 餐馆名称不为空；
    2. 地址不为空；
    3. 人均价格有效；
    4. 地址经过核验；
    5. 价格经过核验。

    坐标不是普通推荐的必要条件。
    """

    if df.empty:
        return pd.DataFrame()

    required = [
        "name",
        "address",
        "avg_price",
        "address_verified",
        "price_verified",
    ]

    if not all(col in df.columns for col in required):
        return pd.DataFrame()

    result = df.copy()

    result["_price"] = result["avg_price"].apply(
        numeric_value
    )

    mask = (
        result["name"].astype(str).str.strip().ne("")
        & result["address"].astype(str).str.strip().ne("")
        & result["_price"].notna()
        & result["address_verified"].apply(to_bool)
        & result["price_verified"].apply(to_bool)
    )

    return result[mask].copy()


def get_map_eligible(df):
    """
    地图准入条件：

    必须有有效经纬度，并且坐标已经核验。
    """

    if df.empty:
        return pd.DataFrame()

    required = [
        "latitude",
        "longitude",
        "coordinate_verified",
    ]

    if not all(col in df.columns for col in required):
        return pd.DataFrame()

    result = df.copy()

    result["_lat"] = result["latitude"].apply(
        numeric_value
    )

    result["_lon"] = result["longitude"].apply(
        numeric_value
    )

    mask = (
        result["coordinate_verified"].apply(to_bool)
        & result["_lat"].notna()
        & result["_lon"].notna()
        & result["_lat"].between(-90, 90)
        & result["_lon"].between(-180, 180)
    )

    return result[mask].copy()


def verification_status(row):
    """生成餐馆核验状态说明。"""

    address_ok = to_bool(
        row.get("address_verified", "")
    )

    price_ok = to_bool(
        row.get("price_verified", "")
    )

    coordinate_ok = to_bool(
        row.get("coordinate_verified", "")
    )

    if address_ok and price_ok and coordinate_ok:
        return "地址、价格、坐标均已核验"

    if address_ok and price_ok:
        return "可参与正式推荐，坐标待核验"

    missing = []

    if not address_ok:
        missing.append("地址待核验")

    if not price_ok:
        missing.append("价格待核验")

    if not coordinate_ok:
        missing.append("坐标待核验")

    return "；".join(missing)


# ============================================================
# 3. 模型加载
# ============================================================

@st.cache_resource(show_spinner="正在初始化推荐系统……")
def get_recommender(data_modified_time):
    """
    初始化推荐模型。

    以清洗后数据文件修改时间作为缓存参数。
    当清洗数据更新后，会重新初始化并构建索引。
    """

    recommender = FoodRecommendation()

    eligible = get_recommendation_eligible(
        recommender.df
    )

    if not eligible.empty:
        recommender.load_embedding()

        success = recommender.embedding.build_index()

        if not success:
            raise RuntimeError(
                "FAISS 推荐索引构建失败。"
            )

    return recommender


@st.cache_resource
def get_llm():
    return FoodLLM()


# ============================================================
# 4. 用户反馈
# ============================================================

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


def save_feedback(
    restaurant_id,
    restaurant_name,
    rating,
    taste_match,
    price_match,
    comment,
):
    """保存用户反馈，保留原有记录和其他字段。"""

    FEEDBACK_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    new_row = {
        "id": str(uuid.uuid4()),
        "restaurant_id": restaurant_id,
        "restaurant_name": restaurant_name,
        "rating": rating,
        "taste_match": taste_match,
        "price_match": price_match,
        "comment": comment,
        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),
    }

    if (
        FEEDBACK_FILE.exists()
        and FEEDBACK_FILE.stat().st_size > 0
    ):
        old = read_csv_safely(FEEDBACK_FILE)
    else:
        old = pd.DataFrame()

    # 保留旧字段，同时确保字段名唯一。
    columns = list(dict.fromkeys(
        list(old.columns) + FEEDBACK_COLUMNS
    ))

    new_df = pd.DataFrame(
        [
            {
                col: new_row.get(col, "")
                for col in columns
            }
        ],
        columns=columns,
    )

    result = pd.concat(
        [old, new_df],
        ignore_index=True,
    )

    result = make_unique_columns(result)

    result.to_csv(
        FEEDBACK_FILE,
        index=False,
        encoding="utf-8-sig",
    )


# ============================================================
# 5. 首页
# ============================================================

def show_home():
    st.title("🍜 " + APP_NAME)
    st.caption(APP_SUBTITLE)

    st.markdown(
        """
        欢迎来到保定个性化美食地图。

        本系统结合本地美食数据、语义向量检索和开源大模型，
        根据用户的口味偏好、消费预算和饮食需求，
        帮助探索保定地方特色美食。
        """
    )

    df = get_restaurants()

    if df.empty:
        st.warning(
            "目前还没有可读取的清洗后餐馆数据。"
            "请先运行 python scripts/clean_data.py"
        )
        return

    recommended = get_recommendation_eligible(df)
    mapped = get_map_eligible(df)

    total = len(df)

    st.divider()
    st.subheader("数据概览")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("餐馆候选记录", total)
    c2.metric("正式推荐资格", len(recommended))
    c3.metric("地图展示资格", len(mapped))

    c4.metric(
        "待完成推荐核验",
        max(0, total - len(recommended)),
    )

    st.divider()
    st.subheader("系统功能")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            """
            ### 🔍 智能美食推荐

            - 根据消费预算筛选
            - 根据口味偏好筛选
            - 根据辣度和美食类别筛选
            - 使用 BGE 中文语义向量模型匹配
            - 结合个性化评分排序
            """
        )

        st.markdown(
            """
            ### 🤖 AI 美食助手

            - 调用本地 Ollama
            - 使用 Qwen3:4b
            - 解释推荐理由
            - 结合已有数据回答
            """
        )

    with col2:
        st.markdown(
            """
            ### 🗺️ 保定美食地图

            - 展示已核验坐标的餐馆
            - 查看门店和菜品信息
            - 支持交互式地图
            """
        )

        st.markdown(
            """
            ### 🚗 路线规划

            - 选择多个餐馆
            - 调用 OSRM 路线服务
            - 显示路线距离
            - 显示预计驾车时间
            """
        )

    st.divider()
    st.subheader("餐馆数据核验情况")

    display = df.copy()

    display["核验状态"] = display.apply(
        verification_status,
        axis=1,
    )

    columns = [
        col
        for col in [
            "id",
            "name",
            "food_name",
            "address",
            "avg_price",
            "核验状态",
        ]
        if col in display.columns
    ]

    # 防止选取的展示字段出现重复。
    columns = list(dict.fromkeys(columns))

    st.dataframe(
        display[columns],
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        "说明：候选记录不等于正式推荐结果。"
        "只有通过地址和价格核验的餐馆才能参与正式推荐；"
        "地图只显示坐标核验通过的门店。"
    )


# ============================================================
# 6. 智能推荐
# ============================================================

def show_recommendation():
    st.title("🔍 智能美食推荐")

    st.write(
        "告诉系统你的预算、口味和饮食偏好，"
        "系统将从已经通过核验的餐馆中进行筛选。"
    )

    with st.sidebar:
        st.header("个人口味设置")

        budget = st.slider(
            "预算上限（元）",
            min_value=10,
            max_value=200,
            value=30,
            step=5,
            key="recommend_budget",
        )

        taste = st.selectbox(
            "口味偏好",
            [
                "不限",
                "咸香",
                "鲜香",
                "清淡",
                "香辣",
                "甜",
                "酸",
            ],
            key="recommend_taste",
        )

        spicy = st.selectbox(
            "辣度偏好",
            [
                "不限",
                "不吃辣",
                "微辣",
                "中辣",
            ],
            key="recommend_spicy",
        )

        food_type = st.selectbox(
            "美食类别",
            [
                "不限",
                "传统小吃",
                "传统面食",
                "地方特产",
            ],
            key="recommend_food_type",
        )

        top_k = st.slider(
            "推荐数量",
            min_value=1,
            max_value=10,
            value=5,
            key="recommend_top_k",
        )

    query = st.text_area(
        "描述一下你想吃什么",
        value="想吃保定传统小吃，喜欢咸香，不太能吃辣。",
        height=110,
        placeholder="例如：想吃保定特色美食，预算30元以内，喜欢咸香。",
        key="recommend_query",
    )

    if st.button(
        "开始智能推荐",
        type="primary",
        use_container_width=True,
    ):
        if not query.strip():
            st.warning("请先输入你的美食需求。")
            return

        if not RESTAURANTS_FILE.exists():
            st.error(
                "找不到清洗后的餐馆数据，请先运行数据清洗程序。"
            )
            return

        df = get_restaurants()
        eligible = get_recommendation_eligible(df)

        if eligible.empty:
            st.session_state["recommendations"] = []
            st.session_state["ai_explanation"] = ""

            st.warning(
                "目前没有通过地址和价格核验的餐馆，"
                "暂时不能开展正式推荐。"
            )

            st.info(
                "你可以前往首页查看餐馆核验情况，"
                "或继续补充和核验餐馆数据。"
            )
            return

        try:
            modified_time = RESTAURANTS_FILE.stat().st_mtime

            with st.spinner(
                "正在加载模型并进行语义推荐……"
            ):
                recommender = get_recommender(
                    modified_time
                )

                results = recommender.recommend(
                    query=query,
                    budget=budget,
                    taste=taste,
                    spicy_preference=spicy,
                    food_type=food_type,
                    top_k=top_k,
                )

            st.session_state["recommendations"] = results
            st.session_state["user_query"] = query
            st.session_state["ai_explanation"] = ""

            if not results:
                st.info(
                    "通过核验的餐馆中没有符合当前全部筛选条件的结果。"
                    "可以尝试放宽预算或调整口味偏好。"
                )

        except Exception as exc:
            st.error(f"推荐过程出现错误：{exc}")

    results = st.session_state.get(
        "recommendations",
        [],
    )

    st.divider()
    st.subheader("推荐结果")

    if not results:
        st.info(
            "尚无推荐结果。请先提交需求。"
            "未经核验的餐馆不会被当作正式推荐展示。"
        )
        return

    for index, item in enumerate(results, start=1):
        with st.container(border=True):
            st.subheader(
                f"{index}. {item.get('name', '未知餐馆')}"
            )

            col1, col2 = st.columns(2)

            with col1:
                st.write(
                    f"**特色菜品：** {item.get('food_name', '未知')}"
                )

                st.write(
                    f"**地址：** {item.get('address', '未知')}"
                )

                st.write(
                    f"**人均价格：** {item.get('avg_price', '未知')} 元"
                )

            with col2:
                st.write(
                    f"**口味：** {item.get('taste', '未知')}"
                )

                st.write(
                    f"**美食类别：** {item.get('food_type', '未知')}"
                )

                st.metric(
                    "综合匹配评分",
                    f"{float(item.get('total_score', 0)):.3f}",
                )

            st.caption(
                item.get("recommendation_reason", "")
            )

    st.divider()
    st.subheader("AI 推荐说明")

    if st.button(
        "生成 AI 推荐说明",
        use_container_width=True,
    ):
        try:
            with st.spinner(
                "Qwen3 正在分析推荐结果……"
            ):
                explanation = get_llm().generate_explanation(
                    st.session_state.get("user_query", ""),
                    results,
                )

            st.session_state["ai_explanation"] = explanation

        except Exception as exc:
            st.error(f"AI 模型调用失败：{exc}")

    explanation = st.session_state.get(
        "ai_explanation",
        "",
    )

    if explanation:
        st.markdown(explanation)


# ============================================================
# 7. 美食地图
# ============================================================

def show_map():
    st.title("🗺️ 保定美食地图")

    df = get_restaurants()

    if df.empty:
        st.info("暂无餐馆数据，请先运行数据清洗程序。")
        return

    # 只展示坐标核验通过的餐馆。
    map_df = get_map_eligible(df)

    st.caption(
        f"餐馆数据共 {len(df)} 条，"
        f"其中 {len(map_df)} 家通过坐标核验，"
        "可以在地图中展示。"
    )

    map_view = folium.Map(
        location=MAP_CENTER,
        zoom_start=12,
        tiles="OpenStreetMap",
    )

    if map_df.empty:
        st.info(
            "目前没有通过坐标核验的餐馆。"
            "请检查经纬度是否有效，以及 coordinate_verified "
            "是否为 true。"
        )

    else:
        for _, row in map_df.iterrows():

            lat = float(row["_lat"])
            lon = float(row["_lon"])

            name = html.escape(
                str(row.get("name", "未知餐馆"))
            )

            food = html.escape(
                str(row.get("food_name", "暂无"))
            )

            address = html.escape(
                str(row.get("address", "暂无"))
            )

            price = str(
                row.get("avg_price", "")
            ).strip()

            price = html.escape(
                price if price else "暂无"
            )

            popup_html = (
                f"<b>{name}</b><br>"
                f"特色菜品：{food}<br>"
                f"地址：{address}<br>"
                f"人均价格：{price} 元"
            )

            folium.Marker(
                location=[lat, lon],
                popup=folium.Popup(
                    popup_html,
                    max_width=320,
                ),
                tooltip=name,
                icon=folium.Icon(
                    color="red",
                    icon="cutlery",
                    prefix="fa",
                ),
            ).add_to(map_view)

    # 展示交互式地图。
    st_folium(
        map_view,
        width=None,
        height=550,
        returned_objects=[],
    )

    # ========================================================
    # 地图数据核验与餐馆状态表格
    # ========================================================

    st.divider()
    st.subheader("餐馆数据与核验状态")

    # 分别统计地图展示资格和正式推荐资格。
    mapped_ids = (
        set(map_df["id"].astype(str))
        if "id" in map_df.columns
        else set()
    )

    recommended = get_recommendation_eligible(df)

    recommended_ids = (
        set(recommended["id"].astype(str))
        if "id" in recommended.columns
        else set()
    )

    # 不直接在原始 DataFrame 中新增中文字段。
    # 单独构建展示 DataFrame，彻底避免列名冲突。
    display_data = {}

    def get_column(column, default="暂无"):
        if column in df.columns:
            return df[column].astype(str)
        return pd.Series(
            [default] * len(df),
            index=df.index,
        )

    display_data["餐馆ID"] = get_column("id")
    display_data["餐馆名称"] = get_column("name")
    display_data["特色菜品"] = get_column("food_name")
    display_data["餐馆地址"] = get_column("address")

    display_data["人均价格（元）"] = (
        get_column("avg_price")
        .replace("", "暂无")
    )

    if "id" in df.columns:
        ids = df["id"].astype(str)

        display_data["地图状态"] = ids.map(
            lambda x: (
                "已上地图"
                if x in mapped_ids
                else "坐标待核验"
            )
        )

        display_data["推荐状态"] = ids.map(
            lambda x: (
                "符合推荐准入条件"
                if x in recommended_ids
                else "暂不符合推荐准入条件"
            )
        )

    else:
        display_data["地图状态"] = "缺少餐馆ID"
        display_data["推荐状态"] = "缺少餐馆ID"

    display_data["核验状态"] = df.apply(
        verification_status,
        axis=1,
    )

    display = pd.DataFrame(display_data)

    # 最后一道保护：确保展示表格没有重复列名。
    display = make_unique_columns(display)

    st.dataframe(
        display,
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        f"当前共有 {len(display)} 条餐馆记录。"
        "只有坐标核验通过的餐馆会显示在地图上；"
        "只有地址和价格核验通过的餐馆才能参与正式推荐。"
    )


# ============================================================
# 8. 路线规划
# ============================================================

def show_route():
    st.title("🚗 餐馆路线规划")

    df = get_restaurants()

    if df.empty:
        st.info("暂无餐馆数据。")
        return

    eligible = get_map_eligible(df)

    st.caption(
        "路线规划只使用已经通过坐标核验的餐馆。"
    )

    if len(eligible) < 2:
        st.warning(
            f"目前只有 {len(eligible)} 家餐馆通过坐标核验。"
            "至少需要两家才能规划路线。"
        )
        return

    if "id" not in eligible.columns:
        st.error("餐馆数据缺少 id 字段，无法规划路线。")
        return

    if "name" not in eligible.columns:
        st.error("餐馆数据缺少 name 字段，无法显示餐馆名称。")
        return

    restaurant_options = {
        str(row["id"]): str(row["name"])
        for _, row in eligible.iterrows()
    }

    selected_ids = st.multiselect(
        "选择路线途经餐馆（至少两家）",
        options=list(restaurant_options.keys()),
        format_func=lambda x: restaurant_options[x],
        key="route_restaurants",
    )

    if st.button(
        "规划驾车路线",
        type="primary",
        use_container_width=True,
    ):
        if len(selected_ids) < 2:
            st.warning("请至少选择两家餐馆。")
            return

        selected = eligible[
            eligible["id"].astype(str).isin(selected_ids)
        ].copy()

        # 按照用户选择的顺序安排途经点。
        selected["_order"] = (
            selected["id"]
            .astype(str)
            .apply(lambda x: selected_ids.index(x))
        )

        selected = selected.sort_values("_order")

        locations = [
            (
                float(row["_lon"]),
                float(row["_lat"]),
            )
            for _, row in selected.iterrows()
        ]

        try:
            with st.spinner("正在请求路线服务……"):
                result = MapService().get_route(locations)

            st.success(
                f"路线规划成功：总距离 "
                f"{result['distance_km']:.2f} 公里，"
                f"预计驾车时间 "
                f"{result['duration_min']:.0f} 分钟。"
            )

            st.subheader("途经餐馆")

            for index, (_, row) in enumerate(
                selected.iterrows(),
                start=1,
            ):
                st.write(
                    f"{index}. {row['name']} —— "
                    f"{row.get('address', '')}"
                )

            route_map = folium.Map(
                location=[
                    float(selected.iloc[0]["_lat"]),
                    float(selected.iloc[0]["_lon"]),
                ],
                zoom_start=13,
                tiles="OpenStreetMap",
            )

            for index, (_, row) in enumerate(
                selected.iterrows(),
                start=1,
            ):
                folium.Marker(
                    location=[
                        float(row["_lat"]),
                        float(row["_lon"]),
                    ],
                    tooltip=f"{index}. {row['name']}",
                    popup=str(row["name"]),
                    icon=folium.Icon(
                        color="red",
                        icon="cutlery",
                        prefix="fa",
                    ),
                ).add_to(route_map)

            # OSRM 返回的坐标顺序是 [longitude, latitude]。
            route_points = [
                [lat, lon]
                for lon, lat in result["geometry"]
            ]

            folium.PolyLine(
                route_points,
                color="blue",
                weight=5,
                opacity=0.8,
                tooltip="驾车路线",
            ).add_to(route_map)

            st_folium(
                route_map,
                width=None,
                height=550,
                returned_objects=[],
            )

            st.caption(
                "路线距离和时间来自 OSRM 路线服务，"
                "实际行程会受道路、交通和出行条件影响。"
            )

        except Exception as exc:
            st.error(f"路线规划失败：{exc}")


# ============================================================
# 9. 保定美食文化
# ============================================================

def show_culture():
    st.title("📚 保定美食文化")

    df = get_culture()

    if df.empty:
        st.info(
            "目前没有可读取的美食文化资料。"
            "请检查 data/processed/food_culture_clean.csv。"
        )
        return

    st.write(
        "这里展示项目数据集中整理的保定美食文化资料。"
        "资料的准确性和来源以原始数据记录为准。"
    )

    search = st.text_input(
        "搜索美食或文化关键词",
        placeholder="例如：驴肉火烧、牛肉罩饼、清真面食",
        key="culture_search",
    )

    filtered = df.copy()

    if search.strip():
        mask = pd.Series(
            False,
            index=filtered.index,
        )

        for col in filtered.columns:
            mask = mask | filtered[col].astype(str).str.contains(
                search.strip(),
                case=False,
                na=False,
                regex=False,
            )

        filtered = filtered[mask]

    st.caption(
        f"文化资料共 {len(df)} 条，"
        f"当前显示 {len(filtered)} 条。"
    )

    if filtered.empty:
        st.info("没有找到匹配的文化资料。")
        return

    for _, row in filtered.iterrows():

        name = row.get(
            "food_name",
            row.get("name", "未命名美食"),
        )

        with st.container(border=True):
            st.subheader(str(name))

            for col, label in [
                ("origin", "来源或起源"),
                ("feature", "美食特色"),
                ("local_culture", "地方文化"),
                ("keywords", "关键词"),
                ("source", "资料来源"),
            ]:
                value = row.get(col, "")

                if str(value).strip():
                    st.markdown(
                        f"**{label}：** {value}"
                    )


# ============================================================
# 10. 用户反馈
# ============================================================

def show_feedback():
    st.title("💬 用户反馈")

    df = get_restaurants()

    if df.empty:
        st.info(
            "目前没有餐馆记录，暂时无法提交餐馆反馈。"
        )
        return

    if not {"id", "name"}.issubset(df.columns):
        st.error("餐馆数据缺少 id 或 name 字段。")
        return

    st.write(
        "你可以对餐馆的实际体验进行评价。"
        "用户反馈属于体验记录，不会自动改变餐馆的正式核验状态。"
    )

    options = {
        str(row["id"]): str(row["name"])
        for _, row in df.iterrows()
    }

    selected_id = st.selectbox(
        "选择评价餐馆",
        options=list(options.keys()),
        format_func=lambda x: options[x],
        key="feedback_restaurant",
    )

    rating = st.slider(
        "整体满意度",
        min_value=1,
        max_value=5,
        value=4,
        key="feedback_rating",
    )

    taste_match = st.selectbox(
        "口味是否符合预期",
        ["符合", "部分符合", "不符合", "尚未体验"],
        key="feedback_taste",
    )

    price_match = st.selectbox(
        "价格是否符合预期",
        ["符合", "部分符合", "不符合", "尚未体验"],
        key="feedback_price",
    )

    comment = st.text_area(
        "其他意见或建议",
        height=120,
        key="feedback_comment",
    )

    if st.button(
        "提交反馈",
        type="primary",
        use_container_width=True,
    ):
        selected = df[
            df["id"].astype(str) == selected_id
        ]

        if selected.empty:
            st.error("没有找到对应餐馆记录。")
            return

        restaurant = selected.iloc[0]

        try:
            save_feedback(
                restaurant_id=selected_id,
                restaurant_name=restaurant["name"],
                rating=rating,
                taste_match=taste_match,
                price_match=price_match,
                comment=comment.strip(),
            )

            st.success("反馈已保存，感谢你的参与！")

        except Exception as exc:
            st.error(f"保存反馈失败：{exc}")

    st.divider()
    st.subheader("历史反馈")

    feedback = read_csv_safely(FEEDBACK_FILE)

    if feedback.empty:
        st.info("目前还没有用户反馈。")

    else:
        display_columns = [
            col
            for col in [
                "restaurant_name",
                "rating",
                "taste_match",
                "price_match",
                "comment",
                "created_at",
            ]
            if col in feedback.columns
        ]

        display_columns = list(
            dict.fromkeys(display_columns)
        )

        feedback_display = make_unique_columns(
            feedback[display_columns].tail(50)
        )

        st.dataframe(
            feedback_display,
            use_container_width=True,
            hide_index=True,
        )


# ============================================================
# 11. 主程序入口
# ============================================================

def main():

    with st.sidebar:
        st.title("🍜 保定美食地图")
        st.caption("Baoding FoodMap")

        page = st.radio(
            "功能导航",
            [
                "项目首页",
                "智能推荐",
                "美食地图",
                "路线规划",
                "美食文化",
                "用户反馈",
            ],
            key="main_navigation",
        )

        st.divider()

        st.caption("技术支持")
        st.caption("Python · Streamlit")
        st.caption("BGE · FAISS")
        st.caption("Ollama · Qwen3")
        st.caption("Folium · OSRM")

    if page == "项目首页":
        show_home()

    elif page == "智能推荐":
        show_recommendation()

    elif page == "美食地图":
        show_map()

    elif page == "路线规划":
        show_route()

    elif page == "美食文化":
        show_culture()

    elif page == "用户反馈":
        show_feedback()


if __name__ == "__main__":
    main()
