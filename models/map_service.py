
import requests


class MapService:
    def __init__(self):
        self.base_url = "https://router.project-osrm.org"

    def get_route(self, locations):
        """
        locations:
        [
            (longitude, latitude),
            (longitude, latitude)
        ]
        """

        if len(locations) < 2:
            raise ValueError("路线至少需要两个地点。")

        for lon, lat in locations:
            if not (-180 <= lon <= 180 and -90 <= lat <= 90):
                raise ValueError("存在无效经纬度。")

        coordinate_text = ";".join(
            f"{lon},{lat}"
            for lon, lat in locations
        )

        url = (
            f"{self.base_url}/route/v1/driving/"
            f"{coordinate_text}"
        )

        params = {
            "overview": "full",
            "geometries": "geojson",
            "steps": "true"
        }

        try:
            response = requests.get(
                url,
                params=params,
                timeout=30
            )

            response.raise_for_status()
            data = response.json()

            if data.get("code") != "Ok":
                raise RuntimeError(
                    f"OSRM 返回错误：{data.get('code')}"
                )

            route = data["routes"][0]

            return {
                "distance_km": route["distance"] / 1000,
                "duration_min": route["duration"] / 60,
                "geometry": route["geometry"]["coordinates"],
                "raw": route
            }

        except requests.RequestException as exc:
            raise RuntimeError(
                f"路线服务请求失败：{exc}"
            ) from exc


if __name__ == "__main__":
    service = MapService()

    # 以下坐标仅用于测试路线接口，不是项目餐馆坐标。
    result = service.get_route([
        (115.4648, 38.8739),
        (115.4800, 38.8800)
    ])

    print("距离：", result["distance_km"], "km")
    print("预计时间：", result["duration_min"], "分钟")
