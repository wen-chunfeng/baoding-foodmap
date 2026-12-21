
import requests


OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen3:4b"


class FoodLLM:
    def __init__(self):
        self.url = OLLAMA_URL
        self.model = MODEL_NAME

    def generate_explanation(self, user_query, restaurants):
        if not restaurants:
            return (
                "目前没有找到同时满足预算、口味和数据核验条件的餐馆。"
                "你可以适当调整预算或偏好，或者等待更多门店完成核验。"
            )

        restaurant_text = []

        for item in restaurants:
            restaurant_text.append(
                f"""
餐馆名称：{item.get('name', '未知')}
菜品：{item.get('food_name', '未知')}
地址：{item.get('address', '未知')}
人均价格：{item.get('avg_price', '未知')}
口味：{item.get('taste', '未知')}
推荐评分：{item.get('total_score', 0):.3f}
"""
            )

        prompt = f"""
你是保定本地美食推荐助手。

请根据用户需求和候选餐馆数据生成推荐说明。

严格遵守：
1. 只能使用提供的数据。
2. 不得编造餐馆名称。
3. 不得编造地址、价格和营业时间。
4. 不得将未经核验的信息描述为真实信息。
5. 必须考虑用户预算和口味偏好。
6. 推荐理由简洁自然。
7. 如果没有合适餐馆，明确说明没有合适结果。
8. 不得将预算匹配度直接称为真实性价比。
9. 不得补充数据中不存在的历史、文化事实。

用户需求：
{user_query}

候选餐馆：
{"".join(restaurant_text)}

请用中文输出推荐说明。
"""

        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.3,
                "num_predict": 700
            }
        }

        try:
            response = requests.post(
                self.url,
                json=payload,
                timeout=120
            )

            response.raise_for_status()
            result = response.json()

            return result.get(
                "response",
                "模型没有返回有效内容。"
            )

        except requests.exceptions.ConnectionError:
            return (
                "无法连接 Ollama。请确认 Ollama 已启动，"
                "并且 qwen3:4b 模型已经安装。"
            )

        except requests.exceptions.Timeout:
            return "模型响应超时，请稍后重试。"

        except Exception as exc:
            return f"模型调用失败：{exc}"


if __name__ == "__main__":
    llm = FoodLLM()

    print(
        llm.generate_explanation(
            "我想吃保定特色小吃，预算30元。",
            []
        )
    )
