
from pathlib import Path

ROOT = Path(__file__).resolve().parent

APP_NAME = "保定个性化美食地图"
APP_SUBTITLE = "Baoding FoodMap · 本地美食智能推荐"

DATA_DIR = ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"

RESTAURANTS_FILE = PROCESSED_DIR / "restaurants_clean.csv"
CULTURE_FILE = PROCESSED_DIR / "food_culture_clean.csv"
FEEDBACK_FILE = DATA_DIR / "user_feedback.csv"

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "qwen3:4b"

EMBEDDING_MODEL = "BAAI/bge-small-zh-v1.5"
