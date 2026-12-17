import runtime
import os
from dotenv import load_dotenv, dotenv_values


MODEL_NAME = "BAAI/bge-small-zh-v1.5"
MODEL_REVISION = "7999e1d3359715c523056ef9478215996d62a620"
QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："
DATA_DIR = runtime.ROOT / "data"
DB_DIR = runtime.ROOT / "chroma_db"
INDEX_FILE = DB_DIR / "active.json"
REFUSAL = "对不起，根据现有的校园资料，我无法回答该问题。"

def min_score():
    value = float(os.getenv("RETRIEVAL_MIN_SCORE", "0.50"))
    if not 0 <= value <= 1:
        raise ValueError("RETRIEVAL_MIN_SCORE 必须在 0 到 1 之间。")
    return value

def api_config():
    # Read on each request: a newly saved .env takes effect without rebuilding DB.
    values = dotenv_values(runtime.ROOT / ".env")
    def setting(name, default=""):
        return (values.get(name, os.getenv(name, default)) or "").strip()

    return {
        "api_key": setting("LLM_API_KEY"),
        "base_url": setting("LLM_BASE_URL", "https://api.deepseek.com"),
        "model": setting("LLM_MODEL", "deepseek-chat"),
    }
