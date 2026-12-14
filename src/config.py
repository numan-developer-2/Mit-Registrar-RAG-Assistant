import os
from dotenv import load_dotenv

load_dotenv(override=True)

class ConfigError(Exception):
    """Raised when a required configuration is missing or invalid."""
    pass

def get_env_var(name: str, default: str = None, required: bool = True) -> str:
    val = os.getenv(name, default)
    if required and not val:
        raise ConfigError(f"Missing required environment variable: {name}. Please check your .env file.")
    return val

# API Config
GEMINI_API_KEY = get_env_var("GEMINI_API_KEY")
MODEL_ID = get_env_var("MODEL_ID", "gemini-2.0-flash-exp")

# Retrieval Config
CHUNK_WORDS = int(get_env_var("CHUNK_WORDS", "100", required=False))
OVERLAP = int(get_env_var("OVERLAP", "20", required=False))
TOP_K = int(get_env_var("TOP_K", "3", required=False))
THRESHOLD = float(get_env_var("THRESHOLD", "0.15", required=False))
NGRAM_MIN = int(get_env_var("NGRAM_MIN", "1", required=False))
NGRAM_MAX = int(get_env_var("NGRAM_MAX", "1", required=False))

# SDK Config
TIMEOUT_MS = int(get_env_var("TIMEOUT_MS", "30000", required=False))  # default 30s
MAX_RETRIES = 2

# Prompt Config
PROMPT_VERSION = "v1"
