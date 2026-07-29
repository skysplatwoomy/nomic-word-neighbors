from pathlib import Path

MODEL_NAME = "nomic-embed-text:v1.5"
TASK_PREFIX = "clustering: "
DEFAULT_BATCH_SIZE = 256
DEFAULT_TOP_K = 10
MAX_VOCABULARY_SIZE = 300_000
INDEX_FORMAT_VERSION = 1
VOCABULARY_MODES = {
    "50k": 50_000,
    "100k": 100_000,
    "300k": 300_000,
}

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
