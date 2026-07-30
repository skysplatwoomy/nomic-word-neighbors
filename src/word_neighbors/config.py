from pathlib import Path

from .embedding_profile import DEFAULT_MODEL_NAME

MODEL_NAME = DEFAULT_MODEL_NAME
TASK_PREFIX = "clustering: "
DEFAULT_BATCH_SIZE = 256
DEFAULT_TOP_K = 30
DEFAULT_INDEX_SIZE = 300_000
MAX_VOCABULARY_SIZE = 1_000_000
INDEX_FORMAT_VERSION = 2
VOCABULARY_MODES = {
    "50k": 50_000,
    "100k": 100_000,
    "300k": 300_000,
    "ultra": 500_000,
    "ultraultra": 1_000_000,
}

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
